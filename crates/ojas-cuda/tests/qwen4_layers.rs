//! Where the readings of a prompt by the Qwen4 runner part: the four streams after every layer from the sixteen-row path, the many-row
//! path, and the model's plain arithmetic (weights as the file holds them, sums in f64, no rounding of activations), which is made here on the CPU.
//! `OJAS_Q4_GGUF` the file's first part, `OJAS_Q4_PROMPT` ("1,2,3") the prompt (fewer than 2,048 tokens), `OJAS_Q4_DUMP` a folder for the
//! states, `OJAS_Q4_NL` how many layers (40).
//! `exact_states` (CPU only) writes `exact.bin`; `paths_by_layer` compares with it, and with `ref.bin` of another program if there is one: records of
//! `[layer u32, rows u32, rows * 8192 f32]`, layer 1000 for logits.
use ojas_cuda::qwen4_run::{iq4_nl, prompt::PromptOpts, Qwen4Cfg, Qwen4Opts, Qwen4Run, Residency, PLE_TABLE};
use ojas_cuda::CudaGpu;
use ojas_formats::gguf::Gguf;

const D: usize = 2048;
const W: usize = 4 * D;
const EPS: f64 = 9.999999974752427e-07f32 as f64;
const LOGITS: usize = 1000;

fn open() -> Gguf { Gguf::open(&std::env::var("OJAS_Q4_GGUF").expect("OJAS_Q4_GGUF")).unwrap() }
fn prompt() -> Vec<u32> { std::env::var("OJAS_Q4_PROMPT").expect("OJAS_Q4_PROMPT").split(',').map(|v| v.trim().parse().unwrap()).collect() }
fn n_layers() -> usize { std::env::var("OJAS_Q4_NL").map_or(40, |v| v.parse().unwrap()) }
fn dump(n: &str) -> std::path::PathBuf { std::path::Path::new(&std::env::var("OJAS_Q4_DUMP").expect("OJAS_Q4_DUMP")).join(n) }

type States = std::collections::BTreeMap<usize, Vec<f32>>;
fn write_states(n: &str, s: &States) {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(dump(n)).unwrap());
    for (l, v) in s {
        let rows = if *l == LOGITS { 1 } else { v.len() / W };
        for x in [*l as u32, rows as u32, v.len() as u32] { f.write_all(&x.to_le_bytes()).unwrap(); }
        for x in v { f.write_all(&x.to_le_bytes()).unwrap(); }
    }
}
fn read_states(n: &str) -> Option<States> {
    let b = std::fs::read(dump(n)).ok()?;
    let (mut at, mut s) = (0, States::new());
    let u = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
    while at < b.len() {
        let (l, n) = (u(at), u(at + 8));
        s.insert(l, b[at + 12..at + 12 + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
        at += 12 + 4 * n;
    }
    Some(s)
}

fn hf(b: &[u8]) -> f32 { half::f16::from_le_bytes([b[0], b[1]]).to_f32() }

/// The values of a tensor's bytes, straight from the layout of the file.
fn values(ty: u32, b: &[u8]) -> Vec<f32> {
    const KV: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];
    match ty {
        0 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        1 => b.chunks_exact(2).map(hf).collect(),
        30 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        8 => b.chunks_exact(34).flat_map(|b| { let d = hf(b); (0..32).map(move |i| d * (b[2 + i] as i8) as f32) }).collect(),
        12 | 13 => b.chunks_exact(if ty == 12 { 144 } else { 176 }).flat_map(|b| {
            let (s, qs) = (&b[4..16], if ty == 12 { &b[16..] } else { &b[48..] });
            let (d, dm) = (hf(b), hf(&b[2..]));
            (0..256).map(move |e| {
                let j = e / 32;
                let (sc, mn) = if j < 4 { (s[j] & 63, s[4 + j] & 63) } else { ((s[4 + j] & 15) | (s[j - 4] >> 6) << 4, (s[4 + j] >> 4) | (s[j] >> 6) << 4) };
                let mut q = (qs[32 * (e / 64) + e % 32] >> (4 * (e % 64 / 32))) & 15;
                if ty == 13 { q |= ((b[16 + e % 32] >> j) & 1) << 4; }
                d * sc as f32 * q as f32 - dm * mn as f32
            })
        }).collect(),
        14 => b.chunks_exact(210).flat_map(|b| { let d = hf(&b[208..]); (0..256).map(move |e| {
            let (h, r) = (e / 128, e % 128);
            let q = ((b[64 * h + r % 64] >> (4 * (r / 64))) & 15) | ((b[128 + 32 * h + r % 32] >> (2 * (r / 32))) & 3) << 4;
            d * (b[192 + e / 16] as i8) as f32 * (q as f32 - 32.)
        }) }).collect(),
        23 => b.chunks_exact(136).flat_map(|b| { let (d, sh) = (hf(b), u16::from_le_bytes([b[2], b[3]])); (0..256).map(move |e| {
            let (ib, j) = (e / 32, e % 32);
            let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) as i32 | (((sh >> (2 * ib)) & 3) as i32) << 4;
            d * (ls - 32) as f32 * KV[((b[8 + 16 * ib + j % 16] >> (4 * (j / 16))) & 15) as usize]
        }) }).collect(),
        _ => panic!("type {ty}"),
    }
}
fn load(g: &mut Gguf, n: &str) -> Vec<f32> { let (_, ty, b) = g.read_tensor_raw(n).unwrap(); values(ty, &b) }

fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut s = [0f64; 8];
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) { for i in 0..8 { s[i] += x[i] as f64 * y[i] as f64; } }
    s.iter().sum::<f64>() + a.chunks_exact(8).remainder().iter().zip(b.chunks_exact(8).remainder()).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>()
}
/// `f(i, the i-th piece of out)` on all cores.
fn par(out: &mut [f32], piece: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let next = std::sync::Mutex::new(out.chunks_mut(piece).enumerate());
    std::thread::scope(|s| for _ in 0..std::thread::available_parallelism().map_or(8, |n| n.get()) {
        s.spawn(|| loop { let Some((i, o)) = next.lock().unwrap().next() else { break }; f(i, o) });
    });
}
/// `[row][n]` = `x[row] . w[n]`, `k` wide.
fn mul(w: &[f32], x: &[f32], k: usize) -> Vec<f32> {
    let (n, m) = (w.len() / k, x.len() / k);
    let mut t = vec![0f32; n * m];
    par(&mut t, 32 * m, |i, o| for (j, o) in o.chunks_mut(m).enumerate() { for (r, v) in o.iter_mut().enumerate() { *v = dot(&w[(32 * i + j) * k..(32 * i + j + 1) * k], &x[r * k..(r + 1) * k]) as f32; } });
    let mut y = vec![0f32; n * m];
    par(&mut y, n, |r, o| for (j, v) in o.iter_mut().enumerate() { *v = t[j * m + r]; });
    y
}
fn sig(v: f64) -> f64 { 1. / (1. + (-v).exp()) }
fn silu(v: f32) -> f32 { (v as f64 * sig(v as f64)) as f32 }
fn rms(v: &mut [f32], gain: &[f32]) {
    let inv = 1. / (dot(v, v) / v.len() as f64 + EPS).sqrt();
    for (a, g) in v.iter_mut().zip(gain) { *a = (*a as f64 * inv * *g as f64) as f32; }
}
fn rope(v: &mut [f32], pos: usize) {
    for i in 0..32 {
        let (s, c) = (pos as f64 * 1e7f64.powf(-(i as f64) / 32.)).sin_cos();
        let (a, b) = (v[i] as f64, v[i + 32] as f64);
        (v[i], v[i + 32]) = ((a * c - b * s) as f32, (a * s + b * c) as f32);
    }
}

/// A read: the rows for the block, and the injections.
fn read(g: &mut Gguf, name: &str, r: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let (down, up, gain) = if name == "output_hc" { (load(g, "output_hc_down.weight"), load(g, "output_hc_up.weight"), load(g, "output_hc_norm.weight")) }
        else { (load(g, &format!("{name}_down_inject.weight")), load(g, &format!("{name}_up.weight")), load(g, &format!("{name}_norm.weight"))) };
    let m = r.len() / W;
    let mut x = r.to_vec();
    par(&mut x, D, |i, v| rms(v, &gain[i % 4 * D..(i % 4 + 1) * D]));
    let n = down.len() / W;
    let z = mul(&down, &x, W);
    let low: Vec<f32> = z.chunks(n).flat_map(|z| z[..256].iter().map(|v| silu(v / 4.))).collect();
    let gate = mul(&up, &low, 256);
    let mut out = vec![0f32; m * D];
    par(&mut out, D, |t, o| for (i, v) in o.iter_mut().enumerate() { *v = ((0..4).map(|c| x[t * W + c * D + i] as f64 * sig(gate[t * W + c * D + i] as f64)).sum::<f64>() / 4.) as f32; });
    (out, z.chunks(n).flat_map(|z| z[256..].to_vec()).collect())
}
fn write(r: &mut [f32], y: &[f32], inj: &[f32]) {
    par(r, D, |i, v| { let (t, c) = (i / 4, i % 4); let w = 2. * sig(inj[t * 4 + c] as f64 / 4.); for (k, v) in v.iter_mut().enumerate() { *v = (*v as f64 + y[t * D + k] as f64 * w) as f32; } });
}

fn delta_net(g: &mut Gguf, l: usize, x: &[f32]) -> Vec<f32> {
    let p = |s: &str| format!("blk.{l}.{s}");
    let m = x.len() / D;
    let y = mul(&load(g, &p("attn_qkv_gate.weight")), x, D);
    let ba = mul(&load(g, &p("ssm_beta_alpha.weight")), x, D);
    let (cw, dt, a, norm) = (load(g, &p("ssm_conv1d.weight")), load(g, &p("ssm_dt.bias")), load(g, &p("ssm_a")), load(g, &p("ssm_norm.weight")));
    // the convolution over the channels of q, k and v, and silu
    let mut cv = vec![0f32; m * 8192];
    par(&mut cv, 8192, |t, o| for (c, v) in o.iter_mut().enumerate() {
        *v = silu((0..4).filter(|j| t + j >= 3).map(|j| cw[c * 4 + j] as f64 * y[(t + j - 3) * 12288 + c] as f64).sum::<f64>() as f32);
    });
    let mut by_head = vec![0f32; 32 * m * 128];
    par(&mut by_head, m * 128, |h, o| {
        let mut s = vec![0f64; 128 * 128];
        for t in 0..m {
            let (row, ab) = (&cv[t * 8192..(t + 1) * 8192], &ba[t * 64..(t + 1) * 64]);
            let hk = h % 16;
            let unit = |v: &[f32]| -> Vec<f64> { let i = 1. / (dot(v, v) + EPS).sqrt(); v.iter().map(|v| *v as f64 * i).collect() };
            let (q, k, v) = (unit(&row[hk * 128..(hk + 1) * 128]), unit(&row[(16 + hk) * 128..(17 + hk) * 128]), &row[(32 + h) * 128..(33 + h) * 128]);
            let beta = sig(ab[h] as f64);
            let decay = ((ab[32 + h] as f64 + dt[h] as f64).exp().ln_1p() * a[h] as f64).exp();
            let mut out = [0f32; 128];
            for c in 0..128 {
                let s = &mut s[c * 128..(c + 1) * 128];
                let sk: f64 = s.iter().zip(&k).map(|(s, k)| s * decay * k).sum();
                let d = (v[c] as f64 - sk) * beta;
                for (s, k) in s.iter_mut().zip(&k) { *s = *s * decay + k * d; }
                out[c] = (s.iter().zip(&q).map(|(s, q)| s * q).sum::<f64>() / 128f64.sqrt()) as f32;
            }
            rms(&mut out, &norm);
            for c in 0..128 { o[t * 128 + c] = (out[c] as f64 * sig(y[t * 12288 + 8192 + h * 128 + c] as f64)) as f32; }
        }
    });
    let mut z = vec![0f32; m * 4096];
    par(&mut z, 4096, |t, o| for h in 0..32 { o[h * 128..(h + 1) * 128].copy_from_slice(&by_head[(h * m + t) * 128..(h * m + t + 1) * 128]); });
    mul(&load(g, &p("ssm_out.weight")), &z, 4096)
}

fn attention(g: &mut Gguf, l: usize, x: &[f32]) -> Vec<f32> {
    let p = |s: &str| format!("blk.{l}.{s}.weight");
    let m = x.len() / D;
    assert!(m < 2048, "a longer prompt needs the indexer");
    let (q, mut k, v) = (mul(&load(g, &p("attn_q")), x, D), mul(&load(g, &p("attn_k")), x, D), mul(&load(g, &p("attn_v")), x, D));
    let (qn, kn) = (load(g, &p("attn_q_norm")), load(g, &p("attn_k_norm")));
    for (i, k) in k.chunks_mut(256).enumerate() { rms(k, &kn); rope(k, i / 2); }
    let mut z = vec![0f32; m * 4096];
    par(&mut z, 256, |i, o| {
        let (t, h) = (i / 16, i % 16);
        let mut qh = q[t * 8192 + h * 512..t * 8192 + h * 512 + 256].to_vec();
        rms(&mut qh, &qn);
        rope(&mut qh, t);
        let at = |c: usize| (c * 2 + h / 8) * 256;
        let s: Vec<f64> = (0..=t).map(|c| dot(&qh, &k[at(c)..at(c) + 256]) / 16.).collect();
        let mx = s.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
        let sum: f64 = e.iter().sum();
        for (d, o) in o.iter_mut().enumerate() { *o = (e.iter().enumerate().map(|(c, e)| e * v[at(c) + d] as f64).sum::<f64>() / sum * sig(q[t * 8192 + h * 512 + 256 + d] as f64)) as f32; }
    });
    mul(&load(g, &p("attn_output")), &z, 4096)
}

fn experts(g: &mut Gguf, l: usize, x: &[f32]) -> Vec<f32> {
    let p = |s: &str| format!("blk.{l}.{s}.weight");
    let m = x.len() / D;
    let lg = mul(&load(g, &p("ffn_gate_inp")), x, D);
    let mut uses: Vec<Vec<(usize, f64)>> = vec![Vec::new(); 257];
    let gate = mul(&load(g, &p("ffn_gate_inp_shexp")), x, D);
    for t in 0..m {
        let r = &lg[t * 256..(t + 1) * 256];
        let mut ids: Vec<usize> = (0..256).collect();
        ids.sort_by(|a, b| r[*b].total_cmp(&r[*a]).then(a.cmp(b)));
        let top = r[ids[0]] as f64;
        let sum: f64 = ids[..8].iter().map(|e| (r[*e] as f64 - top).exp()).sum();
        for e in &ids[..8] { uses[*e].push((t, (r[*e] as f64 - top).exp() / sum)); }
        uses[256].push((t, sig(gate[t] as f64)));
    }
    let raw: Vec<(u32, Vec<u8>)> = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter().map(|n| { let (_, ty, b) = g.read_tensor_raw(&p(n)).unwrap(); (ty, b) }).collect();
    let shared: Vec<Vec<f32>> = ["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"].iter().map(|n| load(g, &p(n))).collect();
    let sum = std::sync::Mutex::new(vec![0f64; m * D]);
    let mut none = vec![0f32; 257];
    par(&mut none, 1, |e, _| {
        if uses[e].is_empty() { return; }
        let w: Vec<Vec<f32>> = if e == 256 { shared.clone() } else { raw.iter().map(|(ty, b)| { let n = b.len() / 256; values(*ty, &b[e * n..(e + 1) * n]) }).collect() };
        for (t, f) in &uses[e] {
            let x = &x[t * D..(t + 1) * D];
            let a: Vec<f32> = (0..512).map(|j| { let g = dot(&w[0][j * D..(j + 1) * D], x); (g * sig(g) * dot(&w[1][j * D..(j + 1) * D], x)) as f32 }).collect();
            let y: Vec<f64> = (0..D).map(|j| f * dot(&w[2][j * 512..(j + 1) * 512], &a)).collect();
            for (o, v) in sum.lock().unwrap()[t * D..(t + 1) * D].iter_mut().zip(y) { *o += v; }
        }
    });
    sum.into_inner().unwrap().iter().map(|v| *v as f32).collect()
}

/// The n-gram layer on the streams, from the start of a sequence.
fn n_grams(g: &mut Gguf, cfg: &Qwen4Cfg, tokens: &[u32], r: &mut [f32]) {
    let c = cfg.ple.as_ref().unwrap();
    let p = |s: &str| format!("blk.{}.{s}.weight", c.layer);
    let (part, off, _, _) = g.tensor_meta(PLE_TABLE).unwrap();
    let mut emb = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        for row in c.rows(*t, i, tokens) { let mut b = vec![0u8; c.head_dim / 32 * 18]; g.read_at(part, off + row as u64 * b.len() as u64, &mut b).unwrap(); emb.extend(iq4_nl(&b)); }
    }
    let (mut key, value) = (mul(&load(g, &p("ple_key")), &emb, D), mul(&load(g, &p("ple_value")), &emb, D));
    let (nk, nq, nc, cw) = (load(g, &p("ple_norm_key")), load(g, &p("ple_norm_query")), load(g, &p("ple_norm_conv")), load(g, &p("ple_conv1d")));
    let of = |v: &[f32], i: usize| v[i % 4 * D..(i % 4 + 1) * D].to_vec();
    par(&mut key, D, |i, v| rms(v, &of(&nk, i)));
    let mut q = r.to_vec();
    par(&mut q, D, |i, v| rms(v, &of(&nq, i)));
    let mut gated = vec![0f32; r.len()];
    par(&mut gated, D, |i, o| {
        let s = dot(&key[i * D..(i + 1) * D], &q[i * D..(i + 1) * D]) / (D as f64).sqrt();
        let f = sig(s.signum() * s.abs().max(1e-6).sqrt());
        for (k, o) in o.iter_mut().enumerate() { *o = (value[i / 4 * D + k] as f64 * f) as f32; }
    });
    let mut normed = gated.clone();
    par(&mut normed, D, |i, v| rms(v, &of(&nc, i)));
    par(r, W, |t, o| for (j, o) in o.iter_mut().enumerate() {
        let s: f64 = (0..4).filter(|k| t >= (3 - k) * 3).map(|k| cw[j * 4 + k] as f64 * normed[(t - (3 - k) * 3) * W + j] as f64).sum();
        *o = (*o as f64 + gated[t * W + j] as f64 + s * sig(s)) as f32;
    });
}

#[test]
#[ignore]
fn exact_states() {
    let mut g = open();
    let cfg = Qwen4Cfg::from_gguf(&g).unwrap();
    let tokens = prompt();
    let emb = g.read_rows("token_embd.weight", &tokens.iter().map(|t| *t as usize).collect::<Vec<_>>()).unwrap();
    let mut r: Vec<f32> = emb.iter().flat_map(|e| [&e[..]; 4].concat()).collect();
    let mut s = States::new();
    let t0 = std::time::Instant::now();
    for l in 0..n_layers() {
        if cfg.ple.as_ref().is_some_and(|p| p.layer == l) { n_grams(&mut g, &cfg, &tokens, &mut r); }
        let (x, inj) = read(&mut g, &format!("blk.{l}.hc_attn"), &r);
        let y = if cfg.recurrent[l] { delta_net(&mut g, l, &x) } else { attention(&mut g, l, &x) };
        write(&mut r, &y, &inj);
        let (x, inj) = read(&mut g, &format!("blk.{l}.hc_ffn"), &r);
        let y = experts(&mut g, l, &x);
        write(&mut r, &y, &inj);
        s.insert(l, r.clone());
        println!("layer {l}: {:.0} s", t0.elapsed().as_secs_f64());
    }
    let (x, _) = read(&mut g, "output_hc", &r[r.len() - W..]);
    let lg = mul(&load(&mut g, "output.weight"), &x, D);
    println!("exact: {}", top(&lg));
    s.insert(LOGITS, lg);
    write_states("exact.bin", &s);
}

fn top(l: &[f32]) -> String {
    let mut i: Vec<usize> = (0..l.len()).collect();
    i.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
    i[..5].iter().map(|i| format!("{i} @{:.3}", l[*i])).collect::<Vec<_>>().join(", ")
}
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let soft = |l: &[f32]| -> Vec<f64> { let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64; let e: Vec<f64> = l.iter().map(|v| (*v as f64 - m).exp()).collect(); let s: f64 = e.iter().sum(); e.iter().map(|v| v / s).collect() };
    soft(p).iter().zip(soft(q)).map(|(a, b)| if *a > 1e-12 { a * (a / b.max(1e-300)).ln() } else { 0. }).sum()
}

/// Of the rows two states have (the last ones): the relative error of all, of the worst row and of the last.
fn apart(a: &[f32], b: &[f32]) -> (f64, f64, usize, f64) {
    let n = a.len().min(b.len());
    let (a, b) = (&a[a.len() - n..], &b[b.len() - n..]);
    let (mut e, mut s) = (0f64, 0f64);
    let mut worst = (0f64, 0);
    let mut last = 0.;
    for (t, (a, b)) in a.chunks(W).zip(b.chunks(W)).enumerate() {
        let (x, y) = a.iter().zip(b).fold((0f64, 0f64), |(x, y), (a, b)| (x + (*a as f64 - *b as f64).powi(2), y + (*b as f64).powi(2)));
        e += x; s += y;
        last = (x / y).sqrt();
        if last > worst.0 { worst = (last, t); }
    }
    ((e / s).sqrt(), worst.0, worst.1, last)
}

#[test]
#[ignore]
fn paths_by_layer() {
    let tokens = prompt();
    let n = n_layers();
    let mut all: Vec<(&str, States)> = Vec::new();
    for (name, f) in [("exact", "exact.bin"), ("other program", "ref.bin")] { if let Some(s) = read_states(f) { all.push((name, s)); } }
    let mut m = Qwen4Run::load(CudaGpu::new(0).unwrap(), open(), Qwen4Opts { residency: Residency::Streamed, layers: Some((0..n).collect()), context: 2048, ..Default::default() }).unwrap();
    for (name, many) in [("16 rows", false), ("many rows", true)] {
        m.reset().unwrap();
        m.tap = Some(Vec::new());
        if many { m.forward_prompt(&tokens, PromptOpts::default()).unwrap(); } else { m.forward(&tokens).unwrap(); }
        let mut s: States = m.tap.take().unwrap().into_iter().enumerate().collect();
        s.insert(LOGITS, m.last_logits().unwrap());
        all.push((name, s));
    }
    for (name, s) in &all { if let Some(l) = s.get(&LOGITS) { println!("{name}: {}", top(l)); } }
    for i in 0..all.len() {
        for j in 0..i {
            let ((an, a), (bn, b)) = (&all[i], &all[j]);
            println!("== {an} against {bn}: layer, all rows, worst row, last row");
            for l in 0..n {
                let (Some(x), Some(y)) = (a.get(&l), b.get(&l)) else { continue };
                let (e, w, t, last) = apart(x, y);
                println!("{l:3} {e:.2e}  {w:.2e} (row {t})  {last:.2e}");
            }
            if let (Some(x), Some(y)) = (a.get(&LOGITS), b.get(&LOGITS)) { println!("   last-row KL {:.2e}", kl(y, x)); }
        }
    }
}

/// The last row's logits of prompts of several lengths (`OJAS_Q4_PROMPTS`, "1,2;3,4,5"), many rows against sixteen;
/// `OJAS_Q4_RES`: how many layers stay on the card.
#[test]
#[ignore]
fn many_rows_agree_with_sixteen() {
    let prompts: Vec<Vec<u32>> = std::env::var("OJAS_Q4_PROMPTS").expect("OJAS_Q4_PROMPTS").split(';').map(|p| p.split(',').map(|v| v.trim().parse().unwrap()).collect()).collect();
    let keep = std::env::var("OJAS_Q4_RES").map_or(0, |v| v.parse().unwrap());
    let cells = prompts.iter().map(|p| p.len()).max().unwrap().next_multiple_of(64);
    let mut m = Qwen4Run::load(CudaGpu::new(0).unwrap(), open(), Qwen4Opts { residency: Residency::Layers(keep), layers: Some((0..n_layers()).collect()), context: cells, ..Default::default() }).unwrap();
    let mut far = Vec::new();
    for p in &prompts {
        m.reset().unwrap();
        m.forward(p).unwrap();
        let want = m.last_logits().unwrap();
        println!("{} tokens, sixteen rows: {}", p.len(), top(&want));
        for exact_experts in [false, true] {
            if exact_experts && p.len() < ojas_cuda::experts::PROMPT_ROWS { continue; }
            m.reset().unwrap();
            m.forward_prompt(p, PromptOpts { exact_experts }).unwrap();
            let got = m.last_logits().unwrap();
            let k = kl(&want, &got);
            println!("{} tokens, many rows{}: {}; KL {k:.2e}", p.len(), if exact_experts { ", exact experts" } else { "" }, top(&got));
            if !exact_experts && k >= 5e-3 { far.push((p.len(), k)); }
        }
    }
    assert!(far.is_empty(), "KL of 5e-3 or more: {far:?}");
}
