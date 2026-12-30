//! The hyper-connection reads (`ojas_cuda::qwen4::HcMix`) on real tensors of a Qwen4 file against the plain
//! arithmetic in f64 on the CPU; the same bits for a row alone and among others; the time of a read.
//! GPU-only, `OJAS_Q4_GGUF` the file's first part, `OJAS_Q4_LAYERS` ("0,1") the layers:
//! `cargo test --release -p ojas-cuda --test qwen4_hc -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::pq::PqAct;
use ojas_cuda::qwen4::{eager, hc_init, HcMix, HcScratch, HC_D, HC_RANK, HC_STREAMS};
use ojas_cuda::{CuBuf, CudaGpu};
use ojas_formats::gguf::Gguf;

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("qwen4").unwrap();
    g.ensure_family("pq").unwrap();
    g
}

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0 }
}

/// Rows of values whose streams differ in size.
fn rows(m: usize, seed: u64, size: f32) -> Vec<f32> {
    let mut r = rng(seed);
    let mut out = Vec::with_capacity(m * HC_STREAMS * HC_D);
    for _ in 0..m { for c in 0..HC_STREAMS { let g = size * (1.0 + c as f32 * 0.7); out.extend((0..HC_D).map(|_| g * r())); } }
    out
}

/// A Q8_0 tensor as f64 rows of `k`.
fn q80(g: &mut Gguf, name: &str) -> (usize, usize, Vec<f64>) {
    let (dims, ty, b) = g.read_tensor_raw(name).unwrap();
    assert_eq!(ty, 8, "{name}");
    let (k, n) = (dims[0] as usize, dims[1] as usize);
    let mut v = Vec::with_capacity(k * n);
    for blk in b.chunks_exact(34) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f64();
        v.extend(blk[2..].iter().map(|q| d * (*q as i8) as f64));
    }
    (k, n, v)
}

fn f32s(g: &mut Gguf, name: &str) -> Vec<f64> {
    let (_, ty, b) = g.read_tensor_raw(name).unwrap();
    assert_eq!(ty, 0);
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()
}

struct Cpu { down: Vec<f64>, up: Vec<f64>, gamma: Vec<f64>, n: usize }

impl Cpu {
    fn load(g: &mut Gguf, down: &str, up: &str, norm: &str) -> Cpu {
        let (k, n, down) = q80(g, down);
        assert_eq!(k, HC_STREAMS * HC_D);
        let (_, _, up) = q80(g, up);
        Cpu { down, up, gamma: f32s(g, norm), n }
    }
    /// (R', mixed, injection) of one row.
    fn read(&self, res: &[f32], prev: Option<(&[f32], &[f32])>) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut r: Vec<f64> = res.iter().map(|v| *v as f64).collect();
        if let Some((b, j)) = prev {
            for c in 0..HC_STREAMS {
                let w = 2. / (1. + (-(j[c] as f64) / 4.).exp());
                for i in 0..HC_D { r[c * HC_D + i] += b[i] as f64 * w; }
            }
        }
        let mut xn = vec![0f64; r.len()];
        for c in 0..HC_STREAMS {
            let s = r[c * HC_D..(c + 1) * HC_D].iter().map(|v| v * v).sum::<f64>() / HC_D as f64;
            let inv = 1. / (s + 9.999999974752427e-07f32 as f64).sqrt();
            for i in 0..HC_D { xn[c * HC_D + i] = r[c * HC_D + i] * inv * self.gamma[c * HC_D + i]; }
        }
        let z: Vec<f64> = (0..self.n).map(|j| self.down[j * r.len()..(j + 1) * r.len()].iter().zip(&xn).map(|(a, b)| a * b).sum()).collect();
        let lo: Vec<f64> = z[..HC_RANK].iter().map(|v| { let v = v / 4.; v / (1. + (-v).exp()) }).collect();
        let mut mixed = vec![0f64; HC_D];
        for c in 0..HC_STREAMS {
            for i in 0..HC_D {
                let u = c * HC_D + i;
                let gate: f64 = self.up[u * HC_RANK..(u + 1) * HC_RANK].iter().zip(&lo).map(|(a, b)| a * b).sum();
                mixed[i] += xn[u] / (1. + (-gate).exp());
            }
        }
        for v in &mut mixed { *v /= 4.; }
        (r, mixed, z[HC_RANK..].to_vec())
    }
}

fn rel(a: &[f32], b: &[f64]) -> f64 {
    let (mut e, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) { e += (*x as f64 - y).powi(2); n += y * y; }
    (e / n).sqrt()
}

fn same(a: &[u8], b: &[u8]) -> bool { a == b }

fn bytes<T: Copy>(g: &CudaGpu, b: &CuBuf, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n * std::mem::size_of::<T>()];
    g.read_bytes(b, 0, &mut v).unwrap();
    v
}

/// What a run of `m` rows leaves: R', mixed, injection, the planes.
struct Out { res: Vec<u8>, mixed: Vec<u8>, inj: Vec<u8>, hi: Vec<u8>, lo: Vec<u8>, meta: Vec<u8> }

#[allow(clippy::too_many_arguments)]
fn run(g: &CudaGpu, mx: &HcMix, res: &[f32], prev: Option<(&[f32], &[f32])>, m: usize) -> Out {
    let s = HcScratch::alloc(g, 16).unwrap();
    let act = PqAct::alloc(g, 16 * HC_D).unwrap();
    let (r, ro, mixed) = (g.upload(&res[..m * HC_STREAMS * HC_D]), g.alloc_bytes(4 * m * HC_STREAMS * HC_D).unwrap(), g.alloc_bytes(4 * m * HC_D).unwrap());
    let pv = prev.map(|(b, j)| (g.upload(&b[..m * HC_D]), g.upload(&j[..m * HC_STREAMS])));
    let inj = g.alloc_bytes(4 * m * HC_STREAMS).unwrap();
    mx.read(&s, (&r, 0), pv.as_ref().map(|(b, j)| ((b, 0), (j, 0))), (&ro, 0), (&mixed, 0), (&inj, 0), Some(&act), m, &eager(g)).unwrap();
    g.sync().unwrap();
    Out { res: bytes::<f32>(g, &ro, m * HC_STREAMS * HC_D), mixed: bytes::<f32>(g, &mixed, m * HC_D), inj: bytes::<f32>(g, &inj, m * HC_STREAMS),
          hi: bytes::<u8>(g, &act.hi, m * HC_D), lo: bytes::<u8>(g, &act.lo, m * HC_D), meta: bytes::<u8>(g, &act.meta, m * HC_D / 4) }
}

fn f32_of(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }

fn open() -> Gguf { Gguf::open(&std::env::var("OJAS_Q4_GGUF").expect("OJAS_Q4_GGUF")).unwrap() }

fn layers() -> Vec<usize> { std::env::var("OJAS_Q4_LAYERS").unwrap_or("0,1".into()).split(',').map(|v| v.parse().unwrap()).collect() }

#[test]
#[ignore]
fn reads_match_the_cpu_and_keep_their_bits() {
    let g = gpu();
    let mut f = open();
    let mut which: Vec<(String, HcMix, Cpu)> = Vec::new();
    for l in layers() {
        for ffn in [false, true] {
            let s = format!("blk.{l}.hc_{}", if ffn { "ffn" } else { "attn" });
            let cpu = Cpu::load(&mut f, &format!("{s}_down_inject.weight"), &format!("{s}_up.weight"), &format!("{s}_norm.weight"));
            which.push((s, HcMix::load_layer(&g, &mut f, l, ffn).unwrap(), cpu));
        }
    }
    which.push(("output_hc".into(), HcMix::load_output(&g, &mut f).unwrap(), Cpu::load(&mut f, "output_hc_down.weight", "output_hc_up.weight", "output_hc_norm.weight")));
    let (res, blk) = (rows(16, 3, 1.0), rows(16, 4, 0.3));
    let blk: Vec<f32> = blk.chunks(HC_STREAMS * HC_D).flat_map(|r| r[..HC_D].to_vec()).collect();
    let jp: Vec<f32> = { let mut r = rng(8); (0..16 * HC_STREAMS).map(|_| 3. * r()).collect() };
    for (name, mx, cpu) in &which {
        for with_prev in [true, false] {
            if !mx.injects() && with_prev { continue; }
            let prev = with_prev.then_some((&blk[..], &jp[..]));
            let all = run(&g, mx, &res, prev, 16);
            for r in [0usize, 7, 15] {
                let p = with_prev.then(|| (&blk[r * HC_D..(r + 1) * HC_D], &jp[r * HC_STREAMS..(r + 1) * HC_STREAMS]));
                let (cr, cm, ci) = cpu.read(&res[r * HC_STREAMS * HC_D..(r + 1) * HC_STREAMS * HC_D], p);
                let e = (rel(&f32_of(&all.res)[r * HC_STREAMS * HC_D..][..HC_STREAMS * HC_D], &cr),
                         rel(&f32_of(&all.mixed)[r * HC_D..][..HC_D], &cm),
                         if mx.injects() { rel(&f32_of(&all.inj)[r * HC_STREAMS..][..HC_STREAMS], &ci) } else { 0. });
                println!("{name} prev {with_prev} row {r}: errors R' {:.1e}, mixed {:.1e}, injection {:.1e}", e.0, e.1, e.2);
                assert!(e.0 < 1e-6 && e.1 < 1e-5 && e.2 < 1e-5, "{name}: {e:?}");
            }
            // the integer form is what pq_quant2 makes of the same row
            let x = g.upload(&f32_of(&all.mixed));
            let act = PqAct::alloc(&g, 16 * HC_D).unwrap();
            let enc = g.begin();
            g.dispatch(&enc, "pq_quant2", &[(&x, 0), (&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], &[(16 * HC_D) as u32], [(16 * HC_D / 32).div_ceil(256) as u32, 1, 1], [256, 1, 1]).unwrap();
            g.submit(enc).unwrap();
            g.sync().unwrap();
            assert!(same(&bytes::<u8>(&g, &act.hi, 16 * HC_D), &all.hi) && same(&bytes::<u8>(&g, &act.lo, 16 * HC_D), &all.lo)
                    && same(&bytes::<u8>(&g, &act.meta, 16 * HC_D / 4), &all.meta), "{name}: the planes are not those of pq_quant2");
            for m in [1usize, 2, 8] {
                let few = run(&g, mx, &res, prev, m);
                assert!(same(&few.res, &all.res[..few.res.len()]) && same(&few.mixed, &all.mixed[..few.mixed.len()])
                        && same(&few.hi, &all.hi[..few.hi.len()]) && same(&few.lo, &all.lo[..few.lo.len()]) && same(&few.meta, &all.meta[..few.meta.len()])
                        && (!mx.injects() || same(&few.inj, &all.inj[..few.inj.len()])), "{name}: bits at {m} rows");
            }
        }
    }
    println!("bits equal at 1, 2, 8 and 16 rows");
}

#[test]
#[ignore]
fn init_makes_four_copies() {
    let g = gpu();
    let e = rows(3, 5, 1.0);
    let emb: Vec<f32> = e.chunks(HC_STREAMS * HC_D).flat_map(|r| r[..HC_D].to_vec()).collect();
    let (ed, rd) = (g.upload(&emb), g.alloc_bytes(4 * 3 * HC_STREAMS * HC_D).unwrap());
    hc_init((&ed, 0), (&rd, 0), 3, &eager(&g)).unwrap();
    g.sync().unwrap();
    let out = f32_of(&bytes::<f32>(&g, &rd, 3 * HC_STREAMS * HC_D));
    for r in 0..3 { for c in 0..HC_STREAMS { assert_eq!(&out[(r * HC_STREAMS + c) * HC_D..][..HC_D], &emb[r * HC_D..][..HC_D]); } }
}

/// Eighty reads (two a layer, forty layers) of the mixers of the layers given, chained as a step chains them.
#[test]
#[ignore]
fn speed() {
    let g = gpu();
    let mut f = open();
    let mut mixers = Vec::new();
    for l in layers() { for ffn in [false, true] { mixers.push(HcMix::load_layer(&g, &mut f, l, ffn).unwrap()); } }
    if let Ok(n) = std::env::var("OJAS_Q4_MIXERS") { mixers.truncate(n.parse().unwrap()); }
    let mb: f64 = mixers.iter().map(|m| m.bytes() as f64).sum::<f64>() / mixers.len() as f64;
    let ms: Vec<usize> = std::env::var("OJAS_Q4_ROWS").unwrap_or("1,2,4,8,16".into()).split(',').map(|v| v.parse().unwrap()).collect();
    for m in ms {
        let s = HcScratch::alloc(&g, m).unwrap();
        let act = PqAct::alloc(&g, m * HC_D).unwrap();
        let res = [g.upload(&rows(m, 3, 1.0)), g.alloc_bytes(4 * m * HC_STREAMS * HC_D).unwrap()];
        let blk = g.upload(&vec![0.01f32; m * HC_D]);
        let mixed = g.alloc_bytes(4 * m * HC_D).unwrap();
        let inj = [g.alloc_bytes(4 * m * HC_STREAMS).unwrap(), g.alloc_bytes(4 * m * HC_STREAMS).unwrap()];
        let rec = g.capture(&mut |enc| {
            // `OJAS_Q4_ONLY` (a launch's name): only those, to see what the others cost
            let only = std::env::var("OJAS_Q4_ONLY").ok();
            let launch = |n: &str, b: &[(&CuBuf, u64)], v: &[u32], gr: [u32; 3], bl: [u32; 3]| if only.as_deref().is_none_or(|o| o == n) { g.dispatch(enc, n, b, v, gr, bl) } else { Ok(()) };
            for i in 0..80 {
                let (a, b) = (&res[i % 2], &res[(i + 1) % 2]);
                mixers[i % mixers.len()].read(&s, (a, 0), Some(((&blk, 0), (&inj[i % 2], 0))), (b, 0), (&mixed, 0), (&inj[(i + 1) % 2], 0), Some(&act), m, &launch)?;
            }
            Ok(())
        }).unwrap().expect("a recording");
        let mut t: Vec<f64> = (0..200).map(|_| { let t = std::time::Instant::now(); g.replay(&rec).unwrap(); g.sync().unwrap(); t.elapsed().as_secs_f64() * 1e6 / 80. }).collect();
        t.sort_by(f64::total_cmp);
        // each launch alone, between events (an empty launch costs a few us of it)
        let parts = std::cell::RefCell::new(Vec::<(String, f64)>::new());
        for i in 0..40 {
            let (a, b) = (&res[i % 2], &res[(i + 1) % 2]);
            mixers[i % mixers.len()].read(&s, (a, 0), Some(((&blk, 0), (&inj[i % 2], 0))), (b, 0), (&mixed, 0), (&inj[(i + 1) % 2], 0), Some(&act), m, &|name, bf, v, gr, bl| {
                let ev = g.record_event()?;
                let enc = g.begin(); g.dispatch(&enc, name, bf, v, gr, bl)?; g.submit(enc)?;
                let e = g.record_event()?;
                g.sync()?;
                let us = g.elapsed_ms(&ev, &e)? * 1e3;
                let mut p = parts.borrow_mut();
                match p.iter_mut().find(|q| q.0 == name) { Some(q) => q.1 = q.1.min(us), None => p.push((name.to_string(), us)) }
                Ok(())
            }).unwrap();
        }
        println!("      alone: {}", parts.borrow().iter().map(|(n, t)| format!("{n} {t:.1} us")).collect::<Vec<_>>().join(", "));
        println!("{m:3} rows: {:.1} us a read (best {:.1}), {:.2} ms for eighty; matrices {:.1} MB a read", t[t.len() / 2], t[0], t[t.len() / 2] * 80. / 1e3, mb / 1e6);
    }
}

/// What a tiny kernel costs in a recorded step of eighty: the floor of every launch of a read.
#[test]
#[ignore]
fn empty_launch() {
    let g = gpu();
    let (e, r) = (g.upload(&rows(1, 3, 1.0)), g.alloc_bytes(4 * HC_STREAMS * HC_D).unwrap());
    let rec = g.capture(&mut |enc| {
        for _ in 0..80 { g.dispatch(enc, "q4_hc_init", &[(&e, 0), (&r, 0)], &[1], [8, 1, 1], [256, 1, 1])?; }
        Ok(())
    }).unwrap().expect("a recording");
    let mut t: Vec<f64> = (0..200).map(|_| { let t = std::time::Instant::now(); g.replay(&rec).unwrap(); g.sync().unwrap(); t.elapsed().as_secs_f64() * 1e6 / 80. }).collect();
    t.sort_by(f64::total_cmp);
    println!("a tiny launch in a recorded step: {:.2} us (best {:.2})", t[t.len() / 2], t[0]);
}
