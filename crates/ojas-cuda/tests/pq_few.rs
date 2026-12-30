//! The few-row matmuls (`pq_few`, `pq_line`, `ojas_cuda::pq`): a row has the same bits alone and
//! among up to sixteen (`pq_wide` past eight), over every planar format, for shapes that do and do not fill the tiles. Their
//! accuracy against f64 is in `pq_kernels.rs`.
//! GPU-only: `cargo test --release -p ojas-cuda --test pq_few -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::pq::{matmul, matmul_act, FEW, FEW_AHEAD, FEW_WIDE, WIDE16, WIDE16L, TALL16, Form, PqAct, PqFmt, PqGroup, PqPrec};
use ojas_cuda::{CuBuf, CudaGpu};
use ojas_formats::synth;

const TYPES: [(u32, usize); 8] = [(12, 256), (13, 256), (14, 256), (23, 256), (20, 32), (8, 32), (11, 256), (21, 256)];

/// Activations whose blocks differ in size by up to 1e3.
fn acts(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    let mut r = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 23) as f32) - 1.0 };
    let mut out = Vec::with_capacity(n);
    while out.len() < n { let g = 10f32.powf(1.5 * r()); for _ in 0..32 { out.push(g * r()); } }
    out.truncate(n);
    out
}

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    for f in ["pq", "pq_few", "pq_wide"] { g.ensure_family(f).unwrap(); }
    g
}

/// The forms a weight of this type has alone.
fn forms(ty: u32) -> Vec<Form> {
    let sixteen_chains = matches!(PqFmt::of(ty).unwrap(), PqFmt::Q5K | PqFmt::Q6K | PqFmt::Q80);
    if sixteen_chains { vec![FEW, FEW_WIDE, WIDE16, WIDE16L] } else { vec![FEW, FEW_AHEAD, WIDE16, WIDE16L, TALL16] }
}

fn go(g: &CudaGpu, grp: &[PqGroup], x: &CuBuf, act: &PqAct, y: &CuBuf, m: usize, ldy: usize, accum: bool) {
    matmul(grp, (x, 0), act, (y, 0), m, ldy, accum, PqPrec::Int16, &|name, b, v, gr, bl| {
        let enc = g.begin(); g.dispatch(&enc, name, b, v, gr, bl)?; g.submit(enc) }).unwrap();
}

#[test]
#[ignore]
fn a_row_has_the_same_bits_alone_and_in_a_batch() {
    let g = gpu();
    for (ty, be) in TYPES {
        for (n, k) in [(48usize, 512usize), (203, 1280), (31, 768), (1, 256), (2048, 5120), (8200, 512)] {
            let raw = synth::blocks(ty, n * k / be);
            let grp = vec![PqGroup::from_blocks(&g, PqFmt::of(ty).unwrap(), &[(ty, raw)], k, 0).unwrap()];
            let x = acts(16 * k, 9);
            let act = PqAct::alloc(&g, 16 * k).unwrap();
            act.wide.set(true);
            for accum in [false, true] {
                let run = |rows: std::ops::Range<usize>| {
                    let (m, ldy) = (rows.len(), n + 3);
                    let (xd, yd) = (g.upload(&x[rows.start * k..rows.end * k]), g.upload(&vec![0.25f32; m * ldy]));
                    go(&g, &grp, &xd, &act, &yd, m, ldy, accum);
                    let mut o = vec![0f32; m * ldy];
                    g.read(&yd, &mut o);
                    for r in 0..m { assert!(o[r * ldy + n..(r + 1) * ldy].iter().all(|v| *v == 0.25), "wrote past its columns"); }
                    (0..m).map(|r| o[r * ldy..][..n].iter().map(|v| v.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>()
                };
                let alone: Vec<_> = (0..16).map(|r| run(r..r + 1).remove(0)).collect();
                assert!(alone[0].iter().any(|v| *v != 0.25f32.to_bits() && *v != 0), "type {ty}: nothing written");
                for form in std::iter::once(None).chain(forms(ty).into_iter().map(Some)) {
                    act.force.set(form);
                    let most = if form.is_some_and(|f| f == FEW || f == FEW_WIDE || f == FEW_AHEAD) { 8 } else { 16 };
                    for m in 2..=most { assert!(run(0..m)[..] == alone[..m], "type {ty} N={n} K={k} M={m} accum={accum} {form:?}"); }
                }
                act.force.set(None);
            }
        }
    }
}

/// The block factors have one layout, `pq_factors`: no kernel text steps through `meta` itself.
#[test]
fn block_factors_are_read_through_pq_factors() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/kernels");
    let mut readers = 0;
    for f in std::fs::read_dir(dir).unwrap() {
        let path = f.unwrap().path();
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        if !text.contains("float2* meta") { continue; }
        readers += 1;
        for (i, line) in text.lines().enumerate() {
            let code = line.split("//").next().unwrap().replace(' ', "");
            if code.contains("pq_factors(floa") || code.contains("pq_factors(constfloa") { continue; }
            let code = code.replace("float2*meta", "");
            // moving the base of a row's factors to the row's own first block is no read of them: rows start at a multiple of
            // eight blocks (`nz / 32` is four a head, `qdim / 32` eight a head, the experts' activations are rows of multiples of 256 values), which is
            // where `pq_factors` groups begin, so the layout is kept
            let code = ["meta+r*(nz/32)", "meta+r0*(qdim/32u)", "x.meta+values/32"].iter().fold(code, |c, p| c.replace(p, ""));
            // handing the factors of a row's place on (`meta + r * n`) steps no factor itself: the callee reads them
            let code = code.replace("(longlong)", "").replace("meta+r*", "").replace("meta+r0*", "");
            let direct = ["meta+", "meta[", "*meta", "*)meta"].iter().any(|p| code.contains(p));
            assert!(!direct, "{}:{}: reads the block factors without pq_factors: {line}", path.display(), i + 1);
        }
    }
    assert!(readers >= 3, "the planar families were not found");
}

/// The few-row forms and `pq_gemv8` read the same activations and factors, as the quantisers that
/// are fused into the kernels before a matmul write them. They add in different orders, so equal
/// to f32 rounding; block sizes differ by up to 1e3, so a factor read from another block's place
/// is far outside it.
#[test]
#[ignore]
fn few_rows_equal_the_gemv_on_fused_activations() {
    let g = gpu();
    let (n, k, m) = (203usize, 1280usize, 8usize);
    let run = |name: &str, b: &[(&CuBuf, u64)], v: &[u32], gr: [u32; 3]| {
        let enc = g.begin(); g.dispatch(&enc, name, b, v, gr, [256, 1, 1]).unwrap(); g.submit(enc).unwrap() };
    // rmsnorm keeps the spread of block sizes: its weight is 1
    let (x, ones, act) = (g.upload(&acts(m * k, 9)), g.upload(&vec![1f32; k]), PqAct::alloc(&g, m * k).unwrap());
    run("pq_rmsnorm_quant2", &[(&x, 0), (&ones, 0), (&act.hi, 0), (&act.lo, 0), (&act.meta, 0)], &[k as u32, 1e-6f32.to_bits()], [m as u32, 1, 1]);
    for (ty, be) in TYPES {
        let fmt = PqFmt::of(ty).unwrap();
        let grp = [PqGroup::from_blocks(&g, fmt, &[(ty, synth::blocks(ty, n * k / be))], k, 0).unwrap()];
        let read = |b: &CuBuf| { let mut o = vec![0f32; m * n]; g.read(b, &mut o); o };
        let product = |form: &str, rows: usize| {
            let y = g.upload(&vec![7f32; m * n]);
            matmul_act(&grp, &act, (&y, 0), rows, n, false, PqPrec::Int16, &|name, b, v, gr, bl| {
                let (_, tag) = name.rsplit_once('_').unwrap();
                let (name, gr, bl) = if form.is_empty() { (name.to_string(), gr, bl) } else { (format!("pq_{form}_{tag}"), [n.div_ceil(8) as u32, 1, 1], [256, 1, 1]) };
                let enc = g.begin(); g.dispatch(&enc, &name, b, v, gr, bl)?; g.submit(enc) }).unwrap();
            read(&y)
        };
        let (gemv, line) = (product("gemv8", m), product("", 1));
        let forced = |f| { act.force.set(Some(f)); let y = product("", m); act.force.set(None); y };
        // the size of a row's terms, from the outputs' own scale
        let size = (gemv.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / gemv.len() as f64).sqrt();
        let worst = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0f64, f64::max) / size;
        let line = worst(&line[..n], &gemv[..n]);
        println!("type {ty:>2}: largest difference from pq_gemv8 over the output's rms: line {line:.1e}");
        assert!(size > 0.0 && line < 1e-4, "type {ty}: {line:.2e}");
        for f in forms(ty) {
            let d = worst(&forced(f), &gemv);
            println!("    {f:?} {d:.1e}");
            assert!(d < 1e-4, "type {ty} {f:?}: {d:.2e}");
        }
    }
}

/// The groups of a mixed weight in one launch have the bits each has in a launch of its own.
#[test]
#[ignore]
fn groups_together_equal_the_groups_alone() {
    let g = gpu();
    let k = 1280usize;
    for tys in [&[(12u32, 256usize, 70usize), (8, 32, 48)][..], &[(13, 256, 200), (14, 256, 33)], &[(23, 256, 90), (20, 32, 64), (13, 256, 130)],
                &[(8, 32, 16), (12, 256, 1), (14, 256, 40), (23, 256, 77)],
                &[(13, 256, 8200), (23, 256, 100), (8, 32, 16)]] {
        let (mut groups, mut at) = (Vec::new(), 0);
        for &(ty, be, n) in tys {
            groups.push(PqGroup::from_blocks(&g, PqFmt::of(ty).unwrap(), &[(ty, synth::blocks(ty, n * k / be))], k, at).unwrap());
            at += n;
        }
        let (x, act, ldy) = (g.upload(&acts(16 * k, 4)), PqAct::alloc(&g, 16 * k).unwrap(), at + 5);
        act.wide.set(true);
        for accum in [false, true] {
            for m in [1usize, 2, 5, 8, 9, 13, 16] {
                let run = |parts: &[&[PqGroup]]| {
                    let yd = g.upload(&vec![0.25f32; m * ldy]);
                    for p in parts { go(&g, p, &x, &act, &yd, m, ldy, accum); }
                    let mut o = vec![0f32; m * ldy];
                    g.read(&yd, &mut o);
                    o.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                };
                let alone: Vec<&[PqGroup]> = groups.chunks(1).collect();
                let want = run(&alone);
                for form in [None, Some(FEW), Some(FEW_WIDE), Some(WIDE16), Some(WIDE16L)].into_iter().filter(|f| m <= 8 || f.is_none_or(|f| f != FEW && f != FEW_WIDE)) {
                    act.force.set(form);
                    assert!(run(&[&groups]) == want, "{tys:?} M={m} accum={accum} {form:?}");
                }
                act.force.set(None);
            }
        }
    }
}

/// What a narrow group costs beside a wide one: together and one after the other.
#[test]
#[ignore]
fn groups_speed() {
    let g = gpu();
    let k = 5120usize;
    for (a, b) in [((13u32, 256usize, 14848usize), (8u32, 32usize, 64usize)), ((23, 256, 14848), (8, 32, 64)), ((12, 256, 17408), (13, 256, 17408)), ((23, 256, 17408), (13, 256, 17408)),
                   ((13, 256, 10240), (23, 256, 6144)), ((23, 256, 10240), (13, 256, 6144)), ((23, 256, 17408), (12, 256, 17408))] {
        let mk = |(ty, be, n): (u32, usize, usize), at| PqGroup::from_blocks(&g, PqFmt::of(ty).unwrap(), &[(ty, synth::blocks(ty, n * k / be))], k, at).unwrap();
        let grp = [mk(a, 0), mk(b, a.2)];
        let ldy = a.2 + b.2;
        let (xd, yd, act) = (g.upload(&acts(16 * k, 3)), g.upload(&vec![0f32; 16 * ldy]), PqAct::alloc(&g, 16 * k).unwrap());
        act.wide.set(true);
        let time = |parts: &[&[PqGroup]], m: usize| {
            let once = || for p in parts { go(&g, p, &xd, &act, &yd, m, ldy, false); };
            once();
            let ev: Vec<_> = (0..60).map(|_| { let e = g.record_event().unwrap(); once(); (e, g.record_event().unwrap()) }).collect();
            g.sync().unwrap();
            ev.iter().map(|(a, b)| g.elapsed_ms(a, b).unwrap()).fold(f64::MAX, f64::min)
        };
        for (f, m) in [(FEW, 4), (FEW, 8), (FEW_WIDE, 4), (FEW_WIDE, 8), (WIDE16, 9), (WIDE16, 16), (WIDE16L, 9), (WIDE16L, 16)] {
            act.force.set(Some(f));
            println!("{f:?} {:.4} ms at {m} rows", time(&[&grp], m));
        }
        act.force.set(None);
        for m in [1, 2, 4, 8] { println!("{a:?} + {b:?}, {m} rows: together {:.4} ms, in turn {:.4} ms", time(&[&grp], m), time(&[&grp[..1], &grp[1..]], m)); }
    }
}

/// Launch times over the row counts, on the shapes of a 5120-wide model.
#[test]
#[ignore]
fn speed() {
    let g = gpu();
    for (ty, be) in &TYPES[..6] {
        for (n, k) in [(34816usize, 5120usize), (14848, 5120), (6144, 5120), (5120, 17408), (5120, 6144)] {
            let raw = synth::blocks(*ty, n * k / be);
            let bytes = raw.len() as f64;
            let grp = vec![PqGroup::from_blocks(&g, PqFmt::of(*ty).unwrap(), &[(*ty, raw)], k, 0).unwrap()];
            let (xd, yd, act) = (g.upload(&acts(16 * k, 3)), g.upload(&vec![0f32; 16 * n]), PqAct::alloc(&g, 16 * k).unwrap());
            act.wide.set(true);
            let time = |m: usize| {
                go(&g, &grp, &xd, &act, &yd, m, n, false);
                g.sync().unwrap();
                let ev: Vec<_> = (0..60).map(|_| { let a = g.record_event().unwrap(); go(&g, &grp, &xd, &act, &yd, m, n, false); (a, g.record_event().unwrap()) }).collect();
                g.sync().unwrap();
                ev.iter().map(|(a, b)| g.elapsed_ms(a, b).unwrap()).fold(f64::MAX, f64::min)
            };
            let t: Vec<String> = [1usize, 2, 4, 8, 9, 12, 16].iter().map(|&m| format!("{:.3}", time(m))).collect();
            let one = time(1);
            let mut by_form = String::new();
            for (f, ms) in [(FEW, &[2usize, 4, 8][..]), (FEW_WIDE, &[2, 4, 8]), (WIDE16, &[8, 9, 12, 16]), (WIDE16L, &[8, 9, 12, 16])] {
                if !forms(*ty).contains(&f) { continue; }
                act.force.set(Some(f));
                let v: Vec<String> = ms.iter().map(|&m| format!("{:.3}", time(m))).collect();
                by_form += &format!(" | {:?} {ms:?} {}", f, v.join(" "));
            }
            act.force.set(None);
            println!("{by_form}");
            println!("type {ty:>2} [{n}x{k}]: one row {one:.3} ms = {:.0} GB/s | 1/2/4/8/9/12/16 rows {} ms", bytes / one / 1e6, t.join(" "));
        }
    }
}

/// Two rows in the structure of one row (`pq_line2_`) against the tensor-core forms and the rows alone, on the
/// real weights of a file (`OJAS_Q4_GGUF`, layers `OJAS_Q4_LAYERS`, "0,3"): the input and output projections of the state-space layers
/// and the query, key, value and output projections of the others, for 20 random inputs.
#[test]
#[ignore]
fn few_rows_in_line_keep_the_bits_on_real_weights() {
    use ojas_cuda::pq::set_line_few;
    let Ok(path) = std::env::var("OJAS_Q4_GGUF") else { println!("no OJAS_Q4_GGUF: not run"); return };
    let mut f = ojas_formats::gguf::Gguf::open(&path).unwrap();
    let g = gpu();
    for l in std::env::var("OJAS_Q4_LAYERS").unwrap_or("0,3".into()).split(',') {
        let name = |s: &str| format!("blk.{l}.{s}.weight");
        let sets: Vec<Vec<String>> = if f.tensors.contains_key(&name("ssm_out")) {
            vec![vec![name("attn_qkv_gate"), name("ssm_beta_alpha")], vec![name("ssm_out")]]
        } else {
            vec![vec![name("attn_q"), name("attn_k"), name("attn_v")], vec![name("attn_output")]]
        };
        for names in sets {
            let grp = PqGroup::load(&g, &mut f, &names).unwrap().expect("a planar form");
            let (k, n): (usize, usize) = (grp[0].k, grp.iter().map(|p| p.n).sum());
            let act = PqAct::alloc(&g, 16 * k).unwrap();
            for seed in 1..=20u32 {
                let x = acts(8 * k, seed);
                for accum in [false, true] {
                    let run = |m: usize, on: bool, from: usize| {
                        set_line_few(Some(on));
                        let (xd, yd) = (g.upload(&x[from * k..(from + m) * k]), g.upload(&vec![0.25f32; m * n]));
                        go(&g, &grp, &xd, &act, &yd, m, n, accum);
                        let mut o = vec![0f32; m * n];
                        g.read(&yd, &mut o);
                        o.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    };
                    let alone: Vec<Vec<u32>> = (0..4).map(|r| run(1, false, r)).collect();
                    for m in 2..=4usize {
                        let (tiles, line) = (run(m, false, 0), run(m, true, 0));
                        for r in 0..m {
                            assert!(tiles[r * n..(r + 1) * n] == alone[r][..], "{names:?} tiles, m {m} row {r}");
                            assert!(line[r * n..(r + 1) * n] == alone[r][..], "{names:?} in-line, m {m} row {r} seed {seed} accum {accum}");
                        }
                    }
                }
            }
            println!("layer {l} {names:?}: [{n} x {k}] same bits");
        }
    }
    set_line_few(None);
}
