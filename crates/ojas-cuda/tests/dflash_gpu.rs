//! The draft model's kernels against plain loops on random data (needs a card, no model), and what
//! it reads of a real target:
//! `flock /tmp/ojas-gpu.lock cargo test --release -p ojas-cuda --test dflash_gpu -- --ignored`
use ojas_core::{KernelRuntime, Model};
use ojas_cuda::{CuBuf, CudaGpu};

fn rnd(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761) | 1;
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s as f32 / u32::MAX as f32) * 2.0 - 1.0 }).collect()
}
struct T(CudaGpu);
impl T {
    fn f(&self, v: &[f32]) -> CuBuf { self.0.upload_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap() }
    fn u(&self, v: &[u32]) -> CuBuf { self.0.upload_bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap() }
    fn h(&self, v: &[f32]) -> CuBuf { self.0.upload_bytes(&v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect::<Vec<_>>()).unwrap() }
    fn raw(&self, b: &CuBuf, n: usize) -> Vec<u8> { let mut v = vec![0; n]; self.0.read_bytes(b, 0, &mut v).unwrap(); v }
    fn rf(&self, b: &CuBuf, n: usize) -> Vec<f32> { self.raw(b, 4 * n).chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }
    fn ru(&self, b: &CuBuf, n: usize) -> Vec<u32> { self.raw(b, 4 * n).chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }
    fn rh(&self, b: &CuBuf, n: usize) -> Vec<f32> { self.raw(b, 2 * n).chunks(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect() }
    fn k(&self, n: &str, b: &[(&CuBuf, u64)], c: &[u32], g: [u32; 3], t: u32) { let e = self.0.begin(); self.0.dispatch(&e, n, b, c, g, [t, 1, 1]).unwrap(); self.0.submit(e).unwrap(); }
}
fn near(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len());
    let w = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(w < tol, "{what}: off by {w}");
}

#[test]
#[ignore = "needs a CUDA device"]
fn draft_kernels_match_plain_loops() {
    let mut gpu = CudaGpu::new(0).unwrap();
    for f in ["dflash", "qwen35"] { gpu.ensure_family(f).unwrap(); }
    let t = T(gpu);
    // the ring: three rows from position 6 of a ring of 8, tap 1 of 2
    let (x, ring) = (rnd(3 * 512, 1), t.f(&vec![0.0; 8 * 2 * 512]));
    t.k("dflash_tap", &[(&t.f(&x), 0), (&ring, 0), (&t.u(&[6, 9]), 0)], &[512, 3, 1, 2, 8], [6, 1, 1], 256);
    let r = t.rf(&ring, 8 * 2 * 512);
    for (i, row) in [6, 7, 0].iter().enumerate() { assert_eq!(r[(row * 2 + 1) * 512..][..512], x[i * 512..][..512]); }
    assert!(r[..512].iter().all(|v| *v == 0.0));

    // heads: 5 rows of [junk 64 | 8 heads of 128], position 1000, cache row 3
    let (m, wide, w) = (5usize, 64 + 1024, rnd(128, 2).iter().map(|v| v + 2.0).collect::<Vec<_>>());
    let src = rnd(m * wide, 3);
    let (dst, cache) = (t.f(&vec![0.0; m * 1024]), t.h(&vec![0.0; 8 * 1024]));
    let heads = |flags: u32| t.k("dflash_heads", &[(&t.f(&src), 0), (&t.f(&w), 0), (&t.u(&[1000, 3]), 0), (&dst, 0), (&cache, 0)],
        &[m as u32, wide as u32, 64, 8, 128, 1e7f32.to_bits(), 1e-6f32.to_bits(), flags], [10, 1, 1], 128);
    let mut want = Vec::new();
    for g in 0..m * 8 {
        let s = &src[g / 8 * wide + 64 + g % 8 * 128..][..128];
        let inv = 1.0 / (s.iter().map(|v| v * v).sum::<f32>() / 128.0 + 1e-6).sqrt();
        let n: Vec<f32> = s.iter().zip(&w).map(|(a, b)| a * b * inv).collect();
        let rot = |j: usize| ((1000 + g / 8) as f64 * 1e7f64.powf(-(j as f64) / 64.0)).sin_cos();
        want.extend((0..64).map(|j| { let (s, c) = rot(j); n[j] * c as f32 - n[j + 64] * s as f32 }));
        want.extend((0..64).map(|j| { let (s, c) = rot(j); n[j] * s as f32 + n[j + 64] * c as f32 }));
    }
    heads(1);
    near(&t.rf(&dst, m * 1024), &want, 2e-3, "turned heads");
    heads(3);
    near(&t.rh(&cache, 8 * 1024)[3 * 1024..], &want, 4e-3, "cached heads");
    heads(2);
    let plain: Vec<f32> = (0..m).flat_map(|r| src[r * wide + 64..][..1024].to_vec()).collect();
    near(&t.rh(&cache, 8 * 1024)[3 * 1024..], &plain, 1e-3, "cached values");

    // both sides of the convolution
    let (d, gr, m) = (512usize, 32usize, 8usize);
    let (x, e, base, y0) = (rnd(m * d, 4), rnd(m * 4 * gr, 5), rnd(4 * d, 6), rnd(m * d, 7));
    for side in 0..2 {
        let y = t.f(&y0);
        t.k("dflash_conv", &[(&t.f(&x), 0), (&t.f(&e), 0), (&t.f(&base), 0), (&y, 0)], &[d as u32, 16, m as u32, side as u32, side as u32], [16, 1, 1], 256);
        let want: Vec<f32> = (0..m * d).map(|i| {
            let (r, c) = (i / d, i % d);
            let s: f32 = (0..=r.min(1)).map(|o| (base[(side * 2 + o) * d + c] + e[(r * 4 + side * 2 + o) * gr + c / 16]) * x[i - o * d]).sum();
            if side == 1 { y0[i] + s } else { s }
        }).collect();
        near(&t.rf(&y, m * d), &want, 1e-5, "convolution");
    }

    // attention: 8 rows of 32 heads over 300 keys, everything visible, in one split and in two
    let (keys, rows) = (300usize, 8usize);
    let (q, k, v) = (rnd(rows * 4096, 8), rnd(keys * 1024, 9), rnd(keys * 1024, 10));
    let half = |v: &[f32]| v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect::<Vec<_>>();
    let (kh, vh) = (half(&k), half(&v));
    let mut want = vec![0f32; rows * 4096];
    for i in 0..rows * 32 {
        let at = i % 32 / 4 * 128;
        let s: Vec<f32> = (0..keys).map(|p| (0..128).map(|c| q[i * 128 + c] * kh[p * 1024 + at + c]).sum::<f32>() / 128f32.sqrt()).collect();
        let z: f32 = s.iter().map(|v| v.exp()).sum();
        for (p, s) in s.iter().enumerate() { for c in 0..128 { want[i * 128 + c] += s.exp() / z * vh[p * 1024 + at + c]; } }
    }
    for split in [1u32, 2] {
        let (out, po, pml) = (t.f(&vec![0.0; rows * 4096]), t.f(&vec![0.0; 2 * rows * 4096]), t.f(&vec![0.0; 4 * rows * 32]));
        t.k("q35_attn_128_h", &[(&t.f(&q), 0), (&t.h(&k), 0), (&t.h(&v), 0), (&out, 0), (&po, 0), (&pml, 0), (&t.u(&[292, 300]), 0)],
            &[1024, 8, 4, 32, if split == 1 { 300 } else { 256 }, 0, (1.0 / 128f32.sqrt()).to_bits()], [1, 8, split], 128);
        if split > 1 { t.k("q35_attn_merge", &[(&po, 0), (&pml, 0), (&out, 0)], &[128, 32, 8, split], [256, 1, 1], 128); }
        near(&t.rf(&out, rows * 4096), &want, 1e-4, "attention");
    }

    // the largest 16 of 65536 + 100 columns in three rows, ties included, then the path
    let (n, rows) = (65636usize, 3usize);
    let mut l = rnd(rows * n, 11);
    for r in 0..rows { for c in [9, 70, 65635] { l[r * n + c] = 2.0 + r as f32; } }
    let pieces = n.div_ceil(2048);
    let (av, ai) = (t.f(&vec![0.0; rows * pieces * 16]), t.u(&vec![0; rows * pieces * 16]));
    let (bv, bi) = (t.f(&vec![0.0; 48]), t.u(&vec![0; 48]));
    t.k("dflash_top", &[(&t.f(&l), 0), (&ai, 0), (&av, 0), (&ai, 0)], &[n as u32, n as u32, 16, 0, n as u32, 0], [pieces as u32, 3, 1], 256);
    let left = (pieces * 16) as u32;
    t.k("dflash_top", &[(&av, 0), (&ai, 0), (&bv, 0), (&bi, 0)], &[left, left, 16, 1, 0, 0], [1, 3, 1], 256);
    let mut cands = Vec::new();
    for r in 0..rows {
        let mut by: Vec<u32> = (0..n as u32).collect();
        by.sort_by(|&a, &b| l[r * n + b as usize].total_cmp(&l[r * n + a as usize]).then(a.cmp(&b)));
        cands.push(by[..16].to_vec());
    }
    assert_eq!(t.ru(&bi, 48), cands.concat());
    // columns that stand for tokens further on: the short head's last ones
    let (fv, fi) = (t.f(&vec![0.0; 48]), t.u(&vec![0; 48]));
    t.k("dflash_top", &[(&t.f(&l), 0), (&ai, 0), (&av, 0), (&ai, 0)], &[n as u32, n as u32, 16, 0, 60000, 1000], [pieces as u32, 3, 1], 256);
    t.k("dflash_top", &[(&av, 0), (&ai, 0), (&fv, 0), (&fi, 0)], &[left, left, 16, 1, 0, 0], [1, 3, 1], 256);
    assert_eq!(t.ru(&fi, 48), cands.concat().iter().map(|&c| if c < 60000 { c } else { c + 1000 }).collect::<Vec<_>>());
    let vals: Vec<f32> = cands.iter().enumerate().flat_map(|(r, c)| c.iter().map(|&i| l[r * n + i as usize]).collect::<Vec<_>>()).collect();
    assert_eq!(t.rf(&bv, 48), vals);
    let (z, prev, next) = (rnd(rows * 256, 12), half(&rnd(n * 256, 13)), half(&rnd(n * 256, 14)));
    let (ids, prob, score) = (t.u(&[77, 0, 0, 0]), t.f(&[0.0; 3]), t.f(&[0.0; 48]));
    t.k("dflash_select", &[(&bv, 0), (&bi, 0), (&t.f(&z), 0), (&t.h(&prev), 0), (&t.h(&next), 0), (&ids, 0), (&prob, 0), (&score, 0)], &[3, 16], [1, 1, 1], 256);
    let (mut token, mut path, mut scores, mut probs) = (77usize, vec![77u32], Vec::new(), Vec::new());
    for r in 0..rows {
        let s: Vec<f32> = cands[r].iter().map(|&c| l[r * n + c as usize] + (0..256).map(|i| prev[token * 256 + i] * z[r * 256 + i] * next[c as usize * 256 + i]).sum::<f32>()).collect();
        let b = (0..16).fold(0, |b, i| if s[i] > s[b] { i } else { b });
        probs.push(1.0 / s.iter().map(|v| (v - s[b]).exp()).sum::<f32>());
        token = cands[r][b] as usize;
        path.push(token as u32);
        scores.extend(s);
    }
    assert_eq!(t.ru(&ids, 4), path);
    near(&t.rf(&score, 48), &scores, 1e-4, "scores");
    near(&t.rf(&prob, 3), &probs, 1e-4, "confidences");
}

/// The launches of a draft block that do the work of several give what those give, up to the order
/// of their sums.
#[test]
#[ignore = "needs a CUDA device"]
fn joined_draft_kernels_match_the_single_ones() {
    use ojas_cuda::pq::{matmul_act, matmul_parts, PqAct, PqFmt, PqGroup, PqPrec};
    let mut gpu = CudaGpu::new(0).unwrap();
    for f in ["dflash", "qwen35", "pq", "pq_few", "pq_wide", "ops"] { gpu.ensure_family(f).unwrap(); }
    let t = T(gpu);
    let (d, m, grp, eps) = (2560usize, 11usize, 16usize, 1e-6f32.to_bits());
    let (du, mu) = (d as u32, m as u32);
    // activations as numbers: q * s
    let values = |a: &PqAct, n: usize| -> Vec<f32> {
        let (hi, lo, meta) = (t.raw(&a.hi, n), t.raw(&a.lo, n), t.rf(&a.meta, n / 16));
        (0..n).map(|i| { let b = i / 32; (256.0 * (hi[i] as i8) as f32 + (lo[i] as i8) as f32) * meta[b / 8 * 16 + b % 8] }).collect()
    };
    let quant = |x: &CuBuf, n: usize| { let a = PqAct::alloc(&t.0, n).unwrap(); t.k("pq_quant2", &[(x, 0), (&a.hi, 0), (&a.lo, 0), (&a.meta, 0)], &[n as u32], [n.div_ceil(8192) as u32, 1, 1], 256); a };
    let sums = |b: &CuBuf, parts: usize, n: usize| -> Vec<f32> { let v = t.rf(b, parts * n); (0..n).map(|i| (0..parts).map(|z| v[z * n + i]).sum()).collect() };
    let (x, y, e) = (rnd(m * d, 1), rnd(2 * m * d, 2), rnd(4 * m * 4 * d / grp, 3));
    let (base, w) = (t.f(&rnd(4 * d, 4)), t.f(&rnd(d, 5)));
    let (yb, eb) = (t.f(&y), t.f(&e));
    let (y1, e1) = (t.f(&sums(&yb, 2, m * d)), t.f(&sums(&eb, 4, m * 4 * d / grp)));
    // the taps, the norm, and its result quantised
    let (xa, xb, ha, hb) = (t.f(&x), t.f(&x), t.f(&vec![0.0; m * d]), t.f(&vec![0.0; m * d]));
    let conv = |x: &CuBuf, y: &CuBuf, side: u32| t.k("dflash_conv", &[(x, 0), (&e1, 0), (&base, 0), (y, 0)], &[du, grp as u32, mu, side, side], [(m * d).div_ceil(256) as u32, 1, 1], 256);
    let got = PqAct::alloc(&t.0, m * d).unwrap();
    let to = [(&got.hi, 0), (&got.lo, 0), (&got.meta, 0)];
    conv(&y1, &xa, 1);
    t.k("rmsnorm_m", &[(&xa, 0), (&w, 0), (&ha, 0)], &[du, eps], [mu, 1, 1], 256);
    t.k("dflash_norm", &[(&xb, 0), (&yb, 0), (&eb, 0), (&base, 0), (&w, 0), (&hb, 0), to[0], to[1], to[2]], &[du, grp as u32, mu, 2, 4, eps, 1, mu], [mu, 1, 1], 320);
    near(&t.rf(&xb, m * d), &t.rf(&xa, m * d), 1e-4, "x with the taps");
    near(&t.rf(&hb, m * d), &t.rf(&ha, m * d), 1e-5, "the norm");
    near(&values(&got, m * d), &values(&quant(&ha, m * d), m * d), 2e-4, "the norm, quantised");
    // the taps before a product
    let c = t.f(&vec![0.0; m * d]);
    conv(&ha, &c, 0);
    t.k("dflash_conv_quant", &[(&ha, 0), (&eb, 0), (&base, 0), to[0], to[1], to[2]], &[du, grp as u32, mu, 4, mu], [(m * d).div_ceil(1024) as u32, 1, 1], 256);
    near(&values(&got, m * d), &values(&quant(&c, m * d), m * d), 1e-3, "the taps, quantised");
    // heads: 16 | 4 | 4 of 128
    let (src, qw, kw, ctl) = (t.f(&rnd(m * 3072, 6)), t.f(&rnd(128, 7)), t.f(&rnd(128, 8)), t.u(&[1000, 3]));
    let z = || t.f(&vec![0.0; 20 * 2048]);
    let (qa, ka, va, qb, kb, vb) = (z(), z(), z(), z(), z(), z());
    let th = 1e7f32.to_bits();
    for (w, col, heads, flags, c) in [(&qw, 0u32, 16u32, 1u32, &ka), (&kw, 2048, 4, 3, &ka), (&kw, 2560, 4, 2, &va)] {
        t.k("dflash_heads", &[(&src, 0), (w, 0), (&ctl, 0), (&qa, 0), (c, 0)], &[mu, 3072, col, heads, 128, th, eps, flags], [(mu * heads).div_ceil(4), 1, 1], 128);
    }
    t.k("dflash_qkv", &[(&src, 0), (&qw, 0), (&kw, 0), (&ctl, 0), (&qb, 0), (&kb, 0), (&vb, 0)], &[mu, 3072, 16, 4, 128, th, eps], [(mu * 24).div_ceil(4), 1, 1], 128);
    for (a, b) in [(&qa, &qb), (&ka, &kb), (&va, &vb)] { assert!(t.raw(a, 4 * 20 * 2048) == t.raw(b, 4 * 20 * 2048), "heads"); }
    // splits of the keys, one of them empty
    let po = t.f(&rnd(3 * m * 16 * 128, 9));
    let pml = t.f(&(0..3 * m * 16).flat_map(|i| if i / (m * 16) == 2 { [-1e30, 0.0] } else { [(i % 7) as f32, 1.0 + (i % 3) as f32] }).collect::<Vec<_>>());
    t.k("q35_attn_merge", &[(&po, 0), (&pml, 0), (&qa, 0)], &[128, 16, mu, 3], [mu * 16, 1, 1], 128);
    t.k("dflash_merge_quant", &[(&po, 0), (&pml, 0), to[0], to[1], to[2]], &[16, mu, 3], [mu * 2, 1, 1], 256);
    near(&values(&got, m * 2048), &values(&quant(&qa, m * 2048), m * 2048), 1e-4, "merged splits");
    // a product in parts
    for ty in [12u32, 13, 14, 23, 20, 8] {
        let (k, n, per) = (2048usize, 203usize, if matches!(ty, 20 | 8) { 32 } else { 256 });
        let g = [PqGroup::from_blocks(&t.0, PqFmt::of(ty).unwrap(), &[(ty, ojas_formats::synth::blocks(ty, n * k / per))], k, 0).unwrap()];
        let a = quant(&t.f(&rnd(m * k, 10)), m * k);
        a.wide.set(true);
        let (one, many) = (t.f(&vec![0.0; m * n]), t.f(&vec![0.0; 4 * m * n]));
        let run = |name: &str, b: &[(&CuBuf, u64)], c: &[u32], g: [u32; 3], bl: [u32; 3]| { t.k(name, b, c, g, bl[0]); Ok(()) };
        matmul_act(&g, &a, (&one, 0), m, n, false, PqPrec::Int16, &run).unwrap();
        let one = t.rf(&one, m * n);
        let size = one.iter().map(|v| v.abs()).fold(0f32, f32::max);
        for parts in [2, 4] {
            matmul_parts(&g[0], &a, (&many, 0), m, parts, &run).unwrap();
            near(&sums(&many, parts, m * n), &one, 1e-5 * size, &format!("type {ty} in {parts} parts"));
        }
    }
}

/// The layer outputs the draft model reads are kept for every row of a prompt, whichever way its
/// chunk goes through the layers: chunks past 64 rows take a gated product of their own.
/// Needs `OJAS_TEST_QWEN35` and its draft model, `OJAS_TEST_DFLASH`.
#[test]
#[ignore]
fn long_chunks_keep_the_taps() {
    let (Ok(target), Ok(draft)) = (std::env::var("OJAS_TEST_QWEN35"), std::env::var("OJAS_TEST_DFLASH")) else {
        eprintln!("OJAS_TEST_QWEN35 or OJAS_TEST_DFLASH not set: skipped");
        return;
    };
    let open = |p: &str| ojas_formats::gguf::Gguf::open(p).unwrap();
    let mut m = ojas_cuda::CudaSsm::load_with(&mut open(&target), ojas_cuda::CudaSsmOpts { context: 1024, draft_block: false, ..Default::default() }).unwrap();
    m.attach_dflash(&mut open(&draft)).unwrap();
    let ids: Vec<u32> = (0..256u32).map(|i| 1000 + i * 7919 % 50000).collect();
    let taps = |chunk: usize| {
        for (i, part) in ids.chunks(chunk).enumerate() { m.prefill(part, i * chunk); }
        m.dflash_taps(0..ids.len()).unwrap()
    };
    // the short chunks last: rows the long ones left out would still be zero
    let (long, short) = (taps(256), taps(32));
    let row = long.len() / ids.len();
    for (r, (a, b)) in long.chunks(row).zip(short.chunks(row)).enumerate() {
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
        let cos = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        assert!(cos > 0.98, "row {r}: the kept outputs of the two prefills agree to {cos}");
    }
}

/// The same layer outputs are kept by plain steps and by verifies of up to eight and up to sixteen
/// rows, taken in part or whole, to the bit; and they are what a prefill keeps.
/// Needs `OJAS_TEST_QWEN35` and its draft model, `OJAS_TEST_DFLASH`.
#[test]
#[ignore]
fn steps_and_verifies_keep_the_taps() {
    let (Ok(target), Ok(draft)) = (std::env::var("OJAS_TEST_QWEN35"), std::env::var("OJAS_TEST_DFLASH")) else {
        eprintln!("OJAS_TEST_QWEN35 or OJAS_TEST_DFLASH not set: skipped");
        return;
    };
    let open = |p: &str| ojas_formats::gguf::Gguf::open(p).unwrap();
    let mut m = ojas_cuda::CudaSsm::load_with(&mut open(&target), ojas_cuda::CudaSsmOpts { context: 1024, draft_block: false, ..Default::default() }).unwrap();
    m.attach_dflash(&mut open(&draft)).unwrap();
    const N: usize = 96;
    let ids: Vec<u32> = (0..N as u32 + 16).map(|i| 1000 + i * 7919 % 50000).collect();
    // another text goes through first, so that a row left out holds that one's outputs
    let other: Vec<u32> = ids.iter().map(|t| t + 1).collect();
    let taps = |feed: &dyn Fn()| {
        m.reset();
        m.prefill(&other, 0);
        m.reset();
        feed();
        m.dflash_taps(0..N).unwrap()
    };
    let plain = taps(&|| for i in 0..N { m.decode_id(ids[i], i).unwrap(); });
    let row = plain.len() / N;
    for most in [8usize, 16] {
        let got = taps(&|| {
            let (mut at, mut i) = (0, 0);
            while at < N {
                let rows = 2 + i * 5 % (most - 1);
                let keep = if i % 3 == 0 { rows } else { 1 + i * 7 % rows };
                let mut fed = ids[at..at + rows].to_vec();
                for t in &mut fed[keep..] { *t += 1; }
                m.verify_ids(&fed, at).unwrap();
                (at, i) = (at + keep, i + 1);
            }
        });
        for (r, (a, b)) in plain.chunks(row).zip(got.chunks(row)).enumerate() {
            assert!(a.iter().any(|v| *v != 0.0) && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "row {r}: verifies of up to {most} rows keep other outputs than steps do");
        }
    }
    let chunk = taps(&|| m.prefill(&ids[..N], 0));
    for (r, (a, b)) in plain.chunks(row).zip(chunk.chunks(row)).enumerate() {
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
        let cos = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        assert!(cos > 0.98, "row {r}: the kept outputs of steps and of a prefill agree to {cos}");
    }
}
