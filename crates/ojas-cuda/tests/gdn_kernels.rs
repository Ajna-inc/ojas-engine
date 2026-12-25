//! The sixteen-token gated-DeltaNet kernels (`kernels::gdn`) against an f64 recurrence and
//! against the token-by-token kernels they stand in for.
//! GPU-only: `cargo test --release -p ojas-cuda --test gdn_kernels -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::kernels::gdn::COEF;
use ojas_cuda::{CuBuf, CudaGpu};

const S: usize = 128;

fn noise(seed: u32) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    move || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 22) as f32) - 1.0 }
}

fn read(g: &CudaGpu, b: &CuBuf, n: usize) -> Vec<f32> { let mut v = vec![0f32; n]; g.read(b, &mut v); v }
fn words(v: &[u32]) -> Vec<f32> { v.iter().map(|x| f32::from_bits(*x)).collect() }

/// Largest and root-mean-square difference. The largest is relative to its row of 128 (its root
/// mean square, or that of all rows where the row is smaller): the first rows, read out of a
/// random state, are ten times the later ones. The other is relative to all rows.
fn err(got: &[f32], want: &[f64]) -> (f64, f64) {
    let rms = |w: &[f64]| (w.iter().map(|w| w * w).sum::<f64>() / w.len() as f64).sqrt();
    let (all, mut mx, mut sq) = (rms(want), 0f64, 0f64);
    for (got, want) in got.chunks(S).zip(want.chunks(S)) {
        let row = rms(want).max(all);
        for (a, b) in got.iter().zip(want) { let e = (*a as f64 - b).abs(); mx = mx.max(e / row); sq += e * e; }
    }
    (mx, (sq / want.len() as f64).sqrt() / all)
}

#[test]
#[ignore = "needs a CUDA device"]
fn recurrence_matches_f64() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    for f in ["ssm", "gdn"] { g.ensure_family(f).unwrap(); }
    for (hk, hv, runs) in [(2usize, 4usize, vec![1usize]), (3, 3, vec![16]), (2, 6, vec![100]), (4, 8, vec![33, 16, 5, 48]), (2, 4, vec![512])] {
        let (m, ch, eps) = (runs.iter().sum::<usize>(), (2 * hk + hv) * S, 1e-6f32);
        let slots = runs.len() + 1;
        let sf = hv * S * S + 64;                       // a gap between slots must stay as it is
        let mut r = noise((m * hv) as u32);
        let mut st: Vec<f32> = (0..slots * sf).map(|_| r() * 0.5).collect();
        // correlated keys, as neighbouring tokens have, make the triangular systems full
        let mut qkv = vec![0f32; m * ch];
        for t in 0..m { for c in 0..ch { qkv[t * ch + c] = r() + if t > 0 && c < 2 * hk * S { 0.8 * qkv[(t - 1) * ch + c] } else { 0.0 }; } }
        let al: Vec<f32> = (0..m * hv).map(|_| -0.3 * (r() + 1.0).powi(3)).collect();
        let be: Vec<f32> = (0..m * hv).map(|_| 0.5 + 0.499 * r()).collect();
        let mut segs = Vec::new();
        let mut r0 = 0;
        for (i, n) in runs.iter().enumerate() { segs.extend([7u32, 7 + *n as u32, (runs.len() - i) as u32, r0 as u32]); r0 += n; }

        let (dq, da, db, dseg) = (g.upload(&qkv), g.upload(&al), g.upload(&be), g.upload(&words(&segs)));
        let long = *runs.iter().max().unwrap();
        let coef = g.upload(&vec![0f32; (m / 16 + runs.len() + 1) * hv * COEF]);
        let (s1, o1) = (g.upload(&st), g.upload(&vec![0f32; m * hv * S]));
        let (s2, o2) = (g.upload(&st), g.upload(&vec![0f32; m * hv * S]));
        let k = |fam: &str, n: &str, b: &[(&CuBuf, u64)], c: &[u32], gr: [u32; 3], bl: u32| {
            let f = g.pipeline(ojas_cuda::kernels::family_source(fam).unwrap(), n).unwrap();
            g.dispatch_pipeline(&f, b, c, gr, [bl, 1, 1], 0).unwrap();
        };
        let u = |v: usize| v as u32;
        k("gdn", "gdn_prep", &[(&dq, 0), (&da, 0), (&db, 0), (&coef, 0), (&dseg, 0)], &[u(S), u(hk), u(hv), u(ch), eps.to_bits()],
          [u((long.div_ceil(16) * hv).div_ceil(4)), 1, u(runs.len())], 128);
        k("gdn", "gdn_run", &[(&s1, 0), (&dq, 0), (&coef, 0), (&o1, 0), (&dseg, 0)], &[u(S), u(hk), u(hv), u(ch), u(sf)],
          [u(S / 32), u(hv), u(runs.len())], 64);
        k("ssm", "deltanet_fused", &[(&s2, 0), (&dq, 0), (&da, 0), (&db, 0), (&o2, 0), (&dseg, 0)], &[u(S), u(hk), u(hv), u(ch), u(sf), eps.to_bits()],
          [u(S / 16), u(hv), u(runs.len())], 128);
        let (s3, o3) = (g.upload(&st), g.upload(&vec![0f32; m * hv * S]));
        // last: it leaves its own form of K and Q in the rows
        k("gdn", "gdn_prep_h", &[(&dq, 0), (&da, 0), (&db, 0), (&coef, 0), (&dseg, 0)], &[u(S), u(hk), u(hv), u(ch), eps.to_bits()],
          [u((long.div_ceil(16) * hk).div_ceil(4)), 1, u(runs.len())], 128);
        k("gdn", "gdn_run_h", &[(&s3, 0), (&dq, 0), (&coef, 0), (&o3, 0), (&dseg, 0)], &[u(S), u(hk), u(hv), u(ch), u(sf)],
          [u(S / 32), u(hv), u(runs.len())], 64);

        let (mut want, mut state) = (vec![0f64; m * hv * S], st.iter().map(|x| *x as f64).collect::<Vec<_>>());
        let mut r0 = 0;
        for (i, n) in runs.iter().enumerate() {
            for h in 0..hv {
                let sb = &mut state[(runs.len() - i) * sf + h * S * S..][..S * S];
                for t in r0..r0 + n {
                    let row = &qkv[t * ch..][..ch];
                    let unit = |v: &[f32], sc: f64| -> Vec<f64> {
                        let n = (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() + eps as f64).sqrt();
                        v.iter().map(|x| *x as f64 / n * sc).collect()
                    };
                    let (q, kk) = (unit(&row[(h % hk) * S..][..S], (S as f64).powf(-0.5)), unit(&row[(hk + h % hk) * S..][..S], 1.0));
                    let (dec, b) = ((al[t * hv + h] as f64).exp(), be[t * hv + h] as f64);
                    for c in 0..S {
                        let col = &mut sb[c * S..][..S];
                        let sk: f64 = col.iter().zip(&kk).map(|(s, k)| s * dec * k).sum();
                        let d = (row[2 * hk * S + h * S + c] as f64 - sk) * b;
                        for (s, k) in col.iter_mut().zip(&kk) { *s = *s * dec + k * d; }
                        want[t * hv * S + h * S + c] = col.iter().zip(&q).map(|(s, q)| s * q).sum();
                    }
                }
            }
            r0 += n;
        }
        let (e1, e2) = (err(&read(&g, &o1, m * hv * S), &want), err(&read(&g, &o2, m * hv * S), &want));
        let (t1, t2) = (err(&read(&g, &s1, st.len()), &state), err(&read(&g, &s2, st.len()), &state));
        println!("runs {runs:?} heads {hk}/{hv}: output max/rms error {:.1e}/{:.1e} (token by token {:.1e}/{:.1e}), state {:.1e}/{:.1e} ({:.1e}/{:.1e})",
                 e1.0, e1.1, e2.0, e2.1, t1.0, t1.1, t2.0, t2.1);
        assert!(e1.0 < 2e-5 && e1.1 < 2e-6 && t1.0 < 2e-5, "runs {runs:?}: errors {e1:?} {t1:?}");
        // factors rounded to f16, half a unit of 2^-10 each: errors that add up as noise
        let (e3, t3) = (err(&read(&g, &o3, m * hv * S), &want), err(&read(&g, &s3, st.len()), &state));
        println!("  one f16 a factor: output max/rms error {:.1e}/{:.1e}, state {:.1e}/{:.1e}", e3.0, e3.1, t3.0, t3.1);
        assert!(e3.0 < 4e-3 && e3.1 < 5e-4 && t3.0 < 4e-3 && t3.1 < 5e-4, "runs {runs:?}: errors {e3:?} {t3:?}");
        st.clear();
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn convolution_matches_token_by_token() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    for f in ["ssm", "gdn"] { g.ensure_family(f).unwrap(); }
    // rows 1284 + 70 floats apart are not 16 bytes aligned
    for (runs, taps, extra) in [(vec![1usize], 4usize, 72usize), (vec![2], 4, 70), (vec![31, 2, 66], 4, 70), (vec![31, 2, 66], 4, 72), (vec![200], 9, 71)] {
        let ch = 1284usize;
        let (m, lds, sf) = (runs.iter().sum::<usize>(), ch + extra, (taps - 1) * ch + 32);
        let mut r = noise((m + taps) as u32);
        let wide: Vec<f32> = (0..m * lds).map(|_| 3.0 * r()).collect();
        let tight: Vec<f32> = wide.chunks(lds).flat_map(|c| c[..ch].to_vec()).collect();
        let (st, cw): (Vec<f32>, Vec<f32>) = ((0..runs.len() * sf).map(|_| r()).collect(), (0..ch * taps).map(|_| r()).collect());
        let mut segs = Vec::new();
        let mut r0 = 0;
        for (i, n) in runs.iter().enumerate() { segs.extend([3u32, 3 + *n as u32, i as u32, r0 as u32]); r0 += n; }
        let (dw, dt, dc, dseg, out) = (g.upload(&wide), g.upload(&tight), g.upload(&cw), g.upload(&words(&segs)), g.upload(&vec![0f32; m * ch]));
        let (s1, s2) = (g.upload(&st), g.upload(&st));
        let k = |fam: &str, n: &str, b: &[(&CuBuf, u64)], c: &[u32], gr: [u32; 3]| {
            let f = g.pipeline(ojas_cuda::kernels::family_source(fam).unwrap(), n).unwrap();
            g.dispatch_pipeline(&f, b, c, gr, [128, 1, 1], 0).unwrap();
        };
        let (z, c) = (runs.len() as u32, [ch as u32, taps as u32, sf as u32, lds as u32]);
        k("gdn", "gdn_conv", &[(&dw, 0), (&out, 0), (&s1, 0), (&dc, 0), (&dseg, 0)], &c,
          [ch.div_ceil(512) as u32, runs.iter().max().unwrap().div_ceil(32) as u32, z]);
        k("gdn", "gdn_conv_keep", &[(&dw, 0), (&s1, 0), (&dseg, 0)], &c, [ch.div_ceil(128) as u32, z, 1]);
        k("ssm", "conv1d_prefill", &[(&dt, 0), (&s2, 0), (&dc, 0), (&dseg, 0)], &c[..3], [ch.div_ceil(128) as u32, z, 1]);
        let e = read(&g, &out, m * ch).iter().zip(read(&g, &dt, m * ch)).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("runs {runs:?}, {taps} taps, rows {lds} apart: largest difference {e:.1e}");
        assert!(e < 2e-5, "runs {runs:?}: difference {e}");
        assert_eq!(read(&g, &s1, st.len()), read(&g, &s2, st.len()), "runs {runs:?}: the kept inputs differ");
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn gates_match_ssm_ab() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    for f in ["ssm", "gdn"] { g.ensure_family(f).unwrap(); }
    let (hv, m, lds) = (12usize, 37usize, 41usize);
    let mut r = noise(5);
    let src: Vec<f32> = (0..m * lds).map(|_| 30.0 * r()).collect();
    let part = |o: usize| src.chunks(lds).flat_map(|c| c[o..o + hv].to_vec()).collect::<Vec<_>>();
    let (dt, a): (Vec<f32>, Vec<f32>) = ((0..hv).map(|_| r()).collect(), (0..hv).map(|_| -1.0 - r()).collect());
    let (ds, ddt, da) = (g.upload(&src), g.upload(&dt), g.upload(&a));
    let (a1, b1, a2, b2) = (g.upload(&vec![0f32; m * hv]), g.upload(&vec![0f32; m * hv]), g.upload(&part(0)), g.upload(&part(hv)));
    let k = |fam: &str, n: &str, b: &[(&CuBuf, u64)], c: &[u32]| {
        let f = g.pipeline(ojas_cuda::kernels::family_source(fam).unwrap(), n).unwrap();
        g.dispatch_pipeline(&f, b, c, [(m * hv).div_ceil(256) as u32, 1, 1], [256, 1, 1], 0).unwrap();
    };
    k("gdn", "gdn_ab", &[(&ds, 0), (&a1, 0), (&b1, 0), (&ddt, 0), (&da, 0)], &[hv as u32, m as u32, lds as u32]);
    k("ssm", "ssm_ab", &[(&a2, 0), (&b2, 0), (&ddt, 0), (&da, 0)], &[(m * hv) as u32, hv as u32]);
    assert_eq!(read(&g, &a1, m * hv), read(&g, &a2, m * hv));
    assert_eq!(read(&g, &b1, m * hv), read(&g, &b2, m * hv));
}
