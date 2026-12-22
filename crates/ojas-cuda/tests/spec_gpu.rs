//! The speculative-decoding device pieces on synthetic tensors (no model): per-row recurrent
//! state snapshots, restore from a snapshot, and the every-row argmax.
//!
//! GPU-only, so every test is `#[ignore]`:
//!
//! ```text
//! CUDA_PATH=/usr/local/cuda-12.8 LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 \
//!   flock /tmp/ojas-gpu.lock cargo test -p ojas-cuda --test spec_gpu -- --ignored --nocapture
//! ```
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::spec::{argmax_rows, SnapRing};
use ojas_cuda::{CuBuf, CudaGpu};

const S: usize = 128;
const HK: usize = 4;
const HV: usize = 8;
const CONV_CH: usize = 2 * HK * S + HV * S;
const K: usize = 4;
const EPS: f32 = 1e-6;

fn gpu() -> CudaGpu {
    let mut g = CudaGpu::new(0).expect("these tests require a CUDA box: cargo test -- --ignored");
    g.ensure_family("ssm").unwrap();
    SnapRing::prepare(&mut g).unwrap();
    g
}

fn rnd(n: usize, seed: u32, amp: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (((s >> 9) as f32 / (1 << 23) as f32) - 0.5) * 2.0 * amp
        })
        .collect()
}

fn up(g: &CudaGpu, v: &[f32]) -> CuBuf {
    g.upload(v)
}

fn down(g: &CudaGpu, b: &CuBuf, n: usize) -> Vec<f32> {
    let mut o = vec![0f32; n];
    g.read(b, &mut o);
    o
}

fn seg(g: &CudaGpu, rows: usize, r0: usize) -> CuBuf {
    g.upload_bytes(&[0u32, rows as u32, 0, r0 as u32].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap()
}

struct Inputs {
    qkv: Vec<f32>,
    gate: Vec<f32>,
    beta: Vec<f32>,
}

fn inputs(m: usize, seed: u32) -> Inputs {
    Inputs {
        qkv: rnd(m * CONV_CH, seed, 1.0),
        gate: rnd(m * HV, seed + 1, 0.4).iter().map(|v| -v.abs()).collect(),
        beta: rnd(m * HV, seed + 2, 0.5).iter().map(|v| v + 0.5).collect(),
    }
}

const ST: usize = HV * S * S;
const CST: usize = (K - 1) * CONV_CH;

/// Run the recurrence on rows `r0..r0 + rows` of `inp` over `state`; `snap` selects the variant.
fn run_delta(g: &CudaGpu, inp: &Inputs, state: &CuBuf, rows: usize, r0: usize, snap: Option<&CuBuf>) -> Vec<f32> {
    let m = inp.gate.len() / HV;
    let (qb, gb, bb) = (up(g, &inp.qkv), up(g, &inp.gate), up(g, &inp.beta));
    let ob = up(g, &vec![0f32; m * HV * S]);
    let sg = seg(g, rows, r0);
    let enc = g.begin();
    let grid = [(S / 16) as u32, HV as u32, 1];
    match snap {
        None => g.dispatch(&enc, "deltanet_fused", &[(state, 0), (&qb, 0), (&gb, 0), (&bb, 0), (&ob, 0), (&sg, 0)],
                           &[S as u32, HK as u32, HV as u32, CONV_CH as u32, 0, EPS.to_bits()], grid, [128, 1, 1]).unwrap(),
        Some(sn) => g.dispatch(&enc, "deltanet_fused_snap", &[(state, 0), (&qb, 0), (&gb, 0), (&bb, 0), (&ob, 0), (&sg, 0), (sn, 0)],
                               &[S as u32, HK as u32, HV as u32, CONV_CH as u32, 0, EPS.to_bits(), ST as u32], grid, [128, 1, 1]).unwrap(),
    }
    g.submit(enc).unwrap();
    down(g, &ob, m * HV * S)
}

fn run_conv(g: &CudaGpu, inp: &Inputs, cw: &CuBuf, cstate: &CuBuf, rows: usize, r0: usize, snap: Option<&CuBuf>) -> Vec<f32> {
    let m = inp.gate.len() / HV;
    let qb = up(g, &inp.qkv);
    let sg = seg(g, rows, r0);
    let enc = g.begin();
    let grid = [CONV_CH.div_ceil(128) as u32, 1, 1];
    match snap {
        None => g.dispatch(&enc, "conv1d_prefill", &[(&qb, 0), (cstate, 0), (cw, 0), (&sg, 0)], &[CONV_CH as u32, K as u32, 0], grid, [128, 1, 1]).unwrap(),
        Some(sn) => g.dispatch(&enc, "conv1d_prefill_snap", &[(&qb, 0), (cstate, 0), (cw, 0), (&sg, 0), (sn, 0)],
                               &[CONV_CH as u32, K as u32, 0, CST as u32], grid, [128, 1, 1]).unwrap(),
    }
    g.submit(enc).unwrap();
    down(g, &qb, m * CONV_CH)
}

/// Verify of 4 rows with snapshots: the final state and output equal the plain kernel's bit for
/// bit, snapshot `t` equals the state a plain run over rows `0..=t` ends in, and resuming from
/// snapshot `a` with the remaining rows reproduces the full run's final state.
#[test]
#[ignore = "requires NVIDIA GPU"]
fn delta_state_snapshots_per_row() {
    let g = gpu();
    const M: usize = 4;
    let inp = inputs(M, 7);
    let s0 = rnd(ST, 99, 0.3);

    let plain = up(&g, &s0);
    let out_plain = run_delta(&g, &inp, &plain, M, 0, None);
    let final_plain = down(&g, &plain, ST);

    let ring = SnapRing::new(&g, M, ST).unwrap();
    let live = up(&g, &s0);
    let out_snap = run_delta(&g, &inp, &live, M, 0, Some(ring.buffer()));
    assert_eq!(out_snap, out_plain, "the snapshot variant changes the output");
    assert_eq!(down(&g, &live, ST), final_plain, "the snapshot variant changes the final state");
    let snaps = down(&g, ring.buffer(), (M - 1) * ST);

    for t in 0..M - 1 {
        let st = up(&g, &s0);
        run_delta(&g, &inp, &st, t + 1, 0, None);
        assert_eq!(&snaps[t * ST..(t + 1) * ST], &down(&g, &st, ST)[..], "snapshot after row {t}");
    }
    assert_ne!(&snaps[..ST], &s0[..], "snapshot 0 is just the initial state");

    // reject after accepting `a` drafts: restore the snapshot of row `a`, continue with row a+1..
    for a in 0..M - 1 {
        let enc = g.begin();
        let copied = ring.restore(&g, &enc, &live, 0, a).unwrap();
        g.submit(enc).unwrap();
        assert_eq!(copied as usize, ST * 4);
        assert_eq!(down(&g, &live, ST), &snaps[a * ST..(a + 1) * ST], "restore {a}");
        run_delta(&g, &inp, &live, M - 1 - a, a + 1, None);
        assert_eq!(down(&g, &live, ST), final_plain, "resume after restoring row {a} must reach the same final state");
    }
}

/// The same for the convolution's rolling state.
#[test]
#[ignore = "requires NVIDIA GPU"]
fn conv_state_snapshots_per_row() {
    let g = gpu();
    const M: usize = 5;
    let inp = inputs(M, 21);
    let cw = up(&g, &rnd(CONV_CH * K, 5, 0.6));
    let c0 = rnd(CST, 3, 1.0);

    let plain = up(&g, &c0);
    let out_plain = run_conv(&g, &inp, &cw, &plain, M, 0, None);
    let final_plain = down(&g, &plain, CST);

    let ring = SnapRing::new(&g, M, CST).unwrap();
    let live = up(&g, &c0);
    let out_snap = run_conv(&g, &inp, &cw, &live, M, 0, Some(ring.buffer()));
    assert_eq!(out_snap, out_plain);
    assert_eq!(down(&g, &live, CST), final_plain);
    let snaps = down(&g, ring.buffer(), (M - 1) * CST);
    for t in 0..M - 1 {
        let st = up(&g, &c0);
        run_conv(&g, &inp, &cw, &st, t + 1, 0, None);
        assert_eq!(&snaps[t * CST..(t + 1) * CST], &down(&g, &st, CST)[..], "conv snapshot after row {t}");
    }
    for a in 0..M - 1 {
        let enc = g.begin();
        ring.restore(&g, &enc, &live, 0, a).unwrap();
        g.submit(enc).unwrap();
        run_conv(&g, &inp, &cw, &live, M - 1 - a, a + 1, None);
        assert_eq!(down(&g, &live, CST), final_plain, "conv resume after row {a}");
    }
}

fn cpu_argmax(row: &[f32]) -> u32 {
    let mut b = 0;
    for (i, &x) in row.iter().enumerate() {
        if x > row[b] {
            b = i;
        }
    }
    b as u32
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn argmax_every_row_matches_host() {
    let g = gpu();
    for (rows, n, ld) in [(1usize, 1000usize, 1000usize), (4, 1000, 1024), (8, 248_320, 248_320), (3, 777, 800)] {
        let mut logits = rnd(rows * ld, (n + rows) as u32, 5.0);
        // ties: the lowest index must win, including across threads (indices 3 and 600 and n-1)
        let top = 100.0f32;
        for r in 0..rows {
            let row = &mut logits[r * ld..r * ld + n];
            match r % 3 {
                0 => {
                    row[n - 1] = top;
                    row[3.min(n - 1)] = top;
                    row[600.min(n - 1)] = top;
                }
                1 => row[(n / 2 + r) % n] = top,
                _ => {}
            }
        }
        let lb = up(&g, &logits);
        let ob = g.upload_bytes(&vec![0xffu8; rows * 4]).unwrap();
        let enc = g.begin();
        argmax_rows(&g, &enc, &lb, &ob, rows, n, ld).unwrap();
        g.submit(enc).unwrap();
        let mut raw = vec![0u8; rows * 4];
        g.read_bytes(&ob, 0, &mut raw).unwrap();
        let got: Vec<u32> = raw.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let want: Vec<u32> = (0..rows).map(|r| cpu_argmax(&logits[r * ld..r * ld + n])).collect();
        assert_eq!(got, want, "rows {rows} n {n} ld {ld}");
    }
}
