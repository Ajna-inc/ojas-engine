//! The VRAM arena feeding the stacked-expert gather kernels: experts repacked into OJEX blobs,
//! streamed through `ArenaIndex` into a small device arena (so blobs are evicted and re-loaded),
//! and the `*_slots` kernels must give bit-identical answers to the same kernels run on the
//! fully resident stacked tensors.
//!
//! GPU-only: `flock /tmp/ojas-gpu.lock cargo test -p ojas-cuda --test expert_stream_gpu -- --ignored --nocapture --test-threads=1`
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::expert_stream::blob::{repack, ExpertSource, OjexFile, SourceLayer, StackedTensor};
use ojas_cuda::expert_stream::vram::{ArenaIndex, GpuMem};
use ojas_cuda::CudaGpu;
use ojas_formats::synth;

const TY: u32 = 16; // iq2_xxs
const E: usize = 12;
const HID: usize = 512;
const INTER: usize = 256;

fn u32s(v: &[u32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn u64s(v: &[u64]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn tvec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / (1 << 23) as f32) - 1.0 }).collect()
}

#[test]
#[ignore = "requires NVIDIA GPU"]
fn arena_streamed_experts_equal_resident_experts_bit_for_bit() {
    let mut g = CudaGpu::new(0).expect("a CUDA box");
    g.ensure_family("moe_iqg").unwrap();
    let (bb, _) = synth::block_shape(TY).unwrap();
    let gate_per = INTER * (HID / 256) * bb; // [INTER rows][HID cols]
    let down_per = HID * (INTER / 256) * bb; // [HID rows][INTER cols]
    let gate = synth::blocks(TY, E * INTER * (HID / 256));
    let up = synth::blocks(TY, E * INTER * (HID / 256) + 5)[bb * 5..].to_vec();
    let down = synth::blocks(TY, E * HID * (INTER / 256) + 9)[bb * 9..].to_vec();
    assert_eq!((gate.len(), down.len()), (E * gate_per, E * down_per));

    // the stacked tensors in one file, as a GGUF holds them, then repacked
    let dir = std::env::var_os("OJAS_TEST_DIR").map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir).join(format!("ojas-es-gpu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut file = vec![1u8; 33];
    let mut parts = Vec::new();
    for t in [&gate, &up, &down] {
        parts.push(StackedTensor { path: dir.join("stack.bin"), offset: file.len() as u64, total_bytes: t.len() as u64, ggml_type: TY });
        file.extend_from_slice(t);
        file.extend_from_slice(&[2u8; 21]);
    }
    std::fs::write(dir.join("stack.bin"), &file).unwrap();
    let [a, b, c]: [StackedTensor; 3] = parts.try_into().unwrap();
    let src = ExpertSource { n_experts: E, total_experts: E, layers: vec![SourceLayer { src_layer: 0, parts: [a, b, c] }] };
    repack(&src, &dir.join("m.ojex")).unwrap();
    let ojex = OjexFile::open(&dir.join("m.ojex")).unwrap();
    assert_eq!(ojex.verify_against(&src).unwrap(), E);
    let spec = ojex.header.layers[0].clone();
    let (off, padded) = spec.layout();
    let span = spec.span();

    // arena for 5 blobs: 12 experts cannot all be resident
    let gran = 256u64;
    let slot = span.div_ceil(gran) * gran;
    let mut arena = g.alloc_bytes((slot * 5) as usize).unwrap();
    let mut ix = ArenaIndex::new(slot * 5, gran);

    // fully resident reference buffers
    let (gd, ud, dd) = (g.upload_bytes(&gate).unwrap(), g.upload_bytes(&up).unwrap(), g.upload_bytes(&down).unwrap());

    let (m, ksel) = (1usize, 3usize);
    let tokens: Vec<[u32; 3]> = vec![[0, 1, 2], [3, 4, 5], [0, 1, 6], [7, 8, 9], [0, 10, 11], [2, 3, 4], [0, 1, 2], [5, 6, 7]];
    let mut tmp = vec![0u8; padded as usize];
    for (ti, ids) in tokens.iter().enumerate() {
        let x = tvec(m * HID, 100 + ti as u32);
        let wgt: Vec<f32> = tvec(ksel, 7 + ti as u32).iter().map(|v| v.abs() + 0.1).collect();
        let x0 = tvec(m * HID, 50 + ti as u32);
        let xd = g.upload(&x);

        // streamed: acquire the three experts through the arena
        let lease = {
            let mut mem = GpuMem { gpu: &g, buf: &mut arena };
            ix.acquire(ids, &|_| span, &mut mem, &mut |k, out| {
                ojex.read_blob(0, k as usize, &mut tmp)?;
                ojex.check_blob(0, k as usize, &tmp)?;
                out.copy_from_slice(&tmp[..span as usize]);
                Ok(())
            }).unwrap()
        };
        let o_gate: Vec<u64> = lease.offsets.iter().map(|o| o + off[0] as u64).collect();
        let o_up: Vec<u64> = lease.offsets.iter().map(|o| o + off[1] as u64).collect();
        let o_down: Vec<u64> = lease.offsets.iter().map(|o| o + off[2] as u64).collect();
        let (og, ou, od) = (g.upload_bytes(&u64s(&o_gate)).unwrap(), g.upload_bytes(&u64s(&o_up)).unwrap(), g.upload_bytes(&u64s(&o_down)).unwrap());

        let run_gu = |g: &mut CudaGpu, entry: &str, bufs: &[(&ojas_cuda::CuBuf, u64)]| {
            let act = g.alloc(m * ksel * INTER);
            let mut all = bufs.to_vec();
            all.insert(3, (&act, 0));
            let enc = g.begin();
            g.dispatch(&enc, entry, &all, &[HID as u32, INTER as u32, ksel as u32], [(INTER as u32).div_ceil(8), (m * ksel) as u32, 1], [128, 1, 1]).unwrap();
            g.submit(enc).unwrap();
            let mut got = vec![0f32; m * ksel * INTER];
            g.read(&act, &mut got);
            (got, act)
        };
        let idd = g.upload_bytes(&u32s(ids)).unwrap();
        let (want_act, act_ref) = run_gu(&mut g, "moe_gu_iq2xxs", &[(&xd, 0), (&gd, 0), (&ud, 0), (&idd, 0)]);
        let (got_act, act_s) = run_gu(&mut g, "moe_gu_iq2xxs_slots", &[(&xd, 0), (&arena, 0), (&arena, 0), (&og, 0), (&ou, 0)]);
        assert!(want_act.iter().any(|v| *v != 0.0), "zero oracle");
        assert_eq!(got_act.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want_act.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "token {ti}: gate/up differ");

        let wd = g.upload(&wgt);
        let down_run = |g: &mut CudaGpu, entry: &str, act: &ojas_cuda::CuBuf, w: &ojas_cuda::CuBuf, sel: &ojas_cuda::CuBuf, which: &ojas_cuda::CuBuf| {
            let xo = g.upload(&x0);
            let enc = g.begin();
            g.dispatch(&enc, entry, &[(act, 0), (which, 0), (&xo, 0), (sel, 0), (w, 0)], &[INTER as u32, HID as u32, ksel as u32], [(HID as u32).div_ceil(8), m as u32, 1], [128, 1, 1]).unwrap();
            g.submit(enc).unwrap();
            let mut got = vec![0f32; m * HID];
            g.read(&xo, &mut got);
            got
        };
        let want = down_run(&mut g, "moe_down_iq2xxs", &act_ref, &wd, &idd, &dd);
        let got = down_run(&mut g, "moe_down_iq2xxs_slots", &act_s, &wd, &od, &arena);
        assert!(want.iter().zip(&x0).any(|(a, b)| a != b), "zero oracle (down)");
        assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "token {ti}: down differs");

        ix.release(lease);
        if ti == 4 { let mut mem = GpuMem { gpu: &g, buf: &mut arena }; ix.compact(&mut mem).unwrap(); }
    }
    println!("arena stats: {:?}, resident blobs {}", ix.stats, ix.len());
    assert!(ix.stats.evictions > 0 && ix.stats.hits > 0, "the test must exercise eviction and reuse: {:?}", ix.stats);
    // byte-exact: every resident blob read back from the device equals the source blob
    for (k, o, len) in ix.entries() {
        let mut dev = vec![0u8; len as usize];
        g.read_bytes(&arena, o as usize, &mut dev).unwrap();
        ojex.read_blob(0, k as usize, &mut tmp).unwrap();
        assert_eq!(&dev[..], &tmp[..len as usize], "blob {k} on the device differs from the file");
    }
    std::fs::remove_dir_all(&dir).ok();
}
