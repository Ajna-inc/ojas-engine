//! One step of a tiny LTX-2.3-shaped transformer against the reference implementation's module (`tools/ltx/tiny23.py`): the released
//! 2.3 file has feed-forward biases (no `ff_bias` key), 2.5's does not (`ff_bias: false`). Weights are f32.
//! A model with the biases cut out must differ, so the test also shows that the biases are read and matter.
//! `python -I tools/ltx/tiny23.py <the reference implementation> <dir>/ltx23_tiny_ffbias1.safetensors 1` and the same with `0` make the files:
//! `OJAS_LTX23_GOLDEN=<dir> cargo test -p ojas-diffusion --release --test ltx23_golden -- --nocapture`
//! Without the variable the tests pass without running.

use ojas_diffusion::ltx::{model, LtxConfig};
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeTensors;

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

fn golden() -> bool {
    std::env::var("OJAS_LTX23_GOLDEN").is_ok()
}

fn run(name: &str, drop_ff_bias: bool) -> (f32, f32, bool) {
    let path = format!("{}/{name}.safetensors", std::env::var("OJAS_LTX23_GOLDEN").unwrap());
    let mut g = Gguf::open_safetensors(&path, "model.diffusion_model.").unwrap();
    let c = LtxConfig::from_gguf(&g).unwrap();
    let had = g.tensors.keys().any(|k| k.contains(".ff.net.") && k.ends_with(".bias"));
    if drop_ff_bias {
        g.tensors.retain(|k, _| !(k.contains(".ff.net.") && k.ends_with(".bias")));
    }
    let t = SafeTensors::open(&path).unwrap();
    let (video, audio, context) = (t.f32("in.video").unwrap(), t.f32("in.audio").unwrap(), t.f32("in.context").unwrap());
    let (vs, a_s) = (t.shape("in.video").unwrap().to_vec(), t.shape("in.audio").unwrap().to_vec());
    let x = model::StepIn {
        video: &video,
        video_shape: [vs[1], vs[2], vs[3]],
        audio: &audio,
        audio_shape: [a_s[0], a_s[1], a_s[2]],
        sigma: t.f32("in.sigma").unwrap()[0],
        context: &context,
        fps: 24.0,
        first_frame: 1.0,
        layout: Default::default(),
    };
    let (v, a) = model::step_traced(&mut g, &c, &x, &mut |i, vx, ax| {
        if i > 0 && i <= 2 {
            let (rv, ra) = (rel_l2(vx, &t.f32(&format!("after{}.video", i - 1)).unwrap()), rel_l2(ax, &t.f32(&format!("after{}.audio", i - 1)).unwrap()));
            eprintln!("  after block {}: video {rv:.2e}, audio {ra:.2e}", i - 1);
        }
    })
    .unwrap();
    (rel_l2(&v, &t.f32("out.video").unwrap()), rel_l2(&a, &t.f32("out.audio").unwrap()), had)
}

#[test]
fn feed_forward_biases_of_ltx23_are_read() {
    if !golden() {
        return;
    }
    let (ev, ea, had) = run("ltx23_tiny_ffbias1", false);
    eprintln!("2.3 shape (biases): video rel-L2 {ev:.2e}, audio {ea:.2e}");
    assert!(had && ev < 1e-4 && ea < 1e-4, "video {ev}, audio {ea}");
    let (cv, ca, _) = run("ltx23_tiny_ffbias1", true);
    eprintln!("the same model with its feed-forward biases cut out: video {cv:.2e}, audio {ca:.2e}");
    assert!(cv > 100.0 * ev && ca > 100.0 * ea, "the biases make no difference: {cv} {ca}");
}

#[test]
fn feed_forward_without_biases_of_ltx25_still_runs() {
    if !golden() {
        return;
    }
    let (ev, ea, had) = run("ltx23_tiny_ffbias0", false);
    eprintln!("2.5 shape (ff_bias false): video rel-L2 {ev:.2e}, audio {ea:.2e}");
    assert!(!had && ev < 1e-4 && ea < 1e-4, "video {ev}, audio {ea}");
}

#[test]
fn what_the_blocks_read_matches() {
    let Ok(dir) = std::env::var("OJAS_LTX23_GOLDEN") else { return };
    let path = format!("{dir}/ltx23_tiny_ffbias1.safetensors");
    let mut g = Gguf::open_safetensors(&path, "model.diffusion_model.").unwrap();
    let c = LtxConfig::from_gguf(&g).unwrap();
    let t = SafeTensors::open(&path).unwrap();
    let (video, audio, context) = (t.f32("in.video").unwrap(), t.f32("in.audio").unwrap(), t.f32("in.context").unwrap());
    let (vs, a_s) = (t.shape("in.video").unwrap().to_vec(), t.shape("in.audio").unwrap().to_vec());
    let x = model::StepIn { video: &video, video_shape: [vs[1], vs[2], vs[3]], audio: &audio, audio_shape: [a_s[0], a_s[1], a_s[2]], sigma: t.f32("in.sigma").unwrap()[0], context: &context, fps: 24.0, first_frame: 1.0, layout: Default::default() };
    let p = model::prepare(&model::Host::load(&mut g, &c).unwrap(), &c, &x).unwrap();
    let b = p.block_in();
    let mut worst = 0.0f32;
    for (name, got) in [
        ("b0.in.0.0", &p.vx[..]), ("b0.in.0.1", &p.ax[..]), ("b0.v_context", b.v_context), ("b0.a_context", b.a_context),
        ("b0.v_timestep", b.v_timestep), ("b0.a_timestep", b.a_timestep), ("b0.v_prompt_timestep", b.v_prompt_timestep), ("b0.a_prompt_timestep", b.a_prompt_timestep),
        ("b0.v_cross_scale_shift_timestep", b.v_cross_scale_shift), ("b0.a_cross_scale_shift_timestep", b.a_cross_scale_shift),
        ("b0.v_cross_gate_timestep", b.v_cross_gate), ("b0.a_cross_gate_timestep", b.a_cross_gate),
    ] {
        let e = rel_l2(got, &t.f32(name).unwrap());
        eprintln!("{name}: rel-L2 {e:.2e}");
        worst = worst.max(e);
    }
    for (name, tab) in [("b0.v_pe.0", &b.v_pe), ("b0.a_pe.0", &b.a_pe), ("b0.v_cross_pe.0", &b.v_cross_pe), ("b0.a_cross_pe.0", &b.a_cross_pe)] {
        let sh = t.shape(name).unwrap().to_vec();
        let r = ojas_diffusion::ltx::rope::RopeTable::from_matrices(&t.f32(name).unwrap(), sh[1], sh[2], sh[3]);
        let e = tab.cos.iter().zip(&r.cos).chain(tab.sin.iter().zip(&r.sin)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("{name}: max abs diff {e:.2e}");
        // the audio tables differ by 2^-10 in some entries and the step still agrees to 1e-6: the reference rounds them
        assert!(e < if name.contains("a_") { 2e-3 } else { 1e-5 }, "{name}: {e}");
    }
    assert!(worst < 1e-4, "{worst}");
}

/// The released files are bfloat16 (`ltx-2.3-22b-dev`) or fp8 with a scale for each matrix (`-fp8`): the same step with
/// the weights stored so (`tools/ltx/tiny23.py <the reference implementation> <dir>/ltx23_tiny_ffbias1_bf16.safetensors 1 bf16`, and `fp8`).
#[test]
fn bf16_and_fp8_files_are_read() {
    if !golden() {
        return;
    }
    for name in ["ltx23_tiny_ffbias1_bf16", "ltx23_tiny_ffbias1_fp8"] {
        let (ev, ea, _) = run(name, false);
        eprintln!("{name}: video rel-L2 {ev:.2e}, audio {ea:.2e}");
        assert!(ev < 1e-3 && ea < 1e-3, "{name}: video {ev}, audio {ea}");
    }
}
