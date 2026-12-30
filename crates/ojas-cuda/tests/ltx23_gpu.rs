//! The tiny LTX-2.3-shaped transformer of `tools/ltx/tiny23.py` (feed-forward biases) on the GPU, against the reference pipeline's
//! output stored with it. `cargo test -p ojas-cuda --release --test ltx23_gpu -- --ignored --nocapture`
//! with `OJAS_LTX23_GOLDEN=<dir>` holding the files `tools/ltx/tiny23.py` writes (run under the card's lock).

use ojas_cuda::ltx::LtxGpu;
use ojas_cuda::CudaGpu;
use ojas_diffusion::ltx::{model, LtxConfig};
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeTensors;

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

fn run(name: &str, drop_ff_bias: bool) -> (f32, f32) {
    run_with(name, drop_ff_bias, false)
}

fn run_with(name: &str, drop_ff_bias: bool, int8: bool) -> (f32, f32) {
    ojas_cuda::ltx::set_int8_at_load(int8);
    let path = format!("{}/{name}.safetensors", std::env::var("OJAS_LTX23_GOLDEN").unwrap());
    let mut g = Gguf::open_safetensors(&path, "model.diffusion_model.").unwrap();
    let c = LtxConfig::from_gguf(&g).unwrap();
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
    let host = model::Host::load(&mut g, &c).unwrap();
    let mut gpu = CudaGpu::new(0).unwrap();
    let dit = LtxGpu::new(&mut gpu).unwrap();
    let ends = dit.load_ends(&mut g).unwrap();
    let blocks: Vec<_> = (0..c.layers).map(|i| dit.load_block(&mut g, i, &c).unwrap()).collect();
    let (v, a) = dit.denoise(&host, &ends, &c, &blocks, &x).unwrap();
    (rel_l2(&v, &t.f32("out.video").unwrap()), rel_l2(&a, &t.f32("out.audio").unwrap()))
}

#[test]
#[ignore]
fn ltx23_tiny_on_the_gpu() {
    if std::env::var("OJAS_LTX23_GOLDEN").is_err() {
        return;
    }
    let (ev, ea) = run("ltx23_tiny_ffbias1", false);
    eprintln!("with the feed-forward biases: video rel-L2 {ev:.2e}, audio {ea:.2e}");
    assert!(ev < 2e-3 && ea < 2e-3, "video {ev}, audio {ea}");
    let (cv, ca) = run("ltx23_tiny_ffbias1", true);
    eprintln!("biases cut out: video {cv:.2e}, audio {ca:.2e}");
    assert!(cv > 10.0 * ev && ca > 10.0 * ea);
    let (ev, ea) = run("ltx23_tiny_ffbias0", false);
    eprintln!("2.5 shape (no biases): video rel-L2 {ev:.2e}, audio {ea:.2e}");
    assert!(ev < 2e-3 && ea < 2e-3);
}

/// Matrices turned and quantised to int8 as they are read (the video width is a multiple of 256, the audio's is
/// not, so both paths are in one run): the released-file route for a 22B model on 24 GB.
#[test]
#[ignore]
fn ltx23_tiny_int8_at_load() {
    let Ok(_) = std::env::var("OJAS_LTX23_GOLDEN") else { return };
    for name in ["ltx23_tiny_ffbias1", "ltx23_tiny_bf16", "ltx23_tiny_fp8"] {
        if !std::path::Path::new(&format!("{}/{name}.safetensors", std::env::var("OJAS_LTX23_GOLDEN").unwrap())).exists() {
            continue;
        }
        let (fv, fa) = run_with(name, false, false);
        let (qv, qa) = run_with(name, false, true);
        eprintln!("{name}: float video {fv:.2e} audio {fa:.2e}; int8 at load video {qv:.2e} audio {qa:.2e}");
        assert!(qv < 5e-2 && qa < 5e-2, "{name}: int8 video {qv}, audio {qa}");
    }
}
