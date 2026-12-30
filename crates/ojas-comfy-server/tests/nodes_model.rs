//! Model-kind dispatch and the model, conditioning, latent and sampling nodes, on the stand-in engine
//! (the arithmetic of the sampling loop and of the picture nodes is checked against a stock install
//! in tests/samplers.rs and tests/nodes_image.rs).
use ojas_comfy_server::engine::mock::Mock;
use ojas_comfy_server::testing::{env, run_node, Events};
use ojas_comfy_server::value::*;
use std::sync::Arc;

struct T {
    e: ojas_comfy_server::nodes::Env,
    ev: Events,
    dir: std::path::PathBuf,
}
impl T {
    fn new(tag: &str, files: &[(&str, &str)]) -> T {
        let dir = std::env::temp_dir().join(format!("ocs-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        T { e: env(&dir, files), ev: Events::new(), dir }
    }
    fn run(&self, class: &str, inputs: Vec<(&str, Value)>) -> Vec<Value> {
        run_node(&Mock, &self.e, &self.ev, class, inputs).unwrap_or_else(|e| panic!("{class}: {e:#}")).values
    }
    fn fails(&self, class: &str, inputs: Vec<(&str, Value)>) -> String {
        match run_node(&Mock, &self.e, &self.ev, class, inputs) {
            Ok(_) => panic!("{class} should fail"),
            Err(e) => format!("{e:#}"),
        }
    }
}
impl Drop for T {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}
fn s(v: &str) -> Value {
    Value::Str(v.into())
}
fn i(v: i64) -> Value {
    Value::Int(v)
}
fn f(v: f64) -> Value {
    Value::Float(v)
}
fn model(v: &Value) -> Arc<Model> {
    match v { Value::Model(m) => m.clone(), _ => panic!("not a model") }
}
fn latent(v: &Value) -> Arc<Latent> {
    match v { Value::Latent(m) => m.clone(), _ => panic!("not a latent") }
}
fn cond(v: &Value) -> Arc<Cond> {
    match v { Value::Cond(m) => m.clone(), _ => panic!("not a cond") }
}

/// One text-to-picture (or clip) run through the nodes for a family: loaders, encode, empty latent,
/// KSampler, decode. Returns the decoded images.
fn t2i(dit: &str, te: &str, vae: &str, clip_type: &str, empty: (&str, Vec<(&str, Value)>), steps: i64) -> Arc<Image> {
    let t = T::new(dit, &[("diffusion_models", dit), ("text_encoders", te), ("vae", vae)]);
    let m = t.run("UNETLoader", vec![("unet_name", s(dit)), ("weight_dtype", s("default"))]);
    let c = t.run("CLIPLoader", vec![("clip_name", s(te)), ("type", s(clip_type))]);
    let v = t.run("VAELoader", vec![("vae_name", s(vae))]);
    let pos = t.run("CLIPTextEncode", vec![("text", s("a cat")), ("clip", c[0].clone())]);
    let neg = t.run("ConditioningZeroOut", vec![("conditioning", pos[0].clone())]);
    let lat = t.run(empty.0, empty.1);
    let out = t.run("KSampler", vec![("model", m[0].clone()), ("seed", i(5)), ("steps", i(steps)), ("cfg", f(1.0)), ("sampler_name", s("euler")), ("scheduler", s("simple")), ("positive", pos[0].clone()), ("negative", neg[0].clone()), ("latent_image", lat[0].clone()), ("denoise", f(1.0))]);
    let img = t.run("VAEDecode", vec![("samples", out[0].clone()), ("vae", v[0].clone())]);
    match &img[0] { Value::Image(i) => i.clone(), _ => panic!() }
}

fn size(w: i64, h: i64) -> Vec<(&'static str, Value)> {
    vec![("width", i(w)), ("height", i(h)), ("batch_size", i(1))]
}

#[test]
fn z_image_runs_end_to_end() {
    let img = t2i("zimage_turbo.safetensors", "qwen_3_4b.safetensors", "ae.safetensors", "lumina2", ("EmptySD3LatentImage", size(64, 48)), 4);
    assert_eq!((img.b, img.h, img.w, img.c), (1, 48, 64, 3));
    assert!(img.data.iter().all(|v| (0.0..=1.0).contains(v)));
}

#[test]
fn flux2_runs_with_its_packed_latent() {
    let img = t2i("flux2_klein.safetensors", "qwen_flux2.safetensors", "flux2_ae.safetensors", "flux2", ("EmptyFlux2LatentImage", size(64, 64)), 3);
    assert_eq!((img.h, img.w), (64, 64));
}

#[test]
fn qwen_image_and_krea2_run() {
    let img = t2i("qwen_image_fp8.safetensors", "qwen_2.5_vl.safetensors", "qwen_vae.safetensors", "qwen_image", ("EmptySD3LatentImage", size(48, 48)), 3);
    assert_eq!((img.h, img.w), (48, 48));
    let img = t2i("krea2_dev.safetensors", "qwen_krea.safetensors", "krea_vae.safetensors", "krea2", ("EmptySD3LatentImage", size(48, 32)), 3);
    assert_eq!((img.h, img.w), (32, 48));
}

#[test]
fn sd3_is_recognised_and_a_text_encoder_of_another_width_is_refused() {
    // SD3 reads rows of 4096 (T5's); the Z-Image text encoder gives 2560
    let t = T::new("sd3", &[("diffusion_models", "sd3_medium.safetensors"), ("text_encoders", "te.safetensors")]);
    let m = t.run("UNETLoader", vec![("unet_name", s("sd3_medium.safetensors")), ("weight_dtype", s("default"))]);
    assert_eq!(model(&m[0]).family.id, "sd3");
    let c = t.run("CLIPLoader", vec![("clip_name", s("te.safetensors")), ("type", s("lumina2"))]);
    let p = t.run("CLIPTextEncode", vec![("text", s("x")), ("clip", c[0].clone())]);
    let lat = t.run("EmptySD3LatentImage", size(32, 32));
    let msg = t.fails("KSampler", vec![("model", m[0].clone()), ("seed", i(1)), ("steps", i(2)), ("cfg", f(1.0)), ("sampler_name", s("euler")), ("scheduler", s("simple")), ("positive", p[0].clone()), ("negative", p[0].clone()), ("latent_image", lat[0].clone()), ("denoise", f(1.0))]);
    assert!(msg.contains("SD3") && msg.contains("4096") && msg.contains("2560"), "{msg}");
}

#[test]
fn wan_decodes_a_clip_into_frames() {
    let img = t2i("wan2.1_t2v.safetensors", "umt5_xxl.safetensors", "wan_2.1_vae.safetensors", "wan", ("EmptyHunyuanLatentVideo", vec![("width", i(64)), ("height", i(48)), ("length", i(9)), ("batch_size", i(1))]), 3);
    // 9 frames: (9 - 1) / 4 + 1 = 3 latent frames, decoded back to 1 + 4 * 2 = 9
    assert_eq!((img.b, img.h, img.w), (9, 48, 64));
}

#[test]
fn wan22_five_b_uses_48_channels_at_a_sixteenth() {
    let t = T::new("wan22", &[("diffusion_models", "wan22_5b.safetensors")]);
    let m = model(&t.run("UNETLoader", vec![("unet_name", s("wan22_5b.safetensors")), ("weight_dtype", s("default"))])[0]);
    assert_eq!((m.family.id, m.family.channels, m.family.spatial), ("wan22", 48, 16));
    assert!(!m.sampling.is_flow() || m.family.video);
}

#[test]
fn sdxl_checkpoint_gives_model_clip_and_vae() {
    let t = T::new("sdxl", &[("checkpoints", "sdxl_base.safetensors")]);
    let o = t.run("CheckpointLoaderSimple", vec![("ckpt_name", s("sdxl_base.safetensors"))]);
    assert_eq!(o.len(), 3);
    let m = model(&o[0]);
    assert!(!m.family.flow && m.family.id == "sdxl" && m.family.channels == 4);
    let pos = t.run("CLIPTextEncode", vec![("text", s("a dog")), ("clip", o[1].clone())]);
    let neg = t.run("CLIPTextEncode", vec![("text", s("")), ("clip", o[1].clone())]);
    let lat = t.run("EmptyLatentImage", size(64, 64));
    assert_eq!(latent(&lat[0]).c, 4);
    // an epsilon model with real guidance and the karras schedule
    let out = t.run("KSampler", vec![("model", o[0].clone()), ("seed", i(1)), ("steps", i(4)), ("cfg", f(7.0)), ("sampler_name", s("dpmpp_2m")), ("scheduler", s("karras")), ("positive", pos[0].clone()), ("negative", neg[0].clone()), ("latent_image", lat[0].clone()), ("denoise", f(1.0))]);
    let l = latent(&out[0]);
    assert_eq!((l.c, l.h, l.w), (4, 8, 8));
    assert!(l.data.iter().all(|v| v.is_finite()));
    let img = t.run("VAEDecode", vec![("samples", out[0].clone()), ("vae", o[2].clone())]);
    match &img[0] { Value::Image(i) => assert_eq!((i.h, i.w), (64, 64)), _ => panic!() }
}

#[test]
fn a_latent_of_the_wrong_family_is_named() {
    let t = T::new("wrong", &[("diffusion_models", "zimage_a.safetensors"), ("text_encoders", "te.safetensors"), ("vae", "sdxl_vae.safetensors")]);
    let m = t.run("UNETLoader", vec![("unet_name", s("zimage_a.safetensors")), ("weight_dtype", s("default"))]);
    let c = t.run("CLIPLoader", vec![("clip_name", s("te.safetensors")), ("type", s("lumina2"))]);
    let p = t.run("CLIPTextEncode", vec![("text", s("x")), ("clip", c[0].clone())]);
    // an empty latent of another channel count is remade with the model's own...
    let empty = t.run("EmptyLatentImage", size(64, 64));
    let run = |lat: &Value| t.run("KSampler", vec![("model", m[0].clone()), ("seed", i(1)), ("steps", i(2)), ("cfg", f(1.0)), ("sampler_name", s("euler")), ("scheduler", s("simple")), ("positive", p[0].clone()), ("negative", p[0].clone()), ("latent_image", lat.clone()), ("denoise", f(1.0))]);
    assert_eq!(latent(&run(&empty[0])[0]).c, 16);
    // ...a latent that holds something is not, and is named
    let img = t.run("EmptyImage", vec![("width", i(64)), ("height", i(64)), ("batch_size", i(1)), ("color", i(0xFF8040))]);
    let v = t.run("VAELoader", vec![("vae_name", s("sdxl_vae.safetensors"))]);
    let enc = t.run("VAEEncode", vec![("pixels", img[0].clone()), ("vae", v[0].clone())]);
    let msg = t.fails("KSampler", vec![("model", m[0].clone()), ("seed", i(1)), ("steps", i(2)), ("cfg", f(1.0)), ("sampler_name", s("euler")), ("scheduler", s("simple")), ("positive", p[0].clone()), ("negative", p[0].clone()), ("latent_image", enc[0].clone()), ("denoise", f(1.0))]);
    assert!(msg.contains("Z-Image") && msg.contains("16 channels"), "{msg}");
}

#[test]
fn clip_types_map_to_engine_targets_and_others_are_refused_by_name() {
    use ojas_comfy_server::nodes_model::clip_target;
    assert_eq!(clip_target("lumina2", "text_encoder:qwen3").unwrap(), "z-image");
    assert_eq!(clip_target("lumina2", "text_encoder:gemma").unwrap(), "lumina2");
    assert_eq!(clip_target("flux2", "").unwrap(), "flux2-klein");
    assert_eq!(clip_target("qwen_image", "").unwrap(), "qwen-image");
    assert_eq!(clip_target("wan", "").unwrap(), "wan");
    assert!(clip_target("hidream", "").unwrap_err().to_string().contains("hidream"));
}

#[test]
fn lora_nodes_stack_and_leave_the_original_model_alone() {
    let t = T::new("lora", &[("diffusion_models", "zimage_a.safetensors"), ("text_encoders", "te.safetensors"), ("loras", "a.safetensors"), ("loras", "b.safetensors")]);
    let m = t.run("UNETLoader", vec![("unet_name", s("zimage_a.safetensors")), ("weight_dtype", s("default"))]);
    let c = t.run("CLIPLoader", vec![("clip_name", s("te.safetensors")), ("type", s("lumina2"))]);
    let a = t.run("LoraLoader", vec![("model", m[0].clone()), ("clip", c[0].clone()), ("lora_name", s("a.safetensors")), ("strength_model", f(0.8)), ("strength_clip", f(0.5))]);
    let b = t.run("LoraLoaderModelOnly", vec![("model", a[0].clone()), ("lora_name", s("b.safetensors")), ("strength_model", f(-0.3))]);
    assert_eq!(model(&m[0]).loras.len(), 0);
    assert_eq!(model(&a[0]).loras.len(), 1);
    let l = model(&b[0]).loras.clone();
    assert_eq!(l.len(), 2);
    assert!((l[0].1 - 0.8).abs() < 1e-6 && (l[0].2 - 0.5).abs() < 1e-6 && (l[1].1 + 0.3).abs() < 1e-6);
    assert!(t.fails("LoraLoaderModelOnly", vec![("model", m[0].clone()), ("lora_name", s("missing.safetensors")), ("strength_model", f(1.0))]).contains("missing.safetensors"));
}

#[test]
fn conditioning_nodes() {
    let t = T::new("cond", &[("text_encoders", "te.safetensors")]);
    let c = t.run("CLIPLoader", vec![("clip_name", s("te.safetensors")), ("type", s("lumina2"))]);
    let p = t.run("CLIPTextEncode", vec![("text", s("one")), ("clip", c[0].clone())]);
    let q = t.run("CLIPTextEncode", vec![("text", s("two")), ("clip", c[0].clone())]);
    let both = t.run("ConditioningCombine", vec![("conditioning_1", p[0].clone()), ("conditioning_2", q[0].clone())]);
    assert_eq!(cond(&both[0]).0.len(), 2);
    let g = t.run("FluxGuidance", vec![("conditioning", both[0].clone()), ("guidance", f(2.5))]);
    assert!(cond(&g[0]).0.iter().all(|x| x.guidance == Some(2.5)));
    let z = t.run("ConditioningZeroOut", vec![("conditioning", p[0].clone())]);
    assert!(cond(&z[0]).0[0].data.iter().all(|v| *v == 0.0));
    let lat = t.run("EmptySD3LatentImage", size(32, 32));
    let r = t.run("ReferenceLatent", vec![("conditioning", p[0].clone()), ("latent", lat[0].clone())]);
    assert_eq!(cond(&r[0]).0[0].refs.len(), 1);
    // without a latent the conditioning passes unchanged
    let r2 = t.run("ReferenceLatent", vec![("conditioning", p[0].clone())]);
    assert_eq!(cond(&r2[0]).0[0].refs.len(), 0);
}

#[test]
fn the_custom_sampling_nodes_give_what_ksampler_gives() {
    let t = T::new("custom", &[("diffusion_models", "zimage_a.safetensors"), ("text_encoders", "te.safetensors")]);
    let m = t.run("UNETLoader", vec![("unet_name", s("zimage_a.safetensors")), ("weight_dtype", s("default"))]);
    let c = t.run("CLIPLoader", vec![("clip_name", s("te.safetensors")), ("type", s("lumina2"))]);
    let p = t.run("CLIPTextEncode", vec![("text", s("x")), ("clip", c[0].clone())]);
    let n = t.run("CLIPTextEncode", vec![("text", s("y")), ("clip", c[0].clone())]);
    let lat = t.run("EmptySD3LatentImage", size(32, 32));
    let ks = |sampler: &str, sched: &str| t.run("KSampler", vec![("model", m[0].clone()), ("seed", i(9)), ("steps", i(5)), ("cfg", f(3.0)), ("sampler_name", s(sampler)), ("scheduler", s(sched)), ("positive", p[0].clone()), ("negative", n[0].clone()), ("latent_image", lat[0].clone()), ("denoise", f(1.0))]);
    for (sampler, sched) in [("euler", "simple"), ("heun", "karras"), ("res_multistep", "beta"), ("euler_ancestral", "normal"), ("dpmpp_2m", "exponential")] {
        let a = latent(&ks(sampler, sched)[0]);
        let sel = t.run("KSamplerSelect", vec![("sampler_name", s(sampler))]);
        let sig = t.run("BasicScheduler", vec![("model", m[0].clone()), ("scheduler", s(sched)), ("steps", i(5)), ("denoise", f(1.0))]);
        let noise = t.run("RandomNoise", vec![("noise_seed", i(9))]);
        let g = t.run("CFGGuider", vec![("model", m[0].clone()), ("positive", p[0].clone()), ("negative", n[0].clone()), ("cfg", f(3.0))]);
        let adv = t.run("SamplerCustomAdvanced", vec![("noise", noise[0].clone()), ("guider", g[0].clone()), ("sampler", sel[0].clone()), ("sigmas", sig[0].clone()), ("latent_image", lat[0].clone())]);
        let cus = t.run("SamplerCustom", vec![("model", m[0].clone()), ("add_noise", Value::Bool(true)), ("noise_seed", i(9)), ("cfg", f(3.0)), ("positive", p[0].clone()), ("negative", n[0].clone()), ("sampler", sel[0].clone()), ("sigmas", sig[0].clone()), ("latent_image", lat[0].clone())]);
        for out in [&adv, &cus] {
            let b = latent(&out[0]);
            assert!(a.data.iter().zip(&b.data).all(|(x, y)| (x - y).abs() < 1e-5), "{sampler} {sched}");
            assert_eq!(out.len(), 2);
        }
    }
    // a wider cfg changes the picture
    let a = latent(&ks("euler", "simple")[0]);
    let w = t.run("KSampler", vec![("model", m[0].clone()), ("seed", i(9)), ("steps", i(5)), ("cfg", f(1.0)), ("sampler_name", s("euler")), ("scheduler", s("simple")), ("positive", p[0].clone()), ("negative", n[0].clone()), ("latent_image", lat[0].clone()), ("denoise", f(1.0))]);
    assert!(a.data.iter().zip(&latent(&w[0]).data).any(|(x, y)| (x - y).abs() > 1e-3));
    // an unimplemented sampler is refused by name
    let msg = t.fails("KSampler", vec![("model", m[0].clone()), ("seed", i(9)), ("steps", i(5)), ("cfg", f(1.0)), ("sampler_name", s("ddim")), ("scheduler", s("simple")), ("positive", p[0].clone()), ("negative", n[0].clone()), ("latent_image", lat[0].clone()), ("denoise", f(1.0))]);
    assert!(msg.contains("ddim"), "{msg}");
}

#[test]
fn advanced_sampler_windows_and_leftover_noise() {
    let t = T::new("adv", &[("diffusion_models", "zimage_a.safetensors"), ("text_encoders", "te.safetensors")]);
    let m = t.run("UNETLoader", vec![("unet_name", s("zimage_a.safetensors")), ("weight_dtype", s("default"))]);
    let c = t.run("CLIPLoader", vec![("clip_name", s("te.safetensors")), ("type", s("lumina2"))]);
    let p = t.run("CLIPTextEncode", vec![("text", s("x")), ("clip", c[0].clone())]);
    let lat = t.run("EmptySD3LatentImage", size(32, 32));
    let run = |start: i64, end: i64, left: &str, add: &str, l: &Value| t.run("KSamplerAdvanced", vec![("model", m[0].clone()), ("add_noise", s(add)), ("noise_seed", i(3)), ("steps", i(6)), ("cfg", f(1.0)), ("sampler_name", s("euler")), ("scheduler", s("simple")), ("positive", p[0].clone()), ("negative", p[0].clone()), ("latent_image", l.clone()), ("start_at_step", i(start)), ("end_at_step", i(end)), ("return_with_leftover_noise", s(left))]);
    let full = latent(&run(0, 10000, "disable", "enable", &lat[0])[0]);
    let kss = t.run("KSampler", vec![("model", m[0].clone()), ("seed", i(3)), ("steps", i(6)), ("cfg", f(1.0)), ("sampler_name", s("euler")), ("scheduler", s("simple")), ("positive", p[0].clone()), ("negative", p[0].clone()), ("latent_image", lat[0].clone()), ("denoise", f(1.0))]);
    assert!(full.data.iter().zip(&latent(&kss[0]).data).all(|(a, b)| (a - b).abs() < 1e-5));
    // stopping early with leftover noise differs from stopping early and denoising fully
    let a = latent(&run(0, 3, "enable", "enable", &lat[0])[0]);
    let b = latent(&run(0, 3, "disable", "enable", &lat[0])[0]);
    assert!(a.data.iter().zip(&b.data).any(|(x, y)| (x - y).abs() > 1e-3));
    // a start past the end gives the latent back
    let back = latent(&run(9, 10000, "disable", "disable", &lat[0])[0]);
    assert!(back.data.iter().all(|v| *v == 0.0));
}

#[test]
fn model_sampling_nodes_change_the_noise_table() {
    let t = T::new("ms", &[("diffusion_models", "zimage_a.safetensors"), ("diffusion_models", "sdxl_b.safetensors")]);
    let m = t.run("UNETLoader", vec![("unet_name", s("zimage_a.safetensors")), ("weight_dtype", s("default"))]);
    let sig = |m: &Value| match &t.run("BasicScheduler", vec![("model", m.clone()), ("scheduler", s("simple")), ("steps", i(4)), ("denoise", f(1.0))])[0] { Value::Sigmas(s) => s.to_vec(), _ => panic!() };
    let base = sig(&m[0]);
    let aura = t.run("ModelSamplingAuraFlow", vec![("model", m[0].clone()), ("shift", f(6.0))]);
    let sd3 = t.run("ModelSamplingSD3", vec![("model", m[0].clone()), ("shift", f(6.0))]);
    let flux = t.run("ModelSamplingFlux", vec![("model", m[0].clone()), ("max_shift", f(1.15)), ("base_shift", f(0.5)), ("width", i(1024)), ("height", i(1024))]);
    assert!((base[1] - sig(&aura[0])[1]).abs() > 1e-3);
    // AuraFlow's and SD3's shifts are the same schedule
    assert!(sig(&aura[0]).iter().zip(sig(&sd3[0])).all(|(a, b)| (a - b).abs() < 1e-6));
    // 1024 x 1024 is 4096 patches: the full max shift of 1.15 as exp(1.15), on the 10000-entry table
    let f4 = sig(&flux[0]);
    assert!(f4[0] > 0.99 && f4[1] < 1.0 && f4.last() == Some(&0.0));
    let x = model(&m[0]).sampling.clone();
    assert!(x.is_flow());
    let sx = t.run("UNETLoader", vec![("unet_name", s("sdxl_b.safetensors")), ("weight_dtype", s("default"))]);
    assert!(t.fails("ModelSamplingSD3", vec![("model", sx[0].clone()), ("shift", f(3.0))]).contains("not a flow model"));
}

#[test]
fn inpainting_nodes() {
    let t = T::new("inp", &[("vae", "ae.safetensors"), ("text_encoders", "te.safetensors")]);
    let v = t.run("VAELoader", vec![("vae_name", s("ae.safetensors"))]);
    let c = t.run("CLIPLoader", vec![("clip_name", s("te.safetensors")), ("type", s("lumina2"))]);
    let p = t.run("CLIPTextEncode", vec![("text", s("x")), ("clip", c[0].clone())]);
    let img = Value::Image(Arc::new(Image { data: (0..32 * 32 * 3).map(|k| (k % 7) as f32 / 7.0).collect(), b: 1, h: 32, w: 32, c: 3 }));
    let mut m = vec![0f32; 32 * 32];
    for y in 8..16 { for x in 8..16 { m[y * 32 + x] = 1.0; } }
    let mask = Value::Mask(Arc::new(Image { data: m, b: 1, h: 32, w: 32, c: 1 }));
    let enc = t.run("VAEEncode", vec![("pixels", img.clone()), ("vae", v[0].clone())]);
    let l = latent(&enc[0]);
    assert_eq!((l.c, l.h, l.w), (16, 4, 4));
    let nm = t.run("SetLatentNoiseMask", vec![("samples", enc[0].clone()), ("mask", mask.clone())]);
    let nm = latent(&nm[0]);
    assert_eq!(nm.noise_mask.as_ref().unwrap().len(), 16);
    let fi = t.run("VAEEncodeForInpaint", vec![("pixels", img.clone()), ("vae", v[0].clone()), ("mask", mask.clone()), ("grow_mask_by", i(6))]);
    let fl = latent(&fi[0]);
    let mk = fl.noise_mask.as_ref().unwrap();
    assert!(mk.iter().any(|v| *v > 0.5) && mk.iter().any(|v| *v < 0.5));
    let ic = t.run("InpaintModelConditioning", vec![("positive", p[0].clone()), ("negative", p[0].clone()), ("vae", v[0].clone()), ("pixels", img), ("mask", mask), ("noise_mask", Value::Bool(true))]);
    assert_eq!(ic.len(), 3);
    assert!(cond(&ic[0]).0[0].concat.is_some() && latent(&ic[2]).noise_mask.is_some());
}

#[test]
fn a_noise_mask_keeps_the_masked_out_part_of_the_latent() {
    let t = T::new("nmask", &[("diffusion_models", "zimage_a.safetensors"), ("text_encoders", "te.safetensors")]);
    let m = t.run("UNETLoader", vec![("unet_name", s("zimage_a.safetensors")), ("weight_dtype", s("default"))]);
    let c = t.run("CLIPLoader", vec![("clip_name", s("te.safetensors")), ("type", s("lumina2"))]);
    let p = t.run("CLIPTextEncode", vec![("text", s("x")), ("clip", c[0].clone())]);
    // a latent of ones; the mask lets the sampler change the left half only
    let ones = Value::Latent(Arc::new(Latent::new(vec![1.0; 16 * 8 * 8], 1, 16, 1, 8, 8)));
    let mut mk = vec![0f32; 64 * 64];
    for y in 0..64 { for x in 0..32 { mk[y * 64 + x] = 1.0; } }
    let masked = t.run("SetLatentNoiseMask", vec![("samples", ones), ("mask", Value::Mask(Arc::new(Image { data: mk, b: 1, h: 64, w: 64, c: 1 })))]);
    let out = t.run("KSampler", vec![("model", m[0].clone()), ("seed", i(2)), ("steps", i(4)), ("cfg", f(1.0)), ("sampler_name", s("euler")), ("scheduler", s("simple")), ("positive", p[0].clone()), ("negative", p[0].clone()), ("latent_image", masked[0].clone()), ("denoise", f(1.0))]);
    let l = latent(&out[0]);
    let (mut kept, mut changed) = (0, 0);
    for ch in 0..16 { for y in 0..8 { for x in 0..8 {
        let v = l.data[(ch * 8 + y) * 8 + x];
        if x >= 5 && (v - 1.0).abs() < 1e-4 { kept += 1; }
        if x < 3 && (v - 1.0).abs() > 1e-2 { changed += 1; }
    } } }
    assert!(kept > 16 * 8 * 3 / 2, "kept {kept}");
    assert!(changed > 16 * 8 * 3 / 2, "changed {changed}");
}

#[test]
fn upscale_model_and_encode_nodes() {
    let t = T::new("up", &[("upscale_models", "x2.safetensors"), ("vae", "ae.safetensors")]);
    let u = t.run("UpscaleModelLoader", vec![("model_name", s("x2.safetensors"))]);
    let img = Value::Image(Arc::new(Image { data: (0..2 * 6 * 8 * 3).map(|k| (k % 5) as f32 / 5.0).collect(), b: 2, h: 6, w: 8, c: 3 }));
    let out = t.run("ImageUpscaleWithModel", vec![("upscale_model", u[0].clone()), ("image", img)]);
    match &out[0] { Value::Image(i) => assert_eq!((i.b, i.h, i.w), (2, 12, 16)), _ => panic!() }
}

#[test]
fn primitives_pass_their_values() {
    let t = T::new("prim", &[]);
    assert!(matches!(t.run("PrimitiveInt", vec![("value", i(7))])[0], Value::Int(7)));
    assert!(matches!(t.run("PrimitiveFloat", vec![("value", f(0.5))])[0], Value::Float(v) if v == 0.5));
    assert!(matches!(&t.run("PrimitiveString", vec![("value", s("a"))])[0], Value::Str(v) if v == "a"));
    assert!(matches!(&t.run("PrimitiveStringMultiline", vec![("value", s("a\nb"))])[0], Value::Str(v) if v == "a\nb"));
    assert!(matches!(t.run("PrimitiveBoolean", vec![("value", Value::Bool(true))])[0], Value::Bool(true)));
    let sig = t.run("ManualSigmas", vec![("sigmas", s("1, 0.5 0.25,0"))]);
    match &sig[0] { Value::Sigmas(v) => assert_eq!(v.as_slice(), &[1.0, 0.5, 0.25, 0.0]), _ => panic!() }
}

#[test]
fn sampling_sends_previews_progress_and_text() {
    let t = T::new("prev", &[("diffusion_models", "zimage_a.safetensors"), ("text_encoders", "te.safetensors")]);
    let m = t.run("UNETLoader", vec![("unet_name", s("zimage_a.safetensors")), ("weight_dtype", s("default"))]);
    let c = t.run("CLIPLoader", vec![("clip_name", s("te.safetensors")), ("type", s("lumina2"))]);
    let p = t.run("CLIPTextEncode", vec![("text", s("x")), ("clip", c[0].clone())]);
    let lat = t.run("EmptySD3LatentImage", size(64, 48));
    t.run("KSampler", vec![("model", m[0].clone()), ("seed", i(2)), ("steps", i(4)), ("cfg", f(1.0)), ("sampler_name", s("heun")), ("scheduler", s("simple")), ("positive", p[0].clone()), ("negative", p[0].clone()), ("latent_image", lat[0].clone()), ("denoise", f(1.0))]);
    let prev = t.ev.previews.lock().unwrap();
    assert_eq!(prev.len(), 4);
    for j in prev.iter() {
        assert_eq!(&j[..2], &[0xff, 0xd8], "a JPEG");
        let img = image::load_from_memory(j).unwrap();
        assert_eq!((img.width(), img.height()), (8, 6));
    }
    assert_eq!(t.ev.progress.lock().unwrap().last(), Some(&(4, 4)));
    assert_eq!(t.ev.texts.lock().unwrap().last().unwrap(), "step 4/4");
}

#[test]
fn flux2_scheduler_matches_the_recorded_schedules() {
    let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!("fixtures/flux2_scheduler.json")).unwrap();
    let t = T::new("f2s", &[]);
    for c in &cases {
        let (st, w, h) = (c["steps"].as_i64().unwrap(), c["width"].as_i64().unwrap(), c["height"].as_i64().unwrap());
        let out = t.run("Flux2Scheduler", vec![("steps", i(st)), ("width", i(w)), ("height", i(h))]);
        let want: Vec<f64> = c["sigmas"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        match &out[0] {
            Value::Sigmas(g) => {
                assert_eq!(g.len(), want.len());
                assert!(g.iter().zip(&want).all(|(a, b)| (*a as f64 - b).abs() < 1e-5), "{st} {w}x{h}: {g:?} vs {want:?}");
            }
            _ => panic!(),
        }
    }
}

#[test]
fn text_encoder_sets_load_and_encode_on_the_stand_in() {
    let t = T::new("sets", &[("text_encoders", "clip_l.safetensors"), ("text_encoders", "clip_g.safetensors"), ("text_encoders", "t5xxl.safetensors")]);
    let dual = t.run("DualCLIPLoader", vec![("clip_name1", s("clip_l.safetensors")), ("clip_name2", s("t5xxl.safetensors")), ("type", s("flux"))]);
    let Value::Clip(c) = &dual[0] else { panic!("not a clip") };
    assert_eq!((c.target.as_str(), c.extra.len()), ("flux1", 1));
    let triple = t.run("TripleCLIPLoader", vec![("clip_name1", s("clip_l.safetensors")), ("clip_name2", s("clip_g.safetensors")), ("clip_name3", s("t5xxl.safetensors"))]);
    let Value::Clip(c) = &triple[0] else { panic!("not a clip") };
    assert_eq!((c.target.as_str(), c.extra.len()), ("sd3", 2));
    let out = t.run("CLIPTextEncodeSD3", vec![("clip", triple[0].clone()), ("clip_l", s("a")), ("clip_g", s("b")), ("t5xxl", s("c")), ("empty_padding", s("none"))]);
    assert_eq!(cond(&out[0]).0.len(), 1);
    let sdxl = t.run("DualCLIPLoader", vec![("clip_name1", s("clip_l.safetensors")), ("clip_name2", s("clip_g.safetensors")), ("type", s("sdxl"))]);
    let Value::Clip(c) = &sdxl[0] else { panic!("not a clip") };
    assert_eq!(c.target, "sdxl");
}
