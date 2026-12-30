//! The text-encoder nodes on the real engine, against ComfyUI's own encoders on the files
//! `scripts/textenc_set_reference.py` writes (`OJAS_TE_SET_REF`; the engine's library is `OJAS_LIB`).
use ojas_comfy_server::engine::ffi::Ffi;
use ojas_comfy_server::engine::Engine;
use ojas_comfy_server::nodes::Env;
use ojas_comfy_server::testing::{run_node, Events};
use ojas_comfy_server::value::*;
use ojas_formats::safetensors::SafeTensors;
use std::collections::HashMap;
use std::path::PathBuf;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (n, d) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(n, d), (&x, &y)| (n + f64::from(x - y).powi(2), d + f64::from(y).powi(2)));
    (n / d.max(1e-30)).sqrt()
}

fn s(v: &str) -> Value {
    Value::Str(v.into())
}

#[test]
#[ignore = "needs a CUDA device, OJAS_LIB and OJAS_TE_SET_REF"]
fn loaders_and_encode_nodes_match_comfyui() {
    let (Ok(lib), Ok(dir)) = (std::env::var("OJAS_LIB"), std::env::var("OJAS_TE_SET_REF")) else { return };
    let dir = PathBuf::from(dir);
    let engine = Ffi::open(std::path::Path::new(&lib), Some(dir.clone()), 0).unwrap();
    let tmp = std::env::temp_dir().join(format!("ocs-sets-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let env = Env { output: tmp.clone(), input: tmp.clone(), temp: tmp.clone(), models: HashMap::from([("text_encoders".to_string(), vec![dir.clone()])]) };
    let ev = Events::new();
    let golden = SafeTensors::open(&dir.join("golden.safetensors").to_string_lossy()).unwrap();
    let run = |class: &str, inputs: Vec<(&str, Value)>| run_node(&engine, &env, &ev, class, inputs).unwrap_or_else(|e| panic!("{class}: {e:#}")).values;
    let check = |what: &str, v: &Value, case: &str| {
        let Value::Cond(c) = v else { panic!("not a conditioning") };
        let item = &c.0[0];
        let (r, p) = (rel_l2(&item.data, &golden.f32(&format!("{case}.rows")).unwrap()), rel_l2(item.pooled.as_ref().unwrap(), &golden.f32(&format!("{case}.pooled")).unwrap()));
        eprintln!("{what} ({case}): rows {r:.2e}, pooled {p:.2e}");
        assert!(r < 2e-2 && p < 2e-2, "{what}: rows {r}, pooled {p}");
    };
    // FLUX.1: DualCLIPLoader, CLIPTextEncodeFlux (the cases' "separate" prompts)
    let flux = run("DualCLIPLoader", vec![("clip_name1", s("t5xxl.safetensors")), ("clip_name2", s("clip_l.safetensors")), ("type", s("flux"))]);
    let out = run("CLIPTextEncodeFlux", vec![("clip", flux[0].clone()), ("clip_l", s("a red fox")), ("t5xxl", s("a fox standing in a field of tall grass at dawn")), ("guidance", Value::Float(3.5))]);
    check("flux1", &out[0], "flux1.separate");
    // SD3: TripleCLIPLoader, CLIPTextEncodeSD3 and the plain node
    let sd3 = run("TripleCLIPLoader", vec![("clip_name1", s("clip_l.safetensors")), ("clip_name2", s("clip_g.safetensors")), ("clip_name3", s("t5xxl.safetensors"))]);
    let out = run("CLIPTextEncodeSD3", vec![("clip", sd3[0].clone()), ("clip_l", s("a red fox")), ("clip_g", s("blue sky over green hills, (wide:1.2) angle")), ("t5xxl", s("a fox standing in a field of tall grass at dawn")), ("empty_padding", s("none"))]);
    check("sd3", &out[0], "sd3.separate");
    let out = run("CLIPTextEncode", vec![("clip", sd3[0].clone()), ("text", s("a red fox in the snow, detailed photo"))]);
    check("sd3 plain", &out[0], "sd3.plain");
    // SDXL: DualCLIPLoader
    let sdxl = run("DualCLIPLoader", vec![("clip_name1", s("clip_l.safetensors")), ("clip_name2", s("clip_g.safetensors")), ("type", s("sdxl"))]);
    let out = run("CLIPTextEncode", vec![("clip", sdxl[0].clone()), ("text", s("a red fox in the snow, detailed photo"))]);
    check("sdxl", &out[0], "sdxl.plain");
    // a checkpoint that carries its encoders (what CheckpointLoaderSimple hands the text node)
    for (target, file, case) in [("flux1", "checkpoint_flux1", "flux1.plain"), ("sd3", "checkpoint_sd3", "sd3.plain")] {
        let text = engine.open_text(&dir.join(format!("{file}.safetensors")), target).unwrap();
        let e = text.encode("a red fox in the snow, detailed photo").unwrap();
        let (r, p) = (rel_l2(&e.data, &golden.f32(&format!("{case}.rows")).unwrap()), rel_l2(e.pooled.as_ref().unwrap(), &golden.f32(&format!("{case}.pooled")).unwrap()));
        eprintln!("checkpoint {target}: rows {r:.2e}, pooled {p:.2e}");
        assert!(r < 2e-2 && p < 2e-2);
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
