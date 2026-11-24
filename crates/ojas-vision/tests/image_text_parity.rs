//! A two-tower image–text GGUF on the CPU against the original checkpoint's embeddings.
//!
//! `scripts/convert_image_text.py` writes the model file and `scripts/image_text_reference.py`
//! the reference (texts with their padded ids, images with the preprocessed input beside them):
//!
//! ```text
//! OJAS_IMAGE_TEXT_GGUF=~/models/image-text.gguf OJAS_IMAGE_TEXT_REFERENCE=~/models/image-text-reference.jsonl \
//!     cargo test --release -p ojas-vision --test image_text_parity -- --ignored --nocapture
//! ```
//!
//! Every text must tokenize to the reference's ids and embed within cosine 0.999 of it; every
//! image must too, given the reference's own preprocessed input. An image decoded and resized
//! here differs from the reference in the resize alone (no antialiasing, as the device crop
//! kernel resizes), so it is held to 0.95 and to ranking the texts as the reference does.

use ojas_vision::{Frame, ImageText, Runtime, RuntimeCfg};
use serde_json::Value;

fn path(var: &str) -> String {
    let p = std::env::var(var).unwrap_or_else(|_| panic!("set {var}"));
    match p.strip_prefix("~/") {
        Some(rest) => format!("{}/{rest}", std::env::var("HOME").expect("HOME")),
        None => p,
    }
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array().expect("an array").iter().map(|x| x.as_f64().expect("a number") as f32).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| *p as f64 * *q as f64).sum::<f64>();
    (dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()) as f32
}

fn best(image: &[f32], texts: &[Vec<f32>]) -> usize {
    (0..texts.len()).max_by(|&a, &b| cosine(image, &texts[a]).total_cmp(&cosine(image, &texts[b]))).expect("texts")
}

#[test]
#[ignore = "needs OJAS_IMAGE_TEXT_GGUF and OJAS_IMAGE_TEXT_REFERENCE"]
fn both_towers_match_the_reference() {
    let reference = path("OJAS_IMAGE_TEXT_REFERENCE");
    let lines: Vec<Value> = std::fs::read_to_string(&reference).expect("the reference file").lines()
        .filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).expect("a JSON line")).collect();
    let model: ImageText = Runtime::new(RuntimeCfg::default()).unwrap().image_text(&path("OJAS_IMAGE_TEXT_GGUF")).expect("the model");

    let (mut ours_texts, mut their_texts, mut names) = (vec![], vec![], vec![]);
    let mut lowest = 1.0f32;
    for line in lines.iter().filter(|l| l.get("text").is_some()) {
        let text = line["text"].as_str().unwrap();
        let ids: Vec<u32> = line["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let mine = model.tokens(text);
        assert_eq!(ids.len(), model.max_tokens(), "{text:?}: the reference is not padded to the context");
        assert_eq!(mine[..], ids[..mine.len()], "{text:?}: token ids");
        assert!(ids[mine.len()..].windows(2).all(|w| w[0] == w[1]), "{text:?}: the reference continues past our tokens");
        let (ours, theirs) = (model.embed_text(text).expect("a text embedding"), floats(&line["embedding"]));
        let cos = cosine(&ours, &theirs);
        println!("text  {cos:.6}  {} tokens  {text:?}", mine.len());
        assert!(cos >= 0.999, "{text:?}: cosine {cos}");
        lowest = lowest.min(cos);
        ours_texts.push(ours);
        their_texts.push(theirs);
        names.push(text);
    }

    let dir = std::path::Path::new(&reference).parent().expect("the reference's directory");
    let mut images = 0;
    for line in lines.iter().filter(|l| l.get("image").is_some()) {
        let file = line["image"].as_str().unwrap();
        let theirs = floats(&line["embedding"]);
        let bytes = std::fs::read(dir.join(line["pixels"].as_str().unwrap())).expect("the preprocessed input");
        let pixels: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        let tower = cosine(&model.embed_pixels(&pixels).expect("an image embedding"), &theirs);
        let (w, h, rgb) = ojas_cpu::vit_preprocess::decode_rgb8_path(file).expect("the image");
        let ours = model.embed_image(&Frame::Rgb8 { w, h, data: &rgb }).expect("an image embedding");
        let resized = cosine(&ours, &theirs);
        println!("image {tower:.6} on the reference's input, {resized:.6} resized here  {w}x{h}  {file}");
        assert!(tower >= 0.999, "{file}: cosine {tower} on the reference's input");
        assert!(resized >= 0.95, "{file}: cosine {resized} resized here");
        lowest = lowest.min(tower);
        if !ours_texts.is_empty() {
            let (mine, want) = (best(&ours, &ours_texts), best(&theirs, &their_texts));
            let c = cosine(&ours, &ours_texts[mine]);
            println!("      closest text: {:?} (cosine {c:.4}, match probability {:.4})", names[mine], model.match_probability(c));
            assert_eq!(mine, want, "{file}: closest text is {:?}, the reference's is {:?}", names[mine], names[want]);
        }
        images += 1;
    }
    println!("{} texts, {images} images, lowest cosine {lowest:.6}", ours_texts.len());
    assert!(!ours_texts.is_empty() || images > 0, "the reference file is empty");
}
