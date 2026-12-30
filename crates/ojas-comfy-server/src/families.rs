//! What each model family brings to sampling: its latent format (the map `process_in` applies per
//! channel), whether it is a flow or a discrete epsilon model, and its noise table. The numbers are
//! in `families.json`, recorded from a stock install by `tools/record_families.py` (observed, not
//! transcribed); this module reads them and picks the table that reproduces the recorded sigma range.

use crate::sched::Sampling;
use serde_json::Value as Json;
use std::sync::OnceLock;

pub struct Family {
    pub id: &'static str,
    pub title: &'static str,
    /// Latent channels as the sampler sees them (FLUX.2's are packed 2x2: 128).
    pub channels: usize,
    /// Pixels per latent pixel in each direction (the autoencoder's spatial scale).
    pub spatial: usize,
    pub flow: bool,
    pub video: bool,
    /// `process_in(x) = (x - shift) * scale`, per channel (one value means all channels).
    pub scale: Vec<f32>,
    pub shift: Vec<f32>,
    pub sampling: Sampling,
    /// The latent-to-colour projection of the previews: one row of three per channel (or per channel of the unpacked latent), and a bias.
    pub rgb: Vec<[f32; 3]>,
    pub rgb_bias: [f32; 3],
}

impl Family {
    pub fn scale_of(&self, c: usize) -> f32 {
        self.scale[c % self.scale.len()]
    }
    pub fn shift_of(&self, c: usize) -> f32 {
        self.shift[c % self.shift.len()]
    }
    /// `process_in` on a latent `[b][c][rest]`.
    pub fn process_in(&self, data: &mut [f32], b: usize, c: usize) {
        let rest = data.len() / (b * c);
        for k in 0..b * c {
            let (sc, sh) = (self.scale_of(k % c), self.shift_of(k % c));
            for v in &mut data[k * rest..(k + 1) * rest] {
                *v = (*v - sh) * sc;
            }
        }
    }
    /// The inverse, `process_out`.
    pub fn process_out(&self, data: &mut [f32], b: usize, c: usize) {
        let rest = data.len() / (b * c);
        for k in 0..b * c {
            let (sc, sh) = (self.scale_of(k % c), self.shift_of(k % c));
            for v in &mut data[k * rest..(k + 1) * rest] {
                *v = *v / sc + sh;
            }
        }
    }
}

fn table() -> &'static Json {
    static T: OnceLock<Json> = OnceLock::new();
    T.get_or_init(|| serde_json::from_str(include_str!("families.json")).expect("families.json"))
}

/// The noise table behind a recorded entry: a flow model's table is either `shift` on 1000 entries,
/// or `exp(shift)` on 10000 (the FLUX family's), whichever reproduces the recorded smallest sigma.
fn sampling_of(entry: &Json) -> (Sampling, bool) {
    let s = &entry["sampling"];
    let (smin, smax) = (s["sigma_min"].as_f64().unwrap(), s["sigma_max"].as_f64().unwrap());
    let Some(shift) = s["shift"].as_f64() else {
        // a discrete epsilon model: the linear schedule of the Stable Diffusion releases
        let t = Sampling::sd_linear();
        let tab = t.table_ends();
        debug_assert!((tab.0 - smin).abs() < 1e-4 * smin && (tab.1 - smax).abs() < 1e-4 * smax);
        return (t, false);
    };
    let mult = s["multiplier"].as_f64().unwrap_or(1.0);
    let close = |a: f64| (a - smin).abs() <= 1e-4 * smin;
    let plain = Sampling::Flow { shift, multiplier: mult, n: 1000 };
    let exp = Sampling::Flow { shift: shift.exp(), multiplier: mult, n: 10000 };
    if close(plain.table_ends().0) {
        (plain, true)
    } else {
        debug_assert!(close(exp.table_ends().0), "no table for sigma_min {smin} shift {shift}");
        (exp, true)
    }
}

fn build(id: &'static str, title: &'static str, key: &str, spatial: usize, video: bool) -> Family {
    let e = &table()[key];
    let (sampling, flow) = sampling_of(e);
    let f = |k: &str| e[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<f32>>();
    let rgb: Vec<[f32; 3]> = e["rgb"].as_array().map(|a| a.iter().map(|r| { let r = r.as_array().unwrap(); [r[0].as_f64().unwrap() as f32, r[1].as_f64().unwrap() as f32, r[2].as_f64().unwrap() as f32] }).collect()).unwrap_or_default();
    let b = e["rgb_bias"].as_array().map(|a| [a[0].as_f64().unwrap() as f32, a[1].as_f64().unwrap() as f32, a[2].as_f64().unwrap() as f32]).unwrap_or([0.0; 3]);
    Family { id, title, channels: e["channels"].as_u64().unwrap() as usize, spatial, flow, video, scale: f("scale"), shift: f("shift"), sampling, rgb, rgb_bias: b }
}

/// The family for the architecture a model file declares (`ojas_dit_info`'s name, or an SD checkpoint's);
/// `out_channels` tells Wan 2.1 from Wan 2.2's 5B, `guided` FLUX.1 dev from schnell.
pub fn family_for(arch: &str, out_channels: usize, guided: bool) -> Option<Family> {
    Some(match arch {
        "zimage" => build("zimage", "Z-Image", "zimage", 8, false),
        "lumina2" => build("lumina2", "Lumina-Image 2", "lumina2", 8, false),
        "flux1" => build("flux1", "FLUX.1", if guided { "flux1_dev" } else { "flux1_schnell" }, 8, false),
        "chroma" => build("chroma", "Chroma", "chroma", 8, false),
        "flux2" => build("flux2", "FLUX.2", "flux2", 16, false),
        "krea2" => build("krea2", "Krea-2", "krea2", 8, false),
        "qwen_image21" => build("qwen_image21", "Qwen-Image 2.1", "qwen_image21", 16, false),
        "qwen_image" => build("qwen_image", "Qwen-Image", "qwen_image", 8, false),
        "sd3" => build("sd3", "SD3", "sd3", 8, false),
        "auraflow" => build("auraflow", "AuraFlow", "auraflow", 8, false),
        "wan" if out_channels == 48 => build("wan22", "Wan 2.2 (5B)", "wan22_5b", 16, true),
        "wan" => build("wan21", "Wan 2.1", "wan21", 8, true),
        "hidream" => build("hidream", "HiDream", "hidream", 8, false),
        "kandinsky5" | "kandinsky5_image" => build("kandinsky5", "Kandinsky 5", "kandinsky5_image", 8, false),
        "omnigen2" => build("omnigen2", "OmniGen2", "omnigen2", 8, false),
        "moss" | "moss_image" => build("moss_image", "MOSS-Image", "moss_image", 16, false),
        "anima" => build("anima", "Anima", "anima", 8, false),
        "boogu" => build("boogu", "Boogu", "boogu", 8, false),
        "ernie" => build("ernie", "ERNIE-Image", "ernie", 16, false),
        "lens" => build("lens", "Lens", "lens", 16, false),
        "longcat" => build("longcat", "LongCat-Image", "longcat", 8, false),
        "ming_image" => build("ming_image", "Ming-Image", "ming_image", 8, false),
        "pixeldit" => build("pixeldit", "PixelDiT", "pixeldit", 1, false),
        "hunyuan_video" => build("hunyuan_video", "HunyuanVideo", "hunyuan_video", 8, true),
        "hunyuan_video15" => build("hunyuan_video15", "HunyuanVideo 1.5", "hunyuan_video15", 16, true),
        "ltxv" => build("ltxv", "LTX-Video", "ltxv", 32, true),
        "ltxav" => build("ltxav", "LTX-2", "ltxav", 32, true),
        "sdxl" => build("sdxl", "SDXL", "sdxl", 8, false),
        "sd15" => build("sd15", "SD 1.5", "sd15", 8, false),
        _ => return None,
    })
}

/// The entries of the recorded table that `family_for` does not name directly (for tests).
pub fn recorded_keys() -> Vec<String> {
    table().as_object().unwrap().keys().cloned().collect()
}
