//! Flow-matching generation models (video with synchronised audio).
//!
//! `ltx` holds the first model family. Every operator has a CPU reference here, written from
//! the published reference formulas, that a device kernel is checked against node by node.
#![forbid(unsafe_code)]

pub mod auraflow;
pub mod avi;
pub mod control;
pub mod chroma;
pub mod cosmos2;
pub mod convrot;
pub mod flux1;
pub mod esrgan;
pub mod flux2;
pub mod hidream;
pub mod hydit;
pub mod kandinsky5;
pub mod krea2;
pub mod lora;
pub mod ltx;
pub mod minimax;
pub mod minimax_audio;
pub mod minimax_video;
pub mod minimax_video_enc;
pub mod minimax_video_sol;
pub mod mmdit;
pub mod moss;
pub mod pixart;
pub mod omnigen2;
pub mod placing;
pub mod qwen_image;
pub mod qwen_image_v1;
pub mod sd3;
pub mod seedvr2;
pub mod seedvr2_vae;
pub mod source;
pub mod t2i_adapter;
pub mod textenc;
pub mod unet;
pub mod update;
pub mod vae;
pub mod wan;
pub mod zimage;

/// The L2 norm of the difference over that of `want`.
pub fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "sizes differ");
    let (n, d) = got.iter().zip(want).fold((0.0f64, 0.0f64), |(n, d), (&a, &b)| (n + f64::from(a - b).powi(2), d + f64::from(b).powi(2)));
    (n / d.max(1e-300)).sqrt()
}
