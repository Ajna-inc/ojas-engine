//! The video nodes end to end through the node functions: pictures and sound to a file and back.
//! (The component outputs and their types were recorded from a stock install: fps as given, bit depth 8,
//! colour space "sRGB", sound absent when none was given.)
use ojas_comfy_server::engine::mock::Mock;
use ojas_comfy_server::testing::{env, run_node, Events};
use ojas_comfy_server::value::*;
use std::sync::Arc;

fn clip(b: usize, h: usize, w: usize) -> Arc<Image> {
    let data = (0..b * h * w * 3).map(|k| ((k as f32 * 0.013).sin() * 0.5 + 0.5) * 0.9).collect();
    Arc::new(Image { data, b, h, w, c: 3 })
}

#[test]
fn a_clip_survives_create_save_load_components() {
    let dir = std::env::temp_dir().join(format!("ocs-video-{}", std::process::id()));
    let e = env(&dir, &[]);
    let ev = Events::new();
    let frames = clip(5, 16, 24);
    let wave: Vec<f32> = (0..2 * 4410).map(|k| ((k % 4410) as f32 * 0.05).sin() * 0.5).collect();
    let audio = Arc::new(Audio { data: wave.clone(), b: 1, channels: 2, samples: 4410, rate: 44100 });
    let v = run_node(&Mock, &e, &ev, "CreateVideo", vec![("images", Value::Image(frames.clone())), ("fps", Value::Float(12.5)), ("audio", Value::Audio(audio))]).unwrap().values.remove(0);
    let saved = run_node(&Mock, &e, &ev, "SaveVideo", vec![("video", v), ("filename_prefix", Value::Str("clips/test".into())), ("format", Value::Str("auto".into()))]).unwrap();
    let ui = saved.ui.unwrap();
    let name = ui["images"][0]["filename"].as_str().unwrap().to_string();
    assert_eq!(name, "test_00001_.avi");
    assert_eq!(ui["animated"][0], true);
    // the file is where the output folder says, and the next save counts on
    std::fs::copy(dir.join("output/clips").join(&name), dir.join("input/clip.avi")).unwrap();
    let again = run_node(&Mock, &e, &ev, "SaveVideo", vec![("video", Value::Video(Arc::new(Video { frames: frames.clone(), fps: 12.5, audio: None }))), ("filename_prefix", Value::Str("clips/test".into()))]).unwrap();
    assert_eq!(again.ui.unwrap()["images"][0]["filename"], "test_00002_.avi");

    let loaded = run_node(&Mock, &e, &ev, "LoadVideo", vec![("file", Value::Str("clip.avi".into()))]).unwrap().values.remove(0);
    let out = run_node(&Mock, &e, &ev, "GetVideoComponents", vec![("video", loaded)]).unwrap().values;
    let (Value::Image(got), Value::Audio(snd), Value::Float(fps), Value::Int(bits), Value::Str(cs)) = (&out[0], &out[1], &out[2], &out[3], &out[4]) else { panic!("outputs of the wrong kinds") };
    assert_eq!((got.b, got.h, got.w, got.c), (5, 16, 24, 3));
    assert!((fps - 12.5).abs() < 1e-3, "fps {fps}");
    assert_eq!((*bits, cs.as_str()), (8, "sRGB"));
    // Motion-JPEG is lossy: a smooth clip comes back within a few levels of 255
    let worst = got.data.iter().zip(&frames.data).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(worst < 0.08, "worst frame difference {worst}");
    assert_eq!((snd.channels, snd.samples, snd.rate), (2, 4410, 44100));
    let sw = snd.data.iter().zip(&wave).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(sw < 1e-4, "sound difference {sw}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn no_sound_gives_an_empty_sound_and_other_containers_are_refused_by_name() {
    let dir = std::env::temp_dir().join(format!("ocs-video2-{}", std::process::id()));
    let e = env(&dir, &[]);
    let ev = Events::new();
    let v = run_node(&Mock, &e, &ev, "CreateVideo", vec![("images", Value::Image(clip(2, 8, 8))), ("fps", Value::Float(24.0))]).unwrap().values.remove(0);
    let out = run_node(&Mock, &e, &ev, "GetVideoComponents", vec![("video", v)]).unwrap().values;
    let Value::Audio(a) = &out[1] else { panic!() };
    assert_eq!(a.samples, 0);
    std::fs::write(dir.join("input/not.mp4"), b"\0\0\0\x18ftypmp42").unwrap();
    let err = run_node(&Mock, &e, &ev, "LoadVideo", vec![("file", Value::Str("not.mp4".into()))]).err().unwrap();
    assert!(format!("{err:#}").contains("Motion-JPEG"), "{err:#}");
    let _ = std::fs::remove_dir_all(&dir);
}
