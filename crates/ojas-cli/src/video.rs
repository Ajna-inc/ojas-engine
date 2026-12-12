//! `ojas video`: a text prompt, and optionally a picture, to a clip with sound with the
//! LTX-2.5 distilled model. `ojas video-serve` is the same over HTTP with the models kept
//! loaded between clips.

#[cfg(not(feature = "cuda"))]
use anyhow::Result;
#[cfg(not(feature = "cuda"))]
use crate::flags::RunOpts;

#[cfg(not(feature = "cuda"))]
pub fn video(_dir: &str, _prompt: Option<&str>, _o: &RunOpts) -> Result<()> {
    anyhow::bail!("`ojas video` needs a CUDA build (--features cuda)")
}

#[cfg(not(feature = "cuda"))]
pub fn video_serve(_dir: &str, _o: &RunOpts) -> Result<()> {
    anyhow::bail!("`ojas video-serve` needs a CUDA build (--features cuda)")
}

#[cfg(feature = "cuda")]
pub use imp::{video, video_serve};

#[cfg(feature = "cuda")]
mod imp {
    use std::io::BufReader;
    use std::net::TcpListener;

    use anyhow::{ensure, Context, Result};
    use base64::Engine;
    use ojas_cuda::ltx::{Clip, Generated, LtxFiles, LtxGpu, Look, Picture, Session, SAMPLE_RATE};
    use ojas_diffusion::ltx::enhance::{picture_size, Sampling};
    use serde_json::{json, Value};

    use crate::access::Auth;
    use crate::flags::RunOpts;
    use crate::vserve::{read_request, send, send_err, send_json};

    /// The largest clip the server takes: more does not fit beside the resident models.
    const MAX_PIXELS: usize = 1920 * 1088;
    const MAX_FRAMES: usize = 241;

    /// The model's files under one folder.
    struct Files {
        transformer: String,
        upscaler: String,
        video_vae: String,
        audio_vae: String,
        text_encoder: String,
        enhancer: Option<String>,
    }

    impl Files {
        fn find(dir: &str, dit: Option<&String>) -> Result<Files> {
            let mut files = Vec::new();
            collect(std::path::Path::new(dir), 2, &mut files)?;
            files.sort();
            // the first file whose name holds every word
            let find = |words: &[&str], ext: &str| -> Option<&String> {
                files.iter().find(|f| {
                    let name = f.rsplit('/').next().unwrap_or(f).to_lowercase();
                    name.ends_with(ext) && words.iter().all(|w| name.contains(w))
                })
            };
            let need = |words: &[&str]| find(words, ".safetensors").cloned().with_context(|| format!("no .safetensors file named like {words:?} under {dir}"));
            let transformer = match dit {
                Some(p) => p.clone(),
                None => find(&["ltx", "q4_k"], ".gguf").or_else(|| find(&["ltx", "transformer"], ".gguf")).or_else(|| find(&["ltx", "transformer"], ".safetensors")).context("no transformer (.gguf or .safetensors) found; name one with --dit")?.clone(),
            };
            Ok(Files { transformer, upscaler: need(&["upscaler"])?, video_vae: need(&["video-vae"])?, audio_vae: need(&["audio-vae"])?, text_encoder: need(&["gemma", "ltx"])?, enhancer: find(&["gemma", "e2b"], ".safetensors").cloned() })
        }

        fn refs(&self) -> LtxFiles<'_> {
            LtxFiles { transformer: &self.transformer, upscaler: &self.upscaler, video_vae: &self.video_vae, audio_vae: &self.audio_vae, text_encoder: &self.text_encoder, enhancer: self.enhancer.as_deref() }
        }
    }

    fn check(clip: &Clip) -> Result<()> {
        ensure!(clip.width > 0 && clip.height > 0 && clip.width % 64 == 0 && clip.height % 64 == 0, "width and height must be multiples of 64");
        ensure!(clip.width.saturating_mul(clip.height) <= MAX_PIXELS, "the largest frame is 1920x1088");
        ensure!(clip.frames % 8 == 1 && clip.frames <= MAX_FRAMES, "frames must be 8k + 1, at most {MAX_FRAMES}");
        ensure!((1..=60).contains(&clip.fps), "fps must be 1 to 60");
        Ok(())
    }

    /// An encoded picture of any format (told by its content) at both stage sizes.
    fn picture(bytes: &[u8], clip: &Clip) -> Result<Picture> {
        let img = image::load_from_memory(bytes).context("decoding the picture")?.to_rgb8();
        Ok(Picture { half: planes(&img, clip.width / 2, clip.height / 2)?, full: planes(&img, clip.width, clip.height)? })
    }

    /// The picture as the enhancer is shown it: cropped like the first frame, at the size its
    /// token budget allows, `[h][w][3]` in 0..1.
    fn glance(bytes: &[u8], clip: &Clip) -> Result<(Vec<f32>, usize, usize)> {
        let img = image::load_from_memory(bytes).context("decoding the picture")?.to_rgb8();
        let cut = crop(&img, clip.width, clip.height);
        let (h, w) = picture_size(cut.height() as usize, cut.width() as usize);
        let sized = image::imageops::resize(&cut, w as u32, h as u32, image::imageops::FilterType::CatmullRom);
        Ok((sized.into_raw().into_iter().map(|v| f32::from(v) / 255.0).collect(), h, w))
    }

    /// `prompt` written out by the language model, which sees the picture if there is one.
    fn write_out(ltx: &LtxGpu, session: &mut Session, prompt: &str, image: Option<&[u8]>, clip: &Clip, log: &mut dyn FnMut(String)) -> Result<String> {
        let seen = image.map(|b| glance(b, clip)).transpose()?;
        let look = seen.as_ref().map(|(rgb, height, width)| Look { rgb, height: *height, width: *width });
        let written = ltx.enhance(session, prompt, look.as_ref(), &Sampling::default(), clip.seed)?;
        log(format!("prompt written: {written}"));
        Ok(written)
    }

    fn avi(g: &Generated, clip: &Clip) -> Result<Vec<u8>> {
        ojas_diffusion::avi::encode(&g.rgb, clip.width, clip.height, clip.fps, &g.audio, SAMPLE_RATE as u32, 92)
    }

    pub fn video(dir: &str, prompt: Option<&str>, o: &RunOpts) -> Result<()> {
        let prompt = prompt.map(str::to_string).or_else(|| o.prompt.clone()).context("video needs a prompt")?;
        let files = Files::find(dir, o.dit.as_ref())?;
        let size = o.size.as_deref().unwrap_or("1280x704");
        let (w, h) = size.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))).context("--size is WIDTHxHEIGHT")?;
        let clip = Clip { width: w, height: h, frames: o.frames.unwrap_or(121), fps: o.fps.unwrap_or(24), seed: u64::from(o.sample.seed) };
        check(&clip)?;
        ensure!(o.images.len() <= 1, "video starts from one --image");
        let image = o.images.first().map(|p| std::fs::read(p).with_context(|| format!("reading {p}"))).transpose()?;
        let start_from = image.as_deref().map(|b| picture(b, &clip)).transpose()?;
        let out = o.out.as_deref().unwrap_or("video.avi");

        let start = std::time::Instant::now();
        let mut gpu = ojas_cuda::CudaGpu::new(0)?;
        let ltx = LtxGpu::new(&mut gpu)?;
        let mut log = |l: String| eprintln!("{l}");
        let mut session = ltx.load_session(&files.refs(), false, &mut log)?;
        let prompt = if o.enhance { write_out(&ltx, &mut session, &prompt, image.as_deref(), &clip, &mut log)? } else { prompt };
        let context = ltx.prompt_context(&mut session, &prompt)?;
        log(format!("prompt encoded at {:.1} s", start.elapsed().as_secs_f64()));
        let g = ltx.generate(&mut session, &context, start_from.as_ref(), &clip, &mut log)?;
        std::fs::write(out, avi(&g, &clip)?).with_context(|| format!("writing {out}"))?;
        eprintln!("{out}: {} frames of {}x{} in {:.1} s", clip.frames, clip.width, clip.height, start.elapsed().as_secs_f64());
        Ok(())
    }

    /// A `/proc/meminfo` figure in bytes, or 0 where the system does not say.
    fn memory(figure: &str) -> u64 {
        let info = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let line = info.lines().find_map(|l| l.strip_prefix(figure)?.strip_prefix(':'));
        line.and_then(|l| l.split_whitespace().next()?.parse::<u64>().ok()).map_or(0, |kb| kb * 1024)
    }

    struct Request {
        prompt: String,
        image: Option<Vec<u8>>,
        clip: Clip,
        enhance: bool,
    }

    fn parse(body: &[u8]) -> Result<Request> {
        let v: Value = serde_json::from_slice(body).context("the body is not JSON")?;
        let prompt = v["prompt"].as_str().map(str::trim).filter(|p| !p.is_empty()).context("`prompt` is needed")?.to_string();
        let number = |key: &str, default: u64| -> Result<u64> {
            match &v[key] {
                Value::Null => Ok(default),
                n => n.as_u64().with_context(|| format!("`{key}` is not a whole number")),
            }
        };
        let clip = Clip {
            width: number("width", 1280)? as usize,
            height: number("height", 704)? as usize,
            frames: number("frames", 121)? as usize,
            fps: number("fps", 24)?.min(1000) as u32,
            seed: number("seed", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64 % 1_000_000))?,
        };
        check(&clip)?;
        let image = match v["image"].as_str().filter(|s| !s.is_empty()) {
            // a data: URL or bare base64
            Some(s) => Some(base64::engine::general_purpose::STANDARD.decode(s.rsplit(',').next().unwrap_or(s).trim()).context("`image` is not base64")?),
            None => None,
        };
        Ok(Request { prompt, image, clip, enhance: v["enhance"].as_bool().unwrap_or(false) })
    }

    /// `ojas video-serve <model folder> [--host H] [--port P] [--token T | --token-file F] [--trust CIDR,…] [--out DIR]`
    pub fn video_serve(dir: &str, o: &RunOpts) -> Result<()> {
        let host = o.host.clone();
        let port = if o.port_set { o.port } else { 8731 };
        let auth = Auth::from_opts(o, "video generation")?;
        let files = Files::find(dir, o.dit.as_ref())?;
        if let Some(out) = &o.out {
            std::fs::create_dir_all(out).with_context(|| format!("creating {out}"))?;
        }
        // bound before loading, so a port in use fails at once
        let listener = TcpListener::bind((host.as_str(), port)).with_context(|| format!("binding {host}:{port}"))?;

        let mut gpu = ojas_cuda::CudaGpu::new(0)?;
        let ltx = LtxGpu::new(&mut gpu)?;
        let mut log = |l: String| eprintln!("{l}");
        // The encoder's weights take 15 GB of host memory and the rest of the server about 8.
        // The blocks moved off the device to decode are held there too: a transformer file
        // larger than 16 GB leaves that much more of itself, which swap may cover.
        let extra = std::fs::metadata(&files.transformer).map_or(0, |m| m.len().saturating_sub(16_000_000_000));
        let available = memory("MemAvailable");
        let keep_text = available > 24 << 30 && available + memory("SwapFree") > (24 << 30) + extra;
        if !keep_text {
            log("not enough free memory to hold the text encoder: it is read from disk for each new prompt".into());
        }
        let mut session = ltx.load_session(&files.refs(), keep_text, &mut log)?;
        eprintln!("ojas video-serve: http://{host}:{port}  ({})", auth.describe());

        let mut served = 0u64;
        for conn in listener.incoming() {
            let mut stream = match conn {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("accept: {e}");
                    continue;
                }
            };
            // a silent client must not hold the only worker
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
            let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(60)));
            let peer = stream.peer_addr().ok().map(|a| a.ip());
            let req = {
                let mut reader = BufReader::new(&stream);
                match read_request(&mut reader) {
                    Ok(Some(r)) => r,
                    Ok(None) => continue,
                    Err(e) => {
                        send_err(&mut stream, "400 Bad Request", &format!("{e:#}"));
                        continue;
                    }
                }
            };
            match (req.method.as_str(), req.path.as_str()) {
                // the page and the health check say nothing about any clip
                ("GET", "/") => send(&mut stream, "200 OK", "text/html; charset=utf-8", include_bytes!("video.html")),
                ("GET", "/v1/health") => send_json(&mut stream, "200 OK", &json!({"ok": true, "served": served, "text_encoder_held": keep_text})),
                ("POST", route @ ("/v1/videos" | "/v1/prompts")) => {
                    let prompt_only = route == "/v1/prompts";
                    if let Err(why) = auth.check(peer, req.bearer.as_deref()) {
                        eprintln!("refused {peer:?}: {why}");
                        send_err(&mut stream, "401 Unauthorized", why);
                        continue;
                    }
                    // a JSON content type cannot be sent cross-origin without a preflight,
                    // which is not granted: another site's page cannot drive a trusted browser
                    if !req.json {
                        send_err(&mut stream, "415 Unsupported Media Type", "send Content-Type: application/json");
                        continue;
                    }
                    let parsed = parse(&req.body).and_then(|r| Ok((r.image.as_deref().map(|b| picture(b, &r.clip)).transpose()?, r)));
                    let (start_from, r) = match parsed {
                        Ok(p) => p,
                        Err(e) => {
                            send_err(&mut stream, "400 Bad Request", &format!("{e:#}"));
                            continue;
                        }
                    };
                    let start = std::time::Instant::now();
                    eprintln!("clip {}x{} {} frames seed {}{}", r.clip.width, r.clip.height, r.clip.frames, r.clip.seed, if start_from.is_some() { " from a picture" } else { "" });
                    if prompt_only {
                        match write_out(&ltx, &mut session, &r.prompt, r.image.as_deref(), &r.clip, &mut log) {
                            Ok(written) => send_json(&mut stream, "200 OK", &json!({"prompt": written})),
                            Err(e) => {
                                eprintln!("failed: {e:#}");
                                send_err(&mut stream, "500 Internal Server Error", &format!("{e:#}"));
                            }
                        }
                        continue;
                    }
                    let prompt = match r.enhance {
                        true => write_out(&ltx, &mut session, &r.prompt, r.image.as_deref(), &r.clip, &mut log),
                        false => Ok(r.prompt.clone()),
                    };
                    let made = prompt.and_then(|prompt| ltx.prompt_context(&mut session, &prompt)).and_then(|context| {
                        log(format!("prompt ready at {:.1} s", start.elapsed().as_secs_f64()));
                        let g = ltx.generate(&mut session, &context, start_from.as_ref(), &r.clip, &mut log)?;
                        avi(&g, &r.clip)
                    });
                    match made {
                        Ok(bytes) => {
                            served += 1;
                            eprintln!("done in {:.1} s", start.elapsed().as_secs_f64());
                            if let Some(out) = &o.out {
                                let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
                                let path = format!("{out}/{stamp}-{}.avi", r.clip.seed);
                                if let Err(e) = std::fs::write(&path, &bytes) {
                                    eprintln!("writing {path}: {e}");
                                }
                            }
                            send(&mut stream, "200 OK", "video/x-msvideo", &bytes);
                        }
                        Err(e) => {
                            eprintln!("failed: {e:#}");
                            send_err(&mut stream, "500 Internal Server Error", &format!("{e:#}"));
                        }
                    }
                }
                _ => send_err(&mut stream, "404 Not Found", "GET /, GET /v1/health, POST /v1/prompts, POST /v1/videos"),
            }
        }
        Ok(())
    }

    /// The centre of the picture with the aspect ratio of `w` by `h`.
    fn crop(img: &image::RgbImage, w: usize, h: usize) -> image::RgbImage {
        let (iw, ih) = (u64::from(img.width()), u64::from(img.height()));
        let (cw, ch) = if iw * h as u64 > ih * w as u64 { (ih * w as u64 / h as u64, ih) } else { (iw, iw * h as u64 / w as u64) };
        image::imageops::crop_imm(img, ((iw - cw) / 2) as u32, ((ih - ch) / 2) as u32, cw.max(1) as u32, ch.max(1) as u32).to_image()
    }

    /// The picture cropped to the clip's shape and scaled, `[3, h, w]` in -1..1. The model was
    /// trained on frames out of compressed video, so it goes through one JPEG round trip.
    fn planes(img: &image::RgbImage, w: usize, h: usize) -> Result<Vec<f32>> {
        let cut = crop(img, w, h);
        let sized = image::imageops::resize(&cut, w as u32, h as u32, image::imageops::FilterType::Lanczos3);
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 90).encode_image(&sized)?;
        let back = image::load_from_memory(&jpeg)?.to_rgb8();
        let mut out = vec![0.0f32; 3 * w * h];
        for (i, p) in back.pixels().enumerate() {
            for k in 0..3 {
                out[k * w * h + i] = f32::from(p.0[k]) / 127.5 - 1.0;
            }
        }
        Ok(out)
    }

    fn collect(dir: &std::path::Path, depth: usize, out: &mut Vec<String>) -> Result<()> {
        for e in std::fs::read_dir(dir)? {
            let p = e?.path();
            if p.is_dir() {
                if depth > 0 {
                    collect(&p, depth - 1, out)?;
                }
            } else if let Some(s) = p.to_str() {
                out.push(s.to_string());
            }
        }
        Ok(())
    }
}
