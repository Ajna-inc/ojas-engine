//! What a model file is, read from its header only: tensor names for safetensors,
//! `general.architecture` for GGUF. No device is touched. The answer is a string
//! `role:architecture` (`diffusion:ltx`, `text_encoder:gemma`, `vae:image`), `unsupported:<name>`
//! for a family that is recognised and not implemented, or `unknown`.
//!
//! The rules follow the tensor names the loaders in `ojas-cuda` read (and the names the
//! released files use for the prefix). Files that the loaders were not tried on are matched
//! by the names in their format's reference implementation: see the test fixtures, which
//! are built from names only.

use std::ffi::{c_char, c_int, CStr};

use anyhow::{bail, ensure, Result};
use ojas_cuda::CudaGpu;
use ojas_formats::gguf::Gguf;
use ojas_formats::safetensors::SafeIndex;

use crate::guard;

/// The architectures that can be run through this C interface, as `probe` names them.
pub const IMPLEMENTED: &[&str] = &[
    "diffusion:ltx",
    "diffusion:zimage",
    "diffusion:lumina2",
    "diffusion:flux1",
    "diffusion:chroma",
    "diffusion:moss",
    "diffusion:flux2",
    "diffusion:krea2",
    "diffusion:qwen_image21",
    "diffusion:qwen_image",
    "diffusion:sd3",
    "diffusion:pixart",
    "diffusion:auraflow",
    "diffusion:hidream",
    "diffusion:kandinsky5",
    "diffusion:omnigen2",
    "diffusion:cosmos2",
    "diffusion:hydit",
    "diffusion:wan",
    "diffusion:sd15",
    "diffusion:sdxl",
    "diffusion:sd2",
    "diffusion:sdxl_refiner",
    "text_encoder:qwen",
    "text_encoder:gemma",
    "text_encoder:umt5",
    "text_encoder:t5",
    "vae:image",
    "vae:wan",
    "vae:ltx",
    "upscaler:ltx",
    "upscaler:rrdb",
];

const PREFIXES: &[&str] = &["model.diffusion_model.net.", "diffusion_model.net.", "net.", "model.diffusion_model.", "diffusion_model.", "first_stage_model.", "vae."];

struct Names<'a>(Vec<&'a str>);

impl<'a> Names<'a> {
    fn new(names: impl Iterator<Item = &'a String>) -> Names<'a> {
        Names(
            names
                .map(|n| PREFIXES.iter().find_map(|p| n.strip_prefix(p)).unwrap_or(n.as_str()))
                .collect(),
        )
    }
    /// Some tensor name starts with `p`.
    fn starts(&self, p: &str) -> bool {
        self.0.iter().any(|n| n.starts_with(p))
    }
    /// Some tensor name contains `p`.
    fn has(&self, p: &str) -> bool {
        self.0.iter().any(|n| n.contains(p))
    }
}

/// The architecture a set of tensor names belongs to.
pub fn probe_names<'a>(names: impl Iterator<Item = &'a String>) -> String {
    let n = Names::new(names);
    let found = if n.has("lora_down") || n.has("lora_up") || n.has("lora_A") || n.has("lora_B") || n.has(".lora.") {
        "adapter:lora"
    } else if (n.starts("body.") && n.has(".rdb1.conv1.") && n.starts("conv_first.")) || n.has("sub.0.RDB1.conv1.") {
        // ESRGAN, Real-ESRGAN, UltraSharp and the other residual-in-residual dense networks
        "upscaler:rrdb"
    } else if n.starts("double_blocks.") && n.starts("single_blocks.") {
        if n.starts("distilled_guidance_layer.") {
            "diffusion:chroma"
        } else if n.starts("vector_in.") {
            "diffusion:flux1"
        } else if n.starts("double_stream_modulation_img.") {
            "diffusion:flux2"
        } else {
            "unknown"
        }
    } else if n.starts("shared_block_modulation.") && n.starts("video_embedder.") && n.has(".proj.ffn_up_gate.") {
        "diffusion:moss"
    } else if n.starts("txtfusion.layerwise_blocks.") && n.starts("txtfusion.refiner_blocks.") {
        "diffusion:krea2"
    } else if n.starts("noise_refiner.") && n.starts("context_refiner.") && n.starts("cap_embedder.") {
        // Lumina-Image 2 modulates after a SiLU (`adaLN_modulation.1`), Z-Image straight from its embedding (`.0`)
        if n.has("noise_refiner.0.adaLN_modulation.1.") { "diffusion:lumina2" } else { "diffusion:zimage" }
    } else if n.starts("patch_embedding.") && n.starts("blocks.") && n.starts("head.head.") {
        "diffusion:wan"
    } else if n.starts("transformer_blocks.") && n.has("audio_") {
        "diffusion:ltx"
    } else if n.starts("transformer_blocks.") && n.has(".img_mlp.gate_up.") && n.starts("txt_in.text_norm.") {
        "diffusion:qwen_image21"
    } else if n.starts("transformer_blocks.") && n.has(".img_mod.") && n.has(".txt_mod.") && n.has(".txt_mlp.net.") {
        "diffusion:qwen_image"
    } else if n.starts("joint_blocks.") && n.has(".x_block.") && n.has(".context_block.") {
        "diffusion:sd3"
    } else if n.starts("time_caption_embed.") && n.starts("noise_refiner.") && n.starts("context_refiner.") && n.has(".attn.to_q.") && !n.starts("double_stream_layers.") {
        "diffusion:omnigen2"
    } else if n.starts("x_embedder.proj.1.") && n.starts("t_embedding_norm.") && n.has(".adaln_modulation_self_attn.") {
        // Cosmos-Predict2 and Anima (the adapter's blocks are among its names)
        "diffusion:cosmos2"
    } else if n.starts("pooler.positional_embedding") && n.starts("mlp_t5.") && n.has(".attn1.Wqkv.") {
        "diffusion:hydit"
    } else if n.starts("visual_transformer_blocks.") && n.has(".cross_attention.key_norm.") && n.starts("text_transformer_blocks.") {
        "diffusion:kandinsky5"
    } else if n.starts("double_stream_blocks.") && n.has(".block.ff_i.gate.") && n.starts("caption_projection.") {
        "diffusion:hidream"
    } else if (n.starts("double_layers.") || n.starts("single_layers.")) && n.has(".attn.w1q.") && n.starts("cond_seq_linear.") {
        "diffusion:auraflow"
    } else if n.starts("t_block.1.") && n.starts("y_embedder.y_proj.") && n.has("cross_attn.q_linear") {
        "diffusion:pixart"
    } else if n.starts("input_blocks.") && n.starts("output_blocks.") {
        // whole checkpoints, told apart by their text encoders; a UNet alone is not opened
        if n.starts("conditioner.embedders.0.transformer.") && n.starts("conditioner.embedders.1.model.") {
            "diffusion:sdxl"
        } else if n.starts("cond_stage_model.transformer.") {
            "diffusion:sd15"
        } else if n.starts("cond_stage_model.model.") {
            "diffusion:sd2"
        } else if n.starts("conditioner.embedders.0.model.") {
            "diffusion:sdxl_refiner"
        } else {
            "unsupported:unet"
        }
    } else if n.starts("res_blocks.") && n.starts("post_upsample_res_blocks.") {
        "upscaler:ltx"
    } else if n.has("per_channel_statistics") || n.starts("decoder.diff_blocks.") || n.starts("decoder.det_stages.") {
        "vae:ltx"
    } else if n.starts("decoder.up.") && n.starts("decoder.mid.") {
        "vae:image"
    } else if n.starts("decoder.middle.0.residual.") && n.starts("decoder.upsamples.") {
        "vae:wan"
    } else if n.has("encoder.block.") && n.has("SelfAttention") {
        // the converted UMT5 files carry their tokenizer; T5-XXL files (Flux.1) do not, and
        // take a spiece.model beside them
        if n.starts("spiece_model") { "text_encoder:umt5" } else { "text_encoder:t5" }
    } else if n.has("layers.") && n.has("pre_feedforward_layernorm") {
        "text_encoder:gemma"
    } else if n.has("layers.") && n.has("self_attn.q_proj") && n.has("embed_tokens") {
        "text_encoder:qwen"
    } else {
        "unknown"
    };
    found.into()
}

/// The architecture a GGUF `general.architecture` names, for the families that have one.
fn probe_gguf_arch(arch: &str) -> Option<&'static str> {
    let a = arch.to_ascii_lowercase();
    Some(match a.as_str() {
        "ltx" | "ltxv" | "ltx2" => "diffusion:ltx",
        "zimage" | "z-image" => "diffusion:zimage",
        "lumina2" => "diffusion:lumina2",
        "flux2" => "diffusion:flux2",
        "flux" => "unsupported:flux1",
        "krea2" => "diffusion:krea2",
        "qwen_image" | "qwen-image" | "qwenimage" => "unsupported:qwen_image",
        "wan" | "wan2" => "diffusion:wan",
        "gemma3" | "gemma3n" | "gemma2" | "gemma" => "text_encoder:gemma",
        "qwen2" | "qwen3" | "qwen25" | "qwen35" => "text_encoder:qwen",
        _ => return None,
    })
}

/// The architecture of the file at `path`.
pub fn probe_file(path: &str) -> Result<String> {
    let mut magic = [0u8; 4];
    {
        use std::io::Read;
        let mut f = std::fs::File::open(path).map_err(|e| anyhow::anyhow!("{path}: {e}"))?;
        f.read_exact(&mut magic).map_err(|e| anyhow::anyhow!("{path}: {e}"))?;
    }
    if &magic == b"GGUF" {
        let g = Gguf::open(path)?;
        let arch = g.arch();
        if let Some(found) = probe_gguf_arch(&arch) {
            return Ok(found.into());
        }
        let names: Vec<String> = g.tensors.keys().cloned().collect();
        let by_names = probe_names(names.iter());
        return Ok(if by_names == "unknown" && arch != "?" { format!("unknown:{arch}") } else { by_names });
    }
    ensure!(path.ends_with(".safetensors") || magic[3] == 0, "{path}: neither a GGUF nor a safetensors file");
    let s = SafeIndex::open_file(path)?;
    ensure!(!s.is_empty(), "{path}: no tensors");
    Ok(probe_names(s.names()))
}

/// Copy `text` and a NUL into `out` (room for `cap` bytes). Returns the length without the NUL,
/// or -1 with the reason in `ojas_last_error` when it does not fit.
///
/// # Safety
/// `out` points to `cap` writable bytes.
pub(crate) unsafe fn give(text: &str, out: *mut c_char, cap: usize) -> Result<c_int> {
    ensure!(!out.is_null(), "a null buffer");
    if text.len() + 1 > cap {
        bail!("the buffer holds {cap} bytes, the answer needs {}", text.len() + 1);
    }
    std::ptr::copy_nonoverlapping(text.as_ptr(), out as *mut u8, text.len());
    *out.add(text.len()) = 0;
    Ok(text.len() as c_int)
}

/// What kind of model the file at `path` holds, from its header; see `ojas.h`.
///
/// # Safety
/// `path` is a NUL-terminated string; `out` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn ojas_probe_file(path: *const c_char, out: *mut c_char, cap: usize) -> c_int {
    guard(-1, || {
        ensure!(!path.is_null(), "probe needs a path");
        give(&probe_file(CStr::from_ptr(path).to_str()?)?, out, cap)
    })
}

/// The architectures that can be opened through this interface, comma separated.
///
/// # Safety
/// `out` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn ojas_architectures(out: *mut c_char, cap: usize) -> c_int {
    guard(-1, || give(&IMPLEMENTED.join(","), out, cap))
}

/// The library's version, NUL-terminated and static.
#[no_mangle]
pub extern "C" fn ojas_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// The interface number: one integer, raised by one on any change of `ojas.h` (a call added,
/// removed or its arguments or structures changed). A caller built against another number must
/// not use the library. Number 1 is the interface before the reference pipeline lanes; 3 is the union of the first lanes (ControlNet's control calls,
/// FLUX.1's `ojas_dit_set_extra` and the larger `OjasDitInfo`); 4 adds the Real-ESRGAN upscaler and detector calls, the SD
/// ControlNet calls and clip skip, and the Qwen-Image and SD3 changes; 5 adds the stage interface of MiniMax-H3; 6 adds `ojas_text_encode_pictures` (reference pictures through the Qwen2.5-VL tower); 7 adds `ojas_text_set_projection` (LTX 2.3's feature extractor) and `ojas_mm_dit_set_schedule` (the stacked output heads of MiniMax-H3-Image); 8 adds `ojas_ltx_stage_shape` (the shape of an LTX 2.3 autoencoder or upscaler result), the instance segmenter calls `ojas_segmenter_*` and the ONNX graph calls `ojas_graph_*`; 9 is the number of the merge of the speed, family, LTX and application lanes (no call changed on top of 8); 10 adds `ojas_dit_set_wan` (a Wan file's reference picture, camera tokens and VACE videos) and three fields at the end of `OjasDitInfo`; the lane of the text sets also added `ojas_text_open_set`, `ojas_text_encode_set` and `ojas_text_take_pooled` (text encoders of several files) and the "clip-l" and "clip-g" targets of `ojas_text_open`; the lane of the FLUX.1 controls also added `mode` to `OjasDitControl` (FLUX.1 union ControlNets) and lets `ojas_dit_control_open` take FLUX.1 ControlNet files.
/// 11 is the number of the merge of the three lanes that each raised 10 for a different addition.
pub const ABI_VERSION: c_int = 11;

#[no_mangle]
pub extern "C" fn ojas_abi_version() -> c_int {
    ABI_VERSION
}

/// The number of CUDA devices, 0 when there is no driver; -1 with the reason otherwise.
#[no_mangle]
pub extern "C" fn ojas_device_count() -> c_int {
    guard(-1, || Ok(CudaGpu::device_count()? as c_int))
}

/// Free and total memory of a device in bytes. Opens the device briefly.
///
/// # Safety
/// `free` and `total` point to one `u64` each.
#[no_mangle]
pub unsafe extern "C" fn ojas_mem_info(device: c_int, free: *mut u64, total: *mut u64) -> c_int {
    guard(-1, || {
        ensure!(device >= 0 && !free.is_null() && !total.is_null(), "mem_info needs a device and two outputs");
        let gpu = CudaGpu::new(device as usize)?;
        let (f, t) = gpu.mem_info()?;
        *free = f as u64;
        *total = t as u64;
        Ok(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_formats::safetensors::serialize;
    use std::ffi::CString;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn of(list: &[&str]) -> String {
        probe_names(names(list).iter())
    }

    #[test]
    fn diffusion_families() {
        assert_eq!(of(&["transformer_blocks.0.attn1.to_q.weight", "audio_patchify_proj.weight", "audio_scale_shift_table"]), "diffusion:ltx");
        assert_eq!(
            of(&["model.diffusion_model.transformer_blocks.0.attn1.to_q.weight", "model.diffusion_model.audio_proj_out.weight"]),
            "diffusion:ltx"
        );
        assert_eq!(of(&["cap_embedder.0.weight", "noise_refiner.0.attention.qkv.weight", "context_refiner.0.attention.qkv.weight", "layers.0.attention.qkv.weight"]), "diffusion:zimage");
        assert_eq!(of(&["cap_embedder.0.weight", "noise_refiner.0.attention.qkv.weight", "noise_refiner.0.adaLN_modulation.1.weight", "context_refiner.0.attention.qkv.weight", "layers.0.attention.qkv.weight"]), "diffusion:lumina2");
        assert_eq!(of(&["double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight", "double_stream_modulation_img.lin.weight"]), "diffusion:flux2");
        assert_eq!(of(&["double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight", "vector_in.in_layer.weight"]), "diffusion:flux1");
        assert_eq!(of(&["double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight", "distilled_guidance_layer.in_proj.weight"]), "diffusion:chroma");
        assert_eq!(of(&["shared_block_modulation.weight", "video_embedder.weight", "layers.0.proj.ffn_up_gate.weight", "layers.0.proj.q.weight"]), "diffusion:moss");
        assert_eq!(of(&["txtfusion.layerwise_blocks.0.attn.wq.weight", "txtfusion.refiner_blocks.0.attn.wq.weight", "blocks.0.mod.lin"]), "diffusion:krea2");
        assert_eq!(of(&["patch_embedding.weight", "blocks.0.cross_attn.q.weight", "head.head.weight"]), "diffusion:wan");
        assert_eq!(of(&["transformer_blocks.0.attn.to_q.weight", "transformer_blocks.0.img_mlp.gate_up.weight", "txt_in.text_norm.weight", "modulation.1.weight"]), "diffusion:qwen_image21");
        assert_eq!(of(&["joint_blocks.0.x_block.attn.qkv.weight", "joint_blocks.0.context_block.attn.qkv.weight", "x_embedder.proj.weight"]), "diffusion:sd3");
        assert_eq!(of(&["x_embedder.proj.weight", "t_block.1.weight", "y_embedder.y_proj.fc1.weight", "blocks.0.cross_attn.q_linear.weight", "blocks.0.attn.qkv.weight"]), "diffusion:pixart");
        assert_eq!(of(&["double_layers.0.attn.w1q.weight", "single_layers.0.attn.w1q.weight", "cond_seq_linear.weight", "init_x_linear.weight", "modF.1.weight"]), "diffusion:auraflow");
        assert_eq!(of(&["double_stream_blocks.0.block.ff_i.gate.weight", "caption_projection.0.linear.weight", "x_embedder.proj.weight", "p_embedder.pooled_embedder.linear_1.weight"]), "diffusion:hidream");
        assert_eq!(of(&["visual_transformer_blocks.0.cross_attention.key_norm.weight", "text_transformer_blocks.0.self_attention.to_query.weight", "visual_embeddings.in_layer.weight"]), "diffusion:kandinsky5");
        assert_eq!(of(&["time_caption_embed.timestep_embedder.linear_1.weight", "noise_refiner.0.attn.to_q.weight", "context_refiner.0.attn.to_q.weight", "layers.0.attn.to_q.weight", "x_embedder.weight"]), "diffusion:omnigen2");
        assert_eq!(of(&["net.x_embedder.proj.1.weight", "net.t_embedding_norm.weight", "net.blocks.0.adaln_modulation_self_attn.1.weight", "net.blocks.0.mlp.layer1.weight"]), "diffusion:cosmos2");
        assert_eq!(of(&["pooler.positional_embedding", "mlp_t5.0.weight", "blocks.0.attn1.Wqkv.weight", "x_embedder.proj.weight"]), "diffusion:hydit");
        // the first Qwen-Image and its edit models are another architecture
        assert_eq!(of(&["transformer_blocks.0.img_mod.1.weight", "transformer_blocks.0.txt_mod.1.weight", "transformer_blocks.0.txt_mlp.net.2.weight", "img_in.weight"]), "diffusion:qwen_image");
    }

    #[test]
    fn others() {
        assert_eq!(of(&["input_blocks.0.0.weight", "output_blocks.0.0.weight", "middle_block.0.weight"]), "unsupported:unet");
        let whole = |towers: &[&str]| {
            let mut names = vec!["model.diffusion_model.input_blocks.0.0.weight", "model.diffusion_model.output_blocks.0.0.weight", "first_stage_model.decoder.up.0.block.0.conv1.weight"];
            names.extend(towers);
            of(&names)
        };
        assert_eq!(whole(&["cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight"]), "diffusion:sd15");
        assert_eq!(whole(&["conditioner.embedders.0.transformer.text_model.final_layer_norm.weight", "conditioner.embedders.1.model.ln_final.weight"]), "diffusion:sdxl");
        assert_eq!(whole(&["cond_stage_model.model.ln_final.weight"]), "diffusion:sd2");
        assert_eq!(whole(&["conditioner.embedders.0.model.ln_final.weight"]), "diffusion:sdxl_refiner");
        assert_eq!(whole(&[]), "unsupported:unet");
        assert_eq!(of(&["res_blocks.0.conv1.weight", "post_upsample_res_blocks.0.conv1.weight"]), "upscaler:ltx");
        assert_eq!(of(&["decoder.up.0.block.0.conv1.weight", "decoder.mid.block_1.conv1.weight", "encoder.down.0.block.0.conv1.weight"]), "vae:image");
        assert_eq!(of(&["first_stage_model.decoder.up.0.block.0.conv1.weight", "first_stage_model.decoder.mid.block_1.conv1.weight"]), "vae:image");
        assert_eq!(of(&["per_channel_statistics.mean-of-means", "decoder.conv_in.conv.weight"]), "vae:ltx");
        assert_eq!(of(&["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.up_proj.weight"]), "text_encoder:qwen");
        assert_eq!(
            of(&["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.pre_feedforward_layernorm.weight"]),
            "text_encoder:gemma"
        );
        assert_eq!(of(&["encoder.block.0.layer.0.SelfAttention.q.weight", "shared.weight", "spiece_model"]), "text_encoder:umt5");
        assert_eq!(of(&["encoder.block.0.layer.0.SelfAttention.q.weight", "shared.weight"]), "text_encoder:t5");
        assert_eq!(of(&["decoder.middle.0.residual.2.weight", "decoder.upsamples.0.upsamples.0.residual.2.weight", "conv2.weight"]), "vae:wan");
        assert_eq!(of(&["double_blocks.0.x.lora_down.weight", "double_blocks.0.x.lora_up.weight"]), "adapter:lora");
        assert_eq!(of(&["conv_first.weight", "body.0.rdb1.conv1.weight", "conv_up1.weight"]), "upscaler:rrdb");
        assert_eq!(of(&["model.0.weight", "model.1.sub.0.RDB1.conv1.0.weight", "model.3.weight"]), "upscaler:rrdb");
        assert_eq!(of(&["something.weight"]), "unknown");
        assert_eq!(of(&[]), "unknown");
    }

    #[test]
    fn every_exported_architecture_is_recognised() {
        // a name in the exported list that no rule can produce would never be loadable
        let rules = include_str!("probe.rs");
        for arch in IMPLEMENTED {
            assert!(rules.matches(&format!("\"{arch}\"")).count() >= 2, "{arch} is listed and never produced");
        }
    }

    fn write(dir: &std::path::Path, file: &str, tensors: &[&str]) -> String {
        let data: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors.iter().map(|n| (*n, "F16", vec![1], vec![0u8, 0u8])).collect();
        let path = dir.join(file);
        std::fs::write(&path, serialize(&data)).unwrap();
        path.to_str().unwrap().to_string()
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("ojas-probe-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_safetensors_file_is_probed_from_its_header() {
        let dir = scratch("st");
        let p = write(&dir, "dit.safetensors", &["cap_embedder.0.weight", "noise_refiner.0.a", "context_refiner.0.a"]);
        assert_eq!(probe_file(&p).unwrap(), "diffusion:zimage");
        let empty = write(&dir, "none.safetensors", &[]);
        assert!(probe_file(&empty).is_err());
        assert!(probe_file(dir.join("missing.safetensors").to_str().unwrap()).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A GGUF with a string metadata value and no tensors.
    fn gguf(arch: &str) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        let key = b"general.architecture";
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key);
        b.extend(8u32.to_le_bytes());
        b.extend((arch.len() as u64).to_le_bytes());
        b.extend(arch.as_bytes());
        b
    }

    #[test]
    fn a_gguf_file_is_probed_from_its_architecture() {
        let dir = scratch("gguf");
        for (arch, want) in [("flux2", "diffusion:flux2"), ("gemma3", "text_encoder:gemma"), ("mystery", "unknown:mystery")] {
            let p = dir.join(format!("{arch}.gguf"));
            std::fs::write(&p, gguf(arch)).unwrap();
            assert_eq!(probe_file(p.to_str().unwrap()).unwrap(), want, "{arch}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_c_calls_check_their_buffers() {
        let dir = scratch("c");
        let p = write(&dir, "dit.safetensors", &["patch_embedding.weight", "blocks.0.a", "head.head.weight"]);
        let path = CString::new(p).unwrap();
        let mut out = [0 as c_char; 64];
        let n = unsafe { ojas_probe_file(path.as_ptr(), out.as_mut_ptr(), out.len()) };
        assert_eq!(n, "diffusion:wan".len() as c_int);
        assert_eq!(unsafe { CStr::from_ptr(out.as_ptr()) }.to_str().unwrap(), "diffusion:wan");
        let mut small = [0 as c_char; 4];
        assert_eq!(unsafe { ojas_probe_file(path.as_ptr(), small.as_mut_ptr(), small.len()) }, -1);
        let err = unsafe { CStr::from_ptr(crate::ojas_last_error()) }.to_str().unwrap().to_string();
        assert!(err.contains("buffer holds 4"), "{err}");
        assert_eq!(unsafe { ojas_probe_file(std::ptr::null(), out.as_mut_ptr(), out.len()) }, -1);
        let n = unsafe { ojas_architectures(out.as_mut_ptr(), out.len()) };
        assert_eq!(n, -1, "the list is longer than 64 bytes");
        let mut big = [0 as c_char; 1024];
        assert!(unsafe { ojas_architectures(big.as_mut_ptr(), big.len()) } > 0);
        assert_eq!(unsafe { CStr::from_ptr(ojas_version()) }.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
        assert_eq!(ojas_abi_version(), ABI_VERSION);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `cargo test -p ojas-ffi --lib -- --ignored device` under the GPU lock.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn device_calls_report_the_card() {
        let count = ojas_device_count();
        assert!(count >= 1, "device count {count}");
        let (mut free, mut total) = (0u64, 0u64);
        assert_eq!(unsafe { ojas_mem_info(0, &mut free, &mut total) }, 0);
        assert!(total > 0 && free <= total, "free {free} total {total}");
        assert_eq!(unsafe { ojas_mem_info(-1, &mut free, &mut total) }, -1);
    }
}
