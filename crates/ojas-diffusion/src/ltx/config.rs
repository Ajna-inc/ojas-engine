//! The transformer's configuration, read from the `config` JSON string a converted GGUF carries.

use anyhow::{anyhow, bail, ensure, Context, Result};
use ojas_formats::gguf::{Gguf, Meta};
use serde_json::Value;

/// One stream's attention shape.
#[derive(Debug, Clone, PartialEq)]
pub struct Stream {
    pub heads: usize,
    pub head_dim: usize,
}

impl Stream {
    pub fn width(&self) -> usize {
        self.heads * self.head_dim
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LtxConfig {
    pub layers: usize,
    pub video: Stream,
    pub audio: Stream,
    pub in_channels: usize,
    pub out_channels: usize,
    pub audio_in_channels: usize,
    pub caption_channels: usize,
    pub cross_attention_dim: usize,
    pub audio_cross_attention_dim: usize,
    /// Split-half rotary layout (the other is interleaved pairs).
    pub rope_split: bool,
    pub rope_theta: f64,
    /// Per-axis normaliser of the position grid: time, height, width.
    pub max_pos: Vec<f64>,
    pub audio_max_pos: Vec<f64>,
    pub timestep_scale: f32,
    pub causal_temporal_positioning: bool,
    pub middle_indices_grid: bool,
    pub gated_attention: bool,
    pub cross_attention_adaln: bool,
    pub av_cross_ada_norm: bool,
    pub audio_video_cross_attention: bool,
    pub ff_bias: bool,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    pub keyframes_abs_pos: bool,
    pub av_ca_timestep_scale: f32,
    pub connector_layers: usize,
    pub connector_registers: usize,
    /// The two text connectors' attention (`connector_*` and `audio_connector_*` keys: 32 of 128 and 32 of 64 in the
    /// released 2.3 and 2.5 files, whose widths are the projections' outputs).
    pub connector_video: Stream,
    pub connector_audio: Stream,
}

fn get<'a>(v: &'a Value, k: &str) -> Result<&'a Value> {
    v.get(k).ok_or_else(|| anyhow!("config has no `{k}`"))
}
fn uint(v: &Value, k: &str) -> Result<usize> {
    get(v, k)?.as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("`{k}` is not an integer"))
}
fn uint_or(v: &Value, k: &str, d: usize) -> usize {
    v.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(d)
}
fn flag(v: &Value, k: &str, d: bool) -> bool {
    v.get(k).and_then(Value::as_bool).unwrap_or(d)
}
fn float_or(v: &Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(Value::as_f64).unwrap_or(d)
}
fn floats(v: &Value, k: &str) -> Result<Vec<f64>> {
    get(v, k)?
        .as_array()
        .ok_or_else(|| anyhow!("`{k}` is not an array"))?
        .iter()
        .map(|x| x.as_f64().ok_or_else(|| anyhow!("`{k}` holds a non-number")))
        .collect()
}

impl LtxConfig {
    /// Parse the JSON the converted checkpoint stores under its `config` key. The transformer
    /// settings may sit at the top or under a `transformer` object.
    pub fn from_json(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text).context("config is not JSON")?;
        let v = root.get("transformer").unwrap_or(&root);
        let class = v.get("_class_name").and_then(Value::as_str).unwrap_or("");
        ensure!(class.contains("Transformer3D"), "config is for `{class}`, not an audio-video transformer");
        let heads = uint(v, "num_attention_heads")?;
        let head_dim = uint(v, "attention_head_dim")?;
        let a_heads = uint_or(v, "audio_num_attention_heads", heads);
        let a_dim = uint_or(v, "audio_attention_head_dim", head_dim);
        let rope = v.get("rope_type").and_then(Value::as_str).unwrap_or("interleaved");
        if !matches!(rope, "split" | "interleaved") {
            bail!("unknown rope_type `{rope}`");
        }
        let cfg = LtxConfig {
            layers: uint(v, "num_layers")?,
            video: Stream { heads, head_dim },
            audio: Stream { heads: a_heads, head_dim: a_dim },
            in_channels: uint(v, "in_channels")?,
            out_channels: uint_or(v, "out_channels", uint(v, "in_channels")?),
            audio_in_channels: uint_or(v, "audio_in_channels", uint_or(v, "audio_out_channels", 128)),
            caption_channels: uint_or(v, "caption_channels", 3840),
            cross_attention_dim: uint_or(v, "cross_attention_dim", heads * head_dim),
            audio_cross_attention_dim: uint_or(v, "audio_cross_attention_dim", a_heads * a_dim),
            rope_split: rope == "split",
            rope_theta: float_or(v, "positional_embedding_theta", 10000.0),
            max_pos: floats(v, "positional_embedding_max_pos")?,
            audio_max_pos: floats(v, "audio_positional_embedding_max_pos").unwrap_or_else(|_| vec![20.0]),
            timestep_scale: float_or(v, "timestep_scale_multiplier", 1000.0) as f32,
            causal_temporal_positioning: flag(v, "causal_temporal_positioning", false),
            middle_indices_grid: flag(v, "use_middle_indices_grid", false),
            gated_attention: flag(v, "apply_gated_attention", false),
            cross_attention_adaln: flag(v, "cross_attention_adaln", false),
            av_cross_ada_norm: flag(v, "av_cross_ada_norm", false),
            audio_video_cross_attention: flag(v, "use_audio_video_cross_attention", true),
            ff_bias: flag(v, "ff_bias", true),
            norm_eps: float_or(v, "norm_eps", 1e-6) as f32,
            // fixed in the reference attention, not a config key
            qk_norm_eps: 1e-5,
            keyframes_abs_pos: flag(v, "use_keyframes_abs_pos_embedding", false),
            av_ca_timestep_scale: float_or(v, "av_ca_timestep_scale_multiplier", 1000.0) as f32,
            connector_layers: uint_or(v, "connector_num_layers", 8),
            connector_registers: uint_or(v, "connector_num_learnable_registers", 128),
            connector_video: Stream { heads: uint_or(v, "connector_num_attention_heads", 32), head_dim: uint_or(v, "connector_attention_head_dim", 128) },
            connector_audio: Stream {
                heads: uint_or(v, "audio_connector_num_attention_heads", uint_or(v, "connector_num_attention_heads", 32)),
                head_dim: uint_or(v, "audio_connector_attention_head_dim", 64),
            },
        };
        ensure!(cfg.max_pos.len() == 3, "video positions need 3 axes, config has {}", cfg.max_pos.len());
        Ok(cfg)
    }

    /// Read the `config` key of an open GGUF.
    /// The transformer's weights, from a GGUF or from a the reference implementation-layout safetensors file.
    pub fn open_weights(path: &str) -> Result<Gguf> {
        match path.ends_with(".safetensors") {
            true => Gguf::open_safetensors(path, "model.diffusion_model."),
            false => Gguf::open(path),
        }
    }

    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        match g.meta.get("config") {
            Some(Meta::Str(s)) => Self::from_json(s),
            Some(_) => bail!("`config` is not a string"),
            None => bail!("the GGUF has no `config` key"),
        }
    }

    pub fn video_width(&self) -> usize {
        self.video.width()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{"_class_name":"AVTransformer3DModel","num_layers":48,
        "num_attention_heads":32,"attention_head_dim":128,"audio_num_attention_heads":32,
        "audio_attention_head_dim":64,"in_channels":128,"caption_channels":3840,
        "rope_type":"split","positional_embedding_theta":10000.0,
        "positional_embedding_max_pos":[20,2048,2048],"apply_gated_attention":true,
        "use_middle_indices_grid":true,"timestep_scale_multiplier":1000}"#;

    #[test]
    fn parses_the_shipped_shape() {
        let c = LtxConfig::from_json(SAMPLE).unwrap();
        assert_eq!((c.layers, c.video_width(), c.audio.width()), (48, 4096, 2048));
        assert!(c.rope_split && c.gated_attention && c.middle_indices_grid);
        assert_eq!(c.max_pos, vec![20.0, 2048.0, 2048.0]);
    }

    /// Reads the real checkpoint when `OJAS_LTX_GGUF` names one: `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn reads_the_real_checkpoint() {
        let Ok(path) = std::env::var("OJAS_LTX_GGUF") else { return };
        let g = Gguf::open(&path).unwrap();
        let c = LtxConfig::from_gguf(&g).unwrap();
        assert_eq!((c.layers, c.video_width(), c.audio.width(), c.audio_in_channels), (48, 4096, 2048, 128));
        assert!(!c.ff_bias && c.gated_attention && c.keyframes_abs_pos && c.rope_split);
        assert_eq!(g.tensors.len(), 4349);
    }

    /// The `config.transformer` string of the released `ltx-2.3-22b-dev.safetensors` (read from its header,
    /// 25 December 2026): no `ff_bias` (the feed-forwards have biases), no keyframe position embedding, the
    /// spelling `per_token_rms`.
    #[test]
    fn parses_the_released_ltx23_config() {
        let c = LtxConfig::from_json(include_str!("../../tests/data/ltx23_transformer_config.json")).unwrap();
        assert_eq!((c.layers, c.video_width(), c.audio.width(), c.caption_channels, c.audio_in_channels), (48, 4096, 2048, 3840, 128));
        assert!(c.ff_bias && !c.keyframes_abs_pos, "2.3: feed-forward biases, no keyframe embedding");
        assert!(c.rope_split && c.gated_attention && c.cross_attention_adaln && c.av_cross_ada_norm && c.causal_temporal_positioning && c.middle_indices_grid);
        assert_eq!((c.connector_layers, c.connector_registers), (8, 128));
        assert_eq!((c.connector_video.width(), c.connector_audio.width()), (c.video_width(), c.audio.width()));
        assert_eq!((c.timestep_scale, c.av_ca_timestep_scale), (1000.0, 1000.0));
    }

    #[test]
    fn refuses_another_class() {
        assert!(LtxConfig::from_json(r#"{"_class_name":"Other"}"#).is_err());
    }
}
