//! What adapter files call the UNet's layers.

use std::collections::HashMap;

use crate::source::Source;

/// The layer `stem` under the reference library's names, where the blocks are counted by level. `per` is
/// how many blocks a level has: its residual blocks and, on the way down, the resampling.
fn reference_layout(stem: &str, per: usize) -> Option<String> {
    let whole = match stem {
        "time_embed.0" => "time_embedding.linear_1",
        "time_embed.2" => "time_embedding.linear_2",
        "label_emb.0.0" => "add_embedding.linear_1",
        "label_emb.0.2" => "add_embedding.linear_2",
        "input_blocks.0.0" => "conv_in",
        "out.0" => "conv_norm_out",
        "out.2" => "conv_out",
        _ => "",
    };
    if !whole.is_empty() {
        return Some(whole.into());
    }
    let mut parts = stem.splitn(4, '.');
    let (side, block, module, rest);
    if let Some(middle) = stem.strip_prefix("middle_block.") {
        let (m, r) = middle.split_once('.')?;
        (side, block, module, rest) = ("mid", 0, m.parse::<usize>().ok()?, r);
    } else {
        side = parts.next()?;
        block = parts.next()?.parse::<usize>().ok()?;
        module = parts.next()?.parse::<usize>().ok()?;
        rest = parts.next()?;
    }
    if rest == "op" {
        return Some(format!("down_blocks.{}.downsamplers.0.conv", (block - 1) / per));
    }
    if rest == "conv" {
        return Some(format!("up_blocks.{}.upsamplers.0.conv", block / per));
    }
    let residual = match rest {
        "in_layers.0" => "norm1",
        "in_layers.2" => "conv1",
        "emb_layers.1" => "time_emb_proj",
        "out_layers.0" => "norm2",
        "out_layers.3" => "conv2",
        "skip_connection" => "conv_shortcut",
        _ => "",
    };
    let (kind, inner) = if residual.is_empty() { ("attentions", rest) } else { ("resnets", residual) };
    Some(match side {
        // two residual blocks around a transformer
        "mid" => format!("mid_block.{kind}.{}.{inner}", module / 2),
        "input_blocks" => format!("down_blocks.{}.{kind}.{}.{inner}", block.checked_sub(1)? / per, (block - 1) % per),
        "output_blocks" => format!("up_blocks.{}.{kind}.{}.{inner}", block / per, block % per),
        _ => return None,
    })
}

/// Every name an adapter file may have for a layer of the UNet, and the layer's own (without
/// `.weight`): latent-diffusion's and the reference library's, with dots or, as kohya's trainer writes them,
/// underscores.
pub fn adapter_names(w: &Source) -> HashMap<String, String> {
    let per = (1..).take_while(|i| w.names().any(|n| n.starts_with(&format!("input_blocks.{i}.")))).find(|i| w.has(&format!("input_blocks.{i}.0.op.weight"))).unwrap_or(3);
    let mut out = HashMap::new();
    for name in w.names() {
        let Some(stem) = name.strip_suffix(".weight") else { continue };
        let theirs = reference_layout(stem, per);
        // the reference library's first LoRA files hang an attention's matrices on its "processor"
        let old = theirs.as_ref().and_then(|t| {
            let (at, m) = t.split_once(".to_")?;
            Some(format!("{at}.processor.to_{}", m.trim_end_matches(".0")))
        });
        let class = theirs.as_ref().and_then(|t| Some(format!("class_embedding.{}", t.strip_prefix("add_embedding.")?)));
        for spelt in [Some(stem.to_string()), theirs, old, class].into_iter().flatten() {
            out.insert(format!("lora_unet_{}", spelt.replace('.', "_")), stem.to_string());
            for prefix in ["diffusion_model.", "model.diffusion_model.", "unet.", "base_model.model."] {
                out.insert(format!("{prefix}{spelt}"), stem.to_string());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::reference_layout;

    #[test]
    fn blocks_are_counted_by_level() {
        for (ours, theirs) in [
            ("input_blocks.4.1.transformer_blocks.0.attn1.to_q", "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q"),
            ("input_blocks.3.0.op", "down_blocks.0.downsamplers.0.conv"),
            ("input_blocks.8.0.in_layers.2", "down_blocks.2.resnets.1.conv1"),
            ("middle_block.1.proj_in", "mid_block.attentions.0.proj_in"),
            ("middle_block.2.emb_layers.1", "mid_block.resnets.1.time_emb_proj"),
            ("output_blocks.2.2.conv", "up_blocks.0.upsamplers.0.conv"),
            ("output_blocks.5.1.proj_out", "up_blocks.1.attentions.2.proj_out"),
            ("output_blocks.8.0.skip_connection", "up_blocks.2.resnets.2.conv_shortcut"),
        ] {
            assert_eq!(reference_layout(ours, 3).as_deref(), Some(theirs), "{ours}");
        }
    }
}
