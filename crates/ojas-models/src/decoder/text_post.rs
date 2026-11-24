//! The post-norm text encoder on Metal: BERT's block (RoBERTa and XLM-RoBERTa share it)
//! over packed sequences.
//!
//! ```text
//! x = norm(token_embd[t] + position_embd[i] + token_types[0])
//! per layer:
//!   x = norm(x + attn_output(attention(attn_q(x), attn_k(x), attn_v(x))))
//!   x = norm(x + ffn_down(gelu(ffn_up(x))))
//! ```
//!
//! Every projection and LayerNorm has a bias, and there is no final norm. It shares the
//! request machinery of the other layouts (`text_encoder.rs`): the packed rows, the
//! per-sequence key spans, the attention kernels and the pooling tail. Positions are
//! learned rows gathered by each token's index in its sequence, so the head
//! preparation that the split layout uses to rotate Q and K runs here at position 0,
//! where it only writes K and V as half. Every sequence is one segment: the first row
//! of `token_types` is added to all of them, as in the conversions this layout comes from.

use super::encoder::{Act, Heads, Norm};
use super::text_encoder::TextBuffers;
use super::*;
use anyhow::Result;
use objc::{msg_send, sel, sel_impl};

impl<'a> DecoderGpu<'a> {
    /// The post-norm stack over `seqs` into `b.x`, then `tail` on the same encoder; one
    /// command buffer, waited on. Returns its GPU time in seconds.
    pub(crate) fn run_post(&self, te: &TextEncoderConfig, b: &TextBuffers, seqs: &[Vec<u32>],
                           tail: impl FnOnce(&metal::ComputeCommandEncoderRef, usize) -> Result<()>) -> Result<f64> {
        let m: usize = seqs.iter().map(Vec::len).sum();
        let (d, ffn, m32, eps) = (te.d, te.ffn, m as u32, te.eps);
        let positions = self.wt.w32.get("position_embd.weight")
            .ok_or_else(|| anyhow::anyhow!("position_embd.weight is not stored as f32; this encoder gathers its positions from f32 rows"))?;
        let norm = |n: &str| Norm { weight: format!("{n}.weight"), bias: Some(format!("{n}.bias")) };
        let (k, v) = b.kv_rows();
        let cb = self.gpu.command_buffer();
        let enc = cb.new_compute_command_encoder();

        self.encode_text_embed(enc, b, d, m32)?;
        let n = d * m32;
        self.enc_reduce(enc, "ple_gather", &[(positions, 0), (&b.keep, 1), (&b.h, 2)],
            &[(3, d), (4, m32)], &[], n.div_ceil(256) as u64, 256);
        self.enc_reduce(enc, "add_inplace", &[(&b.x, 0), (&b.h, 1)], &[(2, n)], &[], n.div_ceil(64) as u64, 64);
        if self.wt.w32.contains_key("token_types.weight") { self.enc_bias(enc, &b.x, "token_types.weight", d, m32); }
        self.enc_layernorm(enc, &b.x, &b.x, &norm("token_embd_norm"), d, eps, m32);

        let heads = Heads { n_head: te.n_head as usize, n_kv: te.n_head as usize, hd: te.hd as usize,
                            scale: 1.0 / (te.hd as f32).sqrt() };
        // The head preparation reads no norm weights and writes no half Q here; any
        // buffers fill those slots.
        let unused = &self.wt.w32["token_embd_norm.weight"];
        for l in 0..te.layers {
            let p = |t: &str| format!("blk.{l}.{t}");
            for (t, dst) in [("attn_q", &b.q), ("attn_k", k), ("attn_v", v)] {
                self.projm(enc, &b.x, 0, &p(&format!("{t}.weight")), dst, d, d, m32, false);
                self.enc_bias(enc, dst, &p(&format!("{t}.bias")), d, m32);
            }
            self.enc_reduce(enc, "enc_head_prep",
                &[(&b.q, 0), (k, 1), (v, 2), (&b.kh, 3), (&b.vh, 4), (unused, 5), (unused, 6), (&b.pos, 7), (&b.h, 14)],
                &[(8, te.hd), (9, te.n_head), (10, te.n_head), (13, 0)], &[(11, eps), (12, 10000.0)],
                m32 as u64 * 3 * te.n_head as u64, 32);
            self.encode_attention_heads(enc, heads, &b.q, &b.kh, &b.vh, &b.h, b.keys_tiled(false, true), m);
            self.projm(enc, &b.h, 0, &p("attn_output.weight"), &b.x, d, d, m32, true);
            self.enc_bias(enc, &b.x, &p("attn_output.bias"), d, m32);
            self.enc_layernorm(enc, &b.x, &b.x, &norm(&p("attn_output_norm")), d, eps, m32);

            self.projm(enc, &b.x, 0, &p("ffn_up.weight"), &b.ffn, d, ffn, m32, false);
            self.enc_bias(enc, &b.ffn, &p("ffn_up.bias"), ffn, m32);
            self.enc_act(enc, &b.ffn, &b.ffn, Act::GeluErf, ffn * m32);
            self.projm(enc, &b.ffn, 0, &p("ffn_down.weight"), &b.x, ffn, d, m32, true);
            self.enc_bias(enc, &b.x, &p("ffn_down.bias"), d, m32);
            self.enc_layernorm(enc, &b.x, &b.x, &norm(&p("layer_output_norm")), d, eps, m32);
        }
        tail(enc, m)?;
        enc.end_encoding();
        ojas_metal::commit_and_wait_checked(cb, "text encode").map_err(|e| anyhow::anyhow!("text encode: {e}"))?;
        let (gs, ge): (f64, f64) = unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
        Ok((ge - gs).max(0.0))
    }
}
