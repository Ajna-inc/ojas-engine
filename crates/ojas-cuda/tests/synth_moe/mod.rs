//! Small expert-model GGUFs of made-up weights with the tensor layout and metadata of the public
//! families (stacked `ffn_*_exps`, router `ffn_gate_inp`, optional shared expert and router bias), in the
//! block formats of the real files: the runner and the CPU reference can be compared without a model.
use std::io::Write;

fn text(o: &mut Vec<u8>, s: &str) { o.extend((s.len() as u64).to_le_bytes()); o.extend(s.as_bytes()); }

/// Valid blocks of random weights, spread by roughly `std` (the f16 scale fields are set from it).
fn weights(ty: u32, elems: usize, std: f32) -> Vec<u8> {
    let (bytes, per) = ojas_formats::synth::block_shape(ty).unwrap();
    let mut v = ojas_formats::synth::blocks(ty, elems / per);
    let f = |x: f32| half::f16::from_f32(x).to_bits().to_le_bytes();
    let k = std / 0.045;
    for (i, b) in v.chunks_exact_mut(bytes).enumerate() {
        let s = k * (1.0 + (i % 7) as f32 * 0.1);
        match ty {
            12 => { b[..2].copy_from_slice(&f(2e-4 * s)); b[2..4].copy_from_slice(&f(1.5e-3 * s)); }
            13 => { b[..2].copy_from_slice(&f(1e-4 * s)); b[2..4].copy_from_slice(&f(1.55e-3 * s)); }
            14 => b[208..210].copy_from_slice(&f(3.4e-5 * s)),
            23 => b[..2].copy_from_slice(&f(2e-5 * s)),
            8 => b[..2].copy_from_slice(&f(2.2e-3 * s / 4.0)),
            _ => unreachable!(),
        }
    }
    v
}

fn noise(n: usize, seed: u64, std: f32) -> Vec<u8> {
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n).flat_map(|_| {
        let mut sum = 0f32;
        for _ in 0..4 { st ^= st << 13; st ^= st >> 7; st ^= st << 17; sum += (st >> 40) as f32 / (1u64 << 24) as f32 - 0.5; }
        (sum * std * 1.7).to_le_bytes()
    }).collect()
}

#[derive(Clone, Copy, PartialEq)]
pub enum QkNorm { None, Head, Row }

#[derive(Clone)]
pub struct Spec {
    pub arch: &'static str,
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv: usize,
    pub hd: usize,
    pub vocab: usize,
    pub experts: usize,
    pub used: usize,
    pub ffn_exp: usize,
    pub ffn_shared: usize,
    /// layer 0 has a dense feed-forward of this width, 0: all layers have experts
    pub dense_first: usize,
    pub qk: QkNorm,
    pub gate_ty: u32,
    pub down_ty: u32,
    /// `expert_weights_norm` as the file states it, `None`: left out
    pub norm: Option<bool>,
    pub sigmoid: bool,
    pub bias: bool,
    pub scale: f32,
    /// Granite: embedding multiplier, residual multiplier, logit divisor, attention scale
    pub granite: Option<(f32, f32, f32, f32)>,
    pub head_std: f32,
}

impl Spec {
    /// `qwen35moe`: Gated-DeltaNet layers with a gated-attention layer to every fourth, experts and a shared expert in each.
    pub fn qwen35moe() -> Spec {
        Spec { arch: "qwen35moe", layers: 4, heads: 2, kv: 1, hd: 256, ffn_shared: 256, qk: QkNorm::Head, ..Spec::qwen3moe() }
    }

    pub fn qwen3moe() -> Spec {
        Spec { arch: "qwen3moe", d: 256, layers: 3, heads: 4, kv: 2, hd: 64, vocab: 512, experts: 8, used: 2, ffn_exp: 256, ffn_shared: 0, dense_first: 0,
               qk: QkNorm::Head, gate_ty: 12, down_ty: 14, norm: Some(true), sigmoid: false, bias: false, scale: 1.0, granite: None, head_std: 0.25 }
    }
}

/// Write the file.
pub fn write(path: &std::path::Path, s: &Spec) {
    let mut data: Vec<u8> = Vec::new();
    let mut tens: Vec<(String, Vec<u64>, u32, u64)> = Vec::new();
    let mut put = |name: String, dims: Vec<u64>, ty: u32, bytes: Vec<u8>| {
        data.resize(data.len().next_multiple_of(32), 0);
        tens.push((name, dims, ty, data.len() as u64));
        data.extend(bytes);
    };
    let (d, qd, kd, e) = (s.d, s.heads * s.hd, s.kv * s.hd, s.experts);
    let mut seed = 1u64;
    let mut sd = || { seed += 1; seed };
    let norm_w = |n: usize, seed: u64| -> Vec<u8> { noise(n, seed, 0.08).chunks_exact(4).flat_map(|b| (1.0 + f32::from_le_bytes([b[0], b[1], b[2], b[3]])).to_le_bytes()).collect() };
    put("token_embd.weight".into(), vec![d as u64, s.vocab as u64], 12, weights(12, d * s.vocab, 0.1));
    put("output_norm.weight".into(), vec![d as u64], 0, norm_w(d, sd()));
    put("output.weight".into(), vec![d as u64, s.vocab as u64], 14, weights(14, d * s.vocab, s.head_std));
    for l in 0..s.layers {
        let n = |x: &str| format!("blk.{l}.{x}");
        put(n("attn_norm.weight"), vec![d as u64], 0, norm_w(d, sd()));
        if s.arch != "qwen35moe" { put(n("ffn_norm.weight"), vec![d as u64], 0, norm_w(d, sd())); }
        if s.arch == "qwen35moe" {
            // the GDN layers (a state of 128, two key heads, two value heads of 128) and, to every fourth, a gated attention
            let (h_k, h_v, s_st, inner, conv_k) = (2usize, 2usize, 128usize, 256usize, 4usize);
            let conv = 2 * h_k * s_st + inner;
            let wave = |n: usize, mid: f32, by: f32| (0..n).flat_map(|i| (mid + by * ((i * 7919 % 2003) as f32 / 1001.0 - 1.0)).to_le_bytes()).collect::<Vec<u8>>();
            if (l + 1) % 4 == 0 {
                put(n("attn_q.weight"), vec![d as u64, 2 * qd as u64], 12, weights(12, d * 2 * qd, 0.045));
                put(n("attn_k.weight"), vec![d as u64, kd as u64], 12, weights(12, d * kd, 0.045));
                put(n("attn_v.weight"), vec![d as u64, kd as u64], 13, weights(13, d * kd, 0.045));
                put(n("attn_output.weight"), vec![qd as u64, d as u64], 12, weights(12, d * qd, 0.045));
                put(n("attn_q_norm.weight"), vec![s.hd as u64], 0, norm_w(s.hd, sd()));
                put(n("attn_k_norm.weight"), vec![s.hd as u64], 0, norm_w(s.hd, sd()));
            } else {
                put(n("attn_qkv.weight"), vec![d as u64, conv as u64], 13, weights(13, d * conv, 0.045));
                put(n("attn_gate.weight"), vec![d as u64, inner as u64], 12, weights(12, d * inner, 0.045));
                put(n("ssm_alpha.weight"), vec![d as u64, h_v as u64], 8, weights(8, d * h_v, 0.03));
                put(n("ssm_beta.weight"), vec![d as u64, h_v as u64], 8, weights(8, d * h_v, 0.03));
                put(n("ssm_out.weight"), vec![inner as u64, d as u64], 12, weights(12, d * inner, 0.045));
                put(n("ssm_dt.bias"), vec![h_v as u64], 0, wave(h_v, -2.0, 1.0));
                put(n("ssm_a"), vec![h_v as u64], 0, wave(h_v, -0.6, 0.4));
                put(n("ssm_norm.weight"), vec![(inner / h_v) as u64], 0, wave(inner / h_v, 1.0, 0.3));
                put(n("ssm_conv1d.weight"), vec![conv_k as u64, conv as u64], 0, wave(conv_k * conv, 0.2, 0.5));
            }
            // the feed-forward's norm is `post_attention_norm` in these files
            put(n("post_attention_norm.weight"), vec![d as u64], 0, norm_w(d, sd()));
        } else {
        put(n("attn_q.weight"), vec![d as u64, qd as u64], 12, weights(12, d * qd, 0.045));
        put(n("attn_k.weight"), vec![d as u64, kd as u64], 12, weights(12, d * kd, 0.045));
        put(n("attn_v.weight"), vec![d as u64, kd as u64], 13, weights(13, d * kd, 0.045));
        put(n("attn_output.weight"), vec![qd as u64, d as u64], 8, weights(8, d * qd, 0.03));
        }
        if s.arch != "qwen35moe" { match s.qk {
            QkNorm::Head => { put(n("attn_q_norm.weight"), vec![s.hd as u64], 0, norm_w(s.hd, sd())); put(n("attn_k_norm.weight"), vec![s.hd as u64], 0, norm_w(s.hd, sd())); }
            QkNorm::Row => { put(n("attn_q_norm.weight"), vec![qd as u64], 0, norm_w(qd, sd())); put(n("attn_k_norm.weight"), vec![kd as u64], 0, norm_w(kd, sd())); }
            QkNorm::None => {}
        } }
        if l == 0 && s.dense_first > 0 {
            let f = s.dense_first;
            put(n("ffn_gate.weight"), vec![d as u64, f as u64], 12, weights(12, d * f, 0.045));
            put(n("ffn_up.weight"), vec![d as u64, f as u64], 12, weights(12, d * f, 0.045));
            put(n("ffn_down.weight"), vec![f as u64, d as u64], 14, weights(14, d * f, 0.045));
            continue;
        }
        let f = s.ffn_exp;
        put(n("ffn_gate_inp.weight"), vec![d as u64, e as u64], 0, noise(d * e, sd(), 0.2));
        put(n("ffn_gate_exps.weight"), vec![d as u64, f as u64, e as u64], s.gate_ty, weights(s.gate_ty, d * f * e, 0.045));
        put(n("ffn_up_exps.weight"), vec![d as u64, f as u64, e as u64], s.gate_ty, weights(s.gate_ty, d * f * e, 0.045));
        put(n("ffn_down_exps.weight"), vec![f as u64, d as u64, e as u64], s.down_ty, weights(s.down_ty, d * f * e, 0.045));
        if s.bias { put(n("exp_probs_b.bias"), vec![e as u64], 0, noise(e, sd(), 0.3)); }
        if s.ffn_shared > 0 {
            let f = s.ffn_shared;
            put(n("ffn_gate_shexp.weight"), vec![d as u64, f as u64], 12, weights(12, d * f, 0.045));
            put(n("ffn_up_shexp.weight"), vec![d as u64, f as u64], 12, weights(12, d * f, 0.045));
            put(n("ffn_down_shexp.weight"), vec![f as u64, d as u64], 14, weights(14, d * f, 0.045));
            put(n("ffn_gate_inp_shexp.weight"), vec![d as u64], 0, noise(d, sd(), 0.2));
        }
    }
    let mut ints: Vec<(String, u32)> = vec![("embedding_length".into(), d as u32), ("block_count".into(), s.layers as u32), ("attention.head_count".into(), s.heads as u32),
        ("attention.head_count_kv".into(), s.kv as u32), ("attention.key_length".into(), s.hd as u32), ("context_length".into(), 4096),
        ("rope.dimension_count".into(), s.hd as u32), ("expert_count".into(), e as u32), ("expert_used_count".into(), s.used as u32)];
    if s.arch == "qwen3moe" || s.arch == "olmoe" || s.ffn_shared > 0 || s.dense_first > 0 {
        ints.push(("expert_feed_forward_length".into(), s.ffn_exp as u32));
    }
    if s.arch == "qwen35moe" {
        ints.extend([("ssm.state_size".to_string(), 128), ("ssm.group_count".into(), 2), ("ssm.time_step_rank".into(), 2), ("ssm.inner_size".into(), 256),
                     ("ssm.conv_kernel".into(), 4), ("full_attention_interval".into(), 4)]);
        ints.retain(|(k, _)| k != "rope.dimension_count" || false);
        ints.push(("rope.dimension_count".into(), 64));
    }
    if s.dense_first > 0 { ints.push(("feed_forward_length".into(), s.dense_first as u32)); }
    else if s.arch == "llama" || s.arch == "granitemoe" { ints.push(("feed_forward_length".into(), s.ffn_exp as u32)); }
    if s.ffn_shared > 0 { ints.push(("expert_shared_feed_forward_length".into(), s.ffn_shared as u32)); }
    if s.sigmoid { ints.push(("expert_gating_func".into(), 2)); }
    let mut floats: Vec<(String, f32)> = vec![("rope.freq_base".into(), 10000.0), ("attention.layer_norm_rms_epsilon".into(), 1e-6)];
    if s.scale != 1.0 { floats.push(("expert_weights_scale".into(), s.scale)); }
    if let Some((em, rm, ls, at)) = s.granite {
        floats.extend([("embedding_scale".into(), em), ("residual_scale".into(), rm), ("logit_scale".into(), ls), ("attention.scale".into(), at)]);
    }
    let bools: Vec<(String, bool)> = s.norm.map(|b| ("expert_weights_norm".to_string(), b)).into_iter().collect();
    let mut o: Vec<u8> = b"GGUF".to_vec();
    o.extend(3u32.to_le_bytes());
    o.extend((tens.len() as u64).to_le_bytes());
    o.extend(((ints.len() + floats.len() + bools.len()) as u64 + 2).to_le_bytes());
    text(&mut o, "general.architecture"); o.extend(8u32.to_le_bytes()); text(&mut o, s.arch);
    for (k, v) in &ints { text(&mut o, &format!("{}.{k}", s.arch)); o.extend(4u32.to_le_bytes()); o.extend(v.to_le_bytes()); }
    for (k, v) in &floats { text(&mut o, &format!("{}.{k}", s.arch)); o.extend(6u32.to_le_bytes()); o.extend(v.to_le_bytes()); }
    for (k, v) in &bools { text(&mut o, &format!("{}.{k}", s.arch)); o.extend(7u32.to_le_bytes()); o.push(*v as u8); }
    text(&mut o, "tokenizer.ggml.tokens"); o.extend(9u32.to_le_bytes()); o.extend(8u32.to_le_bytes()); o.extend((s.vocab as u64).to_le_bytes());
    for i in 0..s.vocab { text(&mut o, &format!("t{i}")); }
    for (name, dims, ty, off) in &tens {
        text(&mut o, name);
        o.extend((dims.len() as u32).to_le_bytes());
        for dd in dims { o.extend(dd.to_le_bytes()); }
        o.extend(ty.to_le_bytes());
        o.extend(off.to_le_bytes());
    }
    o.resize(o.len().next_multiple_of(32), 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&o).unwrap();
    f.write_all(&data).unwrap();
}
