//! A qwen35 GGUF of made-up weights at the shapes of a 27B file, few layers of it: decode steps can
//! be compared and timed without a model. Every layer of a kind names the same stored tensors, so
//! the file is the size of one layer of each.
use std::collections::HashMap;
use std::io::Write;

const D: usize = 5120;
const FFN: usize = 17408;
const CONV: usize = 2 * 16 * 128 + 6144;
const VOCAB: usize = 4096;

fn text(o: &mut Vec<u8>, s: &str) { o.extend((s.len() as u64).to_le_bytes()); o.extend(s.as_bytes()); }

/// Valid blocks of random weights of about 0.03, mean near zero.
fn weights(ty: u32, elems: usize) -> Vec<u8> {
    let (bytes, per) = ojas_formats::synth::block_shape(ty).unwrap();
    let mut v = ojas_formats::synth::blocks(ty, elems / per);
    let f = |x: f32| half::f16::from_f32(x).to_bits().to_le_bytes();
    for (i, b) in v.chunks_exact_mut(bytes).enumerate() {
        let s = 1.0 + (i % 7) as f32 * 0.1;
        match ty {
            12 => { b[..2].copy_from_slice(&f(2e-4 * s)); b[2..4].copy_from_slice(&f(1.5e-3 * s)); }
            13 => { b[..2].copy_from_slice(&f(1e-4 * s)); b[2..4].copy_from_slice(&f(1.55e-3 * s)); }
            23 => b[..2].copy_from_slice(&f(2e-5 * s)),
            8 => b[..2].copy_from_slice(&f(3e-4 * s)),
            _ => unreachable!(),
        }
    }
    v
}

/// Write the file with `layers` layers, every fourth a gated-attention one.
pub fn write(path: &std::path::Path, layers: usize) {
    let mut data: Vec<u8> = Vec::new();
    let mut at: HashMap<&str, (u64, Vec<u64>, u32)> = HashMap::new();
    let mut put = |name: &'static str, dims: Vec<u64>, ty: u32, bytes: Vec<u8>| {
        data.resize(data.len().next_multiple_of(32), 0);
        at.insert(name, (data.len() as u64, dims, ty));
        data.extend(bytes);
    };
    let wave = |n: usize, mid: f32, by: f32| (0..n).flat_map(|i| (mid + by * ((i * 7919 % 2003) as f32 / 1001.0 - 1.0)).to_le_bytes()).collect::<Vec<u8>>();
    for (name, ty, n, k) in [("ffn_gate.weight", 23, FFN, D), ("ffn_up.weight", 23, FFN, D), ("ffn_down.weight", 12, D, FFN),
                             ("attn_qkv.weight", 13, CONV, D), ("attn_gate.weight", 12, 6144, D), ("ssm_alpha.weight", 8, 48, D),
                             ("ssm_beta.weight", 8, 48, D), ("ssm_out.weight", 12, D, 6144), ("attn_q.weight", 12, 12288, D),
                             ("attn_k.weight", 12, 1024, D), ("attn_v.weight", 13, 1024, D), ("attn_output.weight", 13, D, 6144),
                             ("token_embd.weight", 12, VOCAB, D), ("output.weight", 13, VOCAB, D)] {
        put(name, vec![k as u64, n as u64], ty, weights(ty, n * k));
    }
    for (name, n, mid, by) in [("attn_norm.weight", D, 1.0, 0.3), ("post_attention_norm.weight", D, 0.9, 0.3), ("output_norm.weight", D, 1.0, 0.2),
                               ("ssm_dt.bias", 48, -2.0, 1.0), ("ssm_a", 48, -0.6, 0.4), ("ssm_norm.weight", 128, 1.0, 0.3),
                               ("attn_q_norm.weight", 256, 1.0, 0.3), ("attn_k_norm.weight", 256, 1.0, 0.3)] {
        put(name, vec![n as u64], 0, wave(n, mid, by));
    }
    put("ssm_conv1d.weight", vec![4, CONV as u64], 0, wave(4 * CONV, 0.2, 0.5));

    let mut names: Vec<(String, &str)> = ["token_embd.weight", "output.weight", "output_norm.weight"].iter().map(|n| (n.to_string(), *n)).collect();
    for l in 0..layers {
        let mut own = vec!["attn_norm.weight", "post_attention_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"];
        own.extend(if (l + 1) % 4 == 0 { &["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight"][..] }
                   else { &["attn_qkv.weight", "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_out.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight", "ssm_conv1d.weight"][..] });
        names.extend(own.iter().map(|n| (format!("blk.{l}.{n}"), *n)));
    }
    let ints: [(&str, u32); 14] = [("embedding_length", D as u32), ("block_count", layers as u32), ("attention.head_count", 24), ("attention.head_count_kv", 4),
        ("attention.key_length", 256), ("feed_forward_length", FFN as u32), ("ssm.state_size", 128), ("ssm.group_count", 16), ("ssm.time_step_rank", 48),
        ("ssm.inner_size", 6144), ("ssm.conv_kernel", 4), ("full_attention_interval", 4), ("rope.dimension_count", 64), ("context_length", 4096)];
    let mut o: Vec<u8> = b"GGUF".to_vec();
    o.extend(3u32.to_le_bytes());
    o.extend((names.len() as u64).to_le_bytes());
    o.extend((ints.len() as u64 + 2).to_le_bytes());
    text(&mut o, "general.architecture"); o.extend(8u32.to_le_bytes()); text(&mut o, "qwen35");
    for (k, v) in ints { text(&mut o, &format!("qwen35.{k}")); o.extend(4u32.to_le_bytes()); o.extend(v.to_le_bytes()); }
    text(&mut o, "tokenizer.ggml.tokens"); o.extend(9u32.to_le_bytes()); o.extend(8u32.to_le_bytes()); o.extend((VOCAB as u64).to_le_bytes());
    for i in 0..VOCAB { text(&mut o, &format!("t{i}")); }
    for (name, of) in &names {
        let (off, dims, ty) = &at[of];
        text(&mut o, name);
        o.extend((dims.len() as u32).to_le_bytes());
        for d in dims { o.extend(d.to_le_bytes()); }
        o.extend(ty.to_le_bytes());
        o.extend(off.to_le_bytes());
    }
    o.resize(o.len().next_multiple_of(32), 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&o).unwrap();
    f.write_all(&data).unwrap();
}
