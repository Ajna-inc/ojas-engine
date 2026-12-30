//! The kernels that move the base of a row's block factors (`meta + r * (nz / 32)` in `gdn_step_slots`, `meta + r0 * (qdim / 32u)` in
//! the slots attention, `exp_from` in the expert prompt kernels) must move it by whole groups of eight blocks, where `pq_factors`
//! groups begin. Here the shapes of the real files; the host refuses other shapes (`ExpertLayer::forward_prompt`, `load_multi`).
//! `OJAS_Q4_GGUF` the Qwen4 file's first part, `OJAS_TEST_QWEN35` the 27B file; header reads only, no card.
use ojas_formats::gguf::Gguf;

#[test]
fn qwen4_expert_widths_are_whole_groups() {
    let Ok(path) = std::env::var("OJAS_Q4_GGUF") else { eprintln!("OJAS_Q4_GGUF not set: skipped"); return };
    let g = Gguf::open(&path).unwrap();
    let mut seen = 0;
    for (name, t) in &g.tensors {
        // dims [width of a row, expert width, experts] for the routed ones, [width, expert width] for the shared
        let ffn = if name.ends_with("ffn_gate_exps.weight") || name.ends_with("ffn_up_exps.weight") { t.dims[1] }
            else if name.ends_with("ffn_down_exps.weight") { t.dims[0] }
            else if name.ends_with("ffn_gate_shexp.weight") || name.ends_with("ffn_up_shexp.weight") { t.dims[1] }
            else if name.ends_with("ffn_down_shexp.weight") { t.dims[0] } else { continue };
        // values = rows * used * ffn, and the offset in blocks values / 32 must be a multiple of 8, for every row count
        assert!(ffn % 256 == 0, "{name}: expert width {ffn}");
        seen += 1;
    }
    assert!(seen > 0);
    println!("{seen} expert tensors, widths all multiples of 256");
}

#[test]
fn qwen35_value_heads_are_even() {
    let Ok(path) = std::env::var("OJAS_TEST_QWEN35") else { eprintln!("OJAS_TEST_QWEN35 not set: skipped"); return };
    let g = Gguf::open(&path).unwrap();
    let h_v = g.meta_u32("qwen35.ssm.time_step_rank").unwrap_or(32);
    // nz / 32 = 4 * Hv blocks a row of the step: a multiple of 8 for every row count only if Hv is even
    assert!(h_v % 2 == 0, "{h_v} value heads");
    // the attention's qdim / 32 = 8 * heads: always whole groups
    println!("{h_v} value heads");
}
