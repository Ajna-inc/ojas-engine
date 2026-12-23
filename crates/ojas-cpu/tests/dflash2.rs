//! The f32 drafter against the reference implementation (`z-lab/dflash`), on random weights:
//! nine context rows and a block, then three more rows and another block, with a window of six so
//! that it cuts. `tests/data/dflash2_tiny` holds the weights, the inputs and the answers.
use ojas_cpu::CpuDflash;
use ojas_formats::safetensors::SafeIndex;
use std::path::Path;

#[test]
fn drafts_match_the_reference() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/dflash2_tiny");
    let mut m = CpuDflash::from_dir(&dir).unwrap();
    let io = SafeIndex::open_file(dir.join("io.safetensors")).unwrap();
    let t = |n: &str| io.read_f32(n).unwrap();
    let (d, embed, head) = (m.cfg.d, t("embed"), t("head"));
    let mut pos = 0;
    for step in 0..2 {
        let taps = t(&format!("taps{step}"));
        m.add_context(&taps, pos);
        pos += taps.len() / (d * m.cfg.taps.len());
        let cur = t(&format!("cur{step}"))[0] as u32;
        let ids: Vec<u32> = std::iter::once(cur).chain(std::iter::repeat_n(m.cfg.mask, m.cfg.block - 1)).collect();
        let x: Vec<f32> = ids.iter().flat_map(|&i| embed[i as usize * d..][..d].to_vec()).collect();
        let h = m.hidden(&x, pos);
        let worst = h.iter().zip(t(&format!("hidden{step}"))).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 2e-5, "step {step}: hidden rows are off by {worst}");
        let picks = m.select(&h, cur, &mut |y| head.chunks(d).map(|w| w.iter().zip(y).map(|(a, b)| a * b).sum()).collect());
        assert_eq!(picks.iter().map(|p| p.token as f32).collect::<Vec<_>>(), t(&format!("tokens{step}")), "step {step}");
        let mut cands: Vec<Vec<f32>> = picks.iter().map(|p| p.cands.iter().map(|&c| c as f32).collect()).collect();
        for c in &mut cands { c.sort_by(f32::total_cmp); }
        assert_eq!(cands.concat(), t(&format!("cands{step}")), "step {step}");
    }
}
