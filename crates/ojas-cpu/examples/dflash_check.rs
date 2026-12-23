//! The CPU drafter on what `ojas-cuda`'s `dflash_trace --dump` wrote: hidden rows, scores and path
//! side by side with the device's.
//!
//! ```text
//! dflash_check DRAFT.gguf|RELEASE_DIR TARGET.gguf DUMP_DIR
//! ```
//! Writes `hidden_cpu.bin` to the dump directory.
use ojas_cpu::CpuDflash;
use ojas_formats::gguf::Gguf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::path::Path::new(&a[2]);
    let f32s = |n: &str| -> anyhow::Result<Vec<f32>> { Ok(std::fs::read(dir.join(n))?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
    let dump: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("dump.json"))?)?;
    let mut m = if a[0].ends_with(".gguf") { CpuDflash::from_gguf(&mut Gguf::open(&a[0])?)? } else { CpuDflash::from_dir(std::path::Path::new(&a[0]))? };
    let (cur, pos, d) = (dump["cur"].as_u64().unwrap() as u32, dump["pos"].as_u64().unwrap() as usize, m.cfg.d);
    let g = Gguf::open(&a[1])?;
    let row = |t: u32| -> anyhow::Result<Vec<f32>> {
        // one row of the Q4_K token table
        let (part, at, _, ty) = g.tensor_meta("token_embd.weight").unwrap();
        anyhow::ensure!(ty == 12, "the target's token table is type {ty}, not Q4_K");
        let len = d / 256 * 144;
        let mut b = vec![0u8; len];
        g.read_at(part, at + (t as usize * len) as u64, &mut b)?;
        Ok(b.chunks_exact(144).flat_map(|b| {
            let h = |i: usize| half::f16::from_le_bytes([b[i], b[i + 1]]).to_f32();
            let (dd, dm, s) = (h(0), h(2), &b[4..16]);
            (0..256).map(|e| {
                let j = e / 32;
                let (sc, mn) = if j < 4 { (s[j] & 63, s[j + 4] & 63) } else { ((s[j + 4] & 15) | (s[j - 4] >> 6 << 4), (s[j + 4] >> 4) | (s[j] >> 6 << 4)) };
                let by = b[16 + e / 64 * 32 + e % 32];
                dd * sc as f32 * (if e % 64 < 32 { by & 15 } else { by >> 4 }) as f32 - dm * mn as f32
            }).collect::<Vec<f32>>()
        }).collect())
    };
    let mut x = row(cur)?;
    for _ in 1..m.cfg.block { x.extend(row(m.cfg.mask)?); }
    m.add_context(&f32s("taps.bin")?, 0);
    let h = m.hidden(&x, pos);
    std::fs::write(dir.join("hidden_cpu.bin"), h.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    std::fs::write(dir.join("embeds.bin"), x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    let dev = f32s("hidden.bin")?;
    for (r, (a, b)) in h.chunks(d).zip(dev.chunks(d)).enumerate() {
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| (a * b) as f64).sum::<f64>();
        let off = a.iter().zip(b).map(|(a, b)| (a - b).powi(2) as f64).sum::<f64>().sqrt() / dot(a, a).sqrt();
        println!("row {r}: cosine {:.7}, relative difference {off:.2e}", dot(a, b) / (dot(a, a) * dot(b, b)).sqrt());
    }
    // the device's candidates and logits through this selector
    let lattice: Vec<Vec<(u32, f32, f32)>> = serde_json::from_value(dump["lattice"].clone())?;
    let mut j = 0;
    let picks = m.select(&h, cur, &mut |_| {
        let mut l = vec![f32::MIN; 1 << 18];
        for &(t, u, _) in &lattice[j] { l[t as usize] = u; }
        j += 1;
        l
    });
    let mut worst = 0f32;
    for (p, l) in picks.iter().zip(&lattice) {
        for (t, s) in p.cands.iter().zip(&p.scores) { worst = worst.max((s - l.iter().find(|c| c.0 == *t).unwrap().2).abs()); }
    }
    let ours: Vec<u32> = picks.iter().map(|p| p.token).collect();
    println!("path {ours:?}\ndevice {}\nscores differ by at most {worst}", dump["tokens"]);
    Ok(())
}
