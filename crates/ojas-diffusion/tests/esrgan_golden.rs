//! The RRDB reference against the reference framework: `scripts/esrgan_reference.py OUT [unshuffle]` writes the
//! fixtures; `OJAS_ESR_TINY` names the directory that holds the folders `f1`, `f2`, `f4`.

use ojas_diffusion::esrgan::Net;
use ojas_diffusion::rel_l2;

fn floats(path: &str) -> Vec<f32> {
    std::fs::read(path).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn check(dir: &str, file: &str) {
    let net = Net::load(&format!("{dir}/{file}.safetensors")).unwrap();
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).unwrap();
    let m: Vec<usize> = meta.split_whitespace().map(|v| v.parse().unwrap()).collect();
    assert_eq!(net.cfg.scale(), m[2], "{dir}");
    let x = floats(&format!("{dir}/in.f32"));
    let want = floats(&format!("{dir}/ref.f32"));
    let got = net.forward_host(&x, m[0], m[1]).unwrap();
    let e = rel_l2(&got, &want);
    eprintln!("{dir}/{file}: rel-L2 {e:.3e}");
    assert!(e < 1e-5, "{e}");
}

#[test]
fn the_host_matches_reference() {
    let Ok(root) = std::env::var("OJAS_ESR_TINY") else { return eprintln!("OJAS_ESR_TINY not set: skipped") };
    check(&format!("{root}/f1"), "new");
    check(&format!("{root}/f1"), "old");
    check(&format!("{root}/f2"), "new");
    check(&format!("{root}/f4"), "new");
}
