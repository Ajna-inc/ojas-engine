//! ONNX graphs exported from the reference framework modules (random weights) run by the vision IR against the reference framework's own
//! output: `OJAS_GRAPH_GOLDEN=<dir>` holds `cases.json` (`[{"name", "tol_host", "tol_card"}]`) and per case
//! `<name>.onnx`, `<name>.in` (f32, the graph's single input) and `<name>.out` (f32, the first output).
//! Written by `scripts/graph_reference.py`. The card runs with `--features cuda -- --include-ignored` and
//! `OJAS_GRAPH_GPU=1` (hold the card lock).

use std::path::PathBuf;

fn floats(p: PathBuf) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "output size");
    let (mut n, mut d) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        n += f64::from(x - y).powi(2);
        d += f64::from(*y).powi(2);
    }
    (n / d.max(1e-30)).sqrt()
}

fn run(card: bool) {
    let Some(dir) = std::env::var_os("OJAS_GRAPH_GOLDEN").map(PathBuf::from) else { return };
    let cases: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(dir.join("cases.json")).unwrap()).unwrap();
    let mut failed = vec![];
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let model = ojas_formats::onnx::parse(&std::fs::read(dir.join(format!("{name}.onnx"))).unwrap()).unwrap();
        let mut g = ojas_vision::import(&model, &Default::default()).unwrap();
        ojas_vision::passes::optimize(&mut g);
        let (input, want) = (floats(dir.join(format!("{name}.in"))), floats(dir.join(format!("{name}.out"))));
        let (got, tol, who) = if card {
            #[cfg(feature = "cuda")]
            {
                ojas_vision::passes::lower_for_gpu(&mut g);
                let mut ex = ojas_vision::exec_gpu::CudaExecutor::new(&g, 0).unwrap();
                (ex.run(&input).unwrap().remove(0), c["tol_card"].as_f64().unwrap(), "card")
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!()
        } else {
            let mut ex = ojas_vision::exec_cpu::CpuExecutor::new(&g, 2);
            (ex.run(&g, &[&input]).unwrap().remove(0), c["tol_host"].as_f64().unwrap(), "host")
        };
        let e = rel_l2(&got, &want);
        println!("{name} on the {who}: rel-L2 {e:.3e} (limit {tol:.0e})");
        if let Some(parts) = c["segments"].as_array() {
            let mut at = 0;
            for (i, len) in parts.iter().enumerate() {
                let len = len.as_u64().unwrap() as usize;
                println!("  part {i}: rel-L2 {:.3e}", rel_l2(&got[at..at + len], &want[at..at + len]));
                at += len;
            }
        }
        if e >= tol {
            failed.push(format!("{name}: {e:.3e}"));
        }
    }
    assert!(failed.is_empty(), "over the limit: {failed:?}");
}

#[test]
fn host_matches_pytorch() {
    run(false);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs the card"]
fn card_matches_pytorch() {
    if std::env::var_os("OJAS_GRAPH_GPU").is_some() {
        run(true);
    }
}
