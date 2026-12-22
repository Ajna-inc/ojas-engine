//! Offline cache simulator. Replays a recorded routing trace (or a synthetic Zipf one) against a
//! VRAM + RAM budget and prints hit rates, disk bytes per token and predicted tokens/s.
//!
//! `expert_sim [--trace file.trace] [--zipf S] [--tokens N] [--layers L] [--experts E] [--k K]
//!   [--blob-mb M] [--t0-gb G] [--t1-gb G] [--pin F] [--hdd-mbps B] [--nvme-mbps B]`
//! Synthetic results are labelled synthetic: they bound the machinery, not any model.
use ojas_cuda::expert_stream::calib::{Phase, TraceFile};
use ojas_cuda::expert_stream::sim::{simulate, tokens_per_second, zipf_trace, Policy, SimConfig};

fn arg<T: std::str::FromStr>(a: &[String], k: &str, d: T) -> T {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (layers, experts, k): (usize, usize, usize) = (arg(&a, "--layers", 40), arg(&a, "--experts", 192), arg(&a, "--k", 6));
    let blob_mb: f64 = arg(&a, "--blob-mb", 8.6);
    let (t0, t1): (f64, f64) = (arg(&a, "--t0-gb", 14.0), arg(&a, "--t1-gb", 10.0));
    let pin: f64 = arg(&a, "--pin", 0.0);
    let (hdd, nvme): (f64, f64) = (arg(&a, "--hdd-mbps", 116.0), arg(&a, "--nvme-mbps", 3000.0));
    let (trace, label) = match a.iter().position(|x| x == "--trace").and_then(|i| a.get(i + 1)) {
        Some(p) => {
            let f = TraceFile::read(std::path::Path::new(p)).expect("trace");
            (f.to_sim(experts, Some(Phase::Decode), None), format!("recorded trace {p}"))
        }
        None => (zipf_trace(arg(&a, "--tokens", 400), layers, experts, k, arg(&a, "--zipf", 1.0), 1),
                 format!("SYNTHETIC zipf s={}", arg(&a, "--zipf", 1.0))),
    };
    let blob = (blob_mb * 1e6) as u64;
    let bytes_of = move |_k: u32| blob;
    let per_token = (layers * k) as f64 * blob as f64;
    println!("{label}: {} tokens, {layers} layers, {experts} experts, top-{k}, blob {blob_mb} MB, {:.2} GB of expert bytes touched per token", trace.len(), per_token / 1e9);
    println!("{:<22} {:>7} {:>7} {:>7} {:>10} {:>9} {:>9}", "policy", "T0 hit", "T1 hit", "total", "disk MB/tok", "HDD tok/s", "NVMe tok/s");
    for (name, pol) in [("lru", Policy::Lru), ("lfu-aging", Policy::LfuAging { age_every: 20_000 }), ("slru", Policy::Slru)] {
        for pf in [0.0, pin] {
            let cfg = SimConfig { n_experts: experts as u32, t0_bytes: (t0 * 1e9) as u64, t1_bytes: (t1 * 1e9) as u64, t0_policy: pol, t1_policy: Policy::Lru, pin_fraction: pf };
            let r = simulate(&cfg, &trace, if pf > 0.0 { Some(&trace) } else { None }, &bytes_of);
            let h = r.hit_rate();
            println!("{:<22} {:>6.1}% {:>6.1}% {:>6.1}% {:>10.1} {:>9.2} {:>9.2}", format!("{name} pin={pf}"), 100.0 * r.t0_rate(), 100.0 * r.t1_rate(), 100.0 * h,
                r.disk_bytes_per_token() / 1e6, tokens_per_second(h, per_token, hdd * 1e6, 0.075), tokens_per_second(h, per_token, nvme * 1e6, 0.075));
            if pin == 0.0 { break; }
        }
    }
}
