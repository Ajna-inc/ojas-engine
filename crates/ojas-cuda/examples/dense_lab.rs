//! Variants of the one-row Q4L matvec of the dense runner on the matmul shapes of small and large dense models, timed with
//! the weights of 16 layers in turn (nothing stays in the cache). `dense_lab` prints microseconds a launch, the weight
//! bytes read a second as a share of 1008 GB/s, and how far each variant's answer is from the first variant's.
use anyhow::Result;
use ojas_core::Device;
use ojas_cuda::CudaGpu;

fn rnd(state: &mut u64) -> u32 {
    *state ^= *state << 13; *state ^= *state >> 7; *state ^= *state << 17;
    (*state >> 16) as u32
}

/// Q6_K super-blocks of the file to the planar layout: ql[N][K/2], qh[N][K/4], sc[N][K/16], d[N][K/256].
fn planar(w: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let nb = k / 256;
    let (mut ql, mut qh, mut sc, mut d) = (vec![0u8; n * k / 2], vec![0u8; n * k / 4], vec![0u8; n * k / 16], vec![0u8; n * nb * 2]);
    for row in 0..n {
        for sb in 0..nb {
            let b = &w[(row * nb + sb) * 210..][..210];
            d[(row * nb + sb) * 2..][..2].copy_from_slice(&b[208..210]);
            for h in 0..2 {
                for q in 0..4 {
                    let run = sb * 8 + h * 4 + q;
                    sc[row * (k / 16) + 2 * run] = b[192 + 8 * h + 2 * q];
                    sc[row * (k / 16) + 2 * run + 1] = b[192 + 8 * h + 2 * q + 1];
                    for l in 0..32 {
                        let nib = (b[64 * h + (q & 1) * 32 + l] >> (4 * (q >> 1))) & 15;
                        let two = (b[128 + 32 * h + l] >> (2 * q)) & 3;
                        ql[row * (k / 2) + 16 * run + l / 2] |= nib << (4 * (l & 1));
                        qh[row * (k / 4) + 8 * run + l / 4] |= two << (2 * (l & 3));
                    }
                }
            }
        }
    }
    (ql, qh, sc, d)
}

fn q6(g: &CudaGpu) -> Result<()> {
    let src = include_str!("dense_lab6.cu");
    let names = ["q6_0", "q6p1", "q6p2", "q6p4"];
    let pipes: Vec<_> = names.iter().map(|n| g.pipeline(src, n).map_err(|e| anyhow::anyhow!("{n}: {e:#}"))).collect::<Result<_>>()?;
    let shapes: [(&str, usize, usize); 6] = [
        ("1B head", 128256, 2048), ("1B down", 2048, 8192), ("1B v", 512, 2048), ("7B head", 32768, 4096), ("7B down", 4096, 14336), ("7B v", 1024, 4096),
    ];
    let mut st = 0x1234_5678_9abc_def1u64;
    let halves = [0x2c00u16, 0x2e66, 0x3000, 0x3266, 0x2a00, 0x3400, 0x2400, 0x2800];
    println!("{:<10} {:>9} | {}", "shape", "bytes MB", names.iter().map(|n| format!("{n:>16}")).collect::<Vec<_>>().join(""));
    for (label, n, k) in shapes {
        let bytes = n * k / 256 * 210;
        let layers = if bytes > 100_000_000 { 2 } else if bytes > 20_000_000 { 6 } else { 16 };
        let (mut w, mut ql, mut qh, mut sc, mut dd) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..layers {
            let mut raw: Vec<u8> = (0..bytes).map(|_| rnd(&mut st) as u8).collect();
            for blk in raw.chunks_exact_mut(210) {
                let h = halves[rnd(&mut st) as usize % 8].to_le_bytes();
                blk[208] = h[0]; blk[209] = h[1];
                for s in &mut blk[192..208] { *s = (rnd(&mut st) % 21) as u8; }   // small positive scales
            }
            let (a, b, c, d) = planar(&raw, n, k);
            w.push(g.upload_bytes(&raw)?);
            ql.push(g.upload_bytes(&a)?); qh.push(g.upload_bytes(&b)?); sc.push(g.upload_bytes(&c)?); dd.push(g.upload_bytes(&d)?);
        }
        let x = g.upload_bytes(&(0..k).flat_map(|_| halves[rnd(&mut st) as usize % 8].to_le_bytes()).collect::<Vec<_>>())?;
        let y = g.alloc_bytes(n * 4)?;
        let mut first: Option<Vec<f32>> = None;
        let mut cells = Vec::new();
        for (vi, name) in names.iter().enumerate() {
            let rows = match *name { "q6p2" => 16, "q6p4" => 32, _ => 8 };
            let grid = [n.div_ceil(rows) as u32, 1, 1];
            let c = [k as u32, n as u32];
            let launch = |l: usize| g.dispatch_pipeline(&pipes[vi], &[(&x, 0), (&w[l], 0), (&ql[l], 0), (&qh[l], 0), (&sc[l], 0), (&dd[l], 0), (&y, 0)], &c, grid, [256, 1, 1], 0);
            launch(0)?;
            g.sync()?;
            let mut out = vec![0u8; n * 4];
            g.read_bytes(&y, 0, &mut out)?;
            let v: Vec<f32> = out.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let diff = match &first {
                None => { first = Some(v); "ref".to_string() }
                Some(f) => {
                    let mx = f.iter().zip(&v).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
                    let sc = f.iter().map(|a| a.abs() as f64).fold(0.0, f64::max).max(1e-30);
                    if f == &v { "bit-eq".to_string() } else { format!("{:.0e}", mx / sc) }
                }
            };
            let reps = (160 / layers).max(1);
            let rec = g.capture(&mut |_| { for _ in 0..reps { for l in 0..layers { launch(l)?; } } Ok(()) })?.expect("a recording");
            g.replay(&rec)?; g.sync()?;
            let mut best = f64::MAX;
            for _ in 0..7 {
                let t = std::time::Instant::now();
                g.replay(&rec)?; g.sync()?;
                best = best.min(t.elapsed().as_secs_f64() / (reps * layers) as f64);
            }
            cells.push(format!("{:>6.1}us {:>3.0}% {:>6}", best * 1e6, bytes as f64 / best / 1e9 / 1008.0 * 100.0, diff));
        }
        println!("{:<10} {:>9.1} | {}", label, bytes as f64 / 1e6, cells.join(" "));
    }
    Ok(())
}

fn main() -> Result<()> {
    let g = CudaGpu::new(0)?;
    if std::env::args().nth(1).as_deref() == Some("q6") { return q6(&g); }
    let src = include_str!("dense_lab.cu");
    let names = ["v0", "vb1", "vb2", "vb4", "ve1", "ve2", "ve4", "ve1d2", "ve2d2"];
    let mut pipes = Vec::new();
    for n in names {
        pipes.push(g.pipeline(src, n).map_err(|e| anyhow::anyhow!("{n}: {e:#}"))?);
    }
    // (label, N, K)
    let shapes: [(&str, usize, usize); 9] = [
        ("1B qkv", 3072, 2048), ("1B wo", 2048, 2048), ("1B gate|up", 16384, 2048), ("1B down", 2048, 8192),
        ("7B qkv", 6144, 4096), ("7B wo", 4096, 4096), ("7B gate|up", 28672, 4096), ("7B down", 4096, 14336), ("head-sized", 32768, 4096),
    ];
    let mut st = 0x9e3779b97f4a7c15u64;
    let halves = [0x2c00u16, 0x2e66, 0x3000, 0x3266, 0xac00, 0xae66, 0x2a00, 0x3400];
    println!("{:<12} {:>9} | {}", "shape", "bytes MB", names.iter().map(|n| format!("{n:>14}")).collect::<Vec<_>>().join(""));
    for (label, n, k) in shapes {
        let layers = if n * k > 100_000_000 { 6 } else { 16 };
        let wbytes = n * k / 2;
        let sbytes = n * k / 32 * 2;
        let (mut w, mut qa, mut qb) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..layers {
            w.push(g.upload_bytes(&(0..wbytes).map(|_| rnd(&mut st) as u8).collect::<Vec<_>>())?);
            qa.push(g.upload_bytes(&(0..sbytes / 2).flat_map(|_| halves[rnd(&mut st) as usize % 8].to_le_bytes()).collect::<Vec<_>>())?);
            qb.push(g.upload_bytes(&(0..sbytes / 2).flat_map(|_| halves[rnd(&mut st) as usize % 8].to_le_bytes()).collect::<Vec<_>>())?);
        }
        let x = g.upload_bytes(&(0..k).flat_map(|_| halves[rnd(&mut st) as usize % 8].to_le_bytes()).collect::<Vec<_>>())?;
        let y = g.alloc_bytes(n * 4)?;
        let mut first: Option<Vec<f32>> = None;
        let mut cells = Vec::new();
        for (vi, name) in names.iter().enumerate() {
            let rows = match *name { "vb2" | "ve2" | "ve2d2" => 16, "vb4" | "ve4" => 32, _ => 8 };
            let grid = [n.div_ceil(rows) as u32, 1, 1];
            let c = [k as u32, n as u32];
            let launch = |l: usize| g.dispatch_pipeline(&pipes[vi], &[(&x, 0), (&w[l], 0), (&y, 0), (&qa[l], 0), (&qb[l], 0)], &c, grid, [256, 1, 1], 0);
            launch(0)?;
            g.sync()?;
            let mut out = vec![0u8; n * 4];
            g.read_bytes(&y, 0, &mut out)?;
            let v: Vec<f32> = out.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let diff = match &first {
                None => { first = Some(v); "ref".to_string() }
                Some(f) => {
                    let mx = f.iter().zip(&v).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
                    let sc = f.iter().map(|a| a.abs() as f64).fold(0.0, f64::max).max(1e-30);
                    if f == &v { "bit-eq".to_string() } else { format!("{:.0e}", mx / sc) }
                }
            };
            let rec = g.capture(&mut |_| {
                for rep in 0..(160 / layers).max(1) { let _ = rep; for l in 0..layers { launch(l)?; } }
                Ok(())
            })?.expect("a recording");
            g.replay(&rec)?; g.sync()?;
            let launches = (160 / layers).max(1) * layers;
            let mut best = f64::MAX;
            for _ in 0..7 {
                let t = std::time::Instant::now();
                g.replay(&rec)?; g.sync()?;
                best = best.min(t.elapsed().as_secs_f64() / launches as f64);
            }
            let gbs = (wbytes + sbytes * 2) as f64 / best / 1e9;
            cells.push(format!("{:>6.1}us {:>3.0}% {:>6}", best * 1e6, gbs / 1008.0 * 100.0, diff));
        }
        println!("{:<12} {:>9.1} | {}", label, (wbytes + 2 * sbytes) as f64 / 1e6, cells.join(" "));
    }
    Ok(())
}
