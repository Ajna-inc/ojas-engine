//! Variants of the planar quantised matmuls (`kernels::pq`) and the card's read ceiling, timed
//! back to back: `pq_lab VARIANT...`, each `;`-separated `NAME=VALUE` defines put before the
//! kernel source ("" is the source as it is). The fastest of many single launches is printed:
//! `SHAPES=23x6144x5120,..` picks the weights. On a shared card the others contain another process's time slices.
use anyhow::Result;
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::pq::{matmul, PqAct, PqFmt, PqGroup, PqPrec};
use ojas_cuda::{CuBuf, CudaGpu};
use ojas_formats::synth;

const PROBE: &str = r#"
// every thread streams its own 16-byte lane of consecutive lines; the sum keeps the reads
extern "C" __global__ void read_probe(const uint4* p, unsigned* out, unsigned lines) {
    const unsigned warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), warps = gridDim.x * (blockDim.x >> 5), lane = threadIdx.x & 31;
    unsigned s = 0;
    for (unsigned i = warp; i + 3 * warps < lines / 4; i += 4 * warps) {
        const uint4 a = p[i * 32 + lane], b = p[(i + warps) * 32 + lane], c = p[(i + 2 * warps) * 32 + lane], d = p[(i + 3 * warps) * 32 + lane];
        s += a.x ^ b.y ^ c.z ^ d.w;
    }
    if (s == 0x12345678u) out[0] = s;
}
"#;

fn main() -> Result<()> {
    let g = CudaGpu::new(0)?;
    let fastest = |reps: usize, go: &dyn Fn() -> Result<()>| -> Result<f64> {
        go()?;
        g.sync()?;
        let ev = (0..reps).map(|_| -> Result<_> { let a = g.record_event()?; go()?; Ok((a, g.record_event()?)) }).collect::<Result<Vec<_>>>()?;
        g.sync()?;
        ev.iter().map(|(a, b)| g.elapsed_ms(a, b)).try_fold(f64::MAX, |m, v| Ok(m.min(v?)))
    };
    // GEMM runs use the first 5376 rows, 42 tiles: about a third of a millisecond, short enough
    // to fall between another process's time slices
    let rows: Vec<usize> = std::env::var("ROWS").unwrap_or("1".into()).split(',').map(|r| r.parse().unwrap()).collect();
    let cap = std::env::var("CAP").ok().map_or(usize::MAX, |c| c.parse().unwrap());
    let probe = g.pipeline(PROBE, "read_probe")?;
    let out = g.upload(&[0f32; 4]);
    for mb in if cap == usize::MAX { vec![32usize, 64, 1024] } else { vec![] } {
        let b = g.alloc_bytes(mb << 20)?;
        g.zero_bytes(&b, 0, b.len())?;
        for blocks in [168u32, 336, 672] {
            let t = fastest(60, &|| { g.dispatch_pipeline(&probe, &[(&b, 0), (&out, 0)], &[(b.len() / 128) as u32], [blocks, 1, 1], [256, 1, 1], 0) })?;
            println!("read {mb} MiB, {blocks} blocks: {t:.4} ms = {:.0} GB/s", b.len() as f64 / t / 1e6);
        }
    }
    let shapes = [(12u32, 256usize, 34816usize, 5120usize), (12, 256, 5120, 17408), (13, 256, 16384, 5120), (23, 256, 34816, 5120), (23, 256, 5120, 17408), (14, 256, 65536, 5120)];
    // SHAPES=TYPExNxK,..: those in place of the list
    let shapes: Vec<(u32, usize, usize, usize)> = match std::env::var("SHAPES") {
        Ok(v) => v.split(',').map(|s| { let d: Vec<usize> = s.split('x').map(|d| d.parse().unwrap()).collect(); (d[0] as u32, if d[0] == 8 || d[0] == 20 { 32 } else { 256 }, d[1], d[2]) }).collect(),
        _ => shapes.iter().map(|&(t, b, n, k)| (t, b, n.min(cap), k)).collect(),
    };
    let grp = shapes.iter().map(|&(ty, be, n, k)| PqGroup::from_blocks(&g, PqFmt::of(ty).unwrap(), &[(ty, synth::blocks(ty, n * k / be))], k, 0)).collect::<Result<Vec<_>>>()?;
    let mx = *rows.iter().max().unwrap();
    let x: Vec<f32> = (0..mx * 17408).map(|i| ((i * 7919 % 2003) as f32 / 1001.0) - 1.0).collect();
    let (xd, yd, act) = (g.upload(&x), g.upload(&vec![0f32; mx * shapes.iter().map(|s| s.2).max().unwrap()]), PqAct::alloc(&g, mx * 17408)?);
    // SRC=file: that text in place of the family's own
    let base = ojas_cuda::kernels::family_source("pq").unwrap();
    let base = match std::env::var("SRC") { Ok(f) => base.replace(ojas_cuda::kernels::pq::BODY, &std::fs::read_to_string(f)?), _ => base.to_string() };
    let mut first: Vec<Vec<f32>> = Vec::new();
    let prec = match std::env::var("PREC").as_deref() { Ok("16") => PqPrec::Int16, _ => PqPrec::Int8 };
    for v in std::env::args().skip(1) {
        let defs: String = v.split(';').filter(|d| !d.is_empty()).map(|d| { let (k, val) = d.split_once('=').unwrap_or((d, "1")); format!("#define {k} {val}\n") }).collect();
        // GRID=g: g times the blocks of 256/g threads; SMEM=b: dynamic shared memory a block, which
        // limits how many run on an SM at once; BLOCK=n: threads of a 128-token GEMM block; T=128: one block an SM where two would run
        let val = |k: &str| v.split(';').filter_map(|d| d.split_once('=')).find(|d| d.0 == k).map(|d| d.1.parse::<u32>().unwrap());
        let (gemv_grid, smem) = (val("GRID").unwrap_or(1), val("SMEM").unwrap_or(0));
        let src: &'static str = Box::leak(format!("{defs}{base}").into_boxed_str());
        println!("-- {}", if v.is_empty() { "as is" } else { &v });
        for &m in &rows {
            let (mut line, mut i) = (format!("  {m} rows:"), 0);
            for (p, &(ty, _, n, k)) in grp.iter().zip(&shapes) {
                let quant = std::cell::Cell::new(true);
                let launch = |name: &str, b: &[(&CuBuf, u64)], c: &[u32], gr: [u32; 3], bl: [u32; 3]| -> Result<()> {
                    if name.starts_with("pq_quant") && !quant.get() { return Ok(()); }
                    if let (Some(_), Some(rest)) = (val("T"), name.strip_prefix("pq_gemm128t")) {
                        let f = g.pipeline(src, &format!("pq_gemm128{rest}"))?;
                        return g.dispatch_pipeline(&f, b, c, gr, [256, 1, 1], smem);
                    }
                    let f = g.pipeline(src, name)?;
                    let gr = [if name.starts_with("pq_gemv") { gr[0] * gemv_grid } else { gr[0] }, gr[1], gr[2]];
                    let bl = [if name.starts_with("pq_gemv") { bl[0] / gemv_grid } else if name.starts_with("pq_gemm128") { val("BLOCK").unwrap_or(bl[0]) } else { bl[0] }, 1, 1];
                    g.dispatch_pipeline(&f, b, c, gr, bl, smem)
                };
                let go = || matmul(std::slice::from_ref(p), (&xd, 0), &act, (&yd, 0), m, n, false, prec, &launch);
                go()?;
                quant.set(false);
                let t = fastest(if m == 1 { 200 } else { 60 }, &go)?;
                let mut y = vec![0f32; m * n];
                g.read(&yd, &mut y);
                if first.len() <= i { first.push(y) } else if first[i] != y && rows.len() == 1 { line += " [differs]"; }
                i += 1;
                line += &if m == 1 { format!(" t{ty} {n}x{k} {t:.4} ms {:.0} GB/s |", p.buf.len() as f64 / t / 1e6) }
                         else { format!(" t{ty} {n}x{k} {t:.3} ms {:.0} Tops |", 2.0 * (m * n * k) as f64 / t / 1e9) };
            }
            println!("{line}");
        }
    }
    Ok(())
}
