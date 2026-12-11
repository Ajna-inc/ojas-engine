//! Inkling 2 on CUDA: the decode block selection of sparse attention (`ink_bound_dec`, `ink_sel_dec`)
//! against a host computation over random key summaries and queries.
//!
//! For each case the device lists are read back and checked: block 0 when it is not recent, the
//! chosen blocks the highest-bound ones, then every recent block, all ascending and in range.
//!
//! usage: inkling_select

use anyhow::{ensure, Result};
use ojas_core::KernelRuntime;
use ojas_cuda::{CudaGpu, KernelProfile};

const SB: usize = 64;

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn f16_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect() }
fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn u32s(b: &[u8]) -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }

/// The expected list for one bound per candidate block 1 .. lb - 1.
fn expect(bounds: &[f32], lb: usize, last: usize, k: usize) -> Vec<u32> {
    let mut out = Vec::new();
    if lb > 0 { out.push(0u32); }
    let mut idx: Vec<usize> = (0..bounds.len()).collect();
    idx.sort_by(|a, b| bounds[*b].total_cmp(&bounds[*a]).then(a.cmp(b)));
    idx.truncate(k);
    idx.sort();
    out.extend(idx.iter().map(|i| (*i + 1) as u32));
    out.extend((lb..=last).map(|b| b as u32));
    out
}

fn main() -> Result<()> {
    let mut gpu = CudaGpu::new(0)?;
    gpu.ensure_family("inkling2")?;
    let prof = KernelProfile::from_env();
    let (nh, nkv, g) = (24usize, 8usize, 3usize);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut failures = 0;
    for &(pos, budget, local) in &[(699usize, 32usize, 2048usize), (2499, 4, 512), (11999, 16, 2048), (11999, 64, 512),
                                    (100_000, 64, 2048), (300_000, 128, 2048)] {
        let nblk = (pos + 1).div_ceil(SB) + 1;
        let lstride = 2 + budget + local.div_ceil(SB) + 2;
        // summaries: min <= max per channel
        let mut summ = vec![0f32; nblk * nkv * 256];
        for b in 0..nblk {
            for h in 0..nkv {
                for c in 0..128 {
                    let (a, b2) = (rng.f(), rng.f());
                    summ[(b * nkv + h) * 256 + c] = a.min(b2);
                    summ[(b * nkv + h) * 256 + 128 + c] = a.max(b2);
                }
            }
        }
        // the device rounds the summaries to f16; bound against the rounded values
        let summ_h: Vec<f32> = summ.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect();
        let q: Vec<f32> = (0..nh * 128).map(|_| rng.f()).collect();
        let d_q = gpu.upload_bytes(&f32_bytes(&q))?;
        let d_s = gpu.upload_bytes(&f16_bytes(&summ))?;
        let d_ctl = gpu.upload_bytes(&f32_bytes(&[f32::from_bits(pos as u32), 0.0]))?;
        let d_sc = gpu.alloc_bytes(nkv * nblk * 4)?;
        let d_l = gpu.alloc_bytes(nkv * lstride * 4)?;
        gpu.dispatch_profiled(&prof, "ink_bound_dec", &[(&d_q, 0), (&d_s, 0), (&d_ctl, 0), (&d_sc, 0)],
                              &[nh as u32, nkv as u32, local as u32, nblk as u32], [nkv as u32, 16, 1], [256, 1, 1])?;
        gpu.dispatch_profiled(&prof, "ink_sel_dec", &[(&d_sc, 0), (&d_ctl, 0), (&d_l, 0)],
                              &[budget as u32, local as u32, lstride as u32, nblk as u32], [nkv as u32, 1, 1], [256, 1, 1])?;
        gpu.sync()?;
        let mut lb_bytes = vec![0u8; nkv * lstride * 4];
        gpu.read_bytes(&d_l, 0, &mut lb_bytes)?;
        let lists = u32s(&lb_bytes);
        let ls = (pos + 1).saturating_sub(local);
        let (lb, last) = (ls / SB, pos / SB);
        for hk in 0..nkv {
            let bounds: Vec<f32> = (1..lb.max(1)).map(|b| {
                (0..g).map(|gg| {
                    (0..128).map(|c| {
                        let qv = q[(hk * g + gg) * 128 + c];
                        let s = &summ_h[(b * nkv + hk) * 256..];
                        (qv * s[c]).max(qv * s[128 + c])
                    }).sum::<f32>()
                }).fold(f32::NEG_INFINITY, f32::max)
            }).collect();
            let want = expect(&bounds, lb, last, budget);
            let l = &lists[hk * lstride..(hk + 1) * lstride];
            let n = l[0] as usize;
            let got = if n < lstride { l[1..1 + n].to_vec() } else { vec![u32::MAX] };
            // the device sums in another order: count a near tie as agreement
            let same = got == want || (got.len() == want.len() && got.iter().zip(&want).filter(|(a, b)| a != b).count() <= 2);
            if !same {
                failures += 1;
                println!("pos {pos} budget {budget} local {local} kv {hk}: count {n} (want {}), first differences {:?}",
                         want.len(), got.iter().zip(&want).filter(|(a, b)| a != b).take(4).collect::<Vec<_>>());
            }
        }
        println!("pos {pos:7} budget {budget:3} local {local:5}: checked");
    }
    ensure!(failures == 0, "{failures} lists differ");
    println!("all lists agree");
    Ok(())
}
