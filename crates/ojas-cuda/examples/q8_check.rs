//! The int8 conv (`conv::Q8Conv`) against an exact integer reference on the shapes the executor plans:
//! the sums are integers, so the f16 output must match to its rounding and the int8 output to one step.
//! Also times each shape. `cargo run --release -p ojas-cuda --example q8_check -- [cin,h,w,cout,k,s,n ..]`
use ojas_core::conv::{ConvGeom, Storage};
use ojas_core::{Device, KernelRuntime};
use ojas_cuda::conv::{quantize_weights, Q8Conv};
use ojas_cuda::device::CudaGpu;
use std::time::Instant;

fn tvec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale }).collect()
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let shapes: Vec<[usize; 7]> = if args.is_empty() {
        vec![[128, 20, 12, 200, 1, 1, 2], [64, 24, 24, 128, 3, 1, 2], [32, 33, 30, 64, 3, 2, 3], [512, 80, 80, 512, 1, 1, 8], [128, 80, 80, 128, 3, 1, 8]]
    } else {
        args.iter().map(|a| { let v: Vec<usize> = a.split(',').map(|x| x.parse().unwrap()).collect(); [v[0], v[1], v[2], v[3], v[4], v[5], *v.get(6).unwrap_or(&8)] }).collect()
    };
    let g = CudaGpu::new(0)?;
    for (si, &[cin, h, w, cout, k, s, n]) in shapes.iter().enumerate() {
        let geom = ConvGeom::square(cin, h, w, cout, k, s, k / 2);
        let (oh, ow) = geom.out_hw();
        let input = Storage { c: cin, cs: cin, h, w, pad: geom.max_pad(), spare: geom.spare_cols() };
        let output = Storage { c: cout, cs: cout, h: oh, w: ow, pad: 0, spare: 0 };
        let wt = tvec(cout * cin * k * k, si as u64 + 7, 1.0 / ((cin * k * k) as f32).sqrt());
        let bias = tvec(cout, si as u64 + 9, 0.1);
        let (sx, sy) = (4.0 / 127.0, 6.0 / 127.0);
        let conv = Q8Conv::new(&g, geom, &wt, Some(&bias), 1, input, output, sx)?;
        // input image: random int8 values inside the stored image's interior, zero border
        let (hp, wp) = (input.hp(), input.wp());
        let mut xq = vec![0i8; n * input.img()];
        let raw = tvec(n * cin * h * w, si as u64 + 3, 4.0);
        for i in 0..n { for y in 0..h { for x in 0..w { for c in 0..cin {
            let v = (raw[((i * h + y) * w + x) * cin + c] / sx).round().clamp(-127.0, 127.0) as i8;
            xq[i * input.img() + ((y + input.pad) * wp + x + input.pad) * cin + c] = v;
        } } } }
        let _ = hp;
        let kpad = (k * k * cin).div_ceil(64) * 64;
        let (wq, sw) = quantize_weights(&geom, &wt, kpad);
        let xb = g.upload_bytes(&xq.iter().map(|&v| v as u8).collect::<Vec<_>>())?;
        let y16 = g.upload_f16(&vec![0.0; n * output.img()]);
        let y8 = g.upload_bytes(&vec![0u8; n * output.img()])?;
        conv.dispatch(&g, (&xb, 0), Some((&y16, 0)), Some((&y8, 0, sy)), n)?;
        let mut got = vec![0.0f32; n * output.img()];
        g.read(&y16, &mut got);
        let mut got8 = vec![0u8; n * output.img()];
        g.read_bytes(&y8, 0, &mut got8)?;
        // reference
        let (mut worst, mut worst8, mut bad) = (0f32, 0i32, 0usize);
        let (pt, pl) = (geom.pads[0], geom.pads[1]);
        for i in 0..n { for oy in 0..oh { for ox in 0..ow { for oc in 0..cout {
            let mut acc = 0i64;
            for ky in 0..k { for kx in 0..k {
                let (iy, ix) = ((oy * s + ky) as isize - pt as isize, (ox * s + kx) as isize - pl as isize);
                if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize { continue; }
                for ic in 0..cin {
                    let xv = xq[i * input.img() + ((iy as usize + input.pad) * wp + ix as usize + input.pad) * cin + ic] as i64;
                    acc += xv * wq[oc * kpad + (ky * k + kx) * cin + ic] as i8 as i64;
                }
            } }
            let v = acc as f32 * sx * sw[oc] + bias[oc];
            let v = v / (1.0 + (-v).exp());
            let o = i * output.img() + (oy * ow + ox) * cout + oc;
            let e = (got[o] - v).abs() / v.abs().max(0.05);
            let q = (v / sy).round().clamp(-127.0, 127.0) as i32;
            let e8 = (got8[o] as i8 as i32 - q).abs();
            worst = worst.max(e); worst8 = worst8.max(e8);
            if e > 0.01 || e8 > 1 { bad += 1; }
        } } } }
        let flops = 2.0 * (n * oh * ow * cout * cin * k * k) as f64;
        let t = Instant::now();
        let reps = 20;
        for _ in 0..reps { conv.dispatch(&g, (&xb, 0), Some((&y16, 0)), Some((&y8, 0, sy)), n)?; }
        g.read(&y16, &mut got[..1]);
        let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        let mut modes = String::new();
        for (name, a, b) in [("f16 only", true, false), ("int8 only", false, true)] {
            let t = Instant::now();
            for _ in 0..reps { conv.dispatch(&g, (&xb, 0), a.then_some((&y16, 0)), b.then_some((&y8, 0, sy)), n)?; }
            g.read(&y16, &mut got[..1]);
            let u = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            modes += &format!(" | {name} {u:.0} us");
        }
        println!("{cin:>4}x{h}x{w} -> {cout:<4} k{k} s{s} n{n}: worst rel {worst:.4}, worst int8 step {worst8}, bad {bad}; {us:.0} us {:.1} TOPS{modes}", flops / us / 1e6);
    }
    Ok(())
}
