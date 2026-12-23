//! What an adapter does to a weight `[n][k]`, in the forms a product can take beside the weight
//! itself: low-rank factors, a Kronecker product, a dense matrix, and for DoRA a gain on the
//! rows. [`lay`] works them out for one weight, from the bottom of the stack up; [`mix`]
//! puts them into the weight, and is the reference for a product beside it.
//!
//! DoRA follows the reference implementation's `weight_decompose`: a magnitude per output row is divided by the
//! norm of the rows *before* this adapter's update, a magnitude per column by the norm of the
//! columns after it.

use anyhow::{bail, ensure, Result};

use crate::lora::{Adapter, Factors, LoraUnsupported, Tensor};
use crate::placing::Placed;

/// `delta[a * o2 + b][c * i2 + d] = outer[a][c] * inner[b][d]`, each row times its gain.
#[derive(Clone, Debug)]
pub struct Kron {
    /// `[o1][i1]`
    pub outer: Vec<f32>,
    /// `[o2][i2]`
    pub inner: Vec<f32>,
    pub o1: usize,
    pub i1: usize,
    pub o2: usize,
    pub i2: usize,
    pub gain: Option<Vec<f32>>,
}

/// An update of a weight at strength 1.
#[derive(Clone, Debug)]
pub enum Update {
    Low(Factors),
    Kron(Kron),
    /// `[n][k]`
    Dense { n: usize, k: usize, values: Vec<f32> },
}

/// Row-major `[m][r] x [r][n]`.
fn product(a: &[f32], b: &[f32], r: usize) -> Vec<f32> {
    let n = b.len() / r;
    let mut out = vec![0.0; a.len() / r * n];
    for (row, a) in out.chunks_exact_mut(n).zip(a.chunks_exact(r)) {
        for (&a, b) in a.iter().zip(b.chunks_exact(n)) {
            row.iter_mut().zip(b).for_each(|(o, b)| *o += a * b);
        }
    }
    out
}

/// Rows and columns of a tensor flattened behind its first dimension.
fn flat(t: &Tensor) -> (usize, usize) {
    let rows = t.shape.first().copied().unwrap_or(1).max(1);
    (rows, t.data.len() / rows)
}

fn joined(a: &Tensor, b: &Tensor, what: &str) -> Result<Tensor> {
    let ((m, r), (rb, n)) = (flat(a), flat(b));
    ensure!(r == rb && r > 0, "the factors of {what} do not agree on the rank: {:?} and {:?}", a.shape, b.shape);
    Tensor::new(vec![m, n], product(&a.data, &b.data, r))
}

fn scale_of(alpha: Option<f32>, rank: Option<usize>) -> f32 {
    match (alpha, rank) {
        (Some(a), Some(r)) => a / r as f32,
        _ => 1.0,
    }
}

/// `v` divided by its largest magnitude, and that magnitude: small factors keep their precision
/// in half.
fn unit(v: &mut [f32]) -> f32 {
    let most = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    if most > 0.0 && most.is_finite() {
        v.iter_mut().for_each(|x| *x /= most);
        most
    } else {
        1.0
    }
}

/// The rows and columns of what an adapter adds to; an error if its parts do not fit together.
pub fn size(adapter: &Adapter) -> Result<(usize, usize)> {
    Ok(match adapter {
        Adapter::Lora(p) => {
            if p.reshape.is_some() {
                return Err(LoraUnsupported("reshape_weight (an adapter that changes the size of its weight)".into()).into());
            }
            let ((n, r), (rank, k)) = (flat(&p.up), flat(&p.down));
            ensure!(r == rank && r > 0, "its two factors do not agree on the rank: {:?} and {:?}", p.up.shape, p.down.shape);
            (n, k * p.mid.as_ref().map_or(1, |m| m.shape.iter().skip(2).product()))
        }
        Adapter::Lokr(p) => {
            let side = |w: &Option<Tensor>, a: &Option<Tensor>, b: &Option<Tensor>, core: Option<&Tensor>| -> Result<(usize, usize)> {
                Ok(match (w, a, b, core) {
                    (Some(w), ..) => flat(w),
                    (None, Some(a), Some(b), None) => {
                        ensure!(flat(a).1 == flat(b).0, "the factors of its Kronecker product do not agree on the rank");
                        (flat(a).0, flat(b).1)
                    }
                    (None, Some(a), Some(b), Some(t)) => (flat(a).1, flat(b).1 * t.shape.iter().skip(2).product::<usize>()),
                    _ => bail!("a Kronecker product without one of its sides"),
                })
            };
            let (a, b) = (side(&p.w1, &p.w1_a, &p.w1_b, None)?, side(&p.w2, &p.w2_a, &p.w2_b, p.t2.as_ref())?);
            (a.0 * b.0, a.1 * b.1)
        }
        Adapter::Loha(p) => match &p.t1 {
            None => {
                let ((n, r1), (q1, k)) = (flat(&p.w1_a), flat(&p.w1_b));
                let ((n2, r2), (q2, k2)) = (flat(&p.w2_a), flat(&p.w2_b));
                ensure!(r1 == q1 && r2 == q2 && r1 > 0 && r2 > 0, "the factors of its products do not agree on the rank");
                ensure!((n, k) == (n2, k2), "its two products are {n}x{k} and {n2}x{k2}");
                (n, k)
            }
            Some(t) => (flat(&p.w1_a).1, flat(&p.w1_b).1 * t.shape.iter().skip(2).product::<usize>()),
        },
        Adapter::Diff(t) => flat(t),
        Adapter::Set(_) => return Err(LoraUnsupported("set_weight (a file that replaces a weight)".into()).into()),
    })
}

/// Row by row Kronecker products: `(a1 b1) ∘ (a2 b2)` as one product of rank `r1 * r2`, every
/// rank's column and row brought to a largest magnitude of 1.
fn hadamard((a1, b1): (&Tensor, &Tensor), (a2, b2): (&Tensor, &Tensor), scale: f32) -> Factors {
    let ((n, r1), (_, k)) = (flat(a1), flat(b1));
    let r2 = flat(a2).1;
    let rank = r1 * r2;
    let (mut up, mut down, mut scales) = (vec![0.0; n * rank], vec![0.0; rank * k], vec![0.0; rank]);
    for p in 0..r1 {
        for q in 0..r2 {
            let j = p * r2 + q;
            let mut column: Vec<f32> = (0..n).map(|i| a1.data[i * r1 + p] * a2.data[i * r2 + q]).collect();
            let row = &mut down[j * k..(j + 1) * k];
            for ((d, x), y) in row.iter_mut().zip(&b1.data[p * k..]).zip(&b2.data[q * k..]) {
                *d = x * y;
            }
            scales[j] = scale * unit(row) * unit(&mut column);
            column.iter().enumerate().for_each(|(i, v)| up[i * rank + j] = *v);
        }
    }
    Factors { n, k, rank, up, down, scale: scales }
}

impl Update {
    /// The cheapest form that is exact.
    pub fn of(adapter: &Adapter) -> Result<Update> {
        let (n, k) = size(adapter)?;
        Ok(match adapter {
            Adapter::Lora(_) => match adapter.factors()? {
                Some(f) => Update::Low(f),
                None => bail!("a LoRA without factors"),
            },
            Adapter::Lokr(p) => {
                let (mut rank, mut two) = (None, None);
                let outer = match (&p.w1, &p.w1_a, &p.w1_b) {
                    (None, Some(a), Some(b)) => {
                        rank = Some(flat(b).0);
                        joined(a, b, "lokr_w1")?
                    }
                    (Some(w), ..) => w.clone(),
                    _ => bail!("a Kronecker product without one of its sides"),
                };
                if let (None, Some(a), Some(b)) = (&p.w2, &p.w2_a, &p.w2_b) {
                    rank = Some(flat(b).0);
                    if p.t2.is_none() {
                        two = Some(joined(a, b, "lokr_w2")?);
                    }
                }
                let Some(inner) = p.w2.as_ref().or(two.as_ref()) else {
                    // with a core tensor (convolutions): rare, and small
                    return Ok(Update::Dense { n, k, values: adapter.delta(n * k)? });
                };
                let ((o1, i1), (o2, i2)) = (flat(&outer), flat(inner));
                let (mut outer, mut inner) = (outer.data, inner.data.clone());
                let scale = scale_of(p.alpha, rank) * unit(&mut inner);
                outer.iter_mut().for_each(|v| *v *= scale);
                Update::Kron(Kron { outer, inner, o1, i1, o2, i2, gain: None })
            }
            Adapter::Loha(p) => {
                let (r1, r2) = (flat(&p.w1_b).0, flat(&p.w2_b).0);
                if p.t1.is_none() && p.t2.is_none() && r1 * r2 * (n + k) < n * k {
                    Update::Low(hadamard((&p.w1_a, &p.w1_b), (&p.w2_a, &p.w2_b), scale_of(p.alpha, Some(r1))))
                } else {
                    Update::Dense { n, k, values: adapter.delta(n * k)? }
                }
            }
            Adapter::Diff(t) => Update::Dense { n, k, values: t.data.clone() },
            Adapter::Set(_) => bail!("a weight that is replaced"),
        })
    }

    pub fn size(&self) -> (usize, usize) {
        match self {
            Update::Low(f) => (f.n, f.k),
            Update::Kron(x) => (x.o1 * x.o2, x.i1 * x.i2),
            Update::Dense { n, k, .. } => (*n, *k),
        }
    }

    /// The update as one matrix `[n][k]`.
    pub fn dense(&self) -> Vec<f32> {
        match self {
            Update::Low(f) => f.dense(),
            Update::Kron(x) => {
                let k = x.i1 * x.i2;
                let mut out = Vec::with_capacity(x.o1 * x.o2 * k);
                for (a, outer) in x.outer.chunks_exact(x.i1).enumerate() {
                    for (b, inner) in x.inner.chunks_exact(x.i2).enumerate() {
                        let gain = x.gain.as_ref().map_or(1.0, |g| g[a * x.o2 + b]);
                        out.extend(outer.iter().flat_map(|o| inner.iter().map(move |i| gain * o * i)));
                    }
                }
                out
            }
            Update::Dense { values, .. } => values.clone(),
        }
    }

    /// Every row times its gain.
    fn scale_rows(self, gain: &[f32]) -> Update {
        match self {
            Update::Low(mut f) => {
                f.up.chunks_exact_mut(f.rank).zip(gain).for_each(|(row, g)| row.iter_mut().for_each(|v| *v *= g));
                Update::Low(f)
            }
            Update::Kron(x) => Update::Kron(Kron { gain: Some(gain.to_vec()), ..x }),
            Update::Dense { n, k, mut values } => {
                values.chunks_exact_mut(k).zip(gain).for_each(|(row, g)| row.iter_mut().for_each(|v| *v *= g));
                Update::Dense { n, k, values }
            }
        }
    }

    /// The lower half of the rows first: a (scale, shift) pair written the other way round.
    fn swap_halves(self) -> Update {
        let (n, k) = self.size();
        match self {
            Update::Low(mut f) => {
                let half = f.up.len() / 2;
                f.up.rotate_left(half);
                Update::Low(f)
            }
            other => {
                let mut values = other.dense();
                let half = values.len() / 2;
                values.rotate_left(half);
                Update::Dense { n, k, values }
            }
        }
    }
}

/// One layer beside a weight, on the rows from `first` on. The layers of an adapter are added
/// at its strength, in order.
#[derive(Clone, Debug)]
pub enum Layer {
    /// `y += strength * update(x)`
    Add { first: usize, update: Update },
    /// `y += strength * (gain * y + offset)`, `y` being the product with its bias and the
    /// layers before this one.
    Rows { first: usize, gain: Vec<f32>, offset: Vec<f32> },
}

/// A weight of the model's file as float32, and its bias.
pub struct Base {
    pub values: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

fn row_norms(w: &[f32], k: usize) -> Vec<f32> {
    w.chunks_exact(k).map(|r| (r.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt() + f64::from(f32::EPSILON)) as f32).collect()
}

fn column_norms(w: &[f32], k: usize) -> Vec<f32> {
    let mut sums = vec![0.0f64; k];
    for row in w.chunks_exact(k) {
        sums.iter_mut().zip(row).for_each(|(s, v)| *s += f64::from(*v).powi(2));
    }
    sums.iter().map(|s| (s.sqrt() + f64::from(f32::EPSILON)) as f32).collect()
}

/// The layers of one adapter's part `p`; `rows` are the weight's under it, with everything
/// below this adapter, and are read for DoRA only.
fn layers(p: &Placed, rows: Option<(&[f32], Option<&[f32]>)>) -> Result<Vec<Layer>> {
    let first = p.first;
    let mut update = Update::of(&p.adapter)?;
    if p.swap {
        update = update.swap_halves();
    }
    let Some(magnitude) = &p.dora else { return Ok(vec![Layer::Add { first, update }]) };
    let Some((w, bias)) = rows else { bail!("a DoRA needs the weight it is on") };
    let (n, k) = update.size();
    if p.by_row {
        let gain: Vec<f32> = magnitude.iter().zip(row_norms(w, k)).map(|(d, norm)| d / norm).collect();
        let less: Vec<f32> = gain.iter().map(|g| g - 1.0).collect();
        let offset = match bias {
            Some(b) => less.iter().zip(b).map(|(g, b)| -g * b).collect(),
            None => vec![0.0; n],
        };
        return Ok(vec![Layer::Rows { first, gain: less, offset }, Layer::Add { first, update: update.scale_rows(&gain) }]);
    }
    let mut values = update.dense();
    values.iter_mut().zip(w).for_each(|(d, w)| *d += w);
    let gain: Vec<f32> = magnitude.iter().zip(column_norms(&values, k)).map(|(d, norm)| d / norm).collect();
    for (row, w) in values.chunks_exact_mut(k).zip(w.chunks_exact(k)) {
        for ((v, g), w) in row.iter_mut().zip(&gain).zip(w) {
            *v = *v * g - w;
        }
    }
    Ok(vec![Layer::Add { first, update: Update::Dense { n, k, values } }])
}

/// `layer` at `strength` on the matrix itself.
fn put(w: &mut [f32], k: usize, layer: &Layer, strength: f32) {
    match layer {
        Layer::Add { first, update } => {
            w[first * k..].iter_mut().zip(update.dense()).for_each(|(w, d)| *w += strength * d);
        }
        // the bias is not part of the matrix, so its offset is not either
        Layer::Rows { first, gain, .. } => {
            for (row, g) in w[first * k..].chunks_exact_mut(k).zip(gain) {
                row.iter_mut().for_each(|w| *w += strength * g * *w);
            }
        }
    }
}

/// What a stack of adapters does to one weight.
pub struct Laid {
    /// The adapter each layer belongs to, by its place in the stack.
    pub layers: Vec<(usize, Layer)>,
    /// A layer depends on the strengths of those below it: other strengths need other layers.
    pub fixed: bool,
}

/// The layers of the adapters `stack` (each with its strength) beside the weight `name`, `k`
/// wide. `base` reads the weight; it is called for DoRA only.
pub fn lay(name: &str, k: usize, stack: &[(Vec<Placed>, f32)], base: impl FnOnce() -> Result<Base>) -> Result<Laid> {
    let on: Vec<(usize, &Placed, f32)> = stack.iter().enumerate().flat_map(|(i, (placed, s))| placed.iter().filter(|p| p.weight == name).map(move |p| (i, p, *s))).collect();
    let last = on.iter().rposition(|(_, p, _)| p.dora.is_some());
    let mut below = if last.is_some() { Some(base()?) } else { None };
    let mut out = Laid { layers: Vec::new(), fixed: last.is_some_and(|at| on[..at].iter().any(|(i, ..)| *i != on[at].0)) };
    for (at, &(adapter, p, strength)) in on.iter().enumerate() {
        let rows = below.as_ref().map(|b| {
            let to = p.first + p.rows;
            (&b.values[p.first * k..to * k], b.bias.as_ref().map(|b| &b[p.first..to]))
        });
        let new = layers(p, rows)?;
        if let (Some(b), true) = (&mut below, last.is_some_and(|last| at < last)) {
            new.iter().for_each(|l| put(&mut b.values, k, l, strength));
        }
        out.layers.extend(new.into_iter().map(|l| (adapter, l)));
    }
    Ok(out)
}

/// A weight `[n][k]` with layers in it, each at the strength of its adapter.
pub fn mix(base: &[f32], k: usize, layers: &[(usize, Layer)], strengths: &[f32]) -> Vec<f32> {
    let mut w = base.to_vec();
    layers.iter().for_each(|(i, layer)| put(&mut w, k, layer, strengths[*i]));
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::{LohaParts, LokrParts, LoraParts};

    fn numbers(count: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..count)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 16) as f32 / 32768.0 - 1.0
            })
            .collect()
    }

    fn t(shape: &[usize], seed: u32) -> Tensor {
        Tensor::new(shape.to_vec(), numbers(shape.iter().product(), seed)).unwrap()
    }

    fn lora(n: usize, k: usize, r: usize, seed: u32) -> Adapter {
        Adapter::Lora(LoraParts { up: t(&[n, r], seed), down: t(&[r, k], seed + 1), mid: None, alpha: Some(3.0), reshape: None })
    }

    fn on(adapter: Adapter, dora: Option<(Vec<f32>, bool)>) -> Placed {
        let (rows, _) = size(&adapter).unwrap();
        let by_row = dora.as_ref().is_some_and(|d| d.1);
        Placed { weight: "w".into(), first: 0, rows, adapter, swap: false, dora: dora.map(|d| d.0), by_row }
    }

    fn merged(name: &str, k: usize, stack: &[(Vec<Placed>, f32)], base: Base) -> Result<Vec<f32>> {
        let w = base.values.clone();
        let strengths: Vec<f32> = stack.iter().map(|s| s.1).collect();
        Ok(mix(&w, k, &lay(name, k, stack, || Ok(base))?.layers, &strengths))
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert!((a - b).abs() < 1e-4 * (1.0 + b.abs()), "[{i}] {a} and {b}");
        }
    }

    #[test]
    fn every_form_is_the_dense_update() {
        let lokr = |p: LokrParts| Adapter::Lokr(LokrParts { alpha: Some(2.0), ..p });
        let loha = |r: usize| Adapter::Loha(LohaParts { w1_a: t(&[24, r], 1), w1_b: t(&[r, 16], 2), w2_a: t(&[24, r], 3), w2_b: t(&[r, 16], 4), t1: None, t2: None, alpha: Some(1.5) });
        let cases = [
            lora(24, 16, 5, 9),
            lokr(LokrParts { w1: Some(t(&[4, 2], 1)), w2: Some(t(&[6, 8], 2)), ..Default::default() }),
            lokr(LokrParts { w1: Some(t(&[4, 2], 1)), w2_a: Some(t(&[6, 3], 2)), w2_b: Some(t(&[3, 8], 5)), ..Default::default() }),
            lokr(LokrParts { w1_a: Some(t(&[4, 2], 1)), w1_b: Some(t(&[2, 2], 6)), w2: Some(t(&[6, 8], 2)), ..Default::default() }),
            loha(2),
            loha(9),
            Adapter::Diff(t(&[24, 16], 8)),
        ];
        for a in &cases {
            assert_eq!(size(a).unwrap(), (24, 16));
            let u = Update::of(a).unwrap();
            assert_eq!(u.size(), (24, 16));
            close(&u.dense(), &a.delta(24 * 16).unwrap());
        }
        assert!(matches!(Update::of(&cases[4]).unwrap(), Update::Low(_)), "a small LoHa is low-rank");
        assert!(matches!(Update::of(&cases[5]).unwrap(), Update::Dense { .. }));
    }

    #[test]
    fn a_magnitude_per_row_or_column() {
        let (n, k) = (6, 4);
        let w = numbers(n * k, 20);
        let base = || Base { values: w.clone(), bias: Some(numbers(n, 21)) };
        let a = lora(n, k, 2, 30);
        let delta = a.delta(n * k).unwrap();
        let sum = |i: usize| w[i] + delta[i];
        // rows: divided by the norm of the weight alone
        let d: Vec<f32> = numbers(n, 22).iter().map(|v| v + 2.0).collect();
        let norm = |r: usize| w[r * k..(r + 1) * k].iter().map(|v| v * v).sum::<f32>().sqrt();
        let want: Vec<f32> = (0..n * k).map(|i| w[i] + 0.7 * (d[i / k] / norm(i / k) * sum(i) - w[i])).collect();
        close(&merged("w", k, &[(vec![on(a.clone(), Some((d, true)))], 0.7)], base()).unwrap(), &want);
        // columns: by the norm of the sum
        let d: Vec<f32> = numbers(k, 23).iter().map(|v| v + 2.0).collect();
        let norm = |c: usize| (0..n).map(|r| sum(r * k + c).powi(2)).sum::<f32>().sqrt();
        let want: Vec<f32> = (0..n * k).map(|i| w[i] + 0.7 * (d[i % k] / norm(i % k) * sum(i) - w[i])).collect();
        close(&merged("w", k, &[(vec![on(a, Some((d, false)))], 0.7)], base()).unwrap(), &want);
    }

    #[test]
    fn a_magnitude_is_of_what_lies_below() {
        let (n, k) = (6, 4);
        let base = || Base { values: numbers(n * k, 40), bias: None };
        let d = vec![1.5; n];
        let under = (vec![on(lora(n, k, 2, 50), None)], 0.5);
        let dora = || (vec![on(lora(n, k, 2, 60), Some((d.clone(), true)))], 1.0);
        let first = merged("w", k, std::slice::from_ref(&under), base()).unwrap();
        let want = merged("w", k, &[dora()], Base { values: first, bias: None }).unwrap();
        let stack = [under, dora()];
        close(&merged("w", k, &stack, base()).unwrap(), &want);
        assert!(lay("w", k, &stack, || Ok(base())).unwrap().fixed);
        assert!(!lay("w", k, &[dora()], || Ok(base())).unwrap().fixed);
        let plain = [(vec![on(lora(n, k, 2, 1), None)], 1.0)];
        assert!(lay("w", k, &plain, || panic!("only DoRA reads the weight")).unwrap().layers.len() == 1);
    }

    #[test]
    fn swapped_halves() {
        let a = lora(6, 4, 2, 70);
        let d = a.delta(24).unwrap();
        let p = Placed { swap: true, ..on(a, None) };
        close(&merged("w", 4, &[(vec![p], 1.0)], Base { values: vec![0.0; 24], bias: None }).unwrap(), &[&d[12..], &d[..12]].concat());
    }
}
