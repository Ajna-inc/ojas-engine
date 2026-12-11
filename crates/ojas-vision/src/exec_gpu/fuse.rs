//! Joins chains of elementwise and index-moving steps (add, multiply, activation, scale,
//! cut, concat, permute, layout) into one generated kernel each; a sum, maximum or mean over
//! the last axis takes in the chain that feeds it, but nothing is joined after it.
//!
//! Every such step is a function from an output index to a value of the inputs at other
//! indices. A buffer that only such steps write and read need not exist: its reader calls
//! the writer's function instead. Each function rounds to f16 exactly where the step it
//! replaces stored, so the joined kernel gives the same bytes.

/// A launch as the planner made it: kernel name, buffers as (buffer, byte offset) with the
/// written one last, and the constants.
pub(super) struct Call<'a> {
    pub name: &'a str,
    pub bufs: &'a [(usize, u64)],
    pub consts: &'a [u32],
}

/// Joined work in place of one step: the source, its entry, the buffers (written last) and
/// the number of threads that have work.
pub(super) struct Joined {
    pub source: String,
    pub entry: &'static str,
    pub bufs: Vec<(usize, u64)>,
    pub n: usize,
}

pub(super) enum Action {
    Keep,
    /// its output is computed where it is read
    Drop,
    Replace(Joined),
}

/// What a step touches, for steps that cannot be joined too: (buffer, written). `None`: unknown.
pub(super) type Touch = Option<Vec<(usize, bool)>>;

/// Most inlined operations and most external buffers a joined kernel may have.
const MAX_OPS: usize = 24;
const MAX_EXT: usize = 12;
/// Most steps that may recompute a value that only moves data.
const MAX_MOVE_READERS: usize = 4;
const ENTRY: &str = "ojas_joined";

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Binary,
    Act,
    Scale,
    Permute,
    Unpack,
    Copy,
    /// over the last axis; ends a chain: its output is never computed where it is read
    Reduce,
}

fn op(name: &str) -> Option<Op> {
    Some(match name {
        "cnn_binary_bcast_f16" => Op::Binary,
        "cnn_act_f16" => Op::Act,
        "cnn_scale_shift_f16" => Op::Scale,
        "cnn_permute_f16" => Op::Permute,
        "cnn_nhwc_to_nchw_f16" => Op::Unpack,
        "cnn_axis_copy_f16" => Op::Copy,
        "cnn_reduce_last_f16" => Op::Reduce,
        _ => return None,
    })
}

fn well_formed(c: &Call) -> Option<Op> {
    let o = op(c.name)?;
    let (bufs, consts) = match o {
        Op::Binary => (3, 13),
        Op::Act => (2, 2),
        Op::Scale => (2, 3),
        Op::Permute => (2, 12),
        Op::Unpack => (2, 8),
        Op::Copy => (2, 7),
        Op::Reduce => (2, 3),
    };
    (c.bufs.len() == bufs && c.consts.len() == consts).then_some(o)
}

struct Plan<'a> {
    calls: &'a [Option<Call<'a>>],
    writers: Vec<Vec<usize>>,
    readers: Vec<Vec<usize>>,
    inlined: Vec<bool>,
}

impl Plan<'_> {
    fn inputs(&self, step: usize) -> &[(usize, u64)] {
        let b = self.calls[step].as_ref().expect("joinable").bufs;
        &b[..b.len() - 1]
    }

    /// Operations inlined and external buffers needed to evaluate the inputs of `step`,
    /// with `extra` taken as inlined too.
    fn cost(&self, step: usize, extra: usize, ops: &mut usize, ext: &mut Vec<(usize, u64)>) {
        for &(b, off) in self.inputs(step) {
            if self.inlined[b] || b == extra {
                for &w in &self.writers[b] {
                    *ops += 1;
                    if *ops > MAX_OPS {
                        return;
                    }
                    self.cost(w, extra, ops, ext);
                }
            } else if !ext.contains(&(b, off)) {
                ext.push((b, off));
            }
        }
    }

    fn may_inline(&self, b: usize, size: usize) -> bool {
        let (w, r) = (&self.writers[b], &self.readers[b]);
        if w.is_empty() || r.is_empty() {
            return false;
        }
        let whole = |s: &usize| self.calls[*s].as_ref().is_some_and(|c| c.bufs[c.bufs.len() - 1] == (b, 0));
        let read_whole = |s: &usize| self.calls[*s].is_some() && self.inputs(*s).iter().all(|&(i, off)| i != b || off == 0);
        if !w.iter().all(whole) || !r.iter().all(read_whole) {
            return false;
        }
        let ops: Vec<Op> = w.iter().map(|&s| op(self.calls[s].as_ref().unwrap().name).unwrap()).collect();
        if ops.contains(&Op::Reduce) {
            return false;
        }
        let written: usize = w.iter().map(|&s| self.calls[s].as_ref().unwrap().consts[0] as usize).sum();
        // one step giving every element, or copies that between them give every element
        if !(w.len() == 1 || ops.iter().all(|&o| o == Op::Copy)) || written != size {
            return false;
        }
        let moves = ops.iter().all(|&o| matches!(o, Op::Copy | Op::Permute | Op::Unpack));
        if r.len() > if moves { MAX_MOVE_READERS } else { 1 } {
            return false;
        }
        let (first, last_reader) = (w[0], *r.iter().max().unwrap());
        if r.iter().any(|&s| s < *w.iter().max().unwrap()) {
            return false;
        }
        // what the writers read must not change between here and the last reader
        let stable = w.iter().all(|&s| {
            self.inputs(s).iter().all(|&(i, _)| self.writers[i].iter().all(|&x| x < first || x > last_reader))
        });
        stable && r.iter().all(|&s| {
            let (mut ops, mut ext) = (0, vec![]);
            self.cost(s, b, &mut ops, &mut ext);
            ops <= MAX_OPS && ext.len() <= MAX_EXT
        })
    }
}

/// Source being built for one root step.
struct Source<'p, 'a> {
    plan: &'p Plan<'a>,
    ext: Vec<(usize, u64)>,
    functions: Vec<(usize, String)>,
}

impl Source<'_, '_> {
    /// The expression reading element `at` of `(b, off)`.
    fn read(&mut self, b: usize, off: u64, at: &str) -> String {
        if self.plan.inlined[b] {
            self.function(b);
            format!("f{b}({at}, @ARGS@)")
        } else {
            let k = self.ext.iter().position(|&e| e == (b, off)).unwrap_or_else(|| {
                self.ext.push((b, off));
                self.ext.len() - 1
            });
            format!("b{k}[{at}]")
        }
    }

    /// Statements that set `v`, the value `step` gives element `j` of its output. For a copy,
    /// `src` is the source index.
    fn body(&mut self, step: usize) -> String {
        let c = self.plan.calls[step].as_ref().expect("joinable");
        let (k, bufs) = (c.consts, c.bufs);
        let h = |e: String| format!("__half2float({e})");
        match op(c.name).expect("joinable") {
            Op::Binary => {
                let [d1, d2, d3] = [k[1], k[2], k[3]];
                let a = self.read(bufs[0].0, bufs[0].1, "ia");
                let b = self.read(bufs[1].0, bufs[1].1, "ib");
                let r = match k[12] {
                    0 => "va + vb",
                    1 => "va - vb",
                    2 => "va * vb",
                    3 => "va / vb",
                    4 => "powf(va, vb)",
                    5 => "fmaxf(va, vb)",
                    _ => "fminf(va, vb)",
                };
                format!(
                    "    int i3 = j % {d3}, t = j / {d3}, i2 = t % {d2};\n    t /= {d2};\n    int i1 = t % {d1}, i0 = t / {d1};\n    \
                     long long ia = (long long)i0 * {} + (long long)i1 * {} + (long long)i2 * {} + (long long)i3 * {};\n    \
                     long long ib = (long long)i0 * {} + (long long)i1 * {} + (long long)i2 * {} + (long long)i3 * {};\n    \
                     float va = {}, vb = {};\n    __half v = __float2half({r});\n",
                    k[4], k[5], k[6], k[7], k[8], k[9], k[10], k[11], h(a), h(b)
                )
            }
            Op::Act => {
                let x = h(self.read(bufs[0].0, bufs[0].1, "j"));
                format!("    __half v = __float2half(cnn_act_f({x}, {}));\n", k[1])
            }
            Op::Scale => {
                let x = h(self.read(bufs[0].0, bufs[0].1, "j"));
                format!("    __half v = __float2half({x} * __uint_as_float({}u) + __uint_as_float({}u));\n", k[1], k[2])
            }
            Op::Permute => {
                let x = self.read(bufs[0].0, bufs[0].1, "at");
                let mut s = String::from("    int t = j;\n");
                for (axis, d) in [(5, k[5]), (4, k[4]), (3, k[3]), (2, k[2])] {
                    s += &format!("    int i{axis} = t % {d}; t /= {d};\n");
                }
                s += &format!("    int i1 = t % {0}, i0 = t / {0};\n", k[1]);
                s += &format!(
                    "    long long at = (long long)i0 * {} + (long long)i1 * {} + (long long)i2 * {} + (long long)i3 * {} + (long long)i4 * {} + (long long)i5 * {};\n",
                    k[6], k[7], k[8], k[9], k[10], k[11]
                );
                s + &format!("    __half v = {x};\n")
            }
            Op::Unpack => {
                let [ch, hh, w, pad, wp, img, cs] = [k[1], k[2], k[3], k[4], k[5], k[6], k[7]];
                let x = self.read(bufs[0].0, bufs[0].1, "at");
                format!(
                    "    int xx = j % {w}, t = j / {w}, yy = t % {hh};\n    t /= {hh};\n    int c = t % {ch}, bb = t / {ch};\n    \
                     long long at = (long long)bb * {img} + ((long long)(yy + {pad}) * {wp} + xx + {pad}) * {cs} + c;\n    __half v = {x};\n"
                )
            }
            Op::Copy => {
                let x = self.read(bufs[0].0, bufs[0].1, "src");
                format!("    __half v = {x};\n")
            }
            Op::Reduce => {
                // [rows, len, kind]: kind 0 sum, 1 max, 2 mean, 3 square root of the sum of
                // squares, accumulated in f32 in index order as `cnn_reduce_last` does
                let (len, kind) = (k[1], k[2]);
                let at = format!("(long long)j * {len} + e");
                let x = h(self.read(bufs[0].0, bufs[0].1, &at));
                let start = if kind == 1 { "-(1.0f / 0.0f)" } else { "0.0f" };
                let step = match kind {
                    1 => "acc = x > acc ? x : acc;",
                    3 => "acc = acc + x * x;",
                    _ => "acc = acc + x;",
                };
                let end = match kind {
                    2 => format!("    acc /= {len};\n"),
                    3 => "    acc = sqrtf(acc);\n".to_string(),
                    _ => String::new(),
                };
                format!("    float acc = {start};\n    for (int e = 0; e < {len}; e++) {{\n        float x = {x};\n        {step}\n    }}\n{end}    __half v = __float2half(acc);\n")
            }
        }
    }

    /// Define `f{b}`, element `j` of the inlined buffer `b`.
    fn function(&mut self, b: usize) {
        if self.functions.iter().any(|f| f.0 == b) {
            return;
        }
        let writers = self.plan.writers[b].clone();
        let mut text = format!("__device__ __forceinline__ __half f{b}(long long jl, @PARAMS@) {{\n    int j = (int)jl;\n");
        if op(self.plan.calls[writers[0]].as_ref().unwrap().name) == Some(Op::Copy) {
            for (n, &w) in writers.iter().enumerate() {
                let k = self.plan.calls[w].as_ref().unwrap().consts;
                let [len, inner, sax, soff, dax, doff] = [k[1], k[2], k[3], k[4], k[5], k[6]];
                let body = self.body(w);
                let at = format!(
                    "    int k = j % {inner}, s = j / {inner}, o = s / {dax}, a = s % {dax} - {doff};\n    \
                     long long src = ((long long)o * {sax} + {soff} + a) * {inner} + k;\n"
                );
                // the copies cover the buffer: the last needs no test
                if n + 1 < writers.len() {
                    text += &format!("    {{\n{at}    if (a >= 0 && a < {len}) {{\n{body}    return v;\n    }}\n    }}\n");
                } else {
                    text += &format!("{at}{body}    return v;\n");
                }
            }
        } else {
            let body = self.body(writers[0]);
            text += &format!("{body}    return v;\n");
        }
        text += "}\n";
        // pushed after the functions it calls, which `body` defined on the way
        self.functions.push((b, text));
    }
}

fn join(plan: &Plan, root: usize, prelude: &str) -> Joined {
    let c = plan.calls[root].as_ref().expect("joinable");
    let mut s = Source { plan, ext: vec![], functions: vec![] };
    let n = c.consts[0] as usize;
    let main = if op(c.name) == Some(Op::Copy) {
        let k = c.consts;
        let [len, inner, sax, soff, dax, doff] = [k[1], k[2], k[3], k[4], k[5], k[6]];
        let body = s.body(root);
        format!(
            "    int j = i;\n    int k = j % {inner}, t = j / {inner}, a = t % {len}, o = t / {len};\n    \
             long long src = ((long long)o * {sax} + {soff} + a) * {inner} + k;\n{body}    \
             y[((long long)o * {dax} + {doff} + a) * {inner} + k] = v;\n"
        )
    } else {
        let body = s.body(root);
        format!("    int j = i;\n{body}    y[i] = v;\n")
    };
    let params: Vec<String> = (0..s.ext.len()).map(|i| format!("const __half* b{i}")).collect();
    let args: Vec<String> = (0..s.ext.len()).map(|i| format!("b{i}")).collect();
    let (params, args) = (params.join(", "), args.join(", "));
    let mut source = String::from(prelude);
    for (_, f) in &s.functions {
        source += &f.replace("@PARAMS@", &params).replace("@ARGS@", &args);
    }
    source += &format!(
        "extern \"C\" __global__ void {ENTRY}({params}, __half* y) {{\n    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i >= {n}) return;\n{}}}\n",
        main.replace("@ARGS@", &args)
    );
    let mut bufs = s.ext;
    bufs.push(c.bufs[c.bufs.len() - 1]);
    Joined { source, entry: ENTRY, bufs, n }
}

/// What to do with each step. `calls`: the joinable ones (`None` otherwise); `touch`: what
/// every step reads and writes; `sizes`: elements per buffer; `keep`: buffers that must
/// exist (weights, inputs, outputs).
pub(super) fn plan(calls: &[Option<Call>], touch: &[Touch], sizes: &[usize], keep: &[bool], prelude: &str) -> Vec<Action> {
    let all = || (0..calls.len()).map(|_| Action::Keep).collect();
    // a step of unknown effect could read anything
    if touch.iter().any(Option::is_none) {
        return all();
    }
    // `OJAS_FUSE_SUM`: 0 leaves the sums out; a number joins only that many of them
    let mut sums_left = std::env::var("OJAS_FUSE_SUM").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
    let calls: Vec<Option<Call>> = calls
        .iter()
        .map(|c| {
            c.as_ref()
                .filter(|c| well_formed(c).is_some())
                .filter(|c| {
                    op(c.name) != Some(Op::Reduce) || (sums_left > 0 && { sums_left -= 1; true })
                })
                .map(|c| Call { name: c.name, bufs: c.bufs, consts: c.consts })
        })
        .collect();
    let mut p = Plan { calls: &calls, writers: vec![vec![]; sizes.len()], readers: vec![vec![]; sizes.len()], inlined: vec![false; sizes.len()] };
    for (s, t) in touch.iter().enumerate() {
        for &(b, write) in t.as_ref().unwrap() {
            let list = if write { &mut p.writers[b] } else { &mut p.readers[b] };
            if list.last() != Some(&s) {
                list.push(s);
            }
        }
    }
    // in the order the buffers are completed, so that a reader's inputs are settled first
    let mut order: Vec<usize> = (0..sizes.len()).filter(|&b| !keep[b] && !p.writers[b].is_empty()).collect();
    order.sort_by_key(|&b| p.writers[b].iter().max().copied());
    for b in order {
        if p.may_inline(b, sizes[b]) {
            p.inlined[b] = true;
        }
    }
    (0..calls.len())
        .map(|s| match &calls[s] {
            Some(c) if p.inlined[c.bufs[c.bufs.len() - 1].0] => Action::Drop,
            Some(c) if c.bufs[..c.bufs.len() - 1].iter().any(|&(b, _)| p.inlined[b]) => Action::Replace(join(&p, s, prelude)),
            _ => Action::Keep,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(calls: &[(&'static str, Vec<(usize, u64)>, Vec<u32>)]) -> Vec<Touch> {
        calls.iter().map(|c| Some(c.1.iter().enumerate().map(|(i, b)| (b.0, i + 1 == c.1.len())).collect())).collect()
    }

    /// cut 0 in two, activate and scale the parts, concatenate, multiply by 6, permute.
    /// Buffer 9 is the output.
    fn chain() -> Vec<(&'static str, Vec<(usize, u64)>, Vec<u32>)> {
        let b = |v: &[usize]| v.iter().map(|&i| (i, 0)).collect::<Vec<_>>();
        vec![
            ("cnn_axis_copy_f16", b(&[0, 1]), vec![8, 2, 1, 4, 0, 2, 0]),
            ("cnn_axis_copy_f16", b(&[0, 2]), vec![8, 2, 1, 4, 2, 2, 0]),
            ("cnn_act_f16", b(&[1, 3]), vec![8, 1]),
            ("cnn_scale_shift_f16", b(&[2, 4]), vec![8, 2.0f32.to_bits(), 1.0f32.to_bits()]),
            ("cnn_axis_copy_f16", b(&[3, 5]), vec![8, 2, 1, 2, 0, 4, 0]),
            ("cnn_axis_copy_f16", b(&[4, 5]), vec![8, 2, 1, 2, 0, 4, 2]),
            ("cnn_binary_bcast_f16", b(&[5, 6, 7]), vec![16, 1, 4, 4, 0, 16, 4, 1, 0, 0, 0, 1, 2]),
            ("cnn_permute_f16", b(&[7, 9]), vec![16, 1, 1, 1, 4, 4, 0, 0, 0, 0, 1, 4]),
        ]
    }

    #[test]
    fn a_chain_becomes_one_kernel() {
        let steps = chain();
        let calls: Vec<Option<Call>> = steps.iter().map(|s| Some(Call { name: s.0, bufs: &s.1, consts: &s.2 })).collect();
        let sizes = [16, 8, 8, 8, 8, 16, 4, 16, 0, 16];
        let mut keep = [false; 10];
        (keep[0], keep[6], keep[9]) = (true, true, true);
        #[cfg(feature = "cuda")]
        let prelude = ojas_cuda::kernels::cnn::generated_prelude();
        #[cfg(not(feature = "cuda"))]
        let prelude = String::new();
        let actions = plan(&calls, &touch(&steps), &sizes, &keep, &prelude);
        let joined: Vec<&Joined> = actions.iter().filter_map(|a| if let Action::Replace(j) = a { Some(j) } else { None }).collect();
        assert_eq!(actions.iter().filter(|a| matches!(a, Action::Drop)).count(), 7);
        assert_eq!(joined.len(), 1);
        let j = joined[0];
        assert_eq!(j.n, 16);
        let mut ext: Vec<usize> = j.bufs.iter().map(|b| b.0).collect();
        assert_eq!(ext.pop(), Some(9));
        ext.sort();
        assert_eq!(ext, [0, 6]);
        assert!(!j.source.contains('@'), "{}", j.source);
        // for compiling offline
        if let Ok(path) = std::env::var("OJAS_FUSE_DUMP") {
            std::fs::write(path, &j.source).unwrap();
        }
    }

    /// activate the two halves of 0 and multiply them, then sum the 4 values of each row.
    #[test]
    fn a_sum_takes_in_the_chain_that_feeds_it() {
        let b = |v: &[usize]| v.iter().map(|&i| (i, 0)).collect::<Vec<_>>();
        let steps: Vec<(&'static str, Vec<(usize, u64)>, Vec<u32>)> = vec![
            ("cnn_act_f16", b(&[0, 1]), vec![8, 1]),
            ("cnn_binary_bcast_f16", b(&[1, 0, 2]), vec![8, 1, 1, 1, 8, 8, 8, 1, 8, 8, 8, 1, 2]),
            ("cnn_reduce_last_f16", b(&[2, 3]), vec![2, 4, 0]),
            ("cnn_act_f16", b(&[3, 4]), vec![2, 1]),
        ];
        let calls: Vec<Option<Call>> = steps.iter().map(|s| Some(Call { name: s.0, bufs: &s.1, consts: &s.2 })).collect();
        let sizes = [8, 8, 8, 2, 2];
        let mut keep = [false; 5];
        (keep[0], keep[4]) = (true, true);
        #[cfg(feature = "cuda")]
        let prelude = ojas_cuda::kernels::cnn::generated_prelude();
        #[cfg(not(feature = "cuda"))]
        let prelude = String::new();
        let actions = plan(&calls, &touch(&steps), &sizes, &keep, &prelude);
        // the activation and the product go into the sum; the sum is computed, and read as it is
        assert!(matches!(actions[0], Action::Drop) && matches!(actions[1], Action::Drop));
        let Action::Replace(j) = &actions[2] else { panic!("the sum is a joined kernel") };
        assert_eq!(j.n, 2);
        assert!(j.source.contains("for (int e = 0; e < 4; e++)"), "{}", j.source);
        assert!(!j.source.contains('@'), "{}", j.source);
        assert!(matches!(actions[3], Action::Keep));
        if let Ok(path) = std::env::var("OJAS_FUSE_DUMP_SUM") {
            std::fs::write(path, &j.source).unwrap();
        }
    }

    #[test]
    fn a_buffer_others_need_stays() {
        let steps = chain();
        let calls: Vec<Option<Call>> = steps.iter().map(|s| Some(Call { name: s.0, bufs: &s.1, consts: &s.2 })).collect();
        let sizes = [16, 8, 8, 8, 8, 16, 4, 16, 0, 16];
        let mut keep = [false; 10];
        (keep[0], keep[5], keep[6], keep[9]) = (true, true, true, true);
        let actions = plan(&calls, &touch(&steps), &sizes, &keep, "");
        // the concat's two copies write the kept buffer and take in what fed them
        assert!(matches!(actions[4], Action::Replace(_)) && matches!(actions[5], Action::Replace(_)));
        assert!(matches!(actions[7], Action::Replace(_)) && matches!(actions[6], Action::Drop));
        // a step of unknown effect stops all joining
        let mut t = touch(&steps);
        t[3] = None;
        assert!(plan(&calls, &t, &sizes, &keep, "").iter().all(|a| matches!(a, Action::Keep)));
    }
}
