//! List tensors whose name contains a substring: `list_tensors MODEL.gguf SUBSTR`.
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = ojas_formats::gguf::Gguf::open(&a[0])?;
    let mut v: Vec<_> = g.tensors.iter().filter(|(n, _)| n.contains(a[1].as_str())).collect();
    v.sort_by(|x, y| x.0.cmp(y.0));
    for (n, t) in v { println!("{n} type={} dims={:?}", t.ggml_type, t.dims); }
    Ok(())
}
