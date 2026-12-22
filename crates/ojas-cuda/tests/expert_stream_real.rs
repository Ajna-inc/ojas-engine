//! Streaming reads of a real repacked slice: every blob read through the O_DIRECT pool must equal
//! the buffered read and pass its CRC. Set `OJAS_REAL_OJEX` to an OJEX file made by `expert_repack`.
use ojas_cuda::expert_stream::blob::OjexFile;
use ojas_cuda::expert_stream::io::{Class, DirectFile, IoPool, PoolConfig};
use std::path::Path;
use std::sync::Arc;

#[test]
fn real_slice_reads_byte_exact_through_the_pool() {
    let Some(p) = std::env::var_os("OJAS_REAL_OJEX") else { eprintln!("skipped: set OJAS_REAL_OJEX"); return; };
    let p = Path::new(&p);
    let f = OjexFile::open(p).unwrap();
    let pool = IoPool::new(Arc::new(DirectFile::open(p).unwrap()), PoolConfig::for_device(ojas_cuda::expert_stream::io::detect_device(p)), false);
    println!("direct = {}, device = {:?}", pool.file().is_direct(), ojas_cuda::expert_stream::io::detect_device(p));
    let mut n = 0;
    for l in 0..f.header.layers.len() {
        let len = f.header.layer_blob_len(l) as usize;
        let tickets: Vec<_> = (0..f.header.n_experts as usize).map(|e| (e, pool.submit(f.header.entry(l, e).offset, len, Class::Demand).unwrap())).collect();
        let mut want = vec![0u8; len];
        for (e, t) in tickets {
            let got = t.wait().unwrap();
            f.read_blob(l, e, &mut want).unwrap();
            assert_eq!(got.as_slice(), &want[..], "layer {l} expert {e}");
            f.check_blob(l, e, got.as_slice()).unwrap();
            n += 1;
        }
    }
    println!("{n} blobs byte-exact through the pool ({} bytes)", pool.bytes());
    assert_eq!(n, f.header.entries.len());
}
