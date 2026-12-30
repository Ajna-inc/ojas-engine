# Third-party notices

Some numerical tables and kernel arithmetic in this repository were checked against, or derive
from, permissively licensed reference projects. The licence texts those projects require to be
kept are retained here:

- `ggml-LICENSE`: the codebooks of the IQ quantisation formats in
  `crates/ojas-formats/src/iq_tables.rs` and conventions of the block quantisation formats.
- `pytorch-LICENSE`: the per-element arithmetic of the `cnn` kernel family in
  `crates/ojas-cuda/src/kernels/cnn.rs`.

No third-party source code is bundled or linked at runtime. Bit-exact agreement of the `cnn`
kernels is checked on a CUDA machine against an independently installed copy of the reference:

```sh
python scripts/release/torch_kernel_golden.py --out target/torch_golden
cargo test -p ojas-cuda --test conformance -- --ignored cnn_matches_torch_bitwise
```
