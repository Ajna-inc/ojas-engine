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

## tinyasr

`third_party/tinyasr` is the `tinyasr` speech-recognition library (zero-dependency Rust, Apache License 2.0) by Telegram's developers,
taken from https://github.com/dkaraush/tinyasr at commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84` (29 December 2026; see `UPSTREAM`).
Its licence is kept as `third_party/tinyasr/LICENSE` and in `tinyasr-LICENSE.txt`. The only changes are in `Cargo.toml`
(the `[profile.release]` table is removed, since a workspace member cannot set one, and the README is left out); it is used through `ojas transcribe model.tzf.gz clip.wav --lang xx`.
The published `.tzf.gz` packs are read as they are. They were trained mainly on YODAS v3 (CC BY 3.0), and the voice-activity model that
goes with them is Silero VAD (MIT).
