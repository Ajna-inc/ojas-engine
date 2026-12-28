# Release and comparison tools

| tool | what it does |
|---|---|
| `kernel_pack.sh` | compiles the CUDA kernels of this checkout into a kernel pack, machine code per GPU architecture, so a run needs no compiler |
| `package.sh` | packs a built `ojas` into a release archive |
| `compare_logits.py` | compares two files of full-vocabulary logits; thresholds are explicit and never inferred from results (default: argmax agrees on every row, RMSE <= 0.05, cosine >= 0.999) |
| `run_local_matrix.py` | runs explicit, sequential reference comparisons and retains failures as evidence |
| `run_mtp_matrix.py` | runs explicit multi-token-prediction and plain fixtures, retains failed gates and requires the draft to engage |
| `run_serving_bench.py` | sequential serving benchmarks with repeated samples and token-agreement gates |
| `run_flash_*.py`, `summarize_flash_trace.py`, `flash_traffic_roof.py` | the Flash benchmarks and trace summaries |
| `onnx_reference.py`, `gpu_baseline.py`, `cudnn_conv_layers.py`, `torch_kernel_golden.py` | golden outputs and baseline timings for the vision and convolution paths |
| `dynamic_batch.py`, `strip_onnx_nms.py`, `export_fixed_text_ocr.py` | ONNX preparation for the detectors and the OCR model |

Keep thresholds recorded and fixed before a run: a failure must remain a failure, and limits are not relaxed to obtain a pass.
Record the model SHA-256, the reference's version, hardware, Rust version, prompt text and ids, precision, the relevant
environment variables and the commands with each result.

For strict model-dependent integration tests, set `OJAS_REQUIRE_MODEL_TESTS=1` and `OJAS_TEST_GGUF` to a compatible fixture.
Missing configured models and missing baselines fail.
