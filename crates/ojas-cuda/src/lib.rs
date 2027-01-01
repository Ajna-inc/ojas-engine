//! ojas-cuda — CUDA Device backend.
//!
//! Kernel entry names are Metal-canonical (aligned / renamed / CUDA-only /
//! retired / Metal-only gaps).
//! The crate compiles on every host via cudarc dynamic-loading; GPU execution
//! requires an NVIDIA driver at runtime and is exercised only by the
//! `#[ignore]`d conformance tests. `OJAS_CUDA_DRIVER=own` (Linux) runs the same
//! [`CudaGpu`] on Ojas's own driver instead of libcuda.

mod adapt;
pub mod bert;
pub mod clip;
pub mod control;
pub mod conv;
pub mod deepseek41;
pub mod decision;
pub mod dense;
pub mod dense_k;
mod embed_dec;
pub mod device;
pub mod dit;
mod dit_weights;
pub mod expert_cache;
pub mod expert_stream;
pub mod chroma;
pub mod experts;
pub mod flux1;
pub mod moss;
pub mod flux2;
pub mod inkling2;
pub mod ltx;
pub mod minimax;
pub mod minimax_video;
pub mod minimax_video_enc;
pub mod minimax_video_sol;
mod kernel_cache;
pub mod kv_store;
pub mod kernels;
pub mod krea2;
pub mod lora;
mod mmdit;
pub mod nvdec;
mod nvrtc_cubin;
pub mod kernel_pack;
/// NVRTC alone, to a binary for one architecture: for inspecting kernels without a GPU.
pub use nvrtc_cubin::cubin as compile_cubin;
#[cfg(target_os = "linux")]
pub mod own;
pub mod nv4;
pub(crate) mod paged;
pub mod pq;
pub mod auraflow;
pub mod kandinsky5;
pub mod cosmos2;
pub mod hydit;
pub mod omnigen2;
pub mod hidream;
pub mod pixart;
pub mod qwen35;
pub mod qwen4;
pub mod qwen4_run;
pub mod qwen_image;
pub mod qwen_image_v1;
pub mod sd3;
pub mod read_ahead;
pub mod spec;
pub mod speech;
pub mod stable_diffusion;
pub mod mimi;
pub mod miocodec;
mod miocodec_kernels;
mod mimi_kernels;
pub mod snac;
mod snac_kernels;
pub mod tinyasr;
pub mod tts;
pub mod tts_llm;
mod tts_llm_kernels;
mod tts_mio_kernels;
mod tts_kernels;
pub mod model_pack;
pub mod unet;
pub mod vae;
pub mod esrgan;
pub mod textenc;
pub mod textset;
pub mod wan;
pub mod zimage;

pub use bert::CudaBert;
pub use decision::CudaDecision;
pub use dense::CudaDense;
pub use dense_k::{CudaDenseK, MoeOpts};
pub use embed_dec::CudaDecEmbed;
pub use device::{CuBuf, CuEnc, CuPipeline, CudaGpu, DeviceProps, GpuEvent, KernelProfile, PinnedBuf, Recorded, StagingBuf};
pub use expert_cache::{ExpertCache, GatherStats};
pub use inkling2::{CudaInkling, SparseOptions};
pub use kv_store::{KvOptions, KvSpill, KvType};
pub use deepseek41::model::CudaDs41Model;
pub use qwen4_run::{CudaQwen4, ExpertCacheOpts, Qwen4Opts, Qwen4Run, Residency};
pub use qwen35::{CudaSsm, CudaSsmOpts, MOST_SLOTS, CudaVit, GemmMode, VitAttn};
pub use speech::{CudaSpeechEncoder, CudaWhisper};
