//! What the GPU executor and pipeline need from a backend: buffers, byte
//! copies, the kernel dispatch seam (`KernelRuntime`) and a convolution plan.
//! Implemented by ojas-cuda (`CudaGpu`, NVIDIA) and ojas-vulkan (`VkGpu`, any
//! Vulkan 1.3 driver); everything above this trait is backend-neutral.

use anyhow::Result;
use ojas_core::conv::{ConvGeom, Storage};
use ojas_core::overlap::Span;
use ojas_core::KernelRuntime;

/// A planned convolution (weights packed for the backend's kernels).
pub trait GpuConv<G: GpuDev>: Send {
    /// Kernel variants the plan can run; executors autotune among them.
    type Variant: Copy + std::fmt::Debug + PartialEq + Send;
    fn geom(&self) -> &ConvGeom;
    fn variants(&self) -> Vec<Self::Variant>;
    fn variant(&self) -> Self::Variant;
    fn set_variant(&mut self, v: Self::Variant);
    /// Enqueue for `n` images; `x` / `y` = (buffer, byte offset of the first channel).
    fn dispatch_at(&self, g: &G, enc: &G::Enc, x: (&G::Buf, u64), y: (&G::Buf, u64), n: usize) -> Result<()>;
    fn device_bytes(&self) -> usize;
    /// The variant a dispatch at these byte offsets really runs when `v` is selected (tuning
    /// skips those that only stand in for another).
    fn runs_as(&self, v: Self::Variant, _x_off: u64, _y_off: u64) -> Self::Variant {
        v
    }
    /// Which of two variants that time about the same to take: the lower rank, and of equal
    /// ranks the first in `variants`.
    fn rank(_v: Self::Variant) -> u32 {
        0
    }
    /// The plan's own buffers, which a dispatch only reads (for [`GpuDev::declare`]; a plan
    /// that names none of them is never run beside other launches).
    fn tables(&self) -> Vec<&G::Buf> {
        Vec::new()
    }

    /// Use a kernel with this conv's geometry compiled in for its current variant, or the
    /// generic one again. False where the backend has no such kernels.
    fn specialize(&mut self, _g: &G, _on: bool) -> Result<bool> {
        Ok(false)
    }

    /// Run this conv on int8 values, its input quantised by `input_scale` (`q = round(x / scale)`).
    /// False where the backend or the conv cannot.
    fn enable_q8(&mut self, _g: &G, _w: &[f32], _bias: Option<&[f32]>, _input_scale: f32) -> Result<bool> {
        Ok(false)
    }
    /// The int8 copy of the input image (a shadow of its buffer); `quantise`: this conv fills it
    /// from the f16 input before each run, else a conv that feeds this one has.
    fn q8_input(&mut self, _shadow: std::sync::Arc<G::Buf>, _quantise: bool, _at: u64) {}
    /// Also write the output as int8 (`round(v / scale)`) into `shadow`, which has the output buffer's layout.
    fn q8_output(&mut self, _shadow: std::sync::Arc<G::Buf>, _scale: f32, _at: u64) {}
    /// Do not write the f16 output (every reader of it is an int8 conv fed by `q8_output`).
    fn q8_skip_f16(&mut self) {}
    fn q8_on(&self) -> bool {
        false
    }
}

pub trait GpuDev: KernelRuntime + Sized + Send + 'static {
    type Conv: GpuConv<Self>;
    /// A kernel generated at run time (`()` where the backend cannot).
    type Kernel: Send;
    /// What generated kernel source starts with; `None`: this backend generates none.
    fn generated_prelude() -> Option<String> {
        None
    }
    fn generate(&self, _source: &str, _entry: &str) -> Result<Self::Kernel> {
        anyhow::bail!("{} generates no kernels", Self::BACKEND)
    }
    /// Launch `k` over `grid` blocks of 256 threads.
    fn launch_generated(&self, _k: &Self::Kernel, _bufs: &[(&Self::Buf, u64)], _grid: [u32; 3]) -> Result<()> {
        anyhow::bail!("{} generates no kernels", Self::BACKEND)
    }
    /// "cuda" / "vulkan" (messages, logs)
    const BACKEND: &'static str;
    /// Conv epilogue code 13 (a per-channel floor after the bias, read from
    /// the bias buffer's second half) is available.
    const CONV_FLOOR: bool = false;
    /// [`Self::gpu_seconds`] works.
    const GPU_TIMED: bool = false;
    /// Enqueue `f` `lead` times and then `timed` times in one submission, wait, and return
    /// the seconds of GPU time the latter took, by the GPU's own timestamps.
    fn gpu_seconds(&self, _lead: usize, _timed: usize, _f: &mut dyn FnMut(&Self::Enc) -> Result<()>) -> Result<f64> {
        anyhow::bail!("{} has no GPU timestamps", Self::BACKEND)
    }
    fn open(ordinal: usize) -> Result<Self>;
    /// Plan a conv reading `input` and writing `output` storage; `act`: 0 none,
    /// 1 SiLU, 2 sigmoid, 3 ReLU (fused with the bias).
    fn conv_plan(&self, geom: ConvGeom, w: &[f32], bias: Option<&[f32]>, act: u32, input: Storage, output: Storage) -> Result<Self::Conv>;
    /// `len` zero bytes that conv plans share (the int8 copy of an image); `None`: no int8 convs here.
    fn shadow(&self, _len: usize) -> Result<Option<std::sync::Arc<Self::Buf>>> {
        Ok(None)
    }
    fn alloc_bytes(&self, len: usize) -> Result<Self::Buf>;
    fn upload_bytes(&self, data: &[u8]) -> Result<Self::Buf>;
    fn write_bytes(&self, b: &mut Self::Buf, off: usize, data: &[u8]) -> Result<()>;
    fn read_bytes(&self, b: &Self::Buf, off: usize, out: &mut [u8]) -> Result<()>;
    fn buf_len(b: &Self::Buf) -> usize;
    /// The address kernels see (frame descriptors carry it).
    fn device_ptr(&self, b: &Self::Buf) -> u64;
    /// A forward pass recorded for replay (CUDA Graphs; `()` where there are none).
    type Graph: Send;
    /// Record what `f` enqueues into a graph; None: this backend has no graphs
    /// (the caller then just runs `f` each time).
    fn capture(&self, f: &mut dyn FnMut(&Self::Enc) -> Result<()>) -> Result<Option<Self::Graph>>;
    /// Run a recorded graph and wait for it.
    fn replay(&self, g: &Self::Graph) -> Result<()>;
    /// Whether recordings want to be told what each launch reads and writes.
    fn declares(&self) -> bool {
        false
    }
    /// While recording: what the launches enqueued from now on read and write, until the next
    /// call; `None`: not known. See `ojas_core::overlap`.
    fn declare(&self, _spans: Option<&[Span<'_, Self::Buf>]>) -> Result<()> {
        Ok(())
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use ojas_cuda::conv::{ConvPlan, ConvVariant};
    use ojas_cuda::{CuBuf, CudaGpu};

    impl GpuConv<CudaGpu> for ConvPlan {
        type Variant = ConvVariant;
        fn geom(&self) -> &ConvGeom {
            &self.geom
        }
        fn variants(&self) -> Vec<ConvVariant> {
            ConvPlan::variants(self)
        }
        fn variant(&self) -> ConvVariant {
            self.variant
        }
        fn set_variant(&mut self, v: ConvVariant) {
            self.variant = v;
        }
        fn dispatch_at(&self, g: &CudaGpu, enc: &<CudaGpu as ojas_core::Device>::Enc, x: (&CuBuf, u64), y: (&CuBuf, u64), n: usize) -> Result<()> {
            ConvPlan::dispatch_at(self, g, enc, x, y, n)
        }
        fn device_bytes(&self) -> usize {
            ConvPlan::device_bytes(self)
        }
        fn runs_as(&self, v: ConvVariant, x_off: u64, y_off: u64) -> ConvVariant {
            ConvPlan::runs_as(self, v, x_off, y_off)
        }
        // one launch before two, and among the GEMMs the small tile first
        fn rank(v: ConvVariant) -> u32 {
            let tile = |bn: u16| match bn {
                32 => 0,
                64 => 1,
                _ => 2,
            };
            match v {
                ConvVariant::GemmFused(bn) => tile(bn),
                ConvVariant::DirectFused => 3,
                ConvVariant::Gemm(bn) => 4 + tile(bn),
                ConvVariant::DirectSplit => 7,
                ConvVariant::Small { n, fused: true, .. } => tile(n),
                ConvVariant::Small { n, .. } => 4 + tile(n),
                ConvVariant::Deep { fused: true, .. } | ConvVariant::Narrow { fused: true, .. } => tile(32),
                ConvVariant::Deep { .. } | ConvVariant::Narrow { .. } => 4 + tile(32),
                ConvVariant::Tn { fused: true } => tile(128),
                ConvVariant::Tn { .. } => 4 + tile(128),
            }
        }
        fn tables(&self) -> Vec<&CuBuf> {
            ConvPlan::tables(self)
        }

        fn specialize(&mut self, g: &CudaGpu, on: bool) -> Result<bool> {
            ConvPlan::specialize(self, g, on)?;
            Ok(on)
        }
        fn enable_q8(&mut self, g: &CudaGpu, w: &[f32], bias: Option<&[f32]>, input_scale: f32) -> Result<bool> {
            ConvPlan::enable_q8(self, g, w, bias, input_scale)
        }
        fn q8_input(&mut self, shadow: std::sync::Arc<CuBuf>, quantise: bool, at: u64) {
            ConvPlan::q8_input(self, shadow, quantise, at)
        }
        fn q8_output(&mut self, shadow: std::sync::Arc<CuBuf>, scale: f32, at: u64) {
            ConvPlan::q8_output(self, shadow, scale, at)
        }
        fn q8_skip_f16(&mut self) {
            ConvPlan::q8_skip_f16(self)
        }
        fn q8_on(&self) -> bool {
            ConvPlan::q8_on(self)
        }
    }

    impl GpuDev for CudaGpu {
        type Conv = ConvPlan;
        type Kernel = ojas_cuda::CuPipeline;
        fn generated_prelude() -> Option<String> {
            Some(ojas_cuda::kernels::cnn::generated_prelude())
        }
        fn generate(&self, source: &str, entry: &str) -> Result<ojas_cuda::CuPipeline> {
            CudaGpu::generated_pipeline(self, source, entry)
        }
        fn launch_generated(&self, k: &ojas_cuda::CuPipeline, bufs: &[(&CuBuf, u64)], grid: [u32; 3]) -> Result<()> {
            CudaGpu::dispatch_pipeline(self, k, bufs, &[], grid, [256, 1, 1], 0)
        }
        const BACKEND: &'static str = "cuda";
        const CONV_FLOOR: bool = true;
        const GPU_TIMED: bool = true;
        fn gpu_seconds(&self, lead: usize, timed: usize, f: &mut dyn FnMut(&<CudaGpu as ojas_core::Device>::Enc) -> Result<()>) -> Result<f64> {
            // nothing left over from before shares the submission
            self.submit(self.begin())?;
            let (mut start, mut end) = (self.new_event()?, self.new_event()?);
            let enc = self.begin();
            for _ in 0..lead {
                f(&enc)?;
            }
            self.record(&mut start)?;
            for _ in 0..timed {
                f(&enc)?;
            }
            self.record(&mut end)?;
            self.submit(enc)?;
            Ok(self.elapsed_ms(&start, &end)? * 1e-3)
        }
        fn open(ordinal: usize) -> Result<Self> {
            CudaGpu::new(ordinal)
        }
        fn conv_plan(&self, geom: ConvGeom, w: &[f32], bias: Option<&[f32]>, act: u32, input: Storage, output: Storage) -> Result<ConvPlan> {
            ConvPlan::with_storage(self, geom, w, bias, act, input, output)
        }
        fn shadow(&self, len: usize) -> Result<Option<std::sync::Arc<CuBuf>>> {
            Ok(Some(std::sync::Arc::new(CudaGpu::upload_bytes(self, &vec![0u8; len])?)))
        }
        fn alloc_bytes(&self, len: usize) -> Result<CuBuf> {
            CudaGpu::alloc_bytes(self, len)
        }
        fn upload_bytes(&self, data: &[u8]) -> Result<CuBuf> {
            CudaGpu::upload_bytes(self, data)
        }
        fn write_bytes(&self, b: &mut CuBuf, off: usize, data: &[u8]) -> Result<()> {
            CudaGpu::write_bytes(self, b, off, data)
        }
        fn read_bytes(&self, b: &CuBuf, off: usize, out: &mut [u8]) -> Result<()> {
            CudaGpu::read_bytes(self, b, off, out)
        }
        fn buf_len(b: &CuBuf) -> usize {
            b.len()
        }
        fn device_ptr(&self, b: &CuBuf) -> u64 {
            CudaGpu::device_ptr(self, b)
        }
        type Graph = ojas_cuda::Recorded;
        fn capture(&self, f: &mut dyn FnMut(&<CudaGpu as ojas_core::Device>::Enc) -> Result<()>) -> Result<Option<ojas_cuda::Recorded>> {
            CudaGpu::capture(self, f)
        }
        fn replay(&self, g: &ojas_cuda::Recorded) -> Result<()> {
            CudaGpu::replay(self, g)
        }
        fn declares(&self) -> bool {
            CudaGpu::declares(self)
        }
        fn declare(&self, spans: Option<&[Span<'_, CuBuf>]>) -> Result<()> {
            CudaGpu::declare(self, spans)
        }
    }
}

#[cfg(feature = "vulkan")]
mod vulkan {
    use super::*;
    use ojas_vulkan::conv::{VkConvPlan, VkConvVariant};
    use ojas_vulkan::{VkBuf, VkGpu};

    impl GpuConv<VkGpu> for VkConvPlan {
        type Variant = VkConvVariant;
        fn geom(&self) -> &ConvGeom {
            &self.geom
        }
        fn variants(&self) -> Vec<VkConvVariant> {
            VkConvPlan::variants(self)
        }
        fn variant(&self) -> VkConvVariant {
            self.variant
        }
        fn set_variant(&mut self, v: VkConvVariant) {
            self.variant = v;
        }
        fn dispatch_at(&self, g: &VkGpu, enc: &<VkGpu as ojas_core::Device>::Enc, x: (&VkBuf, u64), y: (&VkBuf, u64), n: usize) -> Result<()> {
            VkConvPlan::dispatch_at(self, g, enc, x, y, n)
        }
        fn device_bytes(&self) -> usize {
            VkConvPlan::device_bytes(self)
        }
    }

    impl GpuDev for VkGpu {
        type Conv = VkConvPlan;
        type Kernel = ();
        const BACKEND: &'static str = "vulkan";
        fn open(ordinal: usize) -> Result<Self> {
            VkGpu::new(ordinal)
        }
        fn conv_plan(&self, geom: ConvGeom, w: &[f32], bias: Option<&[f32]>, act: u32, input: Storage, output: Storage) -> Result<VkConvPlan> {
            VkConvPlan::with_storage(self, geom, w, bias, act, input, output)
        }
        fn alloc_bytes(&self, len: usize) -> Result<VkBuf> {
            VkGpu::alloc_bytes(self, len)
        }
        fn upload_bytes(&self, data: &[u8]) -> Result<VkBuf> {
            VkGpu::upload_bytes(self, data)
        }
        fn write_bytes(&self, b: &mut VkBuf, off: usize, data: &[u8]) -> Result<()> {
            VkGpu::write_bytes(self, b, off, data)
        }
        fn read_bytes(&self, b: &VkBuf, off: usize, out: &mut [u8]) -> Result<()> {
            VkGpu::read_bytes(self, b, off, out)
        }
        fn buf_len(b: &VkBuf) -> usize {
            b.len
        }
        fn device_ptr(&self, b: &VkBuf) -> u64 {
            VkGpu::device_ptr(self, b)
        }
        type Graph = ();
        fn capture(&self, _f: &mut dyn FnMut(&<VkGpu as ojas_core::Device>::Enc) -> Result<()>) -> Result<Option<()>> {
            Ok(None)
        }
        fn replay(&self, _g: &()) -> Result<()> {
            Ok(())
        }
    }
}
