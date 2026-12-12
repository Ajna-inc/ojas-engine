//! MiniMax-H3's own operator. Everything else it needs is in the `dit` and `ops` families.
pub const BODY: &str = r#"
// In place over [total, 128] heads, `heads` of them a row: RMSNorm with the weight w, then the
// first 48 values rotate with the next 48 (cos and sin are [rows, 48]); the last 32 only get
// the norm. A warp makes a head; grid = ceil(total / 8).
extern "C" __global__ void __launch_bounds__(256) h3_rms_rope(float* x, const float* w,
    const float* cs, const float* sn, unsigned heads, unsigned total, float eps) {
    const unsigned h = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (h >= total) return;
    float* p = x + (unsigned long long)h * 128;
    float s = 0.0f;
    #pragma unroll
    for (unsigned i = lane; i < 128; i += 32) { float v = p[i]; s += v * v; }
    const float inv = rsqrtf(warp_all_sum(s) / 128.0f + eps);
    const unsigned long long at = (unsigned long long)(h / heads) * 48;
    #pragma unroll
    for (unsigned i = lane; i < 48; i += 32) {
        const float a = p[i] * inv * w[i], b = p[i + 48] * inv * w[i + 48];
        const float c = cs[at + i], t = sn[at + i];
        p[i] = c * a - t * b;
        p[i + 48] = t * a + c * b;
    }
    p[96 + lane] *= inv * w[96 + lane];
}
"#;

pub const NAMES: &[&str] = &["h3_rms_rope"];

#[cfg(test)]
mod tests {
    /// NVRTC needs no device to compile: with `CUDA_PATH` set,
    /// `cargo test -p ojas-cuda -- --ignored h3_compiles`.
    #[test]
    #[ignore = "needs libnvrtc and the CUDA headers"]
    fn h3_compiles() {
        let source = crate::kernels::family_source("minimax").expect("registered");
        let headers = std::env::var("CUDA_PATH").map(|p| format!("{p}/include")).into_iter().collect::<Vec<_>>();
        // the attention kernels this model launches compile the same way
        let attention = crate::kernels::family_source("attn_bidir").expect("registered");
        assert!(!crate::nvrtc_cubin::cubin(attention, "sm_86", &headers).unwrap().is_empty());
        let cubin = crate::nvrtc_cubin::cubin(source, "sm_86", &headers).unwrap();
        assert!(!cubin.is_empty());
    }
}
