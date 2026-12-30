//! What the PixArt transformer needs beyond the shared diffusion kernels, over row-major f32
//! tensors: its heads are 72 wide, which the tensor-core attention cannot take, so queries, keys
//! and values are laid out in heads of 80 (the last 8 values zero, which leaves every dot product
//! as it was) and the attention's result is cut back. The CPU side is `ojas_diffusion::pixart`.
pub const BODY: &str = r#"
// out[r, h, c] = in[r, h, c] for c < hd, else 0, for rows r < rows_in; the rows from rows_in to
// the buffer's end are zero. in is [rows_in, heads * hd], out [rows_out, heads * hp]; out is f32.
extern "C" __global__ void pixart_pad_heads(const float* in, float* out, unsigned hd, unsigned hp,
    unsigned heads, unsigned rows_in, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned per = heads * hp;
    unsigned long long r = g / per;
    unsigned rem = g % per, h = rem / hp, c = rem % hp;
    out[g] = (r < rows_in && c < hd) ? in[r * heads * hd + h * hd + c] : 0.0f;
}

// The same into f16, what the attention's keys and values are read as; `in_stride` is the width of
// an input row (a key and a value of one projection are side by side) and `from` where they start.
extern "C" __global__ void pixart_pad_heads_half(const float* in, __half* out, unsigned hd,
    unsigned hp, unsigned heads, unsigned rows_in, unsigned in_stride, unsigned from, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned per = heads * hp;
    unsigned long long r = g / per;
    unsigned rem = g % per, h = rem / hp, c = rem % hp;
    out[g] = __float2half((r < rows_in && c < hd) ? in[r * in_stride + from + h * hd + c] : 0.0f);
}

// out[r, h, c] = in[r, h, c] over heads of hp, for c < hd: the padding cut off.
extern "C" __global__ void pixart_unpad_heads(const float* in, float* out, unsigned hd, unsigned hp,
    unsigned heads, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    unsigned per = heads * hd;
    unsigned long long r = g / per;
    unsigned rem = g % per, h = rem / hd, c = rem % hd;
    out[g] = in[r * heads * hp + h * hp + c];
}

// Hunyuan-DiT's long skip: out[row] = layernorm over the 2d values (x[row], skip[row]) * w + b, as f16;
// one block per row.
extern "C" __global__ void hydit_cat_norm_h(const float* x, const float* skip, const float* w,
    const float* b, __half* out, unsigned d, float eps) {
    unsigned m = blockIdx.x, lid = threadIdx.x, ts = blockDim.x, lane = lid & 31, sg = lid >> 5;
    __shared__ float part[32];
    const float* xr = x + (unsigned long long)m * d;
    const float* sr = skip + (unsigned long long)m * d;
    unsigned n = 2 * d;
    auto over_row = [&](float s) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) part[sg] = s;
        __syncthreads();
        float tot = 0.0f;
        for (unsigned j = 0; j < (ts >> 5); j++) tot += part[j];
        __syncthreads();
        return tot;
    };
    float s = 0.0f;
    for (unsigned i = lid; i < n; i += ts) s += i < d ? xr[i] : sr[i - d];
    float mean = over_row(s) / (float)n;
    float q = 0.0f;
    for (unsigned i = lid; i < n; i += ts) { float v = (i < d ? xr[i] : sr[i - d]) - mean; q += v * v; }
    float inv = rsqrtf(over_row(q) / (float)n + eps);
    for (unsigned i = lid; i < n; i += ts) {
        float v = (i < d ? xr[i] : sr[i - d]) - mean;
        out[(unsigned long long)m * n + i] = __float2half(v * inv * w[i] + b[i]);
    }
}
"#;

pub const NAMES: &[&str] = &["pixart_pad_heads", "pixart_pad_heads_half", "pixart_unpad_heads", "hydit_cat_norm_h"];
