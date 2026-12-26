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
"#;

pub const NAMES: &[&str] = &["pixart_pad_heads", "pixart_pad_heads_half", "pixart_unpad_heads"];
