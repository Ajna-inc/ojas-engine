//! 3-D neighbourhood attention: every query attends a box of `(kt, kh, kw)` keys around it,
//! shifted inward at the grid's faces. A block serves one head and a tile of 64 queries
//! `(tt, th, tw)`; it walks the union of their boxes 64 keys at a time and masks each row to
//! its own box. The MMA and softmax steps are those of `attention_m_mma_bidir_64`.
pub const BODY: &str = r#"
__device__ __forceinline__ unsigned na_pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&h);
}

__device__ __forceinline__ void na_cp16(unsigned dst, const void* src, bool valid) {
    // src-size 0 -> the 16 destination bytes are zero-filled (rows past `total`)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}


__device__ __forceinline__ float2 na_load2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ void na_store2(float* p, float2 v) { *reinterpret_cast<float2*>(p) = v; }

__device__ __forceinline__ int na_start(int q, int k, int len) {
    int s = q - k / 2;
    int hi = len - k;
    return s < 0 || hi < 0 ? 0 : (s > hi ? hi : s);
}

extern "C" __global__ void __launch_bounds__(128) na_attention_64(const float* q,
    const __half* kc, const __half* vc, float* out, unsigned n_head, float scale,
    int T, int H, int W, int kt, int kh, int kw, int tt, int th, int tw) {
    constexpr int HD = 64, BKV = 64, NW = 4;
    constexpr int ST = HD + 8, KC = HD / 16, NS = BKV / 8, NO = HD / 8, CH = BKV * HD / 8, NT = NW * 32;
    __shared__ __align__(16) __half sK[2][BKV * ST];
    __shared__ __align__(16) __half sV[2][BKV * ST];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const unsigned head = blockIdx.y;
    const unsigned R = n_head * HD;
    const float sl2 = scale * 1.4426950408889634f;

    // the block's query tile, and the union of its rows' key boxes
    const int ntw = (W + tw - 1) / tw, nth = (H + th - 1) / th;
    const int ot = (int)(blockIdx.x / (ntw * nth)) * tt;
    const int oh = (int)((blockIdx.x / ntw) % nth) * th;
    const int ow = (int)(blockIdx.x % ntw) * tw;
    const int et = min(kt, T), eh = min(kh, H), ew = min(kw, W);
    const int lt = na_start(ot, kt, T), lh = na_start(oh, kh, H), lw = na_start(ow, kw, W);
    const int ut = na_start(min(ot + tt, T) - 1, kt, T) + et - lt;
    const int uh = na_start(min(oh + th, H) - 1, kh, H) + eh - lh;
    const int uw = na_start(min(ow + tw, W) - 1, kw, W) + ew - lw;
    const int nkey = ut * uh * uw;

    // this lane's two query rows: position, token index, box start relative to the union
    int qt[2], qh[2], qw[2], bt[2], bh[2], bw[2];
    bool in[2];
    long long at[2];
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        const int row = warp * 16 + g + r * 8;
        qt[r] = ot + row / (th * tw);
        qh[r] = oh + (row / tw) % th;
        qw[r] = ow + row % tw;
        in[r] = qt[r] < T && qh[r] < H && qw[r] < W;
        at[r] = in[r] ? ((long long)qt[r] * H + qh[r]) * W + qw[r] : 0;
        bt[r] = na_start(qt[r], kt, T) - lt;
        bh[r] = na_start(qh[r], kh, H) - lh;
        bw[r] = na_start(qw[r], kw, W) - lw;
    }

    auto load_tile = [&](int buf, int first) {
        #pragma unroll
        for (int i = tid; i < CH; i += NT) {
            int r = i / (HD / 8), cc = (i % (HD / 8)) * 8;
            int u = first + r;
            bool ok = u < nkey;
            int v = ok ? u : 0;
            long long tok = ((long long)(lt + v / (uh * uw)) * H + lh + (v / uw) % uh) * W + lw + v % uw;
            long long off = tok * R + head * HD + cc;
            na_cp16((unsigned)__cvta_generic_to_shared(&sK[buf][r * ST + cc]), kc + off, ok);
            na_cp16((unsigned)__cvta_generic_to_shared(&sV[buf][r * ST + cc]), vc + off, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    const int ntile = (nkey + BKV - 1) / BKV;
    load_tile(0, 0);

    unsigned qa[KC][4];
    {
        const float* qp0 = q + at[0] * R + head * HD;
        const float* qp1 = q + at[1] * R + head * HD;
        #pragma unroll
        for (int kk = 0; kk < KC; kk++) {
            int col = kk * 16 + c * 2;
            float2 x00 = in[0] ? na_load2(qp0 + col) : make_float2(0.f, 0.f);
            float2 x10 = in[1] ? na_load2(qp1 + col) : make_float2(0.f, 0.f);
            float2 x01 = in[0] ? na_load2(qp0 + col + 8) : make_float2(0.f, 0.f);
            float2 x11 = in[1] ? na_load2(qp1 + col + 8) : make_float2(0.f, 0.f);
            qa[kk][0] = na_pack_h2(x00.x, x00.y);
            qa[kk][1] = na_pack_h2(x10.x, x10.y);
            qa[kk][2] = na_pack_h2(x01.x, x01.y);
            qa[kk][3] = na_pack_h2(x11.x, x11.y);
        }
    }

    float o[NO][4];
    #pragma unroll
    for (int n = 0; n < NO; n++) { o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    for (int j = 0; j < ntile; j++) {
        const int buf = j & 1;
        if (j + 1 < ntile) {
            load_tile(buf ^ 1, (j + 1) * BKV);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const __half* K = sK[buf];
        const __half* V = sV[buf];

        // S = Q K^T  (16 x BKV per warp)
        float s[NS][4];
        #pragma unroll
        for (int n = 0; n < NS; n++) { s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f; }
        #pragma unroll
        for (int kk = 0; kk < KC; kk++) {
            #pragma unroll
            for (int n = 0; n < NS; n += 2) {
                // x4: [keys n*8..+8 | k lo], [.. | k hi], [keys n*8+8..+16 | k lo], [.. | k hi]
                int key = n * 8 + (lane & 7) + ((lane >> 4) << 3);
                int col = kk * 16 + ((lane >> 3) & 1) * 8;
                unsigned b0, b1, b2, b3;
                unsigned addr = (unsigned)__cvta_generic_to_shared(&K[key * ST + col]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(s[n][0]), "+f"(s[n][1]), "+f"(s[n][2]), "+f"(s[n][3])
                    : "r"(qa[kk][0]), "r"(qa[kk][1]), "r"(qa[kk][2]), "r"(qa[kk][3]), "r"(b0), "r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(s[n + 1][0]), "+f"(s[n + 1][1]), "+f"(s[n + 1][2]), "+f"(s[n + 1][3])
                    : "r"(qa[kk][0]), "r"(qa[kk][1]), "r"(qa[kk][2]), "r"(qa[kk][3]), "r"(b2), "r"(b3));
            }
        }

        // scores to the exp2 domain, keys outside a row's box (or past the union) dropped
        float mx0 = -1e30f, mx1 = -1e30f;
        #pragma unroll
        for (int n = 0; n < NS; n++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                float v = s[n][e] * sl2;
                const int u = j * BKV + n * 8 + c * 2 + (e & 1);
                const int r = e >> 1;
                const int a = u / (uh * uw) - bt[r], b = (u / uw) % uh - bh[r], d = u % uw - bw[r];
                const bool keep = u < nkey && (unsigned)a < (unsigned)et && (unsigned)b < (unsigned)eh && (unsigned)d < (unsigned)ew;
                s[n][e] = keep ? v : -__int_as_float(0x7f800000);
            }
            mx0 = fmaxf(mx0, fmaxf(s[n][0], s[n][1]));
            mx1 = fmaxf(mx1, fmaxf(s[n][2], s[n][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float cr0 = exp2f(m0 - mn0), cr1 = exp2f(m1 - mn1);
        m0 = mn0; m1 = mn1;
        float ps0 = 0.f, ps1 = 0.f;
        #pragma unroll
        for (int n = 0; n < NS; n++) {
            s[n][0] = exp2f(s[n][0] - mn0); s[n][1] = exp2f(s[n][1] - mn0);
            s[n][2] = exp2f(s[n][2] - mn1); s[n][3] = exp2f(s[n][3] - mn1);
            ps0 += s[n][0] + s[n][1];
            ps1 += s[n][2] + s[n][3];
        }
        l0 = l0 * cr0 + ps0;
        l1 = l1 * cr1 + ps1;
        #pragma unroll
        for (int n = 0; n < NO; n++) { o[n][0] *= cr0; o[n][1] *= cr0; o[n][2] *= cr1; o[n][3] *= cr1; }

        // O += P V. The S accumulators of n-tiles (2k, 2k+1) are the A fragment of
        // k-chunk k (rows g/g+8, keys 16k + 2c.. and 16k + 8 + 2c..).
        #pragma unroll
        for (int kk = 0; kk < BKV / 16; kk++) {
            unsigned a0 = na_pack_h2(s[2 * kk][0], s[2 * kk][1]);
            unsigned a1 = na_pack_h2(s[2 * kk][2], s[2 * kk][3]);
            unsigned a2 = na_pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            unsigned a3 = na_pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            #pragma unroll
            for (int n = 0; n < NO; n += 2) {
                // x4.trans: [keys lo | dims n*8], [keys hi | n*8], [keys lo | n*8+8], [keys hi | n*8+8]
                int key = kk * 16 + (lane & 15);
                int col = n * 8 + ((lane >> 4) << 3);
                unsigned b0, b1, b2, b3;
                unsigned addr = (unsigned)__cvta_generic_to_shared(&V[key * ST + col]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o[n][0]), "+f"(o[n][1]), "+f"(o[n][2]), "+f"(o[n][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o[n + 1][0]), "+f"(o[n + 1][1]), "+f"(o[n + 1][2]), "+f"(o[n + 1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
            }
        }
        __syncthreads();
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = 1.f / l0, i1 = 1.f / l1;
    float* o0 = out + at[0] * R + head * HD + c * 2;
    float* o1 = out + at[1] * R + head * HD + c * 2;
    #pragma unroll
    for (int n = 0; n < NO; n++) {
        if (in[0]) na_store2(o0 + n * 8, make_float2(o[n][0] * i0, o[n][1] * i0));
        if (in[1]) na_store2(o1 + n * 8, make_float2(o[n][2] * i1, o[n][3] * i1));
    }
}

// RMS norm of every 64-wide head row, times the head weight; a warp per row.
extern "C" __global__ void na_rms_head(const float* x, const float* w, float* out,
    float eps, unsigned rows) {
    unsigned warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const float* p = x + (unsigned long long)warp * 64;
    float a = p[lane], b = p[lane + 32];
    float s = a * a + b * b;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    float inv = rsqrtf(s / 64.0f + eps);
    float* q = out + (unsigned long long)warp * 64;
    q[lane] = a * inv * w[lane];
    q[lane + 32] = b * inv * w[lane + 32];
}

// Rotary over (t, h, w) on interleaved pairs: of the 32 pairs of a head, the first dt / 2
// turn with the frame, the next dh / 2 with the row and the rest with the column.
extern "C" __global__ void na_rope(float* x, unsigned heads, int H, int W,
    int dt, int dh, int dw, unsigned total) {
    unsigned gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= total) return;
    unsigned per = heads * 32;
    unsigned tok = gi / per, pr = gi % per;
    int i = pr % 32;
    int pos, j, d;
    if (i < dt / 2) { pos = tok / (H * W); j = i; d = dt; }
    else if (i < (dt + dh) / 2) { pos = (tok / W) % H; j = i - dt / 2; d = dh; }
    else { pos = tok % W; j = i - (dt + dh) / 2; d = dw; }
    // single precision: a double pow here cost more than the attention itself
    float ang = (float)pos * expf(-9.210340372f * (float)(2 * j) / (float)d);
    float cs = cosf(ang), sn = sinf(ang);
    float* p = x + 2ull * gi;
    float a = p[0], b = p[1];
    p[0] = cs * a - sn * b;
    p[1] = sn * a + cs * b;
}

// out = silu(gate) * up
extern "C" __global__ void na_silu_mul(const float* gate, const float* up, float* out,
    unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) out[g] = gate[g] / (1.0f + expf(-gate[g])) * up[g];
}

// x += y
extern "C" __global__ void na_add(float* x, const float* y, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) x[g] += y[g];
}
"#;

pub const NAMES: &[&str] = &["na_attention_64", "na_rms_head", "na_rope", "na_silu_mul", "na_add"];
