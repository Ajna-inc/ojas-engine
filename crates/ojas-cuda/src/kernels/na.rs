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


__device__ __forceinline__ void na_store2(float* p, float2 v) { *reinterpret_cast<float2*>(p) = v; }

__device__ __forceinline__ int na_start(int q, int k, int len) {
    int s = q - k / 2;
    int hi = len - k;
    return s < 0 || hi < 0 ? 0 : (s > hi ? hi : s);
}

extern "C" __global__ void __launch_bounds__(128) na_attention_64(const __half* q,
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
    // key -> (frame, row, column) of the union by multiply-high, exact for keys below 2^16
    const unsigned plane_inv = 0xffffffffu / (unsigned)(uh * uw) + 1u, width_inv = 0xffffffffu / (unsigned)uw + 1u;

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
        const __half* qp0 = q + at[0] * R + head * HD;
        const __half* qp1 = q + at[1] * R + head * HD;
        #pragma unroll
        for (int kk = 0; kk < KC; kk++) {
            int col = kk * 16 + c * 2;
            qa[kk][0] = in[0] ? *reinterpret_cast<const unsigned*>(qp0 + col) : 0u;
            qa[kk][1] = in[1] ? *reinterpret_cast<const unsigned*>(qp1 + col) : 0u;
            qa[kk][2] = in[0] ? *reinterpret_cast<const unsigned*>(qp0 + col + 8) : 0u;
            qa[kk][3] = in[1] ? *reinterpret_cast<const unsigned*>(qp1 + col + 8) : 0u;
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
        // a warp's sixteen queries lie in one frame or two: a run of keys wholly outside
        // their boxes' frames adds nothing to any of them
        if ((j + 1) * BKV <= min(bt[0], bt[1]) * (uh * uw) || j * BKV >= (max(bt[0], bt[1]) + et) * (uh * uw)) {
            __syncthreads();
            continue;
        }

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
                const int f = uh * uw == 1 ? u : (int)__umulhi((unsigned)u, plane_inv), rest = u - f * (uh * uw);
                const int y = uw == 1 ? rest : (int)__umulhi((unsigned)rest, width_inv);  // the reciprocal of 1 does not fit
                const int a = f - bt[r], b = y - bh[r], d = rest - y * uw - bw[r];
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

// A query or key on its way into the attention, in one pass: the RMS norm of every 64-wide
// head row times the head weight, then the rotary over (t, h, w) on interleaved pairs (of a
// head's 32 pairs the first dt / 2 turn with the frame, the next dh / 2 with the row and the
// rest with the column), written as f16. A warp per head row, a lane per pair.
extern "C" __global__ void __launch_bounds__(256) na_prep(const float* x, const float* w, __half* out,
    unsigned heads, int H, int W, int dt, int dh, int dw, unsigned rows, float eps, unsigned first) {
    const int i = threadIdx.x & 31;
    // the pair's axis and frequency are the same for every row
    const int axis = i < dt / 2 ? 0 : (i < (dt + dh) / 2 ? 1 : 2);
    const int j = axis == 0 ? i : (axis == 1 ? i - dt / 2 : i - (dt + dh) / 2);
    const int d = axis == 0 ? dt : (axis == 1 ? dh : dw);
    const float freq = expf(-9.210340372f * (float)(2 * j) / (float)d);
    const float2 wt = reinterpret_cast<const float2*>(w)[i];
    for (unsigned row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); row < rows;
         row += gridDim.x * (blockDim.x >> 5)) {
        const float2 v = reinterpret_cast<const float2*>(x + (unsigned long long)row * 64)[i];
        float s = v.x * v.x + v.y * v.y;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float inv = rsqrtf(s / 64.0f + eps);
        const unsigned tok = first + row / heads;  // x starts at token `first`
        const int pos = axis == 0 ? tok / (H * W) : (axis == 1 ? (tok / W) % H : tok % W);
        const float ang = (float)pos * freq;
        const float cs = cosf(ang), sn = sinf(ang);
        const float a = v.x * inv * wt.x, b = v.y * inv * wt.y;
        reinterpret_cast<__half2*>(out + (unsigned long long)row * 64)[i] = __floats2half2_rn(cs * a - sn * b, sn * a + cs * b);
    }
}

// `rmsnorm_m` and the modulation in one pass: rms(x) * w, then * (1 + scale) + shift, f16 out.
extern "C" __global__ void na_norm_mod(const float* x, const float* w, const float* scale,
    const float* shift, __half* out, int d, float eps) {
    int m = blockIdx.x, lid = threadIdx.x, ts = blockDim.x, lane = lid & 31, sg = lid >> 5;
    __shared__ float part[32];
    const float* xr = x + (long long)m * d;
    __half* outr = out + (long long)m * d;
    float s = 0.0f;
    for (int i = lid; i < d; i += ts) { float v = xr[i]; s += v * v; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) part[sg] = s;
    __syncthreads();
    float tot = 0.0f;
    for (int j = 0; j < (ts >> 5); j++) tot += part[j];
    const float inv = rsqrtf(tot / (float)d + eps);
    for (int i = lid; i < d; i += ts) outr[i] = __float2half(xr[i] * inv * w[i] * (1.0f + scale[i]) + shift[i]);
}

// A row-scaled int8 matrix as Q8_0 blocks {half scale, 32 x int8}, the row's scale in each:
// one thread a block.
extern "C" __global__ void na_q8_blocks(const unsigned short* w, const float* scale,
    unsigned short* out, unsigned blocks_per_row, unsigned total) {
    unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total) return;
    unsigned short* to = out + (size_t)b * 17;
    const unsigned short* from = w + (size_t)b * 16;
    to[0] = __half_as_ushort(__float2half_rn(scale[b / blocks_per_row]));
    for (int i = 0; i < 16; i++) to[1 + i] = from[i];
}

// BF16 to IEEE half.
extern "C" __global__ void na_bf16_half(const unsigned short* x, __half* out, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) out[g] = __float2half_rn(__uint_as_float((unsigned)x[g] << 16));
}

// x += y
extern "C" __global__ void na_add(float* x, const float* y, unsigned total) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) x[g] += y[g];
}
"#;

pub const NAMES: &[&str] = &["na_attention_64", "na_prep", "na_norm_mod", "na_add", "na_q8_blocks", "na_bf16_half"];
