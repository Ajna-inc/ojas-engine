//! The gated-DeltaNet mixer over a run of tokens, sixteen at a time, as matrix products.
//!
//! The recurrence per head (`k`, `q` normalised, `g` the decay, `b` the write gate) is
//!
//! ```text
//! S_t = g_t S_{t-1} + k_t d_t'      d_t = b_t (v_t - g_t S_{t-1}' k_t)      y_t = S_t' q_t
//! ```
//!
//! Over sixteen tokens from state `S`, with `G_t = g_0 .. g_t` and `G_ts = g_{s+1} .. g_t`,
//! the `d` solve a unit lower triangular system that is the same for all columns of the state:
//! `d_t + b_t sum_{s<t} G_ts (k_s . k_t) d_s = b_t (v_t - G_t S' k_t) = r_t`. `gdn_prep` inverts
//! it once per head and sixteen tokens (`L`), and `gdn_run` is then three products with the
//! state (`K S`, `Q S`, `K' D`) and one small one with `r`:
//!
//! ```text
//! d = L r      y = G_t Q S + (G_ts (q_t . k_s)) L r      S <- G_15 S + K' (G_15s d_s)
//! ```
//!
//! The products with the state run on the f16 tensor cores with every factor as a sum of two
//! f16 (`hi + lo`, 22 bits) and f32 sums, leaving out `lo * lo`; the rest is f32. `deltanet_fused`
//! (`kernels::ssm`) is the same recurrence token by token, for a few rows.
//!
//! `segs` and the state layout are those of `deltanet_fused`: segment z is
//! `[base, base + rows, slot, r0]`. Its sixteens are numbered from `r0 / 16 + z` in `coef`.
//!
//! | entry           | buffers                                   | scalars                                      | launch |
//! |-----------------|-------------------------------------------|----------------------------------------------|--------|
//! | `gdn_ab`        | src, alpha, beta, dt, a                   | hv, M, row stride of src                     | 1-D over M * hv |
//! | `gdn_conv`      | src, out, cstate, cw, segs                | n_ch, K, slot floats, row stride of src      | `[ceil(n_ch/512), ceil(rows/32), segments]`, 128 |
//! | `gdn_conv_keep` | src, cstate, segs                         | n_ch, K, slot floats, row stride of src      | `[ceil(n_ch/128), segments]`, 128 |
//! | `gdn_prep`      | qkv, alpha, beta, coef, segs              | S, H_k, H_v, conv_ch, eps(f32)               | `[ceil(ceil(rows/16) H_v / 4), 1, segments]`, 128 |
//! | `gdn_prep_h`    | as `gdn_prep`; `qkv` is written           | (same)                                       | `[ceil(ceil(rows/16) H_k / 4), 1, segments]`, 128 |
//! | `gdn_run_h`     | as `gdn_run`, after `gdn_prep_h`; every factor rounded to f16 once | (same) | (same) |
//! | `gdn_run`       | state, qkv, coef, out, segs               | S, H_k, H_v, conv_ch, slot floats            | `[S/32, H_v, segments]`, 64 |
//!
//! `S == 128`; `n_ch` and the row stride of `src` are multiples of 4; `rows` is the longest segment's.
pub const COEF: usize = 640;
pub const BODY: &str = r#"
#define GDN_COEF 640        // floats per (sixteen tokens, head): m1[16][16], m2[16][16], G, b, |k|^-1, |q|^-1

// alpha' = softplus(alpha + dt) a, beta' = sigmoid(beta), out of rows of a wider matrix
extern "C" __global__ void gdn_ab(const float* src, float* alpha, float* beta, const float* dt, const float* a,
    int hv, int M, int lds) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * hv) return;
    const int w = i % hv;
    const float* p = src + (long long)(i / hv) * lds + w;
    const float x = p[0] + dt[w], sp = x > 20.0f ? x : logf(1.0f + expf(x));
    alpha[i] = sp * a[w];
    beta[i] = 1.0f / (1.0f + expf(-p[hv]));
}

// Four floats at any address of theirs: rows `lds` apart start off 16 bytes when lds % 4 != 0, and
// a float4 load there is a misaligned access, which faults.
__device__ __forceinline__ float4 gdn_load4(const float* p) {
    return ((unsigned long long)p & 15ull) == 0 ? *(const float4*)p : make_float4(p[0], p[1], p[2], p[3]);
}

// Causal depthwise convolution of a segment's rows and SiLU, out of place; `cstate` holds the
// K-1 inputs before the segment. A thread takes four channels of 32 tokens.
// With `TAPS` known the window stays in registers.
template <int TAPS>
__device__ __forceinline__ void gdn_conv_t(const float* src, float* out, const float* cstate, const float* cw, const unsigned* segs,
    int n_ch, int taps, int slot_floats, int lds) {
    const int K = TAPS ? TAPS : taps;
    const unsigned* seg = segs + 4 * blockIdx.z;
    const int M = (int)(seg[1] - seg[0]), t0 = blockIdx.y * 32, c = 4 * (blockIdx.x * 128 + threadIdx.x);
    if (c >= n_ch || t0 >= M) return;
    src += (long long)seg[3] * lds + c;
    out += (long long)seg[3] * n_ch + c;
    cstate += (long long)seg[2] * slot_floats + c;
    float4 ring[8], tap[9];
    for (int j = 0; j < K; j++) tap[j] = make_float4(cw[c * K + j], cw[(c + 1) * K + j], cw[(c + 2) * K + j], cw[(c + 3) * K + j]);
    for (int j = 0; j < K - 1; j++) {
        const int t = t0 - (K - 1) + j;
        ring[j] = t < 0 ? *(const float4*)(cstate + (long long)(t + K - 1) * n_ch) : gdn_load4(src + (long long)t * lds);
    }
    const int t1 = min(t0 + 32, M);
    for (int t8 = t0; t8 < t1; t8 += 8) {
      float4 next[8];                                   // eight rows' loads on their way at once
      #pragma unroll
      for (int j = 0; j < 8; j++) next[j] = t8 + j < t1 ? gdn_load4(src + (long long)(t8 + j) * lds) : make_float4(0.f, 0.f, 0.f, 0.f);
      #pragma unroll
      for (int j8 = 0; j8 < 8; j8++) {
        const int t = t8 + j8;
        if (t >= t1) break;
        const float4 x = next[j8];
        float4 s = make_float4(tap[K - 1].x * x.x, tap[K - 1].y * x.y, tap[K - 1].z * x.z, tap[K - 1].w * x.w);
        for (int j = 0; j < K - 1; j++) {
            s.x = fmaf(tap[j].x, ring[j].x, s.x); s.y = fmaf(tap[j].y, ring[j].y, s.y);
            s.z = fmaf(tap[j].z, ring[j].z, s.z); s.w = fmaf(tap[j].w, ring[j].w, s.w);
        }
        for (int j = 0; j + 2 < K; j++) ring[j] = ring[j + 1];
        ring[K - 2] = x;
        *(float4*)(out + (long long)t * n_ch) = make_float4(s.x / (1.0f + expf(-s.x)), s.y / (1.0f + expf(-s.y)),
                                                           s.z / (1.0f + expf(-s.z)), s.w / (1.0f + expf(-s.w)));
      }
    }
}

extern "C" __global__ void gdn_conv(const float* src, float* out, const float* cstate, const float* cw, const unsigned* segs,
    int n_ch, int K, int slot_floats, int lds) {
    if (K == 4) gdn_conv_t<4>(src, out, cstate, cw, segs, n_ch, K, slot_floats, lds);
    else gdn_conv_t<0>(src, out, cstate, cw, segs, n_ch, K, slot_floats, lds);
}

// The last K-1 inputs of each segment (of the old state and the rows together) into its state
extern "C" __global__ void gdn_conv_keep(const float* src, float* cstate, const unsigned* segs, int n_ch, int K, int slot_floats, int lds) {
    const unsigned* seg = segs + 4 * blockIdx.y;
    const int M = (int)(seg[1] - seg[0]), c = blockIdx.x * 128 + threadIdx.x;
    if (c >= n_ch) return;
    src += (long long)seg[3] * lds + c;
    cstate += (long long)seg[2] * slot_floats + c;
    for (int j = 0; j < K - 1; j++) {                 // ascending: reads are never behind the writes
        const int t = M - (K - 1) + j;
        cstate[(long long)j * n_ch] = t < 0 ? cstate[(long long)(t + K - 1) * n_ch] : src[(long long)t * lds];
    }
}

// 32 sums over a warp at once: lane l gets the sum over all lanes of their v[l]
template <int W> __device__ __forceinline__ void gdn_halve(float* v, int lane) {
    const bool up = lane & W;
    #pragma unroll
    for (int i = 0; i < W; i++) {
        const float give = up ? v[i] : v[i + W], keep = up ? v[i + W] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, give, W);
    }
}
__device__ __forceinline__ float gdn_sum32(float* v, int lane) {
    gdn_halve<16>(v, lane); gdn_halve<8>(v, lane); gdn_halve<4>(v, lane); gdn_halve<2>(v, lane); gdn_halve<1>(v, lane);
    return v[0];
}

__device__ __forceinline__ unsigned gdn_pack(float a, float b) { const __half2 h = __floats2half2_rn(a, b); return *(const unsigned*)&h; }

// A warp takes one head's sixteen tokens. Rows past the segment's end have k = q = 0, b = 0 and
// g = 1, which leaves the state and the other rows alone.
extern "C" __global__ void gdn_prep(const float* qkv, const float* alpha, const float* beta, float* coef, const unsigned* segs,
    int S, int H_k, int H_v, int conv_ch, float eps) {
    const unsigned* seg = segs + 4 * blockIdx.z;
    const int M = (int)(seg[1] - seg[0]), wi = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int unit = blockIdx.x * (blockDim.x >> 5) + wi, h = unit % H_v, c = unit / H_v, hk = h % H_k;
    if (c * 16 >= M) return;
    __shared__ float skk[4][16][16], sqk[4][16][16], sgg[4][16][16], sg[4][16], sb[4][16], sn[4][32];
    float (&kk)[16][16] = skk[wi], (&qk)[16][16] = sqk[wi], (&gg)[16][16] = sgg[wi];
    const long long r0 = (long long)seg[3] + 16 * c;
    coef += (((long long)(seg[3] / 16) + blockIdx.z + c) * H_v + h) * GDN_COEF;
    float k[16][4], q[16][4], v[32];
    #pragma unroll
    for (int t = 0; t < 16; t++) {
        const bool in = 16 * c + t < M;
        const float* row = qkv + (r0 + t) * conv_ch + hk * S + 4 * lane;
        const float4 a = in ? *(const float4*)row : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 b = in ? *(const float4*)(row + H_k * S) : make_float4(0.f, 0.f, 0.f, 0.f);
        q[t][0] = a.x; q[t][1] = a.y; q[t][2] = a.z; q[t][3] = a.w;
        k[t][0] = b.x; k[t][1] = b.y; k[t][2] = b.z; k[t][3] = b.w;
        v[t] = b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        v[16 + t] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    const float nrm = rsqrtf(gdn_sum32(v, lane) + eps);
    sn[wi][lane] = nrm;
    if (lane < 16) {
        const bool in = 16 * c + lane < M;
        sg[wi][lane] = in ? expf(alpha[(r0 + lane) * H_v + h]) : 1.f;
        sb[wi][lane] = in ? beta[(r0 + lane) * H_v + h] : 0.f;
    }
    __syncwarp();
    #pragma unroll
    for (int t = 0; t < 16; t++) {
        const float a = sn[wi][t], b = sn[wi][16 + t] * rsqrtf((float)S);
        #pragma unroll
        for (int j = 0; j < 4; j++) { k[t][j] *= a; q[t][j] *= b; }
    }
    #pragma unroll
    for (int t = 0; t < 16; t++) {
        #pragma unroll
        for (int s = 0; s < 16; s++) {
            v[s] = k[t][0] * k[s][0] + k[t][1] * k[s][1] + k[t][2] * k[s][2] + k[t][3] * k[s][3];
            v[16 + s] = q[t][0] * k[s][0] + q[t][1] * k[s][1] + q[t][2] * k[s][2] + q[t][3] * k[s][3];
        }
        const float r = gdn_sum32(v, lane);
        if (lane < 16) kk[t][lane] = r; else qk[t][lane - 16] = r;
    }
    if (lane < 16) {
        float p = 1.f;
        #pragma unroll
        for (int t = 0; t < 16; t++) {
            if (t > lane) p *= sg[wi][t];
            gg[t][lane] = t < lane ? 0.f : p;
        }
    }
    __syncwarp();
    if (lane < 16) {
        // column `lane` of the inverse, then of the two matrices gdn_run applies to r
        float x[16];
        #pragma unroll
        for (int t = 0; t < 16; t++) {
            float s = 0.f;
            #pragma unroll
            for (int u = 0; u < t; u++) s += gg[t][u] * kk[t][u] * x[u];
            x[t] = t < lane ? 0.f : t == lane ? 1.f : -sb[wi][t] * s;
        }
        #pragma unroll
        for (int t = 0; t < 16; t++) {
            float s = 0.f;
            #pragma unroll
            for (int u = 0; u <= t; u++) s += gg[t][u] * qk[t][u] * x[u];
            coef[16 * t + lane] = gg[15][t] * x[t];
            coef[256 + 16 * t + lane] = s;
        }
        coef[512 + lane] = gg[lane][0] * sg[wi][0];
        coef[528 + lane] = sb[wi][lane];
    }
    coef[544 + lane] = nrm;
}

// `gdn_prep` for `gdn_run_h`: a warp takes a key head's sixteen tokens and all heads that share
// them. Their K and Q, normalised, times 16 and rounded to f16, replace the first half of each row
// of theirs in `qkv`, and the two matrices in `coef` are f16 as well.
extern "C" __global__ void gdn_prep_h(float* qkv, const float* alpha, const float* beta, float* coef, const unsigned* segs,
    int S, int H_k, int H_v, int conv_ch, float eps) {
    const unsigned* seg = segs + 4 * blockIdx.z;
    const int M = (int)(seg[1] - seg[0]), wi = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int unit = blockIdx.x * (blockDim.x >> 5) + wi, hk = unit % H_k, c = unit / H_k;
    if (c * 16 >= M) return;
    __shared__ float skk[4][16][16], sqk[4][16][16], sgg[4][16][16], sg[4][16], sb[4][16], sn[4][32];
    float (&kk)[16][16] = skk[wi], (&qk)[16][16] = sqk[wi], (&gg)[16][16] = sgg[wi];
    const long long r0 = (long long)seg[3] + 16 * c;
    float k[16][4], q[16][4], v[32];
    #pragma unroll
    for (int t = 0; t < 16; t++) {
        const bool in = 16 * c + t < M;
        const float* row = qkv + (r0 + t) * conv_ch + hk * S + 4 * lane;
        const float4 a = in ? *(const float4*)row : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 b = in ? *(const float4*)(row + H_k * S) : make_float4(0.f, 0.f, 0.f, 0.f);
        q[t][0] = a.x; q[t][1] = a.y; q[t][2] = a.z; q[t][3] = a.w;
        k[t][0] = b.x; k[t][1] = b.y; k[t][2] = b.z; k[t][3] = b.w;
        v[t] = b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        v[16 + t] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    const float nrm = rsqrtf(gdn_sum32(v, lane) + eps);
    sn[wi][lane] = nrm;
    __syncwarp();
    #pragma unroll
    for (int t = 0; t < 16; t++) {
        const float a = sn[wi][t], n = sn[wi][16 + t], b = n * rsqrtf((float)S);
        if (16 * c + t < M) {
            float* row = qkv + (r0 + t) * conv_ch + hk * S + 2 * lane;
            *(uint2*)row = make_uint2(gdn_pack(16.f * n * q[t][0], 16.f * n * q[t][1]), gdn_pack(16.f * n * q[t][2], 16.f * n * q[t][3]));
            *(uint2*)(row + H_k * S) = make_uint2(gdn_pack(16.f * a * k[t][0], 16.f * a * k[t][1]), gdn_pack(16.f * a * k[t][2], 16.f * a * k[t][3]));
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) { k[t][j] *= a; q[t][j] *= b; }
    }
    #pragma unroll
    for (int t = 0; t < 16; t++) {
        #pragma unroll
        for (int s = 0; s < 16; s++) {
            v[s] = k[t][0] * k[s][0] + k[t][1] * k[s][1] + k[t][2] * k[s][2] + k[t][3] * k[s][3];
            v[16 + s] = q[t][0] * k[s][0] + q[t][1] * k[s][1] + q[t][2] * k[s][2] + q[t][3] * k[s][3];
        }
        const float r = gdn_sum32(v, lane);
        if (lane < 16) kk[t][lane] = r; else qk[t][lane - 16] = r;
    }
    for (int h = hk; h < H_v; h += H_k) {
        float* cf = coef + (((long long)(seg[3] / 16) + blockIdx.z + c) * H_v + h) * GDN_COEF;
        __syncwarp();
        if (lane < 16) {
            const bool in = 16 * c + lane < M;
            sg[wi][lane] = in ? expf(alpha[(r0 + lane) * H_v + h]) : 1.f;
            sb[wi][lane] = in ? beta[(r0 + lane) * H_v + h] : 0.f;
        }
        __syncwarp();
        if (lane < 16) {
            float p = 1.f;
            #pragma unroll
            for (int t = 0; t < 16; t++) {
                if (t > lane) p *= sg[wi][t];
                gg[t][lane] = t < lane ? 0.f : p;
            }
        }
        __syncwarp();
        if (lane < 16) {
            // column `lane` of the inverse, then of the two matrices gdn_run applies to r
            float x[16];
            #pragma unroll
            for (int t = 0; t < 16; t++) {
                float s = 0.f;
                #pragma unroll
                for (int u = 0; u < t; u++) s += gg[t][u] * kk[t][u] * x[u];
                x[t] = t < lane ? 0.f : t == lane ? 1.f : -sb[wi][t] * s;
            }
            #pragma unroll
            for (int t = 0; t < 16; t++) {
                float s = 0.f;
                #pragma unroll
                for (int u = 0; u <= t; u++) s += gg[t][u] * qk[t][u] * x[u];
                ((__half*)cf)[16 * t + lane] = __float2half_rn(gg[15][t] * x[t]);
                ((__half*)(cf + 256))[16 * t + lane] = __float2half_rn(s);
            }
            cf[512 + lane] = gg[lane][0] * sg[wi][0];
            cf[528 + lane] = sb[wi][lane];
        }
    }
}

// (hi, lo) of a pair of floats, each value being hi + lo to 22 bits
__device__ __forceinline__ void gdn_split(float a, float b, unsigned& hi, unsigned& lo) {
    const __half2 h = __floats2half2_rn(a, b);
    hi = *(const unsigned*)&h;
    lo = gdn_pack(a - __low2float(h), b - __high2float(h));
}
__device__ __forceinline__ void gdn_ld(unsigned* r, const unsigned* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void gdn_ldt(unsigned* r, const unsigned* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void gdn_copy(unsigned* to, const float* from, bool in) {      // else zeros
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"((unsigned)__cvta_generic_to_shared(to)), "l"(from), "r"(in ? 16 : 0));
}
__device__ __forceinline__ void gdn_mma(float* d, const unsigned* a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A warp holds sixteen columns of a head's state in registers, as the tensor cores place both a
// product's right factor and its result: lane l has rows 2 (l & 3) + {0, 1} of every eight, of
// columns l >> 2 and (l >> 2) + 8. K and Q of the sixteen tokens are in shared memory.
#define GDN_W 68                                       // words a row: 128 f16 and 16 bytes of padding
// LO: products to f32 accuracy, each factor in two f16 and three of the four products; else each
// factor once, rounded to f16. The state itself is f32 in both.
template <bool LO>
__device__ __forceinline__ void gdn_run_t(float* state, const float* qkv, const float* coef, float* out, const unsigned* segs,
    int S, int H_k, int H_v, int conv_ch, int slot_floats) {
    const unsigned* seg = segs + 4 * blockIdx.z;
    const int M = (int)(seg[1] - seg[0]), tid = threadIdx.x, wi = tid >> 5, lane = tid & 31, g = lane >> 2, j2 = 2 * (lane & 3);
    const int h = blockIdx.y, hk = h % H_k, col0 = blockIdx.x * 32 + wi * 16;
    // K hi, K lo, Q hi, Q lo, all times 16; without LO K, K of the next sixteen, Q, Q of the next
    __shared__ __align__(16) unsigned sm[4][16 * GDN_W];
    __shared__ __align__(16) float sm1[16][16], sm2[16][16], sgb[32];  // without LO f16, two sixteens each
    __shared__ __align__(16) float sr[2][16][16], sq[2][16][16];
    __shared__ __align__(16) __half sd[2][2][16][16];
    if (M <= 0) return;
    float* sb = state + (long long)seg[2] * slot_floats + (long long)(h * S + col0) * S;
    float st[16][4];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        const float2 a = *(const float2*)(sb + g * S + 8 * i + j2), b = *(const float2*)(sb + (g + 8) * S + 8 * i + j2);
        st[i][0] = a.x; st[i][1] = a.y; st[i][2] = b.x; st[i][3] = b.y;
    }
    qkv += (long long)seg[3] * conv_ch;
    out += (long long)seg[3] * (H_v * S) + h * S + col0;
    coef += (((long long)(seg[3] / 16) + blockIdx.z) * H_v + h) * GDN_COEF;
    // what a sixteen needs from memory, read while the one before runs
    float4 fx[2][8], fm[2]; float2 fv[4]; float fn[2], fgb;
    const int kt = tid >> 2, kq = (tid & 3) * 32;
    auto fetch = [&](int c) {
        const float* cf = coef + (long long)c * H_v * GDN_COEF;
        const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
        const bool in = 16 * c + kt < M;
        const float* row = qkv + (long long)(16 * c + kt) * conv_ch + hk * S + (LO ? kq : kq / 2);
        if (!LO) {
            const int b = c & 1;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                gdn_copy(sm[b] + kt * GDN_W + kq / 2 + 4 * i, row + H_k * S + 4 * i, in);
                gdn_copy(sm[2 + b] + kt * GDN_W + kq / 2 + 4 * i, row + 4 * i, in);
            }
            const int e = 4 * (tid & 31);
            gdn_copy((unsigned*)(tid < 32 ? sm1 : sm2) + 128 * b + e, cf + (tid < 32 ? 0 : 256) + e, true);
            asm volatile("cp.async.commit_group;" ::);
        }
        #pragma unroll
        for (int i = 0; i < (LO ? 8 : 0); i++) {
            fx[0][i] = in ? *(const float4*)(row + H_k * S + 4 * i) : zero;
            fx[1][i] = in ? *(const float4*)(row + 4 * i) : zero;
        }
        if (LO) {
            fn[0] = 16.f * cf[544 + kt]; fn[1] = 16.f * cf[560 + kt];   // keeps lo clear of f16 subnormals
            fm[0] = *(const float4*)(cf + 4 * tid); fm[1] = *(const float4*)(cf + 256 + 4 * tid);
        }
        fgb = cf[512 + lane];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int t = 16 * c + g + 8 * (i & 1);
            fv[i] = t < M ? *(const float2*)(qkv + (long long)t * conv_ch + 2 * H_k * S + h * S + col0 + 8 * (i >> 1) + j2) : make_float2(0.f, 0.f);
        }
    };
    const int nc = (M + 15) / 16;
    fetch(0);
    for (int c = 0; c < nc; c++) {
        const int b = LO ? 0 : c & 1;
        #pragma unroll
        for (int p = 0; p < (LO ? 2 : 0); p++)
            #pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const float4 a = fx[p][i], b = fx[p][i + 1]; const float n = fn[p];
                uint4 hi, lo;
                gdn_split(a.x * n, a.y * n, hi.x, lo.x); gdn_split(a.z * n, a.w * n, hi.y, lo.y);
                gdn_split(b.x * n, b.y * n, hi.z, lo.z); gdn_split(b.z * n, b.w * n, hi.w, lo.w);
                const int at = kt * GDN_W + kq / 2 + 2 * i;
                *(uint4*)(sm[2 * p] + at) = hi; *(uint4*)(sm[2 * p + 1] + at) = lo;
            }
        if (LO) { *(float4*)(&sm1[0][0] + 4 * tid) = fm[0]; *(float4*)(&sm2[0][0] + 4 * tid) = fm[1]; }
        else asm volatile("cp.async.wait_all;" ::);
        if (wi == 0) sgb[lane] = fgb;
        float2 v[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) v[i] = fv[i];
        __syncthreads();
        if (c + 1 < nc) fetch(c + 1);
        // K S and Q S
        float ac[2][2][4];
        #pragma unroll
        for (int i = 0; i < 16; i++) ac[i >> 3][(i >> 2) & 1][i & 3] = 0.f;
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            unsigned a[4][4];
            #pragma unroll
            for (int p = 0; p < 4; p += LO ? 1 : 2) gdn_ld(a[p], sm[p + b] + (lane & 15) * GDN_W + kk * 8 + (lane >> 4) * 4);
            #pragma unroll
            for (int c2 = 0; c2 < 2; c2++) {
                unsigned h0, h1, l0, l1;
                gdn_split(st[2 * kk][2 * c2], st[2 * kk][2 * c2 + 1], h0, l0);
                gdn_split(st[2 * kk + 1][2 * c2], st[2 * kk + 1][2 * c2 + 1], h1, l1);
                #pragma unroll
                for (int p = 0; p < 2; p++) {
                    gdn_mma(ac[p][c2], a[2 * p], h0, h1);
                    if (LO) {
                        gdn_mma(ac[p][c2], a[2 * p + 1], h0, h1);
                        gdn_mma(ac[p][c2], a[2 * p], l0, l1);
                    }
                }
            }
        }
        if (LO) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int t = g + 8 * (i & 1), c2 = i >> 1, o = 2 * (i & 1);
                const float gt = 0.0625f * sgb[t], bt = sgb[16 + t], qt = gt * rsqrtf((float)S);
                *(float2*)&sr[wi][t][8 * c2 + j2] = make_float2(bt * (v[i].x - gt * ac[0][c2][o]), bt * (v[i].y - gt * ac[0][c2][o + 1]));
                *(float2*)&sq[wi][t][8 * c2 + j2] = make_float2(qt * ac[1][c2][o], qt * ac[1][c2][o + 1]);
            }
            __syncwarp();
            {
                const int t = lane & 15, cb = (lane >> 4) * 8;
                float d[8], y[8];
                #pragma unroll
                for (int i = 0; i < 8; i += 4) {
                    const float4 a = *(const float4*)&sq[wi][t][cb + i];
                    y[i] = a.x; y[i + 1] = a.y; y[i + 2] = a.z; y[i + 3] = a.w;
                    d[i] = d[i + 1] = d[i + 2] = d[i + 3] = 0.f;
                }
                #pragma unroll
                for (int s = 0; s < 16; s++) {
                    const float a = sm1[t][s], b = sm2[t][s];
                    #pragma unroll
                    for (int i = 0; i < 8; i += 4) {
                        const float4 r = *(const float4*)&sr[wi][s][cb + i];
                        d[i] = fmaf(a, r.x, d[i]); d[i + 1] = fmaf(a, r.y, d[i + 1]); d[i + 2] = fmaf(a, r.z, d[i + 2]); d[i + 3] = fmaf(a, r.w, d[i + 3]);
                        y[i] = fmaf(b, r.x, y[i]); y[i + 1] = fmaf(b, r.y, y[i + 1]); y[i + 2] = fmaf(b, r.z, y[i + 2]); y[i + 3] = fmaf(b, r.w, y[i + 3]);
                    }
                }
                if (16 * c + t < M) {
                    float* o = out + (long long)(16 * c + t) * (H_v * S) + cb;
                    *(float4*)o = make_float4(y[0], y[1], y[2], y[3]);
                    *(float4*)(o + 4) = make_float4(y[4], y[5], y[6], y[7]);
                }
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    d[i] *= 0.0625f;
                    const __half hi = __float2half_rn(d[i]);
                    sd[wi][0][cb + i][t] = hi;
                    if (LO) sd[wi][1][cb + i][t] = __float2half_rn(d[i] - __half2float(hi));
                }
            }
        } else {
            // both 16 x 16 products on the tensor cores too
            float d[2][4] = {}, y[2][4]; unsigned a1[4], a2[4], r[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int t = g + 8 * (i & 1), c2 = i >> 1, o = 2 * (i & 1);
                const float gt = 0.0625f * sgb[t], bt = sgb[16 + t], qt = gt * rsqrtf((float)S);
                ((unsigned*)sr[wi])[t * 8 + 4 * c2 + (lane & 3)] = gdn_pack(bt * (v[i].x - gt * ac[0][c2][o]), bt * (v[i].y - gt * ac[0][c2][o + 1]));
                y[c2][o] = qt * ac[1][c2][o]; y[c2][o + 1] = qt * ac[1][c2][o + 1];
            }
            __syncwarp();
            gdn_ld(a1, (const unsigned*)sm1 + 128 * b + (lane & 15) * 8 + (lane >> 4) * 4);
            gdn_ld(a2, (const unsigned*)sm2 + 128 * b + (lane & 15) * 8 + (lane >> 4) * 4);
            gdn_ldt(r, (const unsigned*)sr[wi] + (lane & 15) * 8 + (lane >> 4) * 4);
            #pragma unroll
            for (int c2 = 0; c2 < 2; c2++) {
                gdn_mma(d[c2], a1, r[2 * c2], r[2 * c2 + 1]);
                gdn_mma(y[c2], a2, r[2 * c2], r[2 * c2 + 1]);
            }
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int t = g + 8 * (i & 1), c2 = i >> 1, o = 2 * (i & 1);
                if (16 * c + t < M) *(float2*)(out + (long long)(16 * c + t) * (H_v * S) + 8 * c2 + j2) = make_float2(y[c2][o], y[c2][o + 1]);
                sd[wi][0][8 * c2 + j2][t] = __float2half_rn(0.0625f * d[c2][o]);
                sd[wi][0][8 * c2 + j2 + 1][t] = __float2half_rn(0.0625f * d[c2][o + 1]);
            }
        }
        __syncwarp();
        // S <- G S + D' K
        const float g15 = sgb[15];
        #pragma unroll
        for (int i = 0; i < 64; i++) st[i >> 2][i & 3] *= g15;
        unsigned dh[4], dl[4];
        gdn_ld(dh, (const unsigned*)&sd[wi][0][lane & 15][8 * (lane >> 4)]);
        if (LO) gdn_ld(dl, (const unsigned*)&sd[wi][1][lane & 15][8 * (lane >> 4)]);
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            unsigned kh[4], kl[4];
            const int at = ((lane & 7) + 8 * ((lane >> 3) & 1)) * GDN_W + 4 * (i + (lane >> 4));
            gdn_ldt(kh, sm[b] + at); if (LO) gdn_ldt(kl, sm[1] + at);
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                gdn_mma(st[i + e], dh, kh[2 * e], kh[2 * e + 1]);
                if (LO) {
                    gdn_mma(st[i + e], dl, kh[2 * e], kh[2 * e + 1]);
                    gdn_mma(st[i + e], dh, kl[2 * e], kl[2 * e + 1]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        *(float2*)(sb + g * S + 8 * i + j2) = make_float2(st[i][0], st[i][1]);
        *(float2*)(sb + (g + 8) * S + 8 * i + j2) = make_float2(st[i][2], st[i][3]);
    }
}
extern "C" __global__ void __launch_bounds__(64) gdn_run(float* state, const float* qkv, const float* coef, float* out, const unsigned* segs,
    int S, int H_k, int H_v, int conv_ch, int slot_floats) { gdn_run_t<true>(state, qkv, coef, out, segs, S, H_k, H_v, conv_ch, slot_floats); }
extern "C" __global__ void __launch_bounds__(64) gdn_run_h(float* state, const float* qkv, const float* coef, float* out, const unsigned* segs,
    int S, int H_k, int H_v, int conv_ch, int slot_floats) { gdn_run_t<false>(state, qkv, coef, out, segs, S, H_k, H_v, conv_ch, slot_floats); }
"#;

pub const NAMES: &[&str] = &["gdn_ab", "gdn_conv", "gdn_conv_keep", "gdn_prep", "gdn_prep_h", "gdn_run", "gdn_run_h"];
