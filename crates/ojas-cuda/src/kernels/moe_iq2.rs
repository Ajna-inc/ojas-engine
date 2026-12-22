//! MoE expert kernels for every codebook ("i-quant") format, reading the GGUF blocks as they are.
//!
//! The existing `moe_iq` family has IQ4_XS, IQ4_NL and IQ3_S entries only. This family adds the
//! gather kernels for IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S over a STACKED
//! expert tensor (`[experts][rows][blocks]`), driven by a top-k id list, for M tokens at once.
//!
//! The block decoders are the shared walkers from `ojas_core::quant_src`, the same text the
//! native matvecs and the Metal backend use, so a format has one decoder. These kernels use the
//! float-activation path: the weight is decoded to f32 and multiplied by the f32 activation.
//! That is the exact reference mode; an int8 dot-product path would be a separate entry set.
//!
//! Entries, for `<fmt>` in {iq1s, iq1m, iq2xxs, iq2xs, iq2s, iq3xxs, iq3s}:
//!
//! * `moe_gu_<fmt>`: `act[slot][n] = silu(gate) * up`, `slot = token * KSEL + j`, expert
//!   `ids[slot]`. Grid `(ceil(N / 8), M * KSEL)`, 128 threads.
//! * `moe_down_<fmt>`: `x[token][n] += sum_j wgt[slot] * down(expert ids[slot], act[slot])[n]`.
//!   Grid `(ceil(N / 8), M)`, 128 threads.
//! * IQ3_S carries the tag `iq3s_g` (`moe_gu_iq3s_g`, ...): `moe_iq` already owns `moe_gu_iq3s`.
//! * `moe_gu_*` take two trailing scalars after `KSEL`: `float lim` and `uint mode`. `lim <= 1e-6`
//!   is plain SwiGLU (and `mode` is ignored); otherwise the DeepSeek clamped SwiGLU with the
//!   limit from the model config (`swiglu_clamp_exp` for routed experts, `swiglu_clamp_shexp` for
//!   the shared expert, which runs through the same entry with `KSEL = 1`). `mode` 0 clamps the
//!   gate first (`min(g, lim) * sigmoid(min(g, lim)) * clamp(u, -lim, lim)`), `mode` 1 clamps the
//!   activation after (`min(silu(g), lim) * clamp(u, -lim, lim)`): the two formulations of
//!   `ojas_arch::deepseek41_ref::SwigluClamp`.
//! * `*_slots` variants take a byte offset per slot (64-bit) into an arena instead of an id, for
//!   experts streamed into a cache; offsets above 4 GiB are addressed correctly.
//!
//! Buffers come before scalars in every signature (see `nat.rs`).

pub const BODY: &str = r#"
// SwiGLU with the optional clamp (see the module notes). `lim <= 1e-6` is the plain form.
__device__ __forceinline__ float moeg_swiglu(float g, float u, float lim, uint mode) {
    if (lim <= 1e-6f) { return (g / (1.0f + __expf(-g))) * u; }
    float uc = fminf(fmaxf(u, -lim), lim);
    if (mode == 0u) { float gc = fminf(g, lim); return (gc / (1.0f + __expf(-gc))) * uc; }
    return fminf(g / (1.0f + __expf(-g)), lim) * uc;
}

// Rows per warp. Two rows share each activation group held in registers.
#define MOEG_NR 2u

// Gate+up+SwiGLU. GB/UB are the gate and up base pointers for this slot; `_eb` is the bytes of
// one whole expert matrix and `_slot` the (token, top-k) pair, both visible to them.
#define MOEG_GU_BODY(WALK_SUB, BLKB, WPB, SUBS, SUBW, GB, UB) \
    uint _slot = blockIdx.y; \
    uint _warps = blockDim.x >> 5, _warp = threadIdx.x >> 5, lane = threadIdx.x & 31u; \
    uint _row0 = (blockIdx.x * _warps + _warp) * MOEG_NR; \
    if (_row0 >= N) { return; } \
    uint nb = K / (WPB); \
    QU64 _eb = (QU64)N * (QU64)nb * (BLKB); \
    QG uchar* _gb = (GB); QG uchar* _ub = (UB); \
    const float* _x = x + (QU64)(_slot / KSEL) * (QU64)K; \
    uint _tot = nb * (SUBS); \
    float _gs[MOEG_NR], _us[MOEG_NR]; \
    QUNROLL for (uint _r = 0u; _r < MOEG_NR; _r++) { _gs[_r] = 0.0f; _us[_r] = 0.0f; } \
    float _yl[SUBW]; \
    for (uint _t = lane; _t < _tot; _t += 32u) { \
        uint _blk = _t / (SUBS), _il = _t % (SUBS); \
        uint _cb = _blk * (WPB) + _il * (SUBW); \
        QUNROLL for (uint _i = 0u; _i < (SUBW); _i++) { _yl[_i] = _x[_cb + _i]; } \
        QUNROLL for (uint _r = 0u; _r < MOEG_NR; _r++) { \
            if (_row0 + _r >= N) { break; } \
            QG uchar* _gw = _gb + (QU64)(_row0 + _r) * (QU64)nb * (BLKB); \
            QG uchar* _uw = _ub + (QU64)(_row0 + _r) * (QU64)nb * (BLKB); \
            WALK_SUB(_gw, _blk, _il, _gs[_r] += _v * _yl[_sub];) \
            WALK_SUB(_uw, _blk, _il, _us[_r] += _v * _yl[_sub];) \
        } \
    } \
    QUNROLL for (uint _r = 0u; _r < MOEG_NR; _r++) { \
        float _g = warp_sum(_gs[_r]), _u = warp_sum(_us[_r]); \
        if (lane == 0u && _row0 + _r < N) \
            act[(QU64)_slot * (QU64)N + _row0 + _r] = moeg_swiglu(_g, _u, lim, mode); \
    }

// Down projection with the routing weight folded in. DB is the down base pointer for slot
// `_slot`, which the macro advances through `j`.
#define MOEG_DOWN_BODY(WALK_SUB, BLKB, WPB, SUBS, SUBW, DB) \
    uint _tok = blockIdx.y; \
    uint _warps = blockDim.x >> 5, _warp = threadIdx.x >> 5, lane = threadIdx.x & 31u; \
    uint _row0 = (blockIdx.x * _warps + _warp) * MOEG_NR; \
    if (_row0 >= N) { return; } \
    uint nb = K / (WPB); \
    QU64 _eb = (QU64)N * (QU64)nb * (BLKB); \
    uint _tot = nb * (SUBS); \
    float _sf[MOEG_NR]; \
    QUNROLL for (uint _r = 0u; _r < MOEG_NR; _r++) { _sf[_r] = 0.0f; } \
    float _yl[SUBW]; \
    for (uint _j = 0u; _j < KSEL; _j++) { \
        uint _slot = _tok * KSEL + _j; \
        QG uchar* _db = (DB); \
        const float* _x = act + (QU64)_slot * (QU64)K; \
        float _wj = wgt[_slot]; \
        for (uint _t = lane; _t < _tot; _t += 32u) { \
            uint _blk = _t / (SUBS), _il = _t % (SUBS); \
            uint _cb = _blk * (WPB) + _il * (SUBW); \
            QUNROLL for (uint _i = 0u; _i < (SUBW); _i++) { _yl[_i] = _x[_cb + _i]; } \
            QUNROLL for (uint _r = 0u; _r < MOEG_NR; _r++) { \
                if (_row0 + _r >= N) { break; } \
                QG uchar* _dw = _db + (QU64)(_row0 + _r) * (QU64)nb * (BLKB); \
                WALK_SUB(_dw, _blk, _il, _sf[_r] += _wj * (_v * _yl[_sub]);) \
            } \
        } \
    } \
    QUNROLL for (uint _r = 0u; _r < MOEG_NR; _r++) { \
        float _a = warp_sum(_sf[_r]); \
        if (lane == 0u && _row0 + _r < N) x[(QU64)_tok * (QU64)N + _row0 + _r] += _a; \
    }

#define MOEG_ENTRIES(TAG, WALKER, BLKB, WPB, SUBS, SUBW) \
extern "C" __global__ void moe_gu_##TAG(const float* x, const uchar* wg, const uchar* wu, \
        float* act, const uint* ids, uint K, uint N, uint KSEL, float lim, uint mode) { \
    MOEG_GU_BODY(WALKER##_SUB, BLKB, WPB, SUBS, SUBW, \
        wg + (QU64)ids[_slot] * _eb, wu + (QU64)ids[_slot] * _eb) \
} \
extern "C" __global__ void moe_gu_##TAG##_slots(const float* x, const uchar* arena_g, \
        const uchar* arena_u, float* act, const QU64* off_g, const QU64* off_u, \
        uint K, uint N, uint KSEL, float lim, uint mode) { \
    MOEG_GU_BODY(WALKER##_SUB, BLKB, WPB, SUBS, SUBW, \
        arena_g + off_g[_slot], arena_u + off_u[_slot]) \
} \
extern "C" __global__ void moe_down_##TAG(const float* act, const uchar* wd, float* x, \
        const uint* ids, const float* wgt, uint K, uint N, uint KSEL) { \
    MOEG_DOWN_BODY(WALKER##_SUB, BLKB, WPB, SUBS, SUBW, wd + (QU64)ids[_slot] * _eb) \
} \
extern "C" __global__ void moe_down_##TAG##_slots(const float* act, const uchar* arena, float* x, \
        const QU64* off_d, const float* wgt, uint K, uint N, uint KSEL) { \
    MOEG_DOWN_BODY(WALKER##_SUB, BLKB, WPB, SUBS, SUBW, arena + off_d[_slot]) \
}

MOEG_ENTRIES(iq1s,   IQ1S,   50u,  256u, 8u, 32u)
MOEG_ENTRIES(iq1m,   IQ1M,   56u,  256u, 8u, 32u)
MOEG_ENTRIES(iq2xxs, IQ2XXS, 66u,  256u, 8u, 32u)
MOEG_ENTRIES(iq2xs,  IQ2XS,  74u,  256u, 8u, 32u)
MOEG_ENTRIES(iq2s,   IQ2S,   82u,  256u, 8u, 32u)
MOEG_ENTRIES(iq3xxs, IQ3XXS, 98u,  256u, 8u, 32u)
MOEG_ENTRIES(iq3s_g, IQ3S,   110u, 256u, 8u, 32u)
"#;

/// Canonical entry names registered from this family.
pub const NAMES: &[&str] = &[
    "moe_gu_iq1s", "moe_gu_iq1s_slots", "moe_down_iq1s", "moe_down_iq1s_slots",
    "moe_gu_iq1m", "moe_gu_iq1m_slots", "moe_down_iq1m", "moe_down_iq1m_slots",
    "moe_gu_iq2xxs", "moe_gu_iq2xxs_slots", "moe_down_iq2xxs", "moe_down_iq2xxs_slots",
    "moe_gu_iq2xs", "moe_gu_iq2xs_slots", "moe_down_iq2xs", "moe_down_iq2xs_slots",
    "moe_gu_iq2s", "moe_gu_iq2s_slots", "moe_down_iq2s", "moe_down_iq2s_slots",
    "moe_gu_iq3xxs", "moe_gu_iq3xxs_slots", "moe_down_iq3xxs", "moe_down_iq3xxs_slots",
    "moe_gu_iq3s_g", "moe_gu_iq3s_g_slots", "moe_down_iq3s_g", "moe_down_iq3s_g_slots",
];
