/*
 * SubFP4 v0.7.2 Zero-Spill Multi-Arch Universal HEAD_DIM {64, 128, 256} 1M-Context E8-KV Engine
 * (subfp4_e8_kv_sm120.cu)
 * =============================================================================================
 * Production sm_80..sm_121 E8-KV engine supporting native 1,048,576-token (1M) context and
 * universal head dimensions HEAD_DIM in {64, 128, 256}:
 *   1. Collision-free scheduler-assigned (req_slot, req_epoch) side state with 64-token
 *      circular recent ring, monotonic epoch invalidation, and b0-keyed GPU APC prefix roots.
 *   2. Flattened Split-K scratch through c=16 (max(B * S(B)) <= 792) with C-ABI overflow guard.
 *   3. Three zero-spill compressed KV modes across HEAD_DIM in {64, 128, 256} (16-tok sub-blocks,
 *      every section offset and page size strictly 16-byte aligned):
 *        - D=64  (H_64 RHT):
 *            MODE 0 (e8_k4v2):             54 B/head/tok,   864 B/sub-block
 *            MODE 1 (e8_k2v2_qjl):         44 B/head/tok,   704 B/sub-block
 *            MODE 2 (k2v2_e8_centered_gt): 34 B/head/tok,   544 B/sub-block (2.1250 bpw)
 *        - D=128 (H_128 RHT — 100% BIT-IDENTICAL to certified v0.7.0 layout):
 *            MODE 0 (e8_k4v2):            106 B/head/tok, 1,696 B/sub-block (3.3125 bpw)
 *            MODE 1 (e8_k2v2_qjl):         84 B/head/tok, 1,344 B/sub-block (2.6250 bpw)
 *            MODE 2 (k2v2_e8_centered_gt): 68 B/head/tok, 1,088 B/sub-block (2.1250 bpw)
 *        - D=256 (block-diagonal 2xH_128 RHT — exact 2x128 half-pages, exact involution):
 *            MODE 0 (e8_k4v2):            212 B/head/tok, 3,392 B/sub-block (3.3125 bpw)
 *            MODE 1 (e8_k2v2_qjl):        168 B/head/tok, 2,688 B/sub-block (2.6250 bpw)
 *            MODE 2 (k2v2_e8_centered_gt):136 B/head/tok, 2,176 B/sub-block (2.1250 bpw)
 *   4. Rotated-space dequantization & online RHT (H_64 / H_128 / 2xH_128) for GQA-native
 *      Triton FlashAttention prefill (zero repeat_interleave, zero inverse RHT on K/V).
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "e8_lut_const.cuh"
#include "subfp4_fp4_compat.cuh"

namespace subfp4_e8kv {

static constexpr int BLOCK_SIZE = 16;
static constexpr int HEAD_DIM = 128; // Default / legacy D=128 constant
static constexpr int PAGE_BYTES_K4V2 = 1696;
static constexpr int PAGE_BYTES_K2V2_QJL = 1344;
static constexpr int PAGE_BYTES_K2V2_GT = 1088;
static constexpr int SINK_TOKENS = 4;
static constexpr int RECENT_TOKENS = 64;
static constexpr int MU_START_POS = 4;
static constexpr int MU_END_POS = 128; // Aligned to --block-size 128 for atomic block-0 APC prefix roots
static constexpr int CTRL_STRIDE = 32; // 32 * 4 = 128 B exact per slot per layer

static constexpr int CTRL_EPOCH = 0;
static constexpr int CTRL_MU_COUNT = 1;
static constexpr int CTRL_MU_VALID = 2;
static constexpr int CTRL_SINK_MASK = 3;
static constexpr int CTRL_RING_LO = 4;
static constexpr int CTRL_RING_HI = 5;
static constexpr int CTRL_OWNED_B0 = 6;

static constexpr int PROOT_CTRL_STRIDE = 4; // 4 * 4 = 16 B exact per prefix root per layer
static constexpr int PROOT_MU_COUNT = 0;
static constexpr int PROOT_MU_VALID = 1;
static constexpr int PROOT_SINK_MASK = 2;
static constexpr int PROOT_FLAGS = 3;
static constexpr int PROOT_FLAG_READY = 1;

static constexpr float E8_OPT_DIV = 1.03f;
static constexpr float INV_SQRT64 = 0.125f;
static constexpr float INV_SQRT128 = 0.08838834764831845f;
static constexpr float QJL_COEFF_64 = 0.019583039168639096f;  // sqrt(pi / 2) / 64.0
static constexpr float QJL_COEFF_128 = 0.009791519584319548f; // sqrt(pi / 2) / 128.0
static constexpr float LOG2E_F = 1.4426950408889634f;

template <int HEAD_DIM_T>
__device__ __host__ __forceinline__ constexpr int seg_dim_for_hd() {
    return (HEAD_DIM_T == 64) ? 64 : 128;
}

template <int HEAD_DIM_T>
__device__ __host__ __forceinline__ constexpr int num_segs_for_hd() {
    return (HEAD_DIM_T == 256) ? 2 : 1;
}

template <int MODE, int SEG_DIM>
__device__ __host__ __forceinline__ constexpr int seg_page_bytes_for_mode() {
    if constexpr (SEG_DIM == 64) {
        if constexpr (MODE == 0) return 864;       // 16 * (32 + 4 + 16 + 2)  = 16 * 54
        else if constexpr (MODE == 1) return 704;  // 16 * (16 + 8 + 1 + 1 + 16 + 2) = 16 * 44
        else return 544;                           // 16 * (16 + 1 + 16 + 1)  = 16 * 34
    } else {
        if constexpr (MODE == 0) return PAGE_BYTES_K4V2;      // 1696 = 16 * 106 (bit-identical v0.7.0)
        else if constexpr (MODE == 1) return PAGE_BYTES_K2V2_QJL; // 1344 = 16 * 84
        else return PAGE_BYTES_K2V2_GT;                       // 1088 = 16 * 68
    }
}

template <int MODE, int HEAD_DIM_T>
__device__ __host__ __forceinline__ constexpr int page_bytes_for_mode_hd() {
    return num_segs_for_hd<HEAD_DIM_T>() * seg_page_bytes_for_mode<MODE, seg_dim_for_hd<HEAD_DIM_T>()>();
}

template <int MODE, int SEG_DIM>
__device__ __host__ __forceinline__ constexpr int k_sf_off_for_mode() {
    if constexpr (SEG_DIM == 64) {
        if constexpr (MODE == 0) return 512;
        else if constexpr (MODE == 1) return 384;
        else return 256;
    } else {
        if constexpr (MODE == 0) return 1024;
        else if constexpr (MODE == 1) return 768;
        else return 512;
    }
}

template <int SEG_DIM>
__device__ __host__ __forceinline__ constexpr int k_qjl_off_for_seg() {
    return (SEG_DIM == 64) ? 256 : 512;
}

template <int SEG_DIM>
__device__ __host__ __forceinline__ constexpr int k_gam_off_for_seg() {
    return (SEG_DIM == 64) ? 400 : 784;
}

template <int MODE, int SEG_DIM>
__device__ __host__ __forceinline__ constexpr int v_e8_off_for_mode() {
    if constexpr (SEG_DIM == 64) {
        if constexpr (MODE == 0) return 576;
        else if constexpr (MODE == 1) return 416;
        else return 272;
    } else {
        if constexpr (MODE == 0) return 1152;
        else if constexpr (MODE == 1) return 800;
        else return 544;
    }
}

template <int MODE, int SEG_DIM>
__device__ __host__ __forceinline__ constexpr int v_sf_off_for_mode() {
    if constexpr (SEG_DIM == 64) {
        if constexpr (MODE == 0) return 832;
        else if constexpr (MODE == 1) return 672;
        else return 528;
    } else {
        if constexpr (MODE == 0) return 1664;
        else if constexpr (MODE == 1) return 1312;
        else return 1056;
    }
}

template <int SEG_DIM>
__device__ __host__ __forceinline__ constexpr float qjl_coeff_for_seg() {
    return (SEG_DIM == 64) ? QJL_COEFF_64 : QJL_COEFF_128;
}

template <int HEAD_DIM_T>
struct LaunchCfg {
    static constexpr int DECODE_MIN_BLOCKS = (HEAD_DIM_T == 256) ? 2 : 3;
    static constexpr int REDUCE_THREADS = (HEAD_DIM_T == 64) ? 128 : 256;
};

// =============================================================================
// PART 0: Zero-SFU E8 Unpack, Multi-Arch FP4/FP8 Shims, & Butterfly `H_64`/`H_128`
// =============================================================================

__device__ __forceinline__ uint32_t decode_e8_e2m1_2kb(const uint32_t * __restrict__ s_tbl, uint32_t code) {
    uint32_t is_m1 = code & 0x8000u;
    uint32_t idx0  = is_m1 ? (code >> 7)            : (code & 0xFFu);
    uint32_t idx1  = is_m1 ? (512u | (code & 0xFu)) : (code >> 8);
    uint32_t t0    = s_tbl[idx0];
    uint32_t t1    = s_tbl[idx1];
    uint32_t w0    = t0 ^ (t1 & 0x80000000u) ^ (t1 << 16);
    uint32_t w1    = __funnelshift_l(t0, t0, (code >> 2) & 28u) ^ t1;
    return is_m1 ? w1 : w0;
}

__device__ __forceinline__ __nv_bfloat162 u32_to_bf162(uint32_t u) {
    __nv_bfloat162 b;
    memcpy(&b, &u, 4);
    return b;
}

__device__ __forceinline__ float2 e2m1x2_to_f2_hw(uint32_t byte8) {
    return __half22float2(subfp4_compat::e2m1x2_to_half2(byte8));
}

__device__ __forceinline__ __half2 ue4m3_to_h2(uint8_t b) {
    uint8_t u7 = b & 0x7Fu;
    if (u7 == 0x7Fu) return __float2half2_rn(0.0f);
    return __half2half2(subfp4_compat::ue4m3_to_half(u7));
}

__device__ __forceinline__ __half2 f16_bits_to_clamped_h2(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, 2);
    float f = __half2float(h);
    if (!isfinite(f)) f = 0.0f;
    f = fminf(fmaxf(f, -10917.0f), 10917.0f);
    return __half2half2(__float2half_rn(f));
}

__device__ __forceinline__ uint4 unpack_u32_8e2m1_to_h2x4(uint32_t u, __half2 sc_h2) {
    __half2 h0 = __hmul2(subfp4_compat::e2m1x2_to_half2(u & 0xFFu),         sc_h2);
    __half2 h1 = __hmul2(subfp4_compat::e2m1x2_to_half2((u >> 8) & 0xFFu),  sc_h2);
    __half2 h2 = __hmul2(subfp4_compat::e2m1x2_to_half2((u >> 16) & 0xFFu), sc_h2);
    __half2 h3 = __hmul2(subfp4_compat::e2m1x2_to_half2((u >> 24) & 0xFFu), sc_h2);
    uint4 out;
    memcpy(&out.x, &h0, 4); memcpy(&out.y, &h1, 4);
    memcpy(&out.z, &h2, 4); memcpy(&out.w, &h3, 4);
    return out;
}

__device__ __forceinline__ uint4 qjl_nbyte_to_h2x4(uint32_t nb8) {
    uint4 zh4;
    zh4.x = 0x3C003C00u | ((nb8 & 0x01u) << 15) | ((nb8 & 0x02u) << 30);
    zh4.y = 0x3C003C00u | ((nb8 & 0x04u) << 13) | ((nb8 & 0x08u) << 28);
    zh4.z = 0x3C003C00u | ((nb8 & 0x10u) << 11) | ((nb8 & 0x20u) << 26);
    zh4.w = 0x3C003C00u | ((nb8 & 0x40u) <<  9) | ((nb8 & 0x80u) << 24);
    return zh4;
}

__device__ __forceinline__ void unpack_u32_8e2m1_scaled(uint32_t u, float scale, float out[8]) {
    float2 p0 = e2m1x2_to_f2_hw(u);
    float2 p1 = e2m1x2_to_f2_hw(u >> 8);
    float2 p2 = e2m1x2_to_f2_hw(u >> 16);
    float2 p3 = e2m1x2_to_f2_hw(u >> 24);
    out[0] = p0.x * scale; out[1] = p0.y * scale;
    out[2] = p1.x * scale; out[3] = p1.y * scale;
    out[4] = p2.x * scale; out[5] = p2.y * scale;
    out[6] = p3.x * scale; out[7] = p3.y * scale;
}

__device__ __forceinline__ float ue4m3_to_float(uint8_t b) {
    return subfp4_compat::ue4m3_to_float(b);
}

__device__ __forceinline__ uint8_t float_to_ue4m3_clamped(float val, bool is_zero) {
    if (is_zero || !(val > 0.0f)) return 0u;
    float c = fminf(fmaxf(val, 0.001953125f), 448.0f);
    return subfp4_compat::float_to_e4m3_satfinite(c) & 0x7Fu;
}

__device__ __forceinline__ uint16_t float_to_f16_bits(float val, bool is_zero) {
    if (is_zero || !(val > 0.0f)) return 0u;
    float c = fminf(fmaxf(val, 1e-7f), 65504.0f);
    __half h = __float2half_rn(c);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits & 0x7FFFu;
}

__device__ __forceinline__ float f16_bits_to_float(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, 2);
    return __half2float(h);
}

__device__ __forceinline__ float sanitize_f32(float x) {
    if (!isfinite(x)) return (isnan(x) ? 0.0f : (x > 0.0f ? 65504.0f : -65504.0f));
    return x;
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16 * __restrict__ ptr, float v[8]) {
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    float2 f0 = __bfloat1622float2(u32_to_bf162(raw.x));
    float2 f1 = __bfloat1622float2(u32_to_bf162(raw.y));
    float2 f2 = __bfloat1622float2(u32_to_bf162(raw.z));
    float2 f3 = __bfloat1622float2(u32_to_bf162(raw.w));
    v[0] = sanitize_f32(f0.x); v[1] = sanitize_f32(f0.y);
    v[2] = sanitize_f32(f1.x); v[3] = sanitize_f32(f1.y);
    v[4] = sanitize_f32(f2.x); v[5] = sanitize_f32(f2.y);
    v[6] = sanitize_f32(f3.x); v[7] = sanitize_f32(f3.y);
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16 * __restrict__ ptr, const float v[8]) {
    uint4 out4;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
    memcpy(&out4.x, &b0, 4); memcpy(&out4.y, &b1, 4);
    memcpy(&out4.z, &b2, 4); memcpy(&out4.w, &b3, 4);
    *reinterpret_cast<uint4*>(ptr) = out4;
}

__device__ __forceinline__ uint32_t quarterwarp_mask() {
    return 0xFFu << (threadIdx.x & 24);
}

__device__ __forceinline__ uint32_t halfwarp_mask() {
    return (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
}

template <int SEG_DIM>
__device__ __forceinline__ uint32_t seg_mask() {
    if constexpr (SEG_DIM == 64) return quarterwarp_mask();
    else return halfwarp_mask();
}

__device__ __forceinline__ void fwht8_inreg(float v[8]) {
    float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3], a4 = v[4], a5 = v[5], a6 = v[6], a7 = v[7];
    v[0] = a0 + a1; v[1] = a0 - a1;
    v[2] = a2 + a3; v[3] = a2 - a3;
    v[4] = a4 + a5; v[5] = a4 - a5;
    v[6] = a6 + a7; v[7] = a6 - a7;
    a0 = v[0]; a1 = v[1]; a2 = v[2]; a3 = v[3]; a4 = v[4]; a5 = v[5]; a6 = v[6]; a7 = v[7];
    v[0] = a0 + a2; v[2] = a0 - a2;
    v[1] = a1 + a3; v[3] = a1 - a3;
    v[4] = a4 + a6; v[6] = a4 - a6;
    v[5] = a5 + a7; v[7] = a5 - a7;
    a0 = v[0]; a1 = v[1]; a2 = v[2]; a3 = v[3]; a4 = v[4]; a5 = v[5]; a6 = v[6]; a7 = v[7];
    v[0] = a0 + a4; v[4] = a0 - a4;
    v[1] = a1 + a5; v[5] = a1 - a5;
    v[2] = a2 + a6; v[6] = a2 - a6;
    v[3] = a3 + a7; v[7] = a3 - a7;
}

__device__ __forceinline__ void rht64_quarterwarp8(float v[8], int sub8) {
    uint32_t qmask = quarterwarp_mask();
    fwht8_inreg(v);
    #pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1) {
        float sgn = (sub8 & mask) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor_sync(qmask, v[i], mask, 8);
            v[i] = peer + sgn * v[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= INV_SQRT64;
}

__device__ __forceinline__ void rht128_halfwarp8(float v[8], int sub16) {
    uint32_t hmask = halfwarp_mask();
    fwht8_inreg(v);
    #pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        float sgn = (sub16 & mask) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor_sync(hmask, v[i], mask, 16);
            v[i] = peer + sgn * v[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= INV_SQRT128;
}

template <int SEG_DIM>
__device__ __forceinline__ void rht_seg8(float v[8], int sub_lane) {
    if constexpr (SEG_DIM == 64) rht64_quarterwarp8(v, sub_lane);
    else rht128_halfwarp8(v, sub_lane);
}

__device__ __forceinline__ float quarterwarp_sum(float x) {
    uint32_t qmask = quarterwarp_mask();
    x += __shfl_xor_sync(qmask, x, 1, 8);
    x += __shfl_xor_sync(qmask, x, 2, 8);
    x += __shfl_xor_sync(qmask, x, 4, 8);
    return x;
}

__device__ __forceinline__ float halfwarp_sum(float x) {
    uint32_t hmask = halfwarp_mask();
    x += __shfl_xor_sync(hmask, x, 1, 16);
    x += __shfl_xor_sync(hmask, x, 2, 16);
    x += __shfl_xor_sync(hmask, x, 4, 16);
    x += __shfl_xor_sync(hmask, x, 8, 16);
    return x;
}

template <int SEG_DIM>
__device__ __forceinline__ float seg_sum(float x) {
    if constexpr (SEG_DIM == 64) return quarterwarp_sum(x);
    else return halfwarp_sum(x);
}

__device__ __forceinline__ bool lookup_m1_code(
    const uint32_t * __restrict__ m1_keys,
    const uint16_t * __restrict__ m1_codes,
    int n_keys,
    uint32_t key,
    uint16_t &out_code
) {
    int lo = 0, hi = n_keys - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (__ldg(&m1_keys[mid]) < key) lo = mid + 1;
        else hi = mid;
    }
    if (__ldg(&m1_keys[lo]) == key) {
        out_code = __ldg(&m1_codes[lo]);
        return true;
    }
    return false;
}

template <int SEG_DIM>
__device__ __forceinline__ uint16_t e8_encode_seg_exact(
    const float v[8],
    float inv_s,
    const uint32_t * __restrict__ s_tbl,
    const uint32_t * __restrict__ m1_keys,
    const uint16_t * __restrict__ m1_codes,
    int n_keys,
    int sub_lane
) {
    constexpr int WIDTH = (SEG_DIM == 64) ? 8 : 16;
    constexpr int BASES_PER_LANE = 256 / WIDTH; // 32 (D=64) or 16 (D=128/256)

    int sum_q2 = 0;
    int best_k0 = 0;
    float best_d0 = 1e30f;
    float best_alt0 = 0.5f;
    float d0 = 0.0f;
    uint32_t c0 = 0u;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float xj = v[j] * inv_s;
        float ax = fabsf(xj);
        float qj = (xj >= 0.0f) ? ((ax >= 1.0f) ? 1.5f : 0.5f)
                                : ((ax >= 1.0f) ? -1.5f : -0.5f);
        float diff = xj - qj;
        d0 += diff * diff;
        sum_q2 += static_cast<int>(rintf(qj * 2.0f));
        if (j < 7) {
            if (ax >= 1.0f) c0 |= (1u << (2 * j));
            if (xj < 0.0f)  c0 |= (1u << (2 * j + 1));
        } else {
            if (ax >= 1.0f) c0 |= (1u << 14);
        }
        float qa;
        if (qj == 1.5f)        qa = 0.5f;
        else if (qj == -1.5f)  qa = -0.5f;
        else if (qj == 0.5f)   qa = (xj >= 0.5f) ? 1.5f : -0.5f;
        else                   qa = (xj <= -0.5f) ? -1.5f : 0.5f;
        float da = (xj - qa) * (xj - qa) - diff * diff;
        if (da < best_d0) {
            best_d0 = da;
            best_k0 = j;
            best_alt0 = qa;
        }
    }
    if ((sum_q2 & 3) != 0) {
        d0 += best_d0;
        if (best_k0 < 7) {
            c0 &= ~(3u << (2 * best_k0));
            if (fabsf(best_alt0) > 1.0f) c0 |= (1u << (2 * best_k0));
            if (best_alt0 < 0.0f)        c0 |= (1u << (2 * best_k0 + 1));
        } else {
            c0 &= ~(1u << 14);
            if (fabsf(best_alt0) > 1.0f) c0 |= (1u << 14);
        }
    }

    int parity = 0;
    int best_k1 = 0;
    float best_dc1 = 1e30f;
    int best_alt1_i = 0;
    float d1 = 0.0f;
    uint32_t key = 0u;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float xj = v[j] * inv_s;
        float qe = (xj <= -1.0f) ? -2.0f : ((xj >= 1.0f) ? 2.0f : 0.0f);
        float ce = (xj - qe) * (xj - qe);
        float qo = (xj >= 0.0f) ? 1.0f : -1.0f;
        float co = (xj - qo) * (xj - qo);

        bool use_o = (co < ce);
        float qj = use_o ? qo : qe;
        float qa = use_o ? qe : qo;
        int qj_i = static_cast<int>(rintf(qj));
        int qa_i = static_cast<int>(rintf(qa));
        d1 += use_o ? co : ce;
        parity ^= (qj_i & 1);
        key |= (static_cast<uint32_t>(qj_i + 8) & 0xFu) << (4 * j);

        float dc = fabsf(co - ce);
        if (dc < best_dc1) {
            best_dc1 = dc;
            best_k1 = j;
            best_alt1_i = qa_i;
        }
    }
    if (parity != 0) {
        d1 += best_dc1;
        key &= ~(0xFu << (4 * best_k1));
        key |= (static_cast<uint32_t>(best_alt1_i + 8) & 0xFu) << (4 * best_k1);
    }

    uint16_t code_win = static_cast<uint16_t>(c0);
    bool missed = false;
    if (d1 < d0) {
        uint16_t code1 = 0;
        if (lookup_m1_code(m1_keys, m1_codes, n_keys, key, code1)) {
            code_win = code1;
        } else {
            missed = true;
        }
    }

    uint32_t gmask = seg_mask<SEG_DIM>();
    uint32_t miss_bits = __ballot_sync(gmask, missed);
    uint32_t local_mask = (SEG_DIM == 64)
        ? ((miss_bits >> (threadIdx.x & 24)) & 0xFFu)
        : ((miss_bits >> (threadIdx.x & 16)) & 0xFFFFu);

    #pragma unroll 1
    while (local_mask != 0u) {
        int m_lane = __ffs(local_mask) - 1;
        local_mask &= (local_mask - 1u);

        float xm0 = __shfl_sync(gmask, v[0] * inv_s, m_lane, WIDTH);
        float xm1 = __shfl_sync(gmask, v[1] * inv_s, m_lane, WIDTH);
        float xm2 = __shfl_sync(gmask, v[2] * inv_s, m_lane, WIDTH);
        float xm3 = __shfl_sync(gmask, v[3] * inv_s, m_lane, WIDTH);
        float xm4 = __shfl_sync(gmask, v[4] * inv_s, m_lane, WIDTH);
        float xm5 = __shfl_sync(gmask, v[5] * inv_s, m_lane, WIDTH);
        float xm6 = __shfl_sync(gmask, v[6] * inv_s, m_lane, WIDTH);
        float xm7 = __shfl_sync(gmask, v[7] * inv_s, m_lane, WIDTH);

        float best_sc = -1e30f;
        uint32_t best_c = 0x8000u;

        #pragma unroll 1
        for (int bi = 0; bi < BASES_PER_LANE; ++bi) {
            int bid = sub_lane * BASES_PER_LANE + bi;
            uint32_t u = s_tbl[256 + bid];
            float2 f0 = e2m1x2_to_f2_hw(u);
            float2 f1 = e2m1x2_to_f2_hw(u >> 8);
            float2 f2 = e2m1x2_to_f2_hw(u >> 16);
            float2 f3 = e2m1x2_to_f2_hw(u >> 24);
            float b0 = f0.x, b1 = f0.y, b2 = f1.x, b3 = f1.y;
            float b4 = f2.x, b5 = f2.y, b6 = f3.x, b7 = f3.y;
            float bn2 = b0*b0 + b1*b1 + b2*b2 + b3*b3 + b4*b4 + b5*b5 + b6*b6 + b7*b7;

            #pragma unroll 1
            for (int rot = 0; rot < 8; ++rot) {
                float p0 = xm0*b0, p1 = xm1*b1, p2 = xm2*b2, p3 = xm3*b3;
                float p4 = xm4*b4, p5 = xm5*b5, p6 = xm6*b6, p7 = xm7*b7;
                float t0 = p0 + p1, t1 = p0 - p1, t2 = p2 + p3, t3 = p2 - p3;
                float t4 = p4 + p5, t5 = p4 - p5, t6 = p6 + p7, t7 = p6 - p7;
                float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
                float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;
                float h0 = u0 + u4, h1 = u1 + u5, h2 = u2 + u6, h3 = u3 + u7;
                float h4 = u0 - u4, h5 = u1 - u5, h6 = u2 - u6, h7 = u3 - u7;

                float bh = h0, ma = fabsf(h0);
                uint32_t bk = 0u;
                float a;
                a = fabsf(h1); if (a > ma) { ma = a; bh = h1; bk = 1u; }
                a = fabsf(h2); if (a > ma) { ma = a; bh = h2; bk = 2u; }
                a = fabsf(h3); if (a > ma) { ma = a; bh = h3; bk = 3u; }
                a = fabsf(h4); if (a > ma) { ma = a; bh = h4; bk = 4u; }
                a = fabsf(h5); if (a > ma) { ma = a; bh = h5; bk = 5u; }
                a = fabsf(h6); if (a > ma) { ma = a; bh = h6; bk = 6u; }
                a = fabsf(h7); if (a > ma) { ma = a; bh = h7; bk = 7u; }

                float sc = 2.0f * ma - bn2;
                if (sc > best_sc) {
                    best_sc = sc;
                    uint32_t s4 = (bk << 1) | ((bh < 0.0f) ? 1u : 0u);
                    best_c = 0x8000u | (static_cast<uint32_t>(bid) << 7) | (static_cast<uint32_t>(rot) << 4) | s4;
                }
                float tmp = b7; b7 = b6; b6 = b5; b5 = b4; b4 = b3; b3 = b2; b2 = b1; b1 = b0; b0 = tmp;
            }
        }

        #pragma unroll
        for (int mask = (WIDTH >> 1); mask >= 1; mask >>= 1) {
            float peer_sc = __shfl_xor_sync(gmask, best_sc, mask, WIDTH);
            uint32_t peer_c = __shfl_xor_sync(gmask, best_c, mask, WIDTH);
            if (peer_sc > best_sc) {
                best_sc = peer_sc;
                best_c = peer_c;
            }
        }

        if (sub_lane == m_lane) {
            float x_n2 = xm0*xm0 + xm1*xm1 + xm2*xm2 + xm3*xm3 + xm4*xm4 + xm5*xm5 + xm6*xm6 + xm7*xm7;
            float d1_exact = x_n2 - best_sc;
            code_win = (d1_exact < d0) ? static_cast<uint16_t>(best_c) : static_cast<uint16_t>(c0);
        }
    }
    return code_win;
}

// =============================================================================
// KERNEL 0A: Collision-Free GPU Token Metadata Builder (CUDA-Graph Safe!)
// =============================================================================
__global__ void __launch_bounds__(128, 4)
e8_kv_build_tok_meta_kernel(
    const int32_t * __restrict__ q_start_loc,   // [num_seqs + 1]
    const int32_t * __restrict__ seq_lens,      // [num_seqs]
    const int32_t * __restrict__ req_slots,     // [num_seqs]
    const int32_t * __restrict__ req_epochs,    // [num_seqs]
    int32_t * __restrict__ tok_pos,             // [num_tokens]
    int32_t * __restrict__ tok_req_slot,        // [num_tokens]
    int32_t * __restrict__ tok_req_epoch,       // [num_tokens]
    int32_t * __restrict__ tok_seq_len          // [num_tokens]
) {
    int seq_i = blockIdx.x;
    int tok0 = q_start_loc[seq_i];
    int tok1 = q_start_loc[seq_i + 1];
    int n_new = tok1 - tok0;
    int slen = seq_lens[seq_i];
    if (n_new <= 0 || slen <= 0) return;
    int pos0 = slen - n_new;
    int r_slot = req_slots[seq_i];
    int r_ep   = req_epochs[seq_i];
    for (int t = tok0 + threadIdx.x; t < tok1; t += blockDim.x) {
        tok_pos[t]       = pos0 + (t - tok0);
        tok_req_slot[t]  = r_slot;
        tok_req_epoch[t] = r_ep;
        tok_seq_len[t]   = slen;
    }
}

// =============================================================================
// KERNEL 0B: Collision-Free Control State, `mu_buf` Updater, & APC `b0` Prefix-Root Hydrator
// =============================================================================
// Grid: (num_seqs), Block: 128 threads. 1 CTA per request -> ZERO inter-CTA race!
// Supports universal head_dim in {64, 128, 256} cleanly via strided thread loop.
__global__ void __launch_bounds__(128, 4)
e8_kv_update_ctrl_and_mu_kernel(
    const __nv_bfloat16 * __restrict__ K_in,            // [num_tokens, H_kv, head_dim]
    const int64_t * __restrict__ slot_mapping,          // [num_tokens] (nullable; <0 skips CUDA-Graph padding!)
    const int32_t * __restrict__ q_start_loc,           // [num_seqs + 1]
    const int32_t * __restrict__ seq_lens,              // [num_seqs]
    const int32_t * __restrict__ block_tables,          // [num_seqs, max_blocks_per_seq] (nullable; b0 root key)
    const int32_t * __restrict__ req_slots,             // [num_seqs]
    const int32_t * __restrict__ req_epochs,            // [num_seqs]
    int num_seqs,
    int max_blocks_per_seq,
    int max_reqs,
    int H_kv,
    int head_dim,
    int enable_mu,
    int max_prefix_roots,
    float * __restrict__ mu_buf,                        // [max_reqs, H_kv, head_dim] (nullable when !enable_mu)
    int32_t * __restrict__ ctrl,                        // [max_reqs, 32]
    __nv_bfloat16 * __restrict__ bf16_sink_k,           // [max_reqs, 4, H_kv, head_dim] (nullable)
    __nv_bfloat16 * __restrict__ bf16_sink_v,           // [max_reqs, 4, H_kv, head_dim] (nullable)
    float * __restrict__ prefix_root_mu,                // [max_prefix_roots, H_kv, head_dim] (nullable)
    __nv_bfloat16 * __restrict__ prefix_root_sink_k,    // [max_prefix_roots, 4, H_kv, head_dim] (nullable)
    __nv_bfloat16 * __restrict__ prefix_root_sink_v,    // [max_prefix_roots, 4, H_kv, head_dim] (nullable)
    int32_t * __restrict__ prefix_root_ctrl,            // [max_prefix_roots, 4] (nullable)
    int32_t * __restrict__ prefix_root_tag              // [max_prefix_roots] (nullable)
) {
    __shared__ int s_root_mode;
    __shared__ int s_root_idx;
    __shared__ int s_b0;

    int seq_i = blockIdx.x;
    int tid   = threadIdx.x;  // 0..127

    int tok0 = q_start_loc[seq_i];
    int tok1 = q_start_loc[seq_i + 1];
    int n_new = tok1 - tok0;
    if (n_new <= 0) return;
    if (slot_mapping != nullptr && slot_mapping[tok0] < 0) return;

    int total_len = seq_lens[seq_i];
    if (total_len <= 0) return;
    int pos0 = total_len - n_new;
    int pos1 = total_len;

    int r_slot = req_slots[seq_i];
    int r_ep   = req_epochs[seq_i];
    if (r_slot < 0 || r_slot >= max_reqs || r_ep <= 0) return;

    int32_t *c_ptr = ctrl + (size_t)r_slot * CTRL_STRIDE;
    int prev_ep    = c_ptr[CTRL_EPOCH];
    bool fresh_ep  = (prev_ep != r_ep);
    bool reset_seq = fresh_ep || (pos0 == 0);

    if (tid == 0) {
        int b0 = (block_tables != nullptr && max_blocks_per_seq > 0)
                     ? block_tables[(size_t)seq_i * max_blocks_per_seq]
                     : -1;
        int r_idx = (max_prefix_roots > 0 && b0 >= 0 && prefix_root_tag != nullptr && prefix_root_ctrl != nullptr)
                        ? (b0 % max_prefix_roots)
                        : -1;
        int mode = 0; // 0=none, 1=APC hydrate, 2=publish complete b0 root, 3=invalidate incomplete b0
        if (r_idx >= 0) {
            if (fresh_ep && pos0 >= MU_END_POS) {
                if (prefix_root_tag[r_idx] == b0 &&
                    (prefix_root_ctrl[(size_t)r_idx * PROOT_CTRL_STRIDE + PROOT_FLAGS] & PROOT_FLAG_READY) != 0) {
                    mode = 1;
                }
            } else if (pos0 < MU_END_POS) {
                int cur_tag = prefix_root_tag[r_idx];
                bool conflict = false;
                for (int j = 0; j < num_seqs; ++j) {
                    if (j == seq_i) continue;
                    int jt0 = q_start_loc[j];
                    int jt1 = q_start_loc[j + 1];
                    int jnew = jt1 - jt0;
                    int jlen = seq_lens[j];
                    if (jnew <= 0 || jlen <= 0) continue;
                    if (slot_mapping != nullptr && slot_mapping[jt0] < 0) continue;
                    int jb0 = block_tables[(size_t)j * max_blocks_per_seq];
                    if (jb0 < 0 || (jb0 % max_prefix_roots) != r_idx || jb0 == b0) continue;
                    int jpos0 = jlen - jnew;
                    bool j_reads = (jpos0 >= MU_END_POS && cur_tag == jb0);
                    bool j_writes = (jpos0 < MU_END_POS && (jlen >= MU_END_POS || jpos0 == 0) && j < seq_i);
                    if (j_reads || j_writes) {
                        conflict = true;
                        break;
                    }
                }
                if (!conflict) {
                    mode = (pos1 >= MU_END_POS) ? 2 : ((pos0 == 0) ? 3 : 0);
                }
            }
        }
        s_root_mode = mode;
        s_root_idx  = r_idx;
        s_b0        = b0;
    }
    __syncthreads();

    int root_mode = s_root_mode;
    int root_idx  = s_root_idx;
    int b0_val    = s_b0;

    int prev_mu_cnt   = reset_seq ? 0 : c_ptr[CTRL_MU_COUNT];
    int prev_mu_valid = reset_seq ? 0 : c_ptr[CTRL_MU_VALID];
    int prev_sink_m   = reset_seq ? 0 : c_ptr[CTRL_SINK_MASK];
    int prev_ring_lo  = reset_seq ? -1 : c_ptr[CTRL_RING_LO];
    int prev_ring_hi  = reset_seq ? -1 : c_ptr[CTRL_RING_HI];

    int new_mu_cnt   = prev_mu_cnt;
    int new_mu_valid = prev_mu_valid;

    if (root_mode == 1) {
        // APC HIT (pos0 >= 128, fresh_ep): hydrate immutable (mu_buf, bf16_sink, ctrl) from prefix_root[root_idx]
        if (enable_mu && mu_buf != nullptr && prefix_root_mu != nullptr) {
            for (int d = tid; d < head_dim; d += blockDim.x) {
                for (int h_kv = 0; h_kv < H_kv; ++h_kv) {
                    mu_buf[((size_t)r_slot * H_kv + h_kv) * head_dim + d] =
                        prefix_root_mu[((size_t)root_idx * H_kv + h_kv) * head_dim + d];
                }
            }
        }
        if (bf16_sink_k != nullptr && bf16_sink_v != nullptr &&
            prefix_root_sink_k != nullptr && prefix_root_sink_v != nullptr) {
            for (int d = tid; d < head_dim; d += blockDim.x) {
                for (int sp = 0; sp < SINK_TOKENS; ++sp) {
                    for (int h_kv = 0; h_kv < H_kv; ++h_kv) {
                        size_t s_off = (((size_t)root_idx * SINK_TOKENS + sp) * H_kv + h_kv) * head_dim + d;
                        size_t d_off = (((size_t)r_slot   * SINK_TOKENS + sp) * H_kv + h_kv) * head_dim + d;
                        bf16_sink_k[d_off] = prefix_root_sink_k[s_off];
                        bf16_sink_v[d_off] = prefix_root_sink_v[s_off];
                    }
                }
            }
        }
        const int32_t *rc_ptr = prefix_root_ctrl + (size_t)root_idx * PROOT_CTRL_STRIDE;
        new_mu_cnt   = rc_ptr[PROOT_MU_COUNT];
        new_mu_valid = enable_mu ? rc_ptr[PROOT_MU_VALID] : 0;
        prev_sink_m  = rc_ptr[PROOT_SINK_MASK];
    } else if (enable_mu && mu_buf != nullptr && prev_mu_valid == 0 && pos0 < MU_END_POS) {
        int lo = (pos0 < MU_START_POS) ? MU_START_POS : pos0;
        int hi = (pos1 > MU_END_POS) ? MU_END_POS : pos1;
        int added = (hi > lo) ? (hi - lo) : 0;
        new_mu_cnt = prev_mu_cnt + added;
        bool freeze_now = (new_mu_cnt >= (MU_END_POS - MU_START_POS));
        new_mu_valid = freeze_now ? 1 : 0;

        for (int d = tid; d < head_dim; d += blockDim.x) {
            for (int h_kv = 0; h_kv < H_kv; ++h_kv) {
                size_t m_off = ((size_t)r_slot * H_kv + h_kv) * head_dim + d;
                float acc = reset_seq ? 0.0f : mu_buf[m_off];
                for (int p = lo; p < hi; ++p) {
                    int t_idx = tok0 + (p - pos0);
                    float kv = sanitize_f32(__bfloat162float(K_in[((size_t)t_idx * H_kv + h_kv) * head_dim + d]));
                    acc += kv;
                }
                if (freeze_now) {
                    mu_buf[m_off] = acc * (1.0f / static_cast<float>(MU_END_POS - MU_START_POS));
                } else {
                    mu_buf[m_off] = acc;
                }
            }
        }
    }

    if (root_mode == 2) {
        // Publish completed block-0 root (pos0 < 128 && pos1 >= 128) into prefix_root[root_idx]
        if (enable_mu && mu_buf != nullptr && prefix_root_mu != nullptr && new_mu_valid == 1) {
            for (int d = tid; d < head_dim; d += blockDim.x) {
                for (int h_kv = 0; h_kv < H_kv; ++h_kv) {
                    prefix_root_mu[((size_t)root_idx * H_kv + h_kv) * head_dim + d] =
                        mu_buf[((size_t)r_slot * H_kv + h_kv) * head_dim + d];
                }
            }
        }
        if (pos0 > 0 && bf16_sink_k != nullptr && bf16_sink_v != nullptr &&
            prefix_root_sink_k != nullptr && prefix_root_sink_v != nullptr) {
            for (int d = tid; d < head_dim; d += blockDim.x) {
                for (int sp = 0; sp < SINK_TOKENS; ++sp) {
                    for (int h_kv = 0; h_kv < H_kv; ++h_kv) {
                        size_t s_off = (((size_t)r_slot   * SINK_TOKENS + sp) * H_kv + h_kv) * head_dim + d;
                        size_t d_off = (((size_t)root_idx * SINK_TOKENS + sp) * H_kv + h_kv) * head_dim + d;
                        prefix_root_sink_k[d_off] = bf16_sink_k[s_off];
                        prefix_root_sink_v[d_off] = bf16_sink_v[s_off];
                    }
                }
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        c_ptr[CTRL_EPOCH]    = r_ep;
        c_ptr[CTRL_MU_COUNT] = new_mu_cnt;
        c_ptr[CTRL_MU_VALID] = new_mu_valid;

        int smask = prev_sink_m;
        if (pos0 < SINK_TOKENS) {
            int s_lo = (pos0 < 0) ? 0 : pos0;
            int s_hi = (pos1 > SINK_TOKENS) ? SINK_TOKENS : pos1;
            for (int p = s_lo; p < s_hi; ++p) {
                smask |= (1 << p);
            }
        }
        c_ptr[CTRL_SINK_MASK] = smask;

        int new_lo, new_hi;
        if (!reset_seq && prev_ring_hi == pos0 && prev_ring_lo >= 0) {
            new_hi = pos1;
            int min_keep = pos1 - RECENT_TOKENS;
            if (min_keep < 0) min_keep = 0;
            new_lo = (prev_ring_lo > min_keep) ? prev_ring_lo : min_keep;
        } else {
            int min_keep = pos1 - RECENT_TOKENS;
            new_lo = (pos0 > min_keep) ? pos0 : min_keep;
            if (new_lo < 0) new_lo = 0;
            new_hi = pos1;
        }
        c_ptr[CTRL_RING_LO] = new_lo;
        c_ptr[CTRL_RING_HI] = new_hi;
        if (block_tables != nullptr && max_blocks_per_seq > 0) {
            c_ptr[CTRL_OWNED_B0] = b0_val;
        }

        if (root_mode == 2) {
            int32_t *rc_ptr = prefix_root_ctrl + (size_t)root_idx * PROOT_CTRL_STRIDE;
            rc_ptr[PROOT_MU_COUNT]  = new_mu_cnt;
            rc_ptr[PROOT_MU_VALID]  = new_mu_valid;
            rc_ptr[PROOT_SINK_MASK] = smask;
            rc_ptr[PROOT_FLAGS]     = PROOT_FLAG_READY;
            __threadfence();
            prefix_root_tag[root_idx] = b0_val;
        } else if (root_mode == 3) {
            prefix_root_ctrl[(size_t)root_idx * PROOT_CTRL_STRIDE + PROOT_FLAGS] = 0;
            prefix_root_tag[root_idx] = -1;
        }
    }
}

// =============================================================================
// KERNEL A: Collision-Free Paged E8-KV Store (`e8_kv_store_kernel<MODE, HEAD_DIM_T>`)
// =============================================================================
// MODE == 0: `e8_k4v2`             (864 / 1,696 / 3,392 B per 16-tok sub-block)
// MODE == 1: `e8_k2v2_qjl`         (704 / 1,344 / 2,688 B per 16-tok sub-block)
// MODE == 2: `k2v2_e8_centered_gt` (544 / 1,088 / 2,176 B per 16-tok sub-block)
template <int MODE, int HEAD_DIM_T>
__global__ void __launch_bounds__(128, 4)
e8_kv_store_kernel(
    const __nv_bfloat16 * __restrict__ K_in,        // [num_tokens, H_kv, HEAD_DIM_T]
    const __nv_bfloat16 * __restrict__ V_in,        // [num_tokens, H_kv, HEAD_DIM_T]
    const int64_t * __restrict__ slot_mapping,      // [num_tokens] (<0 skips)
    const int32_t * __restrict__ tok_pos,           // [num_tokens]
    const int32_t * __restrict__ tok_req_slot,      // [num_tokens]
    const int32_t * __restrict__ tok_req_epoch,     // [num_tokens]
    const int32_t * __restrict__ tok_seq_len,       // [num_tokens]
    uint8_t * __restrict__ paged_kv,                // [num_blocks, H_kv, sub_per_blk * PAGE_BYTES]
    const float * __restrict__ rht_signs_k,         // [HEAD_DIM_T]
    const float * __restrict__ rht_signs_v,         // [HEAD_DIM_T]
    const float * __restrict__ qjl_s_mat,           // [SEG_DIM, SEG_DIM] (MODE==1 only)
    const uint32_t * __restrict__ m1_keys,          // [n_keys]
    const uint16_t * __restrict__ m1_codes,         // [n_keys]
    int n_keys,
    const float * __restrict__ mu_buf,              // [max_reqs, H_kv, HEAD_DIM_T] (nullable)
    const int32_t * __restrict__ ctrl,              // [max_reqs, 32] (nullable)
    __nv_bfloat16 * __restrict__ bf16_sink_k,           // [max_reqs, 4, H_kv, HEAD_DIM_T] (nullable)
    __nv_bfloat16 * __restrict__ bf16_sink_v,           // [max_reqs, 4, H_kv, HEAD_DIM_T] (nullable)
    __nv_bfloat16 * __restrict__ bf16_recent_k,         // [max_reqs, 64, H_kv, HEAD_DIM_T] (nullable)
    __nv_bfloat16 * __restrict__ bf16_recent_v,         // [max_reqs, 64, H_kv, HEAD_DIM_T] (nullable)
    __nv_bfloat16 * __restrict__ prefix_root_sink_k,    // [max_prefix_roots, 4, H_kv, HEAD_DIM_T] (nullable)
    __nv_bfloat16 * __restrict__ prefix_root_sink_v,    // [max_prefix_roots, 4, H_kv, HEAD_DIM_T] (nullable)
    int32_t * __restrict__ prefix_root_tag,             // [max_prefix_roots] (nullable)
    int num_tokens,
    int H_kv,
    int sub_per_blk,
    int max_reqs,
    int max_prefix_roots,
    int center_start_pos,
    int lsq_iters
) {
    static constexpr int SEG_DIM = seg_dim_for_hd<HEAD_DIM_T>();
    static constexpr int NUM_SEGS = num_segs_for_hd<HEAD_DIM_T>();
    static constexpr int GROUPS_PER_CTA = (HEAD_DIM_T == 64) ? 16 : 8;
    static constexpr int SEG_LANES = SEG_DIM / 8; // 8 (D=64) or 16 (D=128/256)
    static constexpr int PAGE_BYTES = page_bytes_for_mode_hd<MODE, HEAD_DIM_T>();
    static constexpr int SEG_PAGE_BYTES = seg_page_bytes_for_mode<MODE, SEG_DIM>();
    static constexpr int K_SF_OFF = k_sf_off_for_mode<MODE, SEG_DIM>();
    static constexpr int K_QJL_OFF = k_qjl_off_for_seg<SEG_DIM>();
    static constexpr int K_GAM_OFF = k_gam_off_for_seg<SEG_DIM>();
    static constexpr int V_E8_OFF = v_e8_off_for_mode<MODE, SEG_DIM>();
    static constexpr int V_SF_OFF = v_sf_off_for_mode<MODE, SEG_DIM>();

    __shared__ uint32_t s_tbl[528];
    __shared__ float s_res[MODE == 1 ? GROUPS_PER_CTA : 1][MODE == 1 ? SEG_DIM : 1];

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += blockDim.x) {
        s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    }
    __syncthreads();

    int grp_local = (HEAD_DIM_T == 64) ? (tid >> 3) : (tid >> 4);
    int sub_lane  = (HEAD_DIM_T == 64) ? (tid & 7)  : (tid & 15);
    int64_t work_id = static_cast<int64_t>(blockIdx.x) * GROUPS_PER_CTA + grp_local;
    if (work_id >= static_cast<int64_t>(num_tokens) * H_kv) return;

    int t_idx = static_cast<int>(work_id / H_kv);
    int h_kv  = static_cast<int>(work_id % H_kv);

    int64_t phys_slot = slot_mapping[t_idx];
    if (phys_slot < 0) return;
    int64_t sub_blk_id = phys_slot >> 4;
    int vllm_pb  = static_cast<int>(sub_blk_id / sub_per_blk);
    int sub_idx  = static_cast<int>(sub_blk_id % sub_per_blk);
    int off      = static_cast<int>(phys_slot & 15);
    int pos      = (tok_pos != nullptr) ? tok_pos[t_idx] : 4;
    int r_slot   = (tok_req_slot != nullptr) ? tok_req_slot[t_idx] : -1;
    int r_ep     = (tok_req_epoch != nullptr) ? tok_req_epoch[t_idx] : 0;
    int t_slen   = (tok_seq_len != nullptr) ? tok_seq_len[t_idx] : (pos + 1);
    bool slot_ok = (r_slot >= 0 && r_slot < max_reqs && r_ep > 0);
    uint32_t gmask = seg_mask<SEG_DIM>();

    // Non-root write into a recycled physical block invalidates any stale prefix-root tag cleanly.
    if (pos >= MU_END_POS && sub_lane == 0 && h_kv == 0 &&
        prefix_root_tag != nullptr && max_prefix_roots > 0 && vllm_pb >= 0) {
        int r_idx = vllm_pb % max_prefix_roots;
        if (prefix_root_tag[r_idx] == vllm_pb) {
            atomicCAS(&prefix_root_tag[r_idx], vllm_pb, -1);
        }
    }

    bool use_mu = false;
    if (slot_ok && mu_buf != nullptr && ctrl != nullptr && pos >= center_start_pos) {
        const int32_t *c_ptr = ctrl + (size_t)r_slot * CTRL_STRIDE;
        if (c_ptr[CTRL_EPOCH] == r_ep && c_ptr[CTRL_MU_VALID] == 1) {
            use_mu = true;
        }
    }

    uint8_t *page_ptr = paged_kv + (((size_t)vllm_pb * H_kv + h_kv) * sub_per_blk + sub_idx) * PAGE_BYTES;

    #pragma unroll 1
    for (int seg = 0; seg < NUM_SEGS; ++seg) {
        int d_off = seg * SEG_DIM + sub_lane * 8;
        const __nv_bfloat16 *k_src = K_in + ((size_t)t_idx * H_kv + h_kv) * HEAD_DIM_T + d_off;
        const __nv_bfloat16 *v_src = V_in + ((size_t)t_idx * H_kv + h_kv) * HEAD_DIM_T + d_off;

        // 1. Collision-free request-slot BF16 Sink (pos 0..3), Prefix-Root Sink Mirror,
        //    & Logical Circular Recent Ring (pos & 63)!
        if (slot_ok) {
            if (bf16_sink_k != nullptr && pos >= 0 && pos < SINK_TOKENS) {
                uint4 k_raw = __ldg(reinterpret_cast<const uint4*>(k_src));
                uint4 v_raw = __ldg(reinterpret_cast<const uint4*>(v_src));
                size_t dst_off = (((size_t)r_slot * SINK_TOKENS + pos) * H_kv + h_kv) * HEAD_DIM_T + d_off;
                *reinterpret_cast<uint4*>(bf16_sink_k + dst_off) = k_raw;
                *reinterpret_cast<uint4*>(bf16_sink_v + dst_off) = v_raw;
                if (prefix_root_sink_k != nullptr && prefix_root_sink_v != nullptr &&
                    max_prefix_roots > 0 && vllm_pb >= 0) {
                    int r_idx = vllm_pb % max_prefix_roots;
                    if (prefix_root_tag == nullptr || prefix_root_tag[r_idx] == vllm_pb) {
                        size_t pr_off = (((size_t)r_idx * SINK_TOKENS + pos) * H_kv + h_kv) * HEAD_DIM_T + d_off;
                        *reinterpret_cast<uint4*>(prefix_root_sink_k + pr_off) = k_raw;
                        *reinterpret_cast<uint4*>(prefix_root_sink_v + pr_off) = v_raw;
                    }
                }
            }
            if (bf16_recent_k != nullptr && pos >= (t_slen - RECENT_TOKENS) && pos >= 0) {
                int ring_idx = pos & (RECENT_TOKENS - 1);
                size_t dst_off = (((size_t)r_slot * RECENT_TOKENS + ring_idx) * H_kv + h_kv) * HEAD_DIM_T + d_off;
                *reinterpret_cast<uint4*>(bf16_recent_k + dst_off) = __ldg(reinterpret_cast<const uint4*>(k_src));
                *reinterpret_cast<uint4*>(bf16_recent_v + dst_off) = __ldg(reinterpret_cast<const uint4*>(v_src));
            }
        }

        uint8_t *seg_ptr = page_ptr + seg * SEG_PAGE_BYTES;

        // 2. Encode KEY segment
        float kv[8];
        load_bf16x8(k_src, kv);

        if (use_mu) {
            const float *mp = mu_buf + ((size_t)r_slot * H_kv + h_kv) * HEAD_DIM_T + d_off;
            float4 m0 = __ldg(reinterpret_cast<const float4*>(mp));
            float4 m1 = __ldg(reinterpret_cast<const float4*>(mp + 4));
            kv[0] -= m0.x; kv[1] -= m0.y; kv[2] -= m0.z; kv[3] -= m0.w;
            kv[4] -= m1.x; kv[5] -= m1.y; kv[6] -= m1.z; kv[7] -= m1.w;
        }

        if (rht_signs_k != nullptr) {
            float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + d_off));
            float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + d_off + 4));
            kv[0] *= s0.x; kv[1] *= s0.y; kv[2] *= s0.z; kv[3] *= s0.w;
            kv[4] *= s1.x; kv[5] *= s1.y; kv[6] *= s1.z; kv[7] *= s1.w;
        }
        rht_seg8<SEG_DIM>(kv, sub_lane);

        if constexpr (MODE == 0) {
            // MODE 0: K = NVFP4 GS=16 (SEG_DIM/2 B nibbles + SEG_DIM/16 B UE4M3 scales)
            float am = fmaxf(
                fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3]))),
                fmaxf(fmaxf(fabsf(kv[4]), fabsf(kv[5])), fmaxf(fabsf(kv[6]), fabsf(kv[7]))));
            am = fmaxf(am, __shfl_xor_sync(gmask, am, 1, 2));

            bool is_z = (am <= 1e-12f);
            uint8_t sf_b = float_to_ue4m3_clamped(am * (1.0f / 6.0f), is_z);
            float s_eff = ue4m3_to_float(sf_b);
            float inv_s = (s_eff > 1e-12f) ? (1.0f / s_eff) : 0.0f;

            auto c2 = [&](float a, float b) -> uint32_t {
                float sa = fminf(fmaxf(a * inv_s, -6.0f), 6.0f);
                float sb = fminf(fmaxf(b * inv_s, -6.0f), 6.0f);
                return static_cast<uint32_t>(subfp4_compat::float2_to_e2m1x2(sa, sb));
            };
            uint32_t packed = c2(kv[0], kv[1]) | (c2(kv[2], kv[3]) << 8)
                            | (c2(kv[4], kv[5]) << 16) | (c2(kv[6], kv[7]) << 24);
            reinterpret_cast<uint32_t*>(seg_ptr)[off * SEG_LANES + sub_lane] = packed;
            if ((sub_lane & 1) == 0) {
                uint8_t out_sf = sf_b;
                if (sub_lane == 0 && use_mu) out_sf |= 0x80u;
                (seg_ptr + K_SF_OFF)[off * (SEG_LANES / 2) + (sub_lane >> 1)] = out_sf;
            }
        } else if constexpr (MODE == 1) {
            // MODE 1: K = E8 + 1b QJL + UE4M3 scale (bit7=centered) + UE4M3 gamma
            float ss = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) ss += kv[j] * kv[j];
            ss = seg_sum<SEG_DIM>(ss);
            float rms = sqrtf(ss * (1.0f / static_cast<float>(SEG_DIM)));
            bool is_z = (rms <= 1e-12f);
            float raw_sc = is_z ? 0.0f : (rms / E8_OPT_DIV);
            uint8_t sf_b = float_to_ue4m3_clamped(raw_sc, is_z);
            float s_eff = ue4m3_to_float(sf_b);

            uint16_t code = 0;
            uint32_t u_q = 0;
            int n_passes = (lsq_iters > 0 && !is_z) ? 2 : 1;
            #pragma unroll 1
            for (int it = 0; it < n_passes; ++it) {
                float inv_s = (s_eff > 1e-12f) ? (1.0f / s_eff) : 0.0f;
                code = e8_encode_seg_exact<SEG_DIM>(kv, inv_s, s_tbl, m1_keys, m1_codes, n_keys, sub_lane);
                u_q = decode_e8_e2m1_2kb(s_tbl, code);
                if (it + 1 < n_passes) {
                    float qw[8];
                    unpack_u32_8e2m1_scaled(u_q, 1.0f, qw);
                    float num = 0.0f, den = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        num += kv[j] * qw[j];
                        den += qw[j] * qw[j];
                    }
                    num = seg_sum<SEG_DIM>(num);
                    den = seg_sum<SEG_DIM>(den);
                    float opt_s = (den > 1e-12f) ? fabsf(num / den) : raw_sc;
                    sf_b = float_to_ue4m3_clamped(opt_s, false);
                    s_eff = ue4m3_to_float(sf_b);
                }
            }

            reinterpret_cast<uint16_t*>(seg_ptr)[off * SEG_LANES + sub_lane] = code;
            if (sub_lane == 0) {
                (seg_ptr + K_SF_OFF)[off] = sf_b | (use_mu ? 0x80u : 0u);
            }

            float qw_fin[8];
            unpack_u32_8e2m1_scaled(u_q, s_eff, qw_fin);
            float r_ss = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float rj = kv[j] - qw_fin[j];
                s_res[grp_local][sub_lane * 8 + j] = rj;
                r_ss += rj * rj;
            }
            r_ss = seg_sum<SEG_DIM>(r_ss);
            float gamma = sqrtf(fmaxf(r_ss, 0.0f));
            uint8_t gam_b = float_to_ue4m3_clamped(gamma, gamma <= 1e-12f);
            if (sub_lane == 0) {
                (seg_ptr + K_GAM_OFF)[off] = gam_b;
            }
            __syncwarp(gmask);

            uint32_t bits8 = 0u;
            if (qjl_s_mat != nullptr) {
                int row_base = sub_lane * 8;
                #pragma unroll 1
                for (int o = 0; o < 8; ++o) {
                    const float4 *sp = reinterpret_cast<const float4*>(qjl_s_mat + (size_t)(row_base + o) * SEG_DIM);
                    float acc = 0.0f;
                    #pragma unroll 4
                    for (int k4 = 0; k4 < (SEG_DIM / 4); ++k4) {
                        float4 sv = __ldg(&sp[k4]);
                        float4 rv = *reinterpret_cast<const float4*>(&s_res[grp_local][k4 * 4]);
                        acc += sv.x * rv.x + sv.y * rv.y + sv.z * rv.z + sv.w * rv.w;
                    }
                    if (acc >= 0.0f) bits8 |= (1u << o);
                }
            }
            uint32_t b1 = __shfl_down_sync(gmask, bits8, 1, 4);
            uint32_t b2 = __shfl_down_sync(gmask, bits8, 2, 4);
            uint32_t b3 = __shfl_down_sync(gmask, bits8, 3, 4);
            if ((sub_lane & 3) == 0) {
                uint32_t word = bits8 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                reinterpret_cast<uint32_t*>(seg_ptr + K_QJL_OFF)[off * (SEG_LANES / 4) + (sub_lane >> 2)] = word;
            }
            if constexpr (NUM_SEGS > 1) {
                __syncwarp(gmask);
            }
        } else {
            // MODE 2: K = Centered E8 + SubFP4 radial gain g_t
            //   D=64:      UE4M3 scale (1 B/tok, bit7=centered) -> 34 B/head/tok (2.1250 bpw)
            //   D=128/256: FP16 scale  (2 B/seg, bit15=centered) -> 68 / 136 B/head/tok (2.1250 bpw)
            float ss = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) ss += kv[j] * kv[j];
            ss = seg_sum<SEG_DIM>(ss);
            float rms = sqrtf(ss * (1.0f / static_cast<float>(SEG_DIM)));
            bool is_z = (rms <= 1e-12f);
            float raw_sc = is_z ? 0.0f : (rms / E8_OPT_DIV);

            if constexpr (HEAD_DIM_T == 64) {
                uint8_t k_sf_b = float_to_ue4m3_clamped(raw_sc, is_z);
                float s_eff = ue4m3_to_float(k_sf_b);
                uint16_t code = 0;
                uint32_t u_q = 0;
                int n_passes = (lsq_iters > 0 && !is_z) ? 2 : 1;
                #pragma unroll 1
                for (int it = 0; it < n_passes; ++it) {
                    float inv_s = (s_eff > 1e-12f) ? (1.0f / s_eff) : 0.0f;
                    code = e8_encode_seg_exact<SEG_DIM>(kv, inv_s, s_tbl, m1_keys, m1_codes, n_keys, sub_lane);
                    u_q = decode_e8_e2m1_2kb(s_tbl, code);
                    if (it + 1 < n_passes) {
                        float qw[8];
                        unpack_u32_8e2m1_scaled(u_q, 1.0f, qw);
                        float num = 0.0f, den = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            num += kv[j] * qw[j];
                            den += qw[j] * qw[j];
                        }
                        num = seg_sum<SEG_DIM>(num);
                        den = seg_sum<SEG_DIM>(den);
                        float opt_s = (den > 1e-12f) ? fabsf(num / den) : raw_sc;
                        k_sf_b = float_to_ue4m3_clamped(opt_s, false);
                        s_eff = ue4m3_to_float(k_sf_b);
                    }
                }
                if (!is_z) {
                    float qw_fin[8];
                    unpack_u32_8e2m1_scaled(u_q, s_eff, qw_fin);
                    float x_dot_q = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) x_dot_q += kv[j] * qw_fin[j];
                    x_dot_q = seg_sum<SEG_DIM>(x_dot_q);
                    float gt = 1.0f;
                    if (x_dot_q > 1e-6f * fmaxf(ss, 1e-12f)) {
                        gt = fminf(fmaxf(ss / fmaxf(x_dot_q, 1e-12f), 0.85f), 2.0f);
                    }
                    k_sf_b = float_to_ue4m3_clamped(s_eff * gt, false);
                }
                reinterpret_cast<uint16_t*>(seg_ptr)[off * SEG_LANES + sub_lane] = code;
                if (sub_lane == 0) {
                    (seg_ptr + K_SF_OFF)[off] = (k_sf_b & 0x7Fu) | (use_mu ? 0x80u : 0u);
                }
            } else {
                uint16_t k_sf_bits = float_to_f16_bits(raw_sc, is_z);
                float s_eff = f16_bits_to_float(k_sf_bits);

                uint16_t code = 0;
                uint32_t u_q = 0;
                int n_passes = (lsq_iters > 0 && !is_z) ? 2 : 1;
                #pragma unroll 1
                for (int it = 0; it < n_passes; ++it) {
                    float inv_s = (s_eff > 1e-12f) ? (1.0f / s_eff) : 0.0f;
                    code = e8_encode_seg_exact<SEG_DIM>(kv, inv_s, s_tbl, m1_keys, m1_codes, n_keys, sub_lane);
                    u_q = decode_e8_e2m1_2kb(s_tbl, code);
                    if (it + 1 < n_passes) {
                        float qw[8];
                        unpack_u32_8e2m1_scaled(u_q, 1.0f, qw);
                        float num = 0.0f, den = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            num += kv[j] * qw[j];
                            den += qw[j] * qw[j];
                        }
                        num = seg_sum<SEG_DIM>(num);
                        den = seg_sum<SEG_DIM>(den);
                        float opt_s = (den > 1e-12f) ? fabsf(num / den) : raw_sc;
                        k_sf_bits = float_to_f16_bits(opt_s, false);
                        s_eff = f16_bits_to_float(k_sf_bits);
                    }
                }
                // Fold SubFP4 exact zero-calibration per-token radial gain g_t = clamp(||x||^2 / <x, q_base>, 0.85, 2.0)
                if (!is_z) {
                    float qw_fin[8];
                    unpack_u32_8e2m1_scaled(u_q, s_eff, qw_fin);
                    float x_dot_q = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) x_dot_q += kv[j] * qw_fin[j];
                    x_dot_q = seg_sum<SEG_DIM>(x_dot_q);
                    float gt = 1.0f;
                    if (x_dot_q > 1e-6f * fmaxf(ss, 1e-12f)) {
                        gt = fminf(fmaxf(ss / fmaxf(x_dot_q, 1e-12f), 0.85f), 2.0f);
                    }
                    k_sf_bits = float_to_f16_bits(s_eff * gt, false);
                }
                reinterpret_cast<uint16_t*>(seg_ptr)[off * SEG_LANES + sub_lane] = code;
                if (sub_lane == 0) {
                    reinterpret_cast<uint16_t*>(seg_ptr + K_SF_OFF)[off] = (k_sf_bits & 0x7FFFu) | (use_mu ? 0x8000u : 0u);
                }
            }
        }

        // 3. Encode VALUE segment (`V_in` -> RHT -> exact 16b E8 + scale)
        load_bf16x8(v_src, kv);
        if (rht_signs_v != nullptr) {
            float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + d_off));
            float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + d_off + 4));
            kv[0] *= s0.x; kv[1] *= s0.y; kv[2] *= s0.z; kv[3] *= s0.w;
            kv[4] *= s1.x; kv[5] *= s1.y; kv[6] *= s1.z; kv[7] *= s1.w;
        }
        rht_seg8<SEG_DIM>(kv, sub_lane);

        float v_ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v_ss += kv[j] * kv[j];
        v_ss = seg_sum<SEG_DIM>(v_ss);
        float v_rms = sqrtf(v_ss * (1.0f / static_cast<float>(SEG_DIM)));
        bool v_is_z = (v_rms <= 1e-12f);
        float v_raw_sc = v_is_z ? 0.0f : (v_rms / E8_OPT_DIV);

        if constexpr (HEAD_DIM_T == 64 && MODE == 2) {
            uint8_t v_sf_b = float_to_ue4m3_clamped(v_raw_sc, v_is_z);
            float v_s_eff = ue4m3_to_float(v_sf_b);
            uint16_t v_code = 0;
            int v_passes = (lsq_iters > 0 && !v_is_z) ? 2 : 1;
            #pragma unroll 1
            for (int it = 0; it < v_passes; ++it) {
                float v_inv_s = (v_s_eff > 1e-12f) ? (1.0f / v_s_eff) : 0.0f;
                v_code = e8_encode_seg_exact<SEG_DIM>(kv, v_inv_s, s_tbl, m1_keys, m1_codes, n_keys, sub_lane);
                if (it + 1 < v_passes) {
                    float vqw[8];
                    unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, v_code), 1.0f, vqw);
                    float num = 0.0f, den = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        num += kv[j] * vqw[j];
                        den += vqw[j] * vqw[j];
                    }
                    num = seg_sum<SEG_DIM>(num);
                    den = seg_sum<SEG_DIM>(den);
                    float opt_s = (den > 1e-12f) ? fabsf(num / den) : v_raw_sc;
                    v_sf_b = float_to_ue4m3_clamped(opt_s, false);
                    v_s_eff = ue4m3_to_float(v_sf_b);
                }
            }
            reinterpret_cast<uint16_t*>(seg_ptr + V_E8_OFF)[off * SEG_LANES + sub_lane] = v_code;
            if (sub_lane == 0) {
                (seg_ptr + V_SF_OFF)[off] = v_sf_b & 0x7Fu;
            }
        } else {
            uint16_t v_sf_bits = float_to_f16_bits(v_raw_sc, v_is_z);
            float v_s_eff = f16_bits_to_float(v_sf_bits);

            uint16_t v_code = 0;
            int v_passes = (lsq_iters > 0 && !v_is_z) ? 2 : 1;
            #pragma unroll 1
            for (int it = 0; it < v_passes; ++it) {
                float v_inv_s = (v_s_eff > 1e-12f) ? (1.0f / v_s_eff) : 0.0f;
                v_code = e8_encode_seg_exact<SEG_DIM>(kv, v_inv_s, s_tbl, m1_keys, m1_codes, n_keys, sub_lane);
                if (it + 1 < v_passes) {
                    float vqw[8];
                    unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, v_code), 1.0f, vqw);
                    float num = 0.0f, den = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        num += kv[j] * vqw[j];
                        den += vqw[j] * vqw[j];
                    }
                    num = seg_sum<SEG_DIM>(num);
                    den = seg_sum<SEG_DIM>(den);
                    float opt_s = (den > 1e-12f) ? fabsf(num / den) : v_raw_sc;
                    v_sf_bits = float_to_f16_bits(opt_s, false);
                    v_s_eff = f16_bits_to_float(v_sf_bits);
                }
            }

            reinterpret_cast<uint16_t*>(seg_ptr + V_E8_OFF)[off * SEG_LANES + sub_lane] = v_code;
            if (sub_lane == 0) {
                reinterpret_cast<uint16_t*>(seg_ptr + V_SF_OFF)[off] = v_sf_bits;
            }
        }
    }
}

__device__ __forceinline__ uint32_t f2_to_h2_u32_clamped(float a, float b) {
    float ca = fminf(fmaxf(a, -65504.0f), 65504.0f);
    float cb = fminf(fmaxf(b, -65504.0f), 65504.0f);
    __half2 h = __floats2half2_rn(ca, cb);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t &r0, uint32_t &r1, const void *smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t &r0, uint32_t &r1, const void *smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ uint32_t f2_to_h2_u32(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

// =============================================================================
// KERNEL B0: Hoisted Query Rotation + Collision-Free `q_dot_mu` + `S @ Q_rot`
// =============================================================================
template <int MODE, int HEAD_DIM_T>
__global__ void __launch_bounds__(128, 4)
e8_kv_prep_q_kernel(
    const __nv_bfloat16 * __restrict__ Q_in,    // [B, H_q, HEAD_DIM_T]
    const int32_t * __restrict__ req_slots,     // [B]
    const int32_t * __restrict__ req_epochs,    // [B]
    const float * __restrict__ rht_signs_k,     // [HEAD_DIM_T]
    const float * __restrict__ qjl_s_mat,       // [SEG_DIM, SEG_DIM] (MODE==1 only)
    const float * __restrict__ mu_buf,          // [max_reqs, H_kv, HEAD_DIM_T] (nullable)
    const int32_t * __restrict__ ctrl,          // [max_reqs, 32] (nullable)
    __half * __restrict__ q_rot_f16,            // [B, H_q, HEAD_DIM_T]
    __half * __restrict__ q_qjl_f16,            // [B, H_q, HEAD_DIM_T] (MODE==1 only)
    float * __restrict__ q_dot_mu,              // [B, H_q]
    int H_q,
    int H_kv,
    int max_reqs
) {
    static constexpr int SEG_DIM = seg_dim_for_hd<HEAD_DIM_T>();
    static constexpr int NUM_SEGS = num_segs_for_hd<HEAD_DIM_T>();
    static constexpr int SMEM_Q_STRIDE = SEG_DIM + 8; // 72 (D=64) or 136 (D=128/256)
    static constexpr int Q_PASSES = (HEAD_DIM_T == 64) ? 1 : 2;
    static constexpr int GROUPS_PER_CTA = (HEAD_DIM_T == 64) ? 16 : 8;

    __shared__ __half s_q[MODE == 1 ? 16 : 1][MODE == 1 ? SMEM_Q_STRIDE : 1];
    __shared__ float s_rht_k[HEAD_DIM_T];

    int tid      = threadIdx.x;
    int grp_id   = (HEAD_DIM_T == 64) ? (tid >> 3) : (tid >> 4);
    int sub_lane = (HEAD_DIM_T == 64) ? (tid & 7)  : (tid & 15);
    int h_kv     = blockIdx.x;
    int b        = blockIdx.y;
    int gqa      = H_q / H_kv;

    for (int d = tid; d < HEAD_DIM_T; d += blockDim.x) {
        s_rht_k[d] = (rht_signs_k != nullptr) ? __ldg(&rht_signs_k[d]) : 1.0f;
    }
    __syncthreads();

    int r_slot = (req_slots != nullptr) ? req_slots[b] : -1;
    int r_ep   = (req_epochs != nullptr) ? req_epochs[b] : 0;
    bool has_mu = false;
    if (mu_buf != nullptr && ctrl != nullptr && r_slot >= 0 && r_slot < max_reqs && r_ep > 0) {
        const int32_t *c_ptr = ctrl + (size_t)r_slot * CTRL_STRIDE;
        if (c_ptr[CTRL_EPOCH] == r_ep && c_ptr[CTRL_MU_VALID] == 1) {
            has_mu = true;
        }
    }

    #pragma unroll 1
    for (int seg = 0; seg < NUM_SEGS; ++seg) {
        int d_off = seg * SEG_DIM + sub_lane * 8;

        #pragma unroll 1
        for (int q_pass = 0; q_pass < Q_PASSES; ++q_pass) {
            int qg = q_pass * GROUPS_PER_CTA + grp_id;
            float qv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (qg < gqa) {
                int h_q = h_kv * gqa + qg;
                load_bf16x8(Q_in + ((size_t)b * H_q + h_q) * HEAD_DIM_T + d_off, qv);
                float dm = 0.0f;
                if (has_mu) {
                    const float *mp = mu_buf + ((size_t)r_slot * H_kv + h_kv) * HEAD_DIM_T + d_off;
                    float4 m0 = __ldg(reinterpret_cast<const float4*>(mp));
                    float4 m1 = __ldg(reinterpret_cast<const float4*>(mp + 4));
                    dm = qv[0]*m0.x + qv[1]*m0.y + qv[2]*m0.z + qv[3]*m0.w
                       + qv[4]*m1.x + qv[5]*m1.y + qv[6]*m1.z + qv[7]*m1.w;
                    dm = seg_sum<SEG_DIM>(dm);
                }
                if (sub_lane == 0) {
                    if (seg == 0) q_dot_mu[(size_t)b * H_q + h_q] = dm;
                    else          q_dot_mu[(size_t)b * H_q + h_q] += dm;
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) qv[j] *= s_rht_k[d_off + j];
                rht_seg8<SEG_DIM>(qv, sub_lane);
            }
            uint4 qh4;
            qh4.x = f2_to_h2_u32_clamped(qv[0], qv[1]);
            qh4.y = f2_to_h2_u32_clamped(qv[2], qv[3]);
            qh4.z = f2_to_h2_u32_clamped(qv[4], qv[5]);
            qh4.w = f2_to_h2_u32_clamped(qv[6], qv[7]);
            if (qg < gqa) {
                int h_q = h_kv * gqa + qg;
                *reinterpret_cast<uint4*>(q_rot_f16 + ((size_t)b * H_q + h_q) * HEAD_DIM_T + d_off) = qh4;
            }
            if constexpr (MODE == 1) {
                *reinterpret_cast<uint4*>(&s_q[qg][sub_lane * 8]) = qh4;
            }
        }

        if constexpr (MODE == 1) {
            __syncthreads();
            if (qjl_s_mat != nullptr && tid < SEG_DIM) {
                const float4 *sp = reinterpret_cast<const float4*>(qjl_s_mat + (size_t)tid * SEG_DIM);
                float acc_q[16];
                #pragma unroll
                for (int qg = 0; qg < 16; ++qg) acc_q[qg] = 0.0f;
                #pragma unroll 1
                for (int k4 = 0; k4 < (SEG_DIM / 4); ++k4) {
                    float4 sv = __ldg(&sp[k4]);
                    #pragma unroll
                    for (int qg = 0; qg < 16; ++qg) {
                        uint2 qh2 = *reinterpret_cast<const uint2*>(&s_q[qg][k4 * 4]);
                        __half2 h0, h1;
                        memcpy(&h0, &qh2.x, 4); memcpy(&h1, &qh2.y, 4);
                        float2 f0 = __half22float2(h0);
                        float2 f1 = __half22float2(h1);
                        acc_q[qg] = fmaf(sv.x, f0.x, fmaf(sv.y, f0.y, fmaf(sv.z, f1.x, fmaf(sv.w, f1.y, acc_q[qg]))));
                    }
                }
                #pragma unroll
                for (int qg = 0; qg < 16; ++qg) {
                    if (qg < gqa) {
                        int h_q = h_kv * gqa + qg;
                        float cv = fminf(fmaxf(acc_q[qg], -65504.0f), 65504.0f);
                        q_qjl_f16[((size_t)b * H_q + h_q) * HEAD_DIM_T + seg * SEG_DIM + tid] = __float2half_rn(cv);
                    }
                }
            }
            if constexpr (NUM_SEGS > 1) {
                __syncthreads();
            }
        }
    }
}

// =============================================================================
// KERNEL B1: Vectorized Tensor-Core Zero-Barrier Split-K FlashDecoding
//            Specialized for `HEAD_DIM_T in {64, 128, 256}` (Zero Register Spill!)
// =============================================================================
template <int MODE, int HEAD_DIM_T>
__global__ void __launch_bounds__(128, LaunchCfg<HEAD_DIM_T>::DECODE_MIN_BLOCKS)
e8_kv_flash_decode_split_kernel(
    const __half * __restrict__ q_rot_f16,          // [B, H_q, HEAD_DIM_T]
    const __half * __restrict__ q_qjl_f16,          // [B, H_q, HEAD_DIM_T] (MODE==1 only)
    const float * __restrict__ q_dot_mu,            // [B, H_q]
    const uint8_t * __restrict__ paged_kv,          // [num_blocks, H_kv, sub_per_blk * PAGE_BYTES]
    const int32_t * __restrict__ block_tables,      // [B, max_blocks_per_seq]
    const int32_t * __restrict__ seq_lens,          // [B]
    const int32_t * __restrict__ req_slots,         // [B]
    const int32_t * __restrict__ req_epochs,        // [B]
    const int32_t * __restrict__ ctrl,              // [max_reqs, 32] (nullable)
    const float * __restrict__ rht_signs_k,         // [HEAD_DIM_T]
    const float * __restrict__ rht_signs_v,         // [HEAD_DIM_T]
    const __nv_bfloat16 * __restrict__ bf16_sink_k, // [max_reqs, 4, H_kv, HEAD_DIM_T] (nullable)
    const __nv_bfloat16 * __restrict__ bf16_sink_v, // [max_reqs, 4, H_kv, HEAD_DIM_T] (nullable)
    const __nv_bfloat16 * __restrict__ bf16_recent_k,// [max_reqs, 64, H_kv, HEAD_DIM_T] (nullable)
    const __nv_bfloat16 * __restrict__ bf16_recent_v,// [max_reqs, 64, H_kv, HEAD_DIM_T] (nullable)
    int32_t * __restrict__ err_flag,                // [1] device error flag (nullable)
    float * __restrict__ partial_o,                 // flattened [prod_cap * H_q, HEAD_DIM_T]
    float * __restrict__ partial_m,                 // flattened [prod_cap * H_q]
    float * __restrict__ partial_l,                 // flattened [prod_cap * H_q]
    int B,
    int H_q,
    int H_kv,
    int max_blocks_per_seq,
    int sub_per_blk,
    int max_reqs,
    int total_splits,
    float attn_scale,
    int use_bf16_window
) {
    static constexpr int SEG_DIM = seg_dim_for_hd<HEAD_DIM_T>();
    static constexpr int NUM_SEGS = num_segs_for_hd<HEAD_DIM_T>();
    static constexpr int SMEM_STRIDE = SEG_DIM + 8; // 72 (D=64) or 136 (D=128, 256)
    static constexpr int K_TILES = SEG_DIM / 16;    // 4 (D=64) or 8 (D=128, 256)
    static constexpr int SEG_O_TILES = SEG_DIM / 8; // 8 (D=64) or 16 (D=128, 256)
    static constexpr int N_O_TILES = HEAD_DIM_T / 8;// 8 (D=64), 16 (D=128), 32 (D=256)
    static constexpr int PAGE_BYTES = page_bytes_for_mode_hd<MODE, HEAD_DIM_T>();
    static constexpr int SEG_PAGE_BYTES = seg_page_bytes_for_mode<MODE, SEG_DIM>();
    static constexpr int K_SF_OFF = k_sf_off_for_mode<MODE, SEG_DIM>();
    static constexpr int K_QJL_OFF = k_qjl_off_for_seg<SEG_DIM>();
    static constexpr int K_GAM_OFF = k_gam_off_for_seg<SEG_DIM>();
    static constexpr int V_E8_OFF = v_e8_off_for_mode<MODE, SEG_DIM>();
    static constexpr int V_SF_OFF = v_sf_off_for_mode<MODE, SEG_DIM>();
    static constexpr float QJL_COEFF = qjl_coeff_for_seg<SEG_DIM>();

    __shared__ uint32_t s_tbl[528];
    __shared__ __half   s_q[NUM_SEGS][16][SMEM_STRIDE];
    __shared__ __half   s_q_qjl[MODE == 1 ? NUM_SEGS : 1][MODE == 1 ? 16 : 1][SMEM_STRIDE];
    __shared__ __half   s_kv[4][16][SMEM_STRIDE];
    __shared__ float    s_gamma[MODE == 1 ? 4 : 1][16];
    __shared__ uint8_t  s_centered[4][16];
    __shared__ int32_t  s_rmeta[5]; // [0]=r_slot, [1]=sink_mask, [2]=ring_lo, [3]=ring_hi, [4]=mu_ok

    int tid   = threadIdx.x;
    int wid   = tid >> 5;   // 0..3
    int lane  = tid & 31;   // 0..31
    int sub16 = tid & 15;   // 0..15
    int half  = lane >> 4;  // 0 or 1
    int gid   = lane >> 2;  // 0..7
    int tid4  = lane & 3;   // 0..3

    int h_kv = blockIdx.y;
    int b    = blockIdx.z;
    int gqa  = H_q / H_kv;

    int seq_len = seq_lens[b];
    int split_id = blockIdx.x * 4 + wid;
    int num_seq_blocks = (seq_len > 0) ? ((seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE) : 0;
    int blks_per_split = (num_seq_blocks + total_splits - 1) / total_splits;
    int blk_start = split_id * blks_per_split;
    int blk_end   = blk_start + blks_per_split;
    if (blk_end > num_seq_blocks) blk_end = num_seq_blocks;

    if ((blockIdx.x * 4) * blks_per_split >= num_seq_blocks || seq_len <= 0) {
        if (split_id < total_splits && tid4 == 0) {
            if (gid < gqa) {
                size_t p0 = ((size_t)b * H_q + (h_kv * gqa + gid)) * total_splits + split_id;
                partial_m[p0] = -1e30f; partial_l[p0] = 0.0f;
            }
            if (gid + 8 < gqa) {
                size_t p1 = ((size_t)b * H_q + (h_kv * gqa + gid + 8)) * total_splits + split_id;
                partial_m[p1] = -1e30f; partial_l[p1] = 0.0f;
            }
        }
        return;
    }

    // --- Single-Barrier CTA Prologue ---
    for (int i = tid; i < 528; i += 128) {
        s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    }
    if (tid == 0) {
        int rs = (req_slots != nullptr) ? req_slots[b] : -1;
        int re = (req_epochs != nullptr) ? req_epochs[b] : 0;
        if (ctrl != nullptr && rs >= 0 && rs < max_reqs && re > 0) {
            const int32_t *c_ptr = ctrl + (size_t)rs * CTRL_STRIDE;
            if (c_ptr[CTRL_EPOCH] == re) {
                s_rmeta[0] = rs;
                s_rmeta[1] = c_ptr[CTRL_SINK_MASK];
                s_rmeta[2] = c_ptr[CTRL_RING_LO];
                s_rmeta[3] = c_ptr[CTRL_RING_HI];
                s_rmeta[4] = c_ptr[CTRL_MU_VALID];
            } else {
                s_rmeta[0] = -1; s_rmeta[1] = 0; s_rmeta[2] = -1; s_rmeta[3] = -1; s_rmeta[4] = 0;
            }
        } else {
            s_rmeta[0] = -1; s_rmeta[1] = 0; s_rmeta[2] = -1; s_rmeta[3] = -1; s_rmeta[4] = 0;
        }
    }
    {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (HEAD_DIM_T == 64) {
            int qw_id = tid >> 3; // 0..15
            int sub8  = tid & 7;  // 0..7
            *reinterpret_cast<uint4*>(&s_q[0][qw_id][sub8 * 8]) =
                (qw_id < gqa) ? __ldg(reinterpret_cast<const uint4*>(q_rot_f16 + ((size_t)b * H_q + (h_kv * gqa + qw_id)) * 64 + sub8 * 8)) : z4;
            if constexpr (MODE == 1) {
                *reinterpret_cast<uint4*>(&s_q_qjl[0][qw_id][sub8 * 8]) =
                    (qw_id < gqa && q_qjl_f16 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(q_qjl_f16 + ((size_t)b * H_q + (h_kv * gqa + qw_id)) * 64 + sub8 * 8)) : z4;
            }
        } else {
            int hw_id = tid >> 4;
            int qg0 = hw_id;
            int qg1 = hw_id + 8;
            #pragma unroll
            for (int seg = 0; seg < NUM_SEGS; ++seg) {
                *reinterpret_cast<uint4*>(&s_q[seg][qg0][sub16 * 8]) =
                    (qg0 < gqa) ? __ldg(reinterpret_cast<const uint4*>(q_rot_f16 + ((size_t)b * H_q + (h_kv * gqa + qg0)) * HEAD_DIM_T + seg * 128 + sub16 * 8)) : z4;
                *reinterpret_cast<uint4*>(&s_q[seg][qg1][sub16 * 8]) =
                    (qg1 < gqa) ? __ldg(reinterpret_cast<const uint4*>(q_rot_f16 + ((size_t)b * H_q + (h_kv * gqa + qg1)) * HEAD_DIM_T + seg * 128 + sub16 * 8)) : z4;
                if constexpr (MODE == 1) {
                    *reinterpret_cast<uint4*>(&s_q_qjl[seg][qg0][sub16 * 8]) =
                        (qg0 < gqa && q_qjl_f16 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(q_qjl_f16 + ((size_t)b * H_q + (h_kv * gqa + qg0)) * HEAD_DIM_T + seg * 128 + sub16 * 8)) : z4;
                    *reinterpret_cast<uint4*>(&s_q_qjl[seg][qg1][sub16 * 8]) =
                        (qg1 < gqa && q_qjl_f16 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(q_qjl_f16 + ((size_t)b * H_q + (h_kv * gqa + qg1)) * HEAD_DIM_T + seg * 128 + sub16 * 8)) : z4;
                }
            }
        }
    }
    __syncthreads();

    if (blk_start >= blk_end) {
        if (split_id < total_splits && tid4 == 0) {
            if (gid < gqa) {
                size_t p0 = ((size_t)b * H_q + (h_kv * gqa + gid)) * total_splits + split_id;
                partial_m[p0] = -1e30f; partial_l[p0] = 0.0f;
            }
            if (gid + 8 < gqa) {
                size_t p1 = ((size_t)b * H_q + (h_kv * gqa + gid + 8)) * total_splits + split_id;
                partial_m[p1] = -1e30f; partial_l[p1] = 0.0f;
            }
        }
        return;
    }

    // All o_acc indices are strictly compile-time constants -> 100% registers, 0 local stack!
    float o_acc[N_O_TILES][4];
    #pragma unroll
    for (int i = 0; i < N_O_TILES; ++i) {
        o_acc[i][0] = 0.f; o_acc[i][1] = 0.f; o_acc[i][2] = 0.f; o_acc[i][3] = 0.f;
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float attn_scale_log2 = attn_scale * LOG2E_F;

    const int32_t *bt_row = block_tables + (size_t)b * max_blocks_per_seq;
    int recent_start = seq_len - RECENT_TOKENS;

    int vllm_blk_idx = blk_start / sub_per_blk;
    int sub_idx      = blk_start % sub_per_blk;
    int vllm_pb      = bt_row[vllm_blk_idx];

    #pragma unroll 1
    for (int blk_idx = blk_start; blk_idx < blk_end; ++blk_idx) {
        if (vllm_pb < 0) break;
        int tok_base = blk_idx * BLOCK_SIZE;
        int valid_toks = seq_len - tok_base;
        if (valid_toks > BLOCK_SIZE) valid_toks = BLOCK_SIZE;

        const uint8_t *page_ptr = paged_kv + (((size_t)vllm_pb * H_kv + h_kv) * sub_per_blk + sub_idx) * PAGE_BYTES;
        bool block_has_win = (use_bf16_window != 0) && (s_rmeta[0] >= 0) &&
                             ((tok_base < SINK_TOKENS) || (tok_base + BLOCK_SIZE > recent_start));
        bool fast_path = (!block_has_win) && (valid_toks == BLOCK_SIZE);

        // Prefetch buffers for single-segment modes (D=64, D=128)
        uint2    ve8_2 = make_uint2(0u, 0u);
        uint4    ve8_4 = make_uint4(0u, 0u, 0u, 0u);
        uint16_t v_sf_raw = 0u;
        uint8_t  v_sf_u8 = 0u;

        // --- STEP 1 & 2: Unpack K + Tensor Core `S = Q_rot @ K^T` (+ QJL) across segments ---
        float s0_0 = 0.f, s0_1 = 0.f, s0_2 = 0.f, s0_3 = 0.f;
        float s1_0 = 0.f, s1_1 = 0.f, s1_2 = 0.f, s1_3 = 0.f;

        #pragma unroll 1
        for (int seg = 0; seg < NUM_SEGS; ++seg) {
            const uint8_t *seg_ptr = page_ptr + seg * SEG_PAGE_BYTES;
            bool any_qjl = false;
            uint32_t qjl_w1 = 0u;
            uint2 qjl_w2 = make_uint2(0u, 0u);

            if (__builtin_expect(fast_path, 1)) {
                int tok = sub16;
                if constexpr (HEAD_DIM_T == 64) {
                    int col_base = half * 32;
                    if constexpr (MODE == 0) {
                        uint4 k0 = __ldg(&reinterpret_cast<const uint4*>(seg_ptr)[tok * 2 + half]);
                        uint16_t sf2 = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr + K_SF_OFF)[tok * 2 + half]);
                        if (half == 0) {
                            uint8_t cen = (sf2 & 0x80u) ? 1u : 0u;
                            s_centered[wid][tok] = cen;
                            if (cen && !s_rmeta[4] && err_flag != nullptr) atomicAdd(err_flag, 1);
                        }
                        __half2 sc0 = ue4m3_to_h2(static_cast<uint8_t>(sf2));
                        __half2 sc1 = ue4m3_to_h2(static_cast<uint8_t>(sf2 >> 8));
                        *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  0]) = unpack_u32_8e2m1_to_h2x4(k0.x, sc0);
                        *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  8]) = unpack_u32_8e2m1_to_h2x4(k0.y, sc0);
                        *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 16]) = unpack_u32_8e2m1_to_h2x4(k0.z, sc1);
                        *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 24]) = unpack_u32_8e2m1_to_h2x4(k0.w, sc1);
                    } else if constexpr (MODE == 1) {
                        uint2 ke2 = __ldg(&reinterpret_cast<const uint2*>(seg_ptr)[tok * 2 + half]);
                        qjl_w1 = __ldg(&reinterpret_cast<const uint32_t*>(seg_ptr + K_QJL_OFF)[tok * 2 + half]);
                        uint8_t sf_b = __ldg(&(seg_ptr + K_SF_OFF)[tok]);
                        if (half == 0) {
                            float gm = ue4m3_to_float(__ldg(&(seg_ptr + K_GAM_OFF)[tok]));
                            s_gamma[wid][tok] = gm;
                            uint8_t cen = (sf_b & 0x80u) ? 1u : 0u;
                            s_centered[wid][tok] = cen;
                            if (gm > 0.0f) any_qjl = true;
                            if (cen && !s_rmeta[4] && err_flag != nullptr) atomicAdd(err_flag, 1);
                        }
                        __half2 sc = ue4m3_to_h2(sf_b);
                        #define UNPK_KE8_D64(U32W, OFF) { \
                            uint32_t _u0 = decode_e8_e2m1_2kb(s_tbl, (U32W) & 0xFFFFu); \
                            uint32_t _u1 = decode_e8_e2m1_2kb(s_tbl, (U32W) >> 16); \
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF)])     = unpack_u32_8e2m1_to_h2x4(_u0, sc); \
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF) + 8]) = unpack_u32_8e2m1_to_h2x4(_u1, sc); \
                        }
                        UNPK_KE8_D64(ke2.x,  0)
                        UNPK_KE8_D64(ke2.y, 16)
                        #undef UNPK_KE8_D64
                    } else {
                        uint2 ke2 = __ldg(&reinterpret_cast<const uint2*>(seg_ptr)[tok * 2 + half]);
                        uint8_t ksf_b = __ldg(&(seg_ptr + K_SF_OFF)[tok]);
                        if (half == 0) {
                            uint8_t cen = (ksf_b & 0x80u) ? 1u : 0u;
                            s_centered[wid][tok] = cen;
                            if (cen && !s_rmeta[4] && err_flag != nullptr) atomicAdd(err_flag, 1);
                        }
                        __half2 sc = ue4m3_to_h2(ksf_b);
                        #define UNPK_KE8_D64_M2(U32W, OFF) { \
                            uint32_t _u0 = decode_e8_e2m1_2kb(s_tbl, (U32W) & 0xFFFFu); \
                            uint32_t _u1 = decode_e8_e2m1_2kb(s_tbl, (U32W) >> 16); \
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF)])     = unpack_u32_8e2m1_to_h2x4(_u0, sc); \
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF) + 8]) = unpack_u32_8e2m1_to_h2x4(_u1, sc); \
                        }
                        UNPK_KE8_D64_M2(ke2.x,  0)
                        UNPK_KE8_D64_M2(ke2.y, 16)
                        #undef UNPK_KE8_D64_M2
                    }
                    ve8_2 = __ldg(&reinterpret_cast<const uint2*>(seg_ptr + V_E8_OFF)[tok * 2 + half]);
                    if constexpr (MODE == 2) v_sf_u8 = __ldg(&(seg_ptr + V_SF_OFF)[tok]);
                    else                     v_sf_raw = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr + V_SF_OFF)[tok]);
                } else {
                    int col_base = half * 64;
                    if constexpr (MODE == 0) {
                        uint32_t sf4 = __ldg(&reinterpret_cast<const uint32_t*>(seg_ptr + K_SF_OFF)[tok * 2 + half]);
                        if (seg == 0 && half == 0) {
                            uint8_t cen = (sf4 & 0x80u) ? 1u : 0u;
                            s_centered[wid][tok] = cen;
                            if (cen && !s_rmeta[4] && err_flag != nullptr) atomicAdd(err_flag, 1);
                        }
                        {
                            uint4 k0 = __ldg(&reinterpret_cast<const uint4*>(seg_ptr)[tok * 4 + half * 2 + 0]);
                            __half2 sc0 = ue4m3_to_h2(static_cast<uint8_t>(sf4));
                            __half2 sc1 = ue4m3_to_h2(static_cast<uint8_t>(sf4 >> 8));
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  0]) = unpack_u32_8e2m1_to_h2x4(k0.x, sc0);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  8]) = unpack_u32_8e2m1_to_h2x4(k0.y, sc0);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 16]) = unpack_u32_8e2m1_to_h2x4(k0.z, sc1);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 24]) = unpack_u32_8e2m1_to_h2x4(k0.w, sc1);
                        }
                        {
                            uint4 k1 = __ldg(&reinterpret_cast<const uint4*>(seg_ptr)[tok * 4 + half * 2 + 1]);
                            __half2 sc2 = ue4m3_to_h2(static_cast<uint8_t>(sf4 >> 16));
                            __half2 sc3 = ue4m3_to_h2(static_cast<uint8_t>(sf4 >> 24));
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 32]) = unpack_u32_8e2m1_to_h2x4(k1.x, sc2);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 40]) = unpack_u32_8e2m1_to_h2x4(k1.y, sc2);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 48]) = unpack_u32_8e2m1_to_h2x4(k1.z, sc3);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 56]) = unpack_u32_8e2m1_to_h2x4(k1.w, sc3);
                        }
                    } else if constexpr (MODE == 1) {
                        uint4 ke4 = __ldg(&reinterpret_cast<const uint4*>(seg_ptr)[tok * 2 + half]);
                        qjl_w2 = __ldg(&reinterpret_cast<const uint2*>(seg_ptr + K_QJL_OFF)[tok * 2 + half]);
                        uint8_t sf_b = __ldg(&(seg_ptr + K_SF_OFF)[tok]);
                        if (half == 0) {
                            float gm = ue4m3_to_float(__ldg(&(seg_ptr + K_GAM_OFF)[tok]));
                            s_gamma[wid][tok] = gm;
                            if (gm > 0.0f) any_qjl = true;
                            if (seg == 0) {
                                uint8_t cen = (sf_b & 0x80u) ? 1u : 0u;
                                s_centered[wid][tok] = cen;
                                if (cen && !s_rmeta[4] && err_flag != nullptr) atomicAdd(err_flag, 1);
                            }
                        }
                        __half2 sc = ue4m3_to_h2(sf_b);
                        #define UNPK_KE8_PAIR(U32W, OFF) { \
                            uint32_t _u0 = decode_e8_e2m1_2kb(s_tbl, (U32W) & 0xFFFFu); \
                            uint32_t _u1 = decode_e8_e2m1_2kb(s_tbl, (U32W) >> 16); \
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF)])     = unpack_u32_8e2m1_to_h2x4(_u0, sc); \
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF) + 8]) = unpack_u32_8e2m1_to_h2x4(_u1, sc); \
                        }
                        UNPK_KE8_PAIR(ke4.x,  0)
                        UNPK_KE8_PAIR(ke4.y, 16)
                        UNPK_KE8_PAIR(ke4.z, 32)
                        UNPK_KE8_PAIR(ke4.w, 48)
                        #undef UNPK_KE8_PAIR
                    } else {
                        uint4 ke4 = __ldg(&reinterpret_cast<const uint4*>(seg_ptr)[tok * 2 + half]);
                        uint16_t ksf_raw = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr + K_SF_OFF)[tok]);
                        if (seg == 0 && half == 0) {
                            uint8_t cen = (ksf_raw & 0x8000u) ? 1u : 0u;
                            s_centered[wid][tok] = cen;
                            if (cen && !s_rmeta[4] && err_flag != nullptr) atomicAdd(err_flag, 1);
                        }
                        __half2 sc = f16_bits_to_clamped_h2(ksf_raw & 0x7FFFu);
                        #define UNPK_KE8_PAIR2(U32W, OFF) { \
                            uint32_t _u0 = decode_e8_e2m1_2kb(s_tbl, (U32W) & 0xFFFFu); \
                            uint32_t _u1 = decode_e8_e2m1_2kb(s_tbl, (U32W) >> 16); \
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF)])     = unpack_u32_8e2m1_to_h2x4(_u0, sc); \
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF) + 8]) = unpack_u32_8e2m1_to_h2x4(_u1, sc); \
                        }
                        UNPK_KE8_PAIR2(ke4.x,  0)
                        UNPK_KE8_PAIR2(ke4.y, 16)
                        UNPK_KE8_PAIR2(ke4.z, 32)
                        UNPK_KE8_PAIR2(ke4.w, 48)
                        #undef UNPK_KE8_PAIR2
                    }
                    if constexpr (HEAD_DIM_T == 128) {
                        ve8_4 = __ldg(&reinterpret_cast<const uint4*>(seg_ptr + V_E8_OFF)[tok * 2 + half]);
                        v_sf_raw = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr + V_SF_OFF)[tok]);
                    }
                }
            } else {
                // SLOW PATH (sink 0..3, circular recent last 64, or partial tail block)
                int rs = s_rmeta[0];
                int smask = s_rmeta[1];
                int rlo = s_rmeta[2];
                int rhi = s_rmeta[3];
                constexpr int TP_ITERS = (HEAD_DIM_T == 64) ? 4 : 8;
                constexpr int TOKS_PER_ITER = (HEAD_DIM_T == 64) ? 4 : 2;
                constexpr int SEG_LANES = SEG_DIM / 8;
                int grp_in_w = (HEAD_DIM_T == 64) ? (lane >> 3) : half;
                int sub_lane = (HEAD_DIM_T == 64) ? (lane & 7)  : sub16;
                int d_off    = seg * SEG_DIM + sub_lane * 8;

                #pragma unroll 1
                for (int tp = 0; tp < TP_ITERS; ++tp) {
                    int tok = tp * TOKS_PER_ITER + grp_in_w;
                    int abs_pos = tok_base + tok;
                    if (sub_lane == 0) {
                        if constexpr (MODE == 1) s_gamma[wid][tok] = 0.0f;
                        if (seg == 0) s_centered[wid][tok] = 0u;
                    }
                    float kv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    if (tok < valid_toks) {
                        bool handled_bf16 = false;
                        if (block_has_win && rs >= 0) {
                            bool is_sink = (abs_pos < SINK_TOKENS && bf16_sink_k != nullptr && ((smask >> abs_pos) & 1));
                            bool is_rec  = (!is_sink && abs_pos >= recent_start && bf16_recent_k != nullptr && abs_pos >= rlo && abs_pos < rhi);
                            if (is_sink || is_rec) {
                                size_t src_off = is_sink
                                    ? ((((size_t)rs * SINK_TOKENS + abs_pos) * H_kv + h_kv) * HEAD_DIM_T + d_off)
                                    : ((((size_t)rs * RECENT_TOKENS + (abs_pos & (RECENT_TOKENS - 1))) * H_kv + h_kv) * HEAD_DIM_T + d_off);
                                load_bf16x8((is_sink ? bf16_sink_k : bf16_recent_k) + src_off, kv);
                                if (rht_signs_k != nullptr) {
                                    float4 rs0 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + d_off));
                                    float4 rs1 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + d_off + 4));
                                    kv[0] *= rs0.x; kv[1] *= rs0.y; kv[2] *= rs0.z; kv[3] *= rs0.w;
                                    kv[4] *= rs1.x; kv[5] *= rs1.y; kv[6] *= rs1.z; kv[7] *= rs1.w;
                                }
                                rht_seg8<SEG_DIM>(kv, sub_lane);
                                handled_bf16 = true;
                            }
                        }
                        if (!handled_bf16) {
                            if constexpr (MODE == 0) {
                                uint32_t u = __ldg(&reinterpret_cast<const uint32_t*>(seg_ptr)[tok * SEG_LANES + sub_lane]);
                                uint8_t sf_b = __ldg(&(seg_ptr + K_SF_OFF)[tok * (SEG_LANES / 2) + (sub_lane >> 1)]);
                                unpack_u32_8e2m1_scaled(u, ue4m3_to_float(sf_b), kv);
                                if (seg == 0 && sub_lane == 0) {
                                    uint8_t cen = (sf_b & 0x80u) ? 1u : 0u;
                                    s_centered[wid][tok] = cen;
                                    if (cen && !s_rmeta[4] && err_flag != nullptr) atomicAdd(err_flag, 1);
                                }
                            } else if constexpr (MODE == 1) {
                                uint16_t code = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr)[tok * SEG_LANES + sub_lane]);
                                uint8_t sf_b  = __ldg(&(seg_ptr + K_SF_OFF)[tok]);
                                unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, code), ue4m3_to_float(sf_b), kv);
                                if (sub_lane == 0) {
                                    float gm = ue4m3_to_float(__ldg(&(seg_ptr + K_GAM_OFF)[tok]));
                                    s_gamma[wid][tok] = gm;
                                    if (gm > 0.0f) any_qjl = true;
                                    if (seg == 0) {
                                        uint8_t cen = (sf_b & 0x80u) ? 1u : 0u;
                                        s_centered[wid][tok] = cen;
                                        if (cen && !s_rmeta[4] && err_flag != nullptr) atomicAdd(err_flag, 1);
                                    }
                                }
                            } else {
                                uint16_t code = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr)[tok * SEG_LANES + sub_lane]);
                                if constexpr (HEAD_DIM_T == 64) {
                                    uint8_t ksf_b = __ldg(&(seg_ptr + K_SF_OFF)[tok]);
                                    unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, code), ue4m3_to_float(ksf_b), kv);
                                    if (sub_lane == 0) {
                                        uint8_t cen = (ksf_b & 0x80u) ? 1u : 0u;
                                        s_centered[wid][tok] = cen;
                                        if (cen && !s_rmeta[4] && err_flag != nullptr) atomicAdd(err_flag, 1);
                                    }
                                } else {
                                    uint16_t ksf_raw = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr + K_SF_OFF)[tok]);
                                    unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, code), f16_bits_to_float(ksf_raw & 0x7FFFu), kv);
                                    if (seg == 0 && sub_lane == 0) {
                                        uint8_t cen = (ksf_raw & 0x8000u) ? 1u : 0u;
                                        s_centered[wid][tok] = cen;
                                        if (cen && !s_rmeta[4] && err_flag != nullptr) atomicAdd(err_flag, 1);
                                    }
                                }
                            }
                        }
                    }
                    uint4 kh4;
                    kh4.x = f2_to_h2_u32_clamped(kv[0], kv[1]);
                    kh4.y = f2_to_h2_u32_clamped(kv[2], kv[3]);
                    kh4.z = f2_to_h2_u32_clamped(kv[4], kv[5]);
                    kh4.w = f2_to_h2_u32_clamped(kv[6], kv[7]);
                    *reinterpret_cast<uint4*>(&s_kv[wid][tok][sub_lane * 8]) = kh4;
                }
            }
            __syncwarp();

            // Tensor Core `S += Q_rot[seg] @ K[seg]^T`
            #pragma unroll
            for (int kt = 0; kt < K_TILES; ++kt) {
                int k_base = kt * 16;
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_q[seg][lane & 15][k_base + ((lane >> 4) * 8)]);
                ldmatrix_x2(b0, b1, &s_kv[wid][lane & 7][k_base + (((lane >> 3) & 1) * 8)]);
                mma_m16n8k16_f32_f16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1, s0_0, s0_1, s0_2, s0_3);
                ldmatrix_x2(b0, b1, &s_kv[wid][8 + (lane & 7)][k_base + (((lane >> 3) & 1) * 8)]);
                mma_m16n8k16_f32_f16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b0, b1, s1_0, s1_1, s1_2, s1_3);
            }

            // STEP 2B (MODE == 1): Tensor Core QJL Residual for this segment
            if constexpr (MODE == 1) {
                if (__any_sync(0xFFFFFFFFu, any_qjl)) {
                    __syncwarp();
                    if (__builtin_expect(fast_path, 1)) {
                        int tok = sub16;
                        if constexpr (HEAD_DIM_T == 64) {
                            int col_base = half * 32;
                            uint32_t nw = ~qjl_w1;
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  0]) = qjl_nbyte_to_h2x4(nw & 0xFFu);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  8]) = qjl_nbyte_to_h2x4((nw >> 8) & 0xFFu);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 16]) = qjl_nbyte_to_h2x4((nw >> 16) & 0xFFu);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 24]) = qjl_nbyte_to_h2x4((nw >> 24) & 0xFFu);
                        } else {
                            int col_base = half * 64;
                            uint32_t nw0 = ~qjl_w2.x;
                            uint32_t nw1 = ~qjl_w2.y;
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  0]) = qjl_nbyte_to_h2x4(nw0 & 0xFFu);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  8]) = qjl_nbyte_to_h2x4((nw0 >> 8) & 0xFFu);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 16]) = qjl_nbyte_to_h2x4((nw0 >> 16) & 0xFFu);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 24]) = qjl_nbyte_to_h2x4((nw0 >> 24) & 0xFFu);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 32]) = qjl_nbyte_to_h2x4(nw1 & 0xFFu);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 40]) = qjl_nbyte_to_h2x4((nw1 >> 8) & 0xFFu);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 48]) = qjl_nbyte_to_h2x4((nw1 >> 16) & 0xFFu);
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 56]) = qjl_nbyte_to_h2x4((nw1 >> 24) & 0xFFu);
                        }
                    } else {
                        constexpr int TP_ITERS = (HEAD_DIM_T == 64) ? 4 : 8;
                        constexpr int TOKS_PER_ITER = (HEAD_DIM_T == 64) ? 4 : 2;
                        constexpr int QJL_WORDS = SEG_DIM / 32; // 2 (D=64) or 4 (D=128/256)
                        int grp_in_w = (HEAD_DIM_T == 64) ? (lane >> 3) : half;
                        int sub_lane = (HEAD_DIM_T == 64) ? (lane & 7)  : sub16;
                        #pragma unroll 1
                        for (int tp = 0; tp < TP_ITERS; ++tp) {
                            int tok = tp * TOKS_PER_ITER + grp_in_w;
                            uint32_t b8 = 0u;
                            if (tok < valid_toks && s_gamma[wid][tok] > 0.0f) {
                                uint32_t qw = __ldg(&reinterpret_cast<const uint32_t*>(seg_ptr + K_QJL_OFF)[tok * QJL_WORDS + (sub_lane >> 2)]);
                                b8 = (qw >> ((sub_lane & 3) * 8)) & 0xFFu;
                            }
                            *reinterpret_cast<uint4*>(&s_kv[wid][tok][sub_lane * 8]) = qjl_nbyte_to_h2x4((~b8) & 0xFFu);
                        }
                    }
                    __syncwarp();

                    float q0_0 = 0.f, q0_1 = 0.f, q0_2 = 0.f, q0_3 = 0.f;
                    float q1_0 = 0.f, q1_1 = 0.f, q1_2 = 0.f, q1_3 = 0.f;
                    #pragma unroll
                    for (int kt = 0; kt < K_TILES; ++kt) {
                        int k_base = kt * 16;
                        uint32_t a0, a1, a2, a3, b0, b1;
                        ldmatrix_x4(a0, a1, a2, a3, &s_q_qjl[seg][lane & 15][k_base + ((lane >> 4) * 8)]);
                        ldmatrix_x2(b0, b1, &s_kv[wid][lane & 7][k_base + (((lane >> 3) & 1) * 8)]);
                        mma_m16n8k16_f32_f16(q0_0, q0_1, q0_2, q0_3, a0, a1, a2, a3, b0, b1, q0_0, q0_1, q0_2, q0_3);
                        ldmatrix_x2(b0, b1, &s_kv[wid][8 + (lane & 7)][k_base + (((lane >> 3) & 1) * 8)]);
                        mma_m16n8k16_f32_f16(q1_0, q1_1, q1_2, q1_3, a0, a1, a2, a3, b0, b1, q1_0, q1_1, q1_2, q1_3);
                    }
                    int qc0 = 2 * tid4;
                    float g00 = QJL_COEFF * s_gamma[wid][qc0];
                    float g01 = QJL_COEFF * s_gamma[wid][qc0 + 1];
                    float g10 = QJL_COEFF * s_gamma[wid][qc0 + 8];
                    float g11 = QJL_COEFF * s_gamma[wid][qc0 + 9];
                    s0_0 = fmaf(g00, q0_0, s0_0); s0_1 = fmaf(g01, q0_1, s0_1);
                    s0_2 = fmaf(g00, q0_2, s0_2); s0_3 = fmaf(g01, q0_3, s0_3);
                    s1_0 = fmaf(g10, q1_0, s1_0); s1_1 = fmaf(g11, q1_1, s1_1);
                    s1_2 = fmaf(g10, q1_2, s1_2); s1_3 = fmaf(g11, q1_3, s1_3);
                }
            }
            if constexpr (NUM_SEGS > 1) {
                __syncwarp();
            }
        }

        // --- STEP 3: Restore `+q_dot_mu` & Native Base-2 `exp2f` Online Softmax ---
        int c00 = 2 * tid4;
        int c01 = c00 + 1;
        int c10 = c00 + 8;
        int c11 = c00 + 9;
        {
            uint8_t cen00 = s_centered[wid][c00];
            uint8_t cen01 = s_centered[wid][c01];
            uint8_t cen10 = s_centered[wid][c10];
            uint8_t cen11 = s_centered[wid][c11];
            if ((cen00 | cen01 | cen10 | cen11) != 0u) {
                float qmu0 = (gid < gqa) ? __ldg(&q_dot_mu[(size_t)b * H_q + (h_kv * gqa + gid)]) : 0.0f;
                float qmu1 = (gid + 8 < gqa) ? __ldg(&q_dot_mu[(size_t)b * H_q + (h_kv * gqa + gid + 8)]) : 0.0f;
                if (cen00) { s0_0 += qmu0; s0_2 += qmu1; }
                if (cen01) { s0_1 += qmu0; s0_3 += qmu1; }
                if (cen10) { s1_0 += qmu0; s1_2 += qmu1; }
                if (cen11) { s1_1 += qmu0; s1_3 += qmu1; }
            }
        }

        if (__builtin_expect(valid_toks == BLOCK_SIZE, 1)) {
            s0_0 *= attn_scale_log2; s0_1 *= attn_scale_log2;
            s0_2 *= attn_scale_log2; s0_3 *= attn_scale_log2;
            s1_0 *= attn_scale_log2; s1_1 *= attn_scale_log2;
            s1_2 *= attn_scale_log2; s1_3 *= attn_scale_log2;
        } else {
            s0_0 = (c00 < valid_toks) ? (s0_0 * attn_scale_log2) : -1e30f;
            s0_1 = (c01 < valid_toks) ? (s0_1 * attn_scale_log2) : -1e30f;
            s0_2 = (c00 < valid_toks) ? (s0_2 * attn_scale_log2) : -1e30f;
            s0_3 = (c01 < valid_toks) ? (s0_3 * attn_scale_log2) : -1e30f;
            s1_0 = (c10 < valid_toks) ? (s1_0 * attn_scale_log2) : -1e30f;
            s1_1 = (c11 < valid_toks) ? (s1_1 * attn_scale_log2) : -1e30f;
            s1_2 = (c10 < valid_toks) ? (s1_2 * attn_scale_log2) : -1e30f;
            s1_3 = (c11 < valid_toks) ? (s1_3 * attn_scale_log2) : -1e30f;
        }

        float mb0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
        float mb1 = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xFFFFFFFFu, mb0, 1, 4));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xFFFFFFFFu, mb0, 2, 4));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xFFFFFFFFu, mb1, 1, 4));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xFFFFFFFFu, mb1, 2, 4));

        float mn0 = fmaxf(m0, mb0);
        float mn1 = fmaxf(m1, mb1);
        float al0 = (m0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
        float al1 = (m1 > -1e29f) ? exp2f(m1 - mn1) : 0.0f;

        float p0_0 = (c00 < valid_toks) ? exp2f(s0_0 - mn0) : 0.0f;
        float p0_1 = (c01 < valid_toks) ? exp2f(s0_1 - mn0) : 0.0f;
        float p1_0 = (c10 < valid_toks) ? exp2f(s1_0 - mn0) : 0.0f;
        float p1_1 = (c11 < valid_toks) ? exp2f(s1_1 - mn0) : 0.0f;

        float p0_2 = (c00 < valid_toks) ? exp2f(s0_2 - mn1) : 0.0f;
        float p0_3 = (c01 < valid_toks) ? exp2f(s0_3 - mn1) : 0.0f;
        float p1_2 = (c10 < valid_toks) ? exp2f(s1_2 - mn1) : 0.0f;
        float p1_3 = (c11 < valid_toks) ? exp2f(s1_3 - mn1) : 0.0f;

        float lb0 = (p0_0 + p0_1) + (p1_0 + p1_1);
        float lb1 = (p0_2 + p0_3) + (p1_2 + p1_3);
        lb0 += __shfl_xor_sync(0xFFFFFFFFu, lb0, 1, 4);
        lb0 += __shfl_xor_sync(0xFFFFFFFFu, lb0, 2, 4);
        lb1 += __shfl_xor_sync(0xFFFFFFFFu, lb1, 1, 4);
        lb1 += __shfl_xor_sync(0xFFFFFFFFu, lb1, 2, 4);

        l0 = l0 * al0 + lb0;
        l1 = l1 * al1 + lb1;
        m0 = mn0;
        m1 = mn1;

        #pragma unroll
        for (int i = 0; i < N_O_TILES; ++i) {
            o_acc[i][0] *= al0; o_acc[i][1] *= al0;
            o_acc[i][2] *= al1; o_acc[i][3] *= al1;
        }

        uint32_t pa0 = f2_to_h2_u32(p0_0, p0_1);
        uint32_t pa1 = f2_to_h2_u32(p0_2, p0_3);
        uint32_t pa2 = f2_to_h2_u32(p1_0, p1_1);
        uint32_t pa3 = f2_to_h2_u32(p1_2, p1_3);

        // Helper lambda to unpack V segment `seg_c` into `s_kv[wid]`
        auto unpack_v_seg = [&](int seg_c) {
            const uint8_t *v_seg_ptr = page_ptr + seg_c * SEG_PAGE_BYTES;
            if (__builtin_expect(fast_path, 1)) {
                int tok = sub16;
                if constexpr (HEAD_DIM_T == 64) {
                    int col_base = half * 32;
                    __half2 vsc = (MODE == 2) ? ue4m3_to_h2(v_sf_u8) : f16_bits_to_clamped_h2(v_sf_raw);
                    #define UNPK_VE8_D64(U32W, OFF) { \
                        uint32_t _u0 = decode_e8_e2m1_2kb(s_tbl, (U32W) & 0xFFFFu); \
                        uint32_t _u1 = decode_e8_e2m1_2kb(s_tbl, (U32W) >> 16); \
                        *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF)])     = unpack_u32_8e2m1_to_h2x4(_u0, vsc); \
                        *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF) + 8]) = unpack_u32_8e2m1_to_h2x4(_u1, vsc); \
                    }
                    UNPK_VE8_D64(ve8_2.x,  0)
                    UNPK_VE8_D64(ve8_2.y, 16)
                    #undef UNPK_VE8_D64
                } else {
                    int col_base = half * 64;
                    uint4 v4;
                    uint16_t vsf;
                    if constexpr (HEAD_DIM_T == 128) {
                        v4 = ve8_4;
                        vsf = v_sf_raw;
                    } else {
                        v4 = __ldg(&reinterpret_cast<const uint4*>(v_seg_ptr + V_E8_OFF)[tok * 2 + half]);
                        vsf = __ldg(&reinterpret_cast<const uint16_t*>(v_seg_ptr + V_SF_OFF)[tok]);
                    }
                    __half2 vsc = f16_bits_to_clamped_h2(vsf);
                    #define UNPK_VE8_PAIR(U32W, OFF) { \
                        uint32_t _u0 = decode_e8_e2m1_2kb(s_tbl, (U32W) & 0xFFFFu); \
                        uint32_t _u1 = decode_e8_e2m1_2kb(s_tbl, (U32W) >> 16); \
                        *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF)])     = unpack_u32_8e2m1_to_h2x4(_u0, vsc); \
                        *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF) + 8]) = unpack_u32_8e2m1_to_h2x4(_u1, vsc); \
                    }
                    UNPK_VE8_PAIR(v4.x,  0)
                    UNPK_VE8_PAIR(v4.y, 16)
                    UNPK_VE8_PAIR(v4.z, 32)
                    UNPK_VE8_PAIR(v4.w, 48)
                    #undef UNPK_VE8_PAIR
                }
            } else {
                int rs = s_rmeta[0];
                int smask = s_rmeta[1];
                int rlo = s_rmeta[2];
                int rhi = s_rmeta[3];
                constexpr int TP_ITERS = (HEAD_DIM_T == 64) ? 4 : 8;
                constexpr int TOKS_PER_ITER = (HEAD_DIM_T == 64) ? 4 : 2;
                constexpr int SEG_LANES = SEG_DIM / 8;
                int grp_in_w = (HEAD_DIM_T == 64) ? (lane >> 3) : half;
                int sub_lane = (HEAD_DIM_T == 64) ? (lane & 7)  : sub16;
                int d_off    = seg_c * SEG_DIM + sub_lane * 8;
                #pragma unroll 1
                for (int tp = 0; tp < TP_ITERS; ++tp) {
                    int tok = tp * TOKS_PER_ITER + grp_in_w;
                    int abs_pos = tok_base + tok;
                    float vv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    if (tok < valid_toks) {
                        bool handled_bf16 = false;
                        if (block_has_win && rs >= 0) {
                            bool is_sink = (abs_pos < SINK_TOKENS && bf16_sink_v != nullptr && ((smask >> abs_pos) & 1));
                            bool is_rec  = (!is_sink && abs_pos >= recent_start && bf16_recent_v != nullptr && abs_pos >= rlo && abs_pos < rhi);
                            if (is_sink || is_rec) {
                                size_t src_off = is_sink
                                    ? ((((size_t)rs * SINK_TOKENS + abs_pos) * H_kv + h_kv) * HEAD_DIM_T + d_off)
                                    : ((((size_t)rs * RECENT_TOKENS + (abs_pos & (RECENT_TOKENS - 1))) * H_kv + h_kv) * HEAD_DIM_T + d_off);
                                load_bf16x8((is_sink ? bf16_sink_v : bf16_recent_v) + src_off, vv);
                                if (rht_signs_v != nullptr) {
                                    float4 rs0 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + d_off));
                                    float4 rs1 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + d_off + 4));
                                    vv[0] *= rs0.x; vv[1] *= rs0.y; vv[2] *= rs0.z; vv[3] *= rs0.w;
                                    vv[4] *= rs1.x; vv[5] *= rs1.y; vv[6] *= rs1.z; vv[7] *= rs1.w;
                                }
                                rht_seg8<SEG_DIM>(vv, sub_lane);
                                handled_bf16 = true;
                            }
                        }
                        if (!handled_bf16) {
                            uint16_t v_code = __ldg(&reinterpret_cast<const uint16_t*>(v_seg_ptr + V_E8_OFF)[tok * SEG_LANES + sub_lane]);
                            float v_sc;
                            if constexpr (HEAD_DIM_T == 64 && MODE == 2) {
                                v_sc = ue4m3_to_float(__ldg(&(v_seg_ptr + V_SF_OFF)[tok]));
                            } else {
                                v_sc = f16_bits_to_float(__ldg(&reinterpret_cast<const uint16_t*>(v_seg_ptr + V_SF_OFF)[tok]));
                            }
                            unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, v_code), v_sc, vv);
                        }
                    }
                    uint4 vh4;
                    vh4.x = f2_to_h2_u32_clamped(vv[0], vv[1]);
                    vh4.y = f2_to_h2_u32_clamped(vv[2], vv[3]);
                    vh4.z = f2_to_h2_u32_clamped(vv[4], vv[5]);
                    vh4.w = f2_to_h2_u32_clamped(vv[6], vv[7]);
                    *reinterpret_cast<uint4*>(&s_kv[wid][tok][sub_lane * 8]) = vh4;
                }
            }
        };

        // --- STEP 4 & 5: Unpack V & Tensor Core `O_rot += P @ V` (Compile-Time Constant o_acc Indexing!) ---
        __syncwarp();
        unpack_v_seg(0);
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < SEG_O_TILES; ++i) {
            uint32_t vb0, vb1;
            ldmatrix_x2_trans(vb0, vb1, &s_kv[wid][lane & 15][i * 8]);
            mma_m16n8k16_f32_f16(
                o_acc[i][0], o_acc[i][1], o_acc[i][2], o_acc[i][3],
                pa0, pa1, pa2, pa3, vb0, vb1,
                o_acc[i][0], o_acc[i][1], o_acc[i][2], o_acc[i][3]);
        }

        if constexpr (HEAD_DIM_T == 256) {
            __syncwarp();
            unpack_v_seg(1);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, &s_kv[wid][lane & 15][i * 8]);
                mma_m16n8k16_f32_f16(
                    o_acc[16 + i][0], o_acc[16 + i][1], o_acc[16 + i][2], o_acc[16 + i][3],
                    pa0, pa1, pa2, pa3, vb0, vb1,
                    o_acc[16 + i][0], o_acc[16 + i][1], o_acc[16 + i][2], o_acc[16 + i][3]);
            }
        }
        __syncwarp();

        ++sub_idx;
        if (sub_idx == sub_per_blk) {
            sub_idx = 0;
            ++vllm_blk_idx;
            if (blk_idx + 1 < blk_end) {
                vllm_pb = bt_row[vllm_blk_idx];
            }
        }
    }

    // --- Epilogue: Write Flattened Warp Partial (m_log2, l, O_rot) ---
    if (gid < gqa) {
        size_t p_idx = ((size_t)b * H_q + (h_kv * gqa + gid)) * total_splits + split_id;
        if (tid4 == 0) { partial_m[p_idx] = m0; partial_l[p_idx] = l0; }
        float *po = partial_o + p_idx * HEAD_DIM_T;
        #pragma unroll
        for (int i = 0; i < N_O_TILES; ++i) {
            *reinterpret_cast<float2*>(&po[i * 8 + 2 * tid4]) = make_float2(o_acc[i][0], o_acc[i][1]);
        }
    }
    if (gid + 8 < gqa) {
        size_t p_idx = ((size_t)b * H_q + (h_kv * gqa + gid + 8)) * total_splits + split_id;
        if (tid4 == 0) { partial_m[p_idx] = m1; partial_l[p_idx] = l1; }
        float *po = partial_o + p_idx * HEAD_DIM_T;
        #pragma unroll
        for (int i = 0; i < N_O_TILES; ++i) {
            *reinterpret_cast<float2*>(&po[i * 8 + 2 * tid4]) = make_float2(o_acc[i][2], o_acc[i][3]);
        }
    }
}

// =============================================================================
// KERNEL B2: Exact LSE Split-K Reduce + Single Epilogue Inverse `H_64`/`H_128`/`2xH_128`
// =============================================================================
template <int HEAD_DIM_T>
__global__ void __launch_bounds__(LaunchCfg<HEAD_DIM_T>::REDUCE_THREADS, 2)
e8_kv_splitk_reduce_kernel(
    const float * __restrict__ partial_o,       // flattened [prod_cap * H_q, HEAD_DIM_T]
    const float * __restrict__ partial_m,       // flattened [prod_cap * H_q]
    const float * __restrict__ partial_l,       // flattened [prod_cap * H_q]
    const float * __restrict__ rht_signs_v,     // [HEAD_DIM_T]
    __nv_bfloat16 * __restrict__ out,           // [B, H_q, HEAD_DIM_T]
    int H_q,
    int num_splits
) {
    static constexpr int SEG_DIM = seg_dim_for_hd<HEAD_DIM_T>();
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_o[16][HEAD_DIM_T];

    int tid      = threadIdx.x;
    int hw       = (HEAD_DIM_T == 64) ? (tid >> 3) : (tid >> 4); // 0..15
    int sub_lane = (HEAD_DIM_T == 64) ? (tid & 7)  : (tid & 15); // 0..7 or 0..15
    int h_q      = blockIdx.x;
    int b        = blockIdx.y;

    size_t base_ml = ((size_t)b * H_q + h_q) * num_splits;

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (int s = hw; s < num_splits; s += 16) {
        float ls = __ldg(&partial_l[base_ml + s]);
        if (ls > 0.0f) {
            float ms = __ldg(&partial_m[base_ml + s]);
            float mn = fmaxf(m_loc, ms);
            float a_old = (l_loc > 0.0f) ? exp2f(m_loc - mn) : 0.0f;
            float a_new = exp2f(ms - mn);
            l_loc = l_loc * a_old + ls * a_new;
            m_loc = mn;
            const float *po0 = partial_o + (base_ml + s) * HEAD_DIM_T + sub_lane * 8;
            float4 v0 = __ldg(reinterpret_cast<const float4*>(po0));
            float4 v1 = __ldg(reinterpret_cast<const float4*>(po0 + 4));
            acc0[0] = fmaf(a_new, v0.x, acc0[0] * a_old);
            acc0[1] = fmaf(a_new, v0.y, acc0[1] * a_old);
            acc0[2] = fmaf(a_new, v0.z, acc0[2] * a_old);
            acc0[3] = fmaf(a_new, v0.w, acc0[3] * a_old);
            acc0[4] = fmaf(a_new, v1.x, acc0[4] * a_old);
            acc0[5] = fmaf(a_new, v1.y, acc0[5] * a_old);
            acc0[6] = fmaf(a_new, v1.z, acc0[6] * a_old);
            acc0[7] = fmaf(a_new, v1.w, acc0[7] * a_old);
            if constexpr (HEAD_DIM_T == 256) {
                const float *po1 = po0 + 128;
                float4 u0 = __ldg(reinterpret_cast<const float4*>(po1));
                float4 u1 = __ldg(reinterpret_cast<const float4*>(po1 + 4));
                acc1[0] = fmaf(a_new, u0.x, acc1[0] * a_old);
                acc1[1] = fmaf(a_new, u0.y, acc1[1] * a_old);
                acc1[2] = fmaf(a_new, u0.z, acc1[2] * a_old);
                acc1[3] = fmaf(a_new, u0.w, acc1[3] * a_old);
                acc1[4] = fmaf(a_new, u1.x, acc1[4] * a_old);
                acc1[5] = fmaf(a_new, u1.y, acc1[5] * a_old);
                acc1[6] = fmaf(a_new, u1.z, acc1[6] * a_old);
                acc1[7] = fmaf(a_new, u1.w, acc1[7] * a_old);
            }
        }
    }

    if (sub_lane == 0) {
        s_m[hw] = m_loc;
        s_l[hw] = l_loc;
    }
    *reinterpret_cast<float4*>(&s_o[hw][sub_lane * 8 + 0]) = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
    *reinterpret_cast<float4*>(&s_o[hw][sub_lane * 8 + 4]) = make_float4(acc0[4], acc0[5], acc0[6], acc0[7]);
    if constexpr (HEAD_DIM_T == 256) {
        *reinterpret_cast<float4*>(&s_o[hw][128 + sub_lane * 8 + 0]) = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
        *reinterpret_cast<float4*>(&s_o[hw][128 + sub_lane * 8 + 4]) = make_float4(acc1[4], acc1[5], acc1[6], acc1[7]);
    }
    __syncthreads();

    if (hw != 0) return;

    float m_tot = -1e30f;
    float l_tot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc0[j] = 0.0f;
        if constexpr (HEAD_DIM_T == 256) acc1[j] = 0.0f;
    }

    #pragma unroll 1
    for (int i = 0; i < 16; ++i) {
        float li = s_l[i];
        if (li > 0.0f) {
            float mi = s_m[i];
            float mn = fmaxf(m_tot, mi);
            float a_old = (l_tot > 0.0f) ? exp2f(m_tot - mn) : 0.0f;
            float a_new = exp2f(mi - mn);
            l_tot = l_tot * a_old + li * a_new;
            m_tot = mn;
            float4 v0 = *reinterpret_cast<const float4*>(&s_o[i][sub_lane * 8 + 0]);
            float4 v1 = *reinterpret_cast<const float4*>(&s_o[i][sub_lane * 8 + 4]);
            acc0[0] = fmaf(a_new, v0.x, acc0[0] * a_old);
            acc0[1] = fmaf(a_new, v0.y, acc0[1] * a_old);
            acc0[2] = fmaf(a_new, v0.z, acc0[2] * a_old);
            acc0[3] = fmaf(a_new, v0.w, acc0[3] * a_old);
            acc0[4] = fmaf(a_new, v1.x, acc0[4] * a_old);
            acc0[5] = fmaf(a_new, v1.y, acc0[5] * a_old);
            acc0[6] = fmaf(a_new, v1.z, acc0[6] * a_old);
            acc0[7] = fmaf(a_new, v1.w, acc0[7] * a_old);
            if constexpr (HEAD_DIM_T == 256) {
                float4 u0 = *reinterpret_cast<const float4*>(&s_o[i][128 + sub_lane * 8 + 0]);
                float4 u1 = *reinterpret_cast<const float4*>(&s_o[i][128 + sub_lane * 8 + 4]);
                acc1[0] = fmaf(a_new, u0.x, acc1[0] * a_old);
                acc1[1] = fmaf(a_new, u0.y, acc1[1] * a_old);
                acc1[2] = fmaf(a_new, u0.z, acc1[2] * a_old);
                acc1[3] = fmaf(a_new, u0.w, acc1[3] * a_old);
                acc1[4] = fmaf(a_new, u1.x, acc1[4] * a_old);
                acc1[5] = fmaf(a_new, u1.y, acc1[5] * a_old);
                acc1[6] = fmaf(a_new, u1.z, acc1[6] * a_old);
                acc1[7] = fmaf(a_new, u1.w, acc1[7] * a_old);
            }
        }
    }

    float inv_l = (l_tot > 1e-30f) ? (1.0f / l_tot) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc0[j] *= inv_l;

    rht_seg8<SEG_DIM>(acc0, sub_lane);
    if (rht_signs_v != nullptr) {
        float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub_lane * 8));
        float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub_lane * 8 + 4));
        acc0[0] *= s0.x; acc0[1] *= s0.y; acc0[2] *= s0.z; acc0[3] *= s0.w;
        acc0[4] *= s1.x; acc0[5] *= s1.y; acc0[6] *= s1.z; acc0[7] *= s1.w;
    }
    store_bf16x8(out + ((size_t)b * H_q + h_q) * HEAD_DIM_T + sub_lane * 8, acc0);

    if constexpr (HEAD_DIM_T == 256) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc1[j] *= inv_l;
        rht128_halfwarp8(acc1, sub_lane);
        if (rht_signs_v != nullptr) {
            float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + 128 + sub_lane * 8));
            float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + 128 + sub_lane * 8 + 4));
            acc1[0] *= s0.x; acc1[1] *= s0.y; acc1[2] *= s0.z; acc1[3] *= s0.w;
            acc1[4] *= s1.x; acc1[5] *= s1.y; acc1[6] *= s1.z; acc1[7] *= s1.w;
        }
        store_bf16x8(out + ((size_t)b * H_q + h_q) * HEAD_DIM_T + 128 + sub_lane * 8, acc1);
    }
}

// =============================================================================
// KERNEL C1: Unrotated BF16 Range Dequant (Reference Parity + Legacy Prefill)
// =============================================================================
template <int MODE, int HEAD_DIM_T>
__global__ void __launch_bounds__(128, (MODE == 1 ? 2 : 4))
e8_kv_dequant_range_kernel(
    const uint8_t * __restrict__ paged_kv,
    const int32_t * __restrict__ block_table,
    int tok_start,
    int n_toks,
    int seq_len,
    int H_kv,
    int sub_per_blk,
    int req_slot,
    int req_epoch,
    int max_reqs,
    const float * __restrict__ rht_signs_k,
    const float * __restrict__ rht_signs_v,
    const float * __restrict__ qjl_s_t_mat,
    const float * __restrict__ mu_buf,
    const int32_t * __restrict__ ctrl,
    const __nv_bfloat16 * __restrict__ bf16_sink_k,
    const __nv_bfloat16 * __restrict__ bf16_sink_v,
    const __nv_bfloat16 * __restrict__ bf16_recent_k,
    const __nv_bfloat16 * __restrict__ bf16_recent_v,
    int32_t * __restrict__ err_flag,
    __nv_bfloat16 * __restrict__ K_out,             // [n_toks, H_kv, HEAD_DIM_T]
    __nv_bfloat16 * __restrict__ V_out,             // [n_toks, H_kv, HEAD_DIM_T]
    int use_bf16_window
) {
    static constexpr int SEG_DIM = seg_dim_for_hd<HEAD_DIM_T>();
    static constexpr int NUM_SEGS = num_segs_for_hd<HEAD_DIM_T>();
    static constexpr int GROUPS_PER_CTA = (HEAD_DIM_T == 64) ? 16 : 8;
    static constexpr int SEG_LANES = SEG_DIM / 8;
    static constexpr int QJL_WORDS = SEG_DIM / 32; // 2 (D=64) or 4 (D=128/256)
    static constexpr int PAGE_BYTES = page_bytes_for_mode_hd<MODE, HEAD_DIM_T>();
    static constexpr int SEG_PAGE_BYTES = seg_page_bytes_for_mode<MODE, SEG_DIM>();
    static constexpr int K_SF_OFF = k_sf_off_for_mode<MODE, SEG_DIM>();
    static constexpr int K_QJL_OFF = k_qjl_off_for_seg<SEG_DIM>();
    static constexpr int K_GAM_OFF = k_gam_off_for_seg<SEG_DIM>();
    static constexpr int V_E8_OFF = v_e8_off_for_mode<MODE, SEG_DIM>();
    static constexpr int V_SF_OFF = v_sf_off_for_mode<MODE, SEG_DIM>();
    static constexpr float QJL_COEFF = qjl_coeff_for_seg<SEG_DIM>();

    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t s_qjl_w[MODE == 1 ? GROUPS_PER_CTA : 1][MODE == 1 ? QJL_WORDS : 1];

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += blockDim.x) {
        s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    }
    __syncthreads();

    int grp_local = (HEAD_DIM_T == 64) ? (tid >> 3) : (tid >> 4);
    int sub_lane  = (HEAD_DIM_T == 64) ? (tid & 7)  : (tid & 15);
    int64_t work_id = static_cast<int64_t>(blockIdx.x) * GROUPS_PER_CTA + grp_local;
    if (work_id >= static_cast<int64_t>(n_toks) * H_kv) return;

    int local_t = static_cast<int>(work_id / H_kv);
    int h_kv    = static_cast<int>(work_id % H_kv);
    int abs_pos = tok_start + local_t;
    int blk_idx = abs_pos >> 4;
    int off     = abs_pos & 15;
    int vllm_pb = block_table[blk_idx / sub_per_blk];
    if (vllm_pb < 0) return;
    int sub_idx = blk_idx % sub_per_blk;
    int recent_start = seq_len - RECENT_TOKENS;

    bool slot_ok = false;
    int smask = 0, rlo = -1, rhi = -1, mu_ok = 0;
    if (ctrl != nullptr && req_slot >= 0 && req_slot < max_reqs && req_epoch > 0) {
        const int32_t *c_ptr = ctrl + (size_t)req_slot * CTRL_STRIDE;
        if (c_ptr[CTRL_EPOCH] == req_epoch) {
            slot_ok = true;
            smask = c_ptr[CTRL_SINK_MASK];
            rlo = c_ptr[CTRL_RING_LO];
            rhi = c_ptr[CTRL_RING_HI];
            mu_ok = c_ptr[CTRL_MU_VALID];
        }
    }

    uint32_t gmask = seg_mask<SEG_DIM>();

    if (use_bf16_window && slot_ok) {
        if (abs_pos < SINK_TOKENS && bf16_sink_k != nullptr && ((smask >> abs_pos) & 1)) {
            #pragma unroll
            for (int seg = 0; seg < NUM_SEGS; ++seg) {
                int d_off = seg * SEG_DIM + sub_lane * 8;
                size_t out_off = ((size_t)local_t * H_kv + h_kv) * HEAD_DIM_T + d_off;
                size_t src_off = (((size_t)req_slot * SINK_TOKENS + abs_pos) * H_kv + h_kv) * HEAD_DIM_T + d_off;
                *reinterpret_cast<uint4*>(K_out + out_off) = __ldg(reinterpret_cast<const uint4*>(bf16_sink_k + src_off));
                *reinterpret_cast<uint4*>(V_out + out_off) = __ldg(reinterpret_cast<const uint4*>(bf16_sink_v + src_off));
            }
            return;
        }
        if (abs_pos >= recent_start && bf16_recent_k != nullptr && abs_pos >= rlo && abs_pos < rhi) {
            int ring_idx = abs_pos & (RECENT_TOKENS - 1);
            #pragma unroll
            for (int seg = 0; seg < NUM_SEGS; ++seg) {
                int d_off = seg * SEG_DIM + sub_lane * 8;
                size_t out_off = ((size_t)local_t * H_kv + h_kv) * HEAD_DIM_T + d_off;
                size_t src_off = (((size_t)req_slot * RECENT_TOKENS + ring_idx) * H_kv + h_kv) * HEAD_DIM_T + d_off;
                *reinterpret_cast<uint4*>(K_out + out_off) = __ldg(reinterpret_cast<const uint4*>(bf16_recent_k + src_off));
                *reinterpret_cast<uint4*>(V_out + out_off) = __ldg(reinterpret_cast<const uint4*>(bf16_recent_v + src_off));
            }
            return;
        }
    }

    const uint8_t *page_ptr = paged_kv + (((size_t)vllm_pb * H_kv + h_kv) * sub_per_blk + sub_idx) * PAGE_BYTES;

    #pragma unroll 1
    for (int seg = 0; seg < NUM_SEGS; ++seg) {
        int d_off = seg * SEG_DIM + sub_lane * 8;
        size_t out_off = ((size_t)local_t * H_kv + h_kv) * HEAD_DIM_T + d_off;
        const uint8_t *seg_ptr = page_ptr + seg * SEG_PAGE_BYTES;

        float kv[8];
        bool is_centered = false;
        if constexpr (MODE == 0) {
            uint32_t u = __ldg(&reinterpret_cast<const uint32_t*>(seg_ptr)[off * SEG_LANES + sub_lane]);
            uint8_t sf_b = __ldg(&(seg_ptr + K_SF_OFF)[off * (SEG_LANES / 2) + (sub_lane >> 1)]);
            unpack_u32_8e2m1_scaled(u, ue4m3_to_float(sf_b), kv);
            is_centered = ((__ldg(&(seg_ptr + K_SF_OFF)[off * (SEG_LANES / 2)]) & 0x80u) != 0u);
        } else if constexpr (MODE == 1) {
            uint16_t code = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr)[off * SEG_LANES + sub_lane]);
            uint8_t sf_b  = __ldg(&(seg_ptr + K_SF_OFF)[off]);
            is_centered = ((sf_b & 0x80u) != 0u);
            unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, code), ue4m3_to_float(sf_b), kv);

            float gam = ue4m3_to_float(__ldg(&(seg_ptr + K_GAM_OFF)[off]));
            if (sub_lane < QJL_WORDS) {
                s_qjl_w[grp_local][sub_lane] = __ldg(&reinterpret_cast<const uint32_t*>(seg_ptr + K_QJL_OFF)[off * QJL_WORDS + sub_lane]);
            }
            __syncwarp(gmask);
            if (gam > 0.0f && qjl_s_t_mat != nullptr) {
                float c_scale = QJL_COEFF * gam;
                int d_base = sub_lane * 8;
                #pragma unroll
                for (int o = 0; o < 8; ++o) {
                    const float4 *stp = reinterpret_cast<const float4*>(qjl_s_t_mat + (size_t)(d_base + o) * SEG_DIM);
                    float corr = 0.0f;
                    #pragma unroll 1
                    for (int w = 0; w < QJL_WORDS; ++w) {
                        uint32_t bits = s_qjl_w[grp_local][w];
                        #pragma unroll
                        for (int g4 = 0; g4 < 8; ++g4) {
                            float4 sv = __ldg(&stp[w * 8 + g4]);
                            uint32_t b4 = (bits >> (g4 * 4)) & 0xFu;
                            corr += ((b4 & 1u) ? sv.x : -sv.x)
                                  + ((b4 & 2u) ? sv.y : -sv.y)
                                  + ((b4 & 4u) ? sv.z : -sv.z)
                                  + ((b4 & 8u) ? sv.w : -sv.w);
                        }
                    }
                    kv[o] += c_scale * corr;
                }
            }
            if constexpr (NUM_SEGS > 1) {
                __syncwarp(gmask);
            }
        } else {
            uint16_t code = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr)[off * SEG_LANES + sub_lane]);
            if constexpr (HEAD_DIM_T == 64) {
                uint8_t ksf_b = __ldg(&(seg_ptr + K_SF_OFF)[off]);
                is_centered = ((ksf_b & 0x80u) != 0u);
                unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, code), ue4m3_to_float(ksf_b), kv);
            } else {
                uint16_t ksf_raw = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr + K_SF_OFF)[off]);
                is_centered = ((ksf_raw & 0x8000u) != 0u);
                unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, code), f16_bits_to_float(ksf_raw & 0x7FFFu), kv);
            }
        }

        rht_seg8<SEG_DIM>(kv, sub_lane);
        if (rht_signs_k != nullptr) {
            float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + d_off));
            float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + d_off + 4));
            kv[0] *= s0.x; kv[1] *= s0.y; kv[2] *= s0.z; kv[3] *= s0.w;
            kv[4] *= s1.x; kv[5] *= s1.y; kv[6] *= s1.z; kv[7] *= s1.w;
        }
        if (is_centered) {
            if (mu_ok && mu_buf != nullptr) {
                const float *mp = mu_buf + ((size_t)req_slot * H_kv + h_kv) * HEAD_DIM_T + d_off;
                float4 m0 = __ldg(reinterpret_cast<const float4*>(mp));
                float4 m1 = __ldg(reinterpret_cast<const float4*>(mp + 4));
                kv[0] += m0.x; kv[1] += m0.y; kv[2] += m0.z; kv[3] += m0.w;
                kv[4] += m1.x; kv[5] += m1.y; kv[6] += m1.z; kv[7] += m1.w;
            } else if (seg == 0 && sub_lane == 0 && err_flag != nullptr) {
                atomicAdd(err_flag, 1);
            }
        }
        store_bf16x8(K_out + out_off, kv);

        uint16_t v_code = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr + V_E8_OFF)[off * SEG_LANES + sub_lane]);
        float v_sc;
        if constexpr (HEAD_DIM_T == 64 && MODE == 2) {
            v_sc = ue4m3_to_float(__ldg(&(seg_ptr + V_SF_OFF)[off]));
        } else {
            v_sc = f16_bits_to_float(__ldg(&reinterpret_cast<const uint16_t*>(seg_ptr + V_SF_OFF)[off]));
        }
        unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, v_code), v_sc, kv);
        rht_seg8<SEG_DIM>(kv, sub_lane);
        if (rht_signs_v != nullptr) {
            float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + d_off));
            float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + d_off + 4));
            kv[0] *= s0.x; kv[1] *= s0.y; kv[2] *= s0.z; kv[3] *= s0.w;
            kv[4] *= s1.x; kv[5] *= s1.y; kv[6] *= s1.z; kv[7] *= s1.w;
        }
        store_bf16x8(V_out + out_off, kv);
    }
}

// =============================================================================
// KERNEL C2: Ultra-Fast Rotated-Space HND Dequant (`e8_kv_dequant_rot_range_kernel<MODE, HEAD_DIM_T>`)
// =============================================================================
template <int MODE, int HEAD_DIM_T>
__global__ void __launch_bounds__(128, 4)
e8_kv_dequant_rot_range_kernel(
    const uint8_t * __restrict__ paged_kv,
    const int32_t * __restrict__ block_table,
    int tok_start,
    int n_toks,
    int seq_len,
    int H_kv,
    int sub_per_blk,
    int req_slot,
    int req_epoch,
    int max_reqs,
    const float * __restrict__ rht_signs_k,
    const float * __restrict__ rht_signs_v,
    const int32_t * __restrict__ ctrl,
    const __nv_bfloat16 * __restrict__ bf16_sink_k,
    const __nv_bfloat16 * __restrict__ bf16_sink_v,
    const __nv_bfloat16 * __restrict__ bf16_recent_k,
    const __nv_bfloat16 * __restrict__ bf16_recent_v,
    int32_t * __restrict__ err_flag,
    __nv_bfloat16 * __restrict__ K_rot_out,         // [H_kv, n_toks, HEAD_DIM_T]
    __nv_bfloat16 * __restrict__ V_rot_out,         // [H_kv, n_toks, HEAD_DIM_T]
    __nv_bfloat16 * __restrict__ Z_scaled_out,      // [H_kv, n_toks, HEAD_DIM_T] (MODE==1 only; nullable)
    uint8_t * __restrict__ is_cen_out,              // [H_kv, n_toks] (nullable)
    int use_bf16_window
) {
    static constexpr int SEG_DIM = seg_dim_for_hd<HEAD_DIM_T>();
    static constexpr int NUM_SEGS = num_segs_for_hd<HEAD_DIM_T>();
    static constexpr int GROUPS_PER_CTA = (HEAD_DIM_T == 64) ? 16 : 8;
    static constexpr int SEG_LANES = SEG_DIM / 8;
    static constexpr int QJL_WORDS = SEG_DIM / 32;
    static constexpr int PAGE_BYTES = page_bytes_for_mode_hd<MODE, HEAD_DIM_T>();
    static constexpr int SEG_PAGE_BYTES = seg_page_bytes_for_mode<MODE, SEG_DIM>();
    static constexpr int K_SF_OFF = k_sf_off_for_mode<MODE, SEG_DIM>();
    static constexpr int K_QJL_OFF = k_qjl_off_for_seg<SEG_DIM>();
    static constexpr int K_GAM_OFF = k_gam_off_for_seg<SEG_DIM>();
    static constexpr int V_E8_OFF = v_e8_off_for_mode<MODE, SEG_DIM>();
    static constexpr int V_SF_OFF = v_sf_off_for_mode<MODE, SEG_DIM>();
    static constexpr float QJL_COEFF = qjl_coeff_for_seg<SEG_DIM>();

    __shared__ uint32_t s_tbl[528];

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += blockDim.x) {
        s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    }
    __syncthreads();

    int grp_local = (HEAD_DIM_T == 64) ? (tid >> 3) : (tid >> 4);
    int sub_lane  = (HEAD_DIM_T == 64) ? (tid & 7)  : (tid & 15);
    int64_t work_id = static_cast<int64_t>(blockIdx.x) * GROUPS_PER_CTA + grp_local;
    if (work_id >= static_cast<int64_t>(n_toks) * H_kv) return;

    int local_t = static_cast<int>(work_id / H_kv);
    int h_kv    = static_cast<int>(work_id % H_kv);
    int abs_pos = tok_start + local_t;
    int blk_idx = abs_pos >> 4;
    int off     = abs_pos & 15;
    int vllm_pb = block_table[blk_idx / sub_per_blk];
    if (vllm_pb < 0) return;
    int sub_idx = blk_idx % sub_per_blk;
    int recent_start = seq_len - RECENT_TOKENS;

    bool slot_ok = false;
    int smask = 0, rlo = -1, rhi = -1, mu_ok = 0;
    if (ctrl != nullptr && req_slot >= 0 && req_slot < max_reqs && req_epoch > 0) {
        const int32_t *c_ptr = ctrl + (size_t)req_slot * CTRL_STRIDE;
        if (c_ptr[CTRL_EPOCH] == req_epoch) {
            slot_ok = true;
            smask = c_ptr[CTRL_SINK_MASK];
            rlo = c_ptr[CTRL_RING_LO];
            rhi = c_ptr[CTRL_RING_HI];
            mu_ok = c_ptr[CTRL_MU_VALID];
        }
    }

    size_t hnd_tok = (size_t)h_kv * n_toks + local_t;

    if (use_bf16_window && slot_ok) {
        bool is_sink = (abs_pos < SINK_TOKENS && bf16_sink_k != nullptr && ((smask >> abs_pos) & 1));
        bool is_rec  = (!is_sink && abs_pos >= recent_start && bf16_recent_k != nullptr && abs_pos >= rlo && abs_pos < rhi);
        if (is_sink || is_rec) {
            #pragma unroll
            for (int seg = 0; seg < NUM_SEGS; ++seg) {
                int d_off = seg * SEG_DIM + sub_lane * 8;
                size_t out_off = hnd_tok * HEAD_DIM_T + d_off;
                size_t src_off = is_sink
                    ? ((((size_t)req_slot * SINK_TOKENS + abs_pos) * H_kv + h_kv) * HEAD_DIM_T + d_off)
                    : ((((size_t)req_slot * RECENT_TOKENS + (abs_pos & (RECENT_TOKENS - 1))) * H_kv + h_kv) * HEAD_DIM_T + d_off);
                const __nv_bfloat16 *ks = (is_sink ? bf16_sink_k : bf16_recent_k) + src_off;
                const __nv_bfloat16 *vs = (is_sink ? bf16_sink_v : bf16_recent_v) + src_off;
                float kv[8], vv[8];
                load_bf16x8(ks, kv);
                load_bf16x8(vs, vv);
                if (rht_signs_k != nullptr) {
                    float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + d_off));
                    float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + d_off + 4));
                    kv[0] *= s0.x; kv[1] *= s0.y; kv[2] *= s0.z; kv[3] *= s0.w;
                    kv[4] *= s1.x; kv[5] *= s1.y; kv[6] *= s1.z; kv[7] *= s1.w;
                }
                rht_seg8<SEG_DIM>(kv, sub_lane);
                store_bf16x8(K_rot_out + out_off, kv);

                if (rht_signs_v != nullptr) {
                    float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + d_off));
                    float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + d_off + 4));
                    vv[0] *= s0.x; vv[1] *= s0.y; vv[2] *= s0.z; vv[3] *= s0.w;
                    vv[4] *= s1.x; vv[5] *= s1.y; vv[6] *= s1.z; vv[7] *= s1.w;
                }
                rht_seg8<SEG_DIM>(vv, sub_lane);
                store_bf16x8(V_rot_out + out_off, vv);

                if constexpr (MODE == 1) {
                    if (Z_scaled_out != nullptr) {
                        *reinterpret_cast<uint4*>(Z_scaled_out + out_off) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            if (is_cen_out != nullptr && sub_lane == 0) {
                is_cen_out[hnd_tok] = 0u;
            }
            return;
        }
    }

    const uint8_t *page_ptr = paged_kv + (((size_t)vllm_pb * H_kv + h_kv) * sub_per_blk + sub_idx) * PAGE_BYTES;

    #pragma unroll 1
    for (int seg = 0; seg < NUM_SEGS; ++seg) {
        int d_off = seg * SEG_DIM + sub_lane * 8;
        size_t out_off = hnd_tok * HEAD_DIM_T + d_off;
        const uint8_t *seg_ptr = page_ptr + seg * SEG_PAGE_BYTES;

        // Unpack K directly in rotated space (0 inverse RHT!)
        float kv[8];
        uint8_t is_cen = 0u;
        if constexpr (MODE == 0) {
            uint32_t u = __ldg(&reinterpret_cast<const uint32_t*>(seg_ptr)[off * SEG_LANES + sub_lane]);
            uint8_t sf_b = __ldg(&(seg_ptr + K_SF_OFF)[off * (SEG_LANES / 2) + (sub_lane >> 1)]);
            unpack_u32_8e2m1_scaled(u, ue4m3_to_float(sf_b), kv);
            if (sub_lane == 0) is_cen = (sf_b & 0x80u) ? 1u : 0u;
        } else if constexpr (MODE == 1) {
            uint16_t code = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr)[off * SEG_LANES + sub_lane]);
            uint8_t sf_b  = __ldg(&(seg_ptr + K_SF_OFF)[off]);
            is_cen = (sf_b & 0x80u) ? 1u : 0u;
            unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, code), ue4m3_to_float(sf_b), kv);

            if (Z_scaled_out != nullptr) {
                float gam = ue4m3_to_float(__ldg(&(seg_ptr + K_GAM_OFF)[off]));
                float c_scale = QJL_COEFF * gam;
                uint32_t qw = __ldg(&reinterpret_cast<const uint32_t*>(seg_ptr + K_QJL_OFF)[off * QJL_WORDS + (sub_lane >> 2)]);
                uint32_t b8 = (qw >> ((sub_lane & 3) * 8)) & 0xFFu;
                float zv[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    zv[j] = ((b8 >> j) & 1u) ? c_scale : -c_scale;
                }
                store_bf16x8(Z_scaled_out + out_off, zv);
            }
        } else {
            uint16_t code = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr)[off * SEG_LANES + sub_lane]);
            if constexpr (HEAD_DIM_T == 64) {
                uint8_t ksf_b = __ldg(&(seg_ptr + K_SF_OFF)[off]);
                is_cen = (ksf_b & 0x80u) ? 1u : 0u;
                unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, code), ue4m3_to_float(ksf_b), kv);
            } else {
                uint16_t ksf_raw = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr + K_SF_OFF)[off]);
                is_cen = (ksf_raw & 0x8000u) ? 1u : 0u;
                unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, code), f16_bits_to_float(ksf_raw & 0x7FFFu), kv);
            }
        }
        store_bf16x8(K_rot_out + out_off, kv);

        if (seg == 0 && sub_lane == 0) {
            if (is_cen_out != nullptr) is_cen_out[hnd_tok] = is_cen;
            if (is_cen && !mu_ok && err_flag != nullptr) atomicAdd(err_flag, 1);
        }

        // Unpack V directly in rotated space (0 inverse RHT!)
        uint16_t v_code = __ldg(&reinterpret_cast<const uint16_t*>(seg_ptr + V_E8_OFF)[off * SEG_LANES + sub_lane]);
        float v_sc;
        if constexpr (HEAD_DIM_T == 64 && MODE == 2) {
            v_sc = ue4m3_to_float(__ldg(&(seg_ptr + V_SF_OFF)[off]));
        } else {
            v_sc = f16_bits_to_float(__ldg(&reinterpret_cast<const uint16_t*>(seg_ptr + V_SF_OFF)[off]));
        }
        unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, v_code), v_sc, kv);
        store_bf16x8(V_rot_out + out_off, kv);
    }
}

// =============================================================================
// KERNEL D: Fast In-Place / Out-of-Place `H_64` / `H_128` / `2xH_128` RHT for Prefill
// =============================================================================
// Transforms `[N_vecs, HEAD_DIM_T]` BF16 -> BF16 (dir==0: forward H(x*s), dir==1: inverse H(x)*s).
template <int HEAD_DIM_T>
__global__ void __launch_bounds__(128, 4)
e8_kv_rht_bf16_kernel(
    const __nv_bfloat16 * __restrict__ x_in,
    const float * __restrict__ rht_signs,
    __nv_bfloat16 * __restrict__ y_out,
    int64_t n_vecs,
    int dir
) {
    static constexpr int SEG_DIM = seg_dim_for_hd<HEAD_DIM_T>();
    static constexpr int NUM_SEGS = num_segs_for_hd<HEAD_DIM_T>();
    static constexpr int GROUPS_PER_CTA = (HEAD_DIM_T == 64) ? 16 : 8;

    int tid = threadIdx.x;
    int grp_local = (HEAD_DIM_T == 64) ? (tid >> 3) : (tid >> 4);
    int sub_lane  = (HEAD_DIM_T == 64) ? (tid & 7)  : (tid & 15);
    int64_t vec_id = static_cast<int64_t>(blockIdx.x) * GROUPS_PER_CTA + grp_local;
    if (vec_id >= n_vecs) return;

    #pragma unroll
    for (int seg = 0; seg < NUM_SEGS; ++seg) {
        int d_off = seg * SEG_DIM + sub_lane * 8;
        size_t off = static_cast<size_t>(vec_id) * HEAD_DIM_T + d_off;
        float v[8];
        load_bf16x8(x_in + off, v);
        if (dir == 0) {
            if (rht_signs != nullptr) {
                float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs + d_off));
                float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs + d_off + 4));
                v[0] *= s0.x; v[1] *= s0.y; v[2] *= s0.z; v[3] *= s0.w;
                v[4] *= s1.x; v[5] *= s1.y; v[6] *= s1.z; v[7] *= s1.w;
            }
            rht_seg8<SEG_DIM>(v, sub_lane);
        } else {
            rht_seg8<SEG_DIM>(v, sub_lane);
            if (rht_signs != nullptr) {
                float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs + d_off));
                float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs + d_off + 4));
                v[0] *= s0.x; v[1] *= s0.y; v[2] *= s0.z; v[3] *= s0.w;
                v[4] *= s1.x; v[5] *= s1.y; v[6] *= s1.z; v[7] *= s1.w;
            }
        }
        store_bf16x8(y_out + off, v);
    }
}

// =============================================================================
// KERNEL E: CUDA-Graph-Safe Prefix-Fork Side-State Copier (1 CTA, < 2 us!)
// =============================================================================
__global__ void __launch_bounds__(128, 4)
e8_kv_fork_req_slot_kernel(
    int src_slot,
    int dst_slot,
    int dst_epoch,
    int H_kv,
    int head_dim,
    float * __restrict__ mu_buf,
    __nv_bfloat16 * __restrict__ bf16_sink_k,
    __nv_bfloat16 * __restrict__ bf16_sink_v,
    int32_t * __restrict__ ctrl
) {
    int tid = threadIdx.x; // 0..127
    if (mu_buf != nullptr) {
        for (int d = tid; d < head_dim; d += blockDim.x) {
            for (int h = 0; h < H_kv; ++h) {
                mu_buf[((size_t)dst_slot * H_kv + h) * head_dim + d] =
                    mu_buf[((size_t)src_slot * H_kv + h) * head_dim + d];
            }
        }
    }
    if (bf16_sink_k != nullptr && bf16_sink_v != nullptr) {
        for (int d = tid; d < head_dim; d += blockDim.x) {
            for (int sp = 0; sp < SINK_TOKENS; ++sp) {
                for (int h = 0; h < H_kv; ++h) {
                    size_t s_off = (((size_t)src_slot * SINK_TOKENS + sp) * H_kv + h) * head_dim + d;
                    size_t d_off = (((size_t)dst_slot * SINK_TOKENS + sp) * H_kv + h) * head_dim + d;
                    bf16_sink_k[d_off] = bf16_sink_k[s_off];
                    bf16_sink_v[d_off] = bf16_sink_v[s_off];
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0 && ctrl != nullptr) {
        const int32_t *sc = ctrl + (size_t)src_slot * CTRL_STRIDE;
        int32_t *dc       = ctrl + (size_t)dst_slot * CTRL_STRIDE;
        dc[CTRL_EPOCH]     = dst_epoch;
        dc[CTRL_MU_COUNT]  = sc[CTRL_MU_COUNT];
        dc[CTRL_MU_VALID]  = sc[CTRL_MU_VALID];
        dc[CTRL_SINK_MASK] = sc[CTRL_SINK_MASK];
        dc[CTRL_RING_LO]   = -1;
        dc[CTRL_RING_HI]   = -1;
        dc[CTRL_OWNED_B0]  = sc[CTRL_OWNED_B0];
    }
}

}  // namespace subfp4_e8kv

// =============================================================================
// C ABI Launchers (Zero Host Syncs, Hard Bounds Guards, Universal HEAD_DIM)
// =============================================================================
extern "C" {

void e8_kv_build_tok_meta_launch(
    const void *q_start_loc,
    const void *seq_lens,
    const void *req_slots,
    const void *req_epochs,
    int num_seqs,
    void *tok_pos,
    void *tok_req_slot,
    void *tok_req_epoch,
    void *tok_seq_len,
    cudaStream_t stream
) {
    if (num_seqs <= 0) return;
    subfp4_e8kv::e8_kv_build_tok_meta_kernel<<<static_cast<unsigned int>(num_seqs), 128, 0, stream>>>(
        reinterpret_cast<const int32_t*>(q_start_loc),
        reinterpret_cast<const int32_t*>(seq_lens),
        reinterpret_cast<const int32_t*>(req_slots),
        reinterpret_cast<const int32_t*>(req_epochs),
        reinterpret_cast<int32_t*>(tok_pos),
        reinterpret_cast<int32_t*>(tok_req_slot),
        reinterpret_cast<int32_t*>(tok_req_epoch),
        reinterpret_cast<int32_t*>(tok_seq_len)
    );
}

void e8_kv_update_ctrl_and_mu_launch(
    const void *K_in,
    const void *slot_mapping,
    const void *q_start_loc,
    const void *seq_lens,
    const void *block_tables,
    const void *req_slots,
    const void *req_epochs,
    int num_seqs,
    int max_blocks_per_seq,
    int max_reqs,
    int H_kv,
    int head_dim,
    int enable_mu,
    int max_prefix_roots,
    void *mu_buf,
    void *ctrl,
    void *bf16_sink_k,
    void *bf16_sink_v,
    void *prefix_root_mu,
    void *prefix_root_sink_k,
    void *prefix_root_sink_v,
    void *prefix_root_ctrl,
    void *prefix_root_tag,
    cudaStream_t stream
) {
    if (num_seqs <= 0 || H_kv <= 0 || max_reqs <= 0 || head_dim <= 0) return;
    subfp4_e8kv::e8_kv_update_ctrl_and_mu_kernel<<<static_cast<unsigned int>(num_seqs), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(K_in),
        reinterpret_cast<const int64_t*>(slot_mapping),
        reinterpret_cast<const int32_t*>(q_start_loc),
        reinterpret_cast<const int32_t*>(seq_lens),
        reinterpret_cast<const int32_t*>(block_tables),
        reinterpret_cast<const int32_t*>(req_slots),
        reinterpret_cast<const int32_t*>(req_epochs),
        num_seqs,
        max_blocks_per_seq,
        max_reqs,
        H_kv,
        head_dim,
        enable_mu,
        max_prefix_roots,
        reinterpret_cast<float*>(mu_buf),
        reinterpret_cast<int32_t*>(ctrl),
        reinterpret_cast<__nv_bfloat16*>(bf16_sink_k),
        reinterpret_cast<__nv_bfloat16*>(bf16_sink_v),
        reinterpret_cast<float*>(prefix_root_mu),
        reinterpret_cast<__nv_bfloat16*>(prefix_root_sink_k),
        reinterpret_cast<__nv_bfloat16*>(prefix_root_sink_v),
        reinterpret_cast<int32_t*>(prefix_root_ctrl),
        reinterpret_cast<int32_t*>(prefix_root_tag)
    );
}

void e8_kv_store_launch(
    int mode,
    const void *K_in,
    const void *V_in,
    const void *slot_mapping,
    const void *tok_pos,
    const void *tok_req_slot,
    const void *tok_req_epoch,
    const void *tok_seq_len,
    void *paged_kv,
    const void *rht_signs_k,
    const void *rht_signs_v,
    const void *qjl_s_mat,
    const void *m1_keys,
    const void *m1_codes,
    int n_keys,
    const void *mu_buf,
    const void *ctrl,
    void *bf16_sink_k,
    void *bf16_sink_v,
    void *bf16_recent_k,
    void *bf16_recent_v,
    void *prefix_root_sink_k,
    void *prefix_root_sink_v,
    void *prefix_root_tag,
    int num_tokens,
    int H_kv,
    int sub_per_blk,
    int max_reqs,
    int max_prefix_roots,
    int center_start_pos,
    int lsq_iters,
    int head_dim,
    cudaStream_t stream
) {
    int64_t total_work = static_cast<int64_t>(num_tokens) * H_kv;
    if (total_work <= 0) return;
    int groups_per_cta = (head_dim == 64) ? 16 : 8;
    unsigned int blocks = static_cast<unsigned int>((total_work + groups_per_cta - 1) / groups_per_cta);
    #define LAUNCH_STORE(M, HD, QJL_PTR) \
        subfp4_e8kv::e8_kv_store_kernel<M, HD><<<blocks, 128, 0, stream>>>( \
            reinterpret_cast<const __nv_bfloat16*>(K_in), \
            reinterpret_cast<const __nv_bfloat16*>(V_in), \
            reinterpret_cast<const int64_t*>(slot_mapping), \
            reinterpret_cast<const int32_t*>(tok_pos), \
            reinterpret_cast<const int32_t*>(tok_req_slot), \
            reinterpret_cast<const int32_t*>(tok_req_epoch), \
            reinterpret_cast<const int32_t*>(tok_seq_len), \
            reinterpret_cast<uint8_t*>(paged_kv), \
            reinterpret_cast<const float*>(rht_signs_k), \
            reinterpret_cast<const float*>(rht_signs_v), \
            reinterpret_cast<const float*>(QJL_PTR), \
            reinterpret_cast<const uint32_t*>(m1_keys), \
            reinterpret_cast<const uint16_t*>(m1_codes), \
            n_keys, \
            reinterpret_cast<const float*>(mu_buf), \
            reinterpret_cast<const int32_t*>(ctrl), \
            reinterpret_cast<__nv_bfloat16*>(bf16_sink_k), \
            reinterpret_cast<__nv_bfloat16*>(bf16_sink_v), \
            reinterpret_cast<__nv_bfloat16*>(bf16_recent_k), \
            reinterpret_cast<__nv_bfloat16*>(bf16_recent_v), \
            reinterpret_cast<__nv_bfloat16*>(prefix_root_sink_k), \
            reinterpret_cast<__nv_bfloat16*>(prefix_root_sink_v), \
            reinterpret_cast<int32_t*>(prefix_root_tag), \
            num_tokens, H_kv, sub_per_blk, max_reqs, max_prefix_roots, center_start_pos, lsq_iters)
    #define DISPATCH_STORE_HD(HD) \
        if (mode == 0)      { LAUNCH_STORE(0, HD, static_cast<const void*>(nullptr)); } \
        else if (mode == 1) { LAUNCH_STORE(1, HD, qjl_s_mat); } \
        else                { LAUNCH_STORE(2, HD, static_cast<const void*>(nullptr)); }

    if (head_dim == 64)       { DISPATCH_STORE_HD(64); }
    else if (head_dim == 128) { DISPATCH_STORE_HD(128); }
    else if (head_dim == 256) { DISPATCH_STORE_HD(256); }

    #undef DISPATCH_STORE_HD
    #undef LAUNCH_STORE
}

int e8_kv_flash_decode_launch(
    int mode,
    const void *Q_in,
    const void *paged_kv,
    const void *block_tables,
    const void *seq_lens,
    const void *req_slots,
    const void *req_epochs,
    const void *rht_signs_k,
    const void *rht_signs_v,
    const void *qjl_s_mat,
    const void *mu_buf,
    const void *ctrl,
    const void *bf16_sink_k,
    const void *bf16_sink_v,
    const void *bf16_recent_k,
    const void *bf16_recent_v,
    void *err_flag,
    void *q_rot_f16,
    void *q_qjl_f16,
    void *q_dot_mu,
    void *partial_o,
    void *partial_m,
    void *partial_l,
    void *out,
    int B,
    int H_q,
    int H_kv,
    int max_blocks_per_seq,
    int sub_per_blk,
    int max_reqs,
    int num_splits,
    int max_partial_slots,
    float attn_scale,
    int use_bf16_window,
    int head_dim,
    cudaStream_t stream
) {
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || num_splits <= 0) return 0;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) return -2;
    int num_cta_splits = (num_splits + 3) / 4;
    int total_splits   = num_cta_splits * 4;
    // Hard flattened scratch capacity guard (prevents ANY OOB on external num_splits or padded graphs!)
    if ((int64_t)B * (int64_t)H_q * (int64_t)total_splits > (int64_t)max_partial_slots) {
        return -1;
    }

    dim3 pgrid(static_cast<unsigned int>(H_kv), static_cast<unsigned int>(B), 1u);
    dim3 sgrid(static_cast<unsigned int>(num_cta_splits), static_cast<unsigned int>(H_kv), static_cast<unsigned int>(B));
    dim3 rgrid(static_cast<unsigned int>(H_q), static_cast<unsigned int>(B), 1u);

    #define LAUNCH_DECODE(M, HD, QJL_S, QJL_BUF) \
        subfp4_e8kv::e8_kv_prep_q_kernel<M, HD><<<pgrid, 128, 0, stream>>>( \
            reinterpret_cast<const __nv_bfloat16*>(Q_in), \
            reinterpret_cast<const int32_t*>(req_slots), \
            reinterpret_cast<const int32_t*>(req_epochs), \
            reinterpret_cast<const float*>(rht_signs_k), \
            reinterpret_cast<const float*>(QJL_S), \
            reinterpret_cast<const float*>(mu_buf), \
            reinterpret_cast<const int32_t*>(ctrl), \
            reinterpret_cast<__half*>(q_rot_f16), \
            reinterpret_cast<__half*>(QJL_BUF), \
            reinterpret_cast<float*>(q_dot_mu), \
            H_q, H_kv, max_reqs); \
        subfp4_e8kv::e8_kv_flash_decode_split_kernel<M, HD><<<sgrid, 128, 0, stream>>>( \
            reinterpret_cast<const __half*>(q_rot_f16), \
            reinterpret_cast<const __half*>(QJL_BUF), \
            reinterpret_cast<const float*>(q_dot_mu), \
            reinterpret_cast<const uint8_t*>(paged_kv), \
            reinterpret_cast<const int32_t*>(block_tables), \
            reinterpret_cast<const int32_t*>(seq_lens), \
            reinterpret_cast<const int32_t*>(req_slots), \
            reinterpret_cast<const int32_t*>(req_epochs), \
            reinterpret_cast<const int32_t*>(ctrl), \
            reinterpret_cast<const float*>(rht_signs_k), \
            reinterpret_cast<const float*>(rht_signs_v), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_k), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_v), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_k), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_v), \
            reinterpret_cast<int32_t*>(err_flag), \
            reinterpret_cast<float*>(partial_o), \
            reinterpret_cast<float*>(partial_m), \
            reinterpret_cast<float*>(partial_l), \
            B, H_q, H_kv, max_blocks_per_seq, sub_per_blk, max_reqs, total_splits, attn_scale, use_bf16_window)

    #define LAUNCH_REDUCE(HD, NTHREADS) \
        subfp4_e8kv::e8_kv_splitk_reduce_kernel<HD><<<rgrid, NTHREADS, 0, stream>>>( \
            reinterpret_cast<const float*>(partial_o), \
            reinterpret_cast<const float*>(partial_m), \
            reinterpret_cast<const float*>(partial_l), \
            reinterpret_cast<const float*>(rht_signs_v), \
            reinterpret_cast<__nv_bfloat16*>(out), \
            H_q, total_splits)

    #define DISPATCH_DECODE_HD(HD, RTHREADS) \
        if (mode == 0)      { LAUNCH_DECODE(0, HD, static_cast<const void*>(nullptr), static_cast<void*>(nullptr)); } \
        else if (mode == 1) { LAUNCH_DECODE(1, HD, qjl_s_mat, q_qjl_f16); } \
        else                { LAUNCH_DECODE(2, HD, static_cast<const void*>(nullptr), static_cast<void*>(nullptr)); } \
        LAUNCH_REDUCE(HD, RTHREADS)

    if (head_dim == 64)       { DISPATCH_DECODE_HD(64, 128); }
    else if (head_dim == 128) { DISPATCH_DECODE_HD(128, 256); }
    else                      { DISPATCH_DECODE_HD(256, 256); }

    #undef DISPATCH_DECODE_HD
    #undef LAUNCH_REDUCE
    #undef LAUNCH_DECODE
    return 0;
}

void e8_kv_dequant_range_launch(
    int mode,
    const void *paged_kv,
    const void *block_table,
    int tok_start,
    int n_toks,
    int seq_len,
    int H_kv,
    int sub_per_blk,
    int req_slot,
    int req_epoch,
    int max_reqs,
    const void *rht_signs_k,
    const void *rht_signs_v,
    const void *qjl_s_t_mat,
    const void *mu_buf,
    const void *ctrl,
    const void *bf16_sink_k,
    const void *bf16_sink_v,
    const void *bf16_recent_k,
    const void *bf16_recent_v,
    void *err_flag,
    void *K_out,
    void *V_out,
    int use_bf16_window,
    int head_dim,
    cudaStream_t stream
) {
    int64_t total_work = static_cast<int64_t>(n_toks) * H_kv;
    if (total_work <= 0) return;
    int groups_per_cta = (head_dim == 64) ? 16 : 8;
    unsigned int blocks = static_cast<unsigned int>((total_work + groups_per_cta - 1) / groups_per_cta);
    #define LAUNCH_DEQ(M, HD, QJL_ST) \
        subfp4_e8kv::e8_kv_dequant_range_kernel<M, HD><<<blocks, 128, 0, stream>>>( \
            reinterpret_cast<const uint8_t*>(paged_kv), \
            reinterpret_cast<const int32_t*>(block_table), \
            tok_start, n_toks, seq_len, H_kv, sub_per_blk, req_slot, req_epoch, max_reqs, \
            reinterpret_cast<const float*>(rht_signs_k), \
            reinterpret_cast<const float*>(rht_signs_v), \
            reinterpret_cast<const float*>(QJL_ST), \
            reinterpret_cast<const float*>(mu_buf), \
            reinterpret_cast<const int32_t*>(ctrl), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_k), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_v), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_k), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_v), \
            reinterpret_cast<int32_t*>(err_flag), \
            reinterpret_cast<__nv_bfloat16*>(K_out), \
            reinterpret_cast<__nv_bfloat16*>(V_out), \
            use_bf16_window)
    #define DISPATCH_DEQ_HD(HD) \
        if (mode == 0)      { LAUNCH_DEQ(0, HD, static_cast<const void*>(nullptr)); } \
        else if (mode == 1) { LAUNCH_DEQ(1, HD, qjl_s_t_mat); } \
        else                { LAUNCH_DEQ(2, HD, static_cast<const void*>(nullptr)); }

    if (head_dim == 64)       { DISPATCH_DEQ_HD(64); }
    else if (head_dim == 128) { DISPATCH_DEQ_HD(128); }
    else if (head_dim == 256) { DISPATCH_DEQ_HD(256); }

    #undef DISPATCH_DEQ_HD
    #undef LAUNCH_DEQ
}

void e8_kv_dequant_rot_range_launch(
    int mode,
    const void *paged_kv,
    const void *block_table,
    int tok_start,
    int n_toks,
    int seq_len,
    int H_kv,
    int sub_per_blk,
    int req_slot,
    int req_epoch,
    int max_reqs,
    const void *rht_signs_k,
    const void *rht_signs_v,
    const void *ctrl,
    const void *bf16_sink_k,
    const void *bf16_sink_v,
    const void *bf16_recent_k,
    const void *bf16_recent_v,
    void *err_flag,
    void *K_rot_out,
    void *V_rot_out,
    void *Z_scaled_out,
    void *is_cen_out,
    int use_bf16_window,
    int head_dim,
    cudaStream_t stream
) {
    int64_t total_work = static_cast<int64_t>(n_toks) * H_kv;
    if (total_work <= 0) return;
    int groups_per_cta = (head_dim == 64) ? 16 : 8;
    unsigned int blocks = static_cast<unsigned int>((total_work + groups_per_cta - 1) / groups_per_cta);
    #define LAUNCH_DEQ_ROT(M, HD, Z_PTR) \
        subfp4_e8kv::e8_kv_dequant_rot_range_kernel<M, HD><<<blocks, 128, 0, stream>>>( \
            reinterpret_cast<const uint8_t*>(paged_kv), \
            reinterpret_cast<const int32_t*>(block_table), \
            tok_start, n_toks, seq_len, H_kv, sub_per_blk, req_slot, req_epoch, max_reqs, \
            reinterpret_cast<const float*>(rht_signs_k), \
            reinterpret_cast<const float*>(rht_signs_v), \
            reinterpret_cast<const int32_t*>(ctrl), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_k), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_v), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_k), \
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_v), \
            reinterpret_cast<int32_t*>(err_flag), \
            reinterpret_cast<__nv_bfloat16*>(K_rot_out), \
            reinterpret_cast<__nv_bfloat16*>(V_rot_out), \
            reinterpret_cast<__nv_bfloat16*>(Z_PTR), \
            reinterpret_cast<uint8_t*>(is_cen_out), \
            use_bf16_window)
    #define DISPATCH_DEQ_ROT_HD(HD) \
        if (mode == 0)      { LAUNCH_DEQ_ROT(0, HD, static_cast<void*>(nullptr)); } \
        else if (mode == 1) { LAUNCH_DEQ_ROT(1, HD, Z_scaled_out); } \
        else                { LAUNCH_DEQ_ROT(2, HD, static_cast<void*>(nullptr)); }

    if (head_dim == 64)       { DISPATCH_DEQ_ROT_HD(64); }
    else if (head_dim == 128) { DISPATCH_DEQ_ROT_HD(128); }
    else if (head_dim == 256) { DISPATCH_DEQ_ROT_HD(256); }

    #undef DISPATCH_DEQ_ROT_HD
    #undef LAUNCH_DEQ_ROT
}

void e8_kv_rht_bf16_launch(
    const void *x_in,
    const void *rht_signs,
    void *y_out,
    int64_t n_vecs,
    int dir,
    int head_dim,
    cudaStream_t stream
) {
    if (n_vecs <= 0) return;
    int groups_per_cta = (head_dim == 64) ? 16 : 8;
    unsigned int blocks = static_cast<unsigned int>((n_vecs + groups_per_cta - 1) / groups_per_cta);
    if (head_dim == 64) {
        subfp4_e8kv::e8_kv_rht_bf16_kernel<64><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in),
            reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<__nv_bfloat16*>(y_out),
            n_vecs, dir);
    } else if (head_dim == 128) {
        subfp4_e8kv::e8_kv_rht_bf16_kernel<128><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in),
            reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<__nv_bfloat16*>(y_out),
            n_vecs, dir);
    } else if (head_dim == 256) {
        subfp4_e8kv::e8_kv_rht_bf16_kernel<256><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in),
            reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<__nv_bfloat16*>(y_out),
            n_vecs, dir);
    }
}

void e8_kv_rht128_bf16_launch(
    const void *x_in,
    const void *rht_signs,
    void *y_out,
    int64_t n_vecs,
    int dir,
    cudaStream_t stream
) {
    e8_kv_rht_bf16_launch(x_in, rht_signs, y_out, n_vecs, dir, 128, stream);
}

void e8_kv_fork_req_slot_launch(
    int src_slot,
    int dst_slot,
    int dst_epoch,
    int H_kv,
    int head_dim,
    void *mu_buf,
    void *bf16_sink_k,
    void *bf16_sink_v,
    void *ctrl,
    cudaStream_t stream
) {
    if (src_slot < 0 || dst_slot < 0 || dst_epoch <= 0 || head_dim <= 0) return;
    subfp4_e8kv::e8_kv_fork_req_slot_kernel<<<1, 128, 0, stream>>>(
        src_slot,
        dst_slot,
        dst_epoch,
        H_kv,
        head_dim,
        reinterpret_cast<float*>(mu_buf),
        reinterpret_cast<__nv_bfloat16*>(bf16_sink_k),
        reinterpret_cast<__nv_bfloat16*>(bf16_sink_v),
        reinterpret_cast<int32_t*>(ctrl)
    );
}

}  // extern "C"
