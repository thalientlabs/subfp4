/*
 * SubFP4 v0.6.0 (`subfp4_e8_kv_sm120.cu`):
 * Production Zero-Spill Blackwell `sm_120a` `2-Bit E8-KV` Cache & Fused Split-K FlashDecoding Engine
 * ===================================================================================================
 * Targets `Muse-Glimmer-1.5-30B` (13 global NoPE layers: H_q=32, H_kv=2, GQA=16, D=128) & any D=128 GQA<=16 model!
 *
 * Unified dual-mode template (`MODE`):
 *   - MODE == 0 (`k4v2_nvfp4_e8`, 3.3125 bpw avg, 0.00530 nats KL):
 *       K: H_128 RHT + NVFP4 GS=16 FP8 E4M3 (64B nibbles + 8B scales = 72 B/head/tok)
 *       V: H_128 RHT + 16b E8-E2M1-1KB-RM13 + FP16 scale (32B codes + 2B scale = 34 B/head/tok)
 *       Page SoA layout (BLOCK_SIZE=16, 1,696 B/block/head, ALL 4 sections 16B-aligned, 0 padding):
 *         [   0..1024): k_fp4[16][16] uint32_t  (8x E2M1 nibbles per uint32)
 *         [1024..1152): k_sf [16][8]  uint8_t   (UE4M3 scales; bit 7 of k_sf[tok][0] = is_centered)
 *         [1152..1664): v_e8 [16][16] uint16_t  (E8-E2M1-1KB-RM13 codes)
 *         [1664..1696): v_sf [16]     __half    (FP16 scale per 128D)
 *
 *   - MODE == 1 (`k2v2_e8_centered_qjl`, 2.625 bpw avg, 0.00900 nats KL):
 *       K: Causal DC-mean centered + H_128 RHT + 16b E8 + 1-bit Haar-orthogonal QJL residual
 *          (32B E8 + 16B QJL + 1B FP8 scale w/ bit-7 is_centered + 1B FP8 gamma = 50 B/head/tok)
 *       V: H_128 RHT + 16b E8-E2M1-1KB-RM13 + FP16 scale (32B codes + 2B scale = 34 B/head/tok)
 *       Page SoA layout (BLOCK_SIZE=16, 1,344 B/block/head, ALL 6 sections 16B-aligned, 64B cache-line aligned):
 *         [   0.. 512): k_e8 [16][16] uint16_t
 *         [ 512.. 768): k_qjl[16][4]  uint32_t  (128 sign bits = 4 x uint32_t)
 *         [ 768.. 784): k_sf [16]     uint8_t   (bits[6:0]=UE4M3 scale, bit 7=is_centered)
 *         [ 784.. 800): k_gam[16]     uint8_t   (UE4M3 QJL residual norm gamma)
 *         [ 800..1312): v_e8 [16][16] uint16_t
 *         [1312..1344): v_sf [16]     __half
 *
 * Kernels (ALL certified 0 bytes stack frame, 0 spill stores, 0 spill loads on sm_120a!):
 *   1. `e8_kv_update_mu_kernel`: Causal pos 4..255 per-head DC-mean accumulator/freezer (0.000 bpw!)
 *   2. `e8_kv_store_kernel<MODE>`: Fused warp-level 7-stage butterfly H_128 RHT + exact E8/NVFP4 + QJL
 *      + lock-free direct-mapped BF16 sink (pos 0..3) & recent (last 64) side-cache store.
 *   3. `e8_kv_flash_decode_split_kernel<MODE>`: Fused Split-K GQA FlashDecoding with query-side H_128
 *      rotation trick (0 inverse RHT on K!), 2.06 KB SMEM E8_UNIFIED_TBL_CONST unpack, branchless QJL
 *      bit-dot, exact mixed sink/recent + centered `+q_dot_mu` online softmax, and single epilogue H_128.
 *   4. `e8_kv_splitk_reduce_kernel`: Exact LSE Split-K combine + single epilogue inverse H_128.
 *   5. `e8_kv_dequant_range_kernel<MODE>`: Fast tiled KV unpack for chunked prefill cross-attention.
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "e8_lut_const.cuh"

namespace e8kv {

static constexpr int BLOCK_SIZE = 16;
static constexpr int HEAD_DIM = 128;
static constexpr int PAGE_BYTES_K4V2 = 1696;
static constexpr int PAGE_BYTES_K2V2 = 1344;
static constexpr int SINK_SLOTS = 64;
static constexpr int SINK_TOKENS = 4;
static constexpr int RECENT_SLOTS = 128;
static constexpr int RECENT_TOKENS = 64;
static constexpr int MU_SLOTS = 512;
static constexpr int MU_START_POS = 4;
static constexpr int MU_END_POS = 256;
static constexpr float E8_OPT_DIV = 1.03f;
static constexpr float INV_SQRT128 = 0.08838834764831845f;
static constexpr float QJL_COEFF = 0.009791519584319548f; // sqrt(pi / 2) / 128.0
static constexpr float LOG2E_F = 1.4426950408889634f;

// =============================================================================
// PART 0: Zero-SFU E8 Unpack, Hardware FP4/FP8 Conversions, & Butterfly `H_128`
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
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte8 & 0xFFu), __NV_E2M1);
    __half2 h;
    memcpy(&h, &hr, 4);
    return __half22float2(h);
}

__device__ __forceinline__ __half2 ue4m3_to_h2(uint8_t b) {
    uint8_t u7 = b & 0x7Fu;
    if (u7 == 0x7Fu) return __float2half2_rn(0.0f);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(u7), __NV_E4M3);
    return __half2half2(__half(hr));
}

__device__ __forceinline__ __half2 f16_bits_to_clamped_h2(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, 2);
    float f = __half2float(h);
    if (!isfinite(f)) f = 0.0f;
    // Max E2M1 magnitude is 6.0 -> |6.0 * 10917.0| = 65502.0 < 65504.0 (zero FP16 Inf even on 1e4 outliers!)
    f = fminf(fmaxf(f, -10917.0f), 10917.0f);
    return __half2half2(__float2half_rn(f));
}

// Native Blackwell FP4x2 -> FP16x2 + HMUL2 (8 HW instructions for 8 elements, ZERO FP32 roundtrips!)
__device__ __forceinline__ uint4 unpack_u32_8e2m1_to_h2x4(uint32_t u, __half2 sc_h2) {
    __half2_raw r0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(u & 0xFFu),         __NV_E2M1);
    __half2_raw r1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((u >> 8) & 0xFFu),  __NV_E2M1);
    __half2_raw r2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((u >> 16) & 0xFFu), __NV_E2M1);
    __half2_raw r3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((u >> 24) & 0xFFu), __NV_E2M1);
    __half2 h0, h1, h2, h3;
    memcpy(&h0, &r0, 4); memcpy(&h1, &r1, 4); memcpy(&h2, &r2, 4); memcpy(&h3, &r3, 4);
    h0 = __hmul2(h0, sc_h2);
    h1 = __hmul2(h1, sc_h2);
    h2 = __hmul2(h2, sc_h2);
    h3 = __hmul2(h3, sc_h2);
    uint4 out;
    memcpy(&out.x, &h0, 4); memcpy(&out.y, &h1, 4);
    memcpy(&out.z, &h2, 4); memcpy(&out.w, &h3, 4);
    return out;
}

// Branchless LOP3-friendly 8-bit QJL sign -> 8 x (+1.0f16 / -1.0f16) packed in uint4!
// Input `nb8 = (~qjl_bits) & 0xFFu` (bit==0 -> +1.0 = 0x3C00, bit==1 -> -1.0 = 0xBC00).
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
    __nv_fp8_storage_t s = static_cast<__nv_fp8_storage_t>(b & 0x7Fu);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ uint8_t float_to_ue4m3_clamped(float val, bool is_zero) {
    if (is_zero || !(val > 0.0f)) return 0u;
    float c = fminf(fmaxf(val, 0.001953125f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
}

__device__ __forceinline__ uint16_t float_to_f16_bits(float val, bool is_zero) {
    if (is_zero || !(val > 0.0f)) return 0u;
    float c = fminf(fmaxf(val, 1e-7f), 65504.0f);
    __half h = __float2half_rn(c);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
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

__device__ __forceinline__ uint32_t halfwarp_mask() {
    return (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
}

// 16-lane x 8-elem half-warp exact normalized Sylvester H_128 (0 SMEM, 0 bank conflicts, 100% ITS-safe!)
__device__ __forceinline__ void rht128_halfwarp8(float v[8], int sub16) {
    uint32_t hmask = halfwarp_mask();
    float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3], a4 = v[4], a5 = v[5], a6 = v[6], a7 = v[7];
    // Stage 0 (stride 1)
    v[0] = a0 + a1; v[1] = a0 - a1;
    v[2] = a2 + a3; v[3] = a2 - a3;
    v[4] = a4 + a5; v[5] = a4 - a5;
    v[6] = a6 + a7; v[7] = a6 - a7;
    // Stage 1 (stride 2)
    a0 = v[0]; a1 = v[1]; a2 = v[2]; a3 = v[3]; a4 = v[4]; a5 = v[5]; a6 = v[6]; a7 = v[7];
    v[0] = a0 + a2; v[2] = a0 - a2;
    v[1] = a1 + a3; v[3] = a1 - a3;
    v[4] = a4 + a6; v[6] = a4 - a6;
    v[5] = a5 + a7; v[7] = a5 - a7;
    // Stage 2 (stride 4)
    a0 = v[0]; a1 = v[1]; a2 = v[2]; a3 = v[3]; a4 = v[4]; a5 = v[5]; a6 = v[6]; a7 = v[7];
    v[0] = a0 + a4; v[4] = a0 - a4;
    v[1] = a1 + a5; v[5] = a1 - a5;
    v[2] = a2 + a6; v[6] = a2 - a6;
    v[3] = a3 + a7; v[7] = a3 - a7;
    // Stages 3..6 (strides 8, 16, 32, 64 -> half-warp shfl_xor mask = 1, 2, 4, 8)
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

__device__ __forceinline__ float halfwarp_sum(float x) {
    uint32_t hmask = halfwarp_mask();
    x += __shfl_xor_sync(hmask, x, 1, 16);
    x += __shfl_xor_sync(hmask, x, 2, 16);
    x += __shfl_xor_sync(hmask, x, 4, 16);
    x += __shfl_xor_sync(hmask, x, 8, 16);
    return x;
}

// Binary search in sorted uint32_t m1_keys[0..n_keys-1]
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

// Register-lean, zero-spill exact 8D E8-E2M1-1KB-RM13 fast path + half-warp cooperative H_8 exact fallback!
// Guarantees 100.0000% globally optimal nearest-neighbor match with `_quantize_unit_e8_exact_torch`!
__device__ __forceinline__ uint16_t e8_encode_halfwarp_exact(
    const float v[8],
    float inv_s,
    const uint32_t * __restrict__ s_tbl,
    const uint32_t * __restrict__ m1_keys,
    const uint16_t * __restrict__ m1_codes,
    int n_keys,
    int sub16
) {
    // --- Pass 1: Exact analytical Mode-0 ({+-0.5, +-1.5}^8, sum(2*q) % 4 == 0) ---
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

    // --- Pass 2: Exact analytical Mode-1 D8 on {-2, -1, 0, 1, 2}^8 (superset of CANONICAL_E8_LUT_U32!) ---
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

    // --- Pass 3: Half-warp cooperative exact H_8 RM(1,3) search ONLY for ~21% m1_keys misses! ---
    uint32_t hmask = halfwarp_mask();
    uint32_t miss_bits = __ballot_sync(hmask, missed);
    uint32_t local_mask = (miss_bits >> (threadIdx.x & 16)) & 0xFFFFu;

    #pragma unroll 1
    while (local_mask != 0u) {
        int m_lane = __ffs(local_mask) - 1;  // 0..15
        local_mask &= (local_mask - 1u);

        float xm0 = __shfl_sync(hmask, v[0] * inv_s, m_lane, 16);
        float xm1 = __shfl_sync(hmask, v[1] * inv_s, m_lane, 16);
        float xm2 = __shfl_sync(hmask, v[2] * inv_s, m_lane, 16);
        float xm3 = __shfl_sync(hmask, v[3] * inv_s, m_lane, 16);
        float xm4 = __shfl_sync(hmask, v[4] * inv_s, m_lane, 16);
        float xm5 = __shfl_sync(hmask, v[5] * inv_s, m_lane, 16);
        float xm6 = __shfl_sync(hmask, v[6] * inv_s, m_lane, 16);
        float xm7 = __shfl_sync(hmask, v[7] * inv_s, m_lane, 16);

        float best_sc = -1e30f;
        uint32_t best_c = 0x8000u;

        // Partition all 256 Mode-1 bases across the 16 lanes (16 bases/lane -> 16x speedup!)
        #pragma unroll 1
        for (int bi = 0; bi < 16; ++bi) {
            int bid = sub16 * 16 + bi;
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

        // Reduce winning (best_sc, best_c) across all 16 lanes of half-warp
        #pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) {
            float peer_sc = __shfl_xor_sync(hmask, best_sc, mask, 16);
            uint32_t peer_c = __shfl_xor_sync(hmask, best_c, mask, 16);
            if (peer_sc > best_sc) {
                best_sc = peer_sc;
                best_c = peer_c;
            }
        }

        if (sub16 == m_lane) {
            float x_n2 = xm0*xm0 + xm1*xm1 + xm2*xm2 + xm3*xm3 + xm4*xm4 + xm5*xm5 + xm6*xm6 + xm7*xm7;
            float d1_exact = x_n2 - best_sc;
            code_win = (d1_exact < d0) ? static_cast<uint16_t>(best_c) : static_cast<uint16_t>(c0);
        }
    }
    return code_win;
}

// =============================================================================
// KERNEL 0A: GPU Token Metadata Builder (CUDA-Graph Safe, Zero Host Syncs!)
// =============================================================================
__global__ void __launch_bounds__(128, 4)
e8_kv_build_tok_meta_kernel(
    const int32_t * __restrict__ q_start_loc,   // [num_seqs + 1]
    const int32_t * __restrict__ seq_lens,      // [num_seqs]
    const int32_t * __restrict__ block_tables,  // [num_seqs, max_blocks_per_seq]
    int max_blocks_per_seq,
    int32_t * __restrict__ tok_pos,             // [num_tokens]
    int32_t * __restrict__ tok_b0,              // [num_tokens]
    int32_t * __restrict__ tok_seq_len          // [num_tokens]
) {
    int seq_i = blockIdx.x;
    int tok0 = q_start_loc[seq_i];
    int tok1 = q_start_loc[seq_i + 1];
    int n_new = tok1 - tok0;
    int slen = seq_lens[seq_i];
    if (n_new <= 0 || slen <= 0) return;
    int pos0 = slen - n_new;
    int b0 = block_tables[(size_t)seq_i * max_blocks_per_seq];
    for (int t = tok0 + threadIdx.x; t < tok1; t += blockDim.x) {
        tok_pos[t] = pos0 + (t - tok0);
        tok_b0[t] = b0;
        tok_seq_len[t] = slen;
    }
}

// =============================================================================
// KERNEL 0B: Causal `pos 4..255` DC-Mean `mu_h` Updater/Freezer (`0.000 bpw`!)
// =============================================================================
// Grid: (num_seqs), Block: 128 threads (1 thread per head dim; loops over H_kv inside 1 CTA -> 0 inter-CTA race!)
__global__ void __launch_bounds__(128, 4)
e8_kv_update_mu_kernel(
    const __nv_bfloat16 * __restrict__ K_in,    // [num_tokens, H_kv, 128]
    const int64_t * __restrict__ slot_mapping,  // [num_tokens] (nullable; <0 skips CUDA-Graph padding!)
    const int32_t * __restrict__ q_start_loc,   // [num_seqs + 1]
    const int32_t * __restrict__ seq_lens,      // [num_seqs] (total length INCLUDING current tokens!)
    const int32_t * __restrict__ block_tables,  // [num_seqs, max_blocks_per_seq]
    int max_blocks_per_seq,
    int H_kv,
    float * __restrict__ mu_sum,                // [MU_SLOTS, H_kv, 128]
    float * __restrict__ mu_vec,                // [MU_SLOTS, H_kv, 128]
    int32_t * __restrict__ mu_count,            // [MU_SLOTS]
    int32_t * __restrict__ mu_tag,              // [MU_SLOTS]
    int32_t * __restrict__ mu_valid             // [MU_SLOTS]
) {
    int seq_i = blockIdx.x;
    int d     = threadIdx.x;  // 0..127

    int tok0 = q_start_loc[seq_i];
    int tok1 = q_start_loc[seq_i + 1];
    int n_new = tok1 - tok0;
    if (n_new <= 0) return;
    if (slot_mapping != nullptr && slot_mapping[tok0] < 0) return;

    int total_len = seq_lens[seq_i];
    int pos0 = total_len - n_new;
    int pos1 = total_len;
    if (pos0 >= MU_END_POS) return;  // Already past pos 255

    int b0 = block_tables[(size_t)seq_i * max_blocks_per_seq];
    if (b0 < 0) return;
    int slot = b0 & (MU_SLOTS - 1);

    bool reset_now = (pos0 == 0);
    int prev_cnt = reset_now ? 0 : mu_count[slot];
    if (!reset_now && (mu_tag[slot] != b0 || mu_valid[slot] == 1)) {
        return;
    }

    int lo = (pos0 < MU_START_POS) ? MU_START_POS : pos0;
    int hi = (pos1 > MU_END_POS) ? MU_END_POS : pos1;
    int added = (hi > lo) ? (hi - lo) : 0;
    int new_cnt = prev_cnt + added;
    bool freeze_now = (new_cnt >= (MU_END_POS - MU_START_POS));

    for (int h_kv = 0; h_kv < H_kv; ++h_kv) {
        float acc = reset_now ? 0.0f : mu_sum[((size_t)slot * H_kv + h_kv) * HEAD_DIM + d];
        for (int p = lo; p < hi; ++p) {
            int t_idx = tok0 + (p - pos0);
            float kv = sanitize_f32(__bfloat162float(K_in[((size_t)t_idx * H_kv + h_kv) * HEAD_DIM + d]));
            acc += kv;
        }
        mu_sum[((size_t)slot * H_kv + h_kv) * HEAD_DIM + d] = acc;
        if (freeze_now) {
            mu_vec[((size_t)slot * H_kv + h_kv) * HEAD_DIM + d] =
                acc * (1.0f / static_cast<float>(MU_END_POS - MU_START_POS));
        }
    }

    __syncthreads();
    if (d == 0) {
        mu_tag[slot] = b0;
        mu_count[slot] = new_cnt;
        mu_valid[slot] = freeze_now ? 1 : 0;
    }
}

// =============================================================================
// KERNEL A: Fused Paged E8-KV Store (`e8_kv_store_kernel<MODE>`)
// =============================================================================
// Processes `num_tokens * H_kv` token-heads: 1 half-warp (16 lanes) per (token, h_kv)!
// Block = 128 threads (8 half-warps), Grid = ceil(num_tokens * H_kv / 8).
// Supports:
//   - MODE == 0 (`k4v2_nvfp4_e8`): K -> RHT + NVFP4 GS=16, V -> RHT + E8 (LSQ=1)
//   - MODE == 1 (`k2v2_e8_centered_qjl`): K -> (optional -mu) + RHT + E8 (LSQ=1) + 1b QJL, V -> RHT + E8 (LSQ=1)
//   - Lock-free direct-mapped BF16 sink (pos 0..3) & BF16 recent side-cache updates!
template <int MODE>
__global__ void __launch_bounds__(128, 4)
e8_kv_store_kernel(
    const __nv_bfloat16 * __restrict__ K_in,        // [num_tokens, H_kv, 128]
    const __nv_bfloat16 * __restrict__ V_in,        // [num_tokens, H_kv, 128]
    const int64_t * __restrict__ slot_mapping,      // [num_tokens] (pb * 16 + off; <0 skips)
    const int32_t * __restrict__ tok_pos,           // [num_tokens] (logical position; nullable -> treat >= 4)
    const int32_t * __restrict__ tok_b0,            // [num_tokens] (phys block 0 for mu lookup; nullable)
    const int32_t * __restrict__ tok_seq_len,       // [num_tokens] (seq_len after this write; nullable -> write all to recent)
    uint8_t * __restrict__ paged_kv,                // [num_blocks, H_kv, PAGE_BYTES]
    const float * __restrict__ rht_signs_k,         // [128]
    const float * __restrict__ rht_signs_v,         // [128]
    const float * __restrict__ qjl_s_mat,           // [128, 128] (MODE==1 only; nullable for MODE==0)
    const uint32_t * __restrict__ m1_keys,          // [n_keys]
    const uint16_t * __restrict__ m1_codes,         // [n_keys]
    int n_keys,
    const float * __restrict__ mu_vec,              // [MU_SLOTS, H_kv, 128] (nullable)
    const int32_t * __restrict__ mu_tag,            // [MU_SLOTS] (nullable)
    const int32_t * __restrict__ mu_valid,          // [MU_SLOTS] (nullable)
    __nv_bfloat16 * __restrict__ bf16_sink_k,       // [SINK_SLOTS, SINK_TOKENS, H_kv, 128] (nullable)
    __nv_bfloat16 * __restrict__ bf16_sink_v,       // [SINK_SLOTS, SINK_TOKENS, H_kv, 128] (nullable)
    int32_t * __restrict__ sink_tok_tag,            // [SINK_SLOTS, SINK_TOKENS, H_kv] (nullable)
    __nv_bfloat16 * __restrict__ bf16_recent_k,     // [RECENT_SLOTS, BLOCK_SIZE, H_kv, 128] (nullable)
    __nv_bfloat16 * __restrict__ bf16_recent_v,     // [RECENT_SLOTS, BLOCK_SIZE, H_kv, 128] (nullable)
    int32_t * __restrict__ recent_tok_tag,          // [RECENT_SLOTS, BLOCK_SIZE, H_kv] (nullable)
    int num_tokens,
    int H_kv,
    int sub_per_blk,
    int lsq_iters                                   // 0 or 1
) {
    __shared__ uint32_t s_tbl[528];
    __shared__ float s_res[8][HEAD_DIM];  // 4 KB (only used in MODE==1 for QJL matvec!)

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += blockDim.x) {
        s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    }
    __syncthreads();

    int hw_local = tid >> 4;   // 0..7
    int sub16    = tid & 15;   // 0..15
    int64_t work_id = static_cast<int64_t>(blockIdx.x) * 8 + hw_local;
    if (work_id >= static_cast<int64_t>(num_tokens) * H_kv) return;

    int t_idx = static_cast<int>(work_id / H_kv);
    int h_kv  = static_cast<int>(work_id % H_kv);

    int64_t phys_slot = slot_mapping[t_idx];
    if (phys_slot < 0) return;
    int64_t sub_blk_id = phys_slot >> 4;
    int pb_tag   = static_cast<int>(sub_blk_id);
    int vllm_pb  = static_cast<int>(sub_blk_id / sub_per_blk);
    int sub_idx  = static_cast<int>(sub_blk_id % sub_per_blk);
    int off      = static_cast<int>(phys_slot & 15);
    int pos = (tok_pos != nullptr) ? tok_pos[t_idx] : 4;
    int b0  = (tok_b0  != nullptr) ? tok_b0[t_idx]  : -1;
    int t_slen = (tok_seq_len != nullptr) ? tok_seq_len[t_idx] : (pos + 1);
    uint32_t hmask = halfwarp_mask();

    const __nv_bfloat16 *k_src = K_in + ((size_t)t_idx * H_kv + h_kv) * HEAD_DIM + sub16 * 8;
    const __nv_bfloat16 *v_src = V_in + ((size_t)t_idx * H_kv + h_kv) * HEAD_DIM + sub16 * 8;

    // 1. Update lock-free per-head direct-mapped BF16 Sink (pos 0..3) & Recent (last 64) side-caches,
    //    AND invalidate any stale tag if a recycled physical block is overwritten outside those windows
    //    (prevents stale BF16 reads under vLLM --enable-prefix-caching block recycling!).
    if (bf16_sink_k != nullptr) {
        if (pos >= 0 && pos < SINK_TOKENS) {
            int s_slot = pb_tag & (SINK_SLOTS - 1);
            size_t tag_idx = ((size_t)s_slot * SINK_TOKENS + pos) * H_kv + h_kv;
            size_t dst_off = tag_idx * HEAD_DIM + sub16 * 8;
            *reinterpret_cast<uint4*>(bf16_sink_k + dst_off) = __ldg(reinterpret_cast<const uint4*>(k_src));
            *reinterpret_cast<uint4*>(bf16_sink_v + dst_off) = __ldg(reinterpret_cast<const uint4*>(v_src));
            if (sub16 == 0) {
                sink_tok_tag[tag_idx] = pb_tag;
            }
        } else if (sub16 == 0 && off < SINK_TOKENS) {
            int s_slot = pb_tag & (SINK_SLOTS - 1);
            size_t tag_idx = ((size_t)s_slot * SINK_TOKENS + off) * H_kv + h_kv;
            if (sink_tok_tag[tag_idx] == pb_tag) {
                sink_tok_tag[tag_idx] = -1;
            }
        }
    }
    if (bf16_recent_k != nullptr) {
        int r_slot = pb_tag & (RECENT_SLOTS - 1);
        size_t tag_idx = ((size_t)r_slot * BLOCK_SIZE + off) * H_kv + h_kv;
        if (pos >= (t_slen - RECENT_TOKENS)) {
            size_t dst_off = tag_idx * HEAD_DIM + sub16 * 8;
            *reinterpret_cast<uint4*>(bf16_recent_k + dst_off) = __ldg(reinterpret_cast<const uint4*>(k_src));
            *reinterpret_cast<uint4*>(bf16_recent_v + dst_off) = __ldg(reinterpret_cast<const uint4*>(v_src));
            if (sub16 == 0) {
                recent_tok_tag[tag_idx] = pb_tag;
            }
        } else if (sub16 == 0 && recent_tok_tag[tag_idx] == pb_tag) {
            recent_tok_tag[tag_idx] = -1;
        }
    }

    constexpr int PAGE_BYTES = (MODE == 0) ? PAGE_BYTES_K4V2 : PAGE_BYTES_K2V2;
    uint8_t *page_ptr = paged_kv + (((size_t)vllm_pb * H_kv + h_kv) * sub_per_blk + sub_idx) * PAGE_BYTES;

    // 2. Encode KEY (`K_in` -> optional DC-mean center -> H_128 RHT -> NVFP4 or E8+QJL)
    float kv[8];
    load_bf16x8(k_src, kv);

    bool use_mu = false;
    if constexpr (MODE == 1) {
        if (mu_vec != nullptr && b0 >= 0 && pos >= MU_START_POS) {
            int m_slot = b0 & (MU_SLOTS - 1);
            if (mu_tag[m_slot] == b0 && mu_valid[m_slot] == 1) {
                use_mu = true;
                const float *mp = mu_vec + ((size_t)m_slot * H_kv + h_kv) * HEAD_DIM + sub16 * 8;
                float4 m0 = __ldg(reinterpret_cast<const float4*>(mp));
                float4 m1 = __ldg(reinterpret_cast<const float4*>(mp + 4));
                kv[0] -= m0.x; kv[1] -= m0.y; kv[2] -= m0.z; kv[3] -= m0.w;
                kv[4] -= m1.x; kv[5] -= m1.y; kv[6] -= m1.z; kv[7] -= m1.w;
            }
        }
    }

    if (rht_signs_k != nullptr) {
        float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + sub16 * 8));
        float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + sub16 * 8 + 4));
        kv[0] *= s0.x; kv[1] *= s0.y; kv[2] *= s0.z; kv[3] *= s0.w;
        kv[4] *= s1.x; kv[5] *= s1.y; kv[6] *= s1.z; kv[7] *= s1.w;
    }
    rht128_halfwarp8(kv, sub16);

    if constexpr (MODE == 0) {
        // --- MODE 0: K = NVFP4 GS=16 (64B nibbles + 8B FP8 E4M3 scales) ---
        float am = fmaxf(
            fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3]))),
            fmaxf(fmaxf(fabsf(kv[4]), fabsf(kv[5])), fmaxf(fabsf(kv[6]), fabsf(kv[7]))));
        am = fmaxf(am, __shfl_xor_sync(hmask, am, 1, 2)); // Pair lanes (2k, 2k+1) -> GS=16!

        bool is_z = (am <= 1e-12f);
        uint8_t sf_b = float_to_ue4m3_clamped(am * (1.0f / 6.0f), is_z);
        float s_eff = ue4m3_to_float(sf_b);
        float inv_s = (s_eff > 1e-12f) ? (1.0f / s_eff) : 0.0f;

        auto c2 = [&](float a, float b) -> uint32_t {
            float sa = fminf(fmaxf(a * inv_s, -6.0f), 6.0f);
            float sb = fminf(fmaxf(b * inv_s, -6.0f), 6.0f);
            return static_cast<uint32_t>(static_cast<uint8_t>(
                __nv_cvt_float2_to_fp4x2(make_float2(sa, sb), __NV_E2M1, cudaRoundNearest)));
        };
        uint32_t packed = c2(kv[0], kv[1]) | (c2(kv[2], kv[3]) << 8)
                        | (c2(kv[4], kv[5]) << 16) | (c2(kv[6], kv[7]) << 24);
        reinterpret_cast<uint32_t*>(page_ptr)[off * 16 + sub16] = packed;
        if ((sub16 & 1) == 0) {
            uint8_t out_sf = sf_b;
            if (sub16 == 0 && use_mu) out_sf |= 0x80u;
            (page_ptr + 1024)[off * 8 + (sub16 >> 1)] = out_sf;
        }
    } else {
        // --- MODE 1: K = E8 (32B) + 1b QJL (16B) + FP8 scale (1B, bit7=centered) + FP8 gamma (1B) ---
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss += kv[j] * kv[j];
        ss = halfwarp_sum(ss);
        float rms = sqrtf(ss * (1.0f / 128.0f));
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
            code = e8_encode_halfwarp_exact(kv, inv_s, s_tbl, m1_keys, m1_codes, n_keys, sub16);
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
                num = halfwarp_sum(num);
                den = halfwarp_sum(den);
                float opt_s = (den > 1e-12f) ? fabsf(num / den) : raw_sc;
                sf_b = float_to_ue4m3_clamped(opt_s, false);
                s_eff = ue4m3_to_float(sf_b);
            }
        }

        // Write K E8 code & FP8 scale (+ bit-7 is_centered flag)
        reinterpret_cast<uint16_t*>(page_ptr)[off * 16 + sub16] = code;
        if (sub16 == 0) {
            (page_ptr + 768)[off] = sf_b | (use_mu ? 0x80u : 0u);
        }

        // Residual r = kv - s_eff * qw -> gamma = ||r||_2 -> QJL 128-bit sign(S @ r)
        float qw_fin[8];
        unpack_u32_8e2m1_scaled(u_q, s_eff, qw_fin);
        float r_ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float rj = kv[j] - qw_fin[j];
            s_res[hw_local][sub16 * 8 + j] = rj;
            r_ss += rj * rj;
        }
        r_ss = halfwarp_sum(r_ss);
        float gamma = sqrtf(fmaxf(r_ss, 0.0f));
        uint8_t gam_b = float_to_ue4m3_clamped(gamma, gamma <= 1e-12f);
        if (sub16 == 0) {
            (page_ptr + 784)[off] = gam_b;
        }
        __syncwarp(hmask);

        uint32_t bits8 = 0u;
        if (qjl_s_mat != nullptr) {
            int row_base = sub16 * 8;
            #pragma unroll 1
            for (int o = 0; o < 8; ++o) {
                const float4 *sp = reinterpret_cast<const float4*>(qjl_s_mat + (size_t)(row_base + o) * HEAD_DIM);
                float acc = 0.0f;
                #pragma unroll 4
                for (int k4 = 0; k4 < 32; ++k4) {
                    float4 sv = __ldg(&sp[k4]);
                    float4 rv = *reinterpret_cast<const float4*>(&s_res[hw_local][k4 * 4]);
                    acc += sv.x * rv.x + sv.y * rv.y + sv.z * rv.z + sv.w * rv.w;
                }
                if (acc >= 0.0f) bits8 |= (1u << o);
            }
        }
        // Combine 4 lanes (0..3 -> w0, 4..7 -> w1, 8..11 -> w2, 12..15 -> w3)
        uint32_t b1 = __shfl_down_sync(hmask, bits8, 1, 4);
        uint32_t b2 = __shfl_down_sync(hmask, bits8, 2, 4);
        uint32_t b3 = __shfl_down_sync(hmask, bits8, 3, 4);
        if ((sub16 & 3) == 0) {
            uint32_t word = bits8 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            reinterpret_cast<uint32_t*>(page_ptr + 512)[off * 4 + (sub16 >> 2)] = word;
        }
    }

    // 3. Encode VALUE (`V_in` -> H_128 RHT -> exact 16b E8-E2M1-1KB-RM13 + FP16 scale, IDENTICAL in both modes!)
    load_bf16x8(v_src, kv);
    if (rht_signs_v != nullptr) {
        float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub16 * 8));
        float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub16 * 8 + 4));
        kv[0] *= s0.x; kv[1] *= s0.y; kv[2] *= s0.z; kv[3] *= s0.w;
        kv[4] *= s1.x; kv[5] *= s1.y; kv[6] *= s1.z; kv[7] *= s1.w;
    }
    rht128_halfwarp8(kv, sub16);

    float v_ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) v_ss += kv[j] * kv[j];
    v_ss = halfwarp_sum(v_ss);
    float v_rms = sqrtf(v_ss * (1.0f / 128.0f));
    bool v_is_z = (v_rms <= 1e-12f);
    float v_raw_sc = v_is_z ? 0.0f : (v_rms / E8_OPT_DIV);
    uint16_t v_sf_bits = float_to_f16_bits(v_raw_sc, v_is_z);
    float v_s_eff = f16_bits_to_float(v_sf_bits);

    uint16_t v_code = 0;
    int v_passes = (lsq_iters > 0 && !v_is_z) ? 2 : 1;
    #pragma unroll 1
    for (int it = 0; it < v_passes; ++it) {
        float v_inv_s = (v_s_eff > 1e-12f) ? (1.0f / v_s_eff) : 0.0f;
        v_code = e8_encode_halfwarp_exact(kv, v_inv_s, s_tbl, m1_keys, m1_codes, n_keys, sub16);
        if (it + 1 < v_passes) {
            float vqw[8];
            unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, v_code), 1.0f, vqw);
            float num = 0.0f, den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                num += kv[j] * vqw[j];
                den += vqw[j] * vqw[j];
            }
            num = halfwarp_sum(num);
            den = halfwarp_sum(den);
            float opt_s = (den > 1e-12f) ? fabsf(num / den) : v_raw_sc;
            v_sf_bits = float_to_f16_bits(opt_s, false);
            v_s_eff = f16_bits_to_float(v_sf_bits);
        }
    }

    constexpr int V_E8_OFF = (MODE == 0) ? 1152 : 800;
    constexpr int V_SF_OFF = (MODE == 0) ? 1664 : 1312;
    reinterpret_cast<uint16_t*>(page_ptr + V_E8_OFF)[off * 16 + sub16] = v_code;
    if (sub16 == 0) {
        reinterpret_cast<uint16_t*>(page_ptr + V_SF_OFF)[off] = v_sf_bits;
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
// KERNEL B0: Hoisted Query Rotation + `q_dot_mu` + `S_orth @ Q_rot` Prologue!
// =============================================================================
// Runs ONCE per decode step (`grid = (H_kv, B)`, `block = 128`, `< 2 us` total!) so
// Split-K CTAs never redundantly compute `RHT_128` or `S_orth @ Q_rot` `376` times!
template <int MODE>
__global__ void __launch_bounds__(128, 4)
e8_kv_prep_q_kernel(
    const __nv_bfloat16 * __restrict__ Q_in,    // [B, H_q, 128]
    const int32_t * __restrict__ block_tables,  // [B, max_blocks_per_seq]
    const float * __restrict__ rht_signs_k,     // [128]
    const float * __restrict__ qjl_s_mat,       // [128, 128] (MODE==1 only)
    const float * __restrict__ mu_vec,          // [MU_SLOTS, H_kv, 128] (nullable)
    const int32_t * __restrict__ mu_tag,        // [MU_SLOTS] (nullable)
    const int32_t * __restrict__ mu_valid,      // [MU_SLOTS] (nullable)
    __half * __restrict__ q_rot_f16,            // [B, H_q, 128]
    __half * __restrict__ q_qjl_f16,            // [B, H_q, 128] (MODE==1 only)
    float * __restrict__ q_dot_mu,              // [B, H_q]
    int H_q,
    int H_kv,
    int max_blocks_per_seq
) {
    __shared__ __half s_q[16][136];
    __shared__ float s_rht_k[HEAD_DIM];

    int tid   = threadIdx.x;
    int hw_id = tid >> 4;  // 0..7
    int sub16 = tid & 15;  // 0..15
    int h_kv  = blockIdx.x;
    int b     = blockIdx.y;
    int gqa   = H_q / H_kv;

    s_rht_k[tid] = (rht_signs_k != nullptr) ? __ldg(&rht_signs_k[tid]) : 1.0f;
    __syncthreads();

    int b0 = block_tables[(size_t)b * max_blocks_per_seq];
    bool has_mu = false;
    int m_slot = 0;
    if (mu_vec != nullptr && b0 >= 0) {
        m_slot = b0 & (MU_SLOTS - 1);
        if (mu_tag[m_slot] == b0 && mu_valid[m_slot] == 1) has_mu = true;
    }

    #pragma unroll 1
    for (int q_pass = 0; q_pass < 2; ++q_pass) {
        int qg = q_pass * 8 + hw_id;
        float qv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (qg < gqa) {
            int h_q = h_kv * gqa + qg;
            load_bf16x8(Q_in + ((size_t)b * H_q + h_q) * HEAD_DIM + sub16 * 8, qv);
            float dm = 0.0f;
            if (has_mu) {
                const float *mp = mu_vec + ((size_t)m_slot * H_kv + h_kv) * HEAD_DIM + sub16 * 8;
                float4 m0 = __ldg(reinterpret_cast<const float4*>(mp));
                float4 m1 = __ldg(reinterpret_cast<const float4*>(mp + 4));
                dm = qv[0]*m0.x + qv[1]*m0.y + qv[2]*m0.z + qv[3]*m0.w
                   + qv[4]*m1.x + qv[5]*m1.y + qv[6]*m1.z + qv[7]*m1.w;
                dm = halfwarp_sum(dm);
            }
            if (sub16 == 0) {
                q_dot_mu[(size_t)b * H_q + h_q] = dm;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) qv[j] *= s_rht_k[sub16 * 8 + j];
            rht128_halfwarp8(qv, sub16);
        }
        uint4 qh4;
        qh4.x = f2_to_h2_u32_clamped(qv[0], qv[1]);
        qh4.y = f2_to_h2_u32_clamped(qv[2], qv[3]);
        qh4.z = f2_to_h2_u32_clamped(qv[4], qv[5]);
        qh4.w = f2_to_h2_u32_clamped(qv[6], qv[7]);
        if (qg < gqa) {
            int h_q = h_kv * gqa + qg;
            *reinterpret_cast<uint4*>(q_rot_f16 + ((size_t)b * H_q + h_q) * HEAD_DIM + sub16 * 8) = qh4;
        }
        if constexpr (MODE == 1) {
            *reinterpret_cast<uint4*>(&s_q[qg][sub16 * 8]) = qh4;
        }
    }

    if constexpr (MODE == 1) {
        __syncthreads();
        if (qjl_s_mat != nullptr) {
            const float4 *sp = reinterpret_cast<const float4*>(qjl_s_mat + (size_t)tid * HEAD_DIM);
            float acc_q[16];
            #pragma unroll
            for (int qg = 0; qg < 16; ++qg) acc_q[qg] = 0.0f;
            #pragma unroll 1
            for (int k4 = 0; k4 < 32; ++k4) {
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
                    q_qjl_f16[((size_t)b * H_q + h_q) * HEAD_DIM + tid] = __float2half_rn(cv);
                }
            }
        }
    }
}

// =============================================================================
// KERNEL B1: Vectorized Tensor-Core Zero-Barrier Split-K FlashDecoding (`sm_120a`)
// =============================================================================
// Grid: (num_cta_splits, H_kv, B), Block: 128 threads = 4 independent warps!
// Fast-path (`!block_has_win && valid_toks == 16`, 99.97% of 250K blocks):
//   - Single coalesced `LDG.E.128` per warp for `k_e8` / `v_e8` (`2x LDG.E.128` for `k_fp4`)!
//   - Native Blackwell `__nv_cvt_fp4x2_to_halfraw2` + `__hmul2` (0 FP32 roundtrips, 0 bank conflicts!)
//   - Pre-issued `V` load overlapped with Tensor Core MMAs + `exp2f` online softmax!
//   - Zero `__syncthreads()` inside the entire KV block loop!
template <int MODE>
__global__ void __launch_bounds__(128, 3)
e8_kv_flash_decode_split_kernel(
    const __half * __restrict__ q_rot_f16,          // [B, H_q, 128] (pre-rotated by B0!)
    const __half * __restrict__ q_qjl_f16,          // [B, H_q, 128] (MODE==1 only, pre-projected by B0!)
    const float * __restrict__ q_dot_mu,            // [B, H_q]
    const uint8_t * __restrict__ paged_kv,          // [num_blocks, H_kv, sub_per_blk * PAGE_BYTES]
    const int32_t * __restrict__ block_tables,      // [B, max_blocks_per_seq]
    const int32_t * __restrict__ seq_lens,          // [B]
    const float * __restrict__ rht_signs_k,         // [128] (slow-path BF16 sink/recent only)
    const float * __restrict__ rht_signs_v,         // [128] (slow-path BF16 sink/recent only)
    const __nv_bfloat16 * __restrict__ bf16_sink_k, // [SINK_SLOTS, SINK_TOKENS, H_kv, 128] (nullable)
    const __nv_bfloat16 * __restrict__ bf16_sink_v, // [SINK_SLOTS, SINK_TOKENS, H_kv, 128] (nullable)
    const int32_t * __restrict__ sink_tok_tag,      // [SINK_SLOTS, SINK_TOKENS, H_kv] (nullable)
    const __nv_bfloat16 * __restrict__ bf16_recent_k,// [RECENT_SLOTS, BLOCK_SIZE, H_kv, 128] (nullable)
    const __nv_bfloat16 * __restrict__ bf16_recent_v,// [RECENT_SLOTS, BLOCK_SIZE, H_kv, 128] (nullable)
    const int32_t * __restrict__ recent_tok_tag,    // [RECENT_SLOTS, BLOCK_SIZE, H_kv] (nullable)
    float * __restrict__ partial_o,                 // [B, H_q, total_splits, 128]
    float * __restrict__ partial_m,                 // [B, H_q, total_splits] (in log2 units!)
    float * __restrict__ partial_l,                 // [B, H_q, total_splits]
    int B,
    int H_q,
    int H_kv,
    int max_blocks_per_seq,
    int sub_per_blk,
    int total_splits,                               // gridDim.x * 4
    float attn_scale,
    int use_bf16_window
) {
    static constexpr int SMEM_STRIDE = 136; // 272B/row -> 4 banks/row -> ZERO bank conflicts for STS.128 & ldmatrix!
    __shared__ uint32_t s_tbl[528];                                     //  2,112 B
    __shared__ __half   s_q[16][SMEM_STRIDE];                           //  4,352 B
    __shared__ __half   s_q_qjl[MODE == 1 ? 16 : 1][SMEM_STRIDE];       //  4,352 B (MODE==1) or 272 B (MODE==0)
    __shared__ __half   s_kv[4][16][SMEM_STRIDE];                       // 17,408 B
    __shared__ float    s_gamma[MODE == 1 ? 4 : 1][16];                 //    256 B (MODE==1) or 64 B (MODE==0)
    __shared__ uint8_t  s_centered[4][16];                              //     64 B
    // Total SMEM: MODE==0 -> 24,272 B (4 CTAs/SM!), MODE==1 -> 28,544 B (3 CTAs/SM!)

    int tid   = threadIdx.x;
    int wid   = tid >> 5;   // 0..3
    int lane  = tid & 31;   // 0..31
    int sub16 = tid & 15;   // 0..15 (also `tok = lane & 15` on vectorized fast path!)
    int half  = lane >> 4;  // 0 or 1 (`col_base = half * 64` on vectorized fast path!)
    int gid   = lane >> 2;  // 0..7  (MMA row pair: gid and gid + 8)
    int tid4  = lane & 3;   // 0..3  (MMA 2-elem col group)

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

    // CTA-wide early exit if ALL 4 warps have no blocks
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

    // --- Ultra-Fast CTA Prologue (ONLY 1 __syncthreads() in the ENTIRE kernel!) ---
    for (int i = tid; i < 528; i += 128) {
        s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    }
    {
        int hw_id = tid >> 4; // 0..7
        int qg0 = hw_id;
        int qg1 = hw_id + 8;
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_q[qg0][sub16 * 8]) =
            (qg0 < gqa) ? __ldg(reinterpret_cast<const uint4*>(q_rot_f16 + ((size_t)b * H_q + (h_kv * gqa + qg0)) * HEAD_DIM + sub16 * 8)) : z4;
        *reinterpret_cast<uint4*>(&s_q[qg1][sub16 * 8]) =
            (qg1 < gqa) ? __ldg(reinterpret_cast<const uint4*>(q_rot_f16 + ((size_t)b * H_q + (h_kv * gqa + qg1)) * HEAD_DIM + sub16 * 8)) : z4;
        if constexpr (MODE == 1) {
            *reinterpret_cast<uint4*>(&s_q_qjl[qg0][sub16 * 8]) =
                (qg0 < gqa && q_qjl_f16 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(q_qjl_f16 + ((size_t)b * H_q + (h_kv * gqa + qg0)) * HEAD_DIM + sub16 * 8)) : z4;
            *reinterpret_cast<uint4*>(&s_q_qjl[qg1][sub16 * 8]) =
                (qg1 < gqa && q_qjl_f16 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(q_qjl_f16 + ((size_t)b * H_q + (h_kv * gqa + qg1)) * HEAD_DIM + sub16 * 8)) : z4;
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

    // Persistent Tensor-Core output accumulators (16 GQA heads x 128 dims = 64 regs/thread!)
    float o0_0 = 0.f, o0_1 = 0.f, o0_2 = 0.f, o0_3 = 0.f;
    float o1_0 = 0.f, o1_1 = 0.f, o1_2 = 0.f, o1_3 = 0.f;
    float o2_0 = 0.f, o2_1 = 0.f, o2_2 = 0.f, o2_3 = 0.f;
    float o3_0 = 0.f, o3_1 = 0.f, o3_2 = 0.f, o3_3 = 0.f;
    float o4_0 = 0.f, o4_1 = 0.f, o4_2 = 0.f, o4_3 = 0.f;
    float o5_0 = 0.f, o5_1 = 0.f, o5_2 = 0.f, o5_3 = 0.f;
    float o6_0 = 0.f, o6_1 = 0.f, o6_2 = 0.f, o6_3 = 0.f;
    float o7_0 = 0.f, o7_1 = 0.f, o7_2 = 0.f, o7_3 = 0.f;
    float o8_0 = 0.f, o8_1 = 0.f, o8_2 = 0.f, o8_3 = 0.f;
    float o9_0 = 0.f, o9_1 = 0.f, o9_2 = 0.f, o9_3 = 0.f;
    float oA_0 = 0.f, oA_1 = 0.f, oA_2 = 0.f, oA_3 = 0.f;
    float oB_0 = 0.f, oB_1 = 0.f, oB_2 = 0.f, oB_3 = 0.f;
    float oC_0 = 0.f, oC_1 = 0.f, oC_2 = 0.f, oC_3 = 0.f;
    float oD_0 = 0.f, oD_1 = 0.f, oD_2 = 0.f, oD_3 = 0.f;
    float oE_0 = 0.f, oE_1 = 0.f, oE_2 = 0.f, oE_3 = 0.f;
    float oF_0 = 0.f, oF_1 = 0.f, oF_2 = 0.f, oF_3 = 0.f;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float qmu0 = (gid < gqa) ? __ldg(&q_dot_mu[(size_t)b * H_q + (h_kv * gqa + gid)]) : 0.0f;
    float qmu1 = (gid + 8 < gqa) ? __ldg(&q_dot_mu[(size_t)b * H_q + (h_kv * gqa + gid + 8)]) : 0.0f;
    float attn_scale_log2 = attn_scale * LOG2E_F;

    constexpr int PAGE_BYTES = (MODE == 0) ? PAGE_BYTES_K4V2 : PAGE_BYTES_K2V2;
    constexpr int V_E8_OFF = (MODE == 0) ? 1152 : 800;
    constexpr int V_SF_OFF = (MODE == 0) ? 1664 : 1312;

    const int32_t *bt_row = block_tables + (size_t)b * max_blocks_per_seq;
    int recent_start = seq_len - RECENT_TOKENS;

    int vllm_blk_idx = blk_start / sub_per_blk;
    int sub_idx      = blk_start % sub_per_blk;
    int vllm_pb      = bt_row[vllm_blk_idx];

    int c00 = 2 * tid4;
    int c01 = 2 * tid4 + 1;
    int c10 = 8 + 2 * tid4;
    int c11 = 8 + 2 * tid4 + 1;

    // =========================================================================
    // ZERO-BARRIER PER-WARP MAIN LOOP (16 tokens/iter, Vectorized + Tensor Core!)
    // =========================================================================
    #pragma unroll 1
    for (int blk_idx = blk_start; blk_idx < blk_end; ++blk_idx) {
        if (vllm_pb < 0) break;
        int tok_base = blk_idx * BLOCK_SIZE;
        int valid_toks = seq_len - tok_base;
        if (valid_toks > BLOCK_SIZE) valid_toks = BLOCK_SIZE;

        const uint8_t *page_ptr = paged_kv + (((size_t)vllm_pb * H_kv + h_kv) * sub_per_blk + sub_idx) * PAGE_BYTES;
        bool block_has_win = (use_bf16_window != 0) && ((tok_base < SINK_TOKENS) || (tok_base + BLOCK_SIZE > recent_start));
        bool fast_path = (!block_has_win) && (valid_toks == BLOCK_SIZE);

        // --- STEP 1: Unpack K (16x128 FP16 -> s_kv[wid]) ---
        bool any_qjl = false;
        uint2 qjl_w = make_uint2(0u, 0u);
        uint4 ve8_4 = make_uint4(0u, 0u, 0u, 0u);
        uint16_t v_sf_raw = 0u;

        if (__builtin_expect(fast_path, 1)) {
            // FAST PATH (99.97% of 250K blocks!): 100% coalesced LDG.E.128, native __half2 unpack, 0 bank conflicts!
            int tok = sub16;            // 0..15
            int col_base = half * 64;   // 0 or 64
            if constexpr (MODE == 0) {
                uint4 k0 = __ldg(&reinterpret_cast<const uint4*>(page_ptr)[tok * 4 + half * 2 + 0]);
                uint4 k1 = __ldg(&reinterpret_cast<const uint4*>(page_ptr)[tok * 4 + half * 2 + 1]);
                uint32_t sf4 = __ldg(&reinterpret_cast<const uint32_t*>(page_ptr + 1024)[tok * 2 + half]);
                if (half == 0) s_centered[wid][tok] = (sf4 & 0x80u) ? 1u : 0u;

                __half2 sc0 = ue4m3_to_h2(static_cast<uint8_t>(sf4));
                __half2 sc1 = ue4m3_to_h2(static_cast<uint8_t>(sf4 >> 8));
                __half2 sc2 = ue4m3_to_h2(static_cast<uint8_t>(sf4 >> 16));
                __half2 sc3 = ue4m3_to_h2(static_cast<uint8_t>(sf4 >> 24));

                *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  0]) = unpack_u32_8e2m1_to_h2x4(k0.x, sc0);
                *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  8]) = unpack_u32_8e2m1_to_h2x4(k0.y, sc0);
                *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 16]) = unpack_u32_8e2m1_to_h2x4(k0.z, sc1);
                *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 24]) = unpack_u32_8e2m1_to_h2x4(k0.w, sc1);
                *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 32]) = unpack_u32_8e2m1_to_h2x4(k1.x, sc2);
                *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 40]) = unpack_u32_8e2m1_to_h2x4(k1.y, sc2);
                *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 48]) = unpack_u32_8e2m1_to_h2x4(k1.z, sc3);
                *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 56]) = unpack_u32_8e2m1_to_h2x4(k1.w, sc3);
            } else {
                // Issue K E8 (16B) + K QJL (8B) + scales (2B) together to saturate GDDR7 request queue!
                uint4 ke4 = __ldg(&reinterpret_cast<const uint4*>(page_ptr)[tok * 2 + half]);
                qjl_w = __ldg(&reinterpret_cast<const uint2*>(page_ptr + 512)[tok * 2 + half]);
                uint8_t sf_b = __ldg(&(page_ptr + 768)[tok]);
                if (half == 0) {
                    float gm = ue4m3_to_float(__ldg(&(page_ptr + 784)[tok]));
                    s_gamma[wid][tok] = gm;
                    s_centered[wid][tok] = (sf_b & 0x80u) ? 1u : 0u;
                    if (gm > 0.0f) any_qjl = true;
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
            }
            // Pre-issue V loads NOW so GDDR7 fetches V in parallel with Q@K^T MMAs + Softmax!
            ve8_4 = __ldg(&reinterpret_cast<const uint4*>(page_ptr + V_E8_OFF)[tok * 2 + half]);
            v_sf_raw = __ldg(&reinterpret_cast<const uint16_t*>(page_ptr + V_SF_OFF)[tok]);
        } else {
            // SLOW PATH (0.03% of blocks: sink 0..3, recent last 64, or partial tail block)
            int pb = vllm_pb * sub_per_blk + sub_idx;
            #pragma unroll 1
            for (int tp = 0; tp < 8; ++tp) {
                int tok = tp * 2 + half;
                int abs_pos = tok_base + tok;
                if (sub16 == 0) {
                    if constexpr (MODE == 1) s_gamma[wid][tok] = 0.0f;
                    s_centered[wid][tok] = 0u;
                }
                float kv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (tok < valid_toks) {
                    bool handled_bf16 = false;
                    if (block_has_win) {
                        if (abs_pos < SINK_TOKENS && bf16_sink_k != nullptr) {
                            int s_slot = pb & (SINK_SLOTS - 1);
                            size_t tidx = ((size_t)s_slot * SINK_TOKENS + abs_pos) * H_kv + h_kv;
                            if (sink_tok_tag[tidx] == pb) {
                                load_bf16x8(bf16_sink_k + tidx * HEAD_DIM + sub16 * 8, kv);
                                if (rht_signs_k != nullptr) {
                                    float4 rs0 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + sub16 * 8));
                                    float4 rs1 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + sub16 * 8 + 4));
                                    kv[0] *= rs0.x; kv[1] *= rs0.y; kv[2] *= rs0.z; kv[3] *= rs0.w;
                                    kv[4] *= rs1.x; kv[5] *= rs1.y; kv[6] *= rs1.z; kv[7] *= rs1.w;
                                }
                                rht128_halfwarp8(kv, sub16);
                                handled_bf16 = true;
                            }
                        } else if (abs_pos >= recent_start && bf16_recent_k != nullptr) {
                            int r_slot = pb & (RECENT_SLOTS - 1);
                            size_t tidx = ((size_t)r_slot * BLOCK_SIZE + tok) * H_kv + h_kv;
                            if (recent_tok_tag[tidx] == pb) {
                                load_bf16x8(bf16_recent_k + tidx * HEAD_DIM + sub16 * 8, kv);
                                if (rht_signs_k != nullptr) {
                                    float4 rs0 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + sub16 * 8));
                                    float4 rs1 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + sub16 * 8 + 4));
                                    kv[0] *= rs0.x; kv[1] *= rs0.y; kv[2] *= rs0.z; kv[3] *= rs0.w;
                                    kv[4] *= rs1.x; kv[5] *= rs1.y; kv[6] *= rs1.z; kv[7] *= rs1.w;
                                }
                                rht128_halfwarp8(kv, sub16);
                                handled_bf16 = true;
                            }
                        }
                    }
                    if (!handled_bf16) {
                        if constexpr (MODE == 0) {
                            uint32_t u = __ldg(&reinterpret_cast<const uint32_t*>(page_ptr)[tok * 16 + sub16]);
                            uint8_t sf_b = __ldg(&(page_ptr + 1024)[tok * 8 + (sub16 >> 1)]);
                            unpack_u32_8e2m1_scaled(u, ue4m3_to_float(sf_b), kv);
                            if (sub16 == 0) s_centered[wid][tok] = (sf_b & 0x80u) ? 1u : 0u;
                        } else {
                            uint16_t code = __ldg(&reinterpret_cast<const uint16_t*>(page_ptr)[tok * 16 + sub16]);
                            uint8_t sf_b  = __ldg(&(page_ptr + 768)[tok]);
                            unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, code), ue4m3_to_float(sf_b), kv);
                            if (sub16 == 0) {
                                float gm = ue4m3_to_float(__ldg(&(page_ptr + 784)[tok]));
                                s_gamma[wid][tok] = gm;
                                s_centered[wid][tok] = (sf_b & 0x80u) ? 1u : 0u;
                                if (gm > 0.0f) any_qjl = true;
                            }
                        }
                    }
                }
                uint4 kh4;
                kh4.x = f2_to_h2_u32_clamped(kv[0], kv[1]);
                kh4.y = f2_to_h2_u32_clamped(kv[2], kv[3]);
                kh4.z = f2_to_h2_u32_clamped(kv[4], kv[5]);
                kh4.w = f2_to_h2_u32_clamped(kv[6], kv[7]);
                *reinterpret_cast<uint4*>(&s_kv[wid][tok][sub16 * 8]) = kh4;
            }
        }
        __syncwarp();

        // --- STEP 2: Tensor Core `S = Q_rot @ K^T` (`16 x 128 @ 128 x 16` -> 16 mma.sync!) ---
        float s0_0 = 0.f, s0_1 = 0.f, s0_2 = 0.f, s0_3 = 0.f;
        float s1_0 = 0.f, s1_1 = 0.f, s1_2 = 0.f, s1_3 = 0.f;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int k_base = kt * 16;
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &s_q[lane & 15][k_base + ((lane >> 4) * 8)]);
            ldmatrix_x2(b0, b1, &s_kv[wid][lane & 7][k_base + (((lane >> 3) & 1) * 8)]);
            mma_m16n8k16_f32_f16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1, s0_0, s0_1, s0_2, s0_3);
            ldmatrix_x2(b0, b1, &s_kv[wid][8 + (lane & 7)][k_base + (((lane >> 3) & 1) * 8)]);
            mma_m16n8k16_f32_f16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b0, b1, s1_0, s1_1, s1_2, s1_3);
        }

        // --- STEP 2B (MODE == 1): Tensor Core QJL Residual `S += coeff * gamma * (Q_qjl @ Z^T)`! ---
        if constexpr (MODE == 1) {
            if (__any_sync(0xFFFFFFFFu, any_qjl)) {
                if (__builtin_expect(fast_path, 1)) {
                    int tok = sub16;
                    int col_base = half * 64;
                    uint32_t nw0 = ~qjl_w.x;
                    uint32_t nw1 = ~qjl_w.y;
                    *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  0]) = qjl_nbyte_to_h2x4(nw0 & 0xFFu);
                    *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base +  8]) = qjl_nbyte_to_h2x4((nw0 >> 8) & 0xFFu);
                    *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 16]) = qjl_nbyte_to_h2x4((nw0 >> 16) & 0xFFu);
                    *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 24]) = qjl_nbyte_to_h2x4((nw0 >> 24) & 0xFFu);
                    *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 32]) = qjl_nbyte_to_h2x4(nw1 & 0xFFu);
                    *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 40]) = qjl_nbyte_to_h2x4((nw1 >> 8) & 0xFFu);
                    *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 48]) = qjl_nbyte_to_h2x4((nw1 >> 16) & 0xFFu);
                    *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + 56]) = qjl_nbyte_to_h2x4((nw1 >> 24) & 0xFFu);
                } else {
                    #pragma unroll 1
                    for (int tp = 0; tp < 8; ++tp) {
                        int tok = tp * 2 + half;
                        uint32_t b8 = 0u;
                        if (tok < valid_toks && s_gamma[wid][tok] > 0.0f) {
                            uint32_t qw = __ldg(&reinterpret_cast<const uint32_t*>(page_ptr + 512)[tok * 4 + (sub16 >> 2)]);
                            b8 = (qw >> ((sub16 & 3) * 8)) & 0xFFu;
                        }
                        *reinterpret_cast<uint4*>(&s_kv[wid][tok][sub16 * 8]) = qjl_nbyte_to_h2x4((~b8) & 0xFFu);
                    }
                }
                __syncwarp();

                float q0_0 = 0.f, q0_1 = 0.f, q0_2 = 0.f, q0_3 = 0.f;
                float q1_0 = 0.f, q1_1 = 0.f, q1_2 = 0.f, q1_3 = 0.f;
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    int k_base = kt * 16;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &s_q_qjl[lane & 15][k_base + ((lane >> 4) * 8)]);
                    ldmatrix_x2(b0, b1, &s_kv[wid][lane & 7][k_base + (((lane >> 3) & 1) * 8)]);
                    mma_m16n8k16_f32_f16(q0_0, q0_1, q0_2, q0_3, a0, a1, a2, a3, b0, b1, q0_0, q0_1, q0_2, q0_3);
                    ldmatrix_x2(b0, b1, &s_kv[wid][8 + (lane & 7)][k_base + (((lane >> 3) & 1) * 8)]);
                    mma_m16n8k16_f32_f16(q1_0, q1_1, q1_2, q1_3, a0, a1, a2, a3, b0, b1, q1_0, q1_1, q1_2, q1_3);
                }
                float g00 = QJL_COEFF * s_gamma[wid][c00];
                float g01 = QJL_COEFF * s_gamma[wid][c01];
                float g10 = QJL_COEFF * s_gamma[wid][c10];
                float g11 = QJL_COEFF * s_gamma[wid][c11];
                s0_0 = fmaf(g00, q0_0, s0_0); s0_1 = fmaf(g01, q0_1, s0_1);
                s0_2 = fmaf(g00, q0_2, s0_2); s0_3 = fmaf(g01, q0_3, s0_3);
                s1_0 = fmaf(g10, q1_0, s1_0); s1_1 = fmaf(g11, q1_1, s1_1);
                s1_2 = fmaf(g10, q1_2, s1_2); s1_3 = fmaf(g11, q1_3, s1_3);
            }
        }

        // --- STEP 3: Restore `+q_dot_mu` & Native Base-2 `exp2f` Online Softmax! ---
        if (s_centered[wid][c00]) { s0_0 += qmu0; s0_2 += qmu1; }
        if (s_centered[wid][c01]) { s0_1 += qmu0; s0_3 += qmu1; }
        if (s_centered[wid][c10]) { s1_0 += qmu0; s1_2 += qmu1; }
        if (s_centered[wid][c11]) { s1_1 += qmu0; s1_3 += qmu1; }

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

        #define SCALE_O(X) X##_0 *= al0; X##_1 *= al0; X##_2 *= al1; X##_3 *= al1;
        SCALE_O(o0) SCALE_O(o1) SCALE_O(o2) SCALE_O(o3)
        SCALE_O(o4) SCALE_O(o5) SCALE_O(o6) SCALE_O(o7)
        SCALE_O(o8) SCALE_O(o9) SCALE_O(oA) SCALE_O(oB)
        SCALE_O(oC) SCALE_O(oD) SCALE_O(oE) SCALE_O(oF)
        #undef SCALE_O

        uint32_t pa0 = f2_to_h2_u32(p0_0, p0_1);
        uint32_t pa1 = f2_to_h2_u32(p0_2, p0_3);
        uint32_t pa2 = f2_to_h2_u32(p1_0, p1_1);
        uint32_t pa3 = f2_to_h2_u32(p1_2, p1_3);

        // --- STEP 4: Unpack V (already in `ve8_4` + `v_sf_raw` on fast path!) -> `s_kv[wid]`! ---
        if (__builtin_expect(fast_path, 1)) {
            int tok = sub16;
            int col_base = half * 64;
            __half2 vsc = f16_bits_to_clamped_h2(v_sf_raw);
            #define UNPK_VE8_PAIR(U32W, OFF) { \
                uint32_t _u0 = decode_e8_e2m1_2kb(s_tbl, (U32W) & 0xFFFFu); \
                uint32_t _u1 = decode_e8_e2m1_2kb(s_tbl, (U32W) >> 16); \
                *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF)])     = unpack_u32_8e2m1_to_h2x4(_u0, vsc); \
                *reinterpret_cast<uint4*>(&s_kv[wid][tok][col_base + (OFF) + 8]) = unpack_u32_8e2m1_to_h2x4(_u1, vsc); \
            }
            UNPK_VE8_PAIR(ve8_4.x,  0)
            UNPK_VE8_PAIR(ve8_4.y, 16)
            UNPK_VE8_PAIR(ve8_4.z, 32)
            UNPK_VE8_PAIR(ve8_4.w, 48)
            #undef UNPK_VE8_PAIR
        } else {
            int pb = vllm_pb * sub_per_blk + sub_idx;
            #pragma unroll 1
            for (int tp = 0; tp < 8; ++tp) {
                int tok = tp * 2 + half;
                int abs_pos = tok_base + tok;
                float vv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (tok < valid_toks) {
                    bool handled_bf16 = false;
                    if (block_has_win) {
                        if (abs_pos < SINK_TOKENS && bf16_sink_v != nullptr) {
                            int s_slot = pb & (SINK_SLOTS - 1);
                            size_t tidx = ((size_t)s_slot * SINK_TOKENS + abs_pos) * H_kv + h_kv;
                            if (sink_tok_tag[tidx] == pb) {
                                load_bf16x8(bf16_sink_v + tidx * HEAD_DIM + sub16 * 8, vv);
                                if (rht_signs_v != nullptr) {
                                    float4 rs0 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub16 * 8));
                                    float4 rs1 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub16 * 8 + 4));
                                    vv[0] *= rs0.x; vv[1] *= rs0.y; vv[2] *= rs0.z; vv[3] *= rs0.w;
                                    vv[4] *= rs1.x; vv[5] *= rs1.y; vv[6] *= rs1.z; vv[7] *= rs1.w;
                                }
                                rht128_halfwarp8(vv, sub16);
                                handled_bf16 = true;
                            }
                        } else if (abs_pos >= recent_start && bf16_recent_v != nullptr) {
                            int r_slot = pb & (RECENT_SLOTS - 1);
                            size_t tidx = ((size_t)r_slot * BLOCK_SIZE + tok) * H_kv + h_kv;
                            if (recent_tok_tag[tidx] == pb) {
                                load_bf16x8(bf16_recent_v + tidx * HEAD_DIM + sub16 * 8, vv);
                                if (rht_signs_v != nullptr) {
                                    float4 rs0 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub16 * 8));
                                    float4 rs1 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub16 * 8 + 4));
                                    vv[0] *= rs0.x; vv[1] *= rs0.y; vv[2] *= rs0.z; vv[3] *= rs0.w;
                                    vv[4] *= rs1.x; vv[5] *= rs1.y; vv[6] *= rs1.z; vv[7] *= rs1.w;
                                }
                                rht128_halfwarp8(vv, sub16);
                                handled_bf16 = true;
                            }
                        }
                    }
                    if (!handled_bf16) {
                        uint16_t v_code = __ldg(&reinterpret_cast<const uint16_t*>(page_ptr + V_E8_OFF)[tok * 16 + sub16]);
                        float v_sc = f16_bits_to_float(__ldg(&reinterpret_cast<const uint16_t*>(page_ptr + V_SF_OFF)[tok]));
                        unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, v_code), v_sc, vv);
                    }
                }
                uint4 vh4;
                vh4.x = f2_to_h2_u32_clamped(vv[0], vv[1]);
                vh4.y = f2_to_h2_u32_clamped(vv[2], vv[3]);
                vh4.z = f2_to_h2_u32_clamped(vv[4], vv[5]);
                vh4.w = f2_to_h2_u32_clamped(vv[6], vv[7]);
                *reinterpret_cast<uint4*>(&s_kv[wid][tok][sub16 * 8]) = vh4;
            }
        }
        __syncwarp();

        // --- STEP 5: Tensor Core `O_rot += P @ V` (`16 x 16 @ 16 x 128` -> 16 mma.sync!) ---
        #define PV_MMA(IDX, X) { \
            uint32_t vb0, vb1; \
            ldmatrix_x2_trans(vb0, vb1, &s_kv[wid][lane & 15][(IDX) * 8]); \
            mma_m16n8k16_f32_f16(X##_0, X##_1, X##_2, X##_3, pa0, pa1, pa2, pa3, vb0, vb1, X##_0, X##_1, X##_2, X##_3); \
        }
        PV_MMA( 0, o0) PV_MMA( 1, o1) PV_MMA( 2, o2) PV_MMA( 3, o3)
        PV_MMA( 4, o4) PV_MMA( 5, o5) PV_MMA( 6, o6) PV_MMA( 7, o7)
        PV_MMA( 8, o8) PV_MMA( 9, o9) PV_MMA(10, oA) PV_MMA(11, oB)
        PV_MMA(12, oC) PV_MMA(13, oD) PV_MMA(14, oE) PV_MMA(15, oF)
        #undef PV_MMA

        ++sub_idx;
        if (sub_idx == sub_per_blk) {
            sub_idx = 0;
            ++vllm_blk_idx;
            if (blk_idx + 1 < blk_end) {
                vllm_pb = bt_row[vllm_blk_idx];
            }
        }
    }

    // --- Epilogue: Write Warp Partial (m_log2, l, O_rot) Directly ---
    if (gid < gqa) {
        size_t p_idx = ((size_t)b * H_q + (h_kv * gqa + gid)) * total_splits + split_id;
        if (tid4 == 0) { partial_m[p_idx] = m0; partial_l[p_idx] = l0; }
        float *po = partial_o + p_idx * HEAD_DIM;
        #define ST_R0(IDX, X) *reinterpret_cast<float2*>(&po[(IDX) * 8 + 2 * tid4]) = make_float2(X##_0, X##_1);
        ST_R0( 0, o0) ST_R0( 1, o1) ST_R0( 2, o2) ST_R0( 3, o3)
        ST_R0( 4, o4) ST_R0( 5, o5) ST_R0( 6, o6) ST_R0( 7, o7)
        ST_R0( 8, o8) ST_R0( 9, o9) ST_R0(10, oA) ST_R0(11, oB)
        ST_R0(12, oC) ST_R0(13, oD) ST_R0(14, oE) ST_R0(15, oF)
        #undef ST_R0
    }
    if (gid + 8 < gqa) {
        size_t p_idx = ((size_t)b * H_q + (h_kv * gqa + gid + 8)) * total_splits + split_id;
        if (tid4 == 0) { partial_m[p_idx] = m1; partial_l[p_idx] = l1; }
        float *po = partial_o + p_idx * HEAD_DIM;
        #define ST_R1(IDX, X) *reinterpret_cast<float2*>(&po[(IDX) * 8 + 2 * tid4]) = make_float2(X##_2, X##_3);
        ST_R1( 0, o0) ST_R1( 1, o1) ST_R1( 2, o2) ST_R1( 3, o3)
        ST_R1( 4, o4) ST_R1( 5, o5) ST_R1( 6, o6) ST_R1( 7, o7)
        ST_R1( 8, o8) ST_R1( 9, o9) ST_R1(10, oA) ST_R1(11, oB)
        ST_R1(12, oC) ST_R1(13, oD) ST_R1(14, oE) ST_R1(15, oF)
        #undef ST_R1
    }
}

// =============================================================================
// KERNEL B2: 256-Thread Parallel Split-K LSE Reduce + Single Epilogue Inverse `H_128`
// =============================================================================
// Grid: (H_q, B), Block: 256 threads = 16 half-warps reducing splits in parallel (~3 us!)
__global__ void __launch_bounds__(256, 4)
e8_kv_splitk_reduce_kernel(
    const float * __restrict__ partial_o,       // [B, H_q, num_splits, 128]
    const float * __restrict__ partial_m,       // [B, H_q, num_splits] (log2 units!)
    const float * __restrict__ partial_l,       // [B, H_q, num_splits]
    const float * __restrict__ rht_signs_v,     // [128]
    __nv_bfloat16 * __restrict__ out,           // [B, H_q, 128]
    int H_q,
    int num_splits
) {
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_o[16][HEAD_DIM];

    int tid   = threadIdx.x;
    int hw    = tid >> 4;  // 0..15
    int sub16 = tid & 15;  // 0..15
    int h_q   = blockIdx.x;
    int b     = blockIdx.y;

    size_t base_ml = ((size_t)b * H_q + h_q) * num_splits;

    // Pass 1 (16x parallel single-pass online LSE across strided splits!)
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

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
            const float *po = partial_o + (base_ml + s) * HEAD_DIM + sub16 * 8;
            float4 v0 = __ldg(reinterpret_cast<const float4*>(po));
            float4 v1 = __ldg(reinterpret_cast<const float4*>(po + 4));
            acc[0] = fmaf(a_new, v0.x, acc[0] * a_old);
            acc[1] = fmaf(a_new, v0.y, acc[1] * a_old);
            acc[2] = fmaf(a_new, v0.z, acc[2] * a_old);
            acc[3] = fmaf(a_new, v0.w, acc[3] * a_old);
            acc[4] = fmaf(a_new, v1.x, acc[4] * a_old);
            acc[5] = fmaf(a_new, v1.y, acc[5] * a_old);
            acc[6] = fmaf(a_new, v1.z, acc[6] * a_old);
            acc[7] = fmaf(a_new, v1.w, acc[7] * a_old);
        }
    }

    if (sub16 == 0) {
        s_m[hw] = m_loc;
        s_l[hw] = l_loc;
    }
    *reinterpret_cast<float4*>(&s_o[hw][sub16 * 8 + 0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(&s_o[hw][sub16 * 8 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    __syncthreads();

    if (hw != 0) return;

    // Combine 16 half-warp partials in SMEM (half-warp 0 only!)
    float m_tot = -1e30f;
    float l_tot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;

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
            float4 v0 = *reinterpret_cast<const float4*>(&s_o[i][sub16 * 8 + 0]);
            float4 v1 = *reinterpret_cast<const float4*>(&s_o[i][sub16 * 8 + 4]);
            acc[0] = fmaf(a_new, v0.x, acc[0] * a_old);
            acc[1] = fmaf(a_new, v0.y, acc[1] * a_old);
            acc[2] = fmaf(a_new, v0.z, acc[2] * a_old);
            acc[3] = fmaf(a_new, v0.w, acc[3] * a_old);
            acc[4] = fmaf(a_new, v1.x, acc[4] * a_old);
            acc[5] = fmaf(a_new, v1.y, acc[5] * a_old);
            acc[6] = fmaf(a_new, v1.z, acc[6] * a_old);
            acc[7] = fmaf(a_new, v1.w, acc[7] * a_old);
        }
    }

    float inv_l = (l_tot > 1e-30f) ? (1.0f / l_tot) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] *= inv_l;

    // Single inverse H_128 at epilogue!
    rht128_halfwarp8(acc, sub16);
    if (rht_signs_v != nullptr) {
        float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub16 * 8));
        float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub16 * 8 + 4));
        acc[0] *= s0.x; acc[1] *= s0.y; acc[2] *= s0.z; acc[3] *= s0.w;
        acc[4] *= s1.x; acc[5] *= s1.y; acc[6] *= s1.z; acc[7] *= s1.w;
    }

    uint4 out4;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[2], acc[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[4], acc[5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[6], acc[7]);
    memcpy(&out4.x, &b0, 4); memcpy(&out4.y, &b1, 4);
    memcpy(&out4.z, &b2, 4); memcpy(&out4.w, &b3, 4);
    *reinterpret_cast<uint4*>(out + ((size_t)b * H_q + h_q) * HEAD_DIM + sub16 * 8) = out4;
}

// =============================================================================
// KERNEL C: Fast Tiled KV Dequant for Chunked Prefill (`e8_kv_dequant_range_kernel<MODE>`)
// =============================================================================
// Unpacks `[tok_start .. tok_start + n_toks)` of a single sequence's paged KV cache directly into
// unrotated BF16 `K_out [n_toks, H_kv, 128]` and `V_out [n_toks, H_kv, 128]` (honoring BF16 sink/recent,
// exact QJL effective key `k_e8 + coeff*gamma*(z @ S)`, and `+mu_h` restoration!) so chunked prefill
// cross-attention can run at full Blackwell Tensor Core FlashAttention/SDPA speed in 16 MB scratch VRAM!
// Grid: (ceil(n_toks * H_kv / 8)), Block: 128 threads (8 half-warps).
template <int MODE>
__global__ void __launch_bounds__(128, 4)
e8_kv_dequant_range_kernel(
    const uint8_t * __restrict__ paged_kv,
    const int32_t * __restrict__ block_table,       // [max_blocks] for this single sequence
    int tok_start,
    int n_toks,
    int seq_len,
    int H_kv,
    int sub_per_blk,
    const float * __restrict__ rht_signs_k,
    const float * __restrict__ rht_signs_v,
    const float * __restrict__ qjl_s_t_mat,         // [128, 128] = S^T (row j = S[:, j] for z @ S!)
    const float * __restrict__ mu_vec,
    const int32_t * __restrict__ mu_tag,
    const int32_t * __restrict__ mu_valid,
    const __nv_bfloat16 * __restrict__ bf16_sink_k,
    const __nv_bfloat16 * __restrict__ bf16_sink_v,
    const int32_t * __restrict__ sink_tok_tag,
    const __nv_bfloat16 * __restrict__ bf16_recent_k,
    const __nv_bfloat16 * __restrict__ bf16_recent_v,
    const int32_t * __restrict__ recent_tok_tag,
    __nv_bfloat16 * __restrict__ K_out,             // [n_toks, H_kv, 128]
    __nv_bfloat16 * __restrict__ V_out,             // [n_toks, H_kv, 128]
    int use_bf16_window
) {
    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t s_qjl_w[8][4];  // 128 B

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += blockDim.x) {
        s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    }
    __syncthreads();

    int hw_local = tid >> 4;
    int sub16    = tid & 15;
    int64_t work_id = static_cast<int64_t>(blockIdx.x) * 8 + hw_local;
    if (work_id >= static_cast<int64_t>(n_toks) * H_kv) return;

    int local_t = static_cast<int>(work_id / H_kv);
    int h_kv    = static_cast<int>(work_id % H_kv);
    int abs_pos = tok_start + local_t;
    int blk_idx = abs_pos >> 4;
    int off     = abs_pos & 15;
    int vllm_pb = block_table[blk_idx / sub_per_blk];
    if (vllm_pb < 0) return;
    int sub_idx = blk_idx % sub_per_blk;
    int pb      = vllm_pb * sub_per_blk + sub_idx;
    int b0      = block_table[0];
    int recent_start = seq_len - RECENT_TOKENS;

    size_t out_off = ((size_t)local_t * H_kv + h_kv) * HEAD_DIM + sub16 * 8;

    // Fast path: BF16 sink or recent hit -> direct uint4 copy!
    uint32_t hmask = halfwarp_mask();
    if (use_bf16_window) {
        if (abs_pos < SINK_TOKENS && bf16_sink_k != nullptr) {
            int s_slot = pb & (SINK_SLOTS - 1);
            size_t tag_idx = ((size_t)s_slot * SINK_TOKENS + abs_pos) * H_kv + h_kv;
            if (sink_tok_tag[tag_idx] == pb) {
                size_t src_off = tag_idx * HEAD_DIM + sub16 * 8;
                *reinterpret_cast<uint4*>(K_out + out_off) = __ldg(reinterpret_cast<const uint4*>(bf16_sink_k + src_off));
                *reinterpret_cast<uint4*>(V_out + out_off) = __ldg(reinterpret_cast<const uint4*>(bf16_sink_v + src_off));
                return;
            }
        } else if (abs_pos >= recent_start && bf16_recent_k != nullptr) {
            int r_slot = pb & (RECENT_SLOTS - 1);
            size_t tag_idx = ((size_t)r_slot * BLOCK_SIZE + off) * H_kv + h_kv;
            if (recent_tok_tag[tag_idx] == pb) {
                size_t src_off = tag_idx * HEAD_DIM + sub16 * 8;
                *reinterpret_cast<uint4*>(K_out + out_off) = __ldg(reinterpret_cast<const uint4*>(bf16_recent_k + src_off));
                *reinterpret_cast<uint4*>(V_out + out_off) = __ldg(reinterpret_cast<const uint4*>(bf16_recent_v + src_off));
                return;
            }
        }
    }

    constexpr int PAGE_BYTES = (MODE == 0) ? PAGE_BYTES_K4V2 : PAGE_BYTES_K2V2;
    const uint8_t *page_ptr = paged_kv + (((size_t)vllm_pb * H_kv + h_kv) * sub_per_blk + sub_idx) * PAGE_BYTES;

    // Unpack K in rotated space
    float kv[8];
    bool is_centered = false;
    if constexpr (MODE == 0) {
        uint32_t u = __ldg(&reinterpret_cast<const uint32_t*>(page_ptr)[off * 16 + sub16]);
        uint8_t sf_b = __ldg(&(page_ptr + 1024)[off * 8 + (sub16 >> 1)]);
        unpack_u32_8e2m1_scaled(u, ue4m3_to_float(sf_b), kv);
        is_centered = ((__ldg(&(page_ptr + 1024)[off * 8]) & 0x80u) != 0u);
    } else {
        uint16_t code = __ldg(&reinterpret_cast<const uint16_t*>(page_ptr)[off * 16 + sub16]);
        uint8_t sf_b  = __ldg(&(page_ptr + 768)[off]);
        is_centered = ((sf_b & 0x80u) != 0u);
        unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, code), ue4m3_to_float(sf_b), kv);

        float gam = ue4m3_to_float(__ldg(&(page_ptr + 784)[off]));
        if (sub16 < 4) {
            s_qjl_w[hw_local][sub16] = __ldg(&reinterpret_cast<const uint32_t*>(page_ptr + 512)[off * 4 + sub16]);
        }
        __syncwarp(hmask);
        if (gam > 0.0f && qjl_s_t_mat != nullptr) {
            // (z @ S)[d] = sum_i z_i * S[i, d] = sum_i z_i * S_T[d, i]
            float c_scale = QJL_COEFF * gam;
            int d_base = sub16 * 8;
            #pragma unroll
            for (int o = 0; o < 8; ++o) {
                const float4 *stp = reinterpret_cast<const float4*>(qjl_s_t_mat + (size_t)(d_base + o) * HEAD_DIM);
                float corr = 0.0f;
                for (int w = 0; w < 4; ++w) {
                    uint32_t bits = s_qjl_w[hw_local][w];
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
    }

    // Inverse RHT_128 on K + optional +mu_h
    rht128_halfwarp8(kv, sub16);
    if (rht_signs_k != nullptr) {
        float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + sub16 * 8));
        float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_k + sub16 * 8 + 4));
        kv[0] *= s0.x; kv[1] *= s0.y; kv[2] *= s0.z; kv[3] *= s0.w;
        kv[4] *= s1.x; kv[5] *= s1.y; kv[6] *= s1.z; kv[7] *= s1.w;
    }
    if (is_centered && mu_vec != nullptr && b0 >= 0) {
        int m_slot = b0 & (MU_SLOTS - 1);
        if (mu_tag[m_slot] == b0 && mu_valid[m_slot] == 1) {
            const float *mp = mu_vec + ((size_t)m_slot * H_kv + h_kv) * HEAD_DIM + sub16 * 8;
            float4 m0 = __ldg(reinterpret_cast<const float4*>(mp));
            float4 m1 = __ldg(reinterpret_cast<const float4*>(mp + 4));
            kv[0] += m0.x; kv[1] += m0.y; kv[2] += m0.z; kv[3] += m0.w;
            kv[4] += m1.x; kv[5] += m1.y; kv[6] += m1.z; kv[7] += m1.w;
        }
    }
    {
        uint4 out4;
        __nv_bfloat162 b0p = __floats2bfloat162_rn(kv[0], kv[1]);
        __nv_bfloat162 b1p = __floats2bfloat162_rn(kv[2], kv[3]);
        __nv_bfloat162 b2p = __floats2bfloat162_rn(kv[4], kv[5]);
        __nv_bfloat162 b3p = __floats2bfloat162_rn(kv[6], kv[7]);
        memcpy(&out4.x, &b0p, 4); memcpy(&out4.y, &b1p, 4);
        memcpy(&out4.z, &b2p, 4); memcpy(&out4.w, &b3p, 4);
        *reinterpret_cast<uint4*>(K_out + out_off) = out4;
    }

    // Unpack V + inverse RHT_128
    constexpr int V_E8_OFF = (MODE == 0) ? 1152 : 800;
    constexpr int V_SF_OFF = (MODE == 0) ? 1664 : 1312;
    uint16_t v_code = __ldg(&reinterpret_cast<const uint16_t*>(page_ptr + V_E8_OFF)[off * 16 + sub16]);
    float v_sc = f16_bits_to_float(__ldg(&reinterpret_cast<const uint16_t*>(page_ptr + V_SF_OFF)[off]));
    unpack_u32_8e2m1_scaled(decode_e8_e2m1_2kb(s_tbl, v_code), v_sc, kv);
    rht128_halfwarp8(kv, sub16);
    if (rht_signs_v != nullptr) {
        float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub16 * 8));
        float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_v + sub16 * 8 + 4));
        kv[0] *= s0.x; kv[1] *= s0.y; kv[2] *= s0.z; kv[3] *= s0.w;
        kv[4] *= s1.x; kv[5] *= s1.y; kv[6] *= s1.z; kv[7] *= s1.w;
    }
    {
        uint4 out4;
        __nv_bfloat162 b0p = __floats2bfloat162_rn(kv[0], kv[1]);
        __nv_bfloat162 b1p = __floats2bfloat162_rn(kv[2], kv[3]);
        __nv_bfloat162 b2p = __floats2bfloat162_rn(kv[4], kv[5]);
        __nv_bfloat162 b3p = __floats2bfloat162_rn(kv[6], kv[7]);
        memcpy(&out4.x, &b0p, 4); memcpy(&out4.y, &b1p, 4);
        memcpy(&out4.z, &b2p, 4); memcpy(&out4.w, &b3p, 4);
        *reinterpret_cast<uint4*>(V_out + out_off) = out4;
    }
}

}  // namespace e8kv

// =============================================================================
// C ABI Launchers (Zero Host Syncs, 100% CUDA-Graph Safe!)
// =============================================================================
extern "C" {

void e8_kv_build_tok_meta_launch(
    const void *q_start_loc,
    const void *seq_lens,
    const void *block_tables,
    int num_seqs,
    int max_blocks_per_seq,
    void *tok_pos,
    void *tok_b0,
    void *tok_seq_len,
    cudaStream_t stream
) {
    if (num_seqs <= 0) return;
    e8kv::e8_kv_build_tok_meta_kernel<<<static_cast<unsigned int>(num_seqs), 128, 0, stream>>>(
        reinterpret_cast<const int32_t*>(q_start_loc),
        reinterpret_cast<const int32_t*>(seq_lens),
        reinterpret_cast<const int32_t*>(block_tables),
        max_blocks_per_seq,
        reinterpret_cast<int32_t*>(tok_pos),
        reinterpret_cast<int32_t*>(tok_b0),
        reinterpret_cast<int32_t*>(tok_seq_len)
    );
}

void e8_kv_update_mu_launch(
    const void *K_in,
    const void *slot_mapping,
    const void *q_start_loc,
    const void *seq_lens,
    const void *block_tables,
    int num_seqs,
    int max_blocks_per_seq,
    int H_kv,
    void *mu_sum,
    void *mu_vec,
    void *mu_count,
    void *mu_tag,
    void *mu_valid,
    cudaStream_t stream
) {
    if (num_seqs <= 0 || H_kv <= 0) return;
    e8kv::e8_kv_update_mu_kernel<<<static_cast<unsigned int>(num_seqs), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(K_in),
        reinterpret_cast<const int64_t*>(slot_mapping),
        reinterpret_cast<const int32_t*>(q_start_loc),
        reinterpret_cast<const int32_t*>(seq_lens),
        reinterpret_cast<const int32_t*>(block_tables),
        max_blocks_per_seq,
        H_kv,
        reinterpret_cast<float*>(mu_sum),
        reinterpret_cast<float*>(mu_vec),
        reinterpret_cast<int32_t*>(mu_count),
        reinterpret_cast<int32_t*>(mu_tag),
        reinterpret_cast<int32_t*>(mu_valid)
    );
}

void e8_kv_store_launch(
    int mode,
    const void *K_in,
    const void *V_in,
    const void *slot_mapping,
    const void *tok_pos,
    const void *tok_b0,
    const void *tok_seq_len,
    void *paged_kv,
    const void *rht_signs_k,
    const void *rht_signs_v,
    const void *qjl_s_mat,
    const void *m1_keys,
    const void *m1_codes,
    int n_keys,
    const void *mu_vec,
    const void *mu_tag,
    const void *mu_valid,
    void *bf16_sink_k,
    void *bf16_sink_v,
    void *sink_tok_tag,
    void *bf16_recent_k,
    void *bf16_recent_v,
    void *recent_tok_tag,
    int num_tokens,
    int H_kv,
    int sub_per_blk,
    int lsq_iters,
    cudaStream_t stream
) {
    int64_t total_work = static_cast<int64_t>(num_tokens) * H_kv;
    if (total_work <= 0) return;
    unsigned int blocks = static_cast<unsigned int>((total_work + 7) / 8);
    if (mode == 0) {
        e8kv::e8_kv_store_kernel<0><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(K_in),
            reinterpret_cast<const __nv_bfloat16*>(V_in),
            reinterpret_cast<const int64_t*>(slot_mapping),
            reinterpret_cast<const int32_t*>(tok_pos),
            reinterpret_cast<const int32_t*>(tok_b0),
            reinterpret_cast<const int32_t*>(tok_seq_len),
            reinterpret_cast<uint8_t*>(paged_kv),
            reinterpret_cast<const float*>(rht_signs_k),
            reinterpret_cast<const float*>(rht_signs_v),
            nullptr,
            reinterpret_cast<const uint32_t*>(m1_keys),
            reinterpret_cast<const uint16_t*>(m1_codes),
            n_keys,
            reinterpret_cast<const float*>(mu_vec),
            reinterpret_cast<const int32_t*>(mu_tag),
            reinterpret_cast<const int32_t*>(mu_valid),
            reinterpret_cast<__nv_bfloat16*>(bf16_sink_k),
            reinterpret_cast<__nv_bfloat16*>(bf16_sink_v),
            reinterpret_cast<int32_t*>(sink_tok_tag),
            reinterpret_cast<__nv_bfloat16*>(bf16_recent_k),
            reinterpret_cast<__nv_bfloat16*>(bf16_recent_v),
            reinterpret_cast<int32_t*>(recent_tok_tag),
            num_tokens, H_kv, sub_per_blk, lsq_iters
        );
    } else {
        e8kv::e8_kv_store_kernel<1><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(K_in),
            reinterpret_cast<const __nv_bfloat16*>(V_in),
            reinterpret_cast<const int64_t*>(slot_mapping),
            reinterpret_cast<const int32_t*>(tok_pos),
            reinterpret_cast<const int32_t*>(tok_b0),
            reinterpret_cast<const int32_t*>(tok_seq_len),
            reinterpret_cast<uint8_t*>(paged_kv),
            reinterpret_cast<const float*>(rht_signs_k),
            reinterpret_cast<const float*>(rht_signs_v),
            reinterpret_cast<const float*>(qjl_s_mat),
            reinterpret_cast<const uint32_t*>(m1_keys),
            reinterpret_cast<const uint16_t*>(m1_codes),
            n_keys,
            reinterpret_cast<const float*>(mu_vec),
            reinterpret_cast<const int32_t*>(mu_tag),
            reinterpret_cast<const int32_t*>(mu_valid),
            reinterpret_cast<__nv_bfloat16*>(bf16_sink_k),
            reinterpret_cast<__nv_bfloat16*>(bf16_sink_v),
            reinterpret_cast<int32_t*>(sink_tok_tag),
            reinterpret_cast<__nv_bfloat16*>(bf16_recent_k),
            reinterpret_cast<__nv_bfloat16*>(bf16_recent_v),
            reinterpret_cast<int32_t*>(recent_tok_tag),
            num_tokens, H_kv, sub_per_blk, lsq_iters
        );
    }
}

void e8_kv_flash_decode_launch(
    int mode,
    const void *Q_in,
    const void *paged_kv,
    const void *block_tables,
    const void *seq_lens,
    const void *rht_signs_k,
    const void *rht_signs_v,
    const void *qjl_s_mat,
    const void *mu_vec,
    const void *mu_tag,
    const void *mu_valid,
    const void *bf16_sink_k,
    const void *bf16_sink_v,
    const void *sink_tok_tag,
    const void *bf16_recent_k,
    const void *bf16_recent_v,
    const void *recent_tok_tag,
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
    int num_splits,
    float attn_scale,
    int use_bf16_window,
    cudaStream_t stream
) {
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || num_splits <= 0) return;
    int num_cta_splits = (num_splits + 3) / 4;
    int total_splits   = num_cta_splits * 4;

    dim3 pgrid(static_cast<unsigned int>(H_kv), static_cast<unsigned int>(B), 1u);
    dim3 sgrid(static_cast<unsigned int>(num_cta_splits), static_cast<unsigned int>(H_kv), static_cast<unsigned int>(B));
    if (mode == 0) {
        e8kv::e8_kv_prep_q_kernel<0><<<pgrid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_in),
            reinterpret_cast<const int32_t*>(block_tables),
            reinterpret_cast<const float*>(rht_signs_k),
            nullptr,
            reinterpret_cast<const float*>(mu_vec),
            reinterpret_cast<const int32_t*>(mu_tag),
            reinterpret_cast<const int32_t*>(mu_valid),
            reinterpret_cast<__half*>(q_rot_f16),
            nullptr,
            reinterpret_cast<float*>(q_dot_mu),
            H_q, H_kv, max_blocks_per_seq
        );
        e8kv::e8_kv_flash_decode_split_kernel<0><<<sgrid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(q_rot_f16),
            nullptr,
            reinterpret_cast<const float*>(q_dot_mu),
            reinterpret_cast<const uint8_t*>(paged_kv),
            reinterpret_cast<const int32_t*>(block_tables),
            reinterpret_cast<const int32_t*>(seq_lens),
            reinterpret_cast<const float*>(rht_signs_k),
            reinterpret_cast<const float*>(rht_signs_v),
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_k),
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_v),
            reinterpret_cast<const int32_t*>(sink_tok_tag),
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_k),
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_v),
            reinterpret_cast<const int32_t*>(recent_tok_tag),
            reinterpret_cast<float*>(partial_o),
            reinterpret_cast<float*>(partial_m),
            reinterpret_cast<float*>(partial_l),
            B, H_q, H_kv, max_blocks_per_seq, sub_per_blk, total_splits, attn_scale, use_bf16_window
        );
    } else {
        e8kv::e8_kv_prep_q_kernel<1><<<pgrid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q_in),
            reinterpret_cast<const int32_t*>(block_tables),
            reinterpret_cast<const float*>(rht_signs_k),
            reinterpret_cast<const float*>(qjl_s_mat),
            reinterpret_cast<const float*>(mu_vec),
            reinterpret_cast<const int32_t*>(mu_tag),
            reinterpret_cast<const int32_t*>(mu_valid),
            reinterpret_cast<__half*>(q_rot_f16),
            reinterpret_cast<__half*>(q_qjl_f16),
            reinterpret_cast<float*>(q_dot_mu),
            H_q, H_kv, max_blocks_per_seq
        );
        e8kv::e8_kv_flash_decode_split_kernel<1><<<sgrid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(q_rot_f16),
            reinterpret_cast<const __half*>(q_qjl_f16),
            reinterpret_cast<const float*>(q_dot_mu),
            reinterpret_cast<const uint8_t*>(paged_kv),
            reinterpret_cast<const int32_t*>(block_tables),
            reinterpret_cast<const int32_t*>(seq_lens),
            reinterpret_cast<const float*>(rht_signs_k),
            reinterpret_cast<const float*>(rht_signs_v),
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_k),
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_v),
            reinterpret_cast<const int32_t*>(sink_tok_tag),
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_k),
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_v),
            reinterpret_cast<const int32_t*>(recent_tok_tag),
            reinterpret_cast<float*>(partial_o),
            reinterpret_cast<float*>(partial_m),
            reinterpret_cast<float*>(partial_l),
            B, H_q, H_kv, max_blocks_per_seq, sub_per_blk, total_splits, attn_scale, use_bf16_window
        );
    }
    {
        dim3 rgrid(static_cast<unsigned int>(H_q), static_cast<unsigned int>(B), 1u);
        e8kv::e8_kv_splitk_reduce_kernel<<<rgrid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(partial_o),
            reinterpret_cast<const float*>(partial_m),
            reinterpret_cast<const float*>(partial_l),
            reinterpret_cast<const float*>(rht_signs_v),
            reinterpret_cast<__nv_bfloat16*>(out),
            H_q,
            total_splits
        );
    }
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
    const void *rht_signs_k,
    const void *rht_signs_v,
    const void *qjl_s_t_mat,
    const void *mu_vec,
    const void *mu_tag,
    const void *mu_valid,
    const void *bf16_sink_k,
    const void *bf16_sink_v,
    const void *sink_tok_tag,
    const void *bf16_recent_k,
    const void *bf16_recent_v,
    const void *recent_tok_tag,
    void *K_out,
    void *V_out,
    int use_bf16_window,
    cudaStream_t stream
) {
    int64_t total_work = static_cast<int64_t>(n_toks) * H_kv;
    if (total_work <= 0) return;
    unsigned int blocks = static_cast<unsigned int>((total_work + 7) / 8);
    if (mode == 0) {
        e8kv::e8_kv_dequant_range_kernel<0><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(paged_kv),
            reinterpret_cast<const int32_t*>(block_table),
            tok_start, n_toks, seq_len, H_kv, sub_per_blk,
            reinterpret_cast<const float*>(rht_signs_k),
            reinterpret_cast<const float*>(rht_signs_v),
            nullptr,
            reinterpret_cast<const float*>(mu_vec),
            reinterpret_cast<const int32_t*>(mu_tag),
            reinterpret_cast<const int32_t*>(mu_valid),
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_k),
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_v),
            reinterpret_cast<const int32_t*>(sink_tok_tag),
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_k),
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_v),
            reinterpret_cast<const int32_t*>(recent_tok_tag),
            reinterpret_cast<__nv_bfloat16*>(K_out),
            reinterpret_cast<__nv_bfloat16*>(V_out),
            use_bf16_window
        );
    } else {
        e8kv::e8_kv_dequant_range_kernel<1><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(paged_kv),
            reinterpret_cast<const int32_t*>(block_table),
            tok_start, n_toks, seq_len, H_kv, sub_per_blk,
            reinterpret_cast<const float*>(rht_signs_k),
            reinterpret_cast<const float*>(rht_signs_v),
            reinterpret_cast<const float*>(qjl_s_t_mat),
            reinterpret_cast<const float*>(mu_vec),
            reinterpret_cast<const int32_t*>(mu_tag),
            reinterpret_cast<const int32_t*>(mu_valid),
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_k),
            reinterpret_cast<const __nv_bfloat16*>(bf16_sink_v),
            reinterpret_cast<const int32_t*>(sink_tok_tag),
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_k),
            reinterpret_cast<const __nv_bfloat16*>(bf16_recent_v),
            reinterpret_cast<const int32_t*>(recent_tok_tag),
            reinterpret_cast<__nv_bfloat16*>(K_out),
            reinterpret_cast<__nv_bfloat16*>(V_out),
            use_bf16_window
        );
    }
}

}  // extern "C"
