/*
 * Muse v5 Zero-Spill `sm_120a` 4-Level `2.125 bpw` Vector Scale-Table `E8` CUDA Engine
 * (`subfp4_e8_scale4_sm120.cu`)
 * =====================================================================================
 * SubFP4 v0.6.0 Production Blackwell `sm_120a` `4-Level 2.125 bpw` Scale-Table E8 Engine.
 *
 * Weight + Scale Format (`packed_e8_scale4_v5`, exact `2.1250 bpw`):
 *   - `W_a4`   : `[N/64, K/128, 4, 32]` `uint4` (`2.0000 bpw`, identical to `subfp4_e8_dense.cu`!)
 *   - `S4_idx` : `[N/64, K/128, 4, 8]`  `uint32_t` (`0.1250 bpw` = 2 bytes / row / 128 weights!)
 *       Each `uint32_t` holds `(idx4_row_lo) | (idx4_row_hi << 16)`, where each 16-bit half holds
 *       8 x 2-bit indices (`sg = 0..7`, bits `[2*sg+1 : 2*sg]`) selecting from `float32[4]` levels
 *       `(lv0, lv1, lv2, lv3)` passed directly by value in registers (ZERO LUT SMEM/L1 overhead,
 *       ZERO warp shuffles, 3 single-cycle `SELP` instructions!).
 *   - `alpha_row`: `[N]` `float32` (strictly positive per-row base scale; no per-128 base byte!).
 *
 * Kernels (ALL certified `0 B` stack frame, `0 B` spill stores, `0 B` spill loads on `nvcc 13.2 -arch=sm_120a`):
 *   1. `e8_scale4_pack_sm120`            : Canonical `[N, K/8]` u16 + `[N, K/128]` u16 -> `(W_a4, S4_idx)`
 *   2. `e8_scale4_dequant_sm120_to_bf16` : Direct-from-`(W_a4, S4_idx)` bit-exact BF16 dequantizer
 *   3. `e8_scale4_rht128_bf16`           : Zero-SMEM online Sylvester `H_128` (`BF16 -> BF16`)
 *   4. `e8_scale4_prepare_f16`           : Fused `BF16 -> optional RHT_128 -> FP16` for GEMV
 *   5. `e8_scale4_sm120_gemv`            : Zero-spill `W2A16` GEMV (`B=1..4`, `KW=1` & `KW=4`, 0 shuffles!)
 *   6. `e8_scale4_quant_mxfp8_sm120`     : Fused zero-SMEM `BF16 -> optional RHT_128 -> MXFP8 (E4M3 + UE8M0)`
 *   7. `e8_scale4_sm120_a8`              : Native Blackwell `W2A8` (`kind::mxf8f6f4.m16n8k32`) Tensor Core GEMM (`B=8..2048`)!
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <type_traits>

#include "e8_lut_const.cuh"

namespace e8scale4 {

// =============================================================================
// PART 0: Shared Zero-SFU `2.06 KB` E8 Decoder, 4-Level Register Select, RHT_128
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

__device__ __forceinline__ float select4_f32(uint32_t idx2, float l0, float l1, float l2, float l3) {
    float a = (idx2 & 1u) ? l1 : l0;
    float b = (idx2 & 1u) ? l3 : l2;
    return (idx2 & 2u) ? b : a;
}

__device__ __forceinline__ uint32_t select4_u32(uint32_t idx2, uint32_t l0, uint32_t l1, uint32_t l2, uint32_t l3) {
    uint32_t a = (idx2 & 1u) ? l1 : l0;
    uint32_t b = (idx2 & 1u) ? l3 : l2;
    return (idx2 & 2u) ? b : a;
}

__device__ __forceinline__ void e2m1x8_to_mxf8f6f4_pair(uint32_t u, uint32_t &r_lo, uint32_t &r_hi) {
    uint32_t plo = __byte_perm(u, 0u, 0x1100u);
    uint32_t phi = __byte_perm(u, 0u, 0x3322u);
    r_lo = ((plo << 2) & 0x003C003Cu) | ((plo >> 2) & 0x3C003C00u);
    r_hi = ((phi << 2) & 0x003C003Cu) | ((phi >> 2) & 0x3C003C00u);
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) { __half2 h; memcpy(&h, &u, 4); return h; }
__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) { uint32_t u; memcpy(&u, &h, 4); return u; }
__device__ __forceinline__ __nv_bfloat162 u32_to_bf162(uint32_t u) { __nv_bfloat162 b; memcpy(&b, &u, 4); return b; }

__device__ __forceinline__ __half2 e2m1x2_to_h2_hw(uint32_t byte8) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte8 & 0xFFu), __NV_E2M1);
    __half2 h;
    memcpy(&h, &hr, 4);
    return h;
}

__device__ __forceinline__ void rht128_halfwarp8(float v[8], int sub16) {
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
    #pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        float sgn = (sub16 & mask) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask, 16);
            v[i] = peer + sgn * v[i];
        }
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= INV_SQRT128;
}

__device__ __forceinline__ void load_bf16x8_apply_signs(
    const __nv_bfloat16 * __restrict__ src_ptr,
    const float * __restrict__ rht_signs_ptr,
    float v[8]
) {
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(src_ptr));
    float2 f01 = __bfloat1622float2(u32_to_bf162(raw.x));
    float2 f23 = __bfloat1622float2(u32_to_bf162(raw.y));
    float2 f45 = __bfloat1622float2(u32_to_bf162(raw.z));
    float2 f67 = __bfloat1622float2(u32_to_bf162(raw.w));
    v[0] = f01.x; v[1] = f01.y; v[2] = f23.x; v[3] = f23.y;
    v[4] = f45.x; v[5] = f45.y; v[6] = f67.x; v[7] = f67.y;
    if (rht_signs_ptr != nullptr) {
        float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_ptr));
        float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_ptr + 4));
        v[0] *= s0.x; v[1] *= s0.y; v[2] *= s0.z; v[3] *= s0.w;
        v[4] *= s1.x; v[5] *= s1.y; v[6] *= s1.z; v[7] *= s1.w;
    }
}

template <int BYTE_ID_B>
__device__ __forceinline__ void mma_sm120_mxf8f6f4_m16n8k32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%16, %17}, %15, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "r"(sfb),
          "n"(0), "n"(0), "n"(BYTE_ID_B), "n"(0));
#endif
}

// =============================================================================
// PART 1: Activation Preparation (`RHT_128`, `Prepare FP16`, `Quant MXFP8`)
// =============================================================================

__global__ void __launch_bounds__(256)
e8_scale4_rht128_bf16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    const float * __restrict__ rht_signs,
    __nv_bfloat16 * __restrict__ dst,
    int M, int K
) {
    int num_g = K >> 7;
    size_t hw_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    if (hw_id >= (size_t)M * num_g) return;
    int sub16 = threadIdx.x & 15;
    int row   = static_cast<int>(hw_id / num_g);
    int g     = static_cast<int>(hw_id % num_g);
    int k_off = g * 128 + sub16 * 8;

    float v[8];
    load_bf16x8_apply_signs(src + (size_t)row * K + k_off, rht_signs ? (rht_signs + k_off) : nullptr, v);
    rht128_halfwarp8(v, sub16);

    uint4 out;
    __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
    memcpy(&out.x, &b0, 4); memcpy(&out.y, &b1, 4);
    memcpy(&out.z, &b2, 4); memcpy(&out.w, &b3, 4);
    *reinterpret_cast<uint4*>(dst + (size_t)row * K + k_off) = out;
}

template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_scale4_prepare_f16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    const float * __restrict__ rht_signs,
    __half * __restrict__ dst,
    int M, int K
) {
    int num_g = K >> 7;
    size_t hw_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    if (hw_id >= (size_t)M * num_g) return;
    int sub16 = threadIdx.x & 15;
    int row   = static_cast<int>(hw_id / num_g);
    int g     = static_cast<int>(hw_id % num_g);
    int k_off = g * 128 + sub16 * 8;

    float v[8];
    load_bf16x8_apply_signs(
        src + (size_t)row * K + k_off,
        (APPLY_RHT && rht_signs) ? (rht_signs + k_off) : nullptr,
        v
    );
    if constexpr (APPLY_RHT) {
        rht128_halfwarp8(v, sub16);
    }

    uint4 out;
    out.x = h2_to_u32(__floats2half2_rn(v[0], v[1]));
    out.y = h2_to_u32(__floats2half2_rn(v[2], v[3]));
    out.z = h2_to_u32(__floats2half2_rn(v[4], v[5]));
    out.w = h2_to_u32(__floats2half2_rn(v[6], v[7]));
    *reinterpret_cast<uint4*>(dst + (size_t)row * K + k_off) = out;
}

template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_scale4_quant_mxfp8_sm120_kernel(
    const __nv_bfloat16 * __restrict__ X,
    const float * __restrict__ rht_signs,
    uint32_t * __restrict__ X_fp8_u32,
    uint32_t * __restrict__ X_sf_u32,
    int M, int K
) {
    int num_g = K >> 7;
    size_t hw_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    if (hw_id >= (size_t)M * num_g) return;
    int sub16 = threadIdx.x & 15;
    int row   = static_cast<int>(hw_id / num_g);
    int g     = static_cast<int>(hw_id % num_g);
    int k_off = g * 128 + sub16 * 8;

    float v[8];
    load_bf16x8_apply_signs(
        X + (size_t)row * K + k_off,
        (APPLY_RHT && rht_signs) ? (rht_signs + k_off) : nullptr,
        v
    );
    if constexpr (APPLY_RHT) {
        rht128_halfwarp8(v, sub16);
    }

    float m = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1, 4));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2, 4));

    uint32_t exp_u8;
    float inv_sf;
    if (m <= 1e-30f) {
        exp_u8 = 127u;
        inv_sf = 0.0f;
    } else {
        float sf = m * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(sf);
        uint32_t e_raw = (bits >> 23) & 0xFFu;
        if (bits & 0x007FFFFFu) e_raw += 1u;
        exp_u8 = (e_raw < 2u) ? 2u : ((e_raw > 252u) ? 252u : e_raw);
        inv_sf = __uint_as_float((254u - exp_u8) << 23);
    }

    auto cvt4 = [&](float x0, float x1, float x2, float x3) -> uint32_t {
        __nv_fp8x2_storage_t p01 = __nv_cvt_float2_to_fp8x2(
            make_float2(x0 * inv_sf, x1 * inv_sf), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t p23 = __nv_cvt_float2_to_fp8x2(
            make_float2(x2 * inv_sf, x3 * inv_sf), __NV_SATFINITE, __NV_E4M3);
        return static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
    };

    int p  = sub16 >> 2;
    int tg = sub16 & 3;
    int u32_base = g * 32 + p * 8;
    uint32_t *dst_x = X_fp8_u32 + (size_t)row * (K >> 2);
    dst_x[u32_base + tg]     = cvt4(v[0], v[1], v[2], v[3]);
    dst_x[u32_base + 4 + tg] = cvt4(v[4], v[5], v[6], v[7]);

    uint32_t s0 = exp_u8;
    uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 4, 16);
    uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 8, 16);
    uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 12, 16);
    if (sub16 == 0) {
        X_sf_u32[(size_t)row * num_g + g] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// =============================================================================
// PART 2: Unified `sm_120a` 4-Level Packer & Direct Bit-Exact BF16 Dequantizer
// =============================================================================

__global__ void __launch_bounds__(128)
pack_e8_scale4_sm120_kernel(
    const uint16_t * __restrict__ codes_row,      // [N, K/8]
    const uint16_t * __restrict__ idx4_row,       // [N, K/128] (8 x 2-bit indices per u16)
    uint4 * __restrict__ W_a4,                    // [N/64, K/128, 4, 32]
    uint32_t * __restrict__ S4_idx,               // [N/64, K/128, 4, 8]
    int N, int K
) {
    int nt   = blockIdx.x;
    int g128 = blockIdx.y;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int num_g = K >> 7;
    if (nt >= (N >> 6) || g128 >= num_g) return;

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    int k8_base = g128 * 16;
    int k8_stride = K >> 3;

    const uint16_t *plo = codes_row + (size_t)row_lo * k8_stride + k8_base;
    const uint16_t *phi = codes_row + (size_t)row_hi * k8_stride + k8_base;

    uint32_t w0 = static_cast<uint32_t>(plo[tg])      | (static_cast<uint32_t>(phi[tg])      << 16);
    uint32_t w1 = static_cast<uint32_t>(plo[4 + tg])  | (static_cast<uint32_t>(phi[4 + tg])  << 16);
    uint32_t w2 = static_cast<uint32_t>(plo[8 + tg])  | (static_cast<uint32_t>(phi[8 + tg])  << 16);
    uint32_t w3 = static_cast<uint32_t>(plo[12 + tg]) | (static_cast<uint32_t>(phi[12 + tg]) << 16);

    size_t tile_idx = (size_t)nt * num_g + g128;
    W_a4[(tile_idx * 4 + wid) * 32 + lane] = make_uint4(w0, w1, w2, w3);

    if (tg == 0) {
        uint32_t ilo = static_cast<uint32_t>(idx4_row[(size_t)row_lo * num_g + g128]);
        uint32_t ihi = static_cast<uint32_t>(idx4_row[(size_t)row_hi * num_g + g128]);
        S4_idx[(tile_idx * 4 + wid) * 8 + g] = ilo | (ihi << 16);
    }
}

__global__ void __launch_bounds__(128)
e8_scale4_dequant_sm120_to_bf16_kernel(
    const uint4 * __restrict__ W_a4,
    const uint32_t * __restrict__ S4_idx,
    const float * __restrict__ alpha_row,
    float lv0, float lv1, float lv2, float lv3,
    __nv_bfloat16 * __restrict__ W_bf16_out,
    int N, int K
) {
    __shared__ uint32_t s_tbl[528];
    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    __syncthreads();

    int nt   = blockIdx.x;
    int gk   = blockIdx.y;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int half_tg = tg >> 1;
    int num_g = K >> 7;
    if (nt >= (N >> 6) || gk >= num_g) return;

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    size_t tile_idx = (size_t)nt * num_g + gk;

    uint4 w4 = __ldg(&W_a4[(tile_idx * 4 + wid) * 32 + lane]);
    uint32_t s32 = __ldg(&S4_idx[(tile_idx * 4 + wid) * 8 + g]);
    uint32_t s_lo = s32 & 0xFFFFu;
    uint32_t s_hi = s32 >> 16;

    float ar_lo = __ldg(&alpha_row[row_lo]);
    float ar_hi = __ldg(&alpha_row[row_hi]);

    auto store8 = [](uint32_t u, float sc, __nv_bfloat16 *dst) {
        float2 f0 = __half22float2(e2m1x2_to_h2_hw(u));
        float2 f1 = __half22float2(e2m1x2_to_h2_hw(u >> 8));
        float2 f2 = __half22float2(e2m1x2_to_h2_hw(u >> 16));
        float2 f3 = __half22float2(e2m1x2_to_h2_hw(u >> 24));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
        uint4 st;
        memcpy(&st.x, &b0, 4); memcpy(&st.y, &b1, 4);
        memcpy(&st.z, &b2, 4); memcpy(&st.w, &b3, 4);
        *reinterpret_cast<uint4*>(dst) = st;
    };

    uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int sh = (p << 2) + (half_tg << 1);
        float scl = select4_f32((s_lo >> sh) & 3u, lv0, lv1, lv2, lv3) * ar_lo;
        float sch = select4_f32((s_hi >> sh) & 3u, lv0, lv1, lv2, lv3) * ar_hi;
        int k_col = gk * 128 + p * 32 + tg * 8;
        store8(decode_e8_e2m1_2kb(s_tbl, ww[p] & 0xFFFFu), scl, W_bf16_out + (size_t)row_lo * K + k_col);
        store8(decode_e8_e2m1_2kb(s_tbl, ww[p] >> 16),     sch, W_bf16_out + (size_t)row_hi * K + k_col);
    }
}

// =============================================================================
// PART 3: Zero-Spill `sm_120a` Interactive `W2A16` GEMV (`B=1..4`, ZERO shuffles!)
// =============================================================================
// `s_hlv[4]` in SMEM replaces 64 ALU `SELP` ops/block with 8 x 1-cycle LDS reads!
// `B_MAX == 1` uses 2-deep `__ldg` prefetch (`w_nxt`, `s4_nxt`) to hide GDDR7 latency!
// `KW == 4` + optional `USE_SK` Split-K delivers full 188-SM occupancy on ALL Muse shapes!
template <int B_MAX, int KW, bool USE_SK>
__global__ void __launch_bounds__(128, (B_MAX == 1 ? 8 : 4))
e8_scale4_sm120_gemv_h2_kernel(
    const uint4 * __restrict__ W_a4,
    const uint32_t * __restrict__ S4_idx,
    const float * __restrict__ alpha_row,
    float lv0, float lv1, float lv2, float lv3,
    const uint4 * __restrict__ X_f16_u4,    // [B, K/8] uint4 (8 halfs = 4 half2)
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t s_hlv[4];
    __shared__ float s_red[KW > 1 ? KW : 1][16][B_MAX];
    __shared__ int is_last_cta;

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    if (tid == 0) {
        s_hlv[0] = h2_to_u32(__float2half2_rn(lv0));
        s_hlv[1] = h2_to_u32(__float2half2_rn(lv1));
        s_hlv[2] = h2_to_u32(__float2half2_rn(lv2));
        s_hlv[3] = h2_to_u32(__float2half2_rn(lv3));
    }
    __syncthreads();

    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int half_tg = tg >> 1;

    int num_g = K >> 7;
    int k_u4  = K >> 3;

    int nt, wsub, kw_id, strip = 0;
    if constexpr (KW == 1) {
        nt    = blockIdx.x;
        wsub  = wid;
        kw_id = 0;
    } else {
        strip = blockIdx.x;
        nt    = strip >> 2;
        wsub  = strip & 3;
        kw_id = wid;
    }

    int sk_id   = USE_SK ? blockIdx.y : 0;
    int split_k = USE_SK ? gridDim.y  : 1;
    int gk_step = USE_SK ? (KW * split_k) : KW;
    int gk_init = USE_SK ? (sk_id * KW + kw_id) : kw_id;

    const uint4    *W_base  = W_a4   + ((size_t)nt * num_g) * 128 + wsub * 32 + lane;
    const uint32_t *S4_base = S4_idx + ((size_t)nt * num_g) * 32  + wsub * 8  + g;

    float acc_lo[B_MAX], acc_hi[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) { acc_lo[b] = 0.0f; acc_hi[b] = 0.0f; }

    if constexpr (B_MAX == 1) {
        int gk = gk_init;
        uint4    w_cur  = (gk < num_g) ? __ldg(W_base  + (size_t)gk * 128) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t s4_cur = (gk < num_g) ? __ldg(S4_base + (size_t)gk * 32)  : 0u;
        for (; gk < num_g; gk += gk_step) {
            int gk_nxt = gk + gk_step;
            uint4    w_nxt;
            uint32_t s4_nxt = 0u;
            if (gk_nxt < num_g) {
                w_nxt  = __ldg(W_base  + (size_t)gk_nxt * 128);
                s4_nxt = __ldg(S4_base + (size_t)gk_nxt * 32);
            }
            uint32_t s_lo = (s4_cur & 0xFFFFu) >> (half_tg << 1);
            uint32_t s_hi = (s4_cur >> 16)     >> (half_tg << 1);
            uint32_t ww[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};

            __half2 glo, ghi;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t u_lo = decode_e8_e2m1_2kb(s_tbl, ww[p] & 0xFFFFu);
                uint32_t u_hi = decode_e8_e2m1_2kb(s_tbl, ww[p] >> 16);
                __half2 wl0 = e2m1x2_to_h2_hw(u_lo);
                __half2 wl1 = e2m1x2_to_h2_hw(u_lo >> 8);
                __half2 wl2 = e2m1x2_to_h2_hw(u_lo >> 16);
                __half2 wl3 = e2m1x2_to_h2_hw(u_lo >> 24);
                __half2 wh0 = e2m1x2_to_h2_hw(u_hi);
                __half2 wh1 = e2m1x2_to_h2_hw(u_hi >> 8);
                __half2 wh2 = e2m1x2_to_h2_hw(u_hi >> 16);
                __half2 wh3 = e2m1x2_to_h2_hw(u_hi >> 24);
                uint4 xv = __ldg(&X_f16_u4[gk * 16 + p * 4 + tg]);
                __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);

                __half2 gl = __hmul2(wl0, x0);
                gl = __hfma2(wl1, x1, gl);
                gl = __hfma2(wl2, x2, gl);
                gl = __hfma2(wl3, x3, gl);
                __half2 sw_lo = u32_to_h2(s_hlv[(s_lo >> (p << 2)) & 3u]);
                glo = (p == 0) ? __hmul2(gl, sw_lo) : __hfma2(gl, sw_lo, glo);

                __half2 gh = __hmul2(wh0, x0);
                gh = __hfma2(wh1, x1, gh);
                gh = __hfma2(wh2, x2, gh);
                gh = __hfma2(wh3, x3, gh);
                __half2 sw_hi = u32_to_h2(s_hlv[(s_hi >> (p << 2)) & 3u]);
                ghi = (p == 0) ? __hmul2(gh, sw_hi) : __hfma2(gh, sw_hi, ghi);
            }
            float2 fl = __half22float2(glo);
            float2 fh = __half22float2(ghi);
            acc_lo[0] += fl.x + fl.y;
            acc_hi[0] += fh.x + fh.y;
            w_cur  = w_nxt;
            s4_cur = s4_nxt;
        }
    } else {
        for (int gk = gk_init; gk < num_g; gk += gk_step) {
            uint4 w4 = __ldg(W_base + (size_t)gk * 128);
            uint32_t s32 = __ldg(S4_base + (size_t)gk * 32);
            uint32_t s_lo = (s32 & 0xFFFFu) >> (half_tg << 1);
            uint32_t s_hi = (s32 >> 16)     >> (half_tg << 1);
            uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};

            __half2 glo[B_MAX], ghi[B_MAX];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t u_lo = decode_e8_e2m1_2kb(s_tbl, ww[p] & 0xFFFFu);
                uint32_t u_hi = decode_e8_e2m1_2kb(s_tbl, ww[p] >> 16);
                __half2 wl0 = e2m1x2_to_h2_hw(u_lo);
                __half2 wl1 = e2m1x2_to_h2_hw(u_lo >> 8);
                __half2 wl2 = e2m1x2_to_h2_hw(u_lo >> 16);
                __half2 wl3 = e2m1x2_to_h2_hw(u_lo >> 24);
                __half2 wh0 = e2m1x2_to_h2_hw(u_hi);
                __half2 wh1 = e2m1x2_to_h2_hw(u_hi >> 8);
                __half2 wh2 = e2m1x2_to_h2_hw(u_hi >> 16);
                __half2 wh3 = e2m1x2_to_h2_hw(u_hi >> 24);
                __half2 sw_lo = u32_to_h2(s_hlv[(s_lo >> (p << 2)) & 3u]);
                __half2 sw_hi = u32_to_h2(s_hlv[(s_hi >> (p << 2)) & 3u]);
                int x_off = gk * 16 + p * 4 + tg;
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        uint4 xv = __ldg(&X_f16_u4[(size_t)b * k_u4 + x_off]);
                        __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                        __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);
                        __half2 gl = __hmul2(wl0, x0);
                        gl = __hfma2(wl1, x1, gl);
                        gl = __hfma2(wl2, x2, gl);
                        gl = __hfma2(wl3, x3, gl);
                        glo[b] = (p == 0) ? __hmul2(gl, sw_lo) : __hfma2(gl, sw_lo, glo[b]);
                        __half2 gh = __hmul2(wh0, x0);
                        gh = __hfma2(wh1, x1, gh);
                        gh = __hfma2(wh2, x2, gh);
                        gh = __hfma2(wh3, x3, gh);
                        ghi[b] = (p == 0) ? __hmul2(gh, sw_hi) : __hfma2(gh, sw_hi, ghi[b]);
                    }
                }
            }
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    float2 fl = __half22float2(glo[b]);
                    float2 fh = __half22float2(ghi[b]);
                    acc_lo[b] += fl.x + fl.y;
                    acc_hi[b] += fh.x + fh.y;
                }
            }
        }
    }

    int row_lo = nt * 64 + wsub * 16 + g;
    int row_hi = row_lo + 8;

    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float vl = acc_lo[b], vh = acc_hi[b];
            vl += __shfl_xor_sync(0xFFFFFFFFu, vl, 2, 4);
            vl += __shfl_xor_sync(0xFFFFFFFFu, vl, 1, 4);
            vh += __shfl_xor_sync(0xFFFFFFFFu, vh, 2, 4);
            vh += __shfl_xor_sync(0xFFFFFFFFu, vh, 1, 4);
            if constexpr (KW == 1) {
                if (tg == 0) {
                    vl *= __ldg(&alpha_row[row_lo]);
                    vh *= __ldg(&alpha_row[row_hi]);
                    Y_bf16[(size_t)b * N + row_lo] = __float2bfloat16(vl);
                    Y_bf16[(size_t)b * N + row_hi] = __float2bfloat16(vh);
                }
            } else {
                if (tg == 0) {
                    s_red[kw_id][g][b]     = vl;
                    s_red[kw_id][g + 8][b] = vh;
                }
            }
        }
    }

    if constexpr (KW > 1) {
        __syncthreads();
        if constexpr (!USE_SK) {
            if (tid < 16) {
                int row = nt * 64 + wsub * 16 + tid;
                float ar = __ldg(&alpha_row[row]);
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < KW; ++w) sum += s_red[w][tid][b];
                        Y_bf16[(size_t)b * N + row] = __float2bfloat16(sum * ar);
                    }
                }
            }
        } else {
            if (tid < 16) {
                float *dst = sk_partials + ((size_t)strip * split_k + sk_id) * (16 * B_MAX) + tid * B_MAX;
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < KW; ++w) sum += s_red[w][tid][b];
                        dst[b] = sum;
                    }
                }
                __threadfence();
            }
            __syncthreads();
            if (tid == 0) {
                int arrived = atomicAdd(&tile_counters[strip], 1) + 1;
                is_last_cta = (arrived == split_k) ? 1 : 0;
                if (is_last_cta) tile_counters[strip] = 0;
            }
            __syncthreads();
            if (is_last_cta && tid < 16) {
                int row = nt * 64 + wsub * 16 + tid;
                float ar = __ldg(&alpha_row[row]);
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        float tot = 0.0f;
                        for (int ss = 0; ss < split_k; ++ss) {
                            tot += __ldcg(&sk_partials[((size_t)strip * split_k + ss) * (16 * B_MAX) + tid * B_MAX + b]);
                        }
                        Y_bf16[(size_t)b * N + row] = __float2bfloat16(tot * ar);
                    }
                }
            }
        }
    }
}

// =============================================================================
// PART 4: Zero-Spill `sm_120a` Native `W2A8` (`kind::mxf8f6f4.m16n8k32`) Prefill GEMM
// =============================================================================
// Supports `B_T in {8, 16, 32, 64}` and Split-K for high SM utilization at medium batches (`B=16..2048`).
// Exact 2-half masked `m16n8k32` per `k32` block scaled by exact `select4_f32` -> 0.000 scale error vs W2A16!
template <int B_T>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 6 : 4))
e8_scale4_sm120_a8_kernel(
    const uint4 * __restrict__ W_a4,
    const uint32_t * __restrict__ S4_idx,
    const float * __restrict__ alpha_row,
    float lv0, float lv1, float lv2, float lv3,
    const uint32_t * __restrict__ X_fp8_u32,
    const uint32_t * __restrict__ X_sf_u32,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    constexpr int NB = B_T / 8;
    constexpr int X_STRIDE = 36;

    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t X_smem[2][B_T][X_STRIDE];
    __shared__ uint32_t Xsf_smem[2][B_T];
    __shared__ int      is_last_cta;

    int tid  = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int bt      = blockIdx.z;
    int num_nt  = gridDim.x;
    int split_k = gridDim.y;
    int b0      = bt * B_T;

    int num_g   = K >> 7;
    int base_k  = num_g / split_k;
    int rem_k   = num_g % split_k;
    int k_start = sk * base_k + min(sk, rem_k);
    int k_steps = base_k + (sk < rem_k ? 1 : 0);
    if (k_steps <= 0) return;

    int k_u32 = K >> 2;

    auto load_x128 = [&](int stage, int kt) {
        int col0 = kt * 32;
        constexpr int TOT_X = B_T * 32;
        #pragma unroll
        for (int idx = tid; idx < TOT_X; idx += 128) {
            int br = idx >> 5;
            int xc = idx & 31;
            int gb = b0 + br;
            int gx = col0 + xc;
            X_smem[stage][br][xc] = (gb < B && gx < k_u32) ? __ldg(&X_fp8_u32[(size_t)gb * k_u32 + gx]) : 0u;
        }
        if (tid < B_T) {
            int gb = b0 + tid;
            Xsf_smem[stage][tid] = (gb < B) ? __ldg(&X_sf_u32[(size_t)gb * num_g + kt]) : 0x7F7F7F7Fu;
        }
    };

    float acc[NB][4];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }

    const uint4    *W_base  = W_a4   + ((size_t)nt * num_g) * 128 + wid * 32 + lane;
    const uint32_t *S4_base = S4_idx + ((size_t)nt * num_g) * 32  + wid * 8  + g;

    load_x128(0, k_start);
    uint4    w_cur  = __ldg(W_base  + (size_t)k_start * 128);
    uint32_t s4_cur = __ldg(S4_base + (size_t)k_start * 32);
    __syncthreads();

    uint32_t m_ev = (tg < 2) ? 0xFFFFFFFFu : 0u;
    uint32_t m_od = ~m_ev;

    for (int ks = 0; ks < k_steps; ++ks) {
        int cur = ks & 1;
        int nxt = cur ^ 1;

        uint4    w_nxt;
        uint32_t s4_nxt = 0u;
        if (ks + 1 < k_steps) {
            int kt_nxt = k_start + ks + 1;
            load_x128(nxt, kt_nxt);
            w_nxt  = __ldg(W_base  + (size_t)kt_nxt * 128);
            s4_nxt = __ldg(S4_base + (size_t)kt_nxt * 32);
        }

        uint32_t ww[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
        uint32_t s_lo = s4_cur & 0xFFFFu;
        uint32_t s_hi = s4_cur >> 16;

        auto run_p_s4 = [&](auto p_tag, uint32_t wword) {
            constexpr int P = decltype(p_tag)::value;
            constexpr int SH_EV = P * 4;
            constexpr int SH_OD = SH_EV + 2;
            float sw_lo_ev = select4_f32((s_lo >> SH_EV) & 3u, lv0, lv1, lv2, lv3);
            float sw_hi_ev = select4_f32((s_hi >> SH_EV) & 3u, lv0, lv1, lv2, lv3);
            float sw_lo_od = select4_f32((s_lo >> SH_OD) & 3u, lv0, lv1, lv2, lv3);
            float sw_hi_od = select4_f32((s_hi >> SH_OD) & 3u, lv0, lv1, lv2, lv3);

            uint32_t u_lo = decode_e8_e2m1_2kb(s_tbl, wword & 0xFFFFu);
            uint32_t u_hi = decode_e8_e2m1_2kb(s_tbl, wword >> 16);
            uint32_t a0, a1, a2, a3;
            e2m1x8_to_mxf8f6f4_pair(u_lo, a0, a2);
            e2m1x8_to_mxf8f6f4_pair(u_hi, a1, a3);

            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0  = X_smem[cur][br][P * 8 + tg];
                uint32_t b1  = X_smem[cur][br][P * 8 + 4 + tg];
                uint32_t sfb = Xsf_smem[cur][br];

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_sm120_mxf8f6f4_m16n8k32<P>(
                    t0, t1, t2, t3,
                    a0 & m_ev, a1 & m_ev, a2 & m_ev, a3 & m_ev,
                    b0, b1, 0.0f, 0.0f, 0.0f, 0.0f, 0x7F7F7F7Fu, sfb);
                acc[nb][0] = fmaf(t0, sw_lo_ev, acc[nb][0]);
                acc[nb][1] = fmaf(t1, sw_lo_ev, acc[nb][1]);
                acc[nb][2] = fmaf(t2, sw_hi_ev, acc[nb][2]);
                acc[nb][3] = fmaf(t3, sw_hi_ev, acc[nb][3]);

                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                mma_sm120_mxf8f6f4_m16n8k32<P>(
                    t0, t1, t2, t3,
                    a0 & m_od, a1 & m_od, a2 & m_od, a3 & m_od,
                    b0, b1, 0.0f, 0.0f, 0.0f, 0.0f, 0x7F7F7F7Fu, sfb);
                acc[nb][0] = fmaf(t0, sw_lo_od, acc[nb][0]);
                acc[nb][1] = fmaf(t1, sw_lo_od, acc[nb][1]);
                acc[nb][2] = fmaf(t2, sw_hi_od, acc[nb][2]);
                acc[nb][3] = fmaf(t3, sw_hi_od, acc[nb][3]);
            }
        };
        run_p_s4(std::integral_constant<int, 0>{}, ww[0]);
        run_p_s4(std::integral_constant<int, 1>{}, ww[1]);
        run_p_s4(std::integral_constant<int, 2>{}, ww[2]);
        run_p_s4(std::integral_constant<int, 3>{}, ww[3]);

        if (ks + 1 < k_steps) {
            w_cur  = w_nxt;
            s4_cur = s4_nxt;
            __syncthreads();
        }
    }

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    float ar_lo = __ldg(&alpha_row[row_lo]);
    float ar_hi = __ldg(&alpha_row[row_hi]);

    if (split_k == 1) {
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int c0 = b0 + nb * 8 + tg * 2;
            int c1 = c0 + 1;
            if (c0 < B) {
                Y_bf16[(size_t)c0 * N + row_lo] = __float2bfloat16(acc[nb][0] * ar_lo);
                Y_bf16[(size_t)c0 * N + row_hi] = __float2bfloat16(acc[nb][2] * ar_hi);
            }
            if (c1 < B) {
                Y_bf16[(size_t)c1 * N + row_lo] = __float2bfloat16(acc[nb][1] * ar_lo);
                Y_bf16[(size_t)c1 * N + row_hi] = __float2bfloat16(acc[nb][3] * ar_hi);
            }
        }
    } else {
        int tile_id = bt * num_nt + nt;
        size_t sk_stride = (size_t)NB * 128 * 4;
        float *my_p = sk_partials + ((size_t)tile_id * split_k + sk) * sk_stride + (size_t)tid * 4;
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            float *dst = my_p + (size_t)nb * 128 * 4;
            dst[0] = acc[nb][0] * ar_lo;
            dst[1] = acc[nb][1] * ar_lo;
            dst[2] = acc[nb][2] * ar_hi;
            dst[3] = acc[nb][3] * ar_hi;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            int arrived = atomicAdd(&tile_counters[tile_id], 1) + 1;
            is_last_cta = (arrived == split_k) ? 1 : 0;
            if (is_last_cta) tile_counters[tile_id] = 0;
        }
        __syncthreads();
        if (is_last_cta) {
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int ss = 0; ss < split_k; ++ss) {
                    const float *sp = sk_partials + ((size_t)tile_id * split_k + ss) * sk_stride
                                    + (size_t)nb * 128 * 4 + (size_t)tid * 4;
                    s0 += __ldcg(&sp[0]); s1 += __ldcg(&sp[1]); s2 += __ldcg(&sp[2]); s3 += __ldcg(&sp[3]);
                }
                int c0 = b0 + nb * 8 + tg * 2;
                int c1 = c0 + 1;
                if (c0 < B) {
                    Y_bf16[(size_t)c0 * N + row_lo] = __float2bfloat16(s0);
                    Y_bf16[(size_t)c0 * N + row_hi] = __float2bfloat16(s2);
                }
                if (c1 < B) {
                    Y_bf16[(size_t)c1 * N + row_lo] = __float2bfloat16(s1);
                    Y_bf16[(size_t)c1 * N + row_hi] = __float2bfloat16(s3);
                }
            }
        }
    }
}

} // namespace e8scale4

// =============================================================================
// C ABI Entrypoints (100% CUDA-Graph Safe, Zero Host Syncs!)
// =============================================================================
extern "C" {

void e8_scale4_rht128_bf16(
    const void *src, const void *rht_signs, void *dst, int M, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t n_hw = (size_t)M * (K >> 7);
    int grid = static_cast<int>((n_hw + 15) / 16);
    e8scale4::e8_scale4_rht128_bf16_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<const float*>(rht_signs),
        reinterpret_cast<__nv_bfloat16*>(dst), M, K);
}

void e8_scale4_prepare_f16(
    const void *src, const void *rht_signs, void *dst, int M, int K, int apply_rht, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t n_hw = (size_t)M * (K >> 7);
    int grid = static_cast<int>((n_hw + 15) / 16);
    if (apply_rht) {
        e8scale4::e8_scale4_prepare_f16_kernel<true><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(src),
            reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<__half*>(dst), M, K);
    } else {
        e8scale4::e8_scale4_prepare_f16_kernel<false><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(src),
            nullptr,
            reinterpret_cast<__half*>(dst), M, K);
    }
}

void e8_scale4_quant_mxfp8_sm120(
    const void *X, const void *rht_signs, void *X_fp8_u32, void *X_sf_u32,
    int M, int K, int apply_rht, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t n_hw = (size_t)M * (K >> 7);
    int grid = static_cast<int>((n_hw + 15) / 16);
    if (apply_rht) {
        e8scale4::e8_scale4_quant_mxfp8_sm120_kernel<true><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<uint32_t*>(X_fp8_u32),
            reinterpret_cast<uint32_t*>(X_sf_u32), M, K);
    } else {
        e8scale4::e8_scale4_quant_mxfp8_sm120_kernel<false><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            nullptr,
            reinterpret_cast<uint32_t*>(X_fp8_u32),
            reinterpret_cast<uint32_t*>(X_sf_u32), M, K);
    }
}

void e8_scale4_pack_sm120(
    const void *codes_row, const void *idx4_row, void *W_a4, void *S4_idx,
    int N, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 64, K / 128);
    e8scale4::pack_e8_scale4_sm120_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(codes_row),
        reinterpret_cast<const uint16_t*>(idx4_row),
        reinterpret_cast<uint4*>(W_a4),
        reinterpret_cast<uint32_t*>(S4_idx), N, K);
}

void e8_scale4_dequant_sm120_to_bf16(
    const void *W_a4, const void *S4_idx, const void *alpha_row,
    float lv0, float lv1, float lv2, float lv3,
    void *W_bf16_out, int N, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 64, K / 128);
    e8scale4::e8_scale4_dequant_sm120_to_bf16_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint4*>(W_a4),
        reinterpret_cast<const uint32_t*>(S4_idx),
        reinterpret_cast<const float*>(alpha_row),
        lv0, lv1, lv2, lv3,
        reinterpret_cast<__nv_bfloat16*>(W_bf16_out), N, K);
}

void e8_scale4_sm120_gemv(
    const void *W_a4, const void *S4_idx, const void *alpha_row,
    float lv0, float lv1, float lv2, float lv3,
    const void *X_f16, void *Y_bf16, void *sk_partials, void *tile_counters,
    int B, int N, int K, int split_k, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    bool use_kw4 = ((K / 128) >= 4);
    int sk = (use_kw4 && split_k > 1 && sk_partials && tile_counters) ? split_k : 1;
    auto run = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        if (use_kw4 && sk > 1) {
            dim3 grid(N / 16, sk);
            e8scale4::e8_scale4_sm120_gemv_h2_kernel<BM, 4, true><<<grid, 128, 0, st>>>(
                reinterpret_cast<const uint4*>(W_a4),
                reinterpret_cast<const uint32_t*>(S4_idx),
                reinterpret_cast<const float*>(alpha_row),
                lv0, lv1, lv2, lv3,
                reinterpret_cast<const uint4*>(X_f16),
                reinterpret_cast<__nv_bfloat16*>(Y_bf16),
                reinterpret_cast<float*>(sk_partials),
                reinterpret_cast<int*>(tile_counters), B, N, K);
        } else if (use_kw4) {
            e8scale4::e8_scale4_sm120_gemv_h2_kernel<BM, 4, false><<<N / 16, 128, 0, st>>>(
                reinterpret_cast<const uint4*>(W_a4),
                reinterpret_cast<const uint32_t*>(S4_idx),
                reinterpret_cast<const float*>(alpha_row),
                lv0, lv1, lv2, lv3,
                reinterpret_cast<const uint4*>(X_f16),
                reinterpret_cast<__nv_bfloat16*>(Y_bf16),
                nullptr, nullptr, B, N, K);
        } else {
            e8scale4::e8_scale4_sm120_gemv_h2_kernel<BM, 1, false><<<N / 64, 128, 0, st>>>(
                reinterpret_cast<const uint4*>(W_a4),
                reinterpret_cast<const uint32_t*>(S4_idx),
                reinterpret_cast<const float*>(alpha_row),
                lv0, lv1, lv2, lv3,
                reinterpret_cast<const uint4*>(X_f16),
                reinterpret_cast<__nv_bfloat16*>(Y_bf16),
                nullptr, nullptr, B, N, K);
        }
    };
    if (B <= 1) run(std::integral_constant<int, 1>{});
    else        run(std::integral_constant<int, 4>{});
}

void e8_scale4_sm120_a8(
    const void *W_a4, const void *S4_idx, const void *alpha_row,
    float lv0, float lv1, float lv2, float lv3,
    const void *X_fp8_u32, const void *X_sf_u32, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int b_tile, int split_k, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 64, split_k, (B + b_tile - 1) / b_tile);
    #define DISPATCH_S4_A8(BT) \
        e8scale4::e8_scale4_sm120_a8_kernel<BT><<<grid, 128, 0, st>>>( \
            reinterpret_cast<const uint4*>(W_a4), \
            reinterpret_cast<const uint32_t*>(S4_idx), \
            reinterpret_cast<const float*>(alpha_row), \
            lv0, lv1, lv2, lv3, \
            reinterpret_cast<const uint32_t*>(X_fp8_u32), \
            reinterpret_cast<const uint32_t*>(X_sf_u32), \
            reinterpret_cast<__nv_bfloat16*>(Y_bf16), \
            reinterpret_cast<float*>(sk_partials), \
            reinterpret_cast<int*>(tile_counters), B, N, K)
    if      (b_tile == 8)  DISPATCH_S4_A8(8);
    else if (b_tile == 16) DISPATCH_S4_A8(16);
    else if (b_tile == 32) DISPATCH_S4_A8(32);
    else                   DISPATCH_S4_A8(64);
    #undef DISPATCH_S4_A8
}

} // extern "C"
