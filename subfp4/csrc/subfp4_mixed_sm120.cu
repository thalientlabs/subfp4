/*
 * SubFP4 v0.7.0 Zero-Spill Blackwell `sm_120a` Mixed-Codec & Compact LM-Head CUDA Engine
 * (`subfp4_mixed_sm120.cu`)
 * ======================================================================================
 * Production `sm_120a` kernels (0 B stack frame, 0 B spill stores, 0 B spill loads) for:
 *
 *   PART 1 — Shared Activation Prep & Packers:
 *     - `subfp4_mixed_rht128_bf16`       : Zero-SMEM online Sylvester `H_128` (`BF16 -> BF16`)
 *     - `subfp4_mixed_prepare_f16`       : Fused `BF16 -> optional RHT_128 -> FP16`
 *     - `subfp4_mixed_quant_mxfp8`       : Fused `BF16 -> optional RHT_128 -> MXFP8 (E4M3 + UE8M0)`
 *     - `subfp4_mixed_pack_e8_scale4`    : Canonical `[N, K/8]` u16 + `[N, K/128]` u16 -> `(W_a4, S4_idx)`
 *     - `subfp4_mixed_pack_res8b`        : Canonical `[N, K/8]` u8 -> warp-coalesced `W8_res`
 *     - `subfp4_mixed_pack_trellis_l14`  : Canonical `[N/16, K/8, 8]` u32 -> warp-coalesced `W_tr`
 *
 *   PART 2 — `e8_table16` (16-bit E8 + 4-level scale + 16-byte learned E4M3 magnitude table):
 *     - `subfp4_e8_table16_dequant_bf16` : Direct BF16 dequantizer
 *     - `subfp4_e8_table16_gemv`         : W2A16 decode (`B = 1..16`, `KW=4`, Split-K)
 *     - `subfp4_e8_table16_a8`           : Native Blackwell W2A8 (`m16n8k32.e4m3.e4m3`) Tensor Core GEMM
 *
 *   PART 3 — `trellis_l14` (2-bit L=14 16x8 cyclic 1MAD E4M3 trellis):
 *     - `subfp4_trellis_l14_dequant_bf16`: Direct BF16 dequantizer
 *     - `subfp4_trellis_l14_prepare_f16` : Per-token power-of-2 dynamic scaling (`E4M3` range safe)
 *     - `subfp4_trellis_l14_gemv`        : W2A16 decode (`B = 1..16`, `KW=4`, Split-K)
 *     - `subfp4_trellis_l14_a8`          : Native Blackwell W2A8 (`m16n8k32.e4m3.e4m3`) Tensor Core GEMM
 *
 *   PART 4 — `e8_res24` (24-bit scaled residual E8: 16b + 8b with shared 4-level GS=16 * beta_row):
 *     - `subfp4_e8_res24_dequant_bf16`   : Direct BF16 dequantizer (`alpha * lv[idx4] * (q1 + beta * q2)`)
 *     - `subfp4_e8_res24_gemv`           : Fused single-kernel W2A16 decode (`B = 1..16`, `KW=4`, Split-K)
 *     - `subfp4_e8_res24_a8`             : Fused single-kernel W2A8 (`m16n8k32.e2m1.e4m3`) Tensor Core GEMM
 *
 *   PART 5 — `e8_hot_nvfp4_r64` Compact LM-Head (zero full-vocab BF16 staging):
 *     - `subfp4_e8_gs16_scattered_gemv`        : Cold `E8-16b GS=16` scattered warp-per-row GEMV
 *     - `subfp4_nvfp4_scattered_gemv`          : Hot `NVFP4 GS=16` scattered warp-per-row GEMV
 *     - `subfp4_e8_gs16_dequant_rows_bf16`     : Row-chunked cold E8-16b GS=16 dequant for large B
 *     - `subfp4_nvfp4_dequant_rows_bf16`       : Row-chunked hot NVFP4 GS=16 dequant for large B
 *     - `subfp4_scatter_cols_bf16`             : 2D column scatter for chunked prefill logits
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
#include "e8_8b_lut_const.cuh"

namespace subfp4_mixed {

// =============================================================================
// PART 0: Shared Low-Level Device Primitives
// =============================================================================

__device__ __forceinline__ uint32_t decode_e8_16b_2kb(const uint32_t * __restrict__ s_tbl, uint32_t code) {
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

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) { __half2 h; memcpy(&h, &u, 4); return h; }
__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) { uint32_t u; memcpy(&u, &h, 4); return u; }
__device__ __forceinline__ __nv_bfloat162 u32_to_bf162(uint32_t u) { __nv_bfloat162 b; memcpy(&b, &u, 4); return b; }

__device__ __forceinline__ __half2 e2m1x2_to_h2_hw(uint32_t byte8) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte8 & 0xFFu), __NV_E2M1);
    __half2 h;
    memcpy(&h, &hr, 4);
    return h;
}

__device__ __forceinline__ __half2 e4m3x2_to_h2_hw(uint32_t u16) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u16 & 0xFFFFu), __NV_E4M3);
    __half2 h;
    memcpy(&h, &hr, 4);
    return h;
}

__device__ __forceinline__ float ue4m3_byte_to_float(uint32_t b) {
    __nv_fp8_storage_t s = static_cast<__nv_fp8_storage_t>(b & 0x7Fu);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ void e2m1x8_to_mxf8f6f4_pair(uint32_t u, uint32_t &r_lo, uint32_t &r_hi) {
    uint32_t plo = __byte_perm(u, 0u, 0x1100u);
    uint32_t phi = __byte_perm(u, 0u, 0x3322u);
    r_lo = ((plo << 2) & 0x003C003Cu) | ((plo >> 2) & 0x3C003C00u);
    r_hi = ((phi << 2) & 0x003C003Cu) | ((phi >> 2) & 0x3C003C00u);
}

// Convert 4 E2M1 nibbles (magnitudes in {0..4}) -> 4 signed E4M3 bytes using packed table word.
__device__ __forceinline__ uint32_t e2m1x4_to_e4m3x4_lut(uint32_t u16, uint32_t t_shl8, uint32_t t_shr24) {
    uint32_t p    = __byte_perm(u16, 0u, 0x1100u);
    uint32_t sgn  = ((p << 4) & 0x00800080u) | (p & 0x80008000u);
    uint32_t mags = __byte_perm(t_shl8, t_shr24, u16 & 0x7777u);
    return mags | sgn;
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
__device__ __forceinline__ void mma_sm120_mxf8f6f4_e2m1_e4m3(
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

template <int BYTE_ID_B>
__device__ __forceinline__ void mma_sm120_mxf8f6f4_e4m3_e4m3(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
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
// PART 1: Activation Preparation & Warp-Coalesced Packers
// =============================================================================

__global__ void __launch_bounds__(256)
mixed_rht128_bf16_kernel(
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
mixed_prepare_f16_kernel(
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
mixed_quant_mxfp8_kernel(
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

__global__ void __launch_bounds__(128)
mixed_pack_e8_scale4_kernel(
    const uint16_t * __restrict__ codes_row,
    const uint16_t * __restrict__ idx4_row,
    uint4 * __restrict__ W_a4,
    uint32_t * __restrict__ S4_idx,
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
mixed_pack_res8b_kernel(
    const uint8_t * __restrict__ codes8_row,
    uint2 * __restrict__ W8_res,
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
    int k8_stride = K >> 3;
    int k8_base = g128 * 16;

    const uint8_t *plo = codes8_row + (size_t)row_lo * k8_stride + k8_base;
    const uint8_t *phi = codes8_row + (size_t)row_hi * k8_stride + k8_base;

    uint32_t r0 = static_cast<uint32_t>(plo[tg])       | (static_cast<uint32_t>(phi[tg])       << 8)
                | (static_cast<uint32_t>(plo[4 + tg])  << 16) | (static_cast<uint32_t>(phi[4 + tg])  << 24);
    uint32_t r1 = static_cast<uint32_t>(plo[8 + tg])   | (static_cast<uint32_t>(phi[8 + tg])   << 8)
                | (static_cast<uint32_t>(plo[12 + tg]) << 16) | (static_cast<uint32_t>(phi[12 + tg]) << 24);

    size_t tile_idx = (size_t)nt * num_g + g128;
    W8_res[(tile_idx * 4 + wid) * 32 + lane] = make_uint2(r0, r1);
}

__global__ void __launch_bounds__(128)
mixed_pack_trellis_l14_kernel(
    const uint32_t * __restrict__ src_tiles,
    uint4 * __restrict__ W_tr,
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

    int tile_row = nt * 4 + wid;
    int k8_stride = K >> 3;
    int k8_base = g128 * 16;

    auto rd = [&](int p) -> uint32_t {
        size_t idx = ((size_t)tile_row * k8_stride + (k8_base + p * 4 + tg)) * 8 + g;
        return src_tiles[idx];
    };

    size_t tile_idx = (size_t)nt * num_g + g128;
    W_tr[(tile_idx * 4 + wid) * 32 + lane] = make_uint4(rd(0), rd(1), rd(2), rd(3));
}

// =============================================================================
// PART 2: `e8_table16` (16-bit E8 + 4-Level + 16-Byte Learned E4M3 Table)
// =============================================================================

__global__ void __launch_bounds__(128)
e8_table16_dequant_bf16_kernel(
    const uint4 * __restrict__ W_a4,
    const uint32_t * __restrict__ S4_idx,
    const float * __restrict__ alpha_row,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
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

    auto store8 = [](uint32_t u, uint32_t t_pack, float ar, __nv_bfloat16 *dst) {
        uint32_t t_l = t_pack << 8;
        uint32_t t_h = t_pack >> 24;
        uint32_t e0 = e2m1x4_to_e4m3x4_lut(u & 0xFFFFu, t_l, t_h);
        uint32_t e1 = e2m1x4_to_e4m3x4_lut(u >> 16,     t_l, t_h);
        float2 f0 = __half22float2(e4m3x2_to_h2_hw(e0));
        float2 f1 = __half22float2(e4m3x2_to_h2_hw(e0 >> 16));
        float2 f2 = __half22float2(e4m3x2_to_h2_hw(e1));
        float2 f3 = __half22float2(e4m3x2_to_h2_hw(e1 >> 16));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * ar, f0.y * ar);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * ar, f1.y * ar);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * ar, f2.y * ar);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * ar, f3.y * ar);
        uint4 st;
        memcpy(&st.x, &b0, 4); memcpy(&st.y, &b1, 4);
        memcpy(&st.z, &b2, 4); memcpy(&st.w, &b3, 4);
        *reinterpret_cast<uint4*>(dst) = st;
    };

    uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int sh = (p << 2) + (half_tg << 1);
        uint32_t tl = select4_u32((s_lo >> sh) & 3u, t0, t1, t2, t3);
        uint32_t th = select4_u32((s_hi >> sh) & 3u, t0, t1, t2, t3);
        int k_col = gk * 128 + p * 32 + tg * 8;
        store8(decode_e8_16b_2kb(s_tbl, ww[p] & 0xFFFFu), tl, ar_lo, W_bf16_out + (size_t)row_lo * K + k_col);
        store8(decode_e8_16b_2kb(s_tbl, ww[p] >> 16),     th, ar_hi, W_bf16_out + (size_t)row_hi * K + k_col);
    }
}

template <int B_MAX, int KW, bool USE_SK>
__global__ void __launch_bounds__(128, (B_MAX == 1 ? 8 : 4))
e8_table16_gemv_kernel(
    const uint4 * __restrict__ W_a4,
    const uint32_t * __restrict__ S4_idx,
    const float * __restrict__ alpha_row,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    const uint4 * __restrict__ X_f16_u4,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K, int out_stride
) {
    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t s_tl[4];
    __shared__ uint32_t s_th[4];
    __shared__ float s_red[KW > 1 ? KW : 1][16][B_MAX];
    __shared__ int is_last_cta;

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    if (tid == 0) {
        s_tl[0] = t0 << 8;  s_tl[1] = t1 << 8;  s_tl[2] = t2 << 8;  s_tl[3] = t3 << 8;
        s_th[0] = t0 >> 24; s_th[1] = t1 >> 24; s_th[2] = t2 >> 24; s_th[3] = t3 >> 24;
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
        nt = blockIdx.x; wsub = wid; kw_id = 0;
    } else {
        strip = blockIdx.x; nt = strip >> 2; wsub = strip & 3; kw_id = wid;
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

            __half2 glo = __float2half2_rn(0.0f);
            __half2 ghi = __float2half2_rn(0.0f);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t ilo = (s_lo >> (p << 2)) & 3u;
                uint32_t ihi = (s_hi >> (p << 2)) & 3u;
                uint32_t u_lo = decode_e8_16b_2kb(s_tbl, ww[p] & 0xFFFFu);
                uint32_t u_hi = decode_e8_16b_2kb(s_tbl, ww[p] >> 16);

                uint32_t el0 = e2m1x4_to_e4m3x4_lut(u_lo & 0xFFFFu, s_tl[ilo], s_th[ilo]);
                uint32_t el1 = e2m1x4_to_e4m3x4_lut(u_lo >> 16,     s_tl[ilo], s_th[ilo]);
                uint32_t eh0 = e2m1x4_to_e4m3x4_lut(u_hi & 0xFFFFu, s_tl[ihi], s_th[ihi]);
                uint32_t eh1 = e2m1x4_to_e4m3x4_lut(u_hi >> 16,     s_tl[ihi], s_th[ihi]);

                uint4 xv = __ldg(&X_f16_u4[gk * 16 + p * 4 + tg]);
                __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);

                glo = __hfma2(e4m3x2_to_h2_hw(el0),       x0, glo);
                glo = __hfma2(e4m3x2_to_h2_hw(el0 >> 16), x1, glo);
                glo = __hfma2(e4m3x2_to_h2_hw(el1),       x2, glo);
                glo = __hfma2(e4m3x2_to_h2_hw(el1 >> 16), x3, glo);

                ghi = __hfma2(e4m3x2_to_h2_hw(eh0),       x0, ghi);
                ghi = __hfma2(e4m3x2_to_h2_hw(eh0 >> 16), x1, ghi);
                ghi = __hfma2(e4m3x2_to_h2_hw(eh1),       x2, ghi);
                ghi = __hfma2(e4m3x2_to_h2_hw(eh1 >> 16), x3, ghi);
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
            for (int b = 0; b < B_MAX; ++b) { glo[b] = __float2half2_rn(0.0f); ghi[b] = __float2half2_rn(0.0f); }

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t ilo = (s_lo >> (p << 2)) & 3u;
                uint32_t ihi = (s_hi >> (p << 2)) & 3u;
                uint32_t u_lo = decode_e8_16b_2kb(s_tbl, ww[p] & 0xFFFFu);
                uint32_t u_hi = decode_e8_16b_2kb(s_tbl, ww[p] >> 16);

                uint32_t el0 = e2m1x4_to_e4m3x4_lut(u_lo & 0xFFFFu, s_tl[ilo], s_th[ilo]);
                uint32_t el1 = e2m1x4_to_e4m3x4_lut(u_lo >> 16,     s_tl[ilo], s_th[ilo]);
                uint32_t eh0 = e2m1x4_to_e4m3x4_lut(u_hi & 0xFFFFu, s_tl[ihi], s_th[ihi]);
                uint32_t eh1 = e2m1x4_to_e4m3x4_lut(u_hi >> 16,     s_tl[ihi], s_th[ihi]);

                __half2 wl0 = e4m3x2_to_h2_hw(el0),       wl1 = e4m3x2_to_h2_hw(el0 >> 16);
                __half2 wl2 = e4m3x2_to_h2_hw(el1),       wl3 = e4m3x2_to_h2_hw(el1 >> 16);
                __half2 wh0 = e4m3x2_to_h2_hw(eh0),       wh1 = e4m3x2_to_h2_hw(eh0 >> 16);
                __half2 wh2 = e4m3x2_to_h2_hw(eh1),       wh3 = e4m3x2_to_h2_hw(eh1 >> 16);

                int x_off = gk * 16 + p * 4 + tg;
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        uint4 xv = __ldg(&X_f16_u4[(size_t)b * k_u4 + x_off]);
                        __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                        __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);
                        glo[b] = __hfma2(wl0, x0, glo[b]);
                        glo[b] = __hfma2(wl1, x1, glo[b]);
                        glo[b] = __hfma2(wl2, x2, glo[b]);
                        glo[b] = __hfma2(wl3, x3, glo[b]);
                        ghi[b] = __hfma2(wh0, x0, ghi[b]);
                        ghi[b] = __hfma2(wh1, x1, ghi[b]);
                        ghi[b] = __hfma2(wh2, x2, ghi[b]);
                        ghi[b] = __hfma2(wh3, x3, ghi[b]);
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
                    Y_bf16[(size_t)b * out_stride + row_lo] = __float2bfloat16(vl * __ldg(&alpha_row[row_lo]));
                    Y_bf16[(size_t)b * out_stride + row_hi] = __float2bfloat16(vh * __ldg(&alpha_row[row_hi]));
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
                        Y_bf16[(size_t)b * out_stride + row] = __float2bfloat16(sum * ar);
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
                        Y_bf16[(size_t)b * out_stride + row] = __float2bfloat16(tot * ar);
                    }
                }
            }
        }
    }
}

template <int B_T>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 6 : 4))
e8_table16_a8_kernel(
    const uint4 * __restrict__ W_a4,
    const uint32_t * __restrict__ S4_idx,
    const float * __restrict__ alpha_row,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    const uint32_t * __restrict__ X_fp8_u32,
    const uint32_t * __restrict__ X_sf_u32,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K, int out_stride
) {
    constexpr int NB = B_T / 8;
    constexpr int X_STRIDE = 36;

    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t s_tl[4];
    __shared__ uint32_t s_th[4];
    __shared__ uint32_t X_smem[2][B_T][X_STRIDE];
    __shared__ uint32_t Xsf_smem[2][B_T];
    __shared__ int      is_last_cta;

    int tid  = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    if (tid == 0) {
        s_tl[0] = t0 << 8;  s_tl[1] = t1 << 8;  s_tl[2] = t2 << 8;  s_tl[3] = t3 << 8;
        s_th[0] = t0 >> 24; s_th[1] = t1 >> 24; s_th[2] = t2 >> 24; s_th[3] = t3 >> 24;
    }

    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int half_tg = tg >> 1;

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
        uint32_t s_lo = (s4_cur & 0xFFFFu) >> (half_tg << 1);
        uint32_t s_hi = (s4_cur >> 16)     >> (half_tg << 1);

        auto run_p_e4m3 = [&](auto p_tag, uint32_t wword) {
            constexpr int P = decltype(p_tag)::value;
            uint32_t ilo = (s_lo >> (P << 2)) & 3u;
            uint32_t ihi = (s_hi >> (P << 2)) & 3u;
            uint32_t u_lo = decode_e8_16b_2kb(s_tbl, wword & 0xFFFFu);
            uint32_t u_hi = decode_e8_16b_2kb(s_tbl, wword >> 16);

            uint32_t a0 = e2m1x4_to_e4m3x4_lut(u_lo & 0xFFFFu, s_tl[ilo], s_th[ilo]);
            uint32_t a2 = e2m1x4_to_e4m3x4_lut(u_lo >> 16,     s_tl[ilo], s_th[ilo]);
            uint32_t a1 = e2m1x4_to_e4m3x4_lut(u_hi & 0xFFFFu, s_tl[ihi], s_th[ihi]);
            uint32_t a3 = e2m1x4_to_e4m3x4_lut(u_hi >> 16,     s_tl[ihi], s_th[ihi]);

            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0  = X_smem[cur][br][P * 8 + tg];
                uint32_t b1  = X_smem[cur][br][P * 8 + 4 + tg];
                uint32_t sfb = Xsf_smem[cur][br];
                mma_sm120_mxf8f6f4_e4m3_e4m3<P>(
                    acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                    0x7F7F7F7Fu, sfb);
            }
        };
        run_p_e4m3(std::integral_constant<int, 0>{}, ww[0]);
        run_p_e4m3(std::integral_constant<int, 1>{}, ww[1]);
        run_p_e4m3(std::integral_constant<int, 2>{}, ww[2]);
        run_p_e4m3(std::integral_constant<int, 3>{}, ww[3]);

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
                Y_bf16[(size_t)c0 * out_stride + row_lo] = __float2bfloat16(acc[nb][0] * ar_lo);
                Y_bf16[(size_t)c0 * out_stride + row_hi] = __float2bfloat16(acc[nb][2] * ar_hi);
            }
            if (c1 < B) {
                Y_bf16[(size_t)c1 * out_stride + row_lo] = __float2bfloat16(acc[nb][1] * ar_lo);
                Y_bf16[(size_t)c1 * out_stride + row_hi] = __float2bfloat16(acc[nb][3] * ar_hi);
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
                    Y_bf16[(size_t)c0 * out_stride + row_lo] = __float2bfloat16(s0);
                    Y_bf16[(size_t)c0 * out_stride + row_hi] = __float2bfloat16(s2);
                }
                if (c1 < B) {
                    Y_bf16[(size_t)c1 * out_stride + row_lo] = __float2bfloat16(s1);
                    Y_bf16[(size_t)c1 * out_stride + row_hi] = __float2bfloat16(s3);
                }
            }
        }
    }
}

// =============================================================================
// PART 3: `trellis_l14` (2-Bit L=14 16x8 Cyclic 1MAD E4M3 Trellis)
// =============================================================================

__device__ __forceinline__ int trellis_1mad_c(uint32_t win14) {
    uint32_t u = 34038481u * (win14 & 0x3FFFu) + 76625530u;
    uint32_t s;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s) : "r"(u), "r"(0x01010101u), "r"(0u));
    return static_cast<int>(s) - 510;
}

__device__ __forceinline__ uint32_t trellis_1mad_4x_e4m3(uint32_t w_cur, uint32_t w_nxt, int m_base) {
    int c0 = trellis_1mad_c(__funnelshift_r(w_cur, w_nxt, 2 * (m_base + 0)));
    int c1 = trellis_1mad_c(__funnelshift_r(w_cur, w_nxt, 2 * (m_base + 1)));
    int c2 = trellis_1mad_c(__funnelshift_r(w_cur, w_nxt, 2 * (m_base + 2)));
    int c3 = trellis_1mad_c(__funnelshift_r(w_cur, w_nxt, 2 * (m_base + 3)));
    __nv_fp8x2_storage_t p01 = __nv_cvt_float2_to_fp8x2(make_float2((float)c0, (float)c1), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t p23 = __nv_cvt_float2_to_fp8x2(make_float2((float)c2, (float)c3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
}

__global__ void __launch_bounds__(128)
trellis_l14_dequant_bf16_kernel(
    const uint4 * __restrict__ W_tr,
    const float * __restrict__ alpha_row,
    __nv_bfloat16 * __restrict__ W_bf16_out,
    int N, int K
) {
    int nt   = blockIdx.x;
    int gk   = blockIdx.y;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int num_g = K >> 7;
    if (nt >= (N >> 6) || gk >= num_g) return;

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    size_t tile_idx = (size_t)nt * num_g + gk;

    uint4 w4 = __ldg(&W_tr[(tile_idx * 4 + wid) * 32 + lane]);
    float ar_lo = __ldg(&alpha_row[row_lo]);
    float ar_hi = __ldg(&alpha_row[row_hi]);
    int nxt_lane = (((g + 1) & 7) << 2) | tg;

    auto store_e4x8 = [](uint32_t e0, uint32_t e1, float ar, __nv_bfloat16 *dst) {
        float2 f0 = __half22float2(e4m3x2_to_h2_hw(e0));
        float2 f1 = __half22float2(e4m3x2_to_h2_hw(e0 >> 16));
        float2 f2 = __half22float2(e4m3x2_to_h2_hw(e1));
        float2 f3 = __half22float2(e4m3x2_to_h2_hw(e1 >> 16));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * ar, f0.y * ar);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * ar, f1.y * ar);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * ar, f2.y * ar);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * ar, f3.y * ar);
        uint4 st;
        memcpy(&st.x, &b0, 4); memcpy(&st.y, &b1, 4);
        memcpy(&st.z, &b2, 4); memcpy(&st.w, &b3, 4);
        *reinterpret_cast<uint4*>(dst) = st;
    };

    uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t w_cur = ww[p];
        uint32_t w_nxt = __shfl_sync(0xFFFFFFFFu, w_cur, nxt_lane);
        uint32_t el0 = trellis_1mad_4x_e4m3(w_cur, w_nxt, 0);
        uint32_t el1 = trellis_1mad_4x_e4m3(w_cur, w_nxt, 4);
        uint32_t eh0 = trellis_1mad_4x_e4m3(w_cur, w_nxt, 8);
        uint32_t eh1 = trellis_1mad_4x_e4m3(w_cur, w_nxt, 12);
        int k_col = gk * 128 + p * 32 + tg * 8;
        store_e4x8(el0, el1, ar_lo, W_bf16_out + (size_t)row_lo * K + k_col);
        store_e4x8(eh0, eh1, ar_hi, W_bf16_out + (size_t)row_hi * K + k_col);
    }
}

// Per-token power-of-2 dynamic scaling for FP16 GEMV activation prep (eliminates FP16 overflow/underflow
// when multiplying against E4M3 trellis weights up to +-448).
__global__ void __launch_bounds__(256)
trellis_l14_prepare_f16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    __half * __restrict__ dst_f16,
    float * __restrict__ tok_scales,
    int B, int K
) {
    __shared__ float s_max[8];
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;

    const __nv_bfloat16 *row_src = src + (size_t)b * K;
    float mx = 0.0f;
    for (int k = tid * 8; k < K; k += 256 * 8) {
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(row_src + k));
        float2 f0 = __bfloat1622float2(u32_to_bf162(raw.x));
        float2 f1 = __bfloat1622float2(u32_to_bf162(raw.y));
        float2 f2 = __bfloat1622float2(u32_to_bf162(raw.z));
        float2 f3 = __bfloat1622float2(u32_to_bf162(raw.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    if ((tid & 31) == 0) s_max[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float gmx = s_max[0];
        for (int w = 1; w < 8; ++w) gmx = fmaxf(gmx, s_max[w]);
        float ts = 1.0f;
        if (gmx > 1e-30f) {
            float target = gmx * 0.5f;
            uint32_t bits = __float_as_uint(target);
            uint32_t e = (bits >> 23) & 0xFFu;
            if (bits & 0x007FFFFFu) e += 1u;
            if (e < 20u) e = 20u;
            if (e > 235u) e = 235u;
            ts = __uint_as_float(e << 23);
        }
        s_max[0] = ts;
        tok_scales[b] = ts;
    }
    __syncthreads();

    float inv_ts = 1.0f / s_max[0];
    __half *row_dst = dst_f16 + (size_t)b * K;
    for (int k = tid * 8; k < K; k += 256 * 8) {
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(row_src + k));
        float2 f0 = __bfloat1622float2(u32_to_bf162(raw.x));
        float2 f1 = __bfloat1622float2(u32_to_bf162(raw.y));
        float2 f2 = __bfloat1622float2(u32_to_bf162(raw.z));
        float2 f3 = __bfloat1622float2(u32_to_bf162(raw.w));
        uint4 out;
        out.x = h2_to_u32(__floats2half2_rn(f0.x * inv_ts, f0.y * inv_ts));
        out.y = h2_to_u32(__floats2half2_rn(f1.x * inv_ts, f1.y * inv_ts));
        out.z = h2_to_u32(__floats2half2_rn(f2.x * inv_ts, f2.y * inv_ts));
        out.w = h2_to_u32(__floats2half2_rn(f3.x * inv_ts, f3.y * inv_ts));
        *reinterpret_cast<uint4*>(row_dst + k) = out;
    }
}

template <int B_MAX, int KW, bool USE_SK>
__global__ void __launch_bounds__(128, (B_MAX == 1 ? 8 : 4))
trellis_l14_gemv_kernel(
    const uint4 * __restrict__ W_tr,
    const float * __restrict__ alpha_row,
    const uint4 * __restrict__ X_f16_u4,
    const float * __restrict__ tok_scales,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    __shared__ float s_red[KW > 1 ? KW : 1][16][B_MAX];
    __shared__ int is_last_cta;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int nxt_lane = (((g + 1) & 7) << 2) | tg;

    int num_g = K >> 7;
    int k_u4  = K >> 3;

    int nt, wsub, kw_id, strip = 0;
    if constexpr (KW == 1) {
        nt = blockIdx.x; wsub = wid; kw_id = 0;
    } else {
        strip = blockIdx.x; nt = strip >> 2; wsub = strip & 3; kw_id = wid;
    }

    int sk_id   = USE_SK ? blockIdx.y : 0;
    int split_k = USE_SK ? gridDim.y  : 1;
    int gk_step = USE_SK ? (KW * split_k) : KW;
    int gk_init = USE_SK ? (sk_id * KW + kw_id) : kw_id;

    const uint4 *W_base = W_tr + ((size_t)nt * num_g) * 128 + wsub * 32 + lane;

    float acc_lo[B_MAX], acc_hi[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) { acc_lo[b] = 0.0f; acc_hi[b] = 0.0f; }

    if constexpr (B_MAX == 1) {
        int gk = gk_init;
        uint4 w_cur = (gk < num_g) ? __ldg(W_base + (size_t)gk * 128) : make_uint4(0u, 0u, 0u, 0u);
        for (; gk < num_g; gk += gk_step) {
            int gk_nxt = gk + gk_step;
            uint4 w_nxt;
            if (gk_nxt < num_g) w_nxt = __ldg(W_base + (size_t)gk_nxt * 128);

            uint32_t ww[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
            __half2 glo = __float2half2_rn(0.0f);
            __half2 ghi = __float2half2_rn(0.0f);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t wc = ww[p];
                uint32_t wn = __shfl_sync(0xFFFFFFFFu, wc, nxt_lane);
                uint32_t el0 = trellis_1mad_4x_e4m3(wc, wn, 0);
                uint32_t el1 = trellis_1mad_4x_e4m3(wc, wn, 4);
                uint32_t eh0 = trellis_1mad_4x_e4m3(wc, wn, 8);
                uint32_t eh1 = trellis_1mad_4x_e4m3(wc, wn, 12);

                uint4 xv = __ldg(&X_f16_u4[gk * 16 + p * 4 + tg]);
                __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);

                glo = __hfma2(e4m3x2_to_h2_hw(el0),       x0, glo);
                glo = __hfma2(e4m3x2_to_h2_hw(el0 >> 16), x1, glo);
                glo = __hfma2(e4m3x2_to_h2_hw(el1),       x2, glo);
                glo = __hfma2(e4m3x2_to_h2_hw(el1 >> 16), x3, glo);

                ghi = __hfma2(e4m3x2_to_h2_hw(eh0),       x0, ghi);
                ghi = __hfma2(e4m3x2_to_h2_hw(eh0 >> 16), x1, ghi);
                ghi = __hfma2(e4m3x2_to_h2_hw(eh1),       x2, ghi);
                ghi = __hfma2(e4m3x2_to_h2_hw(eh1 >> 16), x3, ghi);
            }
            float2 fl = __half22float2(glo);
            float2 fh = __half22float2(ghi);
            acc_lo[0] += fl.x + fl.y;
            acc_hi[0] += fh.x + fh.y;
            w_cur = w_nxt;
        }
    } else {
        for (int gk = gk_init; gk < num_g; gk += gk_step) {
            uint4 w4 = __ldg(W_base + (size_t)gk * 128);
            uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
            __half2 glo[B_MAX], ghi[B_MAX];
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) { glo[b] = __float2half2_rn(0.0f); ghi[b] = __float2half2_rn(0.0f); }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t wc = ww[p];
                uint32_t wn = __shfl_sync(0xFFFFFFFFu, wc, nxt_lane);
                uint32_t el0 = trellis_1mad_4x_e4m3(wc, wn, 0);
                uint32_t el1 = trellis_1mad_4x_e4m3(wc, wn, 4);
                uint32_t eh0 = trellis_1mad_4x_e4m3(wc, wn, 8);
                uint32_t eh1 = trellis_1mad_4x_e4m3(wc, wn, 12);

                __half2 wl0 = e4m3x2_to_h2_hw(el0),       wl1 = e4m3x2_to_h2_hw(el0 >> 16);
                __half2 wl2 = e4m3x2_to_h2_hw(el1),       wl3 = e4m3x2_to_h2_hw(el1 >> 16);
                __half2 wh0 = e4m3x2_to_h2_hw(eh0),       wh1 = e4m3x2_to_h2_hw(eh0 >> 16);
                __half2 wh2 = e4m3x2_to_h2_hw(eh1),       wh3 = e4m3x2_to_h2_hw(eh1 >> 16);

                int x_off = gk * 16 + p * 4 + tg;
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        uint4 xv = __ldg(&X_f16_u4[(size_t)b * k_u4 + x_off]);
                        __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                        __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);
                        glo[b] = __hfma2(wl0, x0, glo[b]);
                        glo[b] = __hfma2(wl1, x1, glo[b]);
                        glo[b] = __hfma2(wl2, x2, glo[b]);
                        glo[b] = __hfma2(wl3, x3, glo[b]);
                        ghi[b] = __hfma2(wh0, x0, ghi[b]);
                        ghi[b] = __hfma2(wh1, x1, ghi[b]);
                        ghi[b] = __hfma2(wh2, x2, ghi[b]);
                        ghi[b] = __hfma2(wh3, x3, ghi[b]);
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
                    float ts = tok_scales ? __ldg(&tok_scales[b]) : 1.0f;
                    Y_bf16[(size_t)b * N + row_lo] = __float2bfloat16(vl * __ldg(&alpha_row[row_lo]) * ts);
                    Y_bf16[(size_t)b * N + row_hi] = __float2bfloat16(vh * __ldg(&alpha_row[row_hi]) * ts);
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
                        float ts = tok_scales ? __ldg(&tok_scales[b]) : 1.0f;
                        Y_bf16[(size_t)b * N + row] = __float2bfloat16(sum * ar * ts);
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
                        float ts = tok_scales ? __ldg(&tok_scales[b]) : 1.0f;
                        Y_bf16[(size_t)b * N + row] = __float2bfloat16(tot * ar * ts);
                    }
                }
            }
        }
    }
}

template <int B_T>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 6 : 4))
trellis_l14_a8_kernel(
    const uint4 * __restrict__ W_tr,
    const float * __restrict__ alpha_row,
    const uint32_t * __restrict__ X_fp8_u32,
    const uint32_t * __restrict__ X_sf_u32,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    constexpr int NB = B_T / 8;
    constexpr int X_STRIDE = 36;

    __shared__ uint32_t X_smem[2][B_T][X_STRIDE];
    __shared__ uint32_t Xsf_smem[2][B_T];
    __shared__ int      is_last_cta;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int nxt_lane = (((g + 1) & 7) << 2) | tg;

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

    const uint4 *W_base = W_tr + ((size_t)nt * num_g) * 128 + wid * 32 + lane;
    load_x128(0, k_start);
    uint4 w_cur = __ldg(W_base + (size_t)k_start * 128);
    __syncthreads();

    for (int ks = 0; ks < k_steps; ++ks) {
        int cur = ks & 1;
        int nxt = cur ^ 1;
        uint4 w_nxt;
        if (ks + 1 < k_steps) {
            int kt_nxt = k_start + ks + 1;
            load_x128(nxt, kt_nxt);
            w_nxt = __ldg(W_base + (size_t)kt_nxt * 128);
        }

        uint32_t ww[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
        auto run_p_tr = [&](auto p_tag, uint32_t wc) {
            constexpr int P = decltype(p_tag)::value;
            uint32_t wn = __shfl_sync(0xFFFFFFFFu, wc, nxt_lane);
            uint32_t a0 = trellis_1mad_4x_e4m3(wc, wn, 0);
            uint32_t a2 = trellis_1mad_4x_e4m3(wc, wn, 4);
            uint32_t a1 = trellis_1mad_4x_e4m3(wc, wn, 8);
            uint32_t a3 = trellis_1mad_4x_e4m3(wc, wn, 12);

            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0  = X_smem[cur][br][P * 8 + tg];
                uint32_t b1  = X_smem[cur][br][P * 8 + 4 + tg];
                uint32_t sfb = Xsf_smem[cur][br];
                mma_sm120_mxf8f6f4_e4m3_e4m3<P>(
                    acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                    0x7F7F7F7Fu, sfb);
            }
        };
        run_p_tr(std::integral_constant<int, 0>{}, ww[0]);
        run_p_tr(std::integral_constant<int, 1>{}, ww[1]);
        run_p_tr(std::integral_constant<int, 2>{}, ww[2]);
        run_p_tr(std::integral_constant<int, 3>{}, ww[3]);

        if (ks + 1 < k_steps) {
            w_cur = w_nxt;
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

// =============================================================================
// PART 4: `e8_res24` (24-Bit Scaled Residual E8: Shared 4-Level GS=16 * beta_row)
// Exact formula: W_rot[r, 16g+i] = alpha[r] * lv[idx4[r, g]] * (q1 + beta[r] * q2)
// =============================================================================

__global__ void __launch_bounds__(128)
e8_res24_dequant_bf16_kernel(
    const uint4 * __restrict__ W_a4,
    const uint32_t * __restrict__ S4_idx,
    const uint2 * __restrict__ W8_res,
    const float * __restrict__ alpha_row,
    const float * __restrict__ beta_row,
    float lv0, float lv1, float lv2, float lv3,
    __nv_bfloat16 * __restrict__ W_bf16_out,
    int N, int K
) {
    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t s_lut8[256];
    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    for (int i = tid; i < 256; i += 128) s_lut8[i] = E8_8B_LUT_CONST[i];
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

    uint4 w4   = __ldg(&W_a4[(tile_idx * 4 + wid) * 32 + lane]);
    uint32_t s32 = __ldg(&S4_idx[(tile_idx * 4 + wid) * 8 + g]);
    uint2 w8_2 = __ldg(&W8_res[(tile_idx * 4 + wid) * 32 + lane]);
    uint32_t s_lo = s32 & 0xFFFFu;
    uint32_t s_hi = s32 >> 16;

    float ar_lo = __ldg(&alpha_row[row_lo]);
    float ar_hi = __ldg(&alpha_row[row_hi]);
    float bt_lo = __ldg(&beta_row[row_lo]);
    float bt_hi = __ldg(&beta_row[row_hi]);

    auto store8_res = [](uint32_t u1, uint32_t u2, float sw, float bt, __nv_bfloat16 *dst) {
        float2 a0 = __half22float2(e2m1x2_to_h2_hw(u1));
        float2 a1 = __half22float2(e2m1x2_to_h2_hw(u1 >> 8));
        float2 a2 = __half22float2(e2m1x2_to_h2_hw(u1 >> 16));
        float2 a3 = __half22float2(e2m1x2_to_h2_hw(u1 >> 24));
        float2 r0 = __half22float2(e2m1x2_to_h2_hw(u2));
        float2 r1 = __half22float2(e2m1x2_to_h2_hw(u2 >> 8));
        float2 r2 = __half22float2(e2m1x2_to_h2_hw(u2 >> 16));
        float2 r3 = __half22float2(e2m1x2_to_h2_hw(u2 >> 24));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(sw * fmaf(bt, r0.x, a0.x), sw * fmaf(bt, r0.y, a0.y));
        __nv_bfloat162 b1 = __floats2bfloat162_rn(sw * fmaf(bt, r1.x, a1.x), sw * fmaf(bt, r1.y, a1.y));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(sw * fmaf(bt, r2.x, a2.x), sw * fmaf(bt, r2.y, a2.y));
        __nv_bfloat162 b3 = __floats2bfloat162_rn(sw * fmaf(bt, r3.x, a3.x), sw * fmaf(bt, r3.y, a3.y));
        uint4 st;
        memcpy(&st.x, &b0, 4); memcpy(&st.y, &b1, 4);
        memcpy(&st.z, &b2, 4); memcpy(&st.w, &b3, 4);
        *reinterpret_cast<uint4*>(dst) = st;
    };

    uint32_t ww[4]  = {w4.x, w4.y, w4.z, w4.w};
    uint32_t pb8[4] = {w8_2.x & 0xFFFFu, w8_2.x >> 16, w8_2.y & 0xFFFFu, w8_2.y >> 16};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int sh = (p << 2) + (half_tg << 1);
        float sw_lo = select4_f32((s_lo >> sh) & 3u, lv0, lv1, lv2, lv3) * ar_lo;
        float sw_hi = select4_f32((s_hi >> sh) & 3u, lv0, lv1, lv2, lv3) * ar_hi;
        uint32_t u1_lo = decode_e8_16b_2kb(s_tbl, ww[p] & 0xFFFFu);
        uint32_t u1_hi = decode_e8_16b_2kb(s_tbl, ww[p] >> 16);
        uint32_t u2_lo = s_lut8[pb8[p] & 0xFFu];
        uint32_t u2_hi = s_lut8[pb8[p] >> 8];
        int k_col = gk * 128 + p * 32 + tg * 8;
        store8_res(u1_lo, u2_lo, sw_lo, bt_lo, W_bf16_out + (size_t)row_lo * K + k_col);
        store8_res(u1_hi, u2_hi, sw_hi, bt_hi, W_bf16_out + (size_t)row_hi * K + k_col);
    }
}

template <int B_MAX, int KW, bool USE_SK>
__global__ void __launch_bounds__(128, (B_MAX == 1 ? 4 : 2))
e8_res24_gemv_kernel(
    const uint4 * __restrict__ W_a4,
    const uint32_t * __restrict__ S4_idx,
    const uint2 * __restrict__ W8_res,
    const float * __restrict__ alpha_row,
    const float * __restrict__ beta_row,
    float lv0, float lv1, float lv2, float lv3,
    const uint4 * __restrict__ X_f16_u4,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K, int out_stride
) {
    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t s_lut8[256];
    __shared__ uint32_t s_hlv[4];
    __shared__ float s_red[KW > 1 ? KW : 1][16][B_MAX];
    __shared__ int is_last_cta;

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    for (int i = tid; i < 256; i += 128) s_lut8[i] = E8_8B_LUT_CONST[i];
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
        nt = blockIdx.x; wsub = wid; kw_id = 0;
    } else {
        strip = blockIdx.x; nt = strip >> 2; wsub = strip & 3; kw_id = wid;
    }
    int sk_id   = USE_SK ? blockIdx.y : 0;
    int split_k = USE_SK ? gridDim.y  : 1;
    int gk_step = USE_SK ? (KW * split_k) : KW;
    int gk_init = USE_SK ? (sk_id * KW + kw_id) : kw_id;

    int row_lo = nt * 64 + wsub * 16 + g;
    int row_hi = row_lo + 8;
    float ar1_lo = __ldg(&alpha_row[row_lo]);
    float ar1_hi = __ldg(&alpha_row[row_hi]);
    float ar2_lo = ar1_lo * __ldg(&beta_row[row_lo]);
    float ar2_hi = ar1_hi * __ldg(&beta_row[row_hi]);

    const uint4    *W_base  = W_a4   + ((size_t)nt * num_g) * 128 + wsub * 32 + lane;
    const uint32_t *S4_base = S4_idx + ((size_t)nt * num_g) * 32  + wsub * 8  + g;
    const uint2    *W8_base = W8_res + ((size_t)nt * num_g) * 128 + wsub * 32 + lane;

    float acc_lo[B_MAX], acc_hi[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) { acc_lo[b] = 0.0f; acc_hi[b] = 0.0f; }

    for (int gk = gk_init; gk < num_g; gk += gk_step) {
        uint4    w4   = __ldg(W_base  + (size_t)gk * 128);
        uint32_t s32  = __ldg(S4_base + (size_t)gk * 32);
        uint2    w8_2 = __ldg(W8_base + (size_t)gk * 128);
        uint32_t s_lo = (s32 & 0xFFFFu) >> (half_tg << 1);
        uint32_t s_hi = (s32 >> 16)     >> (half_tg << 1);

        uint32_t ww[4]  = {w4.x, w4.y, w4.z, w4.w};
        uint32_t pb8[4] = {w8_2.x & 0xFFFFu, w8_2.x >> 16, w8_2.y & 0xFFFFu, w8_2.y >> 16};

        __half2 glo1[B_MAX], ghi1[B_MAX], glo2[B_MAX], ghi2[B_MAX];
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            glo1[b] = __float2half2_rn(0.0f); ghi1[b] = __float2half2_rn(0.0f);
            glo2[b] = __float2half2_rn(0.0f); ghi2[b] = __float2half2_rn(0.0f);
        }

        auto do_p = [&](auto p_tag) {
            constexpr int P = decltype(p_tag)::value;
            uint32_t u1_lo = decode_e8_16b_2kb(s_tbl, ww[P] & 0xFFFFu);
            uint32_t u1_hi = decode_e8_16b_2kb(s_tbl, ww[P] >> 16);
            uint32_t u2_lo = s_lut8[pb8[P] & 0xFFu];
            uint32_t u2_hi = s_lut8[pb8[P] >> 8];

            __half2 sw_lo = u32_to_h2(s_hlv[(s_lo >> (P << 2)) & 3u]);
            __half2 sw_hi = u32_to_h2(s_hlv[(s_hi >> (P << 2)) & 3u]);
            int x_off = gk * 16 + P * 4 + tg;

            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    uint4 xv = __ldg(&X_f16_u4[(size_t)b * k_u4 + x_off]);
                    __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                    __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);

                    __half2 gl = __hmul2(e2m1x2_to_h2_hw(u1_lo), x0);
                    gl = __hfma2(e2m1x2_to_h2_hw(u1_lo >> 8),  x1, gl);
                    gl = __hfma2(e2m1x2_to_h2_hw(u1_lo >> 16), x2, gl);
                    gl = __hfma2(e2m1x2_to_h2_hw(u1_lo >> 24), x3, gl);
                    glo1[b] = __hfma2(gl, sw_lo, glo1[b]);

                    __half2 gh = __hmul2(e2m1x2_to_h2_hw(u1_hi), x0);
                    gh = __hfma2(e2m1x2_to_h2_hw(u1_hi >> 8),  x1, gh);
                    gh = __hfma2(e2m1x2_to_h2_hw(u1_hi >> 16), x2, gh);
                    gh = __hfma2(e2m1x2_to_h2_hw(u1_hi >> 24), x3, gh);
                    ghi1[b] = __hfma2(gh, sw_hi, ghi1[b]);

                    __half2 rl = __hmul2(e2m1x2_to_h2_hw(u2_lo), x0);
                    rl = __hfma2(e2m1x2_to_h2_hw(u2_lo >> 8),  x1, rl);
                    rl = __hfma2(e2m1x2_to_h2_hw(u2_lo >> 16), x2, rl);
                    rl = __hfma2(e2m1x2_to_h2_hw(u2_lo >> 24), x3, rl);
                    glo2[b] = __hfma2(rl, sw_lo, glo2[b]);

                    __half2 rh = __hmul2(e2m1x2_to_h2_hw(u2_hi), x0);
                    rh = __hfma2(e2m1x2_to_h2_hw(u2_hi >> 8),  x1, rh);
                    rh = __hfma2(e2m1x2_to_h2_hw(u2_hi >> 16), x2, rh);
                    rh = __hfma2(e2m1x2_to_h2_hw(u2_hi >> 24), x3, rh);
                    ghi2[b] = __hfma2(rh, sw_hi, ghi2[b]);
                }
            }
        };
        do_p(std::integral_constant<int, 0>{});
        do_p(std::integral_constant<int, 1>{});
        do_p(std::integral_constant<int, 2>{});
        do_p(std::integral_constant<int, 3>{});

        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                float2 fl1 = __half22float2(glo1[b]), fh1 = __half22float2(ghi1[b]);
                float2 fl2 = __half22float2(glo2[b]), fh2 = __half22float2(ghi2[b]);
                acc_lo[b] = fmaf(fl1.x + fl1.y, ar1_lo, fmaf(fl2.x + fl2.y, ar2_lo, acc_lo[b]));
                acc_hi[b] = fmaf(fh1.x + fh1.y, ar1_hi, fmaf(fh2.x + fh2.y, ar2_hi, acc_hi[b]));
            }
        }
    }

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
                    Y_bf16[(size_t)b * out_stride + row_lo] = __float2bfloat16(vl);
                    Y_bf16[(size_t)b * out_stride + row_hi] = __float2bfloat16(vh);
                }
            } else {
                if (tg == 0) { s_red[kw_id][g][b] = vl; s_red[kw_id][g + 8][b] = vh; }
            }
        }
    }
    if constexpr (KW > 1) {
        __syncthreads();
        if constexpr (!USE_SK) {
            if (tid < 16) {
                int row = nt * 64 + wsub * 16 + tid;
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < KW; ++w) sum += s_red[w][tid][b];
                        Y_bf16[(size_t)b * out_stride + row] = __float2bfloat16(sum);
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
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        float tot = 0.0f;
                        for (int ss = 0; ss < split_k; ++ss) {
                            tot += __ldcg(&sk_partials[((size_t)strip * split_k + ss) * (16 * B_MAX) + tid * B_MAX + b]);
                        }
                        Y_bf16[(size_t)b * out_stride + row] = __float2bfloat16(tot);
                    }
                }
            }
        }
    }
}

template <int B_T>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 4 : 2))
e8_res24_a8_kernel(
    const uint4 * __restrict__ W_a4,
    const uint32_t * __restrict__ S4_idx,
    const uint2 * __restrict__ W8_res,
    const float * __restrict__ alpha_row,
    const float * __restrict__ beta_row,
    float lv0, float lv1, float lv2, float lv3,
    const uint32_t * __restrict__ X_fp8_u32,
    const uint32_t * __restrict__ X_sf_u32,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K, int out_stride
) {
    constexpr int NB = B_T / 8;
    constexpr int X_STRIDE = 36;
    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t s_lut8[256];
    __shared__ uint32_t X_smem[2][B_T][X_STRIDE];
    __shared__ uint32_t Xsf_smem[2][B_T];
    __shared__ int      is_last_cta;

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    for (int i = tid; i < 256; i += 128) s_lut8[i] = E8_8B_LUT_CONST[i];

    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int nt = blockIdx.x, sk = blockIdx.y, bt = blockIdx.z;
    int num_nt = gridDim.x, split_k = gridDim.y, b0 = bt * B_T;
    int num_g = K >> 7;
    int base_k = num_g / split_k, rem_k = num_g % split_k;
    int k_start = sk * base_k + min(sk, rem_k);
    int k_steps = base_k + (sk < rem_k ? 1 : 0);
    if (k_steps <= 0) return;
    int k_u32 = K >> 2;

    auto load_x128 = [&](int stage, int kt) {
        int col0 = kt * 32;
        constexpr int TOT_X = B_T * 32;
        #pragma unroll
        for (int idx = tid; idx < TOT_X; idx += 128) {
            int br = idx >> 5, xc = idx & 31;
            int gb = b0 + br, gx = col0 + xc;
            X_smem[stage][br][xc] = (gb < B && gx < k_u32) ? __ldg(&X_fp8_u32[(size_t)gb * k_u32 + gx]) : 0u;
        }
        if (tid < B_T) {
            int gb = b0 + tid;
            Xsf_smem[stage][tid] = (gb < B) ? __ldg(&X_sf_u32[(size_t)gb * num_g + kt]) : 0x7F7F7F7Fu;
        }
    };

    float acc[NB][4];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) { acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f; }

    int row_lo = nt * 64 + wid * 16 + g, row_hi = row_lo + 8;
    float ar1_lo = __ldg(&alpha_row[row_lo]), ar1_hi = __ldg(&alpha_row[row_hi]);
    float bt_lo  = __ldg(&beta_row[row_lo]),  bt_hi  = __ldg(&beta_row[row_hi]);

    const uint4    *W_base  = W_a4   + ((size_t)nt * num_g) * 128 + wid * 32 + lane;
    const uint32_t *S4_base = S4_idx + ((size_t)nt * num_g) * 32  + wid * 8  + g;
    const uint2    *W8_base = W8_res + ((size_t)nt * num_g) * 128 + wid * 32 + lane;

    load_x128(0, k_start);
    __syncthreads();

    uint32_t m_ev = (tg < 2) ? 0xFFFFFFFFu : 0u;
    uint32_t m_od = ~m_ev;

    for (int ks = 0; ks < k_steps; ++ks) {
        int cur = ks & 1, nxt = cur ^ 1;
        int kt = k_start + ks;
        if (ks + 1 < k_steps) load_x128(nxt, kt + 1);

        uint4    w4     = __ldg(W_base  + (size_t)kt * 128);
        uint32_t s4_cur = __ldg(S4_base + (size_t)kt * 32);
        uint2    w8_2   = __ldg(W8_base + (size_t)kt * 128);
        uint32_t s_lo = s4_cur & 0xFFFFu, s_hi = s4_cur >> 16;

        uint32_t ww[4]  = {w4.x, w4.y, w4.z, w4.w};
        uint32_t pb8[4] = {w8_2.x & 0xFFFFu, w8_2.x >> 16, w8_2.y & 0xFFFFu, w8_2.y >> 16};

        auto run_p_fused = [&](auto p_tag) {
            constexpr int P = decltype(p_tag)::value;
            constexpr int SH_EV = P * 4;
            constexpr int SH_OD = SH_EV + 2;
            float sw_lo_ev = select4_f32((s_lo >> SH_EV) & 3u, lv0, lv1, lv2, lv3) * ar1_lo;
            float sw_hi_ev = select4_f32((s_hi >> SH_EV) & 3u, lv0, lv1, lv2, lv3) * ar1_hi;
            float sw_lo_od = select4_f32((s_lo >> SH_OD) & 3u, lv0, lv1, lv2, lv3) * ar1_lo;
            float sw_hi_od = select4_f32((s_hi >> SH_OD) & 3u, lv0, lv1, lv2, lv3) * ar1_hi;

            uint32_t u1_lo = decode_e8_16b_2kb(s_tbl, ww[P] & 0xFFFFu);
            uint32_t u1_hi = decode_e8_16b_2kb(s_tbl, ww[P] >> 16);
            uint32_t a0, a1, a2, a3;
            e2m1x8_to_mxf8f6f4_pair(u1_lo, a0, a2);
            e2m1x8_to_mxf8f6f4_pair(u1_hi, a1, a3);

            uint32_t u2_lo = s_lut8[pb8[P] & 0xFFu];
            uint32_t u2_hi = s_lut8[pb8[P] >> 8];
            uint32_t r0, r1, r2, r3;
            e2m1x8_to_mxf8f6f4_pair(u2_lo, r0, r2);
            e2m1x8_to_mxf8f6f4_pair(u2_hi, r1, r3);

            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0  = X_smem[cur][br][P * 8 + tg];
                uint32_t b1  = X_smem[cur][br][P * 8 + 4 + tg];
                uint32_t sfb = Xsf_smem[cur][br];

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                mma_sm120_mxf8f6f4_e2m1_e4m3<P>(t0, t1, t2, t3, a0 & m_ev, a1 & m_ev, a2 & m_ev, a3 & m_ev, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f, 0x7F7F7F7Fu, sfb);
                acc[nb][0] = fmaf(t0, sw_lo_ev, acc[nb][0]);
                acc[nb][1] = fmaf(t1, sw_lo_ev, acc[nb][1]);
                acc[nb][2] = fmaf(t2, sw_hi_ev, acc[nb][2]);
                acc[nb][3] = fmaf(t3, sw_hi_ev, acc[nb][3]);

                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                mma_sm120_mxf8f6f4_e2m1_e4m3<P>(t0, t1, t2, t3, a0 & m_od, a1 & m_od, a2 & m_od, a3 & m_od, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f, 0x7F7F7F7Fu, sfb);
                acc[nb][0] = fmaf(t0, sw_lo_od, acc[nb][0]);
                acc[nb][1] = fmaf(t1, sw_lo_od, acc[nb][1]);
                acc[nb][2] = fmaf(t2, sw_hi_od, acc[nb][2]);
                acc[nb][3] = fmaf(t3, sw_hi_od, acc[nb][3]);

                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                mma_sm120_mxf8f6f4_e2m1_e4m3<P>(t0, t1, t2, t3, r0 & m_ev, r1 & m_ev, r2 & m_ev, r3 & m_ev, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f, 0x7F7F7F7Fu, sfb);
                acc[nb][0] = fmaf(t0, sw_lo_ev * bt_lo, acc[nb][0]);
                acc[nb][1] = fmaf(t1, sw_lo_ev * bt_lo, acc[nb][1]);
                acc[nb][2] = fmaf(t2, sw_hi_ev * bt_hi, acc[nb][2]);
                acc[nb][3] = fmaf(t3, sw_hi_ev * bt_hi, acc[nb][3]);

                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                mma_sm120_mxf8f6f4_e2m1_e4m3<P>(t0, t1, t2, t3, r0 & m_od, r1 & m_od, r2 & m_od, r3 & m_od, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f, 0x7F7F7F7Fu, sfb);
                acc[nb][0] = fmaf(t0, sw_lo_od * bt_lo, acc[nb][0]);
                acc[nb][1] = fmaf(t1, sw_lo_od * bt_lo, acc[nb][1]);
                acc[nb][2] = fmaf(t2, sw_hi_od * bt_hi, acc[nb][2]);
                acc[nb][3] = fmaf(t3, sw_hi_od * bt_hi, acc[nb][3]);
            }
        };
        run_p_fused(std::integral_constant<int, 0>{});
        run_p_fused(std::integral_constant<int, 1>{});
        run_p_fused(std::integral_constant<int, 2>{});
        run_p_fused(std::integral_constant<int, 3>{});

        if (ks + 1 < k_steps) __syncthreads();
    }

    if (split_k == 1) {
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int c0 = b0 + nb * 8 + tg * 2, c1 = c0 + 1;
            if (c0 < B) {
                Y_bf16[(size_t)c0 * out_stride + row_lo] = __float2bfloat16(acc[nb][0]);
                Y_bf16[(size_t)c0 * out_stride + row_hi] = __float2bfloat16(acc[nb][2]);
            }
            if (c1 < B) {
                Y_bf16[(size_t)c1 * out_stride + row_lo] = __float2bfloat16(acc[nb][1]);
                Y_bf16[(size_t)c1 * out_stride + row_hi] = __float2bfloat16(acc[nb][3]);
            }
        }
    } else {
        int tile_id = bt * num_nt + nt;
        size_t sk_stride = (size_t)NB * 128 * 4;
        float *my_p = sk_partials + ((size_t)tile_id * split_k + sk) * sk_stride + (size_t)tid * 4;
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            float *dst = my_p + (size_t)nb * 128 * 4;
            dst[0] = acc[nb][0]; dst[1] = acc[nb][1]; dst[2] = acc[nb][2]; dst[3] = acc[nb][3];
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
                    const float *sp = sk_partials + ((size_t)tile_id * split_k + ss) * sk_stride + (size_t)nb * 128 * 4 + (size_t)tid * 4;
                    s0 += __ldcg(&sp[0]); s1 += __ldcg(&sp[1]); s2 += __ldcg(&sp[2]); s3 += __ldcg(&sp[3]);
                }
                int c0 = b0 + nb * 8 + tg * 2, c1 = c0 + 1;
                if (c0 < B) {
                    Y_bf16[(size_t)c0 * out_stride + row_lo] = __float2bfloat16(s0);
                    Y_bf16[(size_t)c0 * out_stride + row_hi] = __float2bfloat16(s2);
                }
                if (c1 < B) {
                    Y_bf16[(size_t)c1 * out_stride + row_lo] = __float2bfloat16(s1);
                    Y_bf16[(size_t)c1 * out_stride + row_hi] = __float2bfloat16(s3);
                }
            }
        }
    }
}

// =============================================================================
// PART 5: `e8_hot_nvfp4_r64` Compact LM-Head (Zero Full-Vocab BF16 Staging)
// =============================================================================

template <int B_MAX>
__global__ void __launch_bounds__(128, 8)
e8_gs16_scattered_gemv_kernel(
    const uint32_t * __restrict__ cold_codes_u32, // [n_cold, K/16] (2 x u16 per GS=16 group)
    const uint8_t * __restrict__ cold_scales_ue,  // [n_cold, K/16]
    const float * __restrict__ cold_alpha,        // [n_cold]
    const int32_t * __restrict__ cold_row_ids,    // [n_cold] or nullptr
    const uint4 * __restrict__ X_rot_f16_u4,      // [B, K/8]
    __nv_bfloat16 * __restrict__ Y_bf16,          // [B, V]
    int B, int n_cold, int K, int V
) {
    __shared__ uint32_t s_tbl[528];
    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    __syncthreads();

    int wid  = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 4 + wid;
    if (r >= n_cold) return;

    int num_g16 = K >> 4;
    int k_u4    = K >> 3;
    const uint32_t *c_row = cold_codes_u32 + (size_t)r * num_g16;
    const uint8_t  *s_row = cold_scales_ue + (size_t)r * num_g16;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    for (int g = lane; g < num_g16; g += 32) {
        uint32_t cpair = __ldg(&c_row[g]);
        float sc = ue4m3_byte_to_float(__ldg(&s_row[g]));
        uint32_t u0 = decode_e8_16b_2kb(s_tbl, cpair & 0xFFFFu);
        uint32_t u1 = decode_e8_16b_2kb(s_tbl, cpair >> 16);

        __half2 w0 = e2m1x2_to_h2_hw(u0);
        __half2 w1 = e2m1x2_to_h2_hw(u0 >> 8);
        __half2 w2 = e2m1x2_to_h2_hw(u0 >> 16);
        __half2 w3 = e2m1x2_to_h2_hw(u0 >> 24);
        __half2 w4 = e2m1x2_to_h2_hw(u1);
        __half2 w5 = e2m1x2_to_h2_hw(u1 >> 8);
        __half2 w6 = e2m1x2_to_h2_hw(u1 >> 16);
        __half2 w7 = e2m1x2_to_h2_hw(u1 >> 24);

        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                uint4 xv0 = __ldg(&X_rot_f16_u4[(size_t)b * k_u4 + 2 * g]);
                uint4 xv1 = __ldg(&X_rot_f16_u4[(size_t)b * k_u4 + 2 * g + 1]);
                __half2 ha = __hmul2(w0, u32_to_h2(xv0.x));
                ha = __hfma2(w1, u32_to_h2(xv0.y), ha);
                ha = __hfma2(w2, u32_to_h2(xv0.z), ha);
                ha = __hfma2(w3, u32_to_h2(xv0.w), ha);
                ha = __hfma2(w4, u32_to_h2(xv1.x), ha);
                ha = __hfma2(w5, u32_to_h2(xv1.y), ha);
                ha = __hfma2(w6, u32_to_h2(xv1.z), ha);
                ha = __hfma2(w7, u32_to_h2(xv1.w), ha);
                float2 f2 = __half22float2(ha);
                acc[b] = fmaf(f2.x + f2.y, sc, acc[b]);
            }
        }
    }

    float al = __ldg(&cold_alpha[r]);
    int dst_row = (cold_row_ids != nullptr) ? __ldg(&cold_row_ids[r]) : r;
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float v = acc[b];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) {
                Y_bf16[(size_t)b * V + dst_row] = __float2bfloat16(v * al);
            }
        }
    }
}

template <int B_MAX>
__global__ void __launch_bounds__(128, 8)
nvfp4_scattered_gemv_kernel(
    const uint2 * __restrict__ hot_q_u2,          // [n_hot, K/16] (8 B = 16 nibbles per GS=16 group)
    const uint8_t * __restrict__ hot_scales_ue,   // [n_hot, K/16]
    const float * __restrict__ hot_alpha,         // [n_hot]
    const int32_t * __restrict__ hot_row_ids,     // [n_hot] or nullptr
    const uint4 * __restrict__ X_f16_u4,          // [B, K/8]
    __nv_bfloat16 * __restrict__ Y_bf16,          // [B, V]
    int B, int n_hot, int K, int V
) {
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int r = blockIdx.x * 4 + wid;
    if (r >= n_hot) return;

    int num_g16 = K >> 4;
    int k_u4    = K >> 3;
    const uint2   *q_row = hot_q_u2 + (size_t)r * num_g16;
    const uint8_t *s_row = hot_scales_ue + (size_t)r * num_g16;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    for (int g = lane; g < num_g16; g += 32) {
        uint2 qp = __ldg(&q_row[g]);
        float sc = ue4m3_byte_to_float(__ldg(&s_row[g]));

        __half2 w0 = e2m1x2_to_h2_hw(qp.x);
        __half2 w1 = e2m1x2_to_h2_hw(qp.x >> 8);
        __half2 w2 = e2m1x2_to_h2_hw(qp.x >> 16);
        __half2 w3 = e2m1x2_to_h2_hw(qp.x >> 24);
        __half2 w4 = e2m1x2_to_h2_hw(qp.y);
        __half2 w5 = e2m1x2_to_h2_hw(qp.y >> 8);
        __half2 w6 = e2m1x2_to_h2_hw(qp.y >> 16);
        __half2 w7 = e2m1x2_to_h2_hw(qp.y >> 24);

        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                uint4 xv0 = __ldg(&X_f16_u4[(size_t)b * k_u4 + 2 * g]);
                uint4 xv1 = __ldg(&X_f16_u4[(size_t)b * k_u4 + 2 * g + 1]);
                __half2 ha = __hmul2(w0, u32_to_h2(xv0.x));
                ha = __hfma2(w1, u32_to_h2(xv0.y), ha);
                ha = __hfma2(w2, u32_to_h2(xv0.z), ha);
                ha = __hfma2(w3, u32_to_h2(xv0.w), ha);
                ha = __hfma2(w4, u32_to_h2(xv1.x), ha);
                ha = __hfma2(w5, u32_to_h2(xv1.y), ha);
                ha = __hfma2(w6, u32_to_h2(xv1.z), ha);
                ha = __hfma2(w7, u32_to_h2(xv1.w), ha);
                float2 f2 = __half22float2(ha);
                acc[b] = fmaf(f2.x + f2.y, sc, acc[b]);
            }
        }
    }

    float al = __ldg(&hot_alpha[r]);
    int dst_row = (hot_row_ids != nullptr) ? __ldg(&hot_row_ids[r]) : r;
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float v = acc[b];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) {
                Y_bf16[(size_t)b * V + dst_row] = __float2bfloat16(v * al);
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8)
e8_gs16_dequant_rows_bf16_kernel(
    const uint32_t * __restrict__ cold_codes_u32,
    const uint8_t * __restrict__ cold_scales_ue,
    const float * __restrict__ cold_alpha,
    __nv_bfloat16 * __restrict__ W_out,
    int row_start, int n_rows, int K
) {
    __shared__ uint32_t s_tbl[528];
    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    __syncthreads();

    int wid  = tid >> 5;
    int lane = tid & 31;
    int lr = blockIdx.x * 4 + wid;
    if (lr >= n_rows) return;
    int r = row_start + lr;

    int num_g16 = K >> 4;
    const uint32_t *c_row = cold_codes_u32 + (size_t)r * num_g16;
    const uint8_t  *s_row = cold_scales_ue + (size_t)r * num_g16;
    __nv_bfloat16  *d_row = W_out + (size_t)lr * K;
    float al = __ldg(&cold_alpha[r]);

    auto store8 = [](uint32_t u, float scale, __nv_bfloat16 *dst) {
        float2 f0 = __half22float2(e2m1x2_to_h2_hw(u));
        float2 f1 = __half22float2(e2m1x2_to_h2_hw(u >> 8));
        float2 f2 = __half22float2(e2m1x2_to_h2_hw(u >> 16));
        float2 f3 = __half22float2(e2m1x2_to_h2_hw(u >> 24));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * scale, f0.y * scale);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * scale, f1.y * scale);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * scale, f2.y * scale);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * scale, f3.y * scale);
        uint4 st;
        memcpy(&st.x, &b0, 4); memcpy(&st.y, &b1, 4);
        memcpy(&st.z, &b2, 4); memcpy(&st.w, &b3, 4);
        *reinterpret_cast<uint4*>(dst) = st;
    };

    for (int g = lane; g < num_g16; g += 32) {
        uint32_t cpair = __ldg(&c_row[g]);
        float sc = ue4m3_byte_to_float(__ldg(&s_row[g])) * al;
        uint32_t u0 = decode_e8_16b_2kb(s_tbl, cpair & 0xFFFFu);
        uint32_t u1 = decode_e8_16b_2kb(s_tbl, cpair >> 16);
        store8(u0, sc, d_row + g * 16);
        store8(u1, sc, d_row + g * 16 + 8);
    }
}

__global__ void __launch_bounds__(128, 8)
nvfp4_dequant_rows_bf16_kernel(
    const uint2 * __restrict__ hot_q_u2,
    const uint8_t * __restrict__ hot_scales_ue,
    const float * __restrict__ hot_alpha,
    __nv_bfloat16 * __restrict__ W_out,
    int row_start, int n_rows, int K
) {
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int lr = blockIdx.x * 4 + wid;
    if (lr >= n_rows) return;
    int r = row_start + lr;

    int num_g16 = K >> 4;
    const uint2   *q_row = hot_q_u2 + (size_t)r * num_g16;
    const uint8_t *s_row = hot_scales_ue + (size_t)r * num_g16;
    __nv_bfloat16 *d_row = W_out + (size_t)lr * K;
    float al = __ldg(&hot_alpha[r]);

    auto store8 = [](uint32_t u, float scale, __nv_bfloat16 *dst) {
        float2 f0 = __half22float2(e2m1x2_to_h2_hw(u));
        float2 f1 = __half22float2(e2m1x2_to_h2_hw(u >> 8));
        float2 f2 = __half22float2(e2m1x2_to_h2_hw(u >> 16));
        float2 f3 = __half22float2(e2m1x2_to_h2_hw(u >> 24));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * scale, f0.y * scale);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * scale, f1.y * scale);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * scale, f2.y * scale);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * scale, f3.y * scale);
        uint4 st;
        memcpy(&st.x, &b0, 4); memcpy(&st.y, &b1, 4);
        memcpy(&st.z, &b2, 4); memcpy(&st.w, &b3, 4);
        *reinterpret_cast<uint4*>(dst) = st;
    };

    for (int g = lane; g < num_g16; g += 32) {
        uint2 qp = __ldg(&q_row[g]);
        float sc = ue4m3_byte_to_float(__ldg(&s_row[g])) * al;
        store8(qp.x, sc, d_row + g * 16);
        store8(qp.y, sc, d_row + g * 16 + 8);
    }
}

__global__ void __launch_bounds__(256)
scatter_cols_bf16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    const int32_t * __restrict__ col_ids,
    __nv_bfloat16 * __restrict__ dst,
    int B, int n_cols, int V
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= n_cols || b >= B) return;
    int dst_c = __ldg(&col_ids[c]);
    dst[(size_t)b * V + dst_c] = src[(size_t)b * n_cols + c];
}

} // namespace subfp4_mixed

// =============================================================================
// C ABI Entrypoints
// =============================================================================
extern "C" {

void subfp4_mixed_rht128_bf16(const void *src, const void *rht_signs, void *dst, int M, int K, void *stream_p) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t n_hw = (size_t)M * (K >> 7);
    int grid = static_cast<int>((n_hw + 15) / 16);
    subfp4_mixed::mixed_rht128_bf16_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<const float*>(rht_signs),
        reinterpret_cast<__nv_bfloat16*>(dst), M, K);
}

void subfp4_mixed_prepare_f16(const void *src, const void *rht_signs, void *dst, int M, int K, int apply_rht, void *stream_p) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t n_hw = (size_t)M * (K >> 7);
    int grid = static_cast<int>((n_hw + 15) / 16);
    if (apply_rht) {
        subfp4_mixed::mixed_prepare_f16_kernel<true><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(src),
            reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<__half*>(dst), M, K);
    } else {
        subfp4_mixed::mixed_prepare_f16_kernel<false><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(src),
            nullptr,
            reinterpret_cast<__half*>(dst), M, K);
    }
}

void subfp4_mixed_quant_mxfp8(const void *X, const void *rht_signs, void *X_fp8, void *X_sf, int M, int K, int apply_rht, void *stream_p) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t n_hw = (size_t)M * (K >> 7);
    int grid = static_cast<int>((n_hw + 15) / 16);
    if (apply_rht) {
        subfp4_mixed::mixed_quant_mxfp8_kernel<true><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<uint32_t*>(X_fp8),
            reinterpret_cast<uint32_t*>(X_sf), M, K);
    } else {
        subfp4_mixed::mixed_quant_mxfp8_kernel<false><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            nullptr,
            reinterpret_cast<uint32_t*>(X_fp8),
            reinterpret_cast<uint32_t*>(X_sf), M, K);
    }
}

void subfp4_mixed_pack_e8_scale4(const void *codes_row, const void *idx4_row, void *W_a4, void *S4_idx, int N, int K, void *stream_p) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N >> 6, K >> 7);
    subfp4_mixed::mixed_pack_e8_scale4_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(codes_row),
        reinterpret_cast<const uint16_t*>(idx4_row),
        reinterpret_cast<uint4*>(W_a4),
        reinterpret_cast<uint32_t*>(S4_idx), N, K);
}

void subfp4_mixed_pack_res8b(const void *codes8_row, void *W8_res, int N, int K, void *stream_p) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N >> 6, K >> 7);
    subfp4_mixed::mixed_pack_res8b_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint8_t*>(codes8_row),
        reinterpret_cast<uint2*>(W8_res), N, K);
}

void subfp4_mixed_pack_trellis_l14(const void *src_tiles, void *W_tr, int N, int K, void *stream_p) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N >> 6, K >> 7);
    subfp4_mixed::mixed_pack_trellis_l14_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint32_t*>(src_tiles),
        reinterpret_cast<uint4*>(W_tr), N, K);
}

void subfp4_e8_table16_dequant_bf16(
    const void *W_a4, const void *S4_idx, const void *alpha_row,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    void *W_bf16_out, int N, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N >> 6, K >> 7);
    subfp4_mixed::e8_table16_dequant_bf16_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint4*>(W_a4),
        reinterpret_cast<const uint32_t*>(S4_idx),
        reinterpret_cast<const float*>(alpha_row),
        t0, t1, t2, t3,
        reinterpret_cast<__nv_bfloat16*>(W_bf16_out), N, K);
}

void subfp4_e8_table16_gemv(
    const void *W_a4, const void *S4_idx, const void *alpha_row,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    const void *X_f16, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int split_k, int out_stride, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int strips = N >> 4;
    int sk = (split_k < 1) ? 1 : split_k;
    dim3 grid(strips, sk);
    int k_u4 = K >> 3;
    int ostride = (out_stride > 0) ? out_stride : N;

    for (int b0 = 0; b0 < B; b0 += 4) {
        int bc = (B - b0 > 4) ? 4 : (B - b0);
        const uint4 *x_sub = reinterpret_cast<const uint4*>(X_f16) + (size_t)b0 * k_u4;
        __nv_bfloat16 *y_sub = reinterpret_cast<__nv_bfloat16*>(Y_bf16) + (size_t)b0 * ostride;
        if (sk == 1) {
            if (bc == 1) {
                subfp4_mixed::e8_table16_gemv_kernel<1, 4, false><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const float*>(alpha_row), t0, t1, t2, t3,
                    x_sub, y_sub, nullptr, nullptr, 1, N, K, ostride);
            } else if (bc == 2) {
                subfp4_mixed::e8_table16_gemv_kernel<2, 4, false><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const float*>(alpha_row), t0, t1, t2, t3,
                    x_sub, y_sub, nullptr, nullptr, 2, N, K, ostride);
            } else {
                subfp4_mixed::e8_table16_gemv_kernel<4, 4, false><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const float*>(alpha_row), t0, t1, t2, t3,
                    x_sub, y_sub, nullptr, nullptr, bc, N, K, ostride);
            }
        } else {
            if (bc == 1) {
                subfp4_mixed::e8_table16_gemv_kernel<1, 4, true><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const float*>(alpha_row), t0, t1, t2, t3,
                    x_sub, y_sub, reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters),
                    1, N, K, ostride);
            } else if (bc == 2) {
                subfp4_mixed::e8_table16_gemv_kernel<2, 4, true><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const float*>(alpha_row), t0, t1, t2, t3,
                    x_sub, y_sub, reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters),
                    2, N, K, ostride);
            } else {
                subfp4_mixed::e8_table16_gemv_kernel<4, 4, true><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const float*>(alpha_row), t0, t1, t2, t3,
                    x_sub, y_sub, reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters),
                    bc, N, K, ostride);
            }
        }
    }
}

void subfp4_e8_table16_a8(
    const void *W_a4, const void *S4_idx, const void *alpha_row,
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    const void *X_fp8, const void *X_sf, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int b_tile, int split_k, int out_stride, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int sk = (split_k < 1) ? 1 : split_k;
    int num_nt = N >> 6;
    int ostride = (out_stride > 0) ? out_stride : N;
    auto launch = [&](auto bt_tag) {
        constexpr int BT = decltype(bt_tag)::value;
        dim3 grid(num_nt, sk, (B + BT - 1) / BT);
        subfp4_mixed::e8_table16_a8_kernel<BT><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
            reinterpret_cast<const float*>(alpha_row), t0, t1, t2, t3,
            reinterpret_cast<const uint32_t*>(X_fp8), reinterpret_cast<const uint32_t*>(X_sf),
            reinterpret_cast<__nv_bfloat16*>(Y_bf16),
            reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters),
            B, N, K, ostride);
    };
    if      (b_tile <= 8)  launch(std::integral_constant<int, 8>{});
    else if (b_tile <= 16) launch(std::integral_constant<int, 16>{});
    else if (b_tile <= 32) launch(std::integral_constant<int, 32>{});
    else                   launch(std::integral_constant<int, 64>{});
}

void subfp4_trellis_l14_dequant_bf16(
    const void *W_tr, const void *alpha_row, void *W_bf16_out,
    int N, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N >> 6, K >> 7);
    subfp4_mixed::trellis_l14_dequant_bf16_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint4*>(W_tr),
        reinterpret_cast<const float*>(alpha_row),
        reinterpret_cast<__nv_bfloat16*>(W_bf16_out), N, K);
}

void subfp4_trellis_l14_prepare_f16(
    const void *src_bf16, void *dst_f16, void *tok_scales,
    int B, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    subfp4_mixed::trellis_l14_prepare_f16_kernel<<<B, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        reinterpret_cast<__half*>(dst_f16),
        reinterpret_cast<float*>(tok_scales), B, K);
}

void subfp4_trellis_l14_gemv(
    const void *W_tr, const void *alpha_row,
    const void *X_f16, const void *tok_scales, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int split_k, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int strips = N >> 4;
    int sk = (split_k < 1) ? 1 : split_k;
    dim3 grid(strips, sk);
    int k_u4 = K >> 3;
    const float *ts_base = reinterpret_cast<const float*>(tok_scales);

    for (int b0 = 0; b0 < B; b0 += 4) {
        int bc = (B - b0 > 4) ? 4 : (B - b0);
        const uint4 *x_sub = reinterpret_cast<const uint4*>(X_f16) + (size_t)b0 * k_u4;
        const float *ts_sub = ts_base ? (ts_base + b0) : nullptr;
        __nv_bfloat16 *y_sub = reinterpret_cast<__nv_bfloat16*>(Y_bf16) + (size_t)b0 * N;
        if (sk == 1) {
            if (bc == 1) {
                subfp4_mixed::trellis_l14_gemv_kernel<1, 4, false><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_tr), reinterpret_cast<const float*>(alpha_row),
                    x_sub, ts_sub, y_sub, nullptr, nullptr, 1, N, K);
            } else if (bc == 2) {
                subfp4_mixed::trellis_l14_gemv_kernel<2, 4, false><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_tr), reinterpret_cast<const float*>(alpha_row),
                    x_sub, ts_sub, y_sub, nullptr, nullptr, 2, N, K);
            } else {
                subfp4_mixed::trellis_l14_gemv_kernel<4, 4, false><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_tr), reinterpret_cast<const float*>(alpha_row),
                    x_sub, ts_sub, y_sub, nullptr, nullptr, bc, N, K);
            }
        } else {
            if (bc == 1) {
                subfp4_mixed::trellis_l14_gemv_kernel<1, 4, true><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_tr), reinterpret_cast<const float*>(alpha_row),
                    x_sub, ts_sub, y_sub,
                    reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters), 1, N, K);
            } else if (bc == 2) {
                subfp4_mixed::trellis_l14_gemv_kernel<2, 4, true><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_tr), reinterpret_cast<const float*>(alpha_row),
                    x_sub, ts_sub, y_sub,
                    reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters), 2, N, K);
            } else {
                subfp4_mixed::trellis_l14_gemv_kernel<4, 4, true><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_tr), reinterpret_cast<const float*>(alpha_row),
                    x_sub, ts_sub, y_sub,
                    reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters), bc, N, K);
            }
        }
    }
}

void subfp4_trellis_l14_a8(
    const void *W_tr, const void *alpha_row,
    const void *X_fp8, const void *X_sf, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int b_tile, int split_k, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int sk = (split_k < 1) ? 1 : split_k;
    int num_nt = N >> 6;
    auto launch = [&](auto bt_tag) {
        constexpr int BT = decltype(bt_tag)::value;
        dim3 grid(num_nt, sk, (B + BT - 1) / BT);
        subfp4_mixed::trellis_l14_a8_kernel<BT><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_tr), reinterpret_cast<const float*>(alpha_row),
            reinterpret_cast<const uint32_t*>(X_fp8), reinterpret_cast<const uint32_t*>(X_sf),
            reinterpret_cast<__nv_bfloat16*>(Y_bf16),
            reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters),
            B, N, K);
    };
    if      (b_tile <= 8)  launch(std::integral_constant<int, 8>{});
    else if (b_tile <= 16) launch(std::integral_constant<int, 16>{});
    else if (b_tile <= 32) launch(std::integral_constant<int, 32>{});
    else                   launch(std::integral_constant<int, 64>{});
}

void subfp4_e8_res24_dequant_bf16(
    const void *W_a4, const void *S4_idx, const void *W8_res,
    const void *alpha_row, const void *beta_row,
    float lv0, float lv1, float lv2, float lv3,
    void *W_bf16_out, int N, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N >> 6, K >> 7);
    subfp4_mixed::e8_res24_dequant_bf16_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint4*>(W_a4),
        reinterpret_cast<const uint32_t*>(S4_idx),
        reinterpret_cast<const uint2*>(W8_res),
        reinterpret_cast<const float*>(alpha_row),
        reinterpret_cast<const float*>(beta_row),
        lv0, lv1, lv2, lv3,
        reinterpret_cast<__nv_bfloat16*>(W_bf16_out), N, K);
}

void subfp4_e8_res24_gemv(
    const void *W_a4, const void *S4_idx, const void *W8_res,
    const void *alpha_row, const void *beta_row,
    float lv0, float lv1, float lv2, float lv3,
    const void *X_f16, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int split_k, int out_stride, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int strips = N >> 4;
    int sk = (split_k < 1) ? 1 : split_k;
    dim3 grid(strips, sk);
    int k_u4 = K >> 3;
    int ostride = (out_stride > 0) ? out_stride : N;

    for (int b0 = 0; b0 < B; b0 += 4) {
        int bc = (B - b0 > 4) ? 4 : (B - b0);
        const uint4 *x_sub = reinterpret_cast<const uint4*>(X_f16) + (size_t)b0 * k_u4;
        __nv_bfloat16 *y_sub = reinterpret_cast<__nv_bfloat16*>(Y_bf16) + (size_t)b0 * ostride;
        if (sk == 1) {
            if (bc == 1) {
                subfp4_mixed::e8_res24_gemv_kernel<1, 4, false><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const uint2*>(W8_res),
                    reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const float*>(beta_row),
                    lv0, lv1, lv2, lv3, x_sub, y_sub, nullptr, nullptr, 1, N, K, ostride);
            } else if (bc == 2) {
                subfp4_mixed::e8_res24_gemv_kernel<2, 4, false><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const uint2*>(W8_res),
                    reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const float*>(beta_row),
                    lv0, lv1, lv2, lv3, x_sub, y_sub, nullptr, nullptr, 2, N, K, ostride);
            } else {
                subfp4_mixed::e8_res24_gemv_kernel<4, 4, false><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const uint2*>(W8_res),
                    reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const float*>(beta_row),
                    lv0, lv1, lv2, lv3, x_sub, y_sub, nullptr, nullptr, bc, N, K, ostride);
            }
        } else {
            if (bc == 1) {
                subfp4_mixed::e8_res24_gemv_kernel<1, 4, true><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const uint2*>(W8_res),
                    reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const float*>(beta_row),
                    lv0, lv1, lv2, lv3, x_sub, y_sub,
                    reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters),
                    1, N, K, ostride);
            } else if (bc == 2) {
                subfp4_mixed::e8_res24_gemv_kernel<2, 4, true><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const uint2*>(W8_res),
                    reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const float*>(beta_row),
                    lv0, lv1, lv2, lv3, x_sub, y_sub,
                    reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters),
                    2, N, K, ostride);
            } else {
                subfp4_mixed::e8_res24_gemv_kernel<4, 4, true><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
                    reinterpret_cast<const uint2*>(W8_res),
                    reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const float*>(beta_row),
                    lv0, lv1, lv2, lv3, x_sub, y_sub,
                    reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters),
                    bc, N, K, ostride);
            }
        }
    }
}

void subfp4_e8_res24_a8(
    const void *W_a4, const void *S4_idx, const void *W8_res,
    const void *alpha_row, const void *beta_row,
    float lv0, float lv1, float lv2, float lv3,
    const void *X_fp8, const void *X_sf, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int b_tile, int split_k, int out_stride, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int sk = (split_k < 1) ? 1 : split_k;
    int num_nt = N >> 6;
    int ostride = (out_stride > 0) ? out_stride : N;
    auto launch = [&](auto bt_tag) {
        constexpr int BT = decltype(bt_tag)::value;
        dim3 grid(num_nt, sk, (B + BT - 1) / BT);
        subfp4_mixed::e8_res24_a8_kernel<BT><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint32_t*>(S4_idx),
            reinterpret_cast<const uint2*>(W8_res),
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const float*>(beta_row),
            lv0, lv1, lv2, lv3,
            reinterpret_cast<const uint32_t*>(X_fp8), reinterpret_cast<const uint32_t*>(X_sf),
            reinterpret_cast<__nv_bfloat16*>(Y_bf16),
            reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters),
            B, N, K, ostride);
    };
    if      (b_tile <= 8)  launch(std::integral_constant<int, 8>{});
    else if (b_tile <= 16) launch(std::integral_constant<int, 16>{});
    else if (b_tile <= 32) launch(std::integral_constant<int, 32>{});
    else                   launch(std::integral_constant<int, 64>{});
}

void subfp4_e8_gs16_scattered_gemv(
    const void *cold_codes, const void *cold_scales, const void *cold_alpha,
    const void *cold_row_ids, const void *X_rot_f16, void *Y_bf16,
    int B, int n_cold, int K, int V, void *stream_p
) {
    if (B <= 0 || n_cold <= 0) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int grid = (n_cold + 3) / 4;
    int k_u4 = K >> 3;
    for (int b0 = 0; b0 < B; b0 += 4) {
        int bc = (B - b0 > 4) ? 4 : (B - b0);
        const uint4 *x_sub = reinterpret_cast<const uint4*>(X_rot_f16) + (size_t)b0 * k_u4;
        __nv_bfloat16 *y_sub = reinterpret_cast<__nv_bfloat16*>(Y_bf16) + (size_t)b0 * V;
        if (bc == 1) {
            subfp4_mixed::e8_gs16_scattered_gemv_kernel<1><<<grid, 128, 0, st>>>(
                reinterpret_cast<const uint32_t*>(cold_codes), reinterpret_cast<const uint8_t*>(cold_scales),
                reinterpret_cast<const float*>(cold_alpha), reinterpret_cast<const int32_t*>(cold_row_ids),
                x_sub, y_sub, 1, n_cold, K, V);
        } else if (bc == 2) {
            subfp4_mixed::e8_gs16_scattered_gemv_kernel<2><<<grid, 128, 0, st>>>(
                reinterpret_cast<const uint32_t*>(cold_codes), reinterpret_cast<const uint8_t*>(cold_scales),
                reinterpret_cast<const float*>(cold_alpha), reinterpret_cast<const int32_t*>(cold_row_ids),
                x_sub, y_sub, 2, n_cold, K, V);
        } else {
            subfp4_mixed::e8_gs16_scattered_gemv_kernel<4><<<grid, 128, 0, st>>>(
                reinterpret_cast<const uint32_t*>(cold_codes), reinterpret_cast<const uint8_t*>(cold_scales),
                reinterpret_cast<const float*>(cold_alpha), reinterpret_cast<const int32_t*>(cold_row_ids),
                x_sub, y_sub, bc, n_cold, K, V);
        }
    }
}

void subfp4_nvfp4_scattered_gemv(
    const void *hot_q_packed, const void *hot_scales, const void *hot_alpha,
    const void *hot_row_ids, const void *X_f16, void *Y_bf16,
    int B, int n_hot, int K, int V, void *stream_p
) {
    if (B <= 0 || n_hot <= 0) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int grid = (n_hot + 3) / 4;
    int k_u4 = K >> 3;
    for (int b0 = 0; b0 < B; b0 += 4) {
        int bc = (B - b0 > 4) ? 4 : (B - b0);
        const uint4 *x_sub = reinterpret_cast<const uint4*>(X_f16) + (size_t)b0 * k_u4;
        __nv_bfloat16 *y_sub = reinterpret_cast<__nv_bfloat16*>(Y_bf16) + (size_t)b0 * V;
        if (bc == 1) {
            subfp4_mixed::nvfp4_scattered_gemv_kernel<1><<<grid, 128, 0, st>>>(
                reinterpret_cast<const uint2*>(hot_q_packed), reinterpret_cast<const uint8_t*>(hot_scales),
                reinterpret_cast<const float*>(hot_alpha), reinterpret_cast<const int32_t*>(hot_row_ids),
                x_sub, y_sub, 1, n_hot, K, V);
        } else if (bc == 2) {
            subfp4_mixed::nvfp4_scattered_gemv_kernel<2><<<grid, 128, 0, st>>>(
                reinterpret_cast<const uint2*>(hot_q_packed), reinterpret_cast<const uint8_t*>(hot_scales),
                reinterpret_cast<const float*>(hot_alpha), reinterpret_cast<const int32_t*>(hot_row_ids),
                x_sub, y_sub, 2, n_hot, K, V);
        } else {
            subfp4_mixed::nvfp4_scattered_gemv_kernel<4><<<grid, 128, 0, st>>>(
                reinterpret_cast<const uint2*>(hot_q_packed), reinterpret_cast<const uint8_t*>(hot_scales),
                reinterpret_cast<const float*>(hot_alpha), reinterpret_cast<const int32_t*>(hot_row_ids),
                x_sub, y_sub, bc, n_hot, K, V);
        }
    }
}

void subfp4_e8_gs16_dequant_rows_bf16(
    const void *cold_codes, const void *cold_scales, const void *cold_alpha,
    void *W_out, int row_start, int n_rows, int K, void *stream_p
) {
    if (n_rows <= 0) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int grid = (n_rows + 3) / 4;
    subfp4_mixed::e8_gs16_dequant_rows_bf16_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint32_t*>(cold_codes),
        reinterpret_cast<const uint8_t*>(cold_scales),
        reinterpret_cast<const float*>(cold_alpha),
        reinterpret_cast<__nv_bfloat16*>(W_out),
        row_start, n_rows, K);
}

void subfp4_nvfp4_dequant_rows_bf16(
    const void *hot_q_packed, const void *hot_scales, const void *hot_alpha,
    void *W_out, int row_start, int n_rows, int K, void *stream_p
) {
    if (n_rows <= 0) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int grid = (n_rows + 3) / 4;
    subfp4_mixed::nvfp4_dequant_rows_bf16_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint2*>(hot_q_packed),
        reinterpret_cast<const uint8_t*>(hot_scales),
        reinterpret_cast<const float*>(hot_alpha),
        reinterpret_cast<__nv_bfloat16*>(W_out),
        row_start, n_rows, K);
}

void subfp4_scatter_cols_bf16(
    const void *src, const void *col_ids, void *dst,
    int B, int n_cols, int V, void *stream_p
) {
    if (B <= 0 || n_cols <= 0) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid((n_cols + 255) / 256, B);
    subfp4_mixed::scatter_cols_bf16_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<const int32_t*>(col_ids),
        reinterpret_cast<__nv_bfloat16*>(dst),
        B, n_cols, V);
}

} // extern "C"
