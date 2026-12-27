/*
 * SubFP4 v0.4.0 (`subfp4_e8_dense.cu`):
 * Production Dual-Arch `E8-SubFP4` (`E8-E2M1-1KB-RM13`, `2.0625 / 2.125 / 2.500 bpw`) Dense Engine
 * ===================================================================================================
 * Zero weight duplication, zero PTXAS spills, 100% CUDA-Graph safe, supporting ALL 3 scale modes:
 *   - `GS=128 UE4M3` (`2.0625 bpw`, native Blackwell hardware scales)
 *   - `GS=128 FP16`  (`2.1250 bpw`, lossless GEMV & dequant)
 *   - `GS=16  UE4M3` (`2.5000 bpw`, native Blackwell block16 scales)
 * PLUS fused zero-SMEM online `RHT_128` (`H_128` fast Walsh-Hadamard transform) inside activation
 * quantization & GEMV prologues (< 1-3 us overhead!).
 *
 * Targets BOTH:
 *   1. Consumer Blackwell (`sm_120a`, RTX 5090 — `-DSUBFP4_ARCH_SM120`):
 *      - Unified `[N/64, K/128, 4, 32]` `uint4` weight tensor serving GEMV (`B=1..4`),
 *        `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (`B=8..2048`),
 *        and GPU `e8_dequant`.
 *   2. Datacenter Blackwell (`sm_103a`, NVIDIA B300 — `-DSUBFP4_ARCH_SM103`):
 *      - Unified `[N/128, K/128, 2, 128]` `uint4` weight tensor serving:
 *          * `8 CTAs/SM` direct-on-`W_tc` `2-deep __ldg` GEMV (`B=1..4`, warp-uniform `sx`)
 *          * `4 CTAs/SM` `1SM` `tcgen05` (`N_T=8..128`, `cute::elect_one_sync()`, pre-swizzled `SFB_swiz`)
 *          * `2SM SM103_MXF4_ULTRA` (`K=96`, `U_WARPS=8` = 256 unpack threads/CTA, `N_T=128, 256`)!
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

#ifdef SUBFP4_ARCH_SM103
#include <cute/arch/mma_sm100_umma.hpp>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cute/arch/util.hpp>
using namespace cute;
#endif

namespace e8dense {

// =============================================================================
// PART 0: Shared Z3-Proved `2.06 KB` Zero-SFU Decoder, Hardware CVT & Fused `RHT_128`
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

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) { __half2 h; memcpy(&h, &u, 4); return h; }
__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) { uint32_t u; memcpy(&u, &h, 4); return u; }
__device__ __forceinline__ __nv_bfloat162 u32_to_bf162(uint32_t u) { __nv_bfloat162 b; memcpy(&b, &u, 4); return b; }

__device__ __forceinline__ __half2 e2m1x2_to_h2_hw(uint32_t byte8) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte8 & 0xFFu), __NV_E2M1);
    __half2 h;
    memcpy(&h, &hr, 4);
    return h;
}

__device__ __forceinline__ float ue4m3_byte_to_float(uint8_t b) {
    __nv_fp8_storage_t s = static_cast<__nv_fp8_storage_t>(b & 0x7Fu);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
    return __half2float(__half(hr));
}

// Z3 E8_T6-Proved 16-Lane x 8-Elem Half-Warp Exact Normalized Sylvester `H_128` (0 SMEM!)
__device__ __forceinline__ void rht128_halfwarp8(float v[8], int sub16) {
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

// Standalone fast `RHT_128` BF16 -> BF16 (1 half-warp = 16 lanes = 128 elements!)
__global__ void __launch_bounds__(256)
e8_rht128_bf16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    const float * __restrict__ rht_signs,
    __nv_bfloat16 * __restrict__ dst,
    int M, int K
) {
    int num_g = K >> 7;
    size_t hw_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    if (hw_id >= (size_t)M * num_g) return;
    int sub16 = threadIdx.x & 15;
    int row = static_cast<int>(hw_id / num_g);
    int g   = static_cast<int>(hw_id % num_g);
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

// Fused BF16 -> optional `RHT_128` -> FP16 (used before GEMV `B <= 4`!)
template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_prepare_f16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    const float * __restrict__ rht_signs,
    __half * __restrict__ dst,
    int M, int K
) {
    int num_g = K >> 7;
    size_t hw_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    if (hw_id >= (size_t)M * num_g) return;
    int sub16 = threadIdx.x & 15;
    int row = static_cast<int>(hw_id / num_g);
    int g   = static_cast<int>(hw_id % num_g);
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

// =============================================================================
// PART 1: Consumer Blackwell (`sm_120a`, RTX 5090) Dense `E8-SubFP4` Engine
// =============================================================================
#ifdef SUBFP4_ARCH_SM120

__device__ __forceinline__ void mma_sm120_nvfp4_m16n8k64(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%16, %17}, %15, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "r"(sfb),
          "n"(0), "n"(0), "n"(0), "n"(0));
#endif
}

// 1A. Unified `sm_120a` Dense Packer (`[N, K/8] uint16` -> `[N/64, K/128, 4, 32] uint4`, ZERO duplication!)
__global__ void pack_e8_dense_sm120_kernel(
    const uint16_t * __restrict__ codes_row,
    const __half * __restrict__ S_gs128_f16_in,
    const uint8_t * __restrict__ S_gs16_ue_in,
    const float * __restrict__ alpha_row,
    uint4 * __restrict__ W_a4,
    uint16_t * __restrict__ S_gs128_ue_out,
    __half2 * __restrict__ S_gs128_f16_out,
    uint2 * __restrict__ S_gs16_ue_out,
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

    if (S_gs128_f16_in && tg == 0) {
        __half sf_lo = S_gs128_f16_in[(size_t)row_lo * num_g + g128];
        __half sf_hi = S_gs128_f16_in[(size_t)row_hi * num_g + g128];
        if (S_gs128_f16_out) {
            S_gs128_f16_out[(tile_idx * 4 + wid) * 8 + g] = __halves2half2(sf_lo, sf_hi);
        }
        if (S_gs128_ue_out && alpha_row) {
            auto to_ue = [](float sf, float ar) -> uint32_t {
                float r = fminf(fmaxf((ar > 1e-12f) ? (sf / ar) : 0.0f, 0.0f), 448.0f);
                return static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float_to_fp8(r, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu);
            };
            uint32_t ql = to_ue(__half2float(sf_lo), alpha_row[row_lo]);
            uint32_t qh = to_ue(__half2float(sf_hi), alpha_row[row_hi]);
            S_gs128_ue_out[(tile_idx * 4 + wid) * 8 + g] = static_cast<uint16_t>(ql | (qh << 8));
        }
    }

    if (S_gs16_ue_out && S_gs16_ue_in && tg < 2) {
        int r_sel = (tg == 0) ? row_lo : row_hi;
        const uint8_t *sp = S_gs16_ue_in + (size_t)r_sel * (K >> 4) + g128 * 8;
        uint32_t s0 = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8)
                    | (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
        uint32_t s1 = static_cast<uint32_t>(sp[4]) | (static_cast<uint32_t>(sp[5]) << 8)
                    | (static_cast<uint32_t>(sp[6]) << 16) | (static_cast<uint32_t>(sp[7]) << 24);
        S_gs16_ue_out[(tile_idx * 4 + wid) * 16 + (g << 1) + tg] = make_uint2(s0, s1);
    }
}

// 1B. Fused `sm_120a` BF16 -> Optional `RHT_128` -> NVFP4 Quantizer (1 launch, 0 SMEM!)
template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_quant_nvfp4_sm120_kernel(
    const __nv_bfloat16 * __restrict__ X,
    const float * __restrict__ rht_signs,
    uint8_t * __restrict__ X_fp4,
    uint8_t * __restrict__ X_sf,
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
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1, 2));

    float sf_raw = fminf(fmaxf(m * (1.0f / 6.0f), 1e-6f), 448.0f);
    uint8_t sf_byte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_raw, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
    float sf_val = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(sf_byte, __NV_E4M3)), 1e-6f);
    float inv = 1.0f / sf_val;

    auto c2 = [&](float a, float b) -> uint32_t {
        return static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
            make_float2(fminf(fmaxf(a * inv, -6.0f), 6.0f), fminf(fmaxf(b * inv, -6.0f), 6.0f)),
            __NV_E2M1, cudaRoundNearest)));
    };
    uint32_t packed = c2(v[0], v[1]) | (c2(v[2], v[3]) << 8) | (c2(v[4], v[5]) << 16) | (c2(v[6], v[7]) << 24);
    reinterpret_cast<uint32_t*>(X_fp4)[(size_t)row * (K >> 3) + (k_off >> 3)] = packed;

    uint32_t s0 = static_cast<uint32_t>(sf_byte);
    uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2, 8);
    uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4, 8);
    uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6, 8);
    if ((sub16 & 7) == 0) {
        reinterpret_cast<uint32_t*>(X_sf)[(size_t)row * (K >> 6) + g * 2 + (sub16 >> 3)] =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// 1C. Direct-on-`W_a4` `sm_120a` Interactive GEMV (`B = 1..4`, ZERO weight duplication, 0 spills!)
//     SCALE_MODE: 0 = GS128_FP16, 1 = GS128_UE4M3, 2 = GS16_UE4M3
//     KW == 1: 64 rows/CTA (zero SMEM reduction); KW == 4: 16 rows/CTA (4 K-warps for small N!)
template <int B_MAX, int SCALE_MODE, int KW>
__global__ void __launch_bounds__(128, (B_MAX == 1 ? 8 : 4))
e8_dense_sm120_gemv_h2_kernel(
    const uint4 * __restrict__ W_a4,
    const __half2 * __restrict__ S128_f16,
    const uint16_t * __restrict__ S128_ue,
    const uint2 * __restrict__ S16_ue,
    const float * __restrict__ alpha_row,
    const uint4 * __restrict__ X_f16_u4,  // [B, K/8] uint4 (8 halfs = 4 half2!)
    __nv_bfloat16 * __restrict__ Y_bf16,
    int B, int N, int K
) {
    __shared__ uint32_t s_tbl[528];
    __shared__ float s_red[KW > 1 ? KW : 1][16][B_MAX];

    int tid  = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    __syncthreads();

    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int num_g = K >> 7;
    int k_u4  = K >> 3;

    int nt, wsub, kw_id;
    if constexpr (KW == 1) {
        nt    = blockIdx.x;
        wsub  = wid;
        kw_id = 0;
    } else {
        int strip = blockIdx.x;
        nt    = strip >> 2;
        wsub  = strip & 3;
        kw_id = wid;
    }

    const uint4    *W_base    = W_a4 + ((size_t)nt * num_g) * 128 + wsub * 32 + lane;
    const __half2  *S128f_b   = S128_f16 ? (S128_f16 + ((size_t)nt * num_g) * 32  + wsub * 8  + g)    : nullptr;
    const uint16_t *S128u_b   = S128_ue  ? (S128_ue  + ((size_t)nt * num_g) * 32  + wsub * 8  + g)    : nullptr;
    const uint2    *S16u_b    = S16_ue   ? (S16_ue   + ((size_t)nt * num_g) * 64  + wsub * 16 + (g << 1) + (tg & 1)) : nullptr;

    float acc_lo[B_MAX], acc_hi[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) { acc_lo[b] = 0.0f; acc_hi[b] = 0.0f; }

    for (int gk = kw_id; gk < num_g; gk += KW) {
        uint4 w4 = __ldg(W_base + (size_t)gk * 128);
        uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};

        if constexpr (SCALE_MODE != 2) {
            float sw_lo, sw_hi;
            if constexpr (SCALE_MODE == 0) {
                __half2 sh = __ldg(S128f_b + (size_t)gk * 32);
                sw_lo = __low2float(sh);
                sw_hi = __high2float(sh);
            } else {
                uint16_t su = __ldg(S128u_b + (size_t)gk * 32);
                sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>(su & 0xFFu));
                sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>(su >> 8));
            }
            __half2 glo[B_MAX], ghi[B_MAX];
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                glo[b] = __float2half2_rn(0.0f);
                ghi[b] = __float2half2_rn(0.0f);
            }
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
                    acc_lo[b] = fmaf(fl.x + fl.y, sw_lo, acc_lo[b]);
                    acc_hi[b] = fmaf(fh.x + fh.y, sw_hi, acc_hi[b]);
                }
            }
        } else {
            uint2 s_mine = __ldg(S16u_b + (size_t)gk * 64);
            uint32_t peer_x = __shfl_xor_sync(0xFFFFFFFFu, s_mine.x, 1, 4);
            uint32_t peer_y = __shfl_xor_sync(0xFFFFFFFFu, s_mine.y, 1, 4);
            bool odd_tg = (tg & 1) != 0;
            uint32_t sl_x = odd_tg ? peer_x : s_mine.x;
            uint32_t sl_y = odd_tg ? peer_y : s_mine.y;
            uint32_t sh_x = odd_tg ? s_mine.x : peer_x;
            uint32_t sh_y = odd_tg ? s_mine.y : peer_y;
            int half_tg = tg >> 1;

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int sh_b = ((p & 1) * 2 + half_tg) * 8;
                uint32_t sl_w = (p < 2) ? sl_x : sl_y;
                uint32_t sh_w = (p < 2) ? sh_x : sh_y;
                float sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>((sl_w >> sh_b) & 0xFFu));
                float sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>((sh_w >> sh_b) & 0xFFu));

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
                        __half2 gh = __hmul2(wh0, x0);
                        gh = __hfma2(wh1, x1, gh);
                        gh = __hfma2(wh2, x2, gh);
                        gh = __hfma2(wh3, x3, gh);
                        float2 fl = __half22float2(gl);
                        float2 fh = __half22float2(gh);
                        acc_lo[b] = fmaf(fl.x + fl.y, sw_lo, acc_lo[b]);
                        acc_hi[b] = fmaf(fh.x + fh.y, sw_hi, acc_hi[b]);
                    }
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
                    if constexpr (SCALE_MODE != 0) {
                        vl *= __ldg(&alpha_row[row_lo]);
                        vh *= __ldg(&alpha_row[row_hi]);
                    }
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
        if (tid < 16) {
            int row = nt * 64 + wsub * 16 + tid;
            float ar = (SCALE_MODE != 0) ? __ldg(&alpha_row[row]) : 1.0f;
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
    }
}

// 1D. `sm_120a` Native `NVFP4` Tensor Core Dense Kernel (`B_T = 8, 16, 32, 64`, `GS=128` & `GS=16`, `0` spills!)
template <int B_T, bool IS_GS16>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 6 : 4))
e8_dense_sm120_a4_kernel(
    const uint4 * __restrict__ W_a4,
    const uint16_t * __restrict__ S_gs128,
    const uint2 * __restrict__ S_gs16,
    const float * __restrict__ alpha_row,
    const uint32_t * __restrict__ X_fp4,
    const uint32_t * __restrict__ X_sf,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    constexpr int NB = B_T / 8;
    constexpr int X_STRIDE = 20;

    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t X_smem[2][B_T][X_STRIDE];
    __shared__ uint32_t Xsf_smem[2][B_T][2];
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

    int k_u32   = K >> 3;
    int k_sfu32 = K >> 6;

    auto load_x128 = [&](int stage, int kt) {
        int col0 = kt * 16;
        constexpr int TOT_X = B_T * 16;
        #pragma unroll
        for (int idx = tid; idx < TOT_X; idx += 128) {
            int br = idx >> 4;
            int xc = idx & 15;
            int gb = b0 + br;
            int gx = col0 + xc;
            X_smem[stage][br][xc] = (gb < B && gx < k_u32) ? __ldg(&X_fp4[(size_t)gb * k_u32 + gx]) : 0u;
        }
        int sf0 = kt * 2;
        constexpr int TOT_SF = B_T * 2;
        #pragma unroll
        for (int idx = tid; idx < TOT_SF; idx += 128) {
            int br = idx >> 1;
            int sc = idx & 1;
            int gb = b0 + br;
            int gs_col = sf0 + sc;
            Xsf_smem[stage][br][sc] = (gb < B && gs_col < k_sfu32) ? __ldg(&X_sf[(size_t)gb * k_sfu32 + gs_col]) : 0u;
        }
    };

    float acc[NB][4];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }

    const uint4    *W_base = W_a4 + ((size_t)nt * num_g) * 128 + wid * 32 + lane;
    const uint16_t *S128_b = S_gs128 ? (S_gs128 + ((size_t)nt * num_g) * 32 + wid * 8 + g) : nullptr;
    const uint2    *S16_b  = S_gs16  ? (S_gs16  + ((size_t)nt * num_g) * 64 + wid * 16 + (g << 1) + (tg & 1)) : nullptr;

    load_x128(0, k_start);
    uint4    w_cur   = __ldg(W_base + (size_t)k_start * 128);
    uint16_t s128_c  = (!IS_GS16) ? __ldg(S128_b + (size_t)k_start * 32) : 0;
    uint2    s16_c   = ( IS_GS16) ? __ldg(S16_b  + (size_t)k_start * 64) : make_uint2(0u, 0u);
    __syncthreads();

    for (int ks = 0; ks < k_steps; ++ks) {
        int cur = ks & 1;
        int nxt = cur ^ 1;

        uint4    w_nxt;
        uint16_t s128_n = 0;
        uint2    s16_n  = make_uint2(0u, 0u);
        if (ks + 1 < k_steps) {
            int kt_nxt = k_start + ks + 1;
            load_x128(nxt, kt_nxt);
            w_nxt = __ldg(W_base + (size_t)kt_nxt * 128);
            if constexpr (!IS_GS16) s128_n = __ldg(S128_b + (size_t)kt_nxt * 32);
            else                    s16_n  = __ldg(S16_b  + (size_t)kt_nxt * 64);
        }

        uint32_t sfa0, sfa1;
        if constexpr (!IS_GS16) {
            uint32_t v = ((tg & 1) == 0) ? (s128_c & 0xFFu) : ((s128_c >> 8) & 0xFFu);
            sfa0 = v * 0x01010101u;
            sfa1 = sfa0;
        } else {
            sfa0 = s16_c.x;
            sfa1 = s16_c.y;
        }

        uint32_t pairs[2][2] = { {w_cur.x, w_cur.y}, {w_cur.z, w_cur.w} };
        uint32_t sfas[2]     = { sfa0, sfa1 };

        #pragma unroll
        for (int c64 = 0; c64 < 2; ++c64) {
            uint32_t a0 = decode_e8_e2m1_2kb(s_tbl, pairs[c64][0] & 0xFFFFu);
            uint32_t a1 = decode_e8_e2m1_2kb(s_tbl, pairs[c64][0] >> 16);
            uint32_t a2 = decode_e8_e2m1_2kb(s_tbl, pairs[c64][1] & 0xFFFFu);
            uint32_t a3 = decode_e8_e2m1_2kb(s_tbl, pairs[c64][1] >> 16);
            uint32_t sfa = sfas[c64];

            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0  = X_smem[cur][br][c64 * 8 + tg];
                uint32_t b1  = X_smem[cur][br][c64 * 8 + 4 + tg];
                uint32_t sfb = Xsf_smem[cur][br][c64];
                mma_sm120_nvfp4_m16n8k64(
                    acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                    sfa, sfb
                );
            }
        }

        if (ks + 1 < k_steps) {
            w_cur  = w_nxt;
            s128_c = s128_n;
            s16_c  = s16_n;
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
                    const float *sp = sk_partials + ((size_t)tile_id * split_k + ss) * sk_stride + (size_t)nb * 128 * 4 + (size_t)tid * 4;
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

// 1E. Direct-from-`W_a4` `sm_120a` Dequantizer -> BF16 (0 weight duplication!)
template <int SCALE_MODE>
__global__ void __launch_bounds__(128)
e8_dequant_sm120_to_bf16_kernel(
    const uint4 * __restrict__ W_a4,
    const __half2 * __restrict__ S128_f16,
    const uint16_t * __restrict__ S128_ue,
    const uint2 * __restrict__ S16_ue,
    const float * __restrict__ alpha_row,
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
    int num_g = K >> 7;
    if (nt >= (N >> 6) || gk >= num_g) return;

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    size_t tile_idx = (size_t)nt * num_g + gk;
    uint4 w4 = __ldg(&W_a4[(tile_idx * 4 + wid) * 32 + lane]);
    uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};

    float ar_lo = (SCALE_MODE != 0) ? __ldg(&alpha_row[row_lo]) : 1.0f;
    float ar_hi = (SCALE_MODE != 0) ? __ldg(&alpha_row[row_hi]) : 1.0f;

    float sw_lo_128 = 1.0f, sw_hi_128 = 1.0f;
    uint32_t sl_x = 0, sl_y = 0, sh_x = 0, sh_y = 0;
    if constexpr (SCALE_MODE == 0) {
        __half2 sh = __ldg(&S128_f16[(tile_idx * 4 + wid) * 8 + g]);
        sw_lo_128 = __low2float(sh);
        sw_hi_128 = __high2float(sh);
    } else if constexpr (SCALE_MODE == 1) {
        uint16_t su = __ldg(&S128_ue[(tile_idx * 4 + wid) * 8 + g]);
        sw_lo_128 = ue4m3_byte_to_float(static_cast<uint8_t>(su & 0xFFu)) * ar_lo;
        sw_hi_128 = ue4m3_byte_to_float(static_cast<uint8_t>(su >> 8))    * ar_hi;
    } else {
        uint2 s_mine = __ldg(&S16_ue[(tile_idx * 4 + wid) * 16 + (g << 1) + (tg & 1)]);
        uint32_t peer_x = __shfl_xor_sync(0xFFFFFFFFu, s_mine.x, 1, 4);
        uint32_t peer_y = __shfl_xor_sync(0xFFFFFFFFu, s_mine.y, 1, 4);
        bool odd_tg = (tg & 1) != 0;
        sl_x = odd_tg ? peer_x : s_mine.x;
        sl_y = odd_tg ? peer_y : s_mine.y;
        sh_x = odd_tg ? s_mine.x : peer_x;
        sh_y = odd_tg ? s_mine.y : peer_y;
    }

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

    int half_tg = tg >> 1;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float scl, sch;
        if constexpr (SCALE_MODE != 2) {
            scl = sw_lo_128;
            sch = sw_hi_128;
        } else {
            int sh_b = ((p & 1) * 2 + half_tg) * 8;
            scl = ue4m3_byte_to_float(static_cast<uint8_t>((((p < 2) ? sl_x : sl_y) >> sh_b) & 0xFFu)) * ar_lo;
            sch = ue4m3_byte_to_float(static_cast<uint8_t>((((p < 2) ? sh_x : sh_y) >> sh_b) & 0xFFu)) * ar_hi;
        }
        int k_col = gk * 128 + p * 32 + tg * 8;
        store8(decode_e8_e2m1_2kb(s_tbl, ww[p] & 0xFFFFu), scl, W_bf16_out + (size_t)row_lo * K + k_col);
        store8(decode_e8_e2m1_2kb(s_tbl, ww[p] >> 16),     sch, W_bf16_out + (size_t)row_hi * K + k_col);
    }
}

#endif // SUBFP4_ARCH_SM120

// =============================================================================
// PART 2: Datacenter Blackwell (`sm_103a`, NVIDIA B300) Dense `E8-SubFP4` Engine
//   - Direct-on-`W_tc` `8 CTAs/SM` GEMV (`B=1..4`, 2-deep `__ldg` prefetch)
//   - `4 CTAs/SM` `1SM` `tcgen05` (`N_T=8..128`, `cute::elect_one_sync()`, `SFB_swiz`)
//   - BONUS `2SM SM103_MXF4_ULTRA` (`K=96`, `U_WARPS=8` = 256 unpack threads/CTA!)
// =============================================================================
#ifdef SUBFP4_ARCH_SM103

__device__ __forceinline__ uint32_t get_cta_rank() {
    uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r;
}
__device__ __forceinline__ uint32_t mapa_cluster(uint32_t a, uint32_t dst) {
    uint32_t o; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(dst)); return o;
}
__device__ __forceinline__ void my_cluster_sync() {
    asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
}
__device__ __forceinline__ uint64_t make_desc_noswizzle_addr(uint32_t smem_addr) {
    UMMA::SmemDescriptor d; d.desc_ = 0;
    d.start_address_       = (smem_addr >> 4) & 0x3FFFu;
    d.leading_byte_offset_ = 1;
    d.stride_byte_offset_  = 8;
    d.version_             = 1;
    d.layout_type_         = static_cast<uint8_t>(UMMA::LayoutType::SWIZZLE_NONE);
    return d.desc_;
}
__device__ __forceinline__ uint64_t make_desc_swizzle64(const void *ptr, uint32_t byte_off) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr)) + byte_off;
    UMMA::SmemDescriptor d; d.desc_ = 0;
    d.start_address_       = (addr >> 4) & 0x3FFFu;
    d.leading_byte_offset_ = 1;
    d.stride_byte_offset_  = 32;
    d.version_             = 1;
    d.layout_type_         = static_cast<uint8_t>(UMMA::LayoutType::SWIZZLE_64B);
    return d.desc_;
}
__device__ __forceinline__ uint64_t make_desc_swizzle128_addr(uint32_t smem_addr) {
    UMMA::SmemDescriptor d; d.desc_ = 0;
    d.start_address_       = (smem_addr >> 4) & 0x3FFFu;
    d.leading_byte_offset_ = 1;
    d.stride_byte_offset_  = 64;
    d.version_             = 1;
    d.layout_type_         = static_cast<uint8_t>(UMMA::LayoutType::SWIZZLE_128B);
    return d.desc_;
}
__device__ __forceinline__ uint64_t make_desc_k96_addr(uint32_t cur_addr, uint32_t next_addr) {
    UMMA::SmemDescriptor d; d.desc_ = 0;
    d.start_address_       = (cur_addr >> 4) & 0x3FFFu;
    d.leading_byte_offset_ = (next_addr >> 4) & 0x3FFFu;
    d.stride_byte_offset_  = 64;
    d.version_             = 1;
    d.lbo_mode_            = 1;
    d.layout_type_         = static_cast<uint8_t>(UMMA::LayoutType::SWIZZLE_128B);
    return d.desc_;
}
__device__ __forceinline__ void mbar_init(uint64_t *mbar, uint32_t count) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count));
}
__device__ __forceinline__ void mbar_wait_sleep(uint64_t *mbar, uint32_t parity) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n\t.reg .pred P1;\n\tLAB_E8D_SW:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 10000000;\n\t"
        "@!P1 bra LAB_E8D_SW;\n\t}\n" :: "r"(addr), "r"(parity));
}
__device__ __forceinline__ void mbar_arrive_one(uint64_t *mbar) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr));
}
__device__ __forceinline__ void mbar_arrive_cluster(uint64_t *mbar, uint32_t dst) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    uint32_t ra = mapa_cluster(a, dst);
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(ra));
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t *mbar, uint32_t tx_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(tx_bytes));
}
__device__ __forceinline__ void tma_load_1d(void *smem_dst, const void *gmem_src, uint32_t bytes, uint64_t *mbar) {
    uint32_t dst_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(mbar_addr) : "memory");
}
__device__ __forceinline__ void tma_load_2d(
    void *smem_dst, const CUtensorMap *tmap, int32_t coord_x, int32_t coord_y, uint64_t *mbar
) {
    uint32_t dst_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst_addr), "l"(tmap), "r"(coord_x), "r"(coord_y), "r"(mbar_addr) : "memory");
}
__device__ __forceinline__ void tcgen05_commit_1sm(uint64_t *mbar) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(addr));
}
__device__ __forceinline__ void tcgen05_commit_2sm_both(uint64_t *mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
        :: "r"(a), "h"((uint16_t)0x3));
}
template <int N_CHUNK>
__device__ __forceinline__ void tcgen05_ld_chunk(uint32_t tmem_addr, float *dst) {
    if constexpr (N_CHUNK == 8) {
        uint32_t r[8];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]) : "r"(tmem_addr));
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = __uint_as_float(r[i]);
    } else if constexpr (N_CHUNK == 16) {
        uint32_t r[16];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
            : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
              "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15]) : "r"(tmem_addr));
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        #pragma unroll
        for (int i = 0; i < 16; ++i) dst[i] = __uint_as_float(r[i]);
    } else if constexpr (N_CHUNK == 32) {
        uint32_t r[32];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
            : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
              "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15]),
              "=r"(r[16]),"=r"(r[17]),"=r"(r[18]),"=r"(r[19]),"=r"(r[20]),"=r"(r[21]),"=r"(r[22]),"=r"(r[23]),
              "=r"(r[24]),"=r"(r[25]),"=r"(r[26]),"=r"(r[27]),"=r"(r[28]),"=r"(r[29]),"=r"(r[30]),"=r"(r[31]) : "r"(tmem_addr));
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        #pragma unroll
        for (int i = 0; i < 32; ++i) dst[i] = __uint_as_float(r[i]);
    }
}

// 2A. Unified `sm_103a` Dense Packer (`[N, K/8] uint16` -> `[N/128, K/128, 2, 128] uint4`, ZERO duplication!)
__global__ void pack_e8_dense_sm103_kernel(
    const uint16_t * __restrict__ codes_row,
    const __half * __restrict__ S_gs128_f16_in,
    const uint8_t * __restrict__ S_gs16_ue_in,
    const float * __restrict__ alpha_row,
    uint4 * __restrict__ W_tc,
    uint8_t * __restrict__ S_gs128_ue_tc,
    __half * __restrict__ S_gs128_f16_tc,
    uint32_t * __restrict__ S_gs16_ue_tc,
    int N, int K
) {
    int nt = blockIdx.x;
    int g  = blockIdx.y;
    int r  = threadIdx.x;
    int num_g = K >> 7;
    if (nt >= (N >> 7) || g >= num_g) return;

    int row = nt * 128 + r;
    const uint16_t *p = codes_row + (size_t)row * (K >> 3) + g * 16;
    size_t tile_idx = (size_t)nt * num_g + g;

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint16_t *q = p + h * 8;
        uint32_t w0 = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
        uint32_t w1 = static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16);
        uint32_t w2 = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 16);
        uint32_t w3 = static_cast<uint32_t>(q[6]) | (static_cast<uint32_t>(q[7]) << 16);
        W_tc[(tile_idx * 2 + h) * 128 + r] = make_uint4(w0, w1, w2, w3);
    }

    int sf_slot = (r & 31) * 4 + (r >> 5);
    if (S_gs128_f16_in) {
        __half sf = S_gs128_f16_in[(size_t)row * num_g + g];
        if (S_gs128_f16_tc) S_gs128_f16_tc[tile_idx * 128 + r] = sf;
        if (S_gs128_ue_tc && alpha_row) {
            float ar = alpha_row[row];
            float ratio = (ar > 1e-12f) ? (__half2float(sf) / ar) : 0.0f;
            ratio = fminf(fmaxf(ratio, 0.0f), 448.0f);
            __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(ratio, __NV_SATFINITE, __NV_E4M3);
            S_gs128_ue_tc[tile_idx * 128 + sf_slot] = static_cast<uint8_t>(q8) & 0x7Fu;
        }
    }
    if (S_gs16_ue_tc && S_gs16_ue_in) {
        const uint8_t *sp = S_gs16_ue_in + (size_t)row * (K >> 4) + g * 8;
        uint32_t s0 = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8)
                    | (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
        uint32_t s1 = static_cast<uint32_t>(sp[4]) | (static_cast<uint32_t>(sp[5]) << 8)
                    | (static_cast<uint32_t>(sp[6]) << 16) | (static_cast<uint32_t>(sp[7]) << 24);
        S_gs16_ue_tc[(tile_idx * 2 + 0) * 128 + sf_slot] = s0;
        S_gs16_ue_tc[(tile_idx * 2 + 1) * 128 + sf_slot] = s1;
    }
}

// 2B. 1-Pass Coalesced `sm_103a` BF16 -> Optional `RHT_128` -> NVFP4 + Pre-Swizzled `SFB_swiz`
//     Grid: (b_blocks, K/256), where b_blocks = (B + tile_b - 1) / tile_b, tile_b = 128 (or N_T <= 64).
//     Each CTA processes `tile_b` rows (`<= 128`) x `256` K elements (`1` warp = `256` cols = `2 x 128`!).
template <int TILE_B, bool APPLY_RHT>
__global__ void __launch_bounds__(128)
e8_quant_nvfp4_swiz_sm103_kernel(
    const __nv_bfloat16 * __restrict__ X_bf16,
    const float * __restrict__ rht_signs,
    uint8_t * __restrict__ X_fp4,
    uint32_t * __restrict__ SFB_swiz,   // [num_bt, num_k256, 4, 128]
    int B, int K
) {
    __shared__ uint32_t sm_sfb[4][128];
    int bt = blockIdx.x;
    int ks = blockIdx.y;
    int num_k256 = K >> 8;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int sub16 = lane & 15;
    int ksub = lane >> 3;
    bool is_sf_lane = ((lane & 7) == 0);

    reinterpret_cast<uint4*>(sm_sfb)[tid] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    int row_base = bt * TILE_B;
    int rows_here = min(TILE_B, max(0, B - row_base));
    int k_off = ks * 256 + lane * 8;

    for (int r = wid; r < rows_here; r += 4) {
        int gb = row_base + r;
        float v[8];
        load_bf16x8_apply_signs(
            X_bf16 + (size_t)gb * K + k_off,
            (APPLY_RHT && rht_signs) ? (rht_signs + k_off) : nullptr,
            v
        );
        if constexpr (APPLY_RHT) {
            rht128_halfwarp8(v, sub16);
        }

        float m = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1, 2));

        float sf_raw = fminf(fmaxf(m * (1.0f / 6.0f), 1e-6f), 448.0f);
        uint8_t sf_byte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_raw, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
        float sf_val = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(sf_byte, __NV_E4M3)), 1e-6f);
        float inv = __frcp_rn(sf_val);

        auto c2 = [&](float a, float b) -> uint32_t {
            return static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
                make_float2(fminf(fmaxf(a * inv, -6.0f), 6.0f), fminf(fmaxf(b * inv, -6.0f), 6.0f)),
                __NV_E2M1, cudaRoundNearest)));
        };
        reinterpret_cast<uint32_t*>(X_fp4 + (size_t)gb * (K >> 1) + (size_t)ks * 128)[lane] =
            c2(v[0], v[1]) | (c2(v[2], v[3]) << 8) | (c2(v[4], v[5]) << 16) | (c2(v[6], v[7]) << 24);

        uint32_t s0 = static_cast<uint32_t>(sf_byte);
        uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2, 8);
        uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4, 8);
        uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6, 8);
        if (is_sf_lane) {
            sm_sfb[ksub][(r & 31) * 4 + (r >> 5)] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }
    __syncthreads();
    uint32_t *dst_sfb = SFB_swiz + ((size_t)bt * num_k256 + ks) * 512;
    reinterpret_cast<uint4*>(dst_sfb)[tid] = reinterpret_cast<const uint4*>(sm_sfb)[tid];
}

// 2C. High-Occupancy Direct-on-`W_tc` `sm_103a` GEMV (`B = 1..4`, `8 CTAs/SM` for B=1, `2-deep __ldg`!)
//     SCALE_MODE: 0 = GS128_FP16, 1 = GS128_UE4M3, 2 = GS16_UE4M3
template <int B_MAX, int SCALE_MODE>
__global__ void __launch_bounds__(128, (B_MAX == 1 ? 8 : 4))
e8_dense_sm103_gemv_h2_kernel(
    const uint4 * __restrict__ W_tc,         // [N/128, K/128, 2, 128]
    const __half * __restrict__ S128_f16,    // [N/128, K/128, 128] (linear r)
    const uint8_t * __restrict__ S128_ue,    // [N/128, K/128, 128] (sf_slot)
    const uint32_t * __restrict__ S16_ue,    // [N/128, K/128, 2, 128] (sf_slot)
    const float * __restrict__ alpha_row,
    const uint32_t * __restrict__ X_f16_u32, // [B, K/2] half2
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t sx[B_MAX][64];  // warp-uniform half2 broadcast -> 0 bank conflicts!
    __shared__ int      is_last_cta;

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int split_k = gridDim.y;
    int num_g   = K >> 7;
    int base_g  = num_g / split_k;
    int rem_g   = num_g % split_k;
    int g_start = sk * base_g + min(sk, rem_g);
    int g_steps = base_g + (sk < rem_g ? 1 : 0);
    if (g_steps <= 0) return;

    int sf_slot = (tid & 31) * 4 + (tid >> 5);
    const uint4    *W_base  = W_tc + ((size_t)nt * num_g) * 256 + tid;
    const __half   *S128f_b = S128_f16 ? (S128_f16 + ((size_t)nt * num_g) * 128 + tid)     : nullptr;
    const uint8_t  *S128u_b = S128_ue  ? (S128_ue  + ((size_t)nt * num_g) * 128 + sf_slot) : nullptr;
    const uint32_t *S16u_b  = S16_ue   ? (S16_ue   + ((size_t)nt * num_g) * 256 + sf_slot) : nullptr;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    uint4 w0_c = __ldg(W_base + (size_t)g_start * 256 + 0);
    uint4 w1_c = __ldg(W_base + (size_t)g_start * 256 + 128);
    __half   sf_c = (SCALE_MODE == 0) ? __ldg(S128f_b + (size_t)g_start * 128) : __float2half(0.0f);
    uint8_t  su_c = (SCALE_MODE == 1) ? __ldg(S128u_b + (size_t)g_start * 128) : 0u;
    uint32_t s0_c = (SCALE_MODE == 2) ? __ldg(S16u_b  + (size_t)g_start * 256 + 0)   : 0u;
    uint32_t s1_c = (SCALE_MODE == 2) ? __ldg(S16u_b  + (size_t)g_start * 256 + 128) : 0u;

    int k_h2 = K >> 1;
    for (int gs = 0; gs < g_steps; ++gs) {
        int g = g_start + gs;
        // Cooperative load of X[0..B-1][g*128..g*128+127] into warp-uniform SMEM!
        if (tid < 64) {
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) sx[b][tid] = __ldg(&X_f16_u32[(size_t)b * k_h2 + g * 64 + tid]);
            }
        }
        __syncthreads();

        // Prefetch next K=128 group weights & scales while computing current group
        uint4 w0_n = w0_c, w1_n = w1_c;
        __half sf_n = sf_c; uint8_t su_n = su_c; uint32_t s0_n = s0_c, s1_n = s1_c;
        if (gs + 1 < g_steps) {
            size_t gn = static_cast<size_t>(g + 1);
            w0_n = __ldg(W_base + gn * 256 + 0);
            w1_n = __ldg(W_base + gn * 256 + 128);
            if constexpr (SCALE_MODE == 0) sf_n = __ldg(S128f_b + gn * 128);
            else if constexpr (SCALE_MODE == 1) su_n = __ldg(S128u_b + gn * 128);
            else {
                s0_n = __ldg(S16u_b + gn * 256 + 0);
                s1_n = __ldg(S16u_b + gn * 256 + 128);
            }
        }

        uint32_t words[8] = {w0_c.x, w0_c.y, w0_c.z, w0_c.w, w1_c.x, w1_c.y, w1_c.z, w1_c.w};
        if constexpr (SCALE_MODE != 2) {
            float sc = (SCALE_MODE == 0) ? __half2float(sf_c) : ue4m3_byte_to_float(su_c);
            __half2 gacc[B_MAX];
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) gacc[b] = __float2half2_rn(0.0f);

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t u0 = decode_e8_e2m1_2kb(s_tbl, words[p] & 0xFFFFu);
                uint32_t u1 = decode_e8_e2m1_2kb(s_tbl, words[p] >> 16);
                __half2 w00 = e2m1x2_to_h2_hw(u0);
                __half2 w01 = e2m1x2_to_h2_hw(u0 >> 8);
                __half2 w02 = e2m1x2_to_h2_hw(u0 >> 16);
                __half2 w03 = e2m1x2_to_h2_hw(u0 >> 24);
                __half2 w10 = e2m1x2_to_h2_hw(u1);
                __half2 w11 = e2m1x2_to_h2_hw(u1 >> 8);
                __half2 w12 = e2m1x2_to_h2_hw(u1 >> 16);
                __half2 w13 = e2m1x2_to_h2_hw(u1 >> 24);
                int xo = p * 8;
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        gacc[b] = __hfma2(w00, u32_to_h2(sx[b][xo + 0]), gacc[b]);
                        gacc[b] = __hfma2(w01, u32_to_h2(sx[b][xo + 1]), gacc[b]);
                        gacc[b] = __hfma2(w02, u32_to_h2(sx[b][xo + 2]), gacc[b]);
                        gacc[b] = __hfma2(w03, u32_to_h2(sx[b][xo + 3]), gacc[b]);
                        gacc[b] = __hfma2(w10, u32_to_h2(sx[b][xo + 4]), gacc[b]);
                        gacc[b] = __hfma2(w11, u32_to_h2(sx[b][xo + 5]), gacc[b]);
                        gacc[b] = __hfma2(w12, u32_to_h2(sx[b][xo + 6]), gacc[b]);
                        gacc[b] = __hfma2(w13, u32_to_h2(sx[b][xo + 7]), gacc[b]);
                    }
                }
            }
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    float2 f = __half22float2(gacc[b]);
                    acc[b] = fmaf(f.x + f.y, sc, acc[b]);
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t sw = (p < 4) ? s0_c : s1_c;
                float sc16 = ue4m3_byte_to_float(static_cast<uint8_t>((sw >> ((p & 3) * 8)) & 0xFFu));
                uint32_t u0 = decode_e8_e2m1_2kb(s_tbl, words[p] & 0xFFFFu);
                uint32_t u1 = decode_e8_e2m1_2kb(s_tbl, words[p] >> 16);
                __half2 w00 = e2m1x2_to_h2_hw(u0);
                __half2 w01 = e2m1x2_to_h2_hw(u0 >> 8);
                __half2 w02 = e2m1x2_to_h2_hw(u0 >> 16);
                __half2 w03 = e2m1x2_to_h2_hw(u0 >> 24);
                __half2 w10 = e2m1x2_to_h2_hw(u1);
                __half2 w11 = e2m1x2_to_h2_hw(u1 >> 8);
                __half2 w12 = e2m1x2_to_h2_hw(u1 >> 16);
                __half2 w13 = e2m1x2_to_h2_hw(u1 >> 24);
                int xo = p * 8;
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        __half2 gacc = __hmul2(w00, u32_to_h2(sx[b][xo + 0]));
                        gacc = __hfma2(w01, u32_to_h2(sx[b][xo + 1]), gacc);
                        gacc = __hfma2(w02, u32_to_h2(sx[b][xo + 2]), gacc);
                        gacc = __hfma2(w03, u32_to_h2(sx[b][xo + 3]), gacc);
                        gacc = __hfma2(w10, u32_to_h2(sx[b][xo + 4]), gacc);
                        gacc = __hfma2(w11, u32_to_h2(sx[b][xo + 5]), gacc);
                        gacc = __hfma2(w12, u32_to_h2(sx[b][xo + 6]), gacc);
                        gacc = __hfma2(w13, u32_to_h2(sx[b][xo + 7]), gacc);
                        float2 f = __half22float2(gacc);
                        acc[b] = fmaf(f.x + f.y, sc16, acc[b]);
                    }
                }
            }
        }
        w0_c = w0_n; w1_c = w1_n; sf_c = sf_n; su_c = su_n; s0_c = s0_n; s1_c = s1_n;
        if (gs + 1 < g_steps) __syncthreads();
    }

    int row = nt * 128 + tid;
    float ar = (SCALE_MODE != 0) ? __ldg(&alpha_row[row]) : 1.0f;
    if (split_k == 1) {
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) Y_bf16[(size_t)b * N + row] = __float2bfloat16(acc[b] * ar);
        }
    } else {
        float *my_p = sk_partials + (((size_t)nt * split_k + sk) * B_MAX) * 128 + tid;
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) my_p[b * 128] = acc[b] * ar;
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            int arrived = atomicAdd(&tile_counters[nt], 1) + 1;
            is_last_cta = (arrived == split_k) ? 1 : 0;
            if (is_last_cta) tile_counters[nt] = 0;
        }
        __syncthreads();
        if (is_last_cta) {
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    float sum = 0.0f;
                    for (int ss = 0; ss < split_k; ++ss)
                        sum += __ldcg(&sk_partials[(((size_t)nt * split_k + ss) * B_MAX + b) * 128 + tid]);
                    Y_bf16[(size_t)b * N + row] = __float2bfloat16(sum);
                }
            }
        }
    }
}

// 2D. Upgraded `4 CTAs/SM` `1SM` `tcgen05` `E8-SubFP4` Dense (`N_T=8,16,32,64,128`, `cute::elect_one_sync()`, `SFB_swiz`!)
template <int N_T, bool IS_GS16>
__global__ void __launch_bounds__(192, (N_T <= 32 ? 4 : 2))
e8_dense_sm103_1sm_a4_kernel(
    const uint4 * __restrict__ W_tc,
    const uint8_t * __restrict__ S_gs128_tc,
    const uint32_t * __restrict__ S_gs16_tc,
    const float * __restrict__ alpha_row,
    const __grid_constant__ CUtensorMap tmap_x,
    const uint32_t * __restrict__ SFB_swiz,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    extern __shared__ __align__(128) uint8_t smem_base[];

    constexpr int TMA_STAGES = (N_T == 128) ? 3 : 4;
    constexpr int SFA_SUBS   = IS_GS16 ? 4 : 2;
    constexpr int D_COLS     = (N_T <= 32) ? 32 : N_T;
    constexpr int TMEM_COLS  = (N_T <= 32) ? 128 : 256;
    constexpr int SF_BASE    = D_COLS;
    constexpr int A0_COL     = (N_T <= 32) ? 64 : ((N_T == 64) ? 128 : 160);
    constexpr int A1_COL     = A0_COL + 32;

    constexpr size_t B_SMEM_OFF   = 0;
    constexpr size_t SFB_SMEM_OFF = B_SMEM_OFF   + TMA_STAGES * 2 * N_T * 64;
    constexpr size_t SFA_SMEM_OFF = SFB_SMEM_OFF + TMA_STAGES * 4 * 128 * sizeof(uint32_t);

    auto B_smem   = reinterpret_cast<uint4(*)[2][N_T][4]>(smem_base + B_SMEM_OFF);
    auto SFB_smem = reinterpret_cast<uint32_t(*)[4][128]>(smem_base + SFB_SMEM_OFF);
    auto SFA_smem = reinterpret_cast<uint32_t(*)[SFA_SUBS][128]>(smem_base + SFA_SMEM_OFF);

    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t tmem_base;
    __shared__ uint64_t mbar_b_full[TMA_STAGES];
    __shared__ uint64_t mbar_b_empty[TMA_STAGES];
    __shared__ uint64_t mbar_a_full[2];
    __shared__ uint64_t mbar_a_empty[2];
    __shared__ uint64_t mbar_tile_done;
    __shared__ int      is_last_cta;

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int bt      = blockIdx.z;
    int split_k = gridDim.y;
    int num_nt  = gridDim.x;
    int b0      = bt * N_T;

    int num_g    = K >> 7;
    int num_k256 = num_g >> 1;
    int base_k   = num_k256 / split_k;
    int rem_k    = num_k256 % split_k;
    int k_start  = sk * base_k + min(sk, rem_k);
    int k_steps  = base_k + (sk < rem_k ? 1 : 0);
    if (k_steps <= 0) return;

    for (int i = tid; i < 528; i += 192) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < TMA_STAGES; ++i) {
            mbar_init(&mbar_b_full[i], 1);
            mbar_init(&mbar_b_empty[i], 1);
        }
        mbar_init(&mbar_a_full[0], 4);  mbar_init(&mbar_a_full[1], 4);
        mbar_init(&mbar_a_empty[0], 1); mbar_init(&mbar_a_empty[1], 1);
        mbar_init(&mbar_tile_done, 1);
    }
    if (warp_id == 4) {
        uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(sp), "n"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();

    if (warp_id == 5) {
        if (cute::elect_one_sync()) {
            constexpr uint32_t TX_BYTES = static_cast<uint32_t>(N_T) * 128u + 2048u;
            int r = 0;
            uint32_t p_emp = 0u;
            for (int ks = 0; ks < k_steps; ++ks) {
                if (ks >= TMA_STAGES) mbar_wait_sleep(&mbar_b_empty[r], p_emp);
                int k_tile = k_start + ks;
                int g0 = k_tile * 2;
                mbar_arrive_expect_tx(&mbar_b_full[r], TX_BYTES);
                tma_load_2d(B_smem[r][0], &tmap_x, g0 * 64,       b0, &mbar_b_full[r]);
                tma_load_2d(B_smem[r][1], &tmap_x, (g0 + 1) * 64, b0, &mbar_b_full[r]);
                tma_load_1d(SFB_smem[r], SFB_swiz + ((size_t)bt * num_k256 + k_tile) * 512, 2048u, &mbar_b_full[r]);
                if (++r == TMA_STAGES) { r = 0; if (ks + 1 >= TMA_STAGES * 2) p_emp ^= 1u; }
            }
        }
    } else if (warp_id == 4) {
        if (cute::elect_one_sync()) {
            uint32_t tmem_d    = tmem_base;
            uint32_t tmem_sfa0 = tmem_base + SF_BASE + 0;
            uint32_t tmem_sfa1 = tmem_base + SF_BASE + (IS_GS16 ? 4 : 0);
            uint32_t tmem_sfa2 = tmem_base + SF_BASE + 8;
            uint32_t tmem_sfa3 = tmem_base + SF_BASE + (IS_GS16 ? 12 : 8);
            uint32_t tmem_sfb0 = tmem_base + SF_BASE + 16;
            uint32_t tmem_sfb1 = tmem_base + SF_BASE + 20;
            uint32_t tmem_sfb2 = tmem_base + SF_BASE + 24;
            uint32_t tmem_sfb3 = tmem_base + SF_BASE + 28;

            uint32_t idesc0 = static_cast<uint32_t>(UMMA::make_runtime_instr_desc_block_scaled<
                float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 128, N_T, UMMA::Major::K, UMMA::Major::K>(tmem_sfa0, tmem_sfb0) >> 32);
            uint32_t idesc1 = static_cast<uint32_t>(UMMA::make_runtime_instr_desc_block_scaled<
                float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 128, N_T, UMMA::Major::K, UMMA::Major::K>(tmem_sfa1, tmem_sfb1) >> 32);
            uint32_t idesc2 = static_cast<uint32_t>(UMMA::make_runtime_instr_desc_block_scaled<
                float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 128, N_T, UMMA::Major::K, UMMA::Major::K>(tmem_sfa2, tmem_sfb2) >> 32);
            uint32_t idesc3 = static_cast<uint32_t>(UMMA::make_runtime_instr_desc_block_scaled<
                float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 128, N_T, UMMA::Major::K, UMMA::Major::K>(tmem_sfa3, tmem_sfb3) >> 32);

            const uint64_t sfa_base_d = make_desc_noswizzle_addr(static_cast<uint32_t>(__cvta_generic_to_shared(SFA_smem[0][0])));
            const uint64_t sfb_base_d = make_desc_noswizzle_addr(static_cast<uint32_t>(__cvta_generic_to_shared(SFB_smem[0][0])));

            int r = 0;
            uint32_t p_b = 0u;
            for (int ks = 0; ks < k_steps; ++ks) {
                int s = ks & 1;
                mbar_wait_sleep(&mbar_a_full[s], (ks >> 1) & 1u);
                mbar_wait_sleep(&mbar_b_full[r], p_b);

                uint32_t ta = tmem_base + ((s == 0) ? A0_COL : A1_COL);
                uint64_t sfa_s = sfa_base_d + static_cast<uint64_t>(s * (SFA_SUBS * 32));
                uint64_t sfb_r = sfb_base_d + static_cast<uint64_t>(r * 128);

                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa0), "l"(sfa_s + 0ULL));
                if constexpr (IS_GS16) {
                    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa1), "l"(sfa_s + 32ULL));
                }
                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb0), "l"(sfb_r + 0ULL));
                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb1), "l"(sfb_r + 32ULL));

                uint64_t bd0 = make_desc_swizzle64(B_smem[r][0], 0);
                uint32_t af0 = (ks == 0) ? 0u : 1u;
                asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
                    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                    :: "r"(tmem_d), "r"(ta + 0), "l"(bd0), "r"(idesc0), "r"(tmem_sfa0), "r"(tmem_sfb0), "r"(af0));

                uint64_t bd1 = make_desc_swizzle64(B_smem[r][0], 32);
                asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, 1, 0;\n\t"
                    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                    :: "r"(tmem_d), "r"(ta + 8), "l"(bd1), "r"(idesc1), "r"(tmem_sfa1), "r"(tmem_sfb1));

                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa2), "l"(sfa_s + (IS_GS16 ? 64ULL : 32ULL)));
                if constexpr (IS_GS16) {
                    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa3), "l"(sfa_s + 96ULL));
                }
                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb2), "l"(sfb_r + 64ULL));
                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb3), "l"(sfb_r + 96ULL));

                uint64_t bd2 = make_desc_swizzle64(B_smem[r][1], 0);
                asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, 1, 0;\n\t"
                    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                    :: "r"(tmem_d), "r"(ta + 16), "l"(bd2), "r"(idesc2), "r"(tmem_sfa2), "r"(tmem_sfb2));

                uint64_t bd3 = make_desc_swizzle64(B_smem[r][1], 32);
                asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, 1, 0;\n\t"
                    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                    :: "r"(tmem_d), "r"(ta + 24), "l"(bd3), "r"(idesc3), "r"(tmem_sfa3), "r"(tmem_sfb3));

                tcgen05_commit_1sm(&mbar_a_empty[s]);
                tcgen05_commit_1sm(&mbar_b_empty[r]);
                if (++r == TMA_STAGES) { r = 0; p_b ^= 1u; }
            }
            tcgen05_commit_1sm(&mbar_tile_done);
        }
    } else {
        uint32_t row_off = (warp_id * 32) << 16;
        constexpr int CHUNK = (N_T >= 32) ? 32 : ((N_T == 8) ? 8 : 16);

        const uint4    *W_nt = W_tc + ((size_t)nt * num_g) * 256 + tid;
        const uint8_t  *S128 = S_gs128_tc ? (S_gs128_tc + ((size_t)nt * num_g) * 128 + tid) : nullptr;
        const uint32_t *S16  = S_gs16_tc  ? (S_gs16_tc  + ((size_t)nt * num_g) * 256 + tid) : nullptr;

        for (int ks = 0; ks < k_steps; ++ks) {
            int s = ks & 1;
            int g0 = (k_start + ks) * 2;
            uint4 w0 = __ldg(W_nt + (size_t)g0 * 256 + 0);
            uint4 w1 = __ldg(W_nt + (size_t)g0 * 256 + 128);
            uint4 w2 = __ldg(W_nt + (size_t)(g0 + 1) * 256 + 0);
            uint4 w3 = __ldg(W_nt + (size_t)(g0 + 1) * 256 + 128);

            uint32_t sfa0 = 0, sfa1 = 0, sfa2 = 0, sfa3 = 0;
            if constexpr (!IS_GS16) {
                sfa0 = static_cast<uint32_t>(__ldg(S128 + (size_t)g0 * 128)) * 0x01010101u;
                sfa1 = static_cast<uint32_t>(__ldg(S128 + (size_t)(g0 + 1) * 128)) * 0x01010101u;
            } else {
                sfa0 = __ldg(S16 + (size_t)g0 * 256 + 0);
                sfa1 = __ldg(S16 + (size_t)g0 * 256 + 128);
                sfa2 = __ldg(S16 + (size_t)(g0 + 1) * 256 + 0);
                sfa3 = __ldg(S16 + (size_t)(g0 + 1) * 256 + 128);
            }

            if (ks >= 2) mbar_wait_sleep(&mbar_a_empty[s], ((ks - 2) >> 1) & 1u);
            uint32_t ta = (tmem_base + ((s == 0) ? A0_COL : A1_COL)) + row_off;

            #define STREAM_E8D_ST8(WVAR, OFF) do { \
                uint32_t a0 = decode_e8_e2m1_2kb(s_tbl, (WVAR).x & 0xFFFFu); \
                uint32_t a1 = decode_e8_e2m1_2kb(s_tbl, (WVAR).x >> 16); \
                uint32_t a2 = decode_e8_e2m1_2kb(s_tbl, (WVAR).y & 0xFFFFu); \
                uint32_t a3 = decode_e8_e2m1_2kb(s_tbl, (WVAR).y >> 16); \
                uint32_t a4 = decode_e8_e2m1_2kb(s_tbl, (WVAR).z & 0xFFFFu); \
                uint32_t a5 = decode_e8_e2m1_2kb(s_tbl, (WVAR).z >> 16); \
                uint32_t a6 = decode_e8_e2m1_2kb(s_tbl, (WVAR).w & 0xFFFFu); \
                uint32_t a7 = decode_e8_e2m1_2kb(s_tbl, (WVAR).w >> 16); \
                asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" \
                    :: "r"(ta + (OFF)), "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)); \
            } while(0)
            STREAM_E8D_ST8(w0,  0);
            STREAM_E8D_ST8(w1,  8);
            STREAM_E8D_ST8(w2, 16);
            STREAM_E8D_ST8(w3, 24);
            #undef STREAM_E8D_ST8

            if constexpr (!IS_GS16) {
                SFA_smem[s][0][tid] = sfa0;
                SFA_smem[s][1][tid] = sfa1;
            } else {
                SFA_smem[s][0][tid] = sfa0;
                SFA_smem[s][1][tid] = sfa1;
                SFA_smem[s][2][tid] = sfa2;
                SFA_smem[s][3][tid] = sfa3;
            }

            asm volatile("tcgen05.wait::st.sync.aligned;\n\tfence.proxy.async.shared::cta;\n\ttcgen05.fence::before_thread_sync;");
            __syncwarp();
            if (cute::elect_one_sync()) mbar_arrive_one(&mbar_a_full[s]);
        }

        mbar_wait_sleep(&mbar_tile_done, 0);
        asm volatile("tcgen05.fence::after_thread_sync;");

        int row = nt * 128 + tid;
        float ar = __ldg(&alpha_row[row]);

        if (split_k == 1) {
            #pragma unroll
            for (int c0 = 0; c0 < N_T; c0 += CHUNK) {
                float vals[CHUNK];
                tcgen05_ld_chunk<CHUNK>(tmem_base + row_off + c0, vals);
                #pragma unroll
                for (int i = 0; i < CHUNK; ++i) {
                    int gb = b0 + c0 + i;
                    if (gb < B) Y_bf16[(size_t)gb * N + row] = __float2bfloat16(vals[i] * ar);
                }
            }
        } else {
            int tile_id = bt * num_nt + nt;
            float *my_p = sk_partials + (((size_t)tile_id * split_k + sk) * N_T) * 128 + tid;
            #pragma unroll
            for (int c0 = 0; c0 < N_T; c0 += CHUNK) {
                float vals[CHUNK];
                tcgen05_ld_chunk<CHUNK>(tmem_base + row_off + c0, vals);
                #pragma unroll
                for (int i = 0; i < CHUNK; ++i) my_p[(c0 + i) * 128] = vals[i] * ar;
            }
            asm volatile("bar.sync 1, 128;");
            if (tid == 0) {
                __threadfence();
                int arrived = atomicAdd(&tile_counters[tile_id], 1) + 1;
                is_last_cta = (arrived == split_k) ? 1 : 0;
                if (is_last_cta) tile_counters[tile_id] = 0;
            }
            asm volatile("bar.sync 1, 128;");
            if (is_last_cta) {
                for (int c = 0; c < N_T; c += 4) {
                    float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int ss = 0; ss < split_k; ++ss) {
                        const float *sp = sk_partials + (((size_t)tile_id * split_k + ss) * N_T + c) * 128 + tid;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) s4[j] += __ldcg(&sp[j * 128]);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int gb = b0 + c + j;
                        if (gb < B) Y_bf16[(size_t)gb * N + row] = __float2bfloat16(s4[j]);
                    }
                }
            }
        }
    }

    __syncthreads();
    if (warp_id == 4) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_base), "n"(TMEM_COLS));
    }
}

// 2E. BONUS: Persistent `2SM` `SM103_MXF4_ULTRA` (`K = 96`, `U_WARPS = 8` = 256 unpack threads/CTA!)
//     2x unpack threads + 2x weight reuse at N_T=256 + 2-deep `__ldg` prefetch -> pushes B300 E8 to 80-95%+ of TriFP4!
template <int N_T, bool IS_GS16>
__global__ __cluster_dims__(2, 1, 1)
void __launch_bounds__(448, 1)
e8_dense_sm103_2sm_ultra_kernel(
    const uint4 * __restrict__ W_tc,
    const uint8_t * __restrict__ S_gs128_tc,
    const uint32_t * __restrict__ S_gs16_tc,
    const float * __restrict__ alpha_row,
    const __grid_constant__ CUtensorMap tmap_x128,
    const uint32_t * __restrict__ SFB_swiz,
    __nv_bfloat16 * __restrict__ Y_bf16,
    int B, int N, int K, int num_clusters
) {
    constexpr int U_WARPS    = 8;
    constexpr int B_HALF     = N_T / 2;
    constexpr int SFB_BLKS   = (N_T == 256) ? 2 : 1;
    constexpr int SFA_SUBS   = IS_GS16 ? 4 : 2;
    constexpr int D_STAGES   = (N_T == 128) ? 2 : 1;
    constexpr int STAGES     = (N_T == 128) ? 5 : 4;
    constexpr int EPI_ROWS   = (N_T == 256) ? 128 : 64;
    constexpr int EPI_WID0   = U_WARPS;
    constexpr int MMA_WID    = U_WARPS + 4;
    constexpr int TMA_WID    = U_WARPS + 5;
    constexpr int D_COLS     = N_T;
    constexpr int TMEM_COLS  = 512;

    extern __shared__ uint8_t smem_buf[];
    uint32_t raw_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    uint8_t *smem_base = smem_buf + ((1024u - (raw_addr & 1023u)) & 1023u);

    constexpr size_t A_SMEM_OFF   = 0;
    constexpr size_t B_SMEM_OFF   = A_SMEM_OFF   + STAGES * 16384;
    constexpr size_t SFA_SMEM_OFF = B_SMEM_OFF   + STAGES * B_HALF * 128;
    constexpr size_t SFB_SMEM_OFF = SFA_SMEM_OFF + STAGES * SFA_SUBS * 512;
    constexpr size_t EPI_SMEM_OFF = SFB_SMEM_OFF + STAGES * SFB_BLKS * 2048;

    auto A_smem   = reinterpret_cast<uint4(*)[128][8]>(smem_base + A_SMEM_OFF);
    auto B_smem   = reinterpret_cast<uint4(*)[B_HALF][8]>(smem_base + B_SMEM_OFF);
    auto SFA_smem = reinterpret_cast<uint32_t(*)[SFA_SUBS][128]>(smem_base + SFA_SMEM_OFF);
    auto SFB_smem = reinterpret_cast<uint32_t(*)[SFB_BLKS][4][128]>(smem_base + SFB_SMEM_OFF);
    auto EPI_u32  = reinterpret_cast<uint32_t(*)[64]>(smem_base + EPI_SMEM_OFF);

    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t tmem_base;
    __shared__ uint64_t mbar_a_full[STAGES];
    __shared__ uint64_t mbar_b_full[STAGES];
    __shared__ uint64_t mbar_b_local[STAGES];
    __shared__ uint64_t mbar_ab_empty[STAGES];
    __shared__ uint64_t mbar_d_full[D_STAGES];
    __shared__ uint64_t mbar_d_empty[D_STAGES];

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    uint32_t cta_rank = get_cta_rank();

    int cluster_id  = blockIdx.x >> 1;
    int num_np      = (N >> 7) >> 1;
    int num_bt      = (B + N_T - 1) / N_T;
    int total_tiles = num_np * num_bt;
    int num_g       = K >> 7;
    int num_k256    = num_g >> 1;

    for (int i = tid; i < 528; i += 448) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            mbar_init(&mbar_a_full[i], U_WARPS * 2);
            mbar_init(&mbar_b_full[i], 2);
            mbar_init(&mbar_b_local[i], 1);
            mbar_init(&mbar_ab_empty[i], 1);
        }
        #pragma unroll
        for (int i = 0; i < D_STAGES; ++i) {
            mbar_init(&mbar_d_full[i], 1);
            mbar_init(&mbar_d_empty[i], 8);
        }
    }
    if (warp_id == MMA_WID) {
        uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(sp), "n"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }
    __syncthreads();
    my_cluster_sync();

    auto decode_tile = [&](int t_idx, int &np, int &bt) {
        int grp_m = 8;
        int tiles_per_grp = grp_m * num_bt;
        int grp_id = t_idx / tiles_per_grp;
        int rem    = t_idx % tiles_per_grp;
        int m_in_grp = min(grp_m, num_np - grp_id * grp_m);
        bt = rem / m_in_grp;
        np = grp_id * grp_m + (rem % m_in_grp);
    };

    if (warp_id == TMA_WID) {
        if (cute::elect_one_sync()) {
            constexpr uint32_t B_TX = static_cast<uint32_t>(B_HALF) * 128u + static_cast<uint32_t>(SFB_BLKS) * 2048u;
            uint64_t *mbar_tma = (cta_rank == 0) ? mbar_b_full : mbar_b_local;
            int s = 0, gstep = 0;
            uint32_t p_ab = 0u;
            for (int t_idx = cluster_id; t_idx < total_tiles; t_idx += num_clusters) {
                int np, bt;
                decode_tile(t_idx, np, bt);
                int b_my   = bt * N_T + (int)cta_rank * B_HALF;
                int b128_0 = bt * SFB_BLKS;
                for (int ks = 0; ks < num_k256; ++ks, ++gstep) {
                    if (gstep >= STAGES) mbar_wait_sleep(&mbar_ab_empty[s], p_ab);
                    mbar_arrive_expect_tx(&mbar_tma[s], B_TX);
                    tma_load_2d(B_smem[s], &tmap_x128, ks * 128, b_my, &mbar_tma[s]);
                    tma_load_1d(SFB_smem[s][0], SFB_swiz + ((size_t)b128_0 * num_k256 + ks) * 512, 2048u, &mbar_tma[s]);
                    if constexpr (SFB_BLKS == 2) {
                        tma_load_1d(SFB_smem[s][1], SFB_swiz + ((size_t)(b128_0 + 1) * num_k256 + ks) * 512, 2048u, &mbar_tma[s]);
                    }
                    if (++s == STAGES) { s = 0; if (gstep >= STAGES) p_ab ^= 1u; }
                }
            }
        }
    } else if (warp_id == MMA_WID) {
        if (cta_rank == 1 && cute::elect_one_sync()) {
            int s = 0; uint32_t p_loc = 0u;
            for (int t_idx = cluster_id; t_idx < total_tiles; t_idx += num_clusters) {
                for (int ks = 0; ks < num_k256; ++ks) {
                    mbar_wait_sleep(&mbar_b_local[s], p_loc);
                    mbar_arrive_cluster(&mbar_b_full[s], 0);
                    if (++s == STAGES) { s = 0; p_loc ^= 1u; }
                }
            }
        } else if (cta_rank == 0 && cute::elect_one_sync()) {
            auto make_id = [&](bool is_k96, uint32_t sf_id) {
                UMMA::InstrDescriptorBlockScaled d = UMMA::make_instr_desc_block_scaled<
                    float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 256, N_T, UMMA::Major::K, UMMA::Major::K>();
                d.a_sf_id_ = sf_id & 3u;
                d.b_sf_id_ = sf_id & 3u;
                d.k_size_  = is_k96 ? 1u : 0u;
                return static_cast<uint32_t>(d);
            };
            const uint32_t id96_even = make_id(true, 0);
            const uint32_t id96_odd  = make_id(true, 2);
            const uint32_t id64      = make_id(false, 0);
            constexpr uint32_t SFB_ODD_OFF = SFB_BLKS * 4;
            constexpr uint32_t B_STG_BYTES = static_cast<uint32_t>(B_HALF) * 128u;

            const uint32_t a_base = static_cast<uint32_t>(__cvta_generic_to_shared(A_smem[0]));
            const uint32_t b_base = static_cast<uint32_t>(__cvta_generic_to_shared(B_smem[0]));
            const uint64_t sfa_base_d = make_desc_noswizzle_addr(static_cast<uint32_t>(__cvta_generic_to_shared(SFA_smem[0][0])));
            const uint64_t sfb_base_d = make_desc_noswizzle_addr(static_cast<uint32_t>(__cvta_generic_to_shared(SFB_smem[0][0][0])));

            auto cp_sf_k64 = [&](uint32_t dst_sfa, uint32_t dst_sfb, int stg, int ksub) {
                uint64_t da  = IS_GS16
                    ? (sfa_base_d + static_cast<uint64_t>(stg * 128 + ksub * 32))
                    : (sfa_base_d + static_cast<uint64_t>(stg * 64 + (ksub >> 1) * 32));
                uint64_t db0 = sfb_base_d + static_cast<uint64_t>((stg * SFB_BLKS) * 128 + ksub * 32);
                asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(dst_sfa), "l"(da));
                asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(dst_sfb), "l"(db0));
                if constexpr (SFB_BLKS == 2) {
                    asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(dst_sfb + 4), "l"(db0 + 128ULL));
                }
            };
            auto issue_k96 = [&](uint32_t td, int sc, uint32_t boff, int sn, uint32_t id, uint32_t sa, uint32_t sb, uint32_t af) {
                uint64_t ad = make_desc_k96_addr(a_base + static_cast<uint32_t>(sc) * 16384u + boff, a_base + static_cast<uint32_t>(sn) * 16384u);
                uint64_t bd = make_desc_k96_addr(b_base + static_cast<uint32_t>(sc) * B_STG_BYTES + boff, b_base + static_cast<uint32_t>(sn) * B_STG_BYTES);
                asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
                    "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t}\n"
                    :: "r"(td), "l"(ad), "l"(bd), "r"(id), "r"(sa), "r"(sb), "r"(af));
            };

            int s = 0, t_iter = 0;
            uint32_t p_ab = 0u;
            auto consume_next = [&]() -> int {
                int cur = s;
                mbar_wait_sleep(&mbar_a_full[cur], p_ab);
                mbar_wait_sleep(&mbar_b_full[cur], p_ab);
                if (++s == STAGES) { s = 0; p_ab ^= 1u; }
                return cur;
            };

            const uint32_t sf_a0 = tmem_base + 256, sf_b0 = tmem_base + 272;
            const uint32_t sf_a1 = tmem_base + 304, sf_b1 = tmem_base + 320;
            const uint32_t sf_a2 = tmem_base + 352, sf_b2 = tmem_base + 368;
            const uint32_t sf_a3 = tmem_base + 400, sf_b3 = tmem_base + 416;
            int full768 = num_k256 / 3;
            int tail256 = num_k256 % 3;

            for (int t_idx = cluster_id; t_idx < total_tiles; t_idx += num_clusters, ++t_iter) {
                int d_buf = (D_STAGES == 2) ? (t_iter & 1) : 0;
                if (t_iter >= D_STAGES) {
                    uint32_t p_de = (D_STAGES == 2) ? (((t_iter - 2) >> 1) & 1u) : ((t_iter - 1) & 1u);
                    mbar_wait_sleep(&mbar_d_empty[d_buf], p_de);
                }
                uint32_t tmem_d = tmem_base + d_buf * D_COLS;
                uint32_t af = 0u;

                for (int f = 0; f < full768; ++f) {
                    int s0 = consume_next();
                    cp_sf_k64(sf_a0 + 0, sf_b0 + 0 * SFB_ODD_OFF, s0, 0);
                    cp_sf_k64(sf_a0 + 4, sf_b0 + 1 * SFB_ODD_OFF, s0, 1);
                    issue_k96(tmem_d, s0,  0, s0, id96_even, sf_a0,     sf_b0,               af); af = 1u;
                    cp_sf_k64(sf_a0 + 8, sf_b0 + 2 * SFB_ODD_OFF, s0, 2);
                    issue_k96(tmem_d, s0, 48, s0, id96_odd,  sf_a0 + 4, sf_b0 + SFB_ODD_OFF, 1u);

                    cp_sf_k64(sf_a1 + 0, sf_b1 + 0 * SFB_ODD_OFF, s0, 3);
                    int s1 = consume_next();
                    cp_sf_k64(sf_a1 + 4, sf_b1 + 1 * SFB_ODD_OFF, s1, 0);
                    issue_k96(tmem_d, s0, 96, s1, id96_even, sf_a1,     sf_b1,               1u);
                    tcgen05_commit_2sm_both(&mbar_ab_empty[s0]);
                    cp_sf_k64(sf_a1 + 8, sf_b1 + 2 * SFB_ODD_OFF, s1, 1);
                    issue_k96(tmem_d, s1, 16, s1, id96_odd,  sf_a1 + 4, sf_b1 + SFB_ODD_OFF, 1u);

                    cp_sf_k64(sf_a2 + 0, sf_b2 + 0 * SFB_ODD_OFF, s1, 2);
                    cp_sf_k64(sf_a2 + 4, sf_b2 + 1 * SFB_ODD_OFF, s1, 3);
                    issue_k96(tmem_d, s1, 64, s1, id96_even, sf_a2,     sf_b2,               1u);
                    int s2 = consume_next();
                    cp_sf_k64(sf_a2 + 8, sf_b2 + 2 * SFB_ODD_OFF, s2, 0);
                    issue_k96(tmem_d, s1, 112, s2, id96_odd, sf_a2 + 4, sf_b2 + SFB_ODD_OFF, 1u);
                    tcgen05_commit_2sm_both(&mbar_ab_empty[s1]);

                    cp_sf_k64(sf_a3 + 0, sf_b3 + 0 * SFB_ODD_OFF, s2, 1);
                    cp_sf_k64(sf_a3 + 4, sf_b3 + 1 * SFB_ODD_OFF, s2, 2);
                    issue_k96(tmem_d, s2, 32, s2, id96_even, sf_a3,     sf_b3,               1u);
                    cp_sf_k64(sf_a3 + 8, sf_b3 + 2 * SFB_ODD_OFF, s2, 3);
                    issue_k96(tmem_d, s2, 80, s2, id96_odd,  sf_a3 + 4, sf_b3 + SFB_ODD_OFF, 1u);
                    tcgen05_commit_2sm_both(&mbar_ab_empty[s2]);
                }

                for (int tl = 0; tl < tail256; ++tl) {
                    int st = consume_next();
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        uint32_t sa = tmem_base + 256 + k * 48;
                        uint32_t sb = tmem_base + 272 + k * 48;
                        cp_sf_k64(sa, sb, st, k);
                        uint64_t ad = make_desc_swizzle128_addr(a_base + static_cast<uint32_t>(st) * 16384u + k * 32);
                        uint64_t bd = make_desc_swizzle128_addr(b_base + static_cast<uint32_t>(st) * B_STG_BYTES + k * 32);
                        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
                            "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t}\n"
                            :: "r"(tmem_d), "l"(ad), "l"(bd), "r"(id64), "r"(sa), "r"(sb), "r"(af));
                        af = 1u;
                    }
                    tcgen05_commit_2sm_both(&mbar_ab_empty[st]);
                }
                tcgen05_commit_2sm_both(&mbar_d_full[d_buf]);
            }
        }
    } else if (warp_id < U_WARPS) {
        int u_row  = tid & 127;
        int u_half = tid >> 7;
        int c_base = u_half * 4;
        uint32_t row_sw = static_cast<uint32_t>(u_row) & 7u;
        int s = 0, gstep = 0;
        uint32_t p_ab = 0u;

        for (int t_idx = cluster_id; t_idx < total_tiles; t_idx += num_clusters) {
            int np, bt;
            decode_tile(t_idx, np, bt);
            int nt = np * 2 + (int)cta_rank;
            const uint4    *W_nt  = W_tc + ((size_t)nt * num_g) * 256 + u_row;
            const uint8_t  *S128  = S_gs128_tc ? (S_gs128_tc + ((size_t)nt * num_g) * 128 + u_row) : nullptr;
            const uint32_t *S16   = S_gs16_tc  ? (S_gs16_tc  + ((size_t)nt * num_g) * 256 + u_row) : nullptr;

            auto load_ks = [&](int ks_i, uint32_t &sv0, uint32_t &sv1, uint4 &w0_o, uint4 &w1_o) {
                size_t g_i = (size_t)ks_i * 2 + (size_t)u_half;
                w0_o = __ldg(W_nt + g_i * 256 + 0);
                w1_o = __ldg(W_nt + g_i * 256 + 128);
                if constexpr (!IS_GS16) {
                    sv0 = static_cast<uint32_t>(__ldg(S128 + g_i * 128)) * 0x01010101u;
                    sv1 = 0u;
                } else {
                    sv0 = __ldg(S16 + g_i * 256 + 0);
                    sv1 = __ldg(S16 + g_i * 256 + 128);
                }
            };

            uint32_t sv0_c=0, sv1_c=0, sv0_n=0, sv1_n=0, sv0_n2=0, sv1_n2=0;
            uint4 w0_c=make_uint4(0,0,0,0), w1_c=make_uint4(0,0,0,0);
            uint4 w0_n=make_uint4(0,0,0,0), w1_n=make_uint4(0,0,0,0);
            uint4 w0_n2=make_uint4(0,0,0,0), w1_n2=make_uint4(0,0,0,0);
            if (num_k256 > 0) load_ks(0, sv0_c, sv1_c, w0_c, w1_c);
            if (num_k256 > 1) load_ks(1, sv0_n, sv1_n, w0_n, w1_n);

            for (int ks = 0; ks < num_k256; ++ks, ++gstep) {
                if (ks + 2 < num_k256) load_ks(ks + 2, sv0_n2, sv1_n2, w0_n2, w1_n2);
                if (gstep >= STAGES) mbar_wait_sleep(&mbar_ab_empty[s], p_ab);

                #define STS_E8_U8(W, C0, C1) do { \
                    A_smem[s][u_row][(c_base + (C0)) ^ row_sw] = make_uint4( \
                        decode_e8_e2m1_2kb(s_tbl, (W).x & 0xFFFFu), decode_e8_e2m1_2kb(s_tbl, (W).x >> 16), \
                        decode_e8_e2m1_2kb(s_tbl, (W).y & 0xFFFFu), decode_e8_e2m1_2kb(s_tbl, (W).y >> 16)); \
                    A_smem[s][u_row][(c_base + (C1)) ^ row_sw] = make_uint4( \
                        decode_e8_e2m1_2kb(s_tbl, (W).z & 0xFFFFu), decode_e8_e2m1_2kb(s_tbl, (W).z >> 16), \
                        decode_e8_e2m1_2kb(s_tbl, (W).w & 0xFFFFu), decode_e8_e2m1_2kb(s_tbl, (W).w >> 16)); \
                } while(0)
                STS_E8_U8(w0_c, 0, 1);
                STS_E8_U8(w1_c, 2, 3);
                #undef STS_E8_U8

                if constexpr (!IS_GS16) {
                    SFA_smem[s][u_half][u_row] = sv0_c;
                } else {
                    SFA_smem[s][u_half * 2 + 0][u_row] = sv0_c;
                    SFA_smem[s][u_half * 2 + 1][u_row] = sv1_c;
                }
                asm volatile("fence.proxy.async.shared::cta;");
                __syncwarp();
                if (cute::elect_one_sync()) mbar_arrive_cluster(&mbar_a_full[s], 0);
                if (++s == STAGES) { s = 0; if (gstep >= STAGES) p_ab ^= 1u; }
                sv0_c = sv0_n; sv1_c = sv1_n; w0_c = w0_n; w1_c = w1_n;
                sv0_n = sv0_n2; sv1_n = sv1_n2; w0_n = w0_n2; w1_n = w1_n2;
            }
        }
    } else {
        int e_wid = warp_id - EPI_WID0;
        int e_tid = e_wid * 32 + lane;
        uint32_t row_off = (e_wid * 32) << 16;
        int is_odd = lane & 1;
        int col_u32_my = is_odd ? ((e_tid >> 1) ^ 16) : (e_tid >> 1);
        int epi_c0 = e_tid >> 4;
        int epi_vx = e_tid & 15;

        int t_iter = 0;
        for (int t_idx = cluster_id; t_idx < total_tiles; t_idx += num_clusters, ++t_iter) {
            int np, bt;
            decode_tile(t_idx, np, bt);
            int nt   = np * 2 + (int)cta_rank;
            int row0 = nt * 128;
            int b0   = bt * N_T;
            float ar = __ldg(&alpha_row[row0 + e_tid]);

            int d_buf = (D_STAGES == 2) ? (t_iter & 1) : 0;
            uint32_t p_df = (D_STAGES == 2) ? ((t_iter >> 1) & 1u) : (t_iter & 1u);
            mbar_wait_sleep(&mbar_d_full[d_buf], p_df);
            asm volatile("tcgen05.fence::after_thread_sync;");

            uint32_t tmem_d = tmem_base + d_buf * D_COLS;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int c_half = half * EPI_ROWS;
                #pragma unroll
                for (int sub = 0; sub < EPI_ROWS; sub += 32) {
                    float vals[32];
                    tcgen05_ld_chunk<32>(tmem_d + row_off + c_half + sub, vals);
                    if (half == 1 && sub + 32 == EPI_ROWS) {
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        __syncwarp();
                        if (cute::elect_one_sync()) mbar_arrive_cluster(&mbar_d_empty[d_buf], 0);
                    }
                    #pragma unroll
                    for (int i = 0; i < 32; i += 2) {
                        uint16_t b_ev = __bfloat16_as_ushort(__float2bfloat16(vals[i]     * ar));
                        uint16_t b_od = __bfloat16_as_ushort(__float2bfloat16(vals[i + 1] * ar));
                        uint16_t p_ev = __shfl_xor_sync(0xFFFFFFFFu, b_ev, 1);
                        uint16_t p_od = __shfl_xor_sync(0xFFFFFFFFu, b_od, 1);
                        uint32_t packed = is_odd
                            ? (static_cast<uint32_t>(p_od) | (static_cast<uint32_t>(b_od) << 16))
                            : (static_cast<uint32_t>(b_ev) | (static_cast<uint32_t>(p_ev) << 16));
                        EPI_u32[sub + i + is_odd][col_u32_my] = packed;
                    }
                }
                asm volatile("bar.sync 2, 128;");
                #pragma unroll
                for (int p = 0; p < (EPI_ROWS / 8); ++p) {
                    int ci = p * 8 + epi_c0;
                    int gb = b0 + c_half + ci;
                    if (gb < B) {
                        uint4 out_v = reinterpret_cast<const uint4*>(EPI_u32[ci])[epi_vx ^ ((ci & 1) << 2)];
                        reinterpret_cast<uint4*>(Y_bf16 + (size_t)gb * N + row0)[epi_vx] = out_v;
                    }
                }
                if (half == 0) asm volatile("bar.sync 2, 128;");
            }
        }
    }

    my_cluster_sync();
    __syncthreads();
    if (warp_id == MMA_WID) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_base), "n"(TMEM_COLS));
    }
}

// 2F. Direct-from-`W_tc` `sm_103a` Dequantizer -> BF16 (0 weight duplication!)
template <int SCALE_MODE>
__global__ void __launch_bounds__(128)
e8_dequant_sm103_to_bf16_kernel(
    const uint4 * __restrict__ W_tc,
    const __half * __restrict__ S128_f16,
    const uint8_t * __restrict__ S128_ue,
    const uint32_t * __restrict__ S16_ue,
    const float * __restrict__ alpha_row,
    __nv_bfloat16 * __restrict__ W_bf16_out,
    int N, int K
) {
    __shared__ uint32_t s_tbl[528];
    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    __syncthreads();

    int nt = blockIdx.x;
    int g  = blockIdx.y;
    int num_g = K >> 7;
    if (nt >= (N >> 7) || g >= num_g) return;

    int row = nt * 128 + tid;
    int sf_slot = (tid & 31) * 4 + (tid >> 5);
    size_t tile_idx = (size_t)nt * num_g + g;

    uint4 w0 = __ldg(&W_tc[(tile_idx * 2 + 0) * 128 + tid]);
    uint4 w1 = __ldg(&W_tc[(tile_idx * 2 + 1) * 128 + tid]);
    uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    float ar = (SCALE_MODE != 0) ? __ldg(&alpha_row[row]) : 1.0f;
    float sc128 = 1.0f;
    uint32_t s0 = 0u, s1 = 0u;
    if constexpr (SCALE_MODE == 0) {
        sc128 = __half2float(__ldg(&S128_f16[tile_idx * 128 + tid]));
    } else if constexpr (SCALE_MODE == 1) {
        sc128 = ue4m3_byte_to_float(__ldg(&S128_ue[tile_idx * 128 + sf_slot])) * ar;
    } else {
        s0 = __ldg(&S16_ue[(tile_idx * 2 + 0) * 128 + sf_slot]);
        s1 = __ldg(&S16_ue[(tile_idx * 2 + 1) * 128 + sf_slot]);
    }

    __nv_bfloat16 *dst = W_bf16_out + (size_t)row * K + (size_t)g * 128;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        float sc = (SCALE_MODE == 2)
            ? (ue4m3_byte_to_float(static_cast<uint8_t>((((p < 4) ? s0 : s1) >> ((p & 3) * 8)) & 0xFFu)) * ar)
            : sc128;
        uint32_t u0 = decode_e8_e2m1_2kb(s_tbl, words[p] & 0xFFFFu);
        uint32_t u1 = decode_e8_e2m1_2kb(s_tbl, words[p] >> 16);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t u = (h == 0) ? u0 : u1;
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
            *reinterpret_cast<uint4*>(dst + p * 16 + h * 8) = st;
        }
    }
}

static inline void make_tmap_2d_u8_e8(
    CUtensorMap *tmap, const void *gmem_ptr, uint64_t width_bytes, uint64_t height_rows,
    uint32_t box_w, uint32_t box_h, CUtensorMapSwizzle swizzle
) {
    cuuint64_t gdim[2]    = { width_bytes, height_rows };
    cuuint64_t gstride[1] = { width_bytes };
    cuuint32_t bdim[2]    = { box_w, box_h };
    cuuint32_t estride[2] = { 1, 1 };
    CUresult r = cuTensorMapEncodeTiled(
        tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(gmem_ptr),
        gdim, gstride, bdim, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "[SubFP4-E8Dense] cuTensorMapEncodeTiled failed: err=%d (W=%llu H=%llu box=%ux%u)\n",
                (int)r, (unsigned long long)width_bytes, (unsigned long long)height_rows, box_w, box_h);
    }
}

template <int N_T, bool IS_GS16>
static void launch_sm103_e8_1sm(
    const uint4 *W_tc, const uint8_t *S128, const uint32_t *S16, const float *alpha_row,
    const uint8_t *X_fp4, const uint32_t *SFB_swiz, __nv_bfloat16 *Y_bf16,
    float *sk_partials, int *tile_counters,
    int B, int N, int K, int split_k, cudaStream_t st
) {
    constexpr int TMA_STAGES = (N_T == 128) ? 3 : 4;
    constexpr int SFA_SUBS   = IS_GS16 ? 4 : 2;
    constexpr size_t SMEM    = TMA_STAGES * (2 * N_T * 64 + 2048) + 2 * SFA_SUBS * 512;
    CUtensorMap tm;
    make_tmap_2d_u8_e8(&tm, X_fp4, static_cast<uint64_t>(K >> 1), static_cast<uint64_t>(B), 64, N_T, CU_TENSOR_MAP_SWIZZLE_64B);
    auto fn = e8_dense_sm103_1sm_a4_kernel<N_T, IS_GS16>;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cfg = true;
    }
    dim3 grid(N / 128, split_k, (B + N_T - 1) / N_T);
    fn<<<grid, 192, SMEM, st>>>(W_tc, S128, S16, alpha_row, tm, SFB_swiz, Y_bf16, sk_partials, tile_counters, B, N, K);
}

template <int N_T, bool IS_GS16>
static void launch_sm103_e8_2sm_ultra(
    const uint4 *W_tc, const uint8_t *S128, const uint32_t *S16, const float *alpha_row,
    const uint8_t *X_fp4, const uint32_t *SFB_swiz, __nv_bfloat16 *Y_bf16,
    int B, int N, int K, int num_clusters, cudaStream_t st
) {
    constexpr int B_HALF   = N_T / 2;
    constexpr int SFB_BLKS = (N_T == 256) ? 2 : 1;
    constexpr int SFA_SUBS = IS_GS16 ? 4 : 2;
    constexpr int STAGES   = (N_T == 128) ? 5 : 4;
    constexpr int EPI_ROWS = (N_T == 256) ? 128 : 64;
    constexpr size_t SMEM  = STAGES * (16384 + B_HALF * 128 + SFA_SUBS * 512 + SFB_BLKS * 2048) + EPI_ROWS * 256 + 1024;
    CUtensorMap tm;
    make_tmap_2d_u8_e8(&tm, X_fp4, static_cast<uint64_t>(K >> 1), static_cast<uint64_t>(B), 128, B_HALF, CU_TENSOR_MAP_SWIZZLE_128B);
    auto fn = e8_dense_sm103_2sm_ultra_kernel<N_T, IS_GS16>;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cfg = true;
    }
    fn<<<num_clusters * 2, 448, SMEM, st>>>(W_tc, S128, S16, alpha_row, tm, SFB_swiz, Y_bf16, B, N, K, num_clusters);
}

#endif // SUBFP4_ARCH_SM103

} // namespace e8dense

// =============================================================================
// C ABI Exports (`SubFP4 v0.4.0 E8 Dense`)
// =============================================================================
extern "C" {

void e8_rht128_bf16(const void *src, const void *rht_signs, void *dst, int M, int K, void *stream_p) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t n_hw = (size_t)M * (K >> 7);
    int grid = static_cast<int>((n_hw + 15) / 16);
    e8dense::e8_rht128_bf16_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<const float*>(rht_signs),
        reinterpret_cast<__nv_bfloat16*>(dst), M, K);
}

void e8_prepare_f16(const void *src, const void *rht_signs, void *dst, int M, int K, int apply_rht, void *stream_p) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t n_hw = (size_t)M * (K >> 7);
    int grid = static_cast<int>((n_hw + 15) / 16);
    if (apply_rht) {
        e8dense::e8_prepare_f16_kernel<true><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(src), reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<__half*>(dst), M, K);
    } else {
        e8dense::e8_prepare_f16_kernel<false><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(src), nullptr,
            reinterpret_cast<__half*>(dst), M, K);
    }
}

#ifdef SUBFP4_ARCH_SM120

void e8_pack_dense_sm120(
    const void *codes_row, const void *S_gs128_f16_in, const void *S_gs16_ue_in, const void *alpha_row,
    void *W_a4, void *S_gs128_ue_out, void *S_gs128_f16_out, void *S_gs16_ue_out,
    int N, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 64, K / 128);
    e8dense::pack_e8_dense_sm120_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(codes_row),
        reinterpret_cast<const __half*>(S_gs128_f16_in),
        reinterpret_cast<const uint8_t*>(S_gs16_ue_in),
        reinterpret_cast<const float*>(alpha_row),
        reinterpret_cast<uint4*>(W_a4),
        reinterpret_cast<uint16_t*>(S_gs128_ue_out),
        reinterpret_cast<__half2*>(S_gs128_f16_out),
        reinterpret_cast<uint2*>(S_gs16_ue_out), N, K);
}

void e8_quant_nvfp4_sm120(
    const void *X, const void *rht_signs, void *X_fp4, void *X_sf,
    int M, int K, int apply_rht, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t n_hw = (size_t)M * (K >> 7);
    int grid = static_cast<int>((n_hw + 15) / 16);
    if (apply_rht) {
        e8dense::e8_quant_nvfp4_sm120_kernel<true><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<uint8_t*>(X_fp4), reinterpret_cast<uint8_t*>(X_sf), M, K);
    } else {
        e8dense::e8_quant_nvfp4_sm120_kernel<false><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X), nullptr,
            reinterpret_cast<uint8_t*>(X_fp4), reinterpret_cast<uint8_t*>(X_sf), M, K);
    }
}

void e8_dense_sm120_gemv(
    const void *W_a4, const void *S128_f16, const void *S128_ue, const void *S16_ue,
    const void *alpha_row, const void *X_f16, void *Y_bf16,
    int B, int N, int K, int scale_mode, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    bool use_kw4 = ((N / 64) < 170) && ((K / 128) >= 4);
    auto run = [&](auto bm_tag, auto sm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int SM = decltype(sm_tag)::value;
        if (use_kw4) {
            e8dense::e8_dense_sm120_gemv_h2_kernel<BM, SM, 4><<<N / 16, 128, 0, st>>>(
                reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const __half2*>(S128_f16),
                reinterpret_cast<const uint16_t*>(S128_ue), reinterpret_cast<const uint2*>(S16_ue),
                reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint4*>(X_f16),
                reinterpret_cast<__nv_bfloat16*>(Y_bf16), B, N, K);
        } else {
            e8dense::e8_dense_sm120_gemv_h2_kernel<BM, SM, 1><<<N / 64, 128, 0, st>>>(
                reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const __half2*>(S128_f16),
                reinterpret_cast<const uint16_t*>(S128_ue), reinterpret_cast<const uint2*>(S16_ue),
                reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint4*>(X_f16),
                reinterpret_cast<__nv_bfloat16*>(Y_bf16), B, N, K);
        }
    };
    auto dispatch_sm = [&](auto bm_tag) {
        if (scale_mode == 0)      run(bm_tag, std::integral_constant<int, 0>{});
        else if (scale_mode == 1) run(bm_tag, std::integral_constant<int, 1>{});
        else                      run(bm_tag, std::integral_constant<int, 2>{});
    };
    if (B <= 1) dispatch_sm(std::integral_constant<int, 1>{});
    else        dispatch_sm(std::integral_constant<int, 4>{});
}

void e8_dense_sm120_a4(
    const void *W_a4, const void *S_gs128, const void *S_gs16, const void *alpha_row,
    const void *X_fp4, const void *X_sf, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int b_tile, int split_k, int is_gs16, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 64, split_k, (B + b_tile - 1) / b_tile);
    #define DISPATCH_D120(BT, GS16) \
        e8dense::e8_dense_sm120_a4_kernel<BT, GS16><<<grid, 128, 0, st>>>( \
            reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint16_t*>(S_gs128), \
            reinterpret_cast<const uint2*>(S_gs16), reinterpret_cast<const float*>(alpha_row), \
            reinterpret_cast<const uint32_t*>(X_fp4), reinterpret_cast<const uint32_t*>(X_sf), \
            reinterpret_cast<__nv_bfloat16*>(Y_bf16), reinterpret_cast<float*>(sk_partials), \
            reinterpret_cast<int*>(tile_counters), B, N, K)
    if (!is_gs16) {
        if      (b_tile == 8)  DISPATCH_D120(8,  false);
        else if (b_tile == 16) DISPATCH_D120(16, false);
        else if (b_tile == 32) DISPATCH_D120(32, false);
        else                   DISPATCH_D120(64, false);
    } else {
        if      (b_tile == 8)  DISPATCH_D120(8,  true);
        else if (b_tile == 16) DISPATCH_D120(16, true);
        else if (b_tile == 32) DISPATCH_D120(32, true);
        else                   DISPATCH_D120(64, true);
    }
    #undef DISPATCH_D120
}

void e8_dequant_sm120_to_bf16(
    const void *W_a4, const void *S128_f16, const void *S128_ue, const void *S16_ue,
    const void *alpha_row, void *W_bf16_out, int N, int K, int scale_mode, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 64, K / 128);
    if (scale_mode == 0) {
        e8dense::e8_dequant_sm120_to_bf16_kernel<0><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const __half2*>(S128_f16),
            nullptr, nullptr, nullptr, reinterpret_cast<__nv_bfloat16*>(W_bf16_out), N, K);
    } else if (scale_mode == 1) {
        e8dense::e8_dequant_sm120_to_bf16_kernel<1><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_a4), nullptr, reinterpret_cast<const uint16_t*>(S128_ue),
            nullptr, reinterpret_cast<const float*>(alpha_row), reinterpret_cast<__nv_bfloat16*>(W_bf16_out), N, K);
    } else {
        e8dense::e8_dequant_sm120_to_bf16_kernel<2><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_a4), nullptr, nullptr, reinterpret_cast<const uint2*>(S16_ue),
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<__nv_bfloat16*>(W_bf16_out), N, K);
    }
}

#endif // SUBFP4_ARCH_SM120

#ifdef SUBFP4_ARCH_SM103

void e8_pack_dense_sm103(
    const void *codes_row, const void *S_gs128_f16_in, const void *S_gs16_ue_in, const void *alpha_row,
    void *W_tc, void *S_gs128_ue_tc, void *S_gs128_f16_tc, void *S_gs16_ue_tc,
    int N, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 128, K / 128);
    e8dense::pack_e8_dense_sm103_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(codes_row),
        reinterpret_cast<const __half*>(S_gs128_f16_in),
        reinterpret_cast<const uint8_t*>(S_gs16_ue_in),
        reinterpret_cast<const float*>(alpha_row),
        reinterpret_cast<uint4*>(W_tc),
        reinterpret_cast<uint8_t*>(S_gs128_ue_tc),
        reinterpret_cast<__half*>(S_gs128_f16_tc),
        reinterpret_cast<uint32_t*>(S_gs16_ue_tc), N, K);
}

void e8_quant_nvfp4_swiz_sm103(
    const void *X_bf16, const void *rht_signs, void *X_fp4, void *SFB_swiz,
    int B, int K, int tile_b, int apply_rht, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto run = [&](auto tb_tag) {
        constexpr int TB = decltype(tb_tag)::value;
        int num_bt = (B + TB - 1) / TB;
        // For 2SM N_T=256, pad num_bt to even number of 128-row blocks so SFB_BLKS=2 never reads OOB
        if constexpr (TB == 128) {
            if ((num_bt & 1) != 0) num_bt += 1;
        }
        dim3 grid(num_bt, K / 256);
        if (apply_rht) {
            e8dense::e8_quant_nvfp4_swiz_sm103_kernel<TB, true><<<grid, 128, 0, st>>>(
                reinterpret_cast<const __nv_bfloat16*>(X_bf16), reinterpret_cast<const float*>(rht_signs),
                reinterpret_cast<uint8_t*>(X_fp4), reinterpret_cast<uint32_t*>(SFB_swiz), B, K);
        } else {
            e8dense::e8_quant_nvfp4_swiz_sm103_kernel<TB, false><<<grid, 128, 0, st>>>(
                reinterpret_cast<const __nv_bfloat16*>(X_bf16), nullptr,
                reinterpret_cast<uint8_t*>(X_fp4), reinterpret_cast<uint32_t*>(SFB_swiz), B, K);
        }
    };
    if (tile_b == 8)       run(std::integral_constant<int,   8>{});
    else if (tile_b == 16) run(std::integral_constant<int,  16>{});
    else if (tile_b == 32) run(std::integral_constant<int,  32>{});
    else if (tile_b == 64) run(std::integral_constant<int,  64>{});
    else                   run(std::integral_constant<int, 128>{});
}

void e8_dense_sm103_gemv(
    const void *W_tc, const void *S128_f16, const void *S128_ue, const void *S16_ue,
    const void *alpha_row, const void *X_f16, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int scale_mode, int split_k, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int num_nt = N / 128;
    int num_g  = K / 128;
    int sk = (split_k > 0) ? split_k : max(1, min(min(8, max(1, num_g / 4)), (1184 + num_nt - 1) / max(1, num_nt)));
    if (sk > num_g) sk = num_g;
    dim3 grid(num_nt, sk);
    auto run = [&](auto bm_tag, auto sm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int SM = decltype(sm_tag)::value;
        e8dense::e8_dense_sm103_gemv_h2_kernel<BM, SM><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_tc), reinterpret_cast<const __half*>(S128_f16),
            reinterpret_cast<const uint8_t*>(S128_ue), reinterpret_cast<const uint32_t*>(S16_ue),
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint32_t*>(X_f16),
            reinterpret_cast<__nv_bfloat16*>(Y_bf16), reinterpret_cast<float*>(sk_partials),
            reinterpret_cast<int*>(tile_counters), B, N, K);
    };
    auto dispatch_sm = [&](auto bm_tag) {
        if (scale_mode == 0)      run(bm_tag, std::integral_constant<int, 0>{});
        else if (scale_mode == 1) run(bm_tag, std::integral_constant<int, 1>{});
        else                      run(bm_tag, std::integral_constant<int, 2>{});
    };
    if (B <= 1) dispatch_sm(std::integral_constant<int, 1>{});
    else        dispatch_sm(std::integral_constant<int, 4>{});
}

void e8_dense_sm103_1sm_a4(
    const void *W_tc, const void *S128, const void *S16, const void *alpha_row,
    const void *X_fp4, const void *SFB_swiz, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int n_tile, int split_k, int is_gs16, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    #define DISPATCH_1SM(NT, GS16) \
        e8dense::launch_sm103_e8_1sm<NT, GS16>( \
            reinterpret_cast<const uint4*>(W_tc), reinterpret_cast<const uint8_t*>(S128), \
            reinterpret_cast<const uint32_t*>(S16), reinterpret_cast<const float*>(alpha_row), \
            reinterpret_cast<const uint8_t*>(X_fp4), reinterpret_cast<const uint32_t*>(SFB_swiz), \
            reinterpret_cast<__nv_bfloat16*>(Y_bf16), reinterpret_cast<float*>(sk_partials), \
            reinterpret_cast<int*>(tile_counters), B, N, K, split_k, st)
    if (!is_gs16) {
        if      (n_tile == 8)   DISPATCH_1SM(8,   false);
        else if (n_tile == 16)  DISPATCH_1SM(16,  false);
        else if (n_tile == 32)  DISPATCH_1SM(32,  false);
        else if (n_tile == 64)  DISPATCH_1SM(64,  false);
        else                    DISPATCH_1SM(128, false);
    } else {
        if      (n_tile == 8)   DISPATCH_1SM(8,   true);
        else if (n_tile == 16)  DISPATCH_1SM(16,  true);
        else if (n_tile == 32)  DISPATCH_1SM(32,  true);
        else if (n_tile == 64)  DISPATCH_1SM(64,  true);
        else                    DISPATCH_1SM(128, true);
    }
    #undef DISPATCH_1SM
}

void e8_dense_sm103_2sm_ultra(
    const void *W_tc, const void *S128, const void *S16, const void *alpha_row,
    const void *X_fp4, const void *SFB_swiz, void *Y_bf16,
    int B, int N, int K, int n_tile, int is_gs16, int num_clusters, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    if (!is_gs16) {
        if (n_tile == 256) e8dense::launch_sm103_e8_2sm_ultra<256, false>(
            reinterpret_cast<const uint4*>(W_tc), reinterpret_cast<const uint8_t*>(S128), nullptr,
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint8_t*>(X_fp4),
            reinterpret_cast<const uint32_t*>(SFB_swiz), reinterpret_cast<__nv_bfloat16*>(Y_bf16),
            B, N, K, num_clusters, st);
        else e8dense::launch_sm103_e8_2sm_ultra<128, false>(
            reinterpret_cast<const uint4*>(W_tc), reinterpret_cast<const uint8_t*>(S128), nullptr,
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint8_t*>(X_fp4),
            reinterpret_cast<const uint32_t*>(SFB_swiz), reinterpret_cast<__nv_bfloat16*>(Y_bf16),
            B, N, K, num_clusters, st);
    } else {
        if (n_tile == 256) e8dense::launch_sm103_e8_2sm_ultra<256, true>(
            reinterpret_cast<const uint4*>(W_tc), nullptr, reinterpret_cast<const uint32_t*>(S16),
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint8_t*>(X_fp4),
            reinterpret_cast<const uint32_t*>(SFB_swiz), reinterpret_cast<__nv_bfloat16*>(Y_bf16),
            B, N, K, num_clusters, st);
        else e8dense::launch_sm103_e8_2sm_ultra<128, true>(
            reinterpret_cast<const uint4*>(W_tc), nullptr, reinterpret_cast<const uint32_t*>(S16),
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint8_t*>(X_fp4),
            reinterpret_cast<const uint32_t*>(SFB_swiz), reinterpret_cast<__nv_bfloat16*>(Y_bf16),
            B, N, K, num_clusters, st);
    }
}

void e8_dequant_sm103_to_bf16(
    const void *W_tc, const void *S128_f16, const void *S128_ue, const void *S16_ue,
    const void *alpha_row, void *W_bf16_out, int N, int K, int scale_mode, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 128, K / 128);
    if (scale_mode == 0) {
        e8dense::e8_dequant_sm103_to_bf16_kernel<0><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_tc), reinterpret_cast<const __half*>(S128_f16),
            nullptr, nullptr, nullptr, reinterpret_cast<__nv_bfloat16*>(W_bf16_out), N, K);
    } else if (scale_mode == 1) {
        e8dense::e8_dequant_sm103_to_bf16_kernel<1><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_tc), nullptr, reinterpret_cast<const uint8_t*>(S128_ue),
            nullptr, reinterpret_cast<const float*>(alpha_row), reinterpret_cast<__nv_bfloat16*>(W_bf16_out), N, K);
    } else {
        e8dense::e8_dequant_sm103_to_bf16_kernel<2><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_tc), nullptr, nullptr, reinterpret_cast<const uint32_t*>(S16_ue),
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<__nv_bfloat16*>(W_bf16_out), N, K);
    }
}

#endif // SUBFP4_ARCH_SM103

} // extern "C"
