/*
 * SubFP4-SM120: Zero-SMEM-Staging Register-Direct Blackwell Consumer Kernels (`RTX 5090`, `sm_120a`)
 * ===================================================================================================
 * Unified Blackwell `sm_120a` (`RTX 5090`, 170 SMs, 32 GB GDDR7 1.792 TB/s) inference engine:
 *   1. `BiFP4-A4` (`1-Bit W1A4-FP4`, 1.0625 bpw @ GS=128 — 4.24x smaller than NVFP4, 15.1x vs BF16):
 *      Coalesced `LDG.128` (`uint4`, 128 binary weights/lane = K=256!) -> 1 shift + 1 LOP3 directly
 *      in registers (`((w << k) & 0x88888888u) | 0x22222222u`, Z3 Theorem T6!) -> `m16n8k64.mxf4nvf4`.
 *   2. `BiFP4-A8` (`1-Bit W1A8-FP8`, 1.125 bpw @ GS=128 — 4.00x smaller than NVFP4, 0% 4-bit act loss!):
 *      Coalesced `LDG.128` (`uint4`, 128 binary weights/lane = K=256!) -> 1 shift + 1 LOP3 directly
 *      in registers (`((w <sh>) & 0x20202020u) | 0x08080808u`, Z3 Theorem T7!) -> `m16n8k32.f8f6f4`.
 *   3. `TriFP4-A4` (`1.58-Bit W2A4-FP4`, 2.0625 bpw @ GS=128 — Z3 Theorem T1) -> `m16n8k64.mxf4nvf4`.
 *   4. `TriFP4-A8` (`1.58-Bit W2A8-FP8`, 2.125 bpw @ GS=128 — Z3 Theorem T5) -> `m16n8k32.f8f6f4`.
 *
 * ZERO SMEM weight staging, ZERO bank conflicts, ZERO spills across ALL 4 kernels!
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <stdio.h>

// Verified on live RTX 5090 silicon: SFA_MODE=2, SFB_MODE=0, A8_MODE=0
#ifndef SM120_SFA_PACK_MODE
#define SM120_SFA_PACK_MODE 2
#endif

#ifndef SM120_SFB_PACK_MODE
#define SM120_SFB_PACK_MODE 0
#endif

// =============================================================================
// Inline PTX Wrappers for Blackwell Consumer `sm_120a` Native MMA
// =============================================================================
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
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "%14, {%16, %17}, "
        "%15, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "r"(sfb),
          "n"(0), "n"(0), "n"(0), "n"(0));
#endif
}

__device__ __forceinline__ void mma_sm120_f8f6f4_m16n8k32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e2m1.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#endif
}

// =============================================================================
// Scale Register Builders for `m16n8k64.scale_vec::4X.ue4m3`
// =============================================================================
__device__ __forceinline__ uint32_t build_sfa_reg(uint16_t s_lo_hi, int tg) {
    uint32_t lo = s_lo_hi & 0xFFu;
    uint32_t hi = (s_lo_hi >> 8) & 0xFFu;
#if SM120_SFA_PACK_MODE == 0
    return lo | (hi << 8) | (lo << 16) | (hi << 24);
#elif SM120_SFA_PACK_MODE == 1
    return lo | (lo << 8) | (hi << 16) | (hi << 24);
#elif SM120_SFA_PACK_MODE == 2
    uint32_t v = ((tg & 1) == 0) ? lo : hi;
    return v * 0x01010101u;
#else
    uint32_t v = (tg < 2) ? lo : hi;
    return v * 0x01010101u;
#endif
}

__device__ __forceinline__ uint32_t build_sfb_reg(uint32_t xsf4, int tg) {
#if SM120_SFB_PACK_MODE == 0
    return xsf4;
#elif SM120_SFB_PACK_MODE == 1
    if ((tg & 2) == 0) {
        return (xsf4 & 0xFFu) | (((xsf4 >> 8) & 0xFFu) << 16);
    } else {
        return ((xsf4 >> 16) & 0xFFu) | (((xsf4 >> 24) & 0xFFu) << 16);
    }
#else
    return ((tg & 2) == 0) ? (xsf4 & 0xFFFFu) : (xsf4 >> 16);
#endif
}

// =============================================================================
// PACKER 1: `BiFP4` (`1-Bit`, K=256 per uint4 -> 1.0625 bpw A4 / 1.125 bpw A8!)
//   W_bi_a4: [N/64, ceil(K/256), 4 warps, 32 lanes] of uint4 (1.00 bpw!)
//   S_bi_a4: [N/64, ceil(K/256), 4 warps, 8 groups] of uint32_t ({g0_lo,g0_hi,g1_lo,g1_hi})
//   W_bi_a8: [N/64, ceil(K/256), 4 warps, 32 lanes] of uint4 (1.00 bpw!)
//   S_bi_a8: [N/64, ceil(K/256), 4 warps, 8 groups] of uint2 ({half2_g0, half2_g1})
// =============================================================================
__global__ void pack_bifp4_sm120_kernel(
    const int8_t * __restrict__ signs,       // [N, K] in {-1, +1}
    const __half * __restrict__ scales_f16,  // [N, K/128]
    const float * __restrict__ alpha_row,    // [N]
    uint4 * __restrict__ W_a4,               // [N/64, num_k256, 4, 32]
    uint32_t * __restrict__ S_a4,            // [N/64, num_k256, 4, 8]
    uint4 * __restrict__ W_a8,               // [N/64, num_k256, 4, 32]
    uint2 * __restrict__ S_a8,               // [N/64, num_k256, 4, 8]
    int N, int K
) {
    int nt   = blockIdx.x;  // 0 .. N/64 - 1
    int k256 = blockIdx.y;  // 0 .. num_k256 - 1
    int tid  = threadIdx.x; // 0 .. 127
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;   // 0 .. 7
    int tg   = lane & 3;    // 0 .. 3

    int num_g    = K >> 7;
    int num_k256 = (num_g + 1) >> 1;
    if (nt >= (N >> 6) || k256 >= num_k256) return;

    int g0 = k256 * 2;
    int g1 = g0 + 1;
    bool has_g1 = (g1 < num_g);

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;

    const int8_t *p_lo0 = signs + (size_t)row_lo * K + (size_t)g0 * 128;
    const int8_t *p_hi0 = signs + (size_t)row_hi * K + (size_t)g0 * 128;
    const int8_t *p_lo1 = has_g1 ? (p_lo0 + 128) : nullptr;
    const int8_t *p_hi1 = has_g1 ? (p_hi0 + 128) : nullptr;

    // Z3 Theorem T6 layout (32 binary weights per uint32 -> 4x8 E2M1 nibbles):
    //   a0 (row_lo, k=0..31)  -> bit 4*i + 3
    //   a1 (row_hi, k=0..31)  -> bit 4*i + 2
    //   a2 (row_lo, k=32..63) -> bit 4*i + 1
    //   a3 (row_hi, k=32..63) -> bit 4*i + 0
    auto pack32_a4 = [&](const int8_t *plo, const int8_t *phi) -> uint32_t {
        uint32_t W = 0u;
        const int8_t *q0 = plo + tg * 8;
        const int8_t *q1 = phi + tg * 8;
        const int8_t *q2 = plo + 32 + tg * 8;
        const int8_t *q3 = phi + 32 + tg * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (q0[i] < 0) W |= (1u << (4 * i + 3));
            if (q1[i] < 0) W |= (1u << (4 * i + 2));
            if (q2[i] < 0) W |= (1u << (4 * i + 1));
            if (q3[i] < 0) W |= (1u << (4 * i + 0));
        }
        return W;
    };

    uint32_t a4_w0 = pack32_a4(p_lo0,      p_hi0);
    uint32_t a4_w1 = pack32_a4(p_lo0 + 64, p_hi0 + 64);
    uint32_t a4_w2 = has_g1 ? pack32_a4(p_lo1,      p_hi1)      : 0u;
    uint32_t a4_w3 = has_g1 ? pack32_a4(p_lo1 + 64, p_hi1 + 64) : 0u;

    size_t tile_idx = (size_t)nt * num_k256 + k256;
    if (W_a4) {
        W_a4[(tile_idx * 4 + wid) * 32 + lane] = make_uint4(a4_w0, a4_w1, a4_w2, a4_w3);
    }

    // Z3 Theorem T7 layout (32 binary weights per uint32 -> 8x4 E2M3-aligned bytes = K=64):
    //   k32=0: a0(bit7), a1(bit6), a2(bit5), a3(bit4)
    //   k32=1: a0(bit3), a1(bit2), a2(bit1), a3(bit0)
    auto pack32_a8 = [&](const int8_t *plo, const int8_t *phi) -> uint32_t {
        uint32_t W = 0u;
        int kb0 = tg * 4;
        int kb1 = 32 + tg * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int sh = 8 * i;
            if (plo[kb0 + i]      < 0) W |= (1u << (sh + 7));
            if (phi[kb0 + i]      < 0) W |= (1u << (sh + 6));
            if (plo[kb0 + 16 + i] < 0) W |= (1u << (sh + 5));
            if (phi[kb0 + 16 + i] < 0) W |= (1u << (sh + 4));
            if (plo[kb1 + i]      < 0) W |= (1u << (sh + 3));
            if (phi[kb1 + i]      < 0) W |= (1u << (sh + 2));
            if (plo[kb1 + 16 + i] < 0) W |= (1u << (sh + 1));
            if (phi[kb1 + 16 + i] < 0) W |= (1u << (sh + 0));
        }
        return W;
    };

    if (W_a8) {
        uint32_t a8_w0 = pack32_a8(p_lo0,      p_hi0);
        uint32_t a8_w1 = pack32_a8(p_lo0 + 64, p_hi0 + 64);
        uint32_t a8_w2 = has_g1 ? pack32_a8(p_lo1,      p_hi1)      : 0u;
        uint32_t a8_w3 = has_g1 ? pack32_a8(p_lo1 + 64, p_hi1 + 64) : 0u;
        W_a8[(tile_idx * 4 + wid) * 32 + lane] = make_uint4(a8_w0, a8_w1, a8_w2, a8_w3);
    }

    if (tg == 0) {
        __half sf_lo0 = scales_f16[(size_t)row_lo * num_g + g0];
        __half sf_hi0 = scales_f16[(size_t)row_hi * num_g + g0];
        __half sf_lo1 = has_g1 ? scales_f16[(size_t)row_lo * num_g + g1] : __float2half(0.0f);
        __half sf_hi1 = has_g1 ? scales_f16[(size_t)row_hi * num_g + g1] : __float2half(0.0f);

        if (S_a8) {
            __half2 h0 = __halves2half2(sf_lo0, sf_hi0);
            __half2 h1 = __halves2half2(sf_lo1, sf_hi1);
            S_a8[(tile_idx * 4 + wid) * 8 + g] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
        if (S_a4) {
            float ar_lo = alpha_row[row_lo];
            float ar_hi = alpha_row[row_hi];
            auto to_ue4m3 = [](float sf, float ar) -> uint32_t {
                float r = fminf(fmaxf((ar > 1e-12f) ? (sf / ar) : 0.0f, 0.0f), 448.0f);
                return static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float_to_fp8(r, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu);
            };
            uint32_t q_lo0 = to_ue4m3(__half2float(sf_lo0), ar_lo);
            uint32_t q_hi0 = to_ue4m3(__half2float(sf_hi0), ar_hi);
            uint32_t q_lo1 = has_g1 ? to_ue4m3(__half2float(sf_lo1), ar_lo) : 0u;
            uint32_t q_hi1 = has_g1 ? to_ue4m3(__half2float(sf_hi1), ar_hi) : 0u;
            S_a4[(tile_idx * 4 + wid) * 8 + g] = q_lo0 | (q_hi0 << 8) | (q_lo1 << 16) | (q_hi1 << 24);
        }
    }
}

// =============================================================================
// KERNEL 1 (`sm_120a`): Zero-SMEM Register-Direct `BiFP4-A4` (`m16n8k64`, K=256!)
// =============================================================================
template <int B_T>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 6 : 4))
bifp4_sm120_a4_kernel(
    const uint4 * __restrict__ W_a4,         // [N/64, num_k256, 4, 32]
    const uint32_t * __restrict__ S_a4,      // [N/64, num_k256, 4, 8]
    const float * __restrict__ alpha_row,    // [N]
    const uint32_t * __restrict__ X_fp4,     // [B, K/8]
    const uint32_t * __restrict__ X_sf,      // [B, K/64]
    __nv_bfloat16 * __restrict__ Y_bf16,     // [B, N]
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    constexpr int NB = B_T / 8;
    constexpr int X_STRIDE = 36; // 32 uint32 (=128B = K=256 FP4) + 4 pad -> 0 bank conflicts!

    __shared__ uint32_t X_smem[2][B_T][X_STRIDE];
    __shared__ uint32_t Xsf_smem[2][B_T][4]; // 4 uint32 = 16 UE4M3 bytes = K=256!
    __shared__ int      is_last_cta;

    int tid     = threadIdx.x;
    int wid     = tid >> 5;
    int lane    = tid & 31;
    int g       = lane >> 2;
    int tg      = lane & 3;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int bt      = blockIdx.z;
    int num_nt  = gridDim.x;
    int split_k = gridDim.y;
    int b0      = bt * B_T;

    int num_g    = K >> 7;
    int num_k256 = (num_g + 1) >> 1;
    int base_k   = num_k256 / split_k;
    int rem_k    = num_k256 % split_k;
    int k_start  = sk * base_k + min(sk, rem_k);
    int k_steps  = base_k + (sk < rem_k ? 1 : 0);
    if (k_steps <= 0) return;

    int k_u32   = K >> 3;
    int k_sfu32 = K >> 6;

    auto load_x256_stage = [&](int stage, int kt) {
        int col0 = kt * 32;
        constexpr int TOT_X = B_T * 32;
        #pragma unroll
        for (int idx = tid; idx < TOT_X; idx += 128) {
            int br = idx >> 5;
            int xc = idx & 31;
            int gb = b0 + br;
            int gx = col0 + xc;
            X_smem[stage][br][xc] = (gb < B && gx < k_u32) ? __ldg(&X_fp4[(size_t)gb * k_u32 + gx]) : 0u;
        }
        int sf0 = kt * 4;
        constexpr int TOT_SF = B_T * 4;
        #pragma unroll
        for (int idx = tid; idx < TOT_SF; idx += 128) {
            int br = idx >> 2;
            int sc = idx & 3;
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

    const uint4    *W_base = W_a4 + ((size_t)nt * num_k256) * 128 + wid * 32 + lane;
    const uint32_t *S_base = S_a4 + ((size_t)nt * num_k256) * 32  + wid * 8  + g;

    load_x256_stage(0, k_start);
    uint4    w_cur = __ldg(W_base + (size_t)k_start * 128);
    uint32_t s_cur = __ldg(S_base + (size_t)k_start * 32);
    __syncthreads();

    for (int ks = 0; ks < k_steps; ++ks) {
        int cur = ks & 1;
        int nxt = cur ^ 1;

        uint4    w_nxt;
        uint32_t s_nxt;
        if (ks + 1 < k_steps) {
            int kt_nxt = k_start + ks + 1;
            load_x256_stage(nxt, kt_nxt);
            w_nxt = __ldg(W_base + (size_t)kt_nxt * 128);
            s_nxt = __ldg(S_base + (size_t)kt_nxt * 32);
        }

        uint32_t sfa0 = build_sfa_reg(static_cast<uint16_t>(s_cur & 0xFFFFu), tg);
        uint32_t sfa1 = build_sfa_reg(static_cast<uint16_t>(s_cur >> 16), tg);

        // 4 x m16n8k64 = K=256 from ONE single uint4 register! (1 shift + 1 LOP3 per 8 weights!)
        uint32_t words[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
        #pragma unroll
        for (int c64 = 0; c64 < 4; ++c64) {
            uint32_t w = words[c64];
            uint32_t a0 = ( w       & 0x88888888u) | 0x22222222u;
            uint32_t a1 = ((w << 1) & 0x88888888u) | 0x22222222u;
            uint32_t a2 = ((w << 2) & 0x88888888u) | 0x22222222u;
            uint32_t a3 = ((w << 3) & 0x88888888u) | 0x22222222u;
            uint32_t sfa = (c64 < 2) ? sfa0 : sfa1;

            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0 = X_smem[cur][br][c64 * 8 + tg];
                uint32_t b1 = X_smem[cur][br][c64 * 8 + 4 + tg];
                uint32_t sfb = build_sfb_reg(Xsf_smem[cur][br][c64], tg);
                mma_sm120_nvfp4_m16n8k64(
                    acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                    sfa, sfb
                );
            }
        }

        if (ks + 1 < k_steps) {
            w_cur = w_nxt;
            s_cur = s_nxt;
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

// =============================================================================
// KERNEL 2 (`sm_120a`): Zero-SMEM Register-Direct `BiFP4-A8` (`m16n8k32.f8f6f4`, K=256!)
//   For B_T <= 32: full K=256 X8_smem (<= 17.4 KB) -> ONLY 1 __syncthreads() per K=256!
//   For B_T == 64: double-buffered K=128 X8_smem (18.9 KB) -> 4 CTAs/SM!
// =============================================================================
template <int B_T>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 6 : 4))
bifp4_sm120_a8_kernel(
    const uint4 * __restrict__ W_a8,         // [N/64, num_k256, 4, 32]
    const uint2 * __restrict__ S_a8,         // [N/64, num_k256, 4, 8]
    const uint32_t * __restrict__ X_fp8,     // [B, K/4]
    const float * __restrict__ X_scale,      // [B, K/128]
    __nv_bfloat16 * __restrict__ Y_bf16,     // [B, N]
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    constexpr int NB = B_T / 8;
    constexpr bool FULL_K256 = (B_T <= 32);
    constexpr int X_STRIDE = FULL_K256 ? 68 : 36; // 64+4 or 32+4 -> 0 SMEM bank conflicts!

    __shared__ uint32_t X8_smem[2][B_T][X_STRIDE];
    __shared__ float    Xsc_smem[2][B_T][FULL_K256 ? 2 : 1];
    __shared__ int      is_last_cta;

    int tid     = threadIdx.x;
    int wid     = tid >> 5;
    int lane    = tid & 31;
    int g       = lane >> 2;
    int tg      = lane & 3;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int bt      = blockIdx.z;
    int num_nt  = gridDim.x;
    int split_k = gridDim.y;
    int b0      = bt * B_T;

    int num_g    = K >> 7;
    int num_k256 = (num_g + 1) >> 1;
    int base_k   = num_k256 / split_k;
    int rem_k    = num_k256 % split_k;
    int k_start  = sk * base_k + min(sk, rem_k);
    int k_steps  = base_k + (sk < rem_k ? 1 : 0);
    if (k_steps <= 0) return;

    int k_u32 = K >> 2;

    float acc[NB][4];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }

    const uint4 *W_base = W_a8 + ((size_t)nt * num_k256) * 128 + wid * 32 + lane;
    const uint2 *S_base = S_a8 + ((size_t)nt * num_k256) * 32  + wid * 8  + g;

    auto run_k128_group = [&](uint32_t w_lo, uint32_t w_hi, uint32_t sf_u32, int stage, int col_off, int sc_slot) {
        __half2 sh = *reinterpret_cast<const __half2*>(&sf_u32);
        float sw_lo = __low2float(sh);
        float sw_hi = __high2float(sh);

        float t[NB][4];
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            t[nb][0] = 0.0f; t[nb][1] = 0.0f; t[nb][2] = 0.0f; t[nb][3] = 0.0f;
        }

        uint32_t ws[2] = {w_lo, w_hi};
        #pragma unroll
        for (int c64 = 0; c64 < 2; ++c64) {
            uint32_t w = ws[c64];
            uint32_t a0 = ((w >> 2) & 0x20202020u) | 0x08080808u;
            uint32_t a1 = ((w >> 1) & 0x20202020u) | 0x08080808u;
            uint32_t a2 = ( w       & 0x20202020u) | 0x08080808u;
            uint32_t a3 = ((w << 1) & 0x20202020u) | 0x08080808u;
            int k32_a = c64 * 2;
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0 = X8_smem[stage][br][col_off + k32_a * 8 + tg];
                uint32_t b1 = X8_smem[stage][br][col_off + k32_a * 8 + 4 + tg];
                mma_sm120_f8f6f4_m16n8k32(t[nb][0], t[nb][1], t[nb][2], t[nb][3], a0, a1, a2, a3, b0, b1, t[nb][0], t[nb][1], t[nb][2], t[nb][3]);
            }

            uint32_t a4 = ((w << 2) & 0x20202020u) | 0x08080808u;
            uint32_t a5 = ((w << 3) & 0x20202020u) | 0x08080808u;
            uint32_t a6 = ((w << 4) & 0x20202020u) | 0x08080808u;
            uint32_t a7 = ((w << 5) & 0x20202020u) | 0x08080808u;
            int k32_b = c64 * 2 + 1;
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0 = X8_smem[stage][br][col_off + k32_b * 8 + tg];
                uint32_t b1 = X8_smem[stage][br][col_off + k32_b * 8 + 4 + tg];
                mma_sm120_f8f6f4_m16n8k32(t[nb][0], t[nb][1], t[nb][2], t[nb][3], a4, a5, a6, a7, b0, b1, t[nb][0], t[nb][1], t[nb][2], t[nb][3]);
            }
        }

        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            float xsc0 = Xsc_smem[stage][nb * 8 + tg * 2 + 0][sc_slot];
            float xsc1 = Xsc_smem[stage][nb * 8 + tg * 2 + 1][sc_slot];
            acc[nb][0] = fmaf(t[nb][0], sw_lo * xsc0, acc[nb][0]);
            acc[nb][1] = fmaf(t[nb][1], sw_lo * xsc1, acc[nb][1]);
            acc[nb][2] = fmaf(t[nb][2], sw_hi * xsc0, acc[nb][2]);
            acc[nb][3] = fmaf(t[nb][3], sw_hi * xsc1, acc[nb][3]);
        }
    };

    if constexpr (FULL_K256) {
        auto load_x8_256 = [&](int stage, int kt) {
            int col0 = kt * 64;
            constexpr int TOT_X = B_T * 64;
            #pragma unroll
            for (int idx = tid; idx < TOT_X; idx += 128) {
                int br = idx >> 6;
                int xc = idx & 63;
                int gb = b0 + br;
                int gx = col0 + xc;
                X8_smem[stage][br][xc] = (gb < B && gx < k_u32) ? __ldg(&X_fp8[(size_t)gb * k_u32 + gx]) : 0u;
            }
            int g0 = kt * 2;
            int g1 = g0 + 1;
            if (tid < B_T) {
                int gb = b0 + tid;
                Xsc_smem[stage][tid][0] = (gb < B) ? __ldg(&X_scale[(size_t)gb * num_g + g0]) : 0.0f;
                Xsc_smem[stage][tid][1] = (gb < B && g1 < num_g) ? __ldg(&X_scale[(size_t)gb * num_g + g1]) : 0.0f;
            }
        };

        load_x8_256(0, k_start);
        uint4 w_cur = __ldg(W_base + (size_t)k_start * 128);
        uint2 s_cur = __ldg(S_base + (size_t)k_start * 32);
        __syncthreads();

        for (int ks = 0; ks < k_steps; ++ks) {
            int cur = ks & 1;
            int nxt = cur ^ 1;
            int g1 = (k_start + ks) * 2 + 1;

            uint4 w_nxt;
            uint2 s_nxt;
            if (ks + 1 < k_steps) {
                int kt_nxt = k_start + ks + 1;
                load_x8_256(nxt, kt_nxt);
                w_nxt = __ldg(W_base + (size_t)kt_nxt * 128);
                s_nxt = __ldg(S_base + (size_t)kt_nxt * 32);
            }

            run_k128_group(w_cur.x, w_cur.y, s_cur.x, cur, 0, 0);
            if (g1 < num_g) {
                run_k128_group(w_cur.z, w_cur.w, s_cur.y, cur, 32, 1);
            }

            if (ks + 1 < k_steps) {
                w_cur = w_nxt;
                s_cur = s_nxt;
                __syncthreads();
            }
        }
    } else {
        auto load_x8_128 = [&](int stage, int gk) {
            constexpr int TOT_X = B_T * 32;
            #pragma unroll
            for (int idx = tid; idx < TOT_X; idx += 128) {
                int br = idx >> 5;
                int xc = idx & 31;
                int gb = b0 + br;
                X8_smem[stage][br][xc] = (gb < B) ? __ldg(&X_fp8[(size_t)gb * k_u32 + (size_t)gk * 32 + xc]) : 0u;
            }
            if (tid < B_T) {
                int gb = b0 + tid;
                Xsc_smem[stage][tid][0] = (gb < B) ? __ldg(&X_scale[(size_t)gb * num_g + gk]) : 0.0f;
            }
        };

        load_x8_128(0, k_start * 2);
        uint4 w_cur = __ldg(W_base + (size_t)k_start * 128);
        uint2 s_cur = __ldg(S_base + (size_t)k_start * 32);
        __syncthreads();

        for (int ks = 0; ks < k_steps; ++ks) {
            int g0 = (k_start + ks) * 2;
            int g1 = g0 + 1;

            if (g1 < num_g) load_x8_128(1, g1);
            run_k128_group(w_cur.x, w_cur.y, s_cur.x, 0, 0, 0);
            if (g1 < num_g) __syncthreads();

            uint4 w_nxt;
            uint2 s_nxt;
            if (ks + 1 < k_steps) {
                int kt_nxt = k_start + ks + 1;
                load_x8_128(0, kt_nxt * 2);
                w_nxt = __ldg(W_base + (size_t)kt_nxt * 128);
                s_nxt = __ldg(S_base + (size_t)kt_nxt * 32);
            }
            if (g1 < num_g) {
                run_k128_group(w_cur.z, w_cur.w, s_cur.y, 1, 0, 0);
            }
            if (ks + 1 < k_steps) {
                w_cur = w_nxt;
                s_cur = s_nxt;
                __syncthreads();
            }
        }
    }

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;

    if (split_k == 1) {
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int c0 = b0 + nb * 8 + tg * 2;
            int c1 = c0 + 1;
            if (c0 < B) {
                Y_bf16[(size_t)c0 * N + row_lo] = __float2bfloat16(acc[nb][0]);
                Y_bf16[(size_t)c0 * N + row_hi] = __float2bfloat16(acc[nb][2]);
            }
            if (c1 < B) {
                Y_bf16[(size_t)c1 * N + row_lo] = __float2bfloat16(acc[nb][1]);
                Y_bf16[(size_t)c1 * N + row_hi] = __float2bfloat16(acc[nb][3]);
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
// PACKER 2: `TriFP4` (`1.58-Bit`, K=128 per uint4 -> 2.0625 bpw A4 / 2.125 bpw A8)
// =============================================================================
__global__ void pack_trifp4_sm120_kernel(
    const int8_t * __restrict__ codes,
    const __half * __restrict__ scales_f16,
    const float * __restrict__ alpha_row,
    uint4 * __restrict__ W_a4,
    uint16_t * __restrict__ S_a4,
    uint4 * __restrict__ W_a8,
    __half2 * __restrict__ S_a8,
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
    const int8_t *p_lo = codes + (size_t)row_lo * K + (size_t)gk * 128;
    const int8_t *p_hi = codes + (size_t)row_hi * K + (size_t)gk * 128;

    auto pack16_interleaved = [](const int8_t *pe, const int8_t *po) -> uint32_t {
        uint32_t W = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int8_t e = pe[i], o = po[i];
            if (e != 0) W |= (1u << (4 * i + 1));
            if (e <  0) W |= (1u << (4 * i + 3));
            if (o != 0) W |= (1u << (4 * i + 0));
            if (o <  0) W |= (1u << (4 * i + 2));
        }
        return W;
    };

    size_t tile_idx = (size_t)nt * num_g + gk;
    if (W_a4) {
        uint32_t a4_w0 = pack16_interleaved(p_lo + tg * 8,      p_lo + 32 + tg * 8);
        uint32_t a4_w1 = pack16_interleaved(p_hi + tg * 8,      p_hi + 32 + tg * 8);
        uint32_t a4_w2 = pack16_interleaved(p_lo + 64 + tg * 8, p_lo + 96 + tg * 8);
        uint32_t a4_w3 = pack16_interleaved(p_hi + 64 + tg * 8, p_hi + 96 + tg * 8);
        W_a4[(tile_idx * 4 + wid) * 32 + lane] = make_uint4(a4_w0, a4_w1, a4_w2, a4_w3);
    }

    if (W_a8) {
        uint32_t a8_w[4];
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
            int kb = k32 * 32 + tg * 4;
            uint32_t W = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int sh = 8 * i;
                int8_t v0 = p_lo[kb + i], v1 = p_hi[kb + i];
                int8_t v2 = p_lo[kb + 16 + i], v3 = p_hi[kb + 16 + i];
                if (v0 != 0) W |= (1u << (sh + 5));
                if (v0 <  0) W |= (1u << (sh + 7));
                if (v1 != 0) W |= (1u << (sh + 4));
                if (v1 <  0) W |= (1u << (sh + 6));
                if (v2 != 0) W |= (1u << (sh + 1));
                if (v2 <  0) W |= (1u << (sh + 3));
                if (v3 != 0) W |= (1u << (sh + 0));
                if (v3 <  0) W |= (1u << (sh + 2));
            }
            a8_w[k32] = W;
        }
        W_a8[(tile_idx * 4 + wid) * 32 + lane] = make_uint4(a8_w[0], a8_w[1], a8_w[2], a8_w[3]);
    }

    if (tg == 0) {
        __half sf_lo = scales_f16[(size_t)row_lo * num_g + gk];
        __half sf_hi = scales_f16[(size_t)row_hi * num_g + gk];
        if (S_a8) S_a8[(tile_idx * 4 + wid) * 8 + g] = __halves2half2(sf_lo, sf_hi);
        if (S_a4) {
            float ar_lo = alpha_row[row_lo];
            float ar_hi = alpha_row[row_hi];
            float r_lo = fminf(fmaxf((ar_lo > 1e-12f) ? (__half2float(sf_lo) / ar_lo) : 0.0f, 0.0f), 448.0f);
            float r_hi = fminf(fmaxf((ar_hi > 1e-12f) ? (__half2float(sf_hi) / ar_hi) : 0.0f, 0.0f), 448.0f);
            uint8_t q_lo = static_cast<uint8_t>(__nv_cvt_float_to_fp8(r_lo, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
            uint8_t q_hi = static_cast<uint8_t>(__nv_cvt_float_to_fp8(r_hi, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
            S_a4[(tile_idx * 4 + wid) * 8 + g] = static_cast<uint16_t>(q_lo) | (static_cast<uint16_t>(q_hi) << 8);
        }
    }
}

// =============================================================================
// KERNEL 3 (`sm_120a`): Zero-SMEM Register-Direct `TriFP4-A4` (`m16n8k64`)
// =============================================================================
template <int B_T>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 6 : 4))
trifp4_sm120_a4_kernel(
    const uint4 * __restrict__ W_a4,
    const uint16_t * __restrict__ S_a4,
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

    __shared__ uint32_t X_smem[2][B_T][X_STRIDE];
    __shared__ uint32_t Xsf_smem[2][B_T][2];
    __shared__ int      is_last_cta;

    int tid     = threadIdx.x;
    int wid     = tid >> 5;
    int lane    = tid & 31;
    int g       = lane >> 2;
    int tg      = lane & 3;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int bt      = blockIdx.z;
    int num_nt  = gridDim.x;
    int split_k = gridDim.y;
    int b0      = bt * B_T;

    int num_g   = K >> 7;
    int base_g  = num_g / split_k;
    int rem_g   = num_g % split_k;
    int g_start = sk * base_g + min(sk, rem_g);
    int g_steps = base_g + (sk < rem_g ? 1 : 0);
    if (g_steps <= 0) return;

    int k_u32   = K >> 3;
    int k_sfu32 = K >> 6;

    auto load_x_stage = [&](int stage, int gk) {
        constexpr int TOT_X = B_T * 16;
        #pragma unroll
        for (int idx = tid; idx < TOT_X; idx += 128) {
            int br = idx >> 4;
            int xc = idx & 15;
            int gb = b0 + br;
            X_smem[stage][br][xc] = (gb < B) ? __ldg(&X_fp4[(size_t)gb * k_u32 + (size_t)gk * 16 + xc]) : 0u;
        }
        constexpr int TOT_SF = B_T * 2;
        #pragma unroll
        for (int idx = tid; idx < TOT_SF; idx += 128) {
            int br = idx >> 1;
            int sc = idx & 1;
            int gb = b0 + br;
            Xsf_smem[stage][br][sc] = (gb < B) ? __ldg(&X_sf[(size_t)gb * k_sfu32 + (size_t)gk * 2 + sc]) : 0u;
        }
    };

    float acc[NB][4];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }

    const uint4    *W_base = W_a4 + ((size_t)nt * num_g) * 128 + wid * 32 + lane;
    const uint16_t *S_base = S_a4 + ((size_t)nt * num_g) * 32  + wid * 8  + g;

    load_x_stage(0, g_start);
    uint4    w_cur = __ldg(W_base + (size_t)g_start * 128);
    uint16_t s_cur = __ldg(S_base + (size_t)g_start * 32);
    __syncthreads();

    for (int gs = 0; gs < g_steps; ++gs) {
        int cur = gs & 1;
        int nxt = cur ^ 1;
        uint4    w_nxt;
        uint16_t s_nxt;
        if (gs + 1 < g_steps) {
            int gk_nxt = g_start + gs + 1;
            load_x_stage(nxt, gk_nxt);
            w_nxt = __ldg(W_base + (size_t)gk_nxt * 128);
            s_nxt = __ldg(S_base + (size_t)gk_nxt * 32);
        }

        uint32_t sfa = build_sfa_reg(s_cur, tg);

        uint32_t a0 = w_cur.x & 0xAAAAAAAAu;
        uint32_t a2 = (w_cur.x + w_cur.x) & 0xAAAAAAAAu;
        uint32_t a1 = w_cur.y & 0xAAAAAAAAu;
        uint32_t a3 = (w_cur.y + w_cur.y) & 0xAAAAAAAAu;

        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int br = nb * 8 + g;
            uint32_t b0 = X_smem[cur][br][tg];
            uint32_t b1 = X_smem[cur][br][4 + tg];
            uint32_t sfb = build_sfb_reg(Xsf_smem[cur][br][0], tg);
            mma_sm120_nvfp4_m16n8k64(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], a0, a1, a2, a3, b0, b1, acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], sfa, sfb);
        }

        uint32_t a4 = w_cur.z & 0xAAAAAAAAu;
        uint32_t a6 = (w_cur.z + w_cur.z) & 0xAAAAAAAAu;
        uint32_t a5 = w_cur.w & 0xAAAAAAAAu;
        uint32_t a7 = (w_cur.w + w_cur.w) & 0xAAAAAAAAu;

        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int br = nb * 8 + g;
            uint32_t b0 = X_smem[cur][br][8 + tg];
            uint32_t b1 = X_smem[cur][br][12 + tg];
            uint32_t sfb = build_sfb_reg(Xsf_smem[cur][br][1], tg);
            mma_sm120_nvfp4_m16n8k64(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], a4, a5, a6, a7, b0, b1, acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], sfa, sfb);
        }

        if (gs + 1 < g_steps) {
            w_cur = w_nxt;
            s_cur = s_nxt;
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

// =============================================================================
// KERNEL 4 (`sm_120a`): Zero-SMEM Register-Direct `TriFP4-A8` (`m16n8k32.f8f6f4`)
//   Hoisted k32 unpack outside `nb` loop -> reuses unpacked regs across all NB batch tiles!
// =============================================================================
template <int B_T>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 6 : 4))
trifp4_sm120_a8_kernel(
    const uint4 * __restrict__ W_a8,
    const __half2 * __restrict__ S_a8,
    const uint32_t * __restrict__ X_fp8,
    const float * __restrict__ X_scale,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    constexpr int NB = B_T / 8;
    constexpr int X_STRIDE = 36;

    __shared__ uint32_t X8_smem[2][B_T][X_STRIDE];
    __shared__ float    Xsc_smem[2][B_T];
    __shared__ int      is_last_cta;

    int tid     = threadIdx.x;
    int wid     = tid >> 5;
    int lane    = tid & 31;
    int g       = lane >> 2;
    int tg      = lane & 3;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int bt      = blockIdx.z;
    int num_nt  = gridDim.x;
    int split_k = gridDim.y;
    int b0      = bt * B_T;

    int num_g   = K >> 7;
    int base_g  = num_g / split_k;
    int rem_g   = num_g % split_k;
    int g_start = sk * base_g + min(sk, rem_g);
    int g_steps = base_g + (sk < rem_g ? 1 : 0);
    if (g_steps <= 0) return;

    int k_u32 = K >> 2;

    auto load_x8_stage = [&](int stage, int gk) {
        constexpr int TOT_X = B_T * 32;
        #pragma unroll
        for (int idx = tid; idx < TOT_X; idx += 128) {
            int br = idx >> 5;
            int xc = idx & 31;
            int gb = b0 + br;
            X8_smem[stage][br][xc] = (gb < B) ? __ldg(&X_fp8[(size_t)gb * k_u32 + (size_t)gk * 32 + xc]) : 0u;
        }
        if (tid < B_T) {
            int gb = b0 + tid;
            Xsc_smem[stage][tid] = (gb < B) ? __ldg(&X_scale[(size_t)gb * num_g + gk]) : 0.0f;
        }
    };

    float acc[NB][4];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }

    const uint4   *W_base = W_a8 + ((size_t)nt * num_g) * 128 + wid * 32 + lane;
    const __half2 *S_base = S_a8 + ((size_t)nt * num_g) * 32  + wid * 8  + g;

    load_x8_stage(0, g_start);
    uint4   w_cur = __ldg(W_base + (size_t)g_start * 128);
    __half2 s_cur = __ldg(S_base + (size_t)g_start * 32);
    __syncthreads();

    for (int gs = 0; gs < g_steps; ++gs) {
        int cur = gs & 1;
        int nxt = cur ^ 1;
        uint4   w_nxt;
        __half2 s_nxt;
        if (gs + 1 < g_steps) {
            int gk_nxt = g_start + gs + 1;
            load_x8_stage(nxt, gk_nxt);
            w_nxt = __ldg(W_base + (size_t)gk_nxt * 128);
            s_nxt = __ldg(S_base + (size_t)gk_nxt * 32);
        }

        float sw_lo = __low2float(s_cur);
        float sw_hi = __high2float(s_cur);
        uint32_t ww[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};

        float t[NB][4];
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            t[nb][0] = 0.0f; t[nb][1] = 0.0f; t[nb][2] = 0.0f; t[nb][3] = 0.0f;
        }

        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t w  = ww[k32];
            uint32_t a0 = (w >> 2) & 0x28282828u;
            uint32_t a1 = (w >> 1) & 0x28282828u;
            uint32_t a2 = (w << 2) & 0x28282828u;
            uint32_t a3 = (w << 3) & 0x28282828u;
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0 = X8_smem[cur][br][k32 * 8 + tg];
                uint32_t b1 = X8_smem[cur][br][k32 * 8 + 4 + tg];
                mma_sm120_f8f6f4_m16n8k32(t[nb][0], t[nb][1], t[nb][2], t[nb][3], a0, a1, a2, a3, b0, b1, t[nb][0], t[nb][1], t[nb][2], t[nb][3]);
            }
        }

        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            float xsc0 = Xsc_smem[cur][nb * 8 + tg * 2 + 0];
            float xsc1 = Xsc_smem[cur][nb * 8 + tg * 2 + 1];
            acc[nb][0] = fmaf(t[nb][0], sw_lo * xsc0, acc[nb][0]);
            acc[nb][1] = fmaf(t[nb][1], sw_lo * xsc1, acc[nb][1]);
            acc[nb][2] = fmaf(t[nb][2], sw_hi * xsc0, acc[nb][2]);
            acc[nb][3] = fmaf(t[nb][3], sw_hi * xsc1, acc[nb][3]);
        }

        if (gs + 1 < g_steps) {
            w_cur = w_nxt;
            s_cur = s_nxt;
            __syncthreads();
        }
    }

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;

    if (split_k == 1) {
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int c0 = b0 + nb * 8 + tg * 2;
            int c1 = c0 + 1;
            if (c0 < B) {
                Y_bf16[(size_t)c0 * N + row_lo] = __float2bfloat16(acc[nb][0]);
                Y_bf16[(size_t)c0 * N + row_hi] = __float2bfloat16(acc[nb][2]);
            }
            if (c1 < B) {
                Y_bf16[(size_t)c1 * N + row_lo] = __float2bfloat16(acc[nb][1]);
                Y_bf16[(size_t)c1 * N + row_hi] = __float2bfloat16(acc[nb][3]);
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
// Fast On-the-Fly Dequant Kernels for Hybrid Large-M Prefill (`M >= 64` -> cuBLAS BF16)
// =============================================================================
__global__ void dequant_bifp4_sm120_a8_to_bf16_kernel(
    const uint4 * __restrict__ W_a8,
    const uint2 * __restrict__ S_a8,
    __nv_bfloat16 * __restrict__ W_bf16,
    int N, int K
) {
    int nt   = blockIdx.x;
    int k256 = blockIdx.y;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int num_g    = K >> 7;
    int num_k256 = (num_g + 1) >> 1;
    if (nt >= (N >> 6) || k256 >= num_k256) return;

    size_t tile_idx = (size_t)nt * num_k256 + k256;
    uint4 w = __ldg(&W_a8[(tile_idx * 4 + wid) * 32 + lane]);
    uint2 s = __ldg(&S_a8[(tile_idx * 4 + wid) * 8 + g]);

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;

    auto emit_g = [&](uint32_t w0, uint32_t w1, uint32_t sf_u32, int gk) {
        if (gk >= num_g) return;
        __half2 sh = *reinterpret_cast<const __half2*>(&sf_u32);
        __nv_bfloat16 pos_lo = __float2bfloat16(__low2float(sh));
        __nv_bfloat16 neg_lo = __float2bfloat16(-__low2float(sh));
        __nv_bfloat16 pos_hi = __float2bfloat16(__high2float(sh));
        __nv_bfloat16 neg_hi = __float2bfloat16(-__high2float(sh));
        __nv_bfloat16 *plo = W_bf16 + (size_t)row_lo * K + (size_t)gk * 128;
        __nv_bfloat16 *phi = W_bf16 + (size_t)row_hi * K + (size_t)gk * 128;
        uint32_t ws[2] = {w0, w1};
        #pragma unroll
        for (int c64 = 0; c64 < 2; ++c64) {
            uint32_t ww = ws[c64];
            int kb0 = c64 * 64 + tg * 4;
            int kb1 = kb0 + 32;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int shb = 8 * i;
                plo[kb0 + i]      = ((ww >> (shb + 7)) & 1u) ? neg_lo : pos_lo;
                phi[kb0 + i]      = ((ww >> (shb + 6)) & 1u) ? neg_hi : pos_hi;
                plo[kb0 + 16 + i] = ((ww >> (shb + 5)) & 1u) ? neg_lo : pos_lo;
                phi[kb0 + 16 + i] = ((ww >> (shb + 4)) & 1u) ? neg_hi : pos_hi;
                plo[kb1 + i]      = ((ww >> (shb + 3)) & 1u) ? neg_lo : pos_lo;
                phi[kb1 + i]      = ((ww >> (shb + 2)) & 1u) ? neg_hi : pos_hi;
                plo[kb1 + 16 + i] = ((ww >> (shb + 1)) & 1u) ? neg_lo : pos_lo;
                phi[kb1 + 16 + i] = ((ww >> (shb + 0)) & 1u) ? neg_hi : pos_hi;
            }
        }
    };
    emit_g(w.x, w.y, s.x, k256 * 2);
    emit_g(w.z, w.w, s.y, k256 * 2 + 1);
}

__global__ void dequant_trifp4_sm120_a8_to_bf16_kernel(
    const uint4 * __restrict__ W_a8,
    const __half2 * __restrict__ S_a8,
    __nv_bfloat16 * __restrict__ W_bf16,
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

    size_t tile_idx = (size_t)nt * num_g + gk;
    uint4 w = __ldg(&W_a8[(tile_idx * 4 + wid) * 32 + lane]);
    __half2 sh = __ldg(&S_a8[(tile_idx * 4 + wid) * 8 + g]);

    __nv_bfloat16 zero_bf = __float2bfloat16(0.0f);
    __nv_bfloat16 pos_lo = __float2bfloat16(__low2float(sh));
    __nv_bfloat16 neg_lo = __float2bfloat16(-__low2float(sh));
    __nv_bfloat16 pos_hi = __float2bfloat16(__high2float(sh));
    __nv_bfloat16 neg_hi = __float2bfloat16(-__high2float(sh));

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    __nv_bfloat16 *plo = W_bf16 + (size_t)row_lo * K + (size_t)gk * 128;
    __nv_bfloat16 *phi = W_bf16 + (size_t)row_hi * K + (size_t)gk * 128;

    uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    #pragma unroll
    for (int k32 = 0; k32 < 4; ++k32) {
        uint32_t word = ww[k32];
        int kb = k32 * 32 + tg * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int shb = 8 * i;
            plo[kb + i]      = ((word >> (shb + 5)) & 1u) ? (((word >> (shb + 7)) & 1u) ? neg_lo : pos_lo) : zero_bf;
            phi[kb + i]      = ((word >> (shb + 4)) & 1u) ? (((word >> (shb + 6)) & 1u) ? neg_hi : pos_hi) : zero_bf;
            plo[kb + 16 + i] = ((word >> (shb + 1)) & 1u) ? (((word >> (shb + 3)) & 1u) ? neg_lo : pos_lo) : zero_bf;
            phi[kb + 16 + i] = ((word >> (shb + 0)) & 1u) ? (((word >> (shb + 2)) & 1u) ? neg_hi : pos_hi) : zero_bf;
        }
    }
}

// =============================================================================
// FUSED `BiFP4` MoE KERNELS (`sm_120a`, Zero Host Syncs, Single Contiguous Buffer)
//   - `pack_bifp4_moe_sm120_kernel`: packs `[E, N, K]` in 1 launch (Z3 T6/T7 layouts)
//   - `bifp4_moe_sm120_a4_kernel<B_T>`: indirect SMEM gather + register-direct `m16n8k64`
//   - `bifp4_moe_sm120_a8_kernel<B_T>`: indirect SMEM gather + single-barrier `FULL_K256`
// =============================================================================
__global__ void pack_bifp4_moe_sm120_kernel(
    const int8_t * __restrict__ signs,       // [E, N, K] in {-1, +1}
    const __half * __restrict__ scales_f16,  // [E, N, K/128]
    const float * __restrict__ alpha_row,    // [E, N]
    uint4 * __restrict__ W_a4,               // [E, N/64, num_k256, 4, 32]
    uint32_t * __restrict__ S_a4,            // [E, N/64, num_k256, 4, 8]
    uint4 * __restrict__ W_a8,               // [E, N/64, num_k256, 4, 32]
    uint2 * __restrict__ S_a8,               // [E, N/64, num_k256, 4, 8]
    int E, int N, int K
) {
    int nt   = blockIdx.x;
    int k256 = blockIdx.y;
    int e    = blockIdx.z;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int num_nt   = N >> 6;
    int num_g    = K >> 7;
    int num_k256 = (num_g + 1) >> 1;
    if (e >= E || nt >= num_nt || k256 >= num_k256) return;

    int g0 = k256 * 2;
    int g1 = g0 + 1;
    bool has_g1 = (g1 < num_g);

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;

    const int8_t *signs_e  = signs      + (size_t)e * N * K;
    const __half *scales_e = scales_f16 + (size_t)e * N * num_g;
    const float  *alpha_e  = alpha_row  + (size_t)e * N;

    const int8_t *p_lo0 = signs_e + (size_t)row_lo * K + (size_t)g0 * 128;
    const int8_t *p_hi0 = signs_e + (size_t)row_hi * K + (size_t)g0 * 128;
    const int8_t *p_lo1 = has_g1 ? (p_lo0 + 128) : nullptr;
    const int8_t *p_hi1 = has_g1 ? (p_hi0 + 128) : nullptr;

    size_t tile_idx = ((size_t)e * num_nt + nt) * num_k256 + k256;

    if (W_a4) {
        auto pack32_a4 = [&](const int8_t *plo, const int8_t *phi) -> uint32_t {
            uint32_t W = 0u;
            const int8_t *q0 = plo + tg * 8;
            const int8_t *q1 = phi + tg * 8;
            const int8_t *q2 = plo + 32 + tg * 8;
            const int8_t *q3 = phi + 32 + tg * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (q0[i] < 0) W |= (1u << (4 * i + 3));
                if (q1[i] < 0) W |= (1u << (4 * i + 2));
                if (q2[i] < 0) W |= (1u << (4 * i + 1));
                if (q3[i] < 0) W |= (1u << (4 * i + 0));
            }
            return W;
        };
        uint32_t a4_w0 = pack32_a4(p_lo0,      p_hi0);
        uint32_t a4_w1 = pack32_a4(p_lo0 + 64, p_hi0 + 64);
        uint32_t a4_w2 = has_g1 ? pack32_a4(p_lo1,      p_hi1)      : 0u;
        uint32_t a4_w3 = has_g1 ? pack32_a4(p_lo1 + 64, p_hi1 + 64) : 0u;
        W_a4[(tile_idx * 4 + wid) * 32 + lane] = make_uint4(a4_w0, a4_w1, a4_w2, a4_w3);
    }

    if (W_a8) {
        auto pack32_a8 = [&](const int8_t *plo, const int8_t *phi) -> uint32_t {
            uint32_t W = 0u;
            int kb0 = tg * 4;
            int kb1 = 32 + tg * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int sh = 8 * i;
                if (plo[kb0 + i]      < 0) W |= (1u << (sh + 7));
                if (phi[kb0 + i]      < 0) W |= (1u << (sh + 6));
                if (plo[kb0 + 16 + i] < 0) W |= (1u << (sh + 5));
                if (phi[kb0 + 16 + i] < 0) W |= (1u << (sh + 4));
                if (plo[kb1 + i]      < 0) W |= (1u << (sh + 3));
                if (phi[kb1 + i]      < 0) W |= (1u << (sh + 2));
                if (plo[kb1 + 16 + i] < 0) W |= (1u << (sh + 1));
                if (phi[kb1 + 16 + i] < 0) W |= (1u << (sh + 0));
            }
            return W;
        };
        uint32_t a8_w0 = pack32_a8(p_lo0,      p_hi0);
        uint32_t a8_w1 = pack32_a8(p_lo0 + 64, p_hi0 + 64);
        uint32_t a8_w2 = has_g1 ? pack32_a8(p_lo1,      p_hi1)      : 0u;
        uint32_t a8_w3 = has_g1 ? pack32_a8(p_lo1 + 64, p_hi1 + 64) : 0u;
        W_a8[(tile_idx * 4 + wid) * 32 + lane] = make_uint4(a8_w0, a8_w1, a8_w2, a8_w3);
    }

    if (tg == 0) {
        __half sf_lo0 = scales_e[(size_t)row_lo * num_g + g0];
        __half sf_hi0 = scales_e[(size_t)row_hi * num_g + g0];
        __half sf_lo1 = has_g1 ? scales_e[(size_t)row_lo * num_g + g1] : __float2half(0.0f);
        __half sf_hi1 = has_g1 ? scales_e[(size_t)row_hi * num_g + g1] : __float2half(0.0f);

        if (S_a8) {
            __half2 h0 = __halves2half2(sf_lo0, sf_hi0);
            __half2 h1 = __halves2half2(sf_lo1, sf_hi1);
            S_a8[(tile_idx * 4 + wid) * 8 + g] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
        if (S_a4) {
            float ar_lo = alpha_e[row_lo];
            float ar_hi = alpha_e[row_hi];
            auto to_ue4m3 = [](float sf, float ar) -> uint32_t {
                float r = fminf(fmaxf((ar > 1e-12f) ? (sf / ar) : 0.0f, 0.0f), 448.0f);
                return static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float_to_fp8(r, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu);
            };
            uint32_t q_lo0 = to_ue4m3(__half2float(sf_lo0), ar_lo);
            uint32_t q_hi0 = to_ue4m3(__half2float(sf_hi0), ar_hi);
            uint32_t q_lo1 = has_g1 ? to_ue4m3(__half2float(sf_lo1), ar_lo) : 0u;
            uint32_t q_hi1 = has_g1 ? to_ue4m3(__half2float(sf_hi1), ar_hi) : 0u;
            S_a4[(tile_idx * 4 + wid) * 8 + g] = q_lo0 | (q_hi0 << 8) | (q_lo1 << 16) | (q_hi1 << 24);
        }
    }
}

template <int B_T>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 6 : 4))
bifp4_moe_sm120_a4_kernel(
    const uint4 * __restrict__ W_a4,               // [E, N/64, num_k256, 4, 32]
    const uint32_t * __restrict__ S_a4,            // [E, N/64, num_k256, 4, 8]
    const float * __restrict__ alpha_row,          // [E, N]
    const uint32_t * __restrict__ X_fp4,           // [B_in, K/8]
    const uint32_t * __restrict__ X_sf,            // [B_in, K/64]
    const int32_t * __restrict__ sorted_token_ids, // [max_blocks * B_T]
    const int32_t * __restrict__ block_expert_ids, // [max_blocks]
    const int32_t * __restrict__ num_active_blocks,// [1]
    const float * __restrict__ routing_weights,    // [M] or nullptr
    __nv_bfloat16 * __restrict__ Y_bf16,           // [M, N]
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int top_k_div, int N, int K
) {
    int bt = blockIdx.z;
    if (bt >= num_active_blocks[0]) return;

    constexpr int NB = B_T / 8;
    constexpr int X_STRIDE = 36;

    __shared__ uint32_t X_smem[2][B_T][X_STRIDE];
    __shared__ uint32_t Xsf_smem[2][B_T][4];
    __shared__ int32_t  out_slot_smem[B_T];
    __shared__ int32_t  in_row_smem[B_T];
    __shared__ int      is_last_cta;

    int tid     = threadIdx.x;
    int wid     = tid >> 5;
    int lane    = tid & 31;
    int g       = lane >> 2;
    int tg      = lane & 3;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int num_nt  = gridDim.x;
    int split_k = gridDim.y;

    int num_g    = K >> 7;
    int num_k256 = (num_g + 1) >> 1;
    int base_k   = num_k256 / split_k;
    int rem_k    = num_k256 % split_k;
    int k_start  = sk * base_k + min(sk, rem_k);
    int k_steps  = base_k + (sk < rem_k ? 1 : 0);
    if (k_steps <= 0) return;

    int expert_id = block_expert_ids[bt];
    if (tid < B_T) {
        int pid = sorted_token_ids[bt * B_T + tid];
        out_slot_smem[tid] = pid;
        in_row_smem[tid] = (pid >= 0) ? ((top_k_div > 1) ? (pid / top_k_div) : pid) : -1;
    }
    __syncthreads();

    int k_u32   = K >> 3;
    int k_sfu32 = K >> 6;

    auto load_x256_stage = [&](int stage, int kt) {
        int col0 = kt * 32;
        constexpr int TOT_X = B_T * 32;
        #pragma unroll
        for (int idx = tid; idx < TOT_X; idx += 128) {
            int br = idx >> 5;
            int xc = idx & 31;
            int gb = in_row_smem[br];
            int gx = col0 + xc;
            X_smem[stage][br][xc] = (gb >= 0 && gx < k_u32) ? __ldg(&X_fp4[(size_t)gb * k_u32 + gx]) : 0u;
        }
        int sf0 = kt * 4;
        constexpr int TOT_SF = B_T * 4;
        #pragma unroll
        for (int idx = tid; idx < TOT_SF; idx += 128) {
            int br = idx >> 2;
            int sc = idx & 3;
            int gb = in_row_smem[br];
            int gs_col = sf0 + sc;
            Xsf_smem[stage][br][sc] = (gb >= 0 && gs_col < k_sfu32) ? __ldg(&X_sf[(size_t)gb * k_sfu32 + gs_col]) : 0u;
        }
    };

    float acc[NB][4];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }

    size_t exp_nt_k = ((size_t)expert_id * num_nt + nt) * num_k256;
    const uint4    *W_base = W_a4 + exp_nt_k * 128 + wid * 32 + lane;
    const uint32_t *S_base = S_a4 + exp_nt_k * 32  + wid * 8  + g;

    load_x256_stage(0, k_start);
    uint4    w_cur = __ldg(W_base + (size_t)k_start * 128);
    uint32_t s_cur = __ldg(S_base + (size_t)k_start * 32);
    __syncthreads();

    for (int ks = 0; ks < k_steps; ++ks) {
        int cur = ks & 1;
        int nxt = cur ^ 1;
        uint4    w_nxt;
        uint32_t s_nxt;
        if (ks + 1 < k_steps) {
            int kt_nxt = k_start + ks + 1;
            load_x256_stage(nxt, kt_nxt);
            w_nxt = __ldg(W_base + (size_t)kt_nxt * 128);
            s_nxt = __ldg(S_base + (size_t)kt_nxt * 32);
        }

        uint32_t sfa0 = build_sfa_reg(static_cast<uint16_t>(s_cur & 0xFFFFu), tg);
        uint32_t sfa1 = build_sfa_reg(static_cast<uint16_t>(s_cur >> 16), tg);

        uint32_t words[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
        #pragma unroll
        for (int c64 = 0; c64 < 4; ++c64) {
            uint32_t w = words[c64];
            uint32_t a0 = ( w       & 0x88888888u) | 0x22222222u;
            uint32_t a1 = ((w << 1) & 0x88888888u) | 0x22222222u;
            uint32_t a2 = ((w << 2) & 0x88888888u) | 0x22222222u;
            uint32_t a3 = ((w << 3) & 0x88888888u) | 0x22222222u;
            uint32_t sfa = (c64 < 2) ? sfa0 : sfa1;

            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0 = X_smem[cur][br][c64 * 8 + tg];
                uint32_t b1 = X_smem[cur][br][c64 * 8 + 4 + tg];
                uint32_t sfb = build_sfb_reg(Xsf_smem[cur][br][c64], tg);
                mma_sm120_nvfp4_m16n8k64(
                    acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                    sfa, sfb
                );
            }
        }

        if (ks + 1 < k_steps) {
            w_cur = w_nxt;
            s_cur = s_nxt;
            __syncthreads();
        }
    }

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    float ar_lo = __ldg(&alpha_row[(size_t)expert_id * N + row_lo]);
    float ar_hi = __ldg(&alpha_row[(size_t)expert_id * N + row_hi]);

    if (split_k == 1) {
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int out0 = out_slot_smem[nb * 8 + tg * 2];
            int out1 = out_slot_smem[nb * 8 + tg * 2 + 1];
            if (out0 >= 0) {
                float rw0 = routing_weights ? __ldg(&routing_weights[out0]) : 1.0f;
                Y_bf16[(size_t)out0 * N + row_lo] = __float2bfloat16(acc[nb][0] * ar_lo * rw0);
                Y_bf16[(size_t)out0 * N + row_hi] = __float2bfloat16(acc[nb][2] * ar_hi * rw0);
            }
            if (out1 >= 0) {
                float rw1 = routing_weights ? __ldg(&routing_weights[out1]) : 1.0f;
                Y_bf16[(size_t)out1 * N + row_lo] = __float2bfloat16(acc[nb][1] * ar_lo * rw1);
                Y_bf16[(size_t)out1 * N + row_hi] = __float2bfloat16(acc[nb][3] * ar_hi * rw1);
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
                int out0 = out_slot_smem[nb * 8 + tg * 2];
                int out1 = out_slot_smem[nb * 8 + tg * 2 + 1];
                if (out0 >= 0) {
                    float rw0 = routing_weights ? __ldg(&routing_weights[out0]) : 1.0f;
                    Y_bf16[(size_t)out0 * N + row_lo] = __float2bfloat16(s0 * rw0);
                    Y_bf16[(size_t)out0 * N + row_hi] = __float2bfloat16(s2 * rw0);
                }
                if (out1 >= 0) {
                    float rw1 = routing_weights ? __ldg(&routing_weights[out1]) : 1.0f;
                    Y_bf16[(size_t)out1 * N + row_lo] = __float2bfloat16(s1 * rw1);
                    Y_bf16[(size_t)out1 * N + row_hi] = __float2bfloat16(s3 * rw1);
                }
            }
        }
    }
}

template <int B_T>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 6 : 4))
bifp4_moe_sm120_a8_kernel(
    const uint4 * __restrict__ W_a8,               // [E, N/64, num_k256, 4, 32]
    const uint2 * __restrict__ S_a8,               // [E, N/64, num_k256, 4, 8]
    const uint32_t * __restrict__ X_fp8,           // [B_in, K/4]
    const float * __restrict__ X_scale,            // [B_in, K/128]
    const int32_t * __restrict__ sorted_token_ids, // [max_blocks * B_T]
    const int32_t * __restrict__ block_expert_ids, // [max_blocks]
    const int32_t * __restrict__ num_active_blocks,// [1]
    const float * __restrict__ routing_weights,    // [M] or nullptr
    __nv_bfloat16 * __restrict__ Y_bf16,           // [M, N]
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int top_k_div, int N, int K
) {
    int bt = blockIdx.z;
    if (bt >= num_active_blocks[0]) return;

    constexpr int NB = B_T / 8;
    constexpr bool FULL_K256 = (B_T <= 32);
    constexpr int X_STRIDE = FULL_K256 ? 68 : 36;

    __shared__ uint32_t X8_smem[2][B_T][X_STRIDE];
    __shared__ float    Xsc_smem[2][B_T][FULL_K256 ? 2 : 1];
    __shared__ int32_t  out_slot_smem[B_T];
    __shared__ int32_t  in_row_smem[B_T];
    __shared__ int      is_last_cta;

    int tid     = threadIdx.x;
    int wid     = tid >> 5;
    int lane    = tid & 31;
    int g       = lane >> 2;
    int tg      = lane & 3;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int num_nt  = gridDim.x;
    int split_k = gridDim.y;

    int num_g    = K >> 7;
    int num_k256 = (num_g + 1) >> 1;
    int base_k   = num_k256 / split_k;
    int rem_k    = num_k256 % split_k;
    int k_start  = sk * base_k + min(sk, rem_k);
    int k_steps  = base_k + (sk < rem_k ? 1 : 0);
    if (k_steps <= 0) return;

    int expert_id = block_expert_ids[bt];
    if (tid < B_T) {
        int pid = sorted_token_ids[bt * B_T + tid];
        out_slot_smem[tid] = pid;
        in_row_smem[tid] = (pid >= 0) ? ((top_k_div > 1) ? (pid / top_k_div) : pid) : -1;
    }
    __syncthreads();

    int k_u32 = K >> 2;

    float acc[NB][4];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }

    size_t exp_nt_k = ((size_t)expert_id * num_nt + nt) * num_k256;
    const uint4 *W_base = W_a8 + exp_nt_k * 128 + wid * 32 + lane;
    const uint2 *S_base = S_a8 + exp_nt_k * 32  + wid * 8  + g;

    auto run_k128_group = [&](uint32_t w_lo, uint32_t w_hi, uint32_t sf_u32, int stage, int col_off, int sc_slot) {
        __half2 sh = *reinterpret_cast<const __half2*>(&sf_u32);
        float sw_lo = __low2float(sh);
        float sw_hi = __high2float(sh);

        float t[NB][4];
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            t[nb][0] = 0.0f; t[nb][1] = 0.0f; t[nb][2] = 0.0f; t[nb][3] = 0.0f;
        }

        uint32_t ws[2] = {w_lo, w_hi};
        #pragma unroll
        for (int c64 = 0; c64 < 2; ++c64) {
            uint32_t w = ws[c64];
            uint32_t a0 = ((w >> 2) & 0x20202020u) | 0x08080808u;
            uint32_t a1 = ((w >> 1) & 0x20202020u) | 0x08080808u;
            uint32_t a2 = ( w       & 0x20202020u) | 0x08080808u;
            uint32_t a3 = ((w << 1) & 0x20202020u) | 0x08080808u;
            int k32_a = c64 * 2;
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0 = X8_smem[stage][br][col_off + k32_a * 8 + tg];
                uint32_t b1 = X8_smem[stage][br][col_off + k32_a * 8 + 4 + tg];
                mma_sm120_f8f6f4_m16n8k32(t[nb][0], t[nb][1], t[nb][2], t[nb][3], a0, a1, a2, a3, b0, b1, t[nb][0], t[nb][1], t[nb][2], t[nb][3]);
            }

            uint32_t a4 = ((w << 2) & 0x20202020u) | 0x08080808u;
            uint32_t a5 = ((w << 3) & 0x20202020u) | 0x08080808u;
            uint32_t a6 = ((w << 4) & 0x20202020u) | 0x08080808u;
            uint32_t a7 = ((w << 5) & 0x20202020u) | 0x08080808u;
            int k32_b = c64 * 2 + 1;
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0 = X8_smem[stage][br][col_off + k32_b * 8 + tg];
                uint32_t b1 = X8_smem[stage][br][col_off + k32_b * 8 + 4 + tg];
                mma_sm120_f8f6f4_m16n8k32(t[nb][0], t[nb][1], t[nb][2], t[nb][3], a4, a5, a6, a7, b0, b1, t[nb][0], t[nb][1], t[nb][2], t[nb][3]);
            }
        }

        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            float xsc0 = Xsc_smem[stage][nb * 8 + tg * 2 + 0][sc_slot];
            float xsc1 = Xsc_smem[stage][nb * 8 + tg * 2 + 1][sc_slot];
            acc[nb][0] = fmaf(t[nb][0], sw_lo * xsc0, acc[nb][0]);
            acc[nb][1] = fmaf(t[nb][1], sw_lo * xsc1, acc[nb][1]);
            acc[nb][2] = fmaf(t[nb][2], sw_hi * xsc0, acc[nb][2]);
            acc[nb][3] = fmaf(t[nb][3], sw_hi * xsc1, acc[nb][3]);
        }
    };

    if constexpr (FULL_K256) {
        auto load_x8_256 = [&](int stage, int kt) {
            int col0 = kt * 64;
            constexpr int TOT_X = B_T * 64;
            #pragma unroll
            for (int idx = tid; idx < TOT_X; idx += 128) {
                int br = idx >> 6;
                int xc = idx & 63;
                int gb = in_row_smem[br];
                int gx = col0 + xc;
                X8_smem[stage][br][xc] = (gb >= 0 && gx < k_u32) ? __ldg(&X_fp8[(size_t)gb * k_u32 + gx]) : 0u;
            }
            int g0 = kt * 2;
            int g1 = g0 + 1;
            if (tid < B_T) {
                int gb = in_row_smem[tid];
                Xsc_smem[stage][tid][0] = (gb >= 0) ? __ldg(&X_scale[(size_t)gb * num_g + g0]) : 0.0f;
                Xsc_smem[stage][tid][1] = (gb >= 0 && g1 < num_g) ? __ldg(&X_scale[(size_t)gb * num_g + g1]) : 0.0f;
            }
        };

        load_x8_256(0, k_start);
        uint4 w_cur = __ldg(W_base + (size_t)k_start * 128);
        uint2 s_cur = __ldg(S_base + (size_t)k_start * 32);
        __syncthreads();

        for (int ks = 0; ks < k_steps; ++ks) {
            int cur = ks & 1;
            int nxt = cur ^ 1;
            int g1 = (k_start + ks) * 2 + 1;

            uint4 w_nxt;
            uint2 s_nxt;
            if (ks + 1 < k_steps) {
                int kt_nxt = k_start + ks + 1;
                load_x8_256(nxt, kt_nxt);
                w_nxt = __ldg(W_base + (size_t)kt_nxt * 128);
                s_nxt = __ldg(S_base + (size_t)kt_nxt * 32);
            }

            run_k128_group(w_cur.x, w_cur.y, s_cur.x, cur, 0, 0);
            if (g1 < num_g) {
                run_k128_group(w_cur.z, w_cur.w, s_cur.y, cur, 32, 1);
            }

            if (ks + 1 < k_steps) {
                w_cur = w_nxt;
                s_cur = s_nxt;
                __syncthreads();
            }
        }
    } else {
        auto load_x8_128 = [&](int stage, int gk) {
            constexpr int TOT_X = B_T * 32;
            #pragma unroll
            for (int idx = tid; idx < TOT_X; idx += 128) {
                int br = idx >> 5;
                int xc = idx & 31;
                int gb = in_row_smem[br];
                X8_smem[stage][br][xc] = (gb >= 0) ? __ldg(&X_fp8[(size_t)gb * k_u32 + (size_t)gk * 32 + xc]) : 0u;
            }
            if (tid < B_T) {
                int gb = in_row_smem[tid];
                Xsc_smem[stage][tid][0] = (gb >= 0) ? __ldg(&X_scale[(size_t)gb * num_g + gk]) : 0.0f;
            }
        };

        load_x8_128(0, k_start * 2);
        uint4 w_cur = __ldg(W_base + (size_t)k_start * 128);
        uint2 s_cur = __ldg(S_base + (size_t)k_start * 32);
        __syncthreads();

        for (int ks = 0; ks < k_steps; ++ks) {
            int g0 = (k_start + ks) * 2;
            int g1 = g0 + 1;

            if (g1 < num_g) load_x8_128(1, g1);
            run_k128_group(w_cur.x, w_cur.y, s_cur.x, 0, 0, 0);
            if (g1 < num_g) __syncthreads();

            uint4 w_nxt;
            uint2 s_nxt;
            if (ks + 1 < k_steps) {
                int kt_nxt = k_start + ks + 1;
                load_x8_128(0, kt_nxt * 2);
                w_nxt = __ldg(W_base + (size_t)kt_nxt * 128);
                s_nxt = __ldg(S_base + (size_t)kt_nxt * 32);
            }
            if (g1 < num_g) {
                run_k128_group(w_cur.z, w_cur.w, s_cur.y, 1, 0, 0);
            }
            if (ks + 1 < k_steps) {
                w_cur = w_nxt;
                s_cur = s_nxt;
                __syncthreads();
            }
        }
    }

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;

    if (split_k == 1) {
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int out0 = out_slot_smem[nb * 8 + tg * 2];
            int out1 = out_slot_smem[nb * 8 + tg * 2 + 1];
            if (out0 >= 0) {
                float rw0 = routing_weights ? __ldg(&routing_weights[out0]) : 1.0f;
                Y_bf16[(size_t)out0 * N + row_lo] = __float2bfloat16(acc[nb][0] * rw0);
                Y_bf16[(size_t)out0 * N + row_hi] = __float2bfloat16(acc[nb][2] * rw0);
            }
            if (out1 >= 0) {
                float rw1 = routing_weights ? __ldg(&routing_weights[out1]) : 1.0f;
                Y_bf16[(size_t)out1 * N + row_lo] = __float2bfloat16(acc[nb][1] * rw1);
                Y_bf16[(size_t)out1 * N + row_hi] = __float2bfloat16(acc[nb][3] * rw1);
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
                int out0 = out_slot_smem[nb * 8 + tg * 2];
                int out1 = out_slot_smem[nb * 8 + tg * 2 + 1];
                if (out0 >= 0) {
                    float rw0 = routing_weights ? __ldg(&routing_weights[out0]) : 1.0f;
                    Y_bf16[(size_t)out0 * N + row_lo] = __float2bfloat16(s0 * rw0);
                    Y_bf16[(size_t)out0 * N + row_hi] = __float2bfloat16(s2 * rw0);
                }
                if (out1 >= 0) {
                    float rw1 = routing_weights ? __ldg(&routing_weights[out1]) : 1.0f;
                    Y_bf16[(size_t)out1 * N + row_lo] = __float2bfloat16(s1 * rw1);
                    Y_bf16[(size_t)out1 * N + row_hi] = __float2bfloat16(s3 * rw1);
                }
            }
        }
    }
}

// =============================================================================
// C ABI Launchers
// =============================================================================
extern "C" {

void bifp4_dequant_sm120_a8_to_bf16(
    const uint4 *W_a8, const uint2 *S_a8, __nv_bfloat16 *W_bf16, int N, int K, cudaStream_t st
) {
    dim3 grid(N / 64, ((K / 128) + 1) / 2);
    dequant_bifp4_sm120_a8_to_bf16_kernel<<<grid, 128, 0, st>>>(W_a8, S_a8, W_bf16, N, K);
}

void trifp4_dequant_sm120_a8_to_bf16(
    const uint4 *W_a8, const __half2 *S_a8, __nv_bfloat16 *W_bf16, int N, int K, cudaStream_t st
) {
    dim3 grid(N / 64, K / 128);
    dequant_trifp4_sm120_a8_to_bf16_kernel<<<grid, 128, 0, st>>>(W_a8, S_a8, W_bf16, N, K);
}

void bifp4_pack_sm120(
    const int8_t *signs, const __half *scales_f16, const float *alpha_row,
    uint4 *W_a4, uint32_t *S_a4, uint4 *W_a8, uint2 *S_a8,
    int N, int K, cudaStream_t st
) {
    int num_g = K / 128;
    int num_k256 = (num_g + 1) / 2;
    dim3 grid(N / 64, num_k256);
    pack_bifp4_sm120_kernel<<<grid, 128, 0, st>>>(signs, scales_f16, alpha_row, W_a4, S_a4, W_a8, S_a8, N, K);
}

void bifp4_sm120_a4_forward(
    const uint4 *W_a4, const uint32_t *S_a4, const float *alpha_row,
    const uint32_t *X_fp4, const uint32_t *X_sf,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int B, int N, int K, int bt_override, int sk_override, cudaStream_t st
) {
    int bt = (bt_override > 0) ? bt_override : (B <= 8 ? 8 : (B <= 16 ? 16 : (B <= 32 ? 32 : 64)));
    int num_nt   = N / 64;
    int num_bt   = (B + bt - 1) / bt;
    int num_k256 = ((K / 128) + 1) / 2;
    int sk = (sk_override > 0) ? sk_override : max(1, (1020 / (num_nt * num_bt)));
    int max_sk = (sk_override > 0) ? num_k256 : max(1, num_k256 / 4);
    if (sk > max_sk) sk = max_sk;
    dim3 grid(num_nt, sk, num_bt);
    if (bt == 8)       bifp4_sm120_a4_kernel<8><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K);
    else if (bt == 16) bifp4_sm120_a4_kernel<16><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K);
    else if (bt == 32) bifp4_sm120_a4_kernel<32><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K);
    else               bifp4_sm120_a4_kernel<64><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K);
}

void bifp4_sm120_a8_forward(
    const uint4 *W_a8, const uint2 *S_a8,
    const uint32_t *X_fp8, const float *X_scale,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int B, int N, int K, int bt_override, int sk_override, cudaStream_t st
) {
    int bt = (bt_override > 0) ? bt_override : (B <= 8 ? 8 : (B <= 16 ? 16 : (B <= 32 ? 32 : 64)));
    int num_nt   = N / 64;
    int num_bt   = (B + bt - 1) / bt;
    int num_k256 = ((K / 128) + 1) / 2;
    int sk = (sk_override > 0) ? sk_override : max(1, (1020 / (num_nt * num_bt)));
    int max_sk = (sk_override > 0) ? num_k256 : max(1, num_k256 / 4);
    if (sk > max_sk) sk = max_sk;
    dim3 grid(num_nt, sk, num_bt);
    if (bt == 8)       bifp4_sm120_a8_kernel<8><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K);
    else if (bt == 16) bifp4_sm120_a8_kernel<16><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K);
    else if (bt == 32) bifp4_sm120_a8_kernel<32><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K);
    else               bifp4_sm120_a8_kernel<64><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K);
}

void trifp4_pack_sm120(
    const int8_t *codes, const __half *scales_f16, const float *alpha_row,
    uint4 *W_a4, uint16_t *S_a4, uint4 *W_a8, __half2 *S_a8,
    int N, int K, cudaStream_t st
) {
    dim3 grid(N / 64, K / 128);
    pack_trifp4_sm120_kernel<<<grid, 128, 0, st>>>(codes, scales_f16, alpha_row, W_a4, S_a4, W_a8, S_a8, N, K);
}

void trifp4_sm120_a4_forward(
    const uint4 *W_a4, const uint16_t *S_a4, const float *alpha_row,
    const uint32_t *X_fp4, const uint32_t *X_sf,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int B, int N, int K, int bt_override, int sk_override, cudaStream_t st
) {
    int bt = (bt_override > 0) ? bt_override : (B <= 8 ? 8 : (B <= 16 ? 16 : (B <= 32 ? 32 : 64)));
    int num_nt = N / 64;
    int num_bt = (B + bt - 1) / bt;
    int num_g  = K / 128;
    int sk = (sk_override > 0) ? sk_override : max(1, (1020 / (num_nt * num_bt)));
    if (sk > num_g) sk = num_g;
    dim3 grid(num_nt, sk, num_bt);
    if (bt == 8)       trifp4_sm120_a4_kernel<8><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K);
    else if (bt == 16) trifp4_sm120_a4_kernel<16><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K);
    else if (bt == 32) trifp4_sm120_a4_kernel<32><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K);
    else               trifp4_sm120_a4_kernel<64><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K);
}

void trifp4_sm120_a8_forward(
    const uint4 *W_a8, const __half2 *S_a8,
    const uint32_t *X_fp8, const float *X_scale,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int B, int N, int K, int bt_override, int sk_override, cudaStream_t st
) {
    int bt = (bt_override > 0) ? bt_override : (B <= 8 ? 8 : (B <= 16 ? 16 : (B <= 32 ? 32 : 64)));
    int num_nt = N / 64;
    int num_bt = (B + bt - 1) / bt;
    int num_g  = K / 128;
    int sk = (sk_override > 0) ? sk_override : max(1, (1020 / (num_nt * num_bt)));
    if (sk > num_g) sk = num_g;
    dim3 grid(num_nt, sk, num_bt);
    if (bt == 8)       trifp4_sm120_a8_kernel<8><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K);
    else if (bt == 16) trifp4_sm120_a8_kernel<16><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K);
    else if (bt == 32) trifp4_sm120_a8_kernel<32><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K);
    else               trifp4_sm120_a8_kernel<64><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K);
}

void bifp4_pack_moe_sm120(
    const int8_t *signs, const __half *scales_f16, const float *alpha_row,
    uint4 *W_a4, uint32_t *S_a4, uint4 *W_a8, uint2 *S_a8,
    int E, int N, int K, cudaStream_t st
) {
    int num_g = K / 128;
    int num_k256 = (num_g + 1) / 2;
    dim3 grid(N / 64, num_k256, E);
    pack_bifp4_moe_sm120_kernel<<<grid, 128, 0, st>>>(signs, scales_f16, alpha_row, W_a4, S_a4, W_a8, S_a8, E, N, K);
}

void bifp4_moe_sm120_a4_forward(
    const uint4 *W_a4, const uint32_t *S_a4, const float *alpha_row,
    const uint32_t *X_fp4, const uint32_t *X_sf,
    const int32_t *sorted_token_ids, const int32_t *block_expert_ids, const int32_t *num_active_blocks,
    const float *routing_weights,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int max_blocks, int top_k_div, int N, int K, int bt, int sk_override, cudaStream_t st
) {
    int num_nt   = N / 64;
    int num_k256 = ((K / 128) + 1) / 2;
    int sk = (sk_override > 0) ? sk_override : max(1, (1020 / max(1, num_nt * max_blocks)));
    int max_sk = (sk_override > 0) ? num_k256 : max(1, num_k256 / 2);
    if (sk > max_sk) sk = max_sk;
    if (max_blocks * num_nt > 32768) sk = 1;
    dim3 grid(num_nt, sk, max_blocks);
    if (bt == 8)       bifp4_moe_sm120_a4_kernel<8><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, top_k_div, N, K);
    else if (bt == 16) bifp4_moe_sm120_a4_kernel<16><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, top_k_div, N, K);
    else if (bt == 32) bifp4_moe_sm120_a4_kernel<32><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, top_k_div, N, K);
    else               bifp4_moe_sm120_a4_kernel<64><<<grid, 128, 0, st>>>(W_a4, S_a4, alpha_row, X_fp4, X_sf, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, top_k_div, N, K);
}

void bifp4_moe_sm120_a8_forward(
    const uint4 *W_a8, const uint2 *S_a8,
    const uint32_t *X_fp8, const float *X_scale,
    const int32_t *sorted_token_ids, const int32_t *block_expert_ids, const int32_t *num_active_blocks,
    const float *routing_weights,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int max_blocks, int top_k_div, int N, int K, int bt, int sk_override, cudaStream_t st
) {
    int num_nt   = N / 64;
    int num_k256 = ((K / 128) + 1) / 2;
    int sk = (sk_override > 0) ? sk_override : max(1, (1020 / max(1, num_nt * max_blocks)));
    int max_sk = (sk_override > 0) ? num_k256 : max(1, num_k256 / 2);
    if (sk > max_sk) sk = max_sk;
    if (max_blocks * num_nt > 32768) sk = 1;
    dim3 grid(num_nt, sk, max_blocks);
    if (bt == 8)       bifp4_moe_sm120_a8_kernel<8><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, top_k_div, N, K);
    else if (bt == 16) bifp4_moe_sm120_a8_kernel<16><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, top_k_div, N, K);
    else if (bt == 32) bifp4_moe_sm120_a8_kernel<32><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, top_k_div, N, K);
    else               bifp4_moe_sm120_a8_kernel<64><<<grid, 128, 0, st>>>(W_a8, S_a8, X_fp8, X_scale, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, top_k_div, N, K);
}

} // extern "C"
