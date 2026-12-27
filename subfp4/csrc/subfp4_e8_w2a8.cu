/*
 * SubFP4 Tier-1 (`subfp4_e8_w2a8.cu`):
 * Zero-Spill Native Blackwell `W2A8` (`kind::mxf8f6f4`: `E2M1 × E4M3`, `UE8M0` block_scale)
 * Dense + Persistent Stream-K MoE Engine (`sm_120a`: RTX PRO 6000 / RTX 5090)
 * ============================================================================================
 * Additive zero-checkpoint-rewrite engine operating directly on the exact unified `W_a4`,
 * `S128_ue`, `S16_ue`, and `alpha_row` buffers of `packed_e8_v1` (ZERO weight duplication!):
 *   1. Fused zero-SMEM `RHT_128 -> MXFP8 (E4M3 + UE8M0)` activation quantizers (`Dense`,
 *      `MoE Contiguous`, and `MoE Gather` via `sorted_ids`) using ceil-to-pow2 `UE8M0` scales
 *      (peak strictly in `(224, 448]` -> ZERO clipping!) and k32-permuted layout matching
 *      `W_a4`'s natural `(lo4, hi4)` order with ZERO warp shuffles!
 *   2. Native Blackwell `sm_120a` Tensor Core MMA:
 *        `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0`
 *      - `GS=128` (`IS_GS16 == false`): executes 4x `K=32` MMAs inside each `K=128` block with
 *        unit `scale_a = 0x7F7F7F7Fu` (`2^0 = 1.0`) and exact per-32 activation `scale_b`
 *        (`byte_id_b = 0, 1, 2, 3`) into local FP32 `t[4]`, then multiplies ONCE by the exact
 *        `GS=128 UE4M3` weight scale (0.000000 scale error vs `W2A16`!).
 *      - `GS=16` (`IS_GS16 == true`): exploits exact `W_a4` thread-group split (`tg < 2` holds
 *        exclusively `k=0..15`, `tg >= 2` holds exclusively `k=16..31`) to execute exact 2-half
 *        masked `m16n8k32` MMAs scaled by exact `GS=16 UE4M3` weight scales (0.000000 scale error!).
 *   3. Works natively for ANY `K % 128 == 0` (`K_STAGE = 128`, `0` bank conflicts via XOR swizzle,
 *      `cp.async.cg.16`, `ldmatrix.x4`, `STG.128` epilogue, `0` PTXAS register spills, `0 B` stack!).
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

namespace e8w2a8 {

// =============================================================================
// Shared Zero-SFU `2.06 KB` E8 Decoder, `RHT_128`, & `E2M1 -> mxf8f6f4` Unpack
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

// Convert 8 packed OCP E2M1 nibbles `[n7..n0]` -> 2x `kind::mxf8f6f4` registers
// where each 4-bit E2M1 resides in bits [5:2] of its 8-bit container (0x00..0x3C):
//   r_lo = [n3<<2, n2<<2, n1<<2, n0<<2],  r_hi = [n7<<2, n6<<2, n5<<2, n4<<2].
__device__ __forceinline__ void e2m1x8_to_mxf8f6f4_pair(uint32_t u, uint32_t &r_lo, uint32_t &r_hi) {
    uint32_t plo = __byte_perm(u, 0u, 0x1100u);
    uint32_t phi = __byte_perm(u, 0u, 0x3322u);
    r_lo = ((plo << 2) & 0x003C003Cu) | ((plo >> 2) & 0x3C003C00u);
    r_hi = ((phi << 2) & 0x003C003Cu) | ((phi >> 2) & 0x3C003C00u);
}

__device__ __forceinline__ __nv_bfloat162 u32_to_bf162(uint32_t u) {
    __nv_bfloat162 b;
    memcpy(&b, &u, 4);
    return b;
}

__device__ __forceinline__ float ue4m3_byte_to_float(uint8_t b) {
    __nv_fp8_storage_t s = static_cast<__nv_fp8_storage_t>(b & 0x7Fu);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
    return __half2float(__half(hr));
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

__device__ __forceinline__ void quant_block32_mxfp8_store(
    const float v[8],
    int sub16,
    int g,
    uint32_t * __restrict__ dst_x_u32,
    uint32_t * __restrict__ dst_sf_u32
) {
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
        // Ceil power-of-two scale: sf_val = 2^(exp_u8 - 127) >= m / 448.0 -> peak in (224, 448], 0 clipping!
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
    dst_x_u32[u32_base + tg]     = cvt4(v[0], v[1], v[2], v[3]);
    dst_x_u32[u32_base + 4 + tg] = cvt4(v[4], v[5], v[6], v[7]);

    uint32_t s0 = exp_u8;
    uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 4, 16);
    uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 8, 16);
    uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 12, 16);
    if (sub16 == 0) {
        dst_sf_u32[g] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// =============================================================================
// SM120 Native `kind::mxf8f6f4` MMA + Memory Helpers
// =============================================================================
#ifdef SUBFP4_ARCH_SM120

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

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t &r0, uint32_t &r1, const void *smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void cp_async_cg_16_z(void *smem_dst, const void *gmem_src, int src_bytes) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory"); }

struct StreamKIter {
    int total_tiles, dp_tiles, sk_tiles, num_k, sk_iters, active_p, my_p, total_p;
    int dp_cur, sk_cur, sk_end;

    __device__ __forceinline__ void init(
        int active_m_tiles, int num_n_tiles, int k_units, int p_id, int p_count, int enable_sk
    ) {
        total_tiles = active_m_tiles * num_n_tiles;
        num_k       = k_units;
        my_p        = p_id;
        total_p     = p_count;
        if (total_tiles <= 0 || k_units <= 0) {
            dp_tiles = sk_tiles = sk_iters = active_p = dp_cur = sk_cur = sk_end = 0;
            return;
        }
        int full_waves = total_tiles / p_count;
        int rem_tiles  = total_tiles % p_count;
        if (!enable_sk || rem_tiles == 0) {
            dp_tiles = total_tiles;
            sk_tiles = 0;
        } else if (full_waves == 0) {
            dp_tiles = 0;
            sk_tiles = total_tiles;
        } else if (enable_sk == 1) {
            if (rem_tiles * 10 >= p_count * 7) {
                dp_tiles = total_tiles;
                sk_tiles = 0;
            } else {
                dp_tiles = full_waves * p_count;
                sk_tiles = rem_tiles;
            }
        } else {
            dp_tiles = (full_waves - 1) * p_count;
            sk_tiles = p_count + rem_tiles;
        }
        sk_iters = sk_tiles * num_k;
        active_p = (sk_iters < p_count) ? sk_iters : p_count;
        dp_cur   = p_id;
        if (sk_tiles > 0 && p_id < active_p) {
            sk_cur = static_cast<int>((static_cast<uint64_t>(p_id) * sk_iters) / active_p);
            sk_end = static_cast<int>((static_cast<uint64_t>(p_id + 1) * sk_iters) / active_p);
        } else {
            sk_cur = sk_end = 0;
        }
    }

    __device__ __forceinline__ bool next(
        int &t_idx, int &k_beg, int &k_end, bool &is_split, int &t_local, int &p_first, int &p_last
    ) {
        if (dp_cur < dp_tiles) {
            t_idx    = dp_cur;
            k_beg    = 0;
            k_end    = num_k;
            is_split = false;
            t_local  = -1;
            p_first  = p_last = 0;
            dp_cur  += total_p;
            return true;
        }
        if (sk_cur < sk_end) {
            t_local      = sk_cur / num_k;
            int t_beg    = t_local * num_k;
            int t_end    = t_beg + num_k;
            k_beg        = sk_cur - t_beg;
            int e_abs    = (sk_end < t_end) ? sk_end : t_end;
            k_end        = e_abs - t_beg;
            is_split     = (k_beg > 0) || (k_end < num_k);
            if (is_split) {
                p_first = static_cast<int>((static_cast<uint64_t>(t_beg + 1) * active_p - 1) / sk_iters);
                p_last  = static_cast<int>((static_cast<uint64_t>(t_end)     * active_p - 1) / sk_iters);
            } else {
                p_first = p_last = 0;
            }
            t_idx  = dp_tiles + t_local;
            sk_cur = e_abs;
            return true;
        }
        return false;
    }
};

// =============================================================================
// 1. Fused Online `RHT_128 -> MXFP8 (E4M3 + UE8M0)` Quantizers (0 SMEM!)
// =============================================================================
template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_quant_mxfp8_sm120_kernel(
    const __nv_bfloat16 * __restrict__ X,
    const float * __restrict__ rht_signs,
    uint32_t * __restrict__ X_fp8_u32,  // [M, K/4] (permuted per-k32)
    uint32_t * __restrict__ X_sf_u32,   // [M, K/128] (4x UE8M0 bytes per K=128)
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

    quant_block32_mxfp8_store(
        v, sub16, g,
        X_fp8_u32 + (size_t)row * (K >> 2),
        X_sf_u32  + (size_t)row * num_g
    );
}

template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_moe_gather_quant_mxfp8_sm120_kernel(
    const __nv_bfloat16 * __restrict__ X_bf16,
    const float * __restrict__ rht_signs,
    const int32_t * __restrict__ sorted_ids,
    const int32_t * __restrict__ num_active_blocks,
    uint32_t * __restrict__ X_out_fp8_u32,  // [max_slots, K/4]
    uint32_t * __restrict__ X_out_sf_u32,   // [max_slots, K/128]
    int M_T, int top_k_div, int K
) {
    int slot = blockIdx.x;
    if (slot >= num_active_blocks[0] * M_T) return;
    int pid = sorted_ids[slot];
    int tid = threadIdx.x;
    int num_g = K >> 7;
    uint32_t *dst_x  = X_out_fp8_u32 + (size_t)slot * (K >> 2);
    uint32_t *dst_sf = X_out_sf_u32  + (size_t)slot * num_g;
    if (pid < 0) {
        uint4 *d4 = reinterpret_cast<uint4*>(dst_x);
        for (int i = tid; i < (K >> 4); i += 256) d4[i] = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < num_g; i += 256) dst_sf[i] = 0x7F7F7F7Fu;
        return;
    }
    int in_row = (top_k_div > 1) ? (pid / top_k_div) : pid;
    const __nv_bfloat16 *src = X_bf16 + (size_t)in_row * K;
    int hw    = tid >> 4;
    int sub16 = tid & 15;

    for (int g = hw; g < num_g; g += 16) {
        int k_off = g * 128 + sub16 * 8;
        float v[8];
        load_bf16x8_apply_signs(
            src + k_off,
            (APPLY_RHT && rht_signs) ? (rht_signs + k_off) : nullptr,
            v
        );
        if constexpr (APPLY_RHT) {
            rht128_halfwarp8(v, sub16);
        }
        quant_block32_mxfp8_store(v, sub16, g, dst_x, dst_sf);
    }
}

// =============================================================================
// 2. Dense `sm_120a` Native `W2A8` (`kind::mxf8f6f4.m16n8k32`, `0` Spills!)
// =============================================================================
template <int B_T, bool IS_GS16>
__global__ void __launch_bounds__(128, (B_T <= 32 ? 6 : 4))
e8_dense_sm120_a8_kernel(
    const uint4 * __restrict__ W_a4,
    const uint16_t * __restrict__ S_gs128,
    const uint2 * __restrict__ S_gs16,
    const float * __restrict__ alpha_row,
    const uint32_t * __restrict__ X_fp8_u32,
    const uint32_t * __restrict__ X_sf_u32,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    constexpr int NB = B_T / 8;
    constexpr int X_STRIDE = 36;  // 32 uint32 (=128 FP8 bytes) + 4 pad -> 0 bank conflicts!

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

    const uint4    *W_base = W_a4 + ((size_t)nt * num_g) * 128 + wid * 32 + lane;
    const uint16_t *S128_b = S_gs128 ? (S_gs128 + ((size_t)nt * num_g) * 32 + wid * 8 + g) : nullptr;
    const uint2    *S16_b  = S_gs16  ? (S_gs16  + ((size_t)nt * num_g) * 64 + wid * 16 + (g << 1) + (tg & 1)) : nullptr;

    load_x128(0, k_start);
    uint4    w_cur  = __ldg(W_base + (size_t)k_start * 128);
    uint16_t s128_c = (!IS_GS16) ? __ldg(S128_b + (size_t)k_start * 32) : 0;
    uint2    s16_c  = ( IS_GS16) ? __ldg(S16_b  + (size_t)k_start * 64) : make_uint2(0u, 0u);
    __syncthreads();

    uint32_t m_ev = (tg < 2) ? 0xFFFFFFFFu : 0u;
    uint32_t m_od = ~m_ev;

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

        uint32_t ww[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};

        if constexpr (!IS_GS16) {
            float t[NB][4];
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                t[nb][0] = 0.0f; t[nb][1] = 0.0f; t[nb][2] = 0.0f; t[nb][3] = 0.0f;
            }

            auto run_p = [&](auto p_tag, uint32_t wword) {
                constexpr int P = decltype(p_tag)::value;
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
                    mma_sm120_mxf8f6f4_m16n8k32<P>(
                        t[nb][0], t[nb][1], t[nb][2], t[nb][3],
                        a0, a1, a2, a3, b0, b1,
                        t[nb][0], t[nb][1], t[nb][2], t[nb][3],
                        0x7F7F7F7Fu, sfb);
                }
            };
            run_p(std::integral_constant<int, 0>{}, ww[0]);
            run_p(std::integral_constant<int, 1>{}, ww[1]);
            run_p(std::integral_constant<int, 2>{}, ww[2]);
            run_p(std::integral_constant<int, 3>{}, ww[3]);

            float sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>(s128_c & 0xFFu));
            float sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>(s128_c >> 8));
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                acc[nb][0] = fmaf(t[nb][0], sw_lo, acc[nb][0]);
                acc[nb][1] = fmaf(t[nb][1], sw_lo, acc[nb][1]);
                acc[nb][2] = fmaf(t[nb][2], sw_hi, acc[nb][2]);
                acc[nb][3] = fmaf(t[nb][3], sw_hi, acc[nb][3]);
            }
        } else {
            uint32_t peer_x = __shfl_xor_sync(0xFFFFFFFFu, s16_c.x, 1, 4);
            uint32_t peer_y = __shfl_xor_sync(0xFFFFFFFFu, s16_c.y, 1, 4);
            bool odd_tg = (tg & 1) != 0;
            uint32_t sl_x = odd_tg ? peer_x : s16_c.x;
            uint32_t sl_y = odd_tg ? peer_y : s16_c.y;
            uint32_t sh_x = odd_tg ? s16_c.x : peer_x;
            uint32_t sh_y = odd_tg ? s16_c.y : peer_y;

            auto run_p_gs16 = [&](auto p_tag, uint32_t wword) {
                constexpr int P = decltype(p_tag)::value;
                uint32_t sl_w = (P < 2) ? sl_x : sl_y;
                uint32_t sh_w = (P < 2) ? sh_x : sh_y;
                constexpr int SH_EV = (P & 1) * 16;
                constexpr int SH_OD = SH_EV + 8;
                float sw_lo_ev = ue4m3_byte_to_float(static_cast<uint8_t>((sl_w >> SH_EV) & 0xFFu));
                float sw_hi_ev = ue4m3_byte_to_float(static_cast<uint8_t>((sh_w >> SH_EV) & 0xFFu));
                float sw_lo_od = ue4m3_byte_to_float(static_cast<uint8_t>((sl_w >> SH_OD) & 0xFFu));
                float sw_hi_od = ue4m3_byte_to_float(static_cast<uint8_t>((sh_w >> SH_OD) & 0xFFu));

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
            run_p_gs16(std::integral_constant<int, 0>{}, ww[0]);
            run_p_gs16(std::integral_constant<int, 1>{}, ww[1]);
            run_p_gs16(std::integral_constant<int, 2>{}, ww[2]);
            run_p_gs16(std::integral_constant<int, 3>{}, ww[3]);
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

// =============================================================================
// 3. Persistent Stream-K `sm_120a` MoE `W2A8` (`kind::mxf8f6f4`, `K_STAGE=128`, `0` Spills!)
// =============================================================================
template <int N_T, int M_T, int WARPS_N, int WARPS_M, bool IS_GS16>
__global__ void __launch_bounds__(WARPS_N * WARPS_M * 32, (WARPS_N * WARPS_M == 8) ? 2 : 4)
e8_moe_streamk_sm120_a8_kernel(
    const uint4 * __restrict__ W_a4,              // [E, N/64, num_g, 4, 32]
    const uint16_t * __restrict__ S128_ue,        // [E, N/64, num_g, 4, 8]
    const uint2 * __restrict__ S16_ue,            // [E, N/64, num_g, 4, 16]
    const float * __restrict__ alpha_row,         // [E, N]
    const uint4 * __restrict__ X_fp8_u4,          // [M_rows, K/16] (permuted per-k32)
    const uint32_t * __restrict__ X_sf_u32,       // [M_rows, K/128] (4x UE8M0)
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_row_start,
    const int32_t * __restrict__ tile_row_count,
    const int32_t * __restrict__ num_active_tiles,
    const int32_t * __restrict__ sorted_token_ids,
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int N, int K, int sorted_out, int fuse_relu2, int enable_sk
) {
    constexpr int NUM_WARPS = WARPS_N * WARPS_M;
    constexpr int THREADS   = NUM_WARPS * 32;
    constexpr int WN        = N_T / WARPS_N;
    constexpr int WM        = M_T / WARPS_M;
    constexpr int RN        = WN / 16;
    constexpr int NB        = WM / 8;
    constexpr int STAGES    = (M_T == 64) ? 2 : 3;
    constexpr int EPI_M_BLK = (M_T >= 32) ? 32 : M_T;

    constexpr size_t X_BYTES        = STAGES * M_T * 8 * sizeof(uint4);
    constexpr size_t XSF_BYTES      = STAGES * M_T * sizeof(uint32_t);
    constexpr size_t EPI_STRIDE_U16 = N_T + 8;
    constexpr size_t EPI_BYTES      = EPI_M_BLK * EPI_STRIDE_U16 * sizeof(uint16_t);
    constexpr size_t MAIN_BYTES     = (X_BYTES + XSF_BYTES > EPI_BYTES) ? (X_BYTES + XSF_BYTES) : EPI_BYTES;

    __shared__ alignas(128) uint8_t smem_raw[MAIN_BYTES];
    __shared__ uint32_t s_tbl[528];
    __shared__ int32_t  s_out_ids[M_T];
    __shared__ float    s_rw[M_T];
    __shared__ int      s_is_last;
    __shared__ int      s_tile_meta[6];  // [nt, expert_id, t_local, p_first, p_last, is_split]

    auto X_smem   = reinterpret_cast<uint4(*)[M_T][8]>(smem_raw);
    auto Xsf_smem = reinterpret_cast<uint32_t(*)[M_T]>(smem_raw + X_BYTES);
    auto EPI_u16  = reinterpret_cast<uint16_t(*)[EPI_STRIDE_U16]>(smem_raw);

    int tid  = threadIdx.x;
    for (int i = tid; i < 528; i += THREADS) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    __syncthreads();

    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int wn   = wid % WARPS_N;
    int wm   = wid / WARPS_N;

    int num_nt64 = N >> 6;
    int num_nt   = N / N_T;
    int num_g    = K >> 7;
    int k_u4     = K >> 4;  // K bytes / 16B per uint4
    int active_m = num_active_tiles[0];

    StreamKIter iter;
    iter.init(active_m, num_nt, num_g, blockIdx.x, gridDim.x, enable_sk);
    if (iter.total_tiles <= 0) return;

    int ldm_sub_m = lane >> 4;
    int ldm_sub_k = (lane >> 3) & 1;
    int ldm_r7    = lane & 7;

    int t_idx, k_beg, k_end, t_local, p_first, p_last;
    bool is_split;
    while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
        int bt = t_idx / num_nt;
        int nt = t_idx % num_nt;
        int expert_id = tile_expert[bt];
        int row_start = tile_row_start ? tile_row_start[bt] : (bt * M_T);
        int row_count = tile_row_count ? tile_row_count[bt] : M_T;
        int seg_k     = k_end - k_beg;
        if constexpr (IS_GS16 && M_T == 64) {
            if (tid == 0) {
                s_tile_meta[0] = nt;
                s_tile_meta[1] = expert_id;
                s_tile_meta[2] = t_local;
                s_tile_meta[3] = p_first;
                s_tile_meta[4] = p_last;
                s_tile_meta[5] = is_split ? 1 : 0;
            }
        }

        auto issue_load_k128 = [&](int stg, int gk) {
            constexpr int TOT_U4 = M_T * 8;
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += THREADS) {
                int r    = idx >> 3;
                int c    = idx & 7;
                int sw_c = c ^ (r & 7);
                bool valid = (r < row_count);
                const uint4 *src = valid ? (X_fp8_u4 + (size_t)(row_start + r) * k_u4 + (size_t)gk * 8 + c) : X_fp8_u4;
                cp_async_cg_16_z(&X_smem[stg][r][sw_c], src, valid ? 16 : 0);
            }
            #pragma unroll
            for (int r = tid; r < M_T; r += THREADS) {
                bool valid = (r < row_count);
                Xsf_smem[stg][r] = valid ? __ldg(&X_sf_u32[(size_t)(row_start + r) * num_g + gk]) : 0x7F7F7F7Fu;
            }
        };

        int strip0 = nt * (N_T >> 4) + wn * RN;
        int nt64_i = strip0 >> 2;
        int wsub0  = strip0 & 3;
        size_t base_tile = ((size_t)expert_id * num_nt64 + nt64_i) * num_g;
        const uint4    *W_base = W_a4 + base_tile * 128 + wsub0 * 32 + lane;
        const uint16_t *S128_b = (!IS_GS16 && S128_ue) ? (S128_ue + base_tile * 32  + wsub0 * 8  + g)    : nullptr;
        const uint2    *S16_b  = ( IS_GS16 && S16_ue)  ? (S16_ue  + base_tile * 64  + wsub0 * 16 + (g << 1) + (tg & 1)) : nullptr;

        float acc[RN][NB][4];
        #pragma unroll
        for (int rn = 0; rn < RN; ++rn)
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb)
                acc[rn][nb][0] = acc[rn][nb][1] = acc[rn][nb][2] = acc[rn][nb][3] = 0.0f;

        int preload = (seg_k < (STAGES - 1)) ? seg_k : (STAGES - 1);
        for (int p = 0; p < preload; ++p) {
            issue_load_k128(p, k_beg + p);
            cp_async_commit();
        }

        for (int ks = 0; ks < seg_k; ++ks) {
            int cur = ks % STAGES;
            int gk  = k_beg + ks;

            if constexpr (STAGES == 3) {
                if (ks + 1 < seg_k) cp_async_wait<1>();
                else cp_async_wait<0>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            if (ks + preload < seg_k) {
                issue_load_k128((ks + preload) % STAGES, k_beg + ks + preload);
                cp_async_commit();
            }

            if constexpr (!IS_GS16) {
                const uint4    *W_g   = W_base + (size_t)gk * 128;
                const uint16_t *S128g = S128_b + (size_t)gk * 32;
                uint32_t sfb[NB];
                #pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    sfb[nb] = Xsf_smem[cur][wm * WM + nb * 8 + g];
                }

                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) {
                    uint4 w4 = __ldg(W_g + rn * 32);
                    uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
                    float t[NB][4];
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        t[nb][0] = 0.0f; t[nb][1] = 0.0f; t[nb][2] = 0.0f; t[nb][3] = 0.0f;
                    }

                    auto run_p = [&](auto p_tag, uint32_t wword) {
                        constexpr int P = decltype(p_tag)::value;
                        uint32_t u_lo = decode_e8_e2m1_2kb(s_tbl, wword & 0xFFFFu);
                        uint32_t u_hi = decode_e8_e2m1_2kb(s_tbl, wword >> 16);
                        uint32_t a0, a1, a2, a3;
                        e2m1x8_to_mxf8f6f4_pair(u_lo, a0, a2);
                        e2m1x8_to_mxf8f6f4_pair(u_hi, a1, a3);

                        if constexpr (NB == 1) {
                            int r_loc = wm * WM + ldm_r7;
                            int c_loc = (P * 2 + ldm_sub_k) ^ (r_loc & 7);
                            uint32_t b0, b1;
                            ldmatrix_x2(b0, b1, &X_smem[cur][r_loc][c_loc]);
                            mma_sm120_mxf8f6f4_m16n8k32<P>(
                                t[0][0], t[0][1], t[0][2], t[0][3],
                                a0, a1, a2, a3, b0, b1,
                                t[0][0], t[0][1], t[0][2], t[0][3],
                                0x7F7F7F7Fu, sfb[0]);
                        } else {
                            #pragma unroll
                            for (int np = 0; np < NB; np += 2) {
                                int r_loc = wm * WM + (np + ldm_sub_m) * 8 + ldm_r7;
                                int c_loc = (P * 2 + ldm_sub_k) ^ (r_loc & 7);
                                uint32_t b00, b10, b01, b11;
                                ldmatrix_x4(b00, b10, b01, b11, &X_smem[cur][r_loc][c_loc]);
                                mma_sm120_mxf8f6f4_m16n8k32<P>(
                                    t[np][0], t[np][1], t[np][2], t[np][3],
                                    a0, a1, a2, a3, b00, b10,
                                    t[np][0], t[np][1], t[np][2], t[np][3],
                                    0x7F7F7F7Fu, sfb[np]);
                                mma_sm120_mxf8f6f4_m16n8k32<P>(
                                    t[np + 1][0], t[np + 1][1], t[np + 1][2], t[np + 1][3],
                                    a0, a1, a2, a3, b01, b11,
                                    t[np + 1][0], t[np + 1][1], t[np + 1][2], t[np + 1][3],
                                    0x7F7F7F7Fu, sfb[np + 1]);
                            }
                        }
                    };
                    run_p(std::integral_constant<int, 0>{}, ww[0]);
                    run_p(std::integral_constant<int, 1>{}, ww[1]);
                    run_p(std::integral_constant<int, 2>{}, ww[2]);
                    run_p(std::integral_constant<int, 3>{}, ww[3]);

                    uint16_t s16 = __ldg(S128g + rn * 8);
                    float sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>(s16 & 0xFFu));
                    float sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>(s16 >> 8));
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        acc[rn][nb][0] = fmaf(t[nb][0], sw_lo, acc[rn][nb][0]);
                        acc[rn][nb][1] = fmaf(t[nb][1], sw_lo, acc[rn][nb][1]);
                        acc[rn][nb][2] = fmaf(t[nb][2], sw_hi, acc[rn][nb][2]);
                        acc[rn][nb][3] = fmaf(t[nb][3], sw_hi, acc[rn][nb][3]);
                    }
                }
            } else {
                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) {
                    size_t tile_off     = (size_t)gk * 128 + rn * 32;
                    size_t s16_tile_off = (size_t)gk * 64  + rn * 16;
                    auto run_half_gs16 = [&](auto p_tag, auto h_tag) {
                        constexpr int P = decltype(p_tag)::value;
                        constexpr int H = decltype(h_tag)::value;  // 0 = lo16, 1 = hi16
                        constexpr int SH = (P & 1) * 16 + H * 8;

                        uint32_t s_word = __ldg(&reinterpret_cast<const uint32_t*>(S16_b + s16_tile_off)[P >> 1]);
                        uint32_t p_word = __shfl_xor_sync(0xFFFFFFFFu, s_word, 1, 4);
                        bool odd_tg = (tg & 1) != 0;
                        float sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>(((odd_tg ? p_word : s_word) >> SH) & 0xFFu));
                        float sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>(((odd_tg ? s_word : p_word) >> SH) & 0xFFu));

                        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                        if ((tg < 2) == (H == 0)) {
                            uint32_t wword = __ldg(&reinterpret_cast<const uint32_t*>(W_base + tile_off)[P]);
                            uint32_t u_lo = decode_e8_e2m1_2kb(s_tbl, wword & 0xFFFFu);
                            uint32_t u_hi = decode_e8_e2m1_2kb(s_tbl, wword >> 16);
                            e2m1x8_to_mxf8f6f4_pair(u_lo, a0, a2);
                            e2m1x8_to_mxf8f6f4_pair(u_hi, a1, a3);
                        }
                        #pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            int r_loc = wm * WM + nb * 8 + ldm_r7;
                            int c_loc = (P * 2 + ldm_sub_k) ^ (r_loc & 7);
                            uint32_t b0, b1;
                            ldmatrix_x2(b0, b1, &X_smem[cur][r_loc][c_loc]);
                            uint32_t sfb_v = Xsf_smem[cur][wm * WM + nb * 8 + g];
                            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                            mma_sm120_mxf8f6f4_m16n8k32<P>(
                                t0, t1, t2, t3, a0, a1, a2, a3, b0, b1,
                                0.0f, 0.0f, 0.0f, 0.0f, 0x7F7F7F7Fu, sfb_v);
                            acc[rn][nb][0] = fmaf(t0, sw_lo, acc[rn][nb][0]);
                            acc[rn][nb][1] = fmaf(t1, sw_lo, acc[rn][nb][1]);
                            acc[rn][nb][2] = fmaf(t2, sw_hi, acc[rn][nb][2]);
                            acc[rn][nb][3] = fmaf(t3, sw_hi, acc[rn][nb][3]);
                        }
                    };
                    run_half_gs16(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
                    run_half_gs16(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
                    run_half_gs16(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
                    run_half_gs16(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
                    run_half_gs16(std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{});
                    run_half_gs16(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
                    run_half_gs16(std::integral_constant<int, 3>{}, std::integral_constant<int, 0>{});
                    run_half_gs16(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});
                }
            }
        }

        int epi_nt, epi_expert_id, epi_t_local, epi_p_first, epi_p_last;
        bool epi_is_split;
        if constexpr (IS_GS16 && M_T == 64) {
            __syncthreads();
            epi_nt        = s_tile_meta[0];
            epi_expert_id = s_tile_meta[1];
            epi_t_local   = s_tile_meta[2];
            epi_p_first   = s_tile_meta[3];
            epi_p_last    = s_tile_meta[4];
            epi_is_split  = (s_tile_meta[5] != 0);
        } else {
            epi_nt        = nt;
            epi_expert_id = expert_id;
            epi_t_local   = t_local;
            epi_p_first   = p_first;
            epi_p_last    = p_last;
            epi_is_split  = is_split;
        }

        float ar_lo[RN], ar_hi[RN];
        #pragma unroll
        for (int rn = 0; rn < RN; ++rn) {
            int row_lo = epi_nt * N_T + wn * WN + rn * 16 + g;
            ar_lo[rn] = __ldg(&alpha_row[(size_t)epi_expert_id * N + row_lo]);
            ar_hi[rn] = __ldg(&alpha_row[(size_t)epi_expert_id * N + row_lo + 8]);
        }

        if constexpr (!(IS_GS16 && M_T == 64)) {
            __syncthreads();
        }

        bool do_write_output = true;
        if (epi_is_split) {
            int my_slot = 2 * iter.my_p + ((k_beg > 0) ? 0 : 1);
            constexpr size_t TILE_ELEMS = (size_t)N_T * M_T;
            float4 *dst_p4 = reinterpret_cast<float4*>(sk_partials + (size_t)my_slot * TILE_ELEMS);
            #pragma unroll
            for (int rn = 0; rn < RN; ++rn)
                #pragma unroll
                for (int nb = 0; nb < NB; ++nb)
                    dst_p4[(size_t)(rn * NB + nb) * THREADS + tid] = make_float4(
                        acc[rn][nb][0] * ar_lo[rn], acc[rn][nb][1] * ar_lo[rn],
                        acc[rn][nb][2] * ar_hi[rn], acc[rn][nb][3] * ar_hi[rn]);
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                int num_peers = epi_p_last - epi_p_first + 1;
                int arrived = atomicAdd(&tile_counters[epi_t_local], 1) + 1;
                s_is_last = (arrived == num_peers) ? 1 : 0;
                if (s_is_last) tile_counters[epi_t_local] = 0;
            }
            __syncthreads();
            if (!s_is_last) {
                do_write_output = false;
            } else {
                #pragma unroll
                for (int rn = 0; rn < RN; ++rn)
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb)
                        acc[rn][nb][0] = acc[rn][nb][1] = acc[rn][nb][2] = acc[rn][nb][3] = 0.0f;
                for (int q = epi_p_first; q <= epi_p_last; ++q) {
                    int q_slot = 2 * q + ((q == epi_p_first) ? 1 : 0);
                    const float4 *src_p4 = reinterpret_cast<const float4*>(sk_partials + (size_t)q_slot * TILE_ELEMS);
                    #pragma unroll
                    for (int rn = 0; rn < RN; ++rn)
                        #pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            float4 v = __ldcg(&src_p4[(size_t)(rn * NB + nb) * THREADS + tid]);
                            acc[rn][nb][0] += v.x; acc[rn][nb][1] += v.y;
                            acc[rn][nb][2] += v.z; acc[rn][nb][3] += v.w;
                        }
                }
                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) { ar_lo[rn] = 1.0f; ar_hi[rn] = 1.0f; }
            }
        }

        if (do_write_output) {
            for (int r = tid; r < M_T; r += THREADS) {
                int out_r = (r < row_count) ? (sorted_out ? (row_start + r) : sorted_token_ids[row_start + r]) : -1;
                s_out_ids[r] = out_r;
                s_rw[r] = (out_r >= 0 && routing_weights) ? __ldg(&routing_weights[out_r]) : 1.0f;
            }
            __syncthreads();

            auto cvt_bf16 = [&](float v, float rw) -> uint16_t {
                if (fuse_relu2) { float r = fmaxf(v, 0.0f); v = r * r; }
                return __bfloat16_as_ushort(__float2bfloat16(v * rw));
            };

            int n_base = epi_nt * N_T;
            constexpr int VEC8_PER_ROW = N_T / 8;
            #pragma unroll
            for (int m_blk = 0; m_blk < M_T; m_blk += EPI_M_BLK) {
                if (wm * WM >= m_blk && wm * WM < m_blk + EPI_M_BLK) {
                    int m_off = wm * WM - m_blk;
                    #pragma unroll
                    for (int rn = 0; rn < RN; ++rn) {
                        int n_lo = wn * WN + rn * 16 + g;
                        int n_hi = n_lo + 8;
                        #pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            int t0 = m_off + nb * 8 + tg * 2;
                            int t1 = t0 + 1;
                            float rw0 = s_rw[m_blk + t0], rw1 = s_rw[m_blk + t1];
                            EPI_u16[t0][n_lo] = cvt_bf16(acc[rn][nb][0] * ar_lo[rn], rw0);
                            EPI_u16[t1][n_lo] = cvt_bf16(acc[rn][nb][1] * ar_lo[rn], rw1);
                            EPI_u16[t0][n_hi] = cvt_bf16(acc[rn][nb][2] * ar_hi[rn], rw0);
                            EPI_u16[t1][n_hi] = cvt_bf16(acc[rn][nb][3] * ar_hi[rn], rw1);
                        }
                    }
                }
                __syncthreads();
                constexpr int TOT_VEC = EPI_M_BLK * VEC8_PER_ROW;
                #pragma unroll
                for (int idx = tid; idx < TOT_VEC; idx += THREADS) {
                    int tr = idx / VEC8_PER_ROW;
                    int vc = idx % VEC8_PER_ROW;
                    int out_r = s_out_ids[m_blk + tr];
                    if (out_r >= 0) {
                        uint4 v8 = reinterpret_cast<const uint4*>(&EPI_u16[tr][vc * 8])[0];
                        reinterpret_cast<uint4*>(Y_bf16 + (size_t)out_r * N + n_base)[vc] = v8;
                    }
                }
                __syncthreads();
            }
        }
    }
}

#endif // SUBFP4_ARCH_SM120

} // namespace e8w2a8

// =============================================================================
// C ABI Exports
// =============================================================================
extern "C" {

#ifdef SUBFP4_ARCH_SM120

void e8_quant_mxfp8_sm120(
    const void *X_bf16, const void *rht_signs, void *X_fp8, void *X_sf,
    int M, int K, int apply_rht, cudaStream_t stream
) {
    size_t total_threads = (size_t)M * (K >> 7) * 16;
    if (total_threads == 0) return;
    int blocks = static_cast<int>((total_threads + 255) / 256);
    if (apply_rht) {
        e8w2a8::e8_quant_mxfp8_sm120_kernel<true><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16),
            static_cast<const float*>(rht_signs),
            static_cast<uint32_t*>(X_fp8),
            static_cast<uint32_t*>(X_sf),
            M, K);
    } else {
        e8w2a8::e8_quant_mxfp8_sm120_kernel<false><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16),
            nullptr,
            static_cast<uint32_t*>(X_fp8),
            static_cast<uint32_t*>(X_sf),
            M, K);
    }
}

void e8_moe_gather_quant_mxfp8_sm120(
    const void *X_bf16, const void *rht_signs,
    const void *sorted_ids, const void *num_active_blocks,
    void *X_out_fp8, void *X_out_sf,
    int max_slots, int M_T, int top_k_div, int K, int apply_rht, cudaStream_t stream
) {
    if (max_slots <= 0) return;
    if (apply_rht) {
        e8w2a8::e8_moe_gather_quant_mxfp8_sm120_kernel<true><<<max_slots, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16),
            static_cast<const float*>(rht_signs),
            static_cast<const int32_t*>(sorted_ids),
            static_cast<const int32_t*>(num_active_blocks),
            static_cast<uint32_t*>(X_out_fp8),
            static_cast<uint32_t*>(X_out_sf),
            M_T, top_k_div, K);
    } else {
        e8w2a8::e8_moe_gather_quant_mxfp8_sm120_kernel<false><<<max_slots, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16),
            nullptr,
            static_cast<const int32_t*>(sorted_ids),
            static_cast<const int32_t*>(num_active_blocks),
            static_cast<uint32_t*>(X_out_fp8),
            static_cast<uint32_t*>(X_out_sf),
            M_T, top_k_div, K);
    }
}

void e8_dense_sm120_a8(
    const void *W_a4, const void *S_gs128, const void *S_gs16, const void *alpha_row,
    const void *X_fp8, const void *X_sf, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int b_tile, int split_k, int is_gs16, cudaStream_t stream
) {
    int num_nt = N >> 6;
    int num_bt = (B + b_tile - 1) / b_tile;
    dim3 grid(num_nt, split_k, num_bt);

    #define LAUNCH_DENSE_A8(BT, GS16) \
        e8w2a8::e8_dense_sm120_a8_kernel<BT, GS16><<<grid, 128, 0, stream>>>( \
            static_cast<const uint4*>(W_a4), \
            static_cast<const uint16_t*>(S_gs128), \
            static_cast<const uint2*>(S_gs16), \
            static_cast<const float*>(alpha_row), \
            static_cast<const uint32_t*>(X_fp8), \
            static_cast<const uint32_t*>(X_sf), \
            static_cast<__nv_bfloat16*>(Y_bf16), \
            static_cast<float*>(sk_partials), \
            static_cast<int*>(tile_counters), \
            B, N, K)

    if (!is_gs16) {
        if (b_tile <= 8)       LAUNCH_DENSE_A8(8,  false);
        else if (b_tile <= 16) LAUNCH_DENSE_A8(16, false);
        else if (b_tile <= 32) LAUNCH_DENSE_A8(32, false);
        else                   LAUNCH_DENSE_A8(64, false);
    } else {
        if (b_tile <= 8)       LAUNCH_DENSE_A8(8,  true);
        else if (b_tile <= 16) LAUNCH_DENSE_A8(16, true);
        else if (b_tile <= 32) LAUNCH_DENSE_A8(32, true);
        else                   LAUNCH_DENSE_A8(64, true);
    }
    #undef LAUNCH_DENSE_A8
}

void e8_moe_streamk_sm120_a8(
    const void *W_a4, const void *S128_ue, const void *S16_ue, const void *alpha_row,
    const void *X_fp8, const void *X_sf,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_token_ids, const void *routing_weights,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int M_T, int is_gs16, int sorted_out, int fuse_relu2, int num_ctas, int enable_sk,
    cudaStream_t stream
) {
    #define LAUNCH_MOE_A8(NT, MT, WN, WM, GS16) \
        e8w2a8::e8_moe_streamk_sm120_a8_kernel<NT, MT, WN, WM, GS16><<<num_ctas, (WN)*(WM)*32, 0, stream>>>( \
            static_cast<const uint4*>(W_a4), \
            static_cast<const uint16_t*>(S128_ue), \
            static_cast<const uint2*>(S16_ue), \
            static_cast<const float*>(alpha_row), \
            static_cast<const uint4*>(X_fp8), \
            static_cast<const uint32_t*>(X_sf), \
            static_cast<const int32_t*>(tile_expert), \
            static_cast<const int32_t*>(tile_row_start), \
            static_cast<const int32_t*>(tile_row_count), \
            static_cast<const int32_t*>(num_active_tiles), \
            static_cast<const int32_t*>(sorted_token_ids), \
            static_cast<const float*>(routing_weights), \
            static_cast<__nv_bfloat16*>(Y_bf16), \
            static_cast<float*>(sk_partials), \
            static_cast<int*>(tile_counters), \
            N, K, sorted_out, fuse_relu2, enable_sk)

    if (!is_gs16) {
        if (M_T == 8)       LAUNCH_MOE_A8(64,  8,  4, 1, false);
        else if (M_T == 16) LAUNCH_MOE_A8(64,  16, 4, 1, false);
        else if (M_T == 32) LAUNCH_MOE_A8(128, 32, 4, 2, false);
        else                LAUNCH_MOE_A8(128, 64, 4, 2, false);
    } else {
        if (M_T == 8)       LAUNCH_MOE_A8(64,  8,  4, 1, true);
        else if (M_T == 16) LAUNCH_MOE_A8(64,  16, 4, 1, true);
        else if (M_T == 32) LAUNCH_MOE_A8(128, 32, 4, 2, true);
        else                LAUNCH_MOE_A8(128, 64, 4, 2, true);
    }
    #undef LAUNCH_MOE_A8
}

#endif // SUBFP4_ARCH_SM120

} // extern "C"
