/*
 * SubFP4 v0.4.0 (`subfp4_e8_moe.cu`):
 * Single-Launch Fused `E8-SubFP4` (`E8-E2M1-1KB-RM13`, `2.0625 / 2.125 / 2.500 bpw`) MoE Engine
 * ===============================================================================================
 * Modeled directly after SubFP4's zero-spill, 0.0 CG-diff `subfp4_trifp4_moe.cu` (`docs/51`),
 * with unified zero-duplication weight storage, zero-SFU `2.06 KB` SMEM E8 decoder (`s_tbl[528]`),
 * fused optional zero-SMEM online `RHT_128` (`H_128`) in gather-quant & GEMV prologues (< 1-3 us),
 * and full support for ALL 3 scale modes (`GS=128 UE4M3`, `GS=128 FP16`, `GS=16 UE4M3`)!
 *
 * Targets BOTH:
 *   1. Consumer Blackwell (`sm_120a`, RTX 5090 — `-DSUBFP4_ARCH_SM120`):
 *      - Unified `[E, N/64, K/128, 4, 32]` `uint4` weight tensor serving GEMV (`B<=4`),
 *        Persistent Stream-K `GROUPED_CONTIGUOUS` & Dynamic `mma.sync.aligned.block_scale.m16n8k64`
 *        (`64x8`, `64x16`, `128x32`, `128x64`, `K_STAGE=256`, `cp.async`, `ldmatrix.x4`, `STG.128`),
 *        and GPU `e8_moe_dequant`.
 *   2. Datacenter Blackwell (`sm_103a`, NVIDIA B300 — `-DSUBFP4_ARCH_SM103`):
 *      - Unified `[E, N/128, K/128, 2, 128]` `uint4` weight tensor serving:
 *          * Direct-indexed `8 CTAs/SM` interactive `B<=4` MoE GEMV (`e1` shares `sx` across all
 *            `TOP_K in {1,2,4,8}` experts; `e2` handles expanded inputs / general `top_k`!)
 *          * 1-Pass coalesced `STG.128` grouped/gather BF16 -> optional `RHT_128` -> NVFP4 + `SFB_swiz`
 *          * `4 CTAs/SM` (`592` CTAs!) Persistent Stream-K `1SM` `TS`-mode `tcgen05` (`N_T = 8..64`,
 *            TMA weight prefetch, `cute::elect_one_sync()`)
 *          * Persistent Stream-K `2SM` `SM103_MXF4_ULTRA` (`K = 96`, `U_WARPS = 8` = 256 unpack
 *            threads/CTA, 2-deep `__ldg`, `N_T = 64, 128, 256`, `cute::elect_one_sync()`)!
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

namespace e8moe {

// =============================================================================
// PART 0: Shared Tile Builder, Stream-K Iterator, `2.06 KB` E8 Decoder & `RHT_128`
// =============================================================================

__global__ void build_grouped_tiles_from_offsets_kernel(
    const int32_t * __restrict__ expert_offs,
    int32_t * __restrict__ tile_expert,
    int32_t * __restrict__ tile_row_start,
    int32_t * __restrict__ tile_row_count,
    int32_t * __restrict__ num_active_tiles,
    int E, int M_T
) {
    __shared__ int32_t s_start[512];
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_tiles[512];
    __shared__ int32_t s_tile_off[513];
    __shared__ int32_t s_warp_tot[16];

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    for (int e = tid; e < E; e += 256) {
        int end = expert_offs[e];
        int beg = (e == 0) ? 0 : expert_offs[e - 1];
        int c   = max(0, end - beg);
        s_start[e] = beg;
        s_cnt[e]   = c;
        s_tiles[e] = (c > 0) ? ((c + M_T - 1) / M_T) : 0;
    }
    __syncthreads();

    int n_blocks = (E + 31) >> 5;
    if (tid < 512) {
        for (int blk = wid; blk < n_blocks; blk += 8) {
            int e = blk * 32 + lane;
            int v = (e < E) ? s_tiles[e] : 0;
            int inc = v;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
                if (lane >= off) inc += n;
            }
            if (e < E) s_tile_off[e] = inc - v;
            if (lane == 31) s_warp_tot[blk] = inc;
        }
    }
    __syncthreads();

    if (wid == 0) {
        int v = (lane < n_blocks) ? s_warp_tot[lane] : 0;
        int inc = v;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
            if (lane >= off) inc += n;
        }
        if (lane < n_blocks) s_warp_tot[lane] = inc - v;
        if (lane == n_blocks - 1) {
            s_tile_off[E] = inc;
            num_active_tiles[0] = inc;
        }
    }
    __syncthreads();

    for (int e = tid; e < E; e += 256) s_tile_off[e] += s_warp_tot[e >> 5];
    __syncthreads();

    int total = s_tile_off[E];
    for (int t = tid; t < total; t += 256) {
        int lo = 0, hi = E;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (s_tile_off[mid] <= t) lo = mid;
            else hi = mid;
        }
        int e = lo;
        int local_t = t - s_tile_off[e];
        tile_expert[t]    = e;
        tile_row_start[t] = s_start[e] + local_t * M_T;
        tile_row_count[t] = min(M_T, s_cnt[e] - local_t * M_T);
    }
}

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

template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_moe_prepare_f16_kernel(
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
// PART 1: Consumer Blackwell (`sm_120a`, RTX 5090) Fused `E8-SubFP4` MoE Engine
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

// 1A. Unified `sm_120a` Contiguous `E8` MoE Packer (`[E, N, K/8]` -> `[E, N/64, K/128, 4, 32]` `uint4`)
__global__ void pack_e8_moe_sm120_kernel(
    const uint16_t * __restrict__ codes_row,     // [E, N, K/8]
    const __half * __restrict__ S128_f16_in,     // [E, N, K/128] or nullptr
    const uint8_t * __restrict__ S16_ue_in,      // [E, N, K/16]  or nullptr
    const float * __restrict__ alpha_row,        // [E, N]
    uint4 * __restrict__ W_a4,                   // [E, N/64, K/128, 4, 32]
    uint16_t * __restrict__ S128_ue_out,         // [E, N/64, K/128, 4, 8]
    __half2 * __restrict__ S128_f16_out,         // [E, N/64, K/128, 4, 8]
    uint2 * __restrict__ S16_ue_out,             // [E, N/64, K/128, 4, 16] (0.500 bpw deduplicated)
    int E, int N, int K
) {
    int nt   = blockIdx.x;
    int gk   = blockIdx.y;
    int e    = blockIdx.z;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int num_nt = N >> 6;
    int num_g  = K >> 7;
    if (e >= E || nt >= num_nt || gk >= num_g) return;

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    int k8_stride = K >> 3;

    const uint16_t *codes_e = codes_row + (size_t)e * N * k8_stride;
    const uint16_t *plo = codes_e + (size_t)row_lo * k8_stride + gk * 16;
    const uint16_t *phi = codes_e + (size_t)row_hi * k8_stride + gk * 16;

    uint32_t w0 = static_cast<uint32_t>(plo[tg])      | (static_cast<uint32_t>(phi[tg])      << 16);
    uint32_t w1 = static_cast<uint32_t>(plo[4 + tg])  | (static_cast<uint32_t>(phi[4 + tg])  << 16);
    uint32_t w2 = static_cast<uint32_t>(plo[8 + tg])  | (static_cast<uint32_t>(phi[8 + tg])  << 16);
    uint32_t w3 = static_cast<uint32_t>(plo[12 + tg]) | (static_cast<uint32_t>(phi[12 + tg]) << 16);

    size_t tile_idx = ((size_t)e * num_nt + nt) * num_g + gk;
    W_a4[(tile_idx * 4 + wid) * 32 + lane] = make_uint4(w0, w1, w2, w3);

    if (S128_f16_in && tg == 0) {
        const __half *se = S128_f16_in + (size_t)e * N * num_g;
        __half sf_lo = se[(size_t)row_lo * num_g + gk];
        __half sf_hi = se[(size_t)row_hi * num_g + gk];
        if (S128_f16_out) {
            S128_f16_out[(tile_idx * 4 + wid) * 8 + g] = __halves2half2(sf_lo, sf_hi);
        }
        if (S128_ue_out && alpha_row) {
            const float *ae = alpha_row + (size_t)e * N;
            auto to_ue = [](float sf, float ar) -> uint32_t {
                float r = fminf(fmaxf((ar > 1e-12f) ? (sf / ar) : 0.0f, 0.0f), 448.0f);
                return static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float_to_fp8(r, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu);
            };
            uint32_t ql = to_ue(__half2float(sf_lo), ae[row_lo]);
            uint32_t qh = to_ue(__half2float(sf_hi), ae[row_hi]);
            S128_ue_out[(tile_idx * 4 + wid) * 8 + g] = static_cast<uint16_t>(ql | (qh << 8));
        }
    }

    if (S16_ue_out && S16_ue_in && tg < 2) {
        int r_sel = (tg == 0) ? row_lo : row_hi;
        const uint8_t *sp = S16_ue_in + ((size_t)e * N + r_sel) * (K >> 4) + gk * 8;
        uint32_t s0 = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8)
                    | (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
        uint32_t s1 = static_cast<uint32_t>(sp[4]) | (static_cast<uint32_t>(sp[5]) << 8)
                    | (static_cast<uint32_t>(sp[6]) << 16) | (static_cast<uint32_t>(sp[7]) << 24);
        S16_ue_out[(tile_idx * 4 + wid) * 16 + (g << 1) + tg] = make_uint2(s0, s1);
    }
}

// 1B. Fused Optional-`RHT_128` Contiguous & Gather NVFP4 Quantizers (`sm_120a`, 0 SMEM!)
template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_moe_quant_nvfp4_sm120_kernel(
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
    if constexpr (APPLY_RHT) rht128_halfwarp8(v, sub16);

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
    reinterpret_cast<uint32_t*>(X_fp4)[(size_t)row * (K >> 3) + (k_off >> 3)] =
        c2(v[0], v[1]) | (c2(v[2], v[3]) << 8) | (c2(v[4], v[5]) << 16) | (c2(v[6], v[7]) << 24);

    uint32_t s0 = static_cast<uint32_t>(sf_byte);
    uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2, 8);
    uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4, 8);
    uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6, 8);
    if ((sub16 & 7) == 0) {
        reinterpret_cast<uint32_t*>(X_sf)[(size_t)row * (K >> 6) + g * 2 + (sub16 >> 3)] =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_moe_gather_quant_nvfp4_sm120_kernel(
    const __nv_bfloat16 * __restrict__ X_bf16,
    const float * __restrict__ rht_signs,
    const int32_t * __restrict__ sorted_ids,
    const int32_t * __restrict__ num_active_blocks,
    uint8_t * __restrict__ X_out_fp4,
    uint8_t * __restrict__ X_out_sf,
    int M_T, int top_k_div, int K
) {
    int slot = blockIdx.x;
    if (slot >= num_active_blocks[0] * M_T) return;
    int pid = sorted_ids[slot];
    int tid = threadIdx.x;
    uint8_t *dst_x = X_out_fp4 + (size_t)slot * (K >> 1);
    uint8_t *dst_s = X_out_sf  + (size_t)slot * (K >> 4);
    if (pid < 0) {
        uint4 *d4 = reinterpret_cast<uint4*>(dst_x);
        for (int i = tid; i < (K >> 5); i += 256) d4[i] = make_uint4(0, 0, 0, 0);
        uint32_t *ds4 = reinterpret_cast<uint32_t*>(dst_s);
        for (int i = tid; i < (K >> 6); i += 256) ds4[i] = 0u;
        return;
    }
    int in_row = (top_k_div > 1) ? (pid / top_k_div) : pid;
    const __nv_bfloat16 *src = X_bf16 + (size_t)in_row * K;
    int num_g = K >> 7;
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
        if constexpr (APPLY_RHT) rht128_halfwarp8(v, sub16);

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
        reinterpret_cast<uint32_t*>(dst_x)[k_off >> 3] =
            c2(v[0], v[1]) | (c2(v[2], v[3]) << 8) | (c2(v[4], v[5]) << 16) | (c2(v[6], v[7]) << 24);

        uint32_t s0 = static_cast<uint32_t>(sf_byte);
        uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2, 8);
        uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4, 8);
        uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6, 8);
        if ((sub16 & 7) == 0) {
            reinterpret_cast<uint32_t*>(dst_s)[g * 2 + (sub16 >> 3)] =
                s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }
}

// 1C. Direct-Indexed `sm_120a` Interactive `E8` MoE GEMV (`B <= 4`, ZERO `moe_align`, ZERO duplication!)
template <int SCALE_MODE, int KW>
__global__ void __launch_bounds__(128, 8)
e8_moe_sm120_gemv_h2_kernel(
    const uint4 * __restrict__ W_a4,
    const __half2 * __restrict__ S128_f16,
    const uint16_t * __restrict__ S128_ue,
    const uint2 * __restrict__ S16_ue,
    const float * __restrict__ alpha_row,
    const uint4 * __restrict__ X_f16_u4,     // [B_in, K/8] uint4
    const int32_t * __restrict__ expert_ids, // [M]
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y_bf16,     // [M, N]
    int top_k_div, int N, int K, int fuse_relu2
) {
    __shared__ uint32_t s_tbl[528];
    __shared__ float    s_red[KW > 1 ? KW : 1][17];

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    __syncthreads();

    int m    = blockIdx.z;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int num_nt = N >> 6;
    int num_g  = K >> 7;
    int k_u4   = K >> 3;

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

    int expert_id = __ldg(&expert_ids[m]);
    int in_row    = (top_k_div > 1) ? (m / top_k_div) : m;

    size_t exp_nt_g = ((size_t)expert_id * num_nt + nt) * num_g;
    const uint4    *W_base  = W_a4     + exp_nt_g * 128 + wsub * 32 + lane;
    const __half2  *S128f_b = S128_f16 ? (S128_f16 + exp_nt_g * 32  + wsub * 8  + g)    : nullptr;
    const uint16_t *S128u_b = S128_ue  ? (S128_ue  + exp_nt_g * 32  + wsub * 8  + g)    : nullptr;
    const uint2    *S16u_b  = S16_ue   ? (S16_ue   + exp_nt_g * 64  + wsub * 16 + (g << 1) + (tg & 1)) : nullptr;
    const uint4    *X_row   = X_f16_u4 + (size_t)in_row * k_u4;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (int gk = kw_id; gk < num_g; gk += KW) {
        uint4 w4 = __ldg(W_base + (size_t)gk * 128);
        uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};

        if constexpr (SCALE_MODE != 2) {
            float sw_lo, sw_hi;
            if constexpr (SCALE_MODE == 0) {
                __half2 sh = __ldg(S128f_b + (size_t)gk * 32);
                sw_lo = __low2float(sh); sw_hi = __high2float(sh);
            } else {
                uint16_t su = __ldg(S128u_b + (size_t)gk * 32);
                sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>(su & 0xFFu));
                sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>(su >> 8));
            }
            __half2 glo = __float2half2_rn(0.0f);
            __half2 ghi = __float2half2_rn(0.0f);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t u_lo = decode_e8_e2m1_2kb(s_tbl, ww[p] & 0xFFFFu);
                uint32_t u_hi = decode_e8_e2m1_2kb(s_tbl, ww[p] >> 16);
                uint4 xv = __ldg(&X_row[gk * 16 + p * 4 + tg]);
                __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);
                glo = __hfma2(e2m1x2_to_h2_hw(u_lo),       x0, glo);
                glo = __hfma2(e2m1x2_to_h2_hw(u_lo >> 8),  x1, glo);
                glo = __hfma2(e2m1x2_to_h2_hw(u_lo >> 16), x2, glo);
                glo = __hfma2(e2m1x2_to_h2_hw(u_lo >> 24), x3, glo);
                ghi = __hfma2(e2m1x2_to_h2_hw(u_hi),       x0, ghi);
                ghi = __hfma2(e2m1x2_to_h2_hw(u_hi >> 8),  x1, ghi);
                ghi = __hfma2(e2m1x2_to_h2_hw(u_hi >> 16), x2, ghi);
                ghi = __hfma2(e2m1x2_to_h2_hw(u_hi >> 24), x3, ghi);
            }
            float2 fl = __half22float2(glo), fh = __half22float2(ghi);
            acc_lo = fmaf(fl.x + fl.y, sw_lo, acc_lo);
            acc_hi = fmaf(fh.x + fh.y, sw_hi, acc_hi);
        } else {
            uint2 s_mine = __ldg(S16u_b + (size_t)gk * 64);
            uint32_t peer_x = __shfl_xor_sync(0xFFFFFFFFu, s_mine.x, 1, 4);
            uint32_t peer_y = __shfl_xor_sync(0xFFFFFFFFu, s_mine.y, 1, 4);
            bool odd_tg = (tg & 1) != 0;
            uint32_t sl_x = odd_tg ? peer_x : s_mine.x, sl_y = odd_tg ? peer_y : s_mine.y;
            uint32_t sh_x = odd_tg ? s_mine.x : peer_x, sh_y = odd_tg ? s_mine.y : peer_y;
            int half_tg = tg >> 1;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int sh_b = ((p & 1) * 2 + half_tg) * 8;
                float sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>((((p < 2) ? sl_x : sl_y) >> sh_b) & 0xFFu));
                float sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>((((p < 2) ? sh_x : sh_y) >> sh_b) & 0xFFu));
                uint32_t u_lo = decode_e8_e2m1_2kb(s_tbl, ww[p] & 0xFFFFu);
                uint32_t u_hi = decode_e8_e2m1_2kb(s_tbl, ww[p] >> 16);
                uint4 xv = __ldg(&X_row[gk * 16 + p * 4 + tg]);
                __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);
                __half2 gl = __hmul2(e2m1x2_to_h2_hw(u_lo), x0);
                gl = __hfma2(e2m1x2_to_h2_hw(u_lo >> 8),  x1, gl);
                gl = __hfma2(e2m1x2_to_h2_hw(u_lo >> 16), x2, gl);
                gl = __hfma2(e2m1x2_to_h2_hw(u_lo >> 24), x3, gl);
                __half2 gh = __hmul2(e2m1x2_to_h2_hw(u_hi), x0);
                gh = __hfma2(e2m1x2_to_h2_hw(u_hi >> 8),  x1, gh);
                gh = __hfma2(e2m1x2_to_h2_hw(u_hi >> 16), x2, gh);
                gh = __hfma2(e2m1x2_to_h2_hw(u_hi >> 24), x3, gh);
                float2 fl = __half22float2(gl), fh = __half22float2(gh);
                acc_lo = fmaf(fl.x + fl.y, sw_lo, acc_lo);
                acc_hi = fmaf(fh.x + fh.y, sw_hi, acc_hi);
            }
        }
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2, 4);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1, 4);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2, 4);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1, 4);

    if constexpr (KW == 1) {
        if (tg == 0) {
            int row_lo = nt * 64 + wsub * 16 + g;
            int row_hi = row_lo + 8;
            if constexpr (SCALE_MODE != 0) {
                acc_lo *= __ldg(&alpha_row[(size_t)expert_id * N + row_lo]);
                acc_hi *= __ldg(&alpha_row[(size_t)expert_id * N + row_hi]);
            }
            if (fuse_relu2) {
                float r0 = fmaxf(acc_lo, 0.0f); acc_lo = r0 * r0;
                float r1 = fmaxf(acc_hi, 0.0f); acc_hi = r1 * r1;
            }
            if (routing_weights) {
                float rw = __ldg(&routing_weights[m]);
                acc_lo *= rw; acc_hi *= rw;
            }
            Y_bf16[(size_t)m * N + row_lo] = __float2bfloat16(acc_lo);
            Y_bf16[(size_t)m * N + row_hi] = __float2bfloat16(acc_hi);
        }
    } else {
        if (tg == 0) {
            s_red[kw_id][g]     = acc_lo;
            s_red[kw_id][g + 8] = acc_hi;
        }
        __syncthreads();
        if (tid < 16) {
            int row = nt * 64 + wsub * 16 + tid;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < KW; ++w) sum += s_red[w][tid];
            if constexpr (SCALE_MODE != 0) sum *= __ldg(&alpha_row[(size_t)expert_id * N + row]);
            if (fuse_relu2) { float r = fmaxf(sum, 0.0f); sum = r * r; }
            if (routing_weights) sum *= __ldg(&routing_weights[m]);
            Y_bf16[(size_t)m * N + row] = __float2bfloat16(sum);
        }
    }
}

// 1D. Zero-Spill Persistent Stream-K `sm_120a` `E8-SubFP4` MoE (`m16n8k64.mxf4nvf4`, `K_STAGE=256`, `STG.128`!)
template <int N_T, int M_T, int WARPS_N, int WARPS_M, bool IS_GS16>
__global__ void __launch_bounds__(WARPS_N * WARPS_M * 32, (WARPS_N * WARPS_M == 8) ? 2 : 4)
e8_moe_streamk_sm120_a4_kernel(
    const uint4 * __restrict__ W_a4,              // [E, N/64, num_g, 4, 32]
    const uint16_t * __restrict__ S128_ue,        // [E, N/64, num_g, 4, 8]
    const uint2 * __restrict__ S16_ue,            // [E, N/64, num_g, 4, 16]
    const float * __restrict__ alpha_row,         // [E, N]
    const uint4 * __restrict__ X_fp4_u4,          // [M_rows, K/32]
    const uint4 * __restrict__ X_sf_u4,           // [M_rows, K/256]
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
    constexpr size_t XSF_BYTES      = STAGES * M_T * sizeof(uint4);
    constexpr size_t EPI_STRIDE_U16 = N_T + 8;
    constexpr size_t EPI_BYTES      = EPI_M_BLK * EPI_STRIDE_U16 * sizeof(uint16_t);
    constexpr size_t MAIN_BYTES     = (X_BYTES + XSF_BYTES > EPI_BYTES) ? (X_BYTES + XSF_BYTES) : EPI_BYTES;

    __shared__ alignas(128) uint8_t smem_raw[MAIN_BYTES];
    __shared__ uint32_t s_tbl[528];
    __shared__ int32_t  s_out_ids[M_T];
    __shared__ float    s_rw[M_T];
    __shared__ int      s_is_last;

    auto X_smem   = reinterpret_cast<uint4(*)[M_T][8]>(smem_raw);
    auto Xsf_smem = reinterpret_cast<uint32_t(*)[M_T][4]>(smem_raw + X_BYTES);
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
    int num_k256 = num_g >> 1;
    int k_u4     = K >> 5;
    int active_m = num_active_tiles[0];

    StreamKIter iter;
    iter.init(active_m, num_nt, num_k256, blockIdx.x, gridDim.x, enable_sk);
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

        auto issue_load_k256 = [&](int stg, int k256) {
            constexpr int TOT_U4 = M_T * 8;
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += THREADS) {
                int r    = idx >> 3;
                int c    = idx & 7;
                int sw_c = c ^ (r & 7);
                bool valid = (r < row_count);
                const uint4 *src = valid ? (X_fp4_u4 + (size_t)(row_start + r) * k_u4 + (size_t)k256 * 8 + c) : X_fp4_u4;
                cp_async_cg_16_z(&X_smem[stg][r][sw_c], src, valid ? 16 : 0);
            }
            #pragma unroll
            for (int r = tid; r < M_T; r += THREADS) {
                bool valid = (r < row_count);
                const uint4 *src_s = valid ? (X_sf_u4 + (size_t)(row_start + r) * num_k256 + k256) : X_sf_u4;
                cp_async_cg_16_z(&Xsf_smem[stg][r][0], src_s, valid ? 16 : 0);
            }
        };

        int strip0 = nt * (N_T >> 4) + wn * RN;
        int nt64_i = strip0 >> 2;
        int wsub0  = strip0 & 3;
        size_t base_tile = ((size_t)expert_id * num_nt64 + nt64_i) * num_g;
        const uint4    *W_base   = W_a4 + base_tile * 128 + wsub0 * 32 + lane;
        const uint16_t *S128_b   = S128_ue ? (S128_ue + base_tile * 32  + wsub0 * 8  + g)    : nullptr;
        const uint2    *S16_b    = S16_ue  ? (S16_ue  + base_tile * 64  + wsub0 * 16 + (g << 1) + (tg & 1)) : nullptr;

        float acc[RN][NB][4];
        #pragma unroll
        for (int rn = 0; rn < RN; ++rn)
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb)
                acc[rn][nb][0] = acc[rn][nb][1] = acc[rn][nb][2] = acc[rn][nb][3] = 0.0f;

        int preload = (seg_k < (STAGES - 1)) ? seg_k : (STAGES - 1);
        for (int p = 0; p < preload; ++p) {
            issue_load_k256(p, k_beg + p);
            cp_async_commit();
        }

        for (int ks = 0; ks < seg_k; ++ks) {
            int cur  = ks % STAGES;
            int k256 = k_beg + ks;

            if constexpr (STAGES == 3) {
                if (ks + 1 < seg_k) cp_async_wait<1>();
                else cp_async_wait<0>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            if (ks + preload < seg_k) {
                issue_load_k256((ks + preload) % STAGES, k_beg + ks + preload);
                cp_async_commit();
            }

            int g0 = k256 * 2;
            #pragma unroll 1
            for (int c64 = 0; c64 < 4; ++c64) {
                uint32_t b0[NB], b1[NB], sfb[NB];
                if constexpr (NB == 1) {
                    int r_loc = wm * WM + ldm_r7;
                    int c_loc = (c64 * 2 + ldm_sub_k) ^ (r_loc & 7);
                    ldmatrix_x2(b0[0], b1[0], &X_smem[cur][r_loc][c_loc]);
                    sfb[0] = Xsf_smem[cur][wm * WM + g][c64];
                } else {
                    #pragma unroll
                    for (int np = 0; np < NB; np += 2) {
                        int r_loc = wm * WM + (np + ldm_sub_m) * 8 + ldm_r7;
                        int c_loc = (c64 * 2 + ldm_sub_k) ^ (r_loc & 7);
                        ldmatrix_x4(b0[np], b1[np], b0[np + 1], b1[np + 1], &X_smem[cur][r_loc][c_loc]);
                        sfb[np]     = Xsf_smem[cur][wm * WM + (np + 0) * 8 + g][c64];
                        sfb[np + 1] = Xsf_smem[cur][wm * WM + (np + 1) * 8 + g][c64];
                    }
                }

                int gk = g0 + (c64 >> 1);
                int hi = c64 & 1;
                const uint4    *W_g   = W_base + (size_t)gk * 128;
                const uint16_t *S128g = (!IS_GS16) ? (S128_b + (size_t)gk * 32)  : nullptr;
                const uint2    *S16g  = ( IS_GS16) ? (S16_b  + (size_t)gk * 64)  : nullptr;

                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) {
                    const uint2 *wp_u2 = reinterpret_cast<const uint2*>(W_g + rn * 32);
                    uint2 w2 = __ldg(&wp_u2[hi]);

                    uint32_t sfa;
                    if constexpr (!IS_GS16) {
                        uint16_t s16 = __ldg(S128g + rn * 8);
                        uint32_t sv  = ((tg & 1) == 0) ? (s16 & 0xFFu) : ((s16 >> 8) & 0xFFu);
                        sfa = sv * 0x01010101u;
                    } else {
                        uint2 s16_2 = __ldg(S16g + rn * 16);
                        sfa = (hi == 0) ? s16_2.x : s16_2.y;
                    }

                    uint32_t a0 = decode_e8_e2m1_2kb(s_tbl, w2.x & 0xFFFFu);
                    uint32_t a1 = decode_e8_e2m1_2kb(s_tbl, w2.x >> 16);
                    uint32_t a2 = decode_e8_e2m1_2kb(s_tbl, w2.y & 0xFFFFu);
                    uint32_t a3 = decode_e8_e2m1_2kb(s_tbl, w2.y >> 16);

                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        mma_sm120_nvfp4_m16n8k64(
                            acc[rn][nb][0], acc[rn][nb][1], acc[rn][nb][2], acc[rn][nb][3],
                            a0, a1, a2, a3, b0[nb], b1[nb],
                            acc[rn][nb][0], acc[rn][nb][1], acc[rn][nb][2], acc[rn][nb][3],
                            sfa, sfb[nb]);
                    }
                }
            }
        }

        float ar_lo[RN], ar_hi[RN];
        #pragma unroll
        for (int rn = 0; rn < RN; ++rn) {
            int row_lo = nt * N_T + wn * WN + rn * 16 + g;
            ar_lo[rn] = __ldg(&alpha_row[(size_t)expert_id * N + row_lo]);
            ar_hi[rn] = __ldg(&alpha_row[(size_t)expert_id * N + row_lo + 8]);
        }

        __syncthreads();

        bool do_write_output = true;
        if (is_split) {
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
                int num_peers = p_last - p_first + 1;
                int arrived = atomicAdd(&tile_counters[t_local], 1) + 1;
                s_is_last = (arrived == num_peers) ? 1 : 0;
                if (s_is_last) tile_counters[t_local] = 0;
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
                for (int q = p_first; q <= p_last; ++q) {
                    int q_slot = 2 * q + ((q == p_first) ? 1 : 0);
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

            int n_base = nt * N_T;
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

// 1E. Direct-from-`W_a4` `sm_120a` MoE Dequantizer -> `[E, N, K]` BF16 (0 weight duplication!)
template <int SCALE_MODE>
__global__ void __launch_bounds__(128)
e8_moe_dequant_sm120_to_bf16_kernel(
    const uint4 * __restrict__ W_a4,
    const __half2 * __restrict__ S128_f16,
    const uint16_t * __restrict__ S128_ue,
    const uint2 * __restrict__ S16_ue,
    const float * __restrict__ alpha_row,
    __nv_bfloat16 * __restrict__ W_bf16_out,
    int E, int N, int K
) {
    __shared__ uint32_t s_tbl[528];
    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    __syncthreads();

    int nt   = blockIdx.x;
    int gk   = blockIdx.y;
    int e    = blockIdx.z;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int num_nt = N >> 6;
    int num_g  = K >> 7;
    if (e >= E || nt >= num_nt || gk >= num_g) return;

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    size_t tile_idx = ((size_t)e * num_nt + nt) * num_g + gk;
    uint4 w4 = __ldg(&W_a4[(tile_idx * 4 + wid) * 32 + lane]);
    uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};

    float ar_lo = (SCALE_MODE != 0) ? __ldg(&alpha_row[(size_t)e * N + row_lo]) : 1.0f;
    float ar_hi = (SCALE_MODE != 0) ? __ldg(&alpha_row[(size_t)e * N + row_hi]) : 1.0f;

    float sw_lo_128 = 1.0f, sw_hi_128 = 1.0f;
    uint32_t sl_x = 0, sl_y = 0, sh_x = 0, sh_y = 0;
    if constexpr (SCALE_MODE == 0) {
        __half2 sh = __ldg(&S128_f16[(tile_idx * 4 + wid) * 8 + g]);
        sw_lo_128 = __low2float(sh); sw_hi_128 = __high2float(sh);
    } else if constexpr (SCALE_MODE == 1) {
        uint16_t su = __ldg(&S128_ue[(tile_idx * 4 + wid) * 8 + g]);
        sw_lo_128 = ue4m3_byte_to_float(static_cast<uint8_t>(su & 0xFFu)) * ar_lo;
        sw_hi_128 = ue4m3_byte_to_float(static_cast<uint8_t>(su >> 8))    * ar_hi;
    } else {
        uint2 s_mine = __ldg(&S16_ue[(tile_idx * 4 + wid) * 16 + (g << 1) + (tg & 1)]);
        uint32_t peer_x = __shfl_xor_sync(0xFFFFFFFFu, s_mine.x, 1, 4);
        uint32_t peer_y = __shfl_xor_sync(0xFFFFFFFFu, s_mine.y, 1, 4);
        bool odd_tg = (tg & 1) != 0;
        sl_x = odd_tg ? peer_x : s_mine.x; sl_y = odd_tg ? peer_y : s_mine.y;
        sh_x = odd_tg ? s_mine.x : peer_x; sh_y = odd_tg ? s_mine.y : peer_y;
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
    __nv_bfloat16 *out_e = W_bf16_out + (size_t)e * N * K;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float scl, sch;
        if constexpr (SCALE_MODE != 2) {
            scl = sw_lo_128; sch = sw_hi_128;
        } else {
            int sh_b = ((p & 1) * 2 + half_tg) * 8;
            scl = ue4m3_byte_to_float(static_cast<uint8_t>((((p < 2) ? sl_x : sl_y) >> sh_b) & 0xFFu)) * ar_lo;
            sch = ue4m3_byte_to_float(static_cast<uint8_t>((((p < 2) ? sh_x : sh_y) >> sh_b) & 0xFFu)) * ar_hi;
        }
        int k_col = gk * 128 + p * 32 + tg * 8;
        store8(decode_e8_e2m1_2kb(s_tbl, ww[p] & 0xFFFFu), scl, out_e + (size_t)row_lo * K + k_col);
        store8(decode_e8_e2m1_2kb(s_tbl, ww[p] >> 16),     sch, out_e + (size_t)row_hi * K + k_col);
    }
}

#endif // SUBFP4_ARCH_SM120

// =============================================================================
// PART 2: Datacenter Blackwell (`sm_103a`, NVIDIA B300) Fused `E8-SubFP4` MoE Engine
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
        "{\n\t.reg .pred P1;\n\tLAB_E8M_SW:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 10000000;\n\t"
        "@!P1 bra LAB_E8M_SW;\n\t}\n" :: "r"(addr), "r"(parity));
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

// 2A. Unified `sm_103a` Contiguous `E8` MoE Packer (`[E, N/128, K/128, 2, 128]` `uint4`, ZERO duplication!)
__global__ void pack_e8_moe_sm103_kernel(
    const uint16_t * __restrict__ codes_row,     // [E, N, K/8]
    const __half * __restrict__ S128_f16_in,     // [E, N, K/128] or nullptr
    const uint8_t * __restrict__ S16_ue_in,      // [E, N, K/16]  or nullptr
    const float * __restrict__ alpha_row,        // [E, N]
    uint4 * __restrict__ W_tc,                   // [E, N/128, K/128, 2, 128]
    uint8_t * __restrict__ S128_ue_tc,           // [E, N/128, K/128, 128]
    __half * __restrict__ S128_f16_tc,           // [E, N/128, K/128, 128]
    uint32_t * __restrict__ S16_ue_tc,           // [E, N/128, K/128, 2, 128]
    int E, int N, int K
) {
    int nt = blockIdx.x;
    int g  = blockIdx.y;
    int e  = blockIdx.z;
    int r  = threadIdx.x;
    int num_nt = N >> 7;
    int num_g  = K >> 7;
    if (e >= E || nt >= num_nt || g >= num_g) return;

    int row = nt * 128 + r;
    const uint16_t *p = codes_row + ((size_t)e * N + row) * (K >> 3) + g * 16;
    size_t tile_idx = ((size_t)e * num_nt + nt) * num_g + g;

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
    if (S128_f16_in) {
        __half sf = S128_f16_in[((size_t)e * N + row) * num_g + g];
        if (S128_f16_tc) S128_f16_tc[tile_idx * 128 + r] = sf;
        if (S128_ue_tc && alpha_row) {
            float ar = alpha_row[(size_t)e * N + row];
            float ratio = (ar > 1e-12f) ? (__half2float(sf) / ar) : 0.0f;
            ratio = fminf(fmaxf(ratio, 0.0f), 448.0f);
            __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(ratio, __NV_SATFINITE, __NV_E4M3);
            S128_ue_tc[tile_idx * 128 + sf_slot] = static_cast<uint8_t>(q8) & 0x7Fu;
        }
    }
    if (S16_ue_tc && S16_ue_in) {
        const uint8_t *sp = S16_ue_in + ((size_t)e * N + row) * (K >> 4) + g * 8;
        uint32_t s0 = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8)
                    | (static_cast<uint32_t>(sp[2]) << 16) | (static_cast<uint32_t>(sp[3]) << 24);
        uint32_t s1 = static_cast<uint32_t>(sp[4]) | (static_cast<uint32_t>(sp[5]) << 8)
                    | (static_cast<uint32_t>(sp[6]) << 16) | (static_cast<uint32_t>(sp[7]) << 24);
        S16_ue_tc[(tile_idx * 2 + 0) * 128 + sf_slot] = s0;
        S16_ue_tc[(tile_idx * 2 + 1) * 128 + sf_slot] = s1;
    }
}

// 2B. Direct-Indexed `sm_103a` `8 CTAs/SM` Interactive `E8` MoE GEMV (`e1` & `e2`, ZERO `moe_align`!)
__device__ __forceinline__ float eval_e8_k128_h2(
    const uint32_t * __restrict__ s_tbl,
    const uint32_t * __restrict__ sx,
    uint4 w0, uint4 w1,
    float sc128, uint32_t s16_0, uint32_t s16_1,
    bool is_gs16
) {
    uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    if (!is_gs16) {
        __half2 gacc = __float2half2_rn(0.0f);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint32_t u0 = decode_e8_e2m1_2kb(s_tbl, words[p] & 0xFFFFu);
            uint32_t u1 = decode_e8_e2m1_2kb(s_tbl, words[p] >> 16);
            int xo = p * 8;
            gacc = __hfma2(e2m1x2_to_h2_hw(u0),       u32_to_h2(sx[xo + 0]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u0 >> 8),  u32_to_h2(sx[xo + 1]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u0 >> 16), u32_to_h2(sx[xo + 2]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u0 >> 24), u32_to_h2(sx[xo + 3]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u1),       u32_to_h2(sx[xo + 4]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u1 >> 8),  u32_to_h2(sx[xo + 5]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u1 >> 16), u32_to_h2(sx[xo + 6]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u1 >> 24), u32_to_h2(sx[xo + 7]), gacc);
        }
        float2 f = __half22float2(gacc);
        return (f.x + f.y) * sc128;
    } else {
        float tot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint32_t sw = (p < 4) ? s16_0 : s16_1;
            float sc16 = ue4m3_byte_to_float(static_cast<uint8_t>((sw >> ((p & 3) * 8)) & 0xFFu));
            uint32_t u0 = decode_e8_e2m1_2kb(s_tbl, words[p] & 0xFFFFu);
            uint32_t u1 = decode_e8_e2m1_2kb(s_tbl, words[p] >> 16);
            int xo = p * 8;
            __half2 gacc = __hmul2(e2m1x2_to_h2_hw(u0), u32_to_h2(sx[xo + 0]));
            gacc = __hfma2(e2m1x2_to_h2_hw(u0 >> 8),  u32_to_h2(sx[xo + 1]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u0 >> 16), u32_to_h2(sx[xo + 2]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u0 >> 24), u32_to_h2(sx[xo + 3]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u1),       u32_to_h2(sx[xo + 4]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u1 >> 8),  u32_to_h2(sx[xo + 5]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u1 >> 16), u32_to_h2(sx[xo + 6]), gacc);
            gacc = __hfma2(e2m1x2_to_h2_hw(u1 >> 24), u32_to_h2(sx[xo + 7]), gacc);
            float2 f = __half22float2(gacc);
            tot = fmaf(f.x + f.y, sc16, tot);
        }
        return tot;
    }
}

// `e1`: shares `sx[64]` across ALL `TOP_K in {1, 2, 4, 8}` experts, `6.4 KB` SMEM -> `8 CTAs/SM`, ZERO spills!
template <int TOP_K, int SCALE_MODE>
__global__ void __launch_bounds__(128, 8)
e8_moe_sm103_gemv_e1_kernel(
    const uint4 * __restrict__ W_tc,
    const __half * __restrict__ S128_f16,
    const uint8_t * __restrict__ S128_ue,
    const uint32_t * __restrict__ S16_ue,
    const float * __restrict__ alpha_row,
    const uint32_t * __restrict__ X_f16_u32, // [B, K/2]
    const int32_t * __restrict__ expert_ids, // [B * TOP_K]
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y_bf16,     // [B * TOP_K, N]
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K, int fuse_relu2
) {
    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t sx[64];
    __shared__ int      s_eids[TOP_K];
    __shared__ float    s_acc[TOP_K][128];
    __shared__ int      is_last_cta;

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int b       = blockIdx.z;
    int split_k = gridDim.y;
    int num_nt  = gridDim.x;
    int num_g   = K >> 7;
    int base_g  = num_g / split_k;
    int rem_g   = num_g % split_k;
    int g_start = sk * base_g + min(sk, rem_g);
    int g_steps = base_g + (sk < rem_g ? 1 : 0);
    if (g_steps <= 0) return;

    int sf_slot = (tid & 31) * 4 + (tid >> 5);
    if (tid < TOP_K) s_eids[tid] = __ldg(&expert_ids[b * TOP_K + tid]);
    for (int k = 0; k < TOP_K; ++k) s_acc[k][tid] = 0.0f;

    const uint32_t *Xb = X_f16_u32 + (size_t)b * (K >> 1);
    for (int gs = 0; gs < g_steps; ++gs) {
        int g = g_start + gs;
        if (tid < 64) sx[tid] = __ldg(&Xb[(size_t)g * 64 + tid]);
        __syncthreads();

        #pragma unroll 1
        for (int k = 0; k < TOP_K; ++k) {
            int e = s_eids[k];
            size_t idx = ((size_t)e * num_nt + nt) * num_g + g;
            uint4 w0 = __ldg(W_tc + idx * 256 + 0   + tid);
            uint4 w1 = __ldg(W_tc + idx * 256 + 128 + tid);
            float sc_c = 1.0f;
            uint32_t s0_c = 0u, s1_c = 0u;
            if constexpr (SCALE_MODE == 0)      { sc_c = __half2float(__ldg(S128_f16 + idx * 128 + tid)); }
            else if constexpr (SCALE_MODE == 1) { sc_c = ue4m3_byte_to_float(__ldg(S128_ue + idx * 128 + sf_slot)); }
            else { s0_c = __ldg(S16_ue + idx * 256 + 0 + sf_slot); s1_c = __ldg(S16_ue + idx * 256 + 128 + sf_slot); }
            s_acc[k][tid] += eval_e8_k128_h2(s_tbl, sx, w0, w1, sc_c, s0_c, s1_c, (SCALE_MODE == 2));
        }
        if (gs + 1 < g_steps) __syncthreads();
    }

    int row = nt * 128 + tid;
    auto write_k = [&](int k, float v) {
        int slot = b * TOP_K + k;
        if (fuse_relu2) { float r = fmaxf(v, 0.0f); v = r * r; }
        if (routing_weights) v *= __ldg(&routing_weights[slot]);
        Y_bf16[(size_t)slot * N + row] = __float2bfloat16(v);
    };

    if (split_k == 1) {
        #pragma unroll 1
        for (int k = 0; k < TOP_K; ++k) {
            float ar = (SCALE_MODE != 0) ? __ldg(&alpha_row[(size_t)s_eids[k] * N + row]) : 1.0f;
            write_k(k, s_acc[k][tid] * ar);
        }
    } else {
        int tile_id = b * num_nt + nt;
        float *my_p = sk_partials + (((size_t)tile_id * split_k + sk) * TOP_K) * 128 + tid;
        #pragma unroll 1
        for (int k = 0; k < TOP_K; ++k) {
            float ar = (SCALE_MODE != 0) ? __ldg(&alpha_row[(size_t)s_eids[k] * N + row]) : 1.0f;
            my_p[k * 128] = s_acc[k][tid] * ar;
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
            for (int k = 0; k < TOP_K; ++k) {
                float s = 0.0f;
                for (int ss = 0; ss < split_k; ++ss)
                    s += __ldcg(&sk_partials[(((size_t)tile_id * split_k + ss) * TOP_K + k) * 128 + tid]);
                write_k(k, s);
            }
        }
    }
}

// `e2`: direct-indexed per-slot `8 CTAs/SM` GEMV for expanded inputs (`down_proj`) / general `top_k`!
template <int SCALE_MODE>
__global__ void __launch_bounds__(128, 8)
e8_moe_sm103_gemv_e2_kernel(
    const uint4 * __restrict__ W_tc,
    const __half * __restrict__ S128_f16,
    const uint8_t * __restrict__ S128_ue,
    const uint32_t * __restrict__ S16_ue,
    const float * __restrict__ alpha_row,
    const uint32_t * __restrict__ X_f16_u32, // [B_in, K/2]
    const int32_t * __restrict__ expert_ids, // [M]
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y_bf16,     // [M, N]
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int M, int top_k_div, int N, int K, int fuse_relu2
) {
    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t sx[64];
    __shared__ int      is_last_cta;

    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int m       = blockIdx.z;
    int split_k = gridDim.y;
    int num_nt  = gridDim.x;
    int num_g   = K >> 7;
    int base_g  = num_g / split_k;
    int rem_g   = num_g % split_k;
    int g_start = sk * base_g + min(sk, rem_g);
    int g_steps = base_g + (sk < rem_g ? 1 : 0);
    if (g_steps <= 0) return;

    int sf_slot = (tid & 31) * 4 + (tid >> 5);
    int eid     = __ldg(&expert_ids[m]);
    int in_row  = (top_k_div > 1) ? (m / top_k_div) : m;

    size_t exp_nt = ((size_t)eid * num_nt + nt) * num_g;
    const uint4    *W_base  = W_tc + exp_nt * 256 + tid;
    const __half   *S128f_b = S128_f16 ? (S128_f16 + exp_nt * 128 + tid)     : nullptr;
    const uint8_t  *S128u_b = S128_ue  ? (S128_ue  + exp_nt * 128 + sf_slot) : nullptr;
    const uint32_t *S16u_b  = S16_ue   ? (S16_ue   + exp_nt * 256 + sf_slot) : nullptr;
    const uint32_t *Xm      = X_f16_u32 + (size_t)in_row * (K >> 1);

    auto load_g = [&](int g_i, uint4 &w0, uint4 &w1, float &sc128, uint32_t &s0, uint32_t &s1) {
        w0 = __ldg(W_base + (size_t)g_i * 256 + 0);
        w1 = __ldg(W_base + (size_t)g_i * 256 + 128);
        if constexpr (SCALE_MODE == 0)      { sc128 = __half2float(__ldg(S128f_b + (size_t)g_i * 128)); s0 = s1 = 0u; }
        else if constexpr (SCALE_MODE == 1) { sc128 = ue4m3_byte_to_float(__ldg(S128u_b + (size_t)g_i * 128)); s0 = s1 = 0u; }
        else { sc128 = 1.0f; s0 = __ldg(S16u_b + (size_t)g_i * 256 + 0); s1 = __ldg(S16u_b + (size_t)g_i * 256 + 128); }
    };

    uint4 w0_c, w1_c; float sc_c; uint32_t s0_c, s1_c;
    load_g(g_start, w0_c, w1_c, sc_c, s0_c, s1_c);

    float acc = 0.0f;
    for (int gs = 0; gs < g_steps; ++gs) {
        int g = g_start + gs;
        if (tid < 64) sx[tid] = __ldg(&Xm[(size_t)g * 64 + tid]);
        __syncthreads();

        uint4 w0_n, w1_n; float sc_n = 0.0f; uint32_t s0_n = 0u, s1_n = 0u;
        if (gs + 1 < g_steps) load_g(g + 1, w0_n, w1_n, sc_n, s0_n, s1_n);

        acc += eval_e8_k128_h2(s_tbl, sx, w0_c, w1_c, sc_c, s0_c, s1_c, (SCALE_MODE == 2));
        w0_c = w0_n; w1_c = w1_n; sc_c = sc_n; s0_c = s0_n; s1_c = s1_n;
        if (gs + 1 < g_steps) __syncthreads();
    }

    int row = nt * 128 + tid;
    float ar = (SCALE_MODE != 0) ? __ldg(&alpha_row[(size_t)eid * N + row]) : 1.0f;
    float rw = routing_weights ? __ldg(&routing_weights[m]) : 1.0f;
    auto finalize = [&](float v) {
        if (fuse_relu2) { float r = fmaxf(v, 0.0f); v = r * r; }
        Y_bf16[(size_t)m * N + row] = __float2bfloat16(v * rw);
    };

    if (split_k == 1) {
        finalize(acc * ar);
    } else {
        int tile_id = m * num_nt + nt;
        sk_partials[((size_t)tile_id * split_k + sk) * 128 + tid] = acc * ar;
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            int arrived = atomicAdd(&tile_counters[tile_id], 1) + 1;
            is_last_cta = (arrived == split_k) ? 1 : 0;
            if (is_last_cta) tile_counters[tile_id] = 0;
        }
        __syncthreads();
        if (is_last_cta) {
            float sum = 0.0f;
            for (int ss = 0; ss < split_k; ++ss)
                sum += __ldcg(&sk_partials[((size_t)tile_id * split_k + ss) * 128 + tid]);
            finalize(sum);
        }
    }
}

// 2C. 1-Pass Coalesced `STG.128` Grouped/Gather BF16 -> Optional `RHT_128` -> NVFP4 + `SFB_swiz_tile` (`sm_103a`)
template <int N_T, bool IS_GATHER, bool APPLY_RHT>
__global__ void __launch_bounds__(128)
e8_moe_quant_nvfp4_grouped_swiz_sm103_kernel(
    const __nv_bfloat16 * __restrict__ X_bf16,
    const float * __restrict__ rht_signs,
    const int32_t * __restrict__ tile_row_start,
    const int32_t * __restrict__ tile_row_count,
    const int32_t * __restrict__ num_active_tiles,
    const int32_t * __restrict__ sorted_ids,
    uint8_t * __restrict__ X_fp4,
    uint32_t * __restrict__ SFB_swiz_tile,
    int top_k_div, int K
) {
    int bt = blockIdx.x;
    int ks = blockIdx.y;
    int sb = blockIdx.z;
    if (bt >= num_active_tiles[0]) return;

    constexpr int SFB_BLKS = (N_T == 256) ? 2 : 1;
    __shared__ uint32_t sm_sfb[4][128];

    int num_k256 = K >> 8;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int sub16 = lane & 15;
    int ksub  = lane >> 3;
    bool is_sf_lane = ((lane & 7) == 0);

    reinterpret_cast<uint4*>(sm_sfb)[tid] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
    int row_count = tile_row_count ? tile_row_count[bt] : N_T;
    int sb_row0   = sb * 128;
    int rows_sb   = min(128, max(0, row_count - sb_row0));
    int k_off     = ks * 256 + lane * 8;

    for (int r = wid; r < rows_sb; r += 4) {
        int dst_slot = row_start + sb_row0 + r;
        int src_row  = dst_slot;
        bool valid   = true;
        if constexpr (IS_GATHER) {
            int pid = sorted_ids[dst_slot];
            if (pid < 0) valid = false;
            else src_row = (top_k_div > 1) ? (pid / top_k_div) : pid;
        }
        if (valid) {
            float v[8];
            load_bf16x8_apply_signs(
                X_bf16 + (size_t)src_row * K + k_off,
                (APPLY_RHT && rht_signs) ? (rht_signs + k_off) : nullptr,
                v
            );
            if constexpr (APPLY_RHT) rht128_halfwarp8(v, sub16);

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
            reinterpret_cast<uint32_t*>(X_fp4 + (size_t)dst_slot * (K >> 1) + (size_t)ks * 128)[lane] =
                c2(v[0], v[1]) | (c2(v[2], v[3]) << 8) | (c2(v[4], v[5]) << 16) | (c2(v[6], v[7]) << 24);

            uint32_t s0 = static_cast<uint32_t>(sf_byte);
            uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2, 8);
            uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4, 8);
            uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6, 8);
            if (is_sf_lane) sm_sfb[ksub][(r & 31) * 4 + (r >> 5)] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        } else {
            reinterpret_cast<uint32_t*>(X_fp4 + (size_t)dst_slot * (K >> 1) + (size_t)ks * 128)[lane] = 0u;
        }
    }
    __syncthreads();
    uint32_t *dst_sfb = SFB_swiz_tile + (((size_t)bt * num_k256 + ks) * SFB_BLKS + sb) * 512;
    reinterpret_cast<uint4*>(dst_sfb)[tid] = reinterpret_cast<const uint4*>(sm_sfb)[tid];
}

// 2D. 4-CTA/SM (`592` CTAs!) TMA-Weight-Pipelined Persistent Stream-K `1SM` `TS`-mode `tcgen05` `E8` MoE
template <int N_T, bool IS_GS16>
__global__ void __launch_bounds__(192, (N_T <= 32) ? 4 : 2)
e8_moe_streamk_1sm_ts_a4_kernel(
    const uint4 * __restrict__ W_tc,              // [E, N/128, K/128, 2, 128]
    const uint8_t * __restrict__ S128_ue_tc,      // [E, N/128, K/128, 128]
    const uint32_t * __restrict__ S16_ue_tc,      // [E, N/128, K/128, 2, 128]
    const float * __restrict__ alpha_row,         // [E, N]
    const __grid_constant__ CUtensorMap tmap_x64,
    const uint32_t * __restrict__ SFB_swiz_tile,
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
    constexpr int TMA_STAGES  = (N_T == 32 && IS_GS16) ? 2 : ((N_T == 32 || (N_T <= 16 && IS_GS16)) ? 3 : 4);
    constexpr int TMEM_STAGES = 2;
    constexpr int SFA_SUBS    = IS_GS16 ? 4 : 2;
    constexpr int D_COLS      = (N_T <= 32) ? 32 : N_T;
    constexpr int TMEM_COLS   = (N_T <= 32) ? 128 : 256;
    constexpr int SF_BASE     = D_COLS;
    constexpr int A_BASE      = D_COLS + 32;
    constexpr bool USE_STG128 = (N_T == 64);
    constexpr int LD_CHUNK    = (N_T >= 32) ? 32 : ((N_T == 8) ? 8 : 16);
    constexpr size_t S_RAW_STAGE_BYTES = IS_GS16 ? 2048 : 256;

    extern __shared__ uint8_t smem_buf[];
    uint32_t raw_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    uint8_t *smem_base = smem_buf + ((512u - (raw_addr & 511u)) & 511u);

    constexpr size_t B_SMEM_OFF   = 0;
    constexpr size_t W_RAW_OFF    = B_SMEM_OFF   + TMA_STAGES * 2 * N_T * 4 * sizeof(uint4);
    constexpr size_t SFB_SMEM_OFF = W_RAW_OFF    + TMA_STAGES * 8192;
    constexpr size_t SFA_SMEM_OFF = SFB_SMEM_OFF + TMA_STAGES * 4 * 128 * sizeof(uint32_t);
    constexpr size_t S_RAW_OFF    = SFA_SMEM_OFF + TMEM_STAGES * SFA_SUBS * 128 * sizeof(uint32_t);
    constexpr size_t EPI_SMEM_OFF = (S_RAW_OFF   + TMA_STAGES * S_RAW_STAGE_BYTES + 255) & ~size_t(255);

    auto B_smem   = reinterpret_cast<uint4(*)[2][N_T][4]>(smem_base + B_SMEM_OFF);
    auto W_raw    = reinterpret_cast<uint4(*)[4][128]>(smem_base + W_RAW_OFF);
    auto SFB_smem = reinterpret_cast<uint32_t(*)[4][128]>(smem_base + SFB_SMEM_OFF);
    auto SFA_smem = reinterpret_cast<uint32_t(*)[SFA_SUBS][128]>(smem_base + SFA_SMEM_OFF);
    auto S_raw8   = reinterpret_cast<uint8_t(*)[2][128]>(smem_base + S_RAW_OFF);
    auto S_raw32  = reinterpret_cast<uint32_t(*)[4][128]>(smem_base + S_RAW_OFF);
    auto EPI_u32  = reinterpret_cast<uint32_t(*)[64]>(smem_base + EPI_SMEM_OFF);

    __shared__ uint32_t s_tbl[528];
    __shared__ uint32_t tmem_base;
    __shared__ uint64_t mbar_tma_full[TMA_STAGES];
    __shared__ uint64_t mbar_w_empty[TMA_STAGES];
    __shared__ uint64_t mbar_b_empty[TMA_STAGES];
    __shared__ uint64_t mbar_a_full[TMEM_STAGES];
    __shared__ uint64_t mbar_a_empty[TMEM_STAGES];
    __shared__ uint64_t mbar_tile_done;
    __shared__ uint64_t mbar_tile_free;
    __shared__ int      s_is_last;
    __shared__ float    s_1sm_rw[32];

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int num_nt   = N >> 7;
    int num_g    = K >> 7;
    int num_k256 = num_g >> 1;
    int active_m = num_active_tiles[0];

    for (int i = tid; i < 528; i += 192) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < TMA_STAGES; ++i) {
            mbar_init(&mbar_tma_full[i], 1);
            mbar_init(&mbar_w_empty[i], 4);
            mbar_init(&mbar_b_empty[i], 1);
        }
        #pragma unroll
        for (int i = 0; i < TMEM_STAGES; ++i) {
            mbar_init(&mbar_a_full[i], 4);
            mbar_init(&mbar_a_empty[i], 1);
        }
        mbar_init(&mbar_tile_done, 1);
        mbar_init(&mbar_tile_free, 4);
    }
    if (warp_id == 4) {
        uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(sp), "n"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();

    StreamKIter iter;
    iter.init(active_m, num_nt, num_k256, blockIdx.x, gridDim.x, enable_sk);

    if (iter.total_tiles > 0) {
        int t_idx, k_beg, k_end, t_local, p_first, p_last;
        bool is_split;

        if (warp_id == 5) {
            if (cute::elect_one_sync()) {
                constexpr uint32_t TX_BYTES = static_cast<uint32_t>(N_T) * 128u + 2048u + 8192u + static_cast<uint32_t>(S_RAW_STAGE_BYTES);
                int r = 0, gstep = 0;
                uint32_t p_emp = 0u;
                while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                    int bt = t_idx / num_nt;
                    int nt = t_idx % num_nt;
                    int expert_id = tile_expert[bt];
                    int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
                    size_t exp_nt = ((size_t)expert_id * num_nt + nt) * num_g;
                    const uint4    *W_nt   = W_tc + exp_nt * 256;
                    const uint8_t  *S128nt = (!IS_GS16) ? (S128_ue_tc + exp_nt * 128) : nullptr;
                    const uint32_t *S16nt  = ( IS_GS16) ? (S16_ue_tc  + exp_nt * 256) : nullptr;
                    for (int ks = k_beg; ks < k_end; ++ks, ++gstep) {
                        if (gstep >= TMA_STAGES) {
                            mbar_wait_sleep(&mbar_w_empty[r], p_emp);
                            mbar_wait_sleep(&mbar_b_empty[r], p_emp);
                        }
                        int g0 = ks * 2;
                        mbar_arrive_expect_tx(&mbar_tma_full[r], TX_BYTES);
                        tma_load_1d(W_raw[r], W_nt + (size_t)ks * 512, 8192u, &mbar_tma_full[r]);
                        if constexpr (!IS_GS16) {
                            tma_load_1d(S_raw8[r], S128nt + (size_t)ks * 256, 256u, &mbar_tma_full[r]);
                        } else {
                            tma_load_1d(S_raw32[r], S16nt + (size_t)ks * 512, 2048u, &mbar_tma_full[r]);
                        }
                        tma_load_2d(B_smem[r][0], &tmap_x64, g0 * 64,       row_start, &mbar_tma_full[r]);
                        tma_load_2d(B_smem[r][1], &tmap_x64, (g0 + 1) * 64, row_start, &mbar_tma_full[r]);
                        tma_load_1d(SFB_smem[r], SFB_swiz_tile + ((size_t)bt * num_k256 + ks) * 512, 2048u, &mbar_tma_full[r]);
                        if (++r == TMA_STAGES) { r = 0; if (gstep >= TMA_STAGES) p_emp ^= 1u; }
                    }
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

                int s = 0, r = 0, t_iter = 0;
                uint32_t p_a = 0u;
                while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                    if (t_iter >= 1) mbar_wait_sleep(&mbar_tile_free, (t_iter - 1) & 1u);
                    uint32_t af = 0u;
                    for (int ks = k_beg; ks < k_end; ++ks) {
                        mbar_wait_sleep(&mbar_a_full[s], p_a);
                        uint32_t ta     = tmem_base + A_BASE + s * 32;
                        uint64_t sfa_s  = sfa_base_d + static_cast<uint64_t>(s * (SFA_SUBS * 32));
                        uint64_t sfb0_d = sfb_base_d + static_cast<uint64_t>(r * 128);

                        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa0), "l"(sfa_s + 0ULL));
                        if constexpr (IS_GS16) {
                            asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa1), "l"(sfa_s + 32ULL));
                        }
                        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb0), "l"(sfb0_d + 0ULL));
                        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb1), "l"(sfb0_d + 32ULL));

                        uint64_t bd0 = make_desc_swizzle64(B_smem[r][0], 0);
                        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
                            "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                            :: "r"(tmem_d), "r"(ta + 0), "l"(bd0), "r"(idesc0), "r"(tmem_sfa0), "r"(tmem_sfb0), "r"(af));
                        af = 1u;

                        uint64_t bd1 = make_desc_swizzle64(B_smem[r][0], 32);
                        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, 1, 0;\n\t"
                            "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                            :: "r"(tmem_d), "r"(ta + 8), "l"(bd1), "r"(idesc1), "r"(tmem_sfa1), "r"(tmem_sfb1));

                        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa2), "l"(sfa_s + (IS_GS16 ? 64ULL : 32ULL)));
                        if constexpr (IS_GS16) {
                            asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa3), "l"(sfa_s + 96ULL));
                        }
                        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb2), "l"(sfb0_d + 64ULL));
                        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb3), "l"(sfb0_d + 96ULL));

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
                        if (++s == TMEM_STAGES) { s = 0; p_a ^= 1u; }
                        if (++r == TMA_STAGES)  { r = 0; }
                    }
                    tcgen05_commit_1sm(&mbar_tile_done);
                    ++t_iter;
                }
            }
        } else {
            uint32_t row_off = (warp_id * 32) << 16;
            int s = 0, r = 0, gstep = 0, t_iter = 0;
            uint32_t p_tma = 0u, p_emp = 0u;
            bool has_rw = (routing_weights != nullptr);

            while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                int bt = t_idx / num_nt;
                int nt = t_idx % num_nt;
                int expert_id = tile_expert[bt];
                int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
                int row_count = tile_row_count ? tile_row_count[bt] : N_T;
                int seg_k = k_end - k_beg;

                for (int i = 0; i < seg_k; ++i, ++gstep) {
                    mbar_wait_sleep(&mbar_tma_full[r], p_tma);
                    if (gstep >= TMEM_STAGES) mbar_wait_sleep(&mbar_a_empty[s], p_emp);

                    uint32_t ta = (tmem_base + A_BASE + s * 32) + row_off;
                    #define STREAM_E8M_ST8(IDX, OFF) do { \
                        uint4 w = W_raw[r][(IDX)][tid]; \
                        uint32_t a0 = decode_e8_e2m1_2kb(s_tbl, w.x & 0xFFFFu); \
                        uint32_t a1 = decode_e8_e2m1_2kb(s_tbl, w.x >> 16); \
                        uint32_t a2 = decode_e8_e2m1_2kb(s_tbl, w.y & 0xFFFFu); \
                        uint32_t a3 = decode_e8_e2m1_2kb(s_tbl, w.y >> 16); \
                        uint32_t a4 = decode_e8_e2m1_2kb(s_tbl, w.z & 0xFFFFu); \
                        uint32_t a5 = decode_e8_e2m1_2kb(s_tbl, w.z >> 16); \
                        uint32_t a6 = decode_e8_e2m1_2kb(s_tbl, w.w & 0xFFFFu); \
                        uint32_t a7 = decode_e8_e2m1_2kb(s_tbl, w.w >> 16); \
                        asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" \
                            :: "r"(ta + (OFF)), "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)); \
                    } while(0)
                    STREAM_E8M_ST8(0,  0);
                    STREAM_E8M_ST8(1,  8);
                    STREAM_E8M_ST8(2, 16);
                    STREAM_E8M_ST8(3, 24);
                    #undef STREAM_E8M_ST8

                    if constexpr (!IS_GS16) {
                        SFA_smem[s][0][tid] = static_cast<uint32_t>(S_raw8[r][0][tid]) * 0x01010101u;
                        SFA_smem[s][1][tid] = static_cast<uint32_t>(S_raw8[r][1][tid]) * 0x01010101u;
                    } else {
                        SFA_smem[s][0][tid] = S_raw32[r][0][tid];
                        SFA_smem[s][1][tid] = S_raw32[r][1][tid];
                        SFA_smem[s][2][tid] = S_raw32[r][2][tid];
                        SFA_smem[s][3][tid] = S_raw32[r][3][tid];
                    }

                    asm volatile("tcgen05.wait::st.sync.aligned;\n\tfence.proxy.async.shared::cta;\n\ttcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (cute::elect_one_sync()) {
                        mbar_arrive_one(&mbar_w_empty[r]);
                        mbar_arrive_one(&mbar_a_full[s]);
                    }
                    if (++s == TMEM_STAGES) { s = 0; if (gstep >= TMEM_STAGES) p_emp ^= 1u; }
                    if (++r == TMA_STAGES)  { r = 0; p_tma ^= 1u; }
                }

                mbar_wait_sleep(&mbar_tile_done, t_iter & 1u);
                asm volatile("tcgen05.fence::after_thread_sync;");

                int row0 = nt * 128;
                float ar = __ldg(&alpha_row[(size_t)expert_id * N + row0 + tid]);

                if (!is_split) {
                    if constexpr (USE_STG128) {
                        int lane = tid & 31;
                        int is_odd = lane & 1;
                        int col_u32_my = is_odd ? ((tid >> 1) ^ 16) : (tid >> 1);
                        int epi_c0 = tid >> 4;
                        int epi_vx = tid & 15;
                        #pragma unroll
                        for (int c0 = 0; c0 < N_T; c0 += 32) {
                            if (c0 >= row_count) break;
                            int rem_c = min(32, row_count - c0);
                            if (has_rw) {
                                if (tid < rem_c) {
                                    int rr = sorted_out ? (row_start + c0 + tid) : sorted_token_ids[row_start + c0 + tid];
                                    s_1sm_rw[tid] = (rr >= 0) ? __ldg(&routing_weights[rr]) : 0.0f;
                                } else if (tid < 32) {
                                    s_1sm_rw[tid] = 0.0f;
                                }
                                asm volatile("bar.sync 1, 128;");
                            }
                            float vals[32];
                            tcgen05_ld_chunk<32>(tmem_base + row_off + c0, vals);
                            if (c0 + 32 >= row_count) {
                                asm volatile("tcgen05.fence::before_thread_sync;");
                                __syncwarp();
                                if (cute::elect_one_sync()) mbar_arrive_one(&mbar_tile_free);
                            }
                            #pragma unroll
                            for (int i = 0; i < 32; i += 2) {
                                float v0 = vals[i] * ar, v1 = vals[i + 1] * ar;
                                if (fuse_relu2) {
                                    float r0 = fmaxf(v0, 0.0f); v0 = r0 * r0;
                                    float r1 = fmaxf(v1, 0.0f); v1 = r1 * r1;
                                }
                                if (has_rw) { v0 *= s_1sm_rw[i]; v1 *= s_1sm_rw[i + 1]; }
                                uint16_t b_ev = __bfloat16_as_ushort(__float2bfloat16(v0));
                                uint16_t b_od = __bfloat16_as_ushort(__float2bfloat16(v1));
                                uint16_t p_ev = __shfl_xor_sync(0xFFFFFFFFu, b_ev, 1);
                                uint16_t p_od = __shfl_xor_sync(0xFFFFFFFFu, b_od, 1);
                                uint32_t packed = is_odd
                                    ? (static_cast<uint32_t>(p_od) | (static_cast<uint32_t>(b_od) << 16))
                                    : (static_cast<uint32_t>(b_ev) | (static_cast<uint32_t>(p_ev) << 16));
                                EPI_u32[i + is_odd][col_u32_my] = packed;
                            }
                            asm volatile("bar.sync 1, 128;");
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                int ci = p * 8 + epi_c0;
                                if (ci < rem_c) {
                                    int out_r = sorted_out ? (row_start + c0 + ci) : sorted_token_ids[row_start + c0 + ci];
                                    if (out_r >= 0) {
                                        uint4 out_v = reinterpret_cast<const uint4*>(EPI_u32[ci])[epi_vx ^ ((ci & 1) << 2)];
                                        reinterpret_cast<uint4*>(Y_bf16 + (size_t)out_r * N + row0)[epi_vx] = out_v;
                                    }
                                }
                            }
                            asm volatile("bar.sync 1, 128;");
                        }
                        if (row_count <= 0) {
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            __syncwarp();
                            if (cute::elect_one_sync()) mbar_arrive_one(&mbar_tile_free);
                        }
                    } else {
                        #pragma unroll
                        for (int c0 = 0; c0 < N_T; c0 += LD_CHUNK) {
                            if (c0 < row_count) {
                                float vals[LD_CHUNK];
                                tcgen05_ld_chunk<LD_CHUNK>(tmem_base + row_off + c0, vals);
                                #pragma unroll
                                for (int i = 0; i < LD_CHUNK; ++i) {
                                    int c = c0 + i;
                                    if (c < row_count) {
                                        int out_r = sorted_out ? (row_start + c) : sorted_token_ids[row_start + c];
                                        if (out_r >= 0) {
                                            float v = vals[i] * ar;
                                            if (fuse_relu2) { float r_v = fmaxf(v, 0.0f); v = r_v * r_v; }
                                            if (has_rw) v *= __ldg(&routing_weights[out_r]);
                                            Y_bf16[(size_t)out_r * N + row0 + tid] = __float2bfloat16(v);
                                        }
                                    }
                                }
                            }
                        }
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        __syncwarp();
                        if (cute::elect_one_sync()) mbar_arrive_one(&mbar_tile_free);
                    }
                } else {
                    int my_slot = 2 * static_cast<int>(blockIdx.x) + ((k_beg > 0) ? 0 : 1);
                    constexpr size_t PART_STRIDE = (size_t)N_T * 128;
                    float *dst_p = sk_partials + (size_t)my_slot * PART_STRIDE + tid;
                    #pragma unroll
                    for (int c0 = 0; c0 < N_T; c0 += LD_CHUNK) {
                        if (c0 < row_count) {
                            float vals[LD_CHUNK];
                            tcgen05_ld_chunk<LD_CHUNK>(tmem_base + row_off + c0, vals);
                            #pragma unroll
                            for (int i = 0; i < LD_CHUNK; ++i)
                                if (c0 + i < row_count) dst_p[(c0 + i) * 128] = vals[i] * ar;
                        }
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (cute::elect_one_sync()) mbar_arrive_one(&mbar_tile_free);
                    asm volatile("bar.sync 1, 128;");
                    if (tid == 0) {
                        __threadfence();
                        int num_peers = p_last - p_first + 1;
                        int arrived = atomicAdd(&tile_counters[t_local], 1) + 1;
                        s_is_last = (arrived == num_peers) ? 1 : 0;
                        if (s_is_last) tile_counters[t_local] = 0;
                    }
                    asm volatile("bar.sync 1, 128;");
                    if (s_is_last) {
                        for (int c = 0; c < row_count; c += 4) {
                            float s4[4] = {0.f, 0.f, 0.f, 0.f};
                            for (int q = p_first; q <= p_last; ++q) {
                                int q_slot = 2 * q + ((q == p_first) ? 1 : 0);
                                const float *sp = sk_partials + (size_t)q_slot * PART_STRIDE + (size_t)c * 128 + tid;
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) if (c + j < row_count) s4[j] += __ldcg(&sp[j * 128]);
                            }
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (c + j < row_count) {
                                    int out_r = sorted_out ? (row_start + c + j) : sorted_token_ids[row_start + c + j];
                                    if (out_r >= 0) {
                                        float v = s4[j];
                                        if (fuse_relu2) { float r_v = fmaxf(v, 0.0f); v = r_v * r_v; }
                                        if (has_rw) v *= __ldg(&routing_weights[out_r]);
                                        Y_bf16[(size_t)out_r * N + row0 + tid] = __float2bfloat16(v);
                                    }
                                }
                            }
                        }
                    }
                }
                ++t_iter;
            }
        }
    }

    __syncthreads();
    if (warp_id == 4) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_base), "n"(TMEM_COLS));
    }
}

// 2E. Zero-Spill Persistent Stream-K `2SM` `SM103_MXF4_ULTRA` (`K=96`, `U_WARPS=8` = 448 threads!) `E8` MoE
template <int N_T, bool IS_GS16>
__global__ __cluster_dims__(2, 1, 1)
void __launch_bounds__(448, 1)
e8_moe_streamk_2sm_ultra_kernel(
    const uint4 * __restrict__ W_tc,
    const uint8_t * __restrict__ S128_ue_tc,
    const uint32_t * __restrict__ S16_ue_tc,
    const float * __restrict__ alpha_row,
    const __grid_constant__ CUtensorMap tmap_x128,
    const uint32_t * __restrict__ SFB_swiz_tile,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_row_start,
    const int32_t * __restrict__ tile_row_count,
    const int32_t * __restrict__ num_active_tiles,
    const int32_t * __restrict__ sorted_token_ids,
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int N, int K, int num_clusters, int use_k96, int sorted_out, int fuse_relu2, int enable_sk
) {
    constexpr int U_WARPS    = 8;
    constexpr int B_HALF     = N_T / 2;
    constexpr int SFB_BLKS   = (N_T == 256) ? 2 : 1;
    constexpr int SFA_SUBS   = IS_GS16 ? 4 : 2;
    constexpr int D_COLS     = N_T;
    constexpr int D_STAGES   = (N_T <= 128) ? 2 : 1;
    constexpr int STAGES     = (N_T == 256) ? 4 : 5;
    constexpr int EPI_HALVES = (N_T >= 128) ? 2 : 1;
    constexpr int EPI_ROWS   = N_T / EPI_HALVES;
    constexpr int EPI_LD     = (EPI_ROWS >= 32) ? 32 : EPI_ROWS;
    constexpr int EPI_WID0   = U_WARPS;
    constexpr int MMA_WID    = U_WARPS + 4;
    constexpr int TMA_WID    = U_WARPS + 5;
    constexpr int TMEM_COLS  = 512;

    extern __shared__ uint8_t smem_buf[];
    uint32_t raw_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    uint8_t *smem_base = smem_buf + ((1024u - (raw_addr & 1023u)) & 1023u);

    constexpr size_t A_SMEM_OFF   = 0;
    constexpr size_t B_SMEM_OFF   = A_SMEM_OFF   + STAGES * 16384;
    constexpr size_t SFA_SMEM_OFF = B_SMEM_OFF   + STAGES * B_HALF * 128;
    constexpr size_t SFB_SMEM_OFF = SFA_SMEM_OFF + STAGES * SFA_SUBS * 512;
    constexpr size_t EPI_SMEM_OFF = (SFB_SMEM_OFF + STAGES * SFB_BLKS * 2048 + 255) & ~size_t(255);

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
    __shared__ int      s_epi_is_last;
    __shared__ float    s_epi_rw[EPI_ROWS];

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    uint32_t cta_rank = get_cta_rank();

    int cluster_id = blockIdx.x >> 1;
    int num_nt128  = N >> 7;
    int num_np     = num_nt128 >> 1;
    int num_g      = K >> 7;
    int num_k256   = num_g >> 1;
    int active_m   = num_active_tiles[0];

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

    StreamKIter iter;
    iter.init(active_m, num_np, num_k256, cluster_id, num_clusters, enable_sk);

    if (iter.total_tiles > 0) {
        int t_idx, k_beg, k_end, t_local, p_first, p_last;
        bool is_split;

        if (warp_id == TMA_WID) {
            if (cute::elect_one_sync()) {
                constexpr uint32_t B_TX = static_cast<uint32_t>(B_HALF) * 128u + static_cast<uint32_t>(SFB_BLKS) * 2048u;
                uint64_t *mbar_tma_b = (cta_rank == 0) ? mbar_b_full : mbar_b_local;
                int s = 0, gstep = 0;
                uint32_t p_ab = 0u;
                while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                    int bt = t_idx / num_np;
                    int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
                    int b_my = row_start + static_cast<int>(cta_rank) * B_HALF;
                    for (int ks = k_beg; ks < k_end; ++ks, ++gstep) {
                        if (gstep >= STAGES) mbar_wait_sleep(&mbar_ab_empty[s], p_ab);
                        mbar_arrive_expect_tx(&mbar_tma_b[s], B_TX);
                        tma_load_2d(B_smem[s], &tmap_x128, ks * 128, b_my, &mbar_tma_b[s]);
                        const uint32_t *sfb_ptr = SFB_swiz_tile + (((size_t)bt * num_k256 + ks) * SFB_BLKS) * 512;
                        tma_load_1d(SFB_smem[s][0], sfb_ptr, 2048u, &mbar_tma_b[s]);
                        if constexpr (SFB_BLKS == 2) {
                            tma_load_1d(SFB_smem[s][1], sfb_ptr + 512, 2048u, &mbar_tma_b[s]);
                        }
                        if (++s == STAGES) { s = 0; if (gstep >= STAGES) p_ab ^= 1u; }
                    }
                }
            }
        } else if (warp_id == MMA_WID) {
            if (cta_rank == 1 && cute::elect_one_sync()) {
                int s = 0; uint32_t p_loc = 0u;
                while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                    for (int ks = k_beg; ks < k_end; ++ks) {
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

                while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                    int d_buf = (D_STAGES == 2) ? (t_iter & 1) : 0;
                    if (t_iter >= D_STAGES) {
                        uint32_t p_de = (D_STAGES == 2) ? (((t_iter - 2) >> 1) & 1u) : ((t_iter - 1) & 1u);
                        mbar_wait_sleep(&mbar_d_empty[d_buf], p_de);
                    }
                    uint32_t tmem_d = tmem_base + d_buf * D_COLS;
                    uint32_t af = 0u;
                    int seg_k = k_end - k_beg;

                    int full768 = use_k96 ? (seg_k / 3) : 0;
                    int tail256 = use_k96 ? (seg_k % 3) : seg_k;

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
                    ++t_iter;
                }
            }
        } else if (warp_id < U_WARPS) {
            int u_row  = tid & 127;
            int u_half = tid >> 7;
            int c_base = u_half * 4;
            uint32_t row_sw = static_cast<uint32_t>(u_row) & 7u;
            int s = 0, gstep = 0;
            uint32_t p_ab = 0u;

            while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                int bt = t_idx / num_np;
                int np = t_idx % num_np;
                int expert_id = tile_expert[bt];
                int nt = np * 2 + static_cast<int>(cta_rank);
                size_t exp_nt = ((size_t)expert_id * num_nt128 + nt) * num_g;
                const uint4    *W_nt  = W_tc + exp_nt * 256 + u_row;
                const uint8_t  *S128  = (!IS_GS16) ? (S128_ue_tc + exp_nt * 128 + u_row) : nullptr;
                const uint32_t *S16   = ( IS_GS16) ? (S16_ue_tc  + exp_nt * 256 + u_row) : nullptr;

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

                int seg_k = k_end - k_beg;
                uint32_t sv0_c=0, sv1_c=0, sv0_n=0, sv1_n=0, sv0_n2=0, sv1_n2=0;
                uint4 w0_c=make_uint4(0,0,0,0), w1_c=make_uint4(0,0,0,0);
                uint4 w0_n=make_uint4(0,0,0,0), w1_n=make_uint4(0,0,0,0);
                uint4 w0_n2=make_uint4(0,0,0,0), w1_n2=make_uint4(0,0,0,0);
                if (seg_k > 0) load_ks(k_beg + 0, sv0_c, sv1_c, w0_c, w1_c);
                if (seg_k > 1) load_ks(k_beg + 1, sv0_n, sv1_n, w0_n, w1_n);

                for (int i = 0; i < seg_k; ++i, ++gstep) {
                    if (i + 2 < seg_k) load_ks(k_beg + i + 2, sv0_n2, sv1_n2, w0_n2, w1_n2);
                    if (gstep >= STAGES) mbar_wait_sleep(&mbar_ab_empty[s], p_ab);

                    #define STS_E8M_U8(W, C0, C1) do { \
                        A_smem[s][u_row][(c_base + (C0)) ^ row_sw] = make_uint4( \
                            decode_e8_e2m1_2kb(s_tbl, (W).x & 0xFFFFu), decode_e8_e2m1_2kb(s_tbl, (W).x >> 16), \
                            decode_e8_e2m1_2kb(s_tbl, (W).y & 0xFFFFu), decode_e8_e2m1_2kb(s_tbl, (W).y >> 16)); \
                        A_smem[s][u_row][(c_base + (C1)) ^ row_sw] = make_uint4( \
                            decode_e8_e2m1_2kb(s_tbl, (W).z & 0xFFFFu), decode_e8_e2m1_2kb(s_tbl, (W).z >> 16), \
                            decode_e8_e2m1_2kb(s_tbl, (W).w & 0xFFFFu), decode_e8_e2m1_2kb(s_tbl, (W).w >> 16)); \
                    } while(0)
                    STS_E8M_U8(w0_c, 0, 1);
                    STS_E8M_U8(w1_c, 2, 3);
                    #undef STS_E8M_U8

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
            bool has_rw = (routing_weights != nullptr);

            int t_iter = 0;
            while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                int bt = t_idx / num_np;
                int np = t_idx % num_np;
                int expert_id = tile_expert[bt];
                int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
                int row_count = tile_row_count ? tile_row_count[bt] : N_T;
                int nt   = np * 2 + static_cast<int>(cta_rank);
                int row0 = nt * 128;
                float ar = __ldg(&alpha_row[(size_t)expert_id * N + row0 + e_tid]);

                int d_buf = (D_STAGES == 2) ? (t_iter & 1) : 0;
                uint32_t p_df = (D_STAGES == 2) ? ((t_iter >> 1) & 1u) : (t_iter & 1u);
                mbar_wait_sleep(&mbar_d_full[d_buf], p_df);
                asm volatile("tcgen05.fence::after_thread_sync;");
                uint32_t tmem_d = tmem_base + d_buf * D_COLS;

                if (!is_split) {
                    int last_valid_half = (row_count > 0) ? ((row_count - 1) / EPI_ROWS) : 0;
                    if (last_valid_half >= EPI_HALVES) last_valid_half = EPI_HALVES - 1;
                    bool arrived_d_empty = false;
                    #pragma unroll
                    for (int half = 0; half < EPI_HALVES; ++half) {
                        int c_half = half * EPI_ROWS;
                        if (c_half >= row_count) break;
                        int rem_in_half = min(EPI_ROWS, row_count - c_half);
                        if (has_rw) {
                            if (e_tid < rem_in_half) {
                                int rr = sorted_out ? (row_start + c_half + e_tid) : sorted_token_ids[row_start + c_half + e_tid];
                                s_epi_rw[e_tid] = (rr >= 0) ? __ldg(&routing_weights[rr]) : 0.0f;
                            } else if (e_tid < EPI_ROWS) {
                                s_epi_rw[e_tid] = 0.0f;
                            }
                            asm volatile("bar.sync 2, 128;");
                        }
                        #pragma unroll
                        for (int sub = 0; sub < EPI_ROWS; sub += EPI_LD) {
                            if (sub >= rem_in_half) break;
                            float vals[EPI_LD];
                            tcgen05_ld_chunk<EPI_LD>(tmem_d + row_off + c_half + sub, vals);
                            if (half == last_valid_half && (sub + EPI_LD >= rem_in_half)) {
                                asm volatile("tcgen05.fence::before_thread_sync;");
                                __syncwarp();
                                if (cute::elect_one_sync()) mbar_arrive_cluster(&mbar_d_empty[d_buf], 0);
                                arrived_d_empty = true;
                            }
                            #pragma unroll
                            for (int i = 0; i < EPI_LD; i += 2) {
                                float v0 = vals[i] * ar, v1 = vals[i + 1] * ar;
                                if (fuse_relu2) {
                                    float r0 = fmaxf(v0, 0.0f); v0 = r0 * r0;
                                    float r1 = fmaxf(v1, 0.0f); v1 = r1 * r1;
                                }
                                if (has_rw) { v0 *= s_epi_rw[sub + i]; v1 *= s_epi_rw[sub + i + 1]; }
                                uint16_t b_ev = __bfloat16_as_ushort(__float2bfloat16(v0));
                                uint16_t b_od = __bfloat16_as_ushort(__float2bfloat16(v1));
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
                            if (ci < rem_in_half) {
                                int out_r = sorted_out ? (row_start + c_half + ci) : sorted_token_ids[row_start + c_half + ci];
                                if (out_r >= 0) {
                                    uint4 out_v = reinterpret_cast<const uint4*>(EPI_u32[ci])[epi_vx ^ ((ci & 1) << 2)];
                                    reinterpret_cast<uint4*>(Y_bf16 + (size_t)out_r * N + row0)[epi_vx] = out_v;
                                }
                            }
                        }
                        asm volatile("bar.sync 2, 128;");
                    }
                    if (!arrived_d_empty) {
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        __syncwarp();
                        if (cute::elect_one_sync()) mbar_arrive_cluster(&mbar_d_empty[d_buf], 0);
                    }
                } else {
                    int my_slot = (2 * cluster_id + ((k_beg > 0) ? 0 : 1)) * 2 + static_cast<int>(cta_rank);
                    constexpr size_t PART_STRIDE = (size_t)N_T * 128;
                    float *dst_p = sk_partials + (size_t)my_slot * PART_STRIDE + e_tid;
                    #pragma unroll
                    for (int c0 = 0; c0 < N_T; c0 += EPI_LD) {
                        float vals[EPI_LD];
                        tcgen05_ld_chunk<EPI_LD>(tmem_d + row_off + c0, vals);
                        if (c0 + EPI_LD == N_T) {
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            __syncwarp();
                            if (cute::elect_one_sync()) mbar_arrive_cluster(&mbar_d_empty[d_buf], 0);
                        }
                        if (c0 < row_count) {
                            #pragma unroll
                            for (int i = 0; i < EPI_LD; ++i)
                                if (c0 + i < row_count) dst_p[(c0 + i) * 128] = vals[i] * ar;
                        }
                    }
                    asm volatile("bar.sync 2, 128;");
                    if (e_tid == 0) {
                        __threadfence();
                        int ctr_idx = t_local * 2 + static_cast<int>(cta_rank);
                        int num_peers = p_last - p_first + 1;
                        int arrived = atomicAdd(&tile_counters[ctr_idx], 1) + 1;
                        s_epi_is_last = (arrived == num_peers) ? 1 : 0;
                        if (s_epi_is_last) tile_counters[ctr_idx] = 0;
                    }
                    asm volatile("bar.sync 2, 128;");
                    if (s_epi_is_last) {
                        for (int c_blk = 0; c_blk < row_count; c_blk += EPI_ROWS) {
                            int blk_cnt = min(EPI_ROWS, row_count - c_blk);
                            for (int sub = 0; sub < blk_cnt; sub += 8) {
                                float acc8[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
                                for (int q = p_first; q <= p_last; ++q) {
                                    int q_slot = (2 * q + ((q == p_first) ? 1 : 0)) * 2 + static_cast<int>(cta_rank);
                                    const float *sp = sk_partials + (size_t)q_slot * PART_STRIDE + (size_t)(c_blk + sub) * 128 + e_tid;
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) if (sub + j < blk_cnt) acc8[j] += __ldcg(&sp[j * 128]);
                                }
                                #pragma unroll
                                for (int j = 0; j < 8; j += 2) {
                                    float v0 = acc8[j], v1 = acc8[j + 1];
                                    if (fuse_relu2) {
                                        float r0 = fmaxf(v0, 0.0f); v0 = r0 * r0;
                                        float r1 = fmaxf(v1, 0.0f); v1 = r1 * r1;
                                    }
                                    if (has_rw) {
                                        int c0 = c_blk + sub + j;
                                        int r0 = (c0 < row_count) ? (sorted_out ? (row_start + c0) : sorted_token_ids[row_start + c0]) : -1;
                                        int r1 = (c0 + 1 < row_count) ? (sorted_out ? (row_start + c0 + 1) : sorted_token_ids[row_start + c0 + 1]) : -1;
                                        if (r0 >= 0) v0 *= __ldg(&routing_weights[r0]);
                                        if (r1 >= 0) v1 *= __ldg(&routing_weights[r1]);
                                    }
                                    uint16_t b_ev = __bfloat16_as_ushort(__float2bfloat16(v0));
                                    uint16_t b_od = __bfloat16_as_ushort(__float2bfloat16(v1));
                                    uint16_t p_ev = __shfl_xor_sync(0xFFFFFFFFu, b_ev, 1);
                                    uint16_t p_od = __shfl_xor_sync(0xFFFFFFFFu, b_od, 1);
                                    uint32_t packed = is_odd
                                        ? (static_cast<uint32_t>(p_od) | (static_cast<uint32_t>(b_od) << 16))
                                        : (static_cast<uint32_t>(b_ev) | (static_cast<uint32_t>(p_ev) << 16));
                                    EPI_u32[sub + j + is_odd][col_u32_my] = packed;
                                }
                            }
                            asm volatile("bar.sync 2, 128;");
                            for (int p = 0; p < (EPI_ROWS / 8); ++p) {
                                int ci = p * 8 + epi_c0;
                                if (ci < blk_cnt) {
                                    int out_r = sorted_out ? (row_start + c_blk + ci) : sorted_token_ids[row_start + c_blk + ci];
                                    if (out_r >= 0) {
                                        uint4 out_v = reinterpret_cast<const uint4*>(EPI_u32[ci])[epi_vx ^ ((ci & 1) << 2)];
                                        reinterpret_cast<uint4*>(Y_bf16 + (size_t)out_r * N + row0)[epi_vx] = out_v;
                                    }
                                }
                            }
                            asm volatile("bar.sync 2, 128;");
                        }
                    }
                }
                ++t_iter;
            }
        }
    }

    my_cluster_sync();
    __syncthreads();
    if (warp_id == MMA_WID) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_base), "n"(TMEM_COLS));
    }
}

// 2F. Direct-from-`W_tc` `sm_103a` MoE Dequantizer -> `[E, N, K]` BF16
template <int SCALE_MODE>
__global__ void __launch_bounds__(128)
e8_moe_dequant_sm103_to_bf16_kernel(
    const uint4 * __restrict__ W_tc,
    const __half * __restrict__ S128_f16,
    const uint8_t * __restrict__ S128_ue,
    const uint32_t * __restrict__ S16_ue,
    const float * __restrict__ alpha_row,
    __nv_bfloat16 * __restrict__ W_bf16_out,
    int E, int N, int K
) {
    __shared__ uint32_t s_tbl[528];
    int tid = threadIdx.x;
    for (int i = tid; i < 528; i += 128) s_tbl[i] = E8_UNIFIED_TBL_CONST[i];
    __syncthreads();

    int nt = blockIdx.x;
    int g  = blockIdx.y;
    int e  = blockIdx.z;
    int num_nt = N >> 7;
    int num_g  = K >> 7;
    if (e >= E || nt >= num_nt || g >= num_g) return;

    int row = nt * 128 + tid;
    int sf_slot = (tid & 31) * 4 + (tid >> 5);
    size_t tile_idx = ((size_t)e * num_nt + nt) * num_g + g;

    uint4 w0 = __ldg(&W_tc[(tile_idx * 2 + 0) * 128 + tid]);
    uint4 w1 = __ldg(&W_tc[(tile_idx * 2 + 1) * 128 + tid]);
    uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

    float ar = (SCALE_MODE != 0) ? __ldg(&alpha_row[(size_t)e * N + row]) : 1.0f;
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

    __nv_bfloat16 *dst = W_bf16_out + ((size_t)e * N + row) * K + (size_t)g * 128;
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

static inline void make_tmap_2d_u8_e8m(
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
        fprintf(stderr, "[SubFP4-E8MoE] cuTensorMapEncodeTiled failed: err=%d (W=%llu H=%llu box=%ux%u)\n",
                (int)r, (unsigned long long)width_bytes, (unsigned long long)height_rows, box_w, box_h);
    }
}

template <int N_T, bool IS_GS16>
static void launch_sm103_e8_1sm_moe(
    const uint4 *W_tc, const uint8_t *S128, const uint32_t *S16, const float *alpha_row,
    const uint8_t *X_fp4, const uint32_t *SFB_swiz_tile, int M_rows,
    const int32_t *te, const int32_t *trs, const int32_t *trc, const int32_t *nat,
    const int32_t *sids, const float *rw, __nv_bfloat16 *Y, float *skp, int *ctr,
    int N, int K, int sorted_out, int fuse_relu2, int num_ctas, int enable_sk, cudaStream_t st
) {
    constexpr int TMA_STAGES  = (N_T == 32 && IS_GS16) ? 2 : ((N_T == 32 || (N_T <= 16 && IS_GS16)) ? 3 : 4);
    constexpr int TMEM_STAGES = 2;
    constexpr int SFA_SUBS    = IS_GS16 ? 4 : 2;
    constexpr size_t S_RAW_B  = IS_GS16 ? 2048 : 256;
    constexpr size_t EPI_B    = (N_T == 64) ? (32 * 256 + 256) : 0;
    constexpr size_t SMEM     = TMA_STAGES * (N_T * 128 + 8192 + 2048 + S_RAW_B) + TMEM_STAGES * SFA_SUBS * 512 + EPI_B + 512;
    CUtensorMap tm;
    make_tmap_2d_u8_e8m(&tm, X_fp4, static_cast<uint64_t>(K >> 1), static_cast<uint64_t>(M_rows), 64, N_T, CU_TENSOR_MAP_SWIZZLE_64B);
    auto fn = e8_moe_streamk_1sm_ts_a4_kernel<N_T, IS_GS16>;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cfg = true;
    }
    fn<<<num_ctas, 192, SMEM, st>>>(
        W_tc, S128, S16, alpha_row, tm, SFB_swiz_tile,
        te, trs, trc, nat, sids, rw, Y, skp, ctr, N, K, sorted_out, fuse_relu2, enable_sk);
}

template <int N_T, bool IS_GS16>
static void launch_sm103_e8_2sm_moe(
    const uint4 *W_tc, const uint8_t *S128, const uint32_t *S16, const float *alpha_row,
    const uint8_t *X_fp4, const uint32_t *SFB_swiz_tile, int M_rows,
    const int32_t *te, const int32_t *trs, const int32_t *trc, const int32_t *nat,
    const int32_t *sids, const float *rw, __nv_bfloat16 *Y, float *skp, int *ctr,
    int N, int K, int num_clusters, int use_k96, int sorted_out, int fuse_relu2, int enable_sk, cudaStream_t st
) {
    constexpr int B_HALF     = N_T / 2;
    constexpr int SFB_BLKS   = (N_T == 256) ? 2 : 1;
    constexpr int SFA_SUBS   = IS_GS16 ? 4 : 2;
    constexpr int STAGES     = (N_T == 256) ? 4 : 5;
    constexpr int EPI_HALVES = (N_T >= 128) ? 2 : 1;
    constexpr int EPI_ROWS   = N_T / EPI_HALVES;
    constexpr size_t SMEM    = STAGES * (16384 + B_HALF * 128 + SFA_SUBS * 512 + SFB_BLKS * 2048) + EPI_ROWS * 256 + 1280;
    CUtensorMap tm;
    make_tmap_2d_u8_e8m(&tm, X_fp4, static_cast<uint64_t>(K >> 1), static_cast<uint64_t>(M_rows), 128, B_HALF, CU_TENSOR_MAP_SWIZZLE_128B);
    auto fn = e8_moe_streamk_2sm_ultra_kernel<N_T, IS_GS16>;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cfg = true;
    }
    fn<<<num_clusters * 2, 448, SMEM, st>>>(
        W_tc, S128, S16, alpha_row, tm, SFB_swiz_tile,
        te, trs, trc, nat, sids, rw, Y, skp, ctr, N, K, num_clusters, use_k96, sorted_out, fuse_relu2, enable_sk);
}

#endif // SUBFP4_ARCH_SM103

} // namespace e8moe

// =============================================================================
// C ABI Exports (`SubFP4 v0.4.0 Fused E8 MoE`)
// =============================================================================
extern "C" {

void e8_moe_build_grouped_tiles(
    const void *expert_offs, void *tile_expert, void *tile_row_start,
    void *tile_row_count, void *num_active_tiles, int E, int M_T, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    e8moe::build_grouped_tiles_from_offsets_kernel<<<1, 256, 0, st>>>(
        reinterpret_cast<const int32_t*>(expert_offs),
        reinterpret_cast<int32_t*>(tile_expert),
        reinterpret_cast<int32_t*>(tile_row_start),
        reinterpret_cast<int32_t*>(tile_row_count),
        reinterpret_cast<int32_t*>(num_active_tiles), E, M_T);
}

void e8_moe_prepare_f16(
    const void *src, const void *rht_signs, void *dst, int M, int K, int apply_rht, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t n_hw = (size_t)M * (K >> 7);
    int grid = static_cast<int>((n_hw + 15) / 16);
    if (apply_rht) {
        e8moe::e8_moe_prepare_f16_kernel<true><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(src), reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<__half*>(dst), M, K);
    } else {
        e8moe::e8_moe_prepare_f16_kernel<false><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(src), nullptr,
            reinterpret_cast<__half*>(dst), M, K);
    }
}

#ifdef SUBFP4_ARCH_SM120

void e8_pack_moe_sm120(
    const void *codes_row, const void *S128_f16_in, const void *S16_ue_in, const void *alpha_row,
    void *W_a4, void *S128_ue_out, void *S128_f16_out, void *S16_ue_out,
    int E, int N, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 64, K / 128, E);
    e8moe::pack_e8_moe_sm120_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(codes_row),
        reinterpret_cast<const __half*>(S128_f16_in),
        reinterpret_cast<const uint8_t*>(S16_ue_in),
        reinterpret_cast<const float*>(alpha_row),
        reinterpret_cast<uint4*>(W_a4),
        reinterpret_cast<uint16_t*>(S128_ue_out),
        reinterpret_cast<__half2*>(S128_f16_out),
        reinterpret_cast<uint2*>(S16_ue_out), E, N, K);
}

void e8_moe_quant_nvfp4_sm120(
    const void *X_bf16, const void *rht_signs, void *X_fp4, void *X_sf,
    int M, int K, int apply_rht, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t n_hw = (size_t)M * (K >> 7);
    int grid = static_cast<int>((n_hw + 15) / 16);
    if (apply_rht) {
        e8moe::e8_moe_quant_nvfp4_sm120_kernel<true><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<uint8_t*>(X_fp4), reinterpret_cast<uint8_t*>(X_sf), M, K);
    } else {
        e8moe::e8_moe_quant_nvfp4_sm120_kernel<false><<<grid, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), nullptr,
            reinterpret_cast<uint8_t*>(X_fp4), reinterpret_cast<uint8_t*>(X_sf), M, K);
    }
}

void e8_moe_gather_quant_nvfp4_sm120(
    const void *X_bf16, const void *rht_signs, const void *sorted_ids, const void *num_active_blocks,
    void *X_out_fp4, void *X_out_sf, int max_slots, int M_T, int top_k_div, int K, int apply_rht, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    if (apply_rht) {
        e8moe::e8_moe_gather_quant_nvfp4_sm120_kernel<true><<<max_slots, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), reinterpret_cast<const float*>(rht_signs),
            reinterpret_cast<const int32_t*>(sorted_ids), reinterpret_cast<const int32_t*>(num_active_blocks),
            reinterpret_cast<uint8_t*>(X_out_fp4), reinterpret_cast<uint8_t*>(X_out_sf), M_T, top_k_div, K);
    } else {
        e8moe::e8_moe_gather_quant_nvfp4_sm120_kernel<false><<<max_slots, 256, 0, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), nullptr,
            reinterpret_cast<const int32_t*>(sorted_ids), reinterpret_cast<const int32_t*>(num_active_blocks),
            reinterpret_cast<uint8_t*>(X_out_fp4), reinterpret_cast<uint8_t*>(X_out_sf), M_T, top_k_div, K);
    }
}

void e8_moe_sm120_gemv(
    const void *W_a4, const void *S128_f16, const void *S128_ue, const void *S16_ue,
    const void *alpha_row, const void *X_f16, const void *expert_ids, const void *rw,
    void *Y_bf16, int M, int top_k_div, int N, int K, int scale_mode, int fuse_relu2, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    bool use_kw4 = ((N / 64) * M < 170) && ((K / 128) >= 4);
    auto run = [&](auto sm_tag) {
        constexpr int SM = decltype(sm_tag)::value;
        if (use_kw4) {
            dim3 g16(N / 16, 1, M);
            e8moe::e8_moe_sm120_gemv_h2_kernel<SM, 4><<<g16, 128, 0, st>>>(
                reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const __half2*>(S128_f16),
                reinterpret_cast<const uint16_t*>(S128_ue), reinterpret_cast<const uint2*>(S16_ue),
                reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint4*>(X_f16),
                reinterpret_cast<const int32_t*>(expert_ids), reinterpret_cast<const float*>(rw),
                reinterpret_cast<__nv_bfloat16*>(Y_bf16), top_k_div, N, K, fuse_relu2);
        } else {
            dim3 g64(N / 64, 1, M);
            e8moe::e8_moe_sm120_gemv_h2_kernel<SM, 1><<<g64, 128, 0, st>>>(
                reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const __half2*>(S128_f16),
                reinterpret_cast<const uint16_t*>(S128_ue), reinterpret_cast<const uint2*>(S16_ue),
                reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint4*>(X_f16),
                reinterpret_cast<const int32_t*>(expert_ids), reinterpret_cast<const float*>(rw),
                reinterpret_cast<__nv_bfloat16*>(Y_bf16), top_k_div, N, K, fuse_relu2);
        }
    };
    if (scale_mode == 0)      run(std::integral_constant<int, 0>{});
    else if (scale_mode == 1) run(std::integral_constant<int, 1>{});
    else                      run(std::integral_constant<int, 2>{});
}

void e8_moe_streamk_sm120_a4(
    const void *W_a4, const void *S128_ue, const void *S16_ue, const void *alpha_row,
    const void *X_fp4, const void *X_sf,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int M_T, int is_gs16, int sorted_out, int fuse_relu2, int num_ctas, int enable_sk, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto dispatch = [&](auto n_tag, auto m_tag, auto wn_tag, auto wm_tag) {
        constexpr int NT = decltype(n_tag)::value, MT = decltype(m_tag)::value;
        constexpr int WN = decltype(wn_tag)::value, WM = decltype(wm_tag)::value;
        if (!is_gs16) {
            e8moe::e8_moe_streamk_sm120_a4_kernel<NT, MT, WN, WM, false><<<num_ctas, WN * WM * 32, 0, st>>>(
                reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const uint16_t*>(S128_ue), nullptr,
                reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint4*>(X_fp4),
                reinterpret_cast<const uint4*>(X_sf), reinterpret_cast<const int32_t*>(tile_expert),
                reinterpret_cast<const int32_t*>(tile_row_start), reinterpret_cast<const int32_t*>(tile_row_count),
                reinterpret_cast<const int32_t*>(num_active_tiles), reinterpret_cast<const int32_t*>(sorted_ids),
                reinterpret_cast<const float*>(rw), reinterpret_cast<__nv_bfloat16*>(Y_bf16),
                reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters),
                N, K, sorted_out, fuse_relu2, enable_sk);
        } else {
            e8moe::e8_moe_streamk_sm120_a4_kernel<NT, MT, WN, WM, true><<<num_ctas, WN * WM * 32, 0, st>>>(
                reinterpret_cast<const uint4*>(W_a4), nullptr, reinterpret_cast<const uint2*>(S16_ue),
                reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint4*>(X_fp4),
                reinterpret_cast<const uint4*>(X_sf), reinterpret_cast<const int32_t*>(tile_expert),
                reinterpret_cast<const int32_t*>(tile_row_start), reinterpret_cast<const int32_t*>(tile_row_count),
                reinterpret_cast<const int32_t*>(num_active_tiles), reinterpret_cast<const int32_t*>(sorted_ids),
                reinterpret_cast<const float*>(rw), reinterpret_cast<__nv_bfloat16*>(Y_bf16),
                reinterpret_cast<float*>(sk_partials), reinterpret_cast<int*>(tile_counters),
                N, K, sorted_out, fuse_relu2, enable_sk);
        }
    };
    if (M_T >= 64 && (N % 128 == 0))      dispatch(std::integral_constant<int,128>{}, std::integral_constant<int,64>{}, std::integral_constant<int,4>{}, std::integral_constant<int,2>{});
    else if (M_T == 32 && (N % 128 == 0)) dispatch(std::integral_constant<int,128>{}, std::integral_constant<int,32>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
    else if (M_T == 16)                   dispatch(std::integral_constant<int, 64>{}, std::integral_constant<int,16>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
    else                                  dispatch(std::integral_constant<int, 64>{}, std::integral_constant<int, 8>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
}

void e8_moe_dequant_sm120_to_bf16(
    const void *W_a4, const void *S128_f16, const void *S128_ue, const void *S16_ue,
    const void *alpha_row, void *W_bf16_out, int E, int N, int K, int scale_mode, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 64, K / 128, E);
    if (scale_mode == 0) {
        e8moe::e8_moe_dequant_sm120_to_bf16_kernel<0><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_a4), reinterpret_cast<const __half2*>(S128_f16),
            nullptr, nullptr, nullptr, reinterpret_cast<__nv_bfloat16*>(W_bf16_out), E, N, K);
    } else if (scale_mode == 1) {
        e8moe::e8_moe_dequant_sm120_to_bf16_kernel<1><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_a4), nullptr, reinterpret_cast<const uint16_t*>(S128_ue),
            nullptr, reinterpret_cast<const float*>(alpha_row), reinterpret_cast<__nv_bfloat16*>(W_bf16_out), E, N, K);
    } else {
        e8moe::e8_moe_dequant_sm120_to_bf16_kernel<2><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_a4), nullptr, nullptr, reinterpret_cast<const uint2*>(S16_ue),
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<__nv_bfloat16*>(W_bf16_out), E, N, K);
    }
}

#endif // SUBFP4_ARCH_SM120

#ifdef SUBFP4_ARCH_SM103

void e8_pack_moe_sm103(
    const void *codes_row, const void *S128_f16_in, const void *S16_ue_in, const void *alpha_row,
    void *W_tc, void *S128_ue_tc, void *S128_f16_tc, void *S16_ue_tc,
    int E, int N, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 128, K / 128, E);
    e8moe::pack_e8_moe_sm103_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(codes_row),
        reinterpret_cast<const __half*>(S128_f16_in),
        reinterpret_cast<const uint8_t*>(S16_ue_in),
        reinterpret_cast<const float*>(alpha_row),
        reinterpret_cast<uint4*>(W_tc),
        reinterpret_cast<uint8_t*>(S128_ue_tc),
        reinterpret_cast<__half*>(S128_f16_tc),
        reinterpret_cast<uint32_t*>(S16_ue_tc), E, N, K);
}

void e8_moe_sm103_gemv_e1(
    const void *W_tc, const void *S128_f16, const void *S128_ue, const void *S16_ue,
    const void *alpha_row, const void *X_f16, const void *expert_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int B, int top_k, int N, int K, int scale_mode, int fuse_relu2, int sk_override, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int num_nt = N / 128;
    int num_g  = K / 128;
    int target_ctas = (top_k <= 4) ? 1184 : 888;
    int sk = (sk_override > 0) ? sk_override : max(1, min(min(8, max(1, num_g / 4)), (target_ctas + B * num_nt - 1) / max(1, B * num_nt)));
    if (sk > num_g) sk = num_g;
    if (B * num_nt > 32768) sk = 1;
    dim3 grid(num_nt, sk, B);

    auto run_k_sm = [&](auto k_tag, auto sm_tag) {
        constexpr int TK = decltype(k_tag)::value;
        constexpr int SM = decltype(sm_tag)::value;
        e8moe::e8_moe_sm103_gemv_e1_kernel<TK, SM><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_tc), reinterpret_cast<const __half*>(S128_f16),
            reinterpret_cast<const uint8_t*>(S128_ue), reinterpret_cast<const uint32_t*>(S16_ue),
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint32_t*>(X_f16),
            reinterpret_cast<const int32_t*>(expert_ids), reinterpret_cast<const float*>(rw),
            reinterpret_cast<__nv_bfloat16*>(Y_bf16), reinterpret_cast<float*>(sk_partials),
            reinterpret_cast<int*>(tile_counters), B, N, K, fuse_relu2);
    };
    auto dispatch_sm = [&](auto k_tag) {
        if (scale_mode == 0)      run_k_sm(k_tag, std::integral_constant<int, 0>{});
        else if (scale_mode == 1) run_k_sm(k_tag, std::integral_constant<int, 1>{});
        else                      run_k_sm(k_tag, std::integral_constant<int, 2>{});
    };
    if (top_k == 8)      dispatch_sm(std::integral_constant<int, 8>{});
    else if (top_k == 4) dispatch_sm(std::integral_constant<int, 4>{});
    else if (top_k == 2) dispatch_sm(std::integral_constant<int, 2>{});
    else                 dispatch_sm(std::integral_constant<int, 1>{});
}

void e8_moe_sm103_gemv_e2(
    const void *W_tc, const void *S128_f16, const void *S128_ue, const void *S16_ue,
    const void *alpha_row, const void *X_f16, const void *expert_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int M, int top_k_div, int N, int K, int scale_mode, int fuse_relu2, int sk_override, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int num_nt = N / 128;
    int num_g  = K / 128;
    int sk = (sk_override > 0) ? sk_override : max(1, min(min(8, max(1, num_g / 4)), (1184 + M * num_nt - 1) / max(1, M * num_nt)));
    if (sk > num_g) sk = num_g;
    if (M * num_nt > 32768) sk = 1;
    dim3 grid(num_nt, sk, M);

    auto run_sm = [&](auto sm_tag) {
        constexpr int SM = decltype(sm_tag)::value;
        e8moe::e8_moe_sm103_gemv_e2_kernel<SM><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_tc), reinterpret_cast<const __half*>(S128_f16),
            reinterpret_cast<const uint8_t*>(S128_ue), reinterpret_cast<const uint32_t*>(S16_ue),
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint32_t*>(X_f16),
            reinterpret_cast<const int32_t*>(expert_ids), reinterpret_cast<const float*>(rw),
            reinterpret_cast<__nv_bfloat16*>(Y_bf16), reinterpret_cast<float*>(sk_partials),
            reinterpret_cast<int*>(tile_counters), M, top_k_div, N, K, fuse_relu2);
    };
    if (scale_mode == 0)      run_sm(std::integral_constant<int, 0>{});
    else if (scale_mode == 1) run_sm(std::integral_constant<int, 1>{});
    else                      run_sm(std::integral_constant<int, 2>{});
}

void e8_moe_quant_nvfp4_grouped_swiz_sm103(
    const void *X_bf16, const void *rht_signs, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids,
    void *X_fp4, void *SFB_swiz_tile,
    int max_tiles, int N_T, int is_gather, int apply_rht, int top_k_div, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto dispatch_q = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int SFB_BLKS = (NT == 256) ? 2 : 1;
        dim3 grid(max_tiles, K / 256, SFB_BLKS);
        if (is_gather) {
            if (apply_rht) {
                e8moe::e8_moe_quant_nvfp4_grouped_swiz_sm103_kernel<NT, true, true><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X_bf16), reinterpret_cast<const float*>(rht_signs),
                    reinterpret_cast<const int32_t*>(tile_row_start), reinterpret_cast<const int32_t*>(tile_row_count),
                    reinterpret_cast<const int32_t*>(num_active_tiles), reinterpret_cast<const int32_t*>(sorted_ids),
                    reinterpret_cast<uint8_t*>(X_fp4), reinterpret_cast<uint32_t*>(SFB_swiz_tile), top_k_div, K);
            } else {
                e8moe::e8_moe_quant_nvfp4_grouped_swiz_sm103_kernel<NT, true, false><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X_bf16), nullptr,
                    reinterpret_cast<const int32_t*>(tile_row_start), reinterpret_cast<const int32_t*>(tile_row_count),
                    reinterpret_cast<const int32_t*>(num_active_tiles), reinterpret_cast<const int32_t*>(sorted_ids),
                    reinterpret_cast<uint8_t*>(X_fp4), reinterpret_cast<uint32_t*>(SFB_swiz_tile), top_k_div, K);
            }
        } else {
            if (apply_rht) {
                e8moe::e8_moe_quant_nvfp4_grouped_swiz_sm103_kernel<NT, false, true><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X_bf16), reinterpret_cast<const float*>(rht_signs),
                    reinterpret_cast<const int32_t*>(tile_row_start), reinterpret_cast<const int32_t*>(tile_row_count),
                    reinterpret_cast<const int32_t*>(num_active_tiles), reinterpret_cast<const int32_t*>(sorted_ids),
                    reinterpret_cast<uint8_t*>(X_fp4), reinterpret_cast<uint32_t*>(SFB_swiz_tile), top_k_div, K);
            } else {
                e8moe::e8_moe_quant_nvfp4_grouped_swiz_sm103_kernel<NT, false, false><<<grid, 128, 0, st>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X_bf16), nullptr,
                    reinterpret_cast<const int32_t*>(tile_row_start), reinterpret_cast<const int32_t*>(tile_row_count),
                    reinterpret_cast<const int32_t*>(num_active_tiles), reinterpret_cast<const int32_t*>(sorted_ids),
                    reinterpret_cast<uint8_t*>(X_fp4), reinterpret_cast<uint32_t*>(SFB_swiz_tile), top_k_div, K);
            }
        }
    };
    if (N_T == 256)      dispatch_q(std::integral_constant<int, 256>{});
    else if (N_T == 128) dispatch_q(std::integral_constant<int, 128>{});
    else if (N_T == 64)  dispatch_q(std::integral_constant<int,  64>{});
    else if (N_T == 32)  dispatch_q(std::integral_constant<int,  32>{});
    else if (N_T == 16)  dispatch_q(std::integral_constant<int,  16>{});
    else                 dispatch_q(std::integral_constant<int,   8>{});
}

void e8_moe_streamk_1sm_a4_sm103(
    const void *W_tc, const void *S128, const void *S16, const void *alpha_row,
    const void *X_fp4, const void *SFB_swiz_tile, int M_rows,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int N_T, int is_gs16, int sorted_out, int fuse_relu2, int num_ctas, int enable_sk, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto run_1sm = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        if (!is_gs16) {
            e8moe::launch_sm103_e8_1sm_moe<NT, false>(
                reinterpret_cast<const uint4*>(W_tc), reinterpret_cast<const uint8_t*>(S128), nullptr,
                reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint8_t*>(X_fp4),
                reinterpret_cast<const uint32_t*>(SFB_swiz_tile), M_rows,
                reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_row_start),
                reinterpret_cast<const int32_t*>(tile_row_count), reinterpret_cast<const int32_t*>(num_active_tiles),
                reinterpret_cast<const int32_t*>(sorted_ids), reinterpret_cast<const float*>(rw),
                reinterpret_cast<__nv_bfloat16*>(Y_bf16), reinterpret_cast<float*>(sk_partials),
                reinterpret_cast<int*>(tile_counters), N, K, sorted_out, fuse_relu2, num_ctas, enable_sk, st);
        } else {
            e8moe::launch_sm103_e8_1sm_moe<NT, true>(
                reinterpret_cast<const uint4*>(W_tc), nullptr, reinterpret_cast<const uint32_t*>(S16),
                reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint8_t*>(X_fp4),
                reinterpret_cast<const uint32_t*>(SFB_swiz_tile), M_rows,
                reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_row_start),
                reinterpret_cast<const int32_t*>(tile_row_count), reinterpret_cast<const int32_t*>(num_active_tiles),
                reinterpret_cast<const int32_t*>(sorted_ids), reinterpret_cast<const float*>(rw),
                reinterpret_cast<__nv_bfloat16*>(Y_bf16), reinterpret_cast<float*>(sk_partials),
                reinterpret_cast<int*>(tile_counters), N, K, sorted_out, fuse_relu2, num_ctas, enable_sk, st);
        }
    };
    if (N_T == 64)      run_1sm(std::integral_constant<int, 64>{});
    else if (N_T == 32) run_1sm(std::integral_constant<int, 32>{});
    else if (N_T == 16) run_1sm(std::integral_constant<int, 16>{});
    else                run_1sm(std::integral_constant<int,  8>{});
}

void e8_moe_streamk_2sm_ultra_sm103(
    const void *W_tc, const void *S128, const void *S16, const void *alpha_row,
    const void *X_fp4, const void *SFB_swiz_tile, int M_rows,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int N_T, int is_gs16, int use_k96, int sorted_out, int fuse_relu2, int num_clusters, int enable_sk, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto run_2sm = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        if (!is_gs16) {
            e8moe::launch_sm103_e8_2sm_moe<NT, false>(
                reinterpret_cast<const uint4*>(W_tc), reinterpret_cast<const uint8_t*>(S128), nullptr,
                reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint8_t*>(X_fp4),
                reinterpret_cast<const uint32_t*>(SFB_swiz_tile), M_rows,
                reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_row_start),
                reinterpret_cast<const int32_t*>(tile_row_count), reinterpret_cast<const int32_t*>(num_active_tiles),
                reinterpret_cast<const int32_t*>(sorted_ids), reinterpret_cast<const float*>(rw),
                reinterpret_cast<__nv_bfloat16*>(Y_bf16), reinterpret_cast<float*>(sk_partials),
                reinterpret_cast<int*>(tile_counters), N, K, num_clusters, use_k96, sorted_out, fuse_relu2, enable_sk, st);
        } else {
            e8moe::launch_sm103_e8_2sm_moe<NT, true>(
                reinterpret_cast<const uint4*>(W_tc), nullptr, reinterpret_cast<const uint32_t*>(S16),
                reinterpret_cast<const float*>(alpha_row), reinterpret_cast<const uint8_t*>(X_fp4),
                reinterpret_cast<const uint32_t*>(SFB_swiz_tile), M_rows,
                reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_row_start),
                reinterpret_cast<const int32_t*>(tile_row_count), reinterpret_cast<const int32_t*>(num_active_tiles),
                reinterpret_cast<const int32_t*>(sorted_ids), reinterpret_cast<const float*>(rw),
                reinterpret_cast<__nv_bfloat16*>(Y_bf16), reinterpret_cast<float*>(sk_partials),
                reinterpret_cast<int*>(tile_counters), N, K, num_clusters, use_k96, sorted_out, fuse_relu2, enable_sk, st);
        }
    };
    if (N_T == 256)      run_2sm(std::integral_constant<int, 256>{});
    else if (N_T == 128) run_2sm(std::integral_constant<int, 128>{});
    else                 run_2sm(std::integral_constant<int,  64>{});
}

void e8_moe_dequant_sm103_to_bf16(
    const void *W_tc, const void *S128_f16, const void *S128_ue, const void *S16_ue,
    const void *alpha_row, void *W_bf16_out, int E, int N, int K, int scale_mode, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 128, K / 128, E);
    if (scale_mode == 0) {
        e8moe::e8_moe_dequant_sm103_to_bf16_kernel<0><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_tc), reinterpret_cast<const __half*>(S128_f16),
            nullptr, nullptr, nullptr, reinterpret_cast<__nv_bfloat16*>(W_bf16_out), E, N, K);
    } else if (scale_mode == 1) {
        e8moe::e8_moe_dequant_sm103_to_bf16_kernel<1><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_tc), nullptr, reinterpret_cast<const uint8_t*>(S128_ue),
            nullptr, reinterpret_cast<const float*>(alpha_row), reinterpret_cast<__nv_bfloat16*>(W_bf16_out), E, N, K);
    } else {
        e8moe::e8_moe_dequant_sm103_to_bf16_kernel<2><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(W_tc), nullptr, nullptr, reinterpret_cast<const uint32_t*>(S16_ue),
            reinterpret_cast<const float*>(alpha_row), reinterpret_cast<__nv_bfloat16*>(W_bf16_out), E, N, K);
    }
}

#endif // SUBFP4_ARCH_SM103

} // extern "C"
