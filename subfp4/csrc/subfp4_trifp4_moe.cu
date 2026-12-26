/*
 * SubFP4 v0.3.1 (`subfp4_trifp4_moe.cu`):
 * Single-Launch Fused `TriFP4` (`1.58-Bit` Ternary `{-1, 0, +1}`, `GS=128`, `2.0625`/`2.125 bpw`) MoE Engine
 * ===========================================================================================================
 * Targets BOTH:
 *   1. Consumer Blackwell (`sm_120a`, RTX 5090 — 170 SMs, GDDR7):
 *      - `pack_trifp4_moe_sm120_kernel`: packs `[E, N, K]` into Z3 T1 (`A4`, `2.0625 bpw`) & Z3 T5 (`A8`, `2.125 bpw`).
 *      - Direct-indexed interactive `B = 1..8` `TriFP4` MoE GEMV (ZERO `moe_align`, ZERO host syncs!):
 *          * `trifp4_moe_sm120_gemv16_dp4a` / `gemv64_dp4a` (branchless signed ternary `DP4A` on `W_a8`, `0` `X_sum`!)
 *          * `trifp4_moe_sm120_grouped_gemv64_dp4a<B_T>` (`B_T = 2, 4` weight sharing across same-expert tokens!)
 *          * `trifp4_moe_sm120_gemv_a4_h2` (direct BF16 -> `half2` on `W_a4`, ZERO activation quant error!)
 *      - High-batch (`B = 8..2048`) Persistent Stream-K `GROUPED_CONTIGUOUS` & Dynamic Tensor Core MoE:
 *          * `TriFP4-A4` (`m16n8k64.kind::mxf4nvf4`, `K_STAGE=256`, `cp.async`, `ldmatrix.x4`, `STG.128`, `0` spills!)
 *          * `TriFP4-A8` (`m16n8k32.kind::f8f6f4` `E2M3`, `K_STAGE=128`, `cp.async`, `ldmatrix.x4`, `STG.128`, `0` spills!)
 *
 *   2. Datacenter Blackwell (`sm_103a`, B300 — 148 SMs / 74 2SM clusters, 8 TB/s HBM3e):
 *      - `pack_trifp4_moe_tcgen05_kernel`: single unified `[E, N/128, K/128, 2, 128]` `uint4` weight tensor serving
 *        ALL 4 kernels (ZERO weight duplication!): `Shared-LUT8`, `DP4A`, `1SM/2SM A4 tcgen05`, & `1SM/2SM Lossless BF16`!
 *      - Direct-indexed interactive `B = 1..4` `TriFP4` MoE GEMV (ZERO `moe_align`, ZERO `moe_gather`!):
 *          * `trifp4_moe_sm103_lut8_e1<TOP_K>` (`TOP_K = 1, 2, 4, 8` — builds `32 KB` LUT ONCE across all `top_k` experts,
 *            ZERO activation quantizer, `cos_sim = 1.000000`, `0` spills!)
 *          * `trifp4_moe_sm103_lut8_e2<R_TILES>` (`R_TILES = 2`, fused `routing_weights`, `cos_sim = 1.000000`!)
 *          * `trifp4_moe_sm103_dp4a_gemv` (general `top_k` fallback via permuted INT8 ternary `__dp4a`)
 *      - High-batch (`B = 8..2048`) Persistent Stream-K `GROUPED_CONTIGUOUS` & Dynamic `tcgen05` MoE:
 *          * `1SM` `TS`-mode `tcgen05` `TriFP4-A4` (`N_T = 8, 16, 32, 64`, `4` CTAs/SM = `592` CTAs for `N_T <= 32`!,
 *            cross-tile TMA weight prefetch, `2`-instruction Z3 T1 unpack directly into TMEM, `cute::elect_one_sync()`!)
 *          * `2SM` `SM103_MXF4_ULTRA` (`K = 96`, `N_T = 64, 128, 256`, `320` threads, pure SMEM->SMEM unpack, `0` spills!)
 *          * `1SM` & `2SM` Lossless `W2A16` (`BF16` `TS`-mode `tcgen05.mma.kind::f16`, ZERO activation quantizer,
 *            `cos_sim >= 0.99998`, `0.0` exact-int error!)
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

#ifdef SUBFP4_ARCH_SM103
#include <cute/arch/mma_sm100_umma.hpp>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cute/arch/util.hpp>
using namespace cute;
#endif

namespace sf4tri {

// =============================================================================
// PART 0: Shared GPU Grouped Tile Builder & Single-Loop Hybrid Stream-K Iterator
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

// =============================================================================
// PART 1: Consumer Blackwell (`sm_120a`, RTX 5090) `TriFP4` MoE Engine
// =============================================================================
#ifdef SUBFP4_ARCH_SM120

__device__ __forceinline__ uint32_t lop3_xor_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0x78;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) { __half2 h; memcpy(&h, &u, 4); return h; }
__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) { uint32_t u; memcpy(&u, &h, 4); return u; }
__device__ __forceinline__ __nv_bfloat162 u32_to_bf162(uint32_t u) { __nv_bfloat162 b; memcpy(&b, &u, 4); return b; }

__device__ __forceinline__ void bf16x8_to_h2_a4(
    uint4 raw, uint32_t &p37, uint32_t &p26, uint32_t &p15, uint32_t &p04
) {
    float2 f01 = __bfloat1622float2(u32_to_bf162(raw.x));
    float2 f23 = __bfloat1622float2(u32_to_bf162(raw.y));
    float2 f45 = __bfloat1622float2(u32_to_bf162(raw.z));
    float2 f67 = __bfloat1622float2(u32_to_bf162(raw.w));
    p04 = h2_to_u32(__floats2half2_rn(f01.x, f45.x));
    p15 = h2_to_u32(__floats2half2_rn(f01.y, f45.y));
    p26 = h2_to_u32(__floats2half2_rn(f23.x, f67.x));
    p37 = h2_to_u32(__floats2half2_rn(f23.y, f67.y));
}

__device__ __forceinline__ __half2 trifp4_h2_term(uint32_t x_h2, uint32_t w_neg) {
    uint32_t signed_x = lop3_xor_and(x_h2, w_neg, 0x80008000u);
    uint32_t b = (w_neg >> 13) & 0x00010001u;
    uint32_t nz_mask = b * 0xFFFFu;
    return u32_to_h2(signed_x & nz_mask);
}

__device__ __forceinline__ void trifp4_a4_word_h2(
    uint32_t w, const uint32_t xa[4], const uint32_t xb[4], __half2 &acc
) {
    acc = __hadd2(acc, trifp4_h2_term(xa[0], w));
    acc = __hadd2(acc, trifp4_h2_term(xb[0], w << 1));
    acc = __hadd2(acc, trifp4_h2_term(xa[1], w << 4));
    acc = __hadd2(acc, trifp4_h2_term(xb[1], w << 5));
    acc = __hadd2(acc, trifp4_h2_term(xa[2], w << 8));
    acc = __hadd2(acc, trifp4_h2_term(xb[2], w << 9));
    acc = __hadd2(acc, trifp4_h2_term(xa[3], w << 12));
    acc = __hadd2(acc, trifp4_h2_term(xb[3], w << 13));
}

__device__ __forceinline__ void trifp4_a8_word_dp4a(
    uint32_t w, int32_t x0, int32_t x1, int32_t &acc_lo, int32_t &acc_hi
) {
    uint32_t nz0_lo = (w >> 5) & 0x01010101u;
    uint32_t ng0_lo = (w >> 7) & 0x01010101u;
    uint32_t nz0_hi = (w >> 4) & 0x01010101u;
    uint32_t ng0_hi = (w >> 6) & 0x01010101u;
    uint32_t nz1_lo = (w >> 1) & 0x01010101u;
    uint32_t ng1_lo = (w >> 3) & 0x01010101u;
    uint32_t nz1_hi =  w       & 0x01010101u;
    uint32_t ng1_hi = (w >> 2) & 0x01010101u;
    acc_lo = __dp4a(static_cast<int>(nz0_lo ^ (ng0_lo * 0xFEu)), x0, acc_lo);
    acc_hi = __dp4a(static_cast<int>(nz0_hi ^ (ng0_hi * 0xFEu)), x0, acc_hi);
    acc_lo = __dp4a(static_cast<int>(nz1_lo ^ (ng1_lo * 0xFEu)), x1, acc_lo);
    acc_hi = __dp4a(static_cast<int>(nz1_hi ^ (ng1_hi * 0xFEu)), x1, acc_hi);
}

__device__ __forceinline__ void mma_sm120_nvfp4_m16n8k64_tri(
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

__device__ __forceinline__ void mma_sm120_f8f6f4_m16n8k32_tri(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e2m1.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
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

// 1A. Contiguous `TriFP4` MoE Packer (`sm_120a`: Z3 T1 `W_a4` + Z3 T5 `W_a8` in 1 launch!)
__global__ void pack_trifp4_moe_sm120_kernel(
    const int8_t * __restrict__ codes,       // [E, N, K] in {-1, 0, +1}
    const __half * __restrict__ scales_f16,  // [E, N, K/128]
    const float * __restrict__ alpha_row,    // [E, N]
    uint4 * __restrict__ W_a4,               // [E, N/64, K/128, 4, 32]
    uint16_t * __restrict__ S_a4,            // [E, N/64, K/128, 4, 8]
    uint4 * __restrict__ W_a8,               // [E, N/64, K/128, 4, 32]
    __half2 * __restrict__ S_a8,             // [E, N/64, K/128, 4, 8]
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

    const int8_t *codes_e  = codes      + (size_t)e * N * K;
    const __half *scales_e = scales_f16 + (size_t)e * N * num_g;
    const float  *alpha_e  = alpha_row  + (size_t)e * N;

    const int8_t *p_lo = codes_e + (size_t)row_lo * K + (size_t)gk * 128;
    const int8_t *p_hi = codes_e + (size_t)row_hi * K + (size_t)gk * 128;
    size_t tile_idx = ((size_t)e * num_nt + nt) * num_g + gk;

    if (W_a4) {
        auto pack16_interleaved = [](const int8_t *pe, const int8_t *po) -> uint32_t {
            uint32_t W = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int8_t ev = pe[i], od = po[i];
                if (ev != 0) W |= (1u << (4 * i + 1));
                if (ev <  0) W |= (1u << (4 * i + 3));
                if (od != 0) W |= (1u << (4 * i + 0));
                if (od <  0) W |= (1u << (4 * i + 2));
            }
            return W;
        };
        uint32_t w0 = pack16_interleaved(p_lo + tg * 8,      p_lo + 32 + tg * 8);
        uint32_t w1 = pack16_interleaved(p_hi + tg * 8,      p_hi + 32 + tg * 8);
        uint32_t w2 = pack16_interleaved(p_lo + 64 + tg * 8, p_lo + 96 + tg * 8);
        uint32_t w3 = pack16_interleaved(p_hi + 64 + tg * 8, p_hi + 96 + tg * 8);
        W_a4[(tile_idx * 4 + wid) * 32 + lane] = make_uint4(w0, w1, w2, w3);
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
        __half sf_lo = scales_e[(size_t)row_lo * num_g + gk];
        __half sf_hi = scales_e[(size_t)row_hi * num_g + gk];
        if (S_a8) S_a8[(tile_idx * 4 + wid) * 8 + g] = __halves2half2(sf_lo, sf_hi);
        if (S_a4) {
            float ar_lo = alpha_e[row_lo];
            float ar_hi = alpha_e[row_hi];
            float r_lo = fminf(fmaxf((ar_lo > 1e-12f) ? (__half2float(sf_lo) / ar_lo) : 0.0f, 0.0f), 448.0f);
            float r_hi = fminf(fmaxf((ar_hi > 1e-12f) ? (__half2float(sf_hi) / ar_hi) : 0.0f, 0.0f), 448.0f);
            uint8_t q_lo = static_cast<uint8_t>(__nv_cvt_float_to_fp8(r_lo, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
            uint8_t q_hi = static_cast<uint8_t>(__nv_cvt_float_to_fp8(r_hi, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
            S_a4[(tile_idx * 4 + wid) * 8 + g] = static_cast<uint16_t>(q_lo) | (static_cast<uint16_t>(q_hi) << 8);
        }
    }
}

// 1B. Vectorized Activation Quantizers (`sm_120a`: NVFP4, FP8-GS128, INT8-GS128)
__global__ void quant_bf16_to_nvfp4_sm120_kernel(
    const __nv_bfloat16 * __restrict__ X, uint8_t * __restrict__ X_fp4, uint8_t * __restrict__ X_sf, int M, int K
) {
    int num_k16 = K >> 4;
    size_t blk  = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= (size_t)M * num_k16) return;
    int row = static_cast<int>(blk / num_k16);
    int k16 = static_cast<int>(blk % num_k16);

    const uint4 *src4 = reinterpret_cast<const uint4*>(X + (size_t)row * K + (size_t)k16 * 16);
    uint4 r0 = __ldg(&src4[0]), r1 = __ldg(&src4[1]);
    float2 a0 = __bfloat1622float2(u32_to_bf162(r0.x)), a1 = __bfloat1622float2(u32_to_bf162(r0.y));
    float2 a2 = __bfloat1622float2(u32_to_bf162(r0.z)), a3 = __bfloat1622float2(u32_to_bf162(r0.w));
    float2 b0 = __bfloat1622float2(u32_to_bf162(r1.x)), b1 = __bfloat1622float2(u32_to_bf162(r1.y));
    float2 b2 = __bfloat1622float2(u32_to_bf162(r1.z)), b3 = __bfloat1622float2(u32_to_bf162(r1.w));

    float ma = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                     fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
    float mb = fmaxf(fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b1.x), fabsf(b1.y))),
                     fmaxf(fmaxf(fabsf(b2.x), fabsf(b2.y)), fmaxf(fabsf(b3.x), fabsf(b3.y))));
    float m = fmaxf(ma, mb);

    float sf_raw = fminf(fmaxf(m * (1.0f / 6.0f), 1e-6f), 448.0f);
    uint8_t sf_byte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_raw, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
    float sf_val = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(sf_byte, __NV_E4M3)), 1e-6f);
    float inv = 1.0f / sf_val;

    auto cvt2 = [&](float2 f) -> uint32_t {
        return static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
            make_float2(fminf(fmaxf(f.x * inv, -6.0f), 6.0f), fminf(fmaxf(f.y * inv, -6.0f), 6.0f)),
            __NV_E2M1, cudaRoundNearest)));
    };
    uint32_t lo = cvt2(a0) | (cvt2(a1) << 8) | (cvt2(a2) << 16) | (cvt2(a3) << 24);
    uint32_t hi = cvt2(b0) | (cvt2(b1) << 8) | (cvt2(b2) << 16) | (cvt2(b3) << 24);
    reinterpret_cast<uint2*>(X_fp4)[(size_t)row * (K >> 4) + k16] = make_uint2(lo, hi);

    uint32_t s0 = static_cast<uint32_t>(sf_byte);
    uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1, 4);
    uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 2, 4);
    uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 3, 4);
    if ((threadIdx.x & 3) == 0) {
        reinterpret_cast<uint32_t*>(X_sf)[(size_t)row * (K >> 6) + (k16 >> 2)] =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

__global__ void moe_gather_quant_nvfp4_sm120_kernel(
    const __nv_bfloat16 * __restrict__ X_bf16,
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
    int num_k16 = K >> 4;
    uint8_t *dst_x = X_out_fp4 + (size_t)slot * (K >> 1);
    uint8_t *dst_s = X_out_sf  + (size_t)slot * num_k16;
    if (pid < 0) {
        uint4 *d4 = reinterpret_cast<uint4*>(dst_x);
        for (int i = tid; i < (K >> 5); i += blockDim.x) d4[i] = make_uint4(0, 0, 0, 0);
        uint32_t *ds4 = reinterpret_cast<uint32_t*>(dst_s);
        for (int i = tid; i < (K >> 6); i += blockDim.x) ds4[i] = 0u;
        return;
    }
    int in_row = (top_k_div > 1) ? (pid / top_k_div) : pid;
    const __nv_bfloat16 *src = X_bf16 + (size_t)in_row * K;
    int half = tid & 1;
    for (int k16 = (tid >> 1); k16 < num_k16; k16 += (blockDim.x >> 1)) {
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + k16 * 16 + half * 8));
        float2 f01 = __bfloat1622float2(u32_to_bf162(raw.x));
        float2 f23 = __bfloat1622float2(u32_to_bf162(raw.y));
        float2 f45 = __bfloat1622float2(u32_to_bf162(raw.z));
        float2 f67 = __bfloat1622float2(u32_to_bf162(raw.w));
        float m = fmaxf(
            fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))),
            fmaxf(fmaxf(fabsf(f45.x), fabsf(f45.y)), fmaxf(fabsf(f67.x), fabsf(f67.y))));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1, 2));
        float sf_raw = fminf(fmaxf(m * (1.0f / 6.0f), 1e-6f), 448.0f);
        uint8_t sf_byte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_raw, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
        float sf_val = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(sf_byte, __NV_E4M3)), 1e-6f);
        float inv = 1.0f / sf_val;
        auto c2 = [&](float2 f) -> uint32_t {
            return static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
                make_float2(fminf(fmaxf(f.x * inv, -6.0f), 6.0f), fminf(fmaxf(f.y * inv, -6.0f), 6.0f)),
                __NV_E2M1, cudaRoundNearest)));
        };
        reinterpret_cast<uint32_t*>(dst_x)[k16 * 2 + half] =
            c2(f01) | (c2(f23) << 8) | (c2(f45) << 16) | (c2(f67) << 24);
        if (half == 0) dst_s[k16] = sf_byte;
    }
}

__global__ void quant_bf16_to_fp8_gs128_sm120_kernel(
    const __nv_bfloat16 * __restrict__ X, uint8_t * __restrict__ X_fp8, float * __restrict__ X_sc, int M, int K
) {
    int num_g = K >> 7;
    int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gid >= M * num_g) return;
    int row = gid / num_g;
    int gk  = gid % num_g;

    uint2 raw = __ldg(reinterpret_cast<const uint2*>(X + (size_t)row * K + (size_t)gk * 128 + lane * 4));
    float2 f01 = __bfloat1622float2(u32_to_bf162(raw.x));
    float2 f23 = __bfloat1622float2(u32_to_bf162(raw.y));
    float m = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    float sc = fmaxf(m * (1.0f / 448.0f), 1e-7f);
    float inv = 1.0f / sc;
    uint32_t q0 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(f01.x * inv, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
    uint32_t q1 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(f01.y * inv, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
    uint32_t q2 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(f23.x * inv, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
    uint32_t q3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(f23.y * inv, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
    reinterpret_cast<uint32_t*>(X_fp8 + (size_t)row * K + (size_t)gk * 128)[lane] =
        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (lane == 0) X_sc[(size_t)row * num_g + gk] = sc;
}

__global__ void moe_gather_quant_fp8_sm120_kernel(
    const __nv_bfloat16 * __restrict__ X_bf16,
    const int32_t * __restrict__ sorted_ids,
    const int32_t * __restrict__ num_active_blocks,
    uint8_t * __restrict__ X_out_fp8,
    float * __restrict__ X_out_sc,
    int M_T, int top_k_div, int K
) {
    int slot = blockIdx.x;
    if (slot >= num_active_blocks[0] * M_T) return;
    int pid = sorted_ids[slot];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int num_g = K >> 7;
    uint8_t *dst_x = X_out_fp8 + (size_t)slot * K;
    float   *dst_s = X_out_sc  + (size_t)slot * num_g;
    if (pid < 0) {
        uint4 *d4 = reinterpret_cast<uint4*>(dst_x);
        for (int i = tid; i < (K >> 4); i += blockDim.x) d4[i] = make_uint4(0, 0, 0, 0);
        for (int i = tid; i < num_g; i += blockDim.x) dst_s[i] = 0.0f;
        return;
    }
    int in_row = (top_k_div > 1) ? (pid / top_k_div) : pid;
    const __nv_bfloat16 *src = X_bf16 + (size_t)in_row * K;
    int nwarps = blockDim.x >> 5;
    for (int gk = wid; gk < num_g; gk += nwarps) {
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(src + (size_t)gk * 128 + lane * 4));
        float2 f01 = __bfloat1622float2(u32_to_bf162(raw.x));
        float2 f23 = __bfloat1622float2(u32_to_bf162(raw.y));
        float m = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        float sc = fmaxf(m * (1.0f / 448.0f), 1e-7f);
        float inv = 1.0f / sc;
        uint32_t q0 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(f01.x * inv, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        uint32_t q1 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(f01.y * inv, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        uint32_t q2 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(f23.x * inv, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        uint32_t q3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(f23.y * inv, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
        reinterpret_cast<uint32_t*>(dst_x + (size_t)gk * 128)[lane] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (lane == 0) dst_s[gk] = sc;
    }
}

__global__ void quant_bf16_to_i8_gs128_tri_sm120_kernel(
    const __nv_bfloat16 * __restrict__ X, int8_t * __restrict__ X_i8, float * __restrict__ X_sc, int B, int K
) {
    int num_g = K >> 7;
    int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gid >= B * num_g) return;
    int row = gid / num_g;
    int gk  = gid % num_g;

    uint2 raw = __ldg(reinterpret_cast<const uint2*>(X + (size_t)row * K + (size_t)gk * 128 + lane * 4));
    float2 f01 = __bfloat1622float2(u32_to_bf162(raw.x));
    float2 f23 = __bfloat1622float2(u32_to_bf162(raw.y));
    float m = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    float sc = fmaxf(m * (1.0f / 127.0f), 1e-7f);
    float inv = 1.0f / sc;
    uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(rintf(fminf(fmaxf(f01.x * inv, -127.0f), 127.0f))));
    uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(rintf(fminf(fmaxf(f01.y * inv, -127.0f), 127.0f))));
    uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(rintf(fminf(fmaxf(f23.x * inv, -127.0f), 127.0f))));
    uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(rintf(fminf(fmaxf(f23.y * inv, -127.0f), 127.0f))));
    reinterpret_cast<uint32_t*>(X_i8 + (size_t)row * K + (size_t)gk * 128)[lane] =
        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (lane == 0) X_sc[(size_t)row * num_g + gk] = sc;
}

// 1C. Direct-Indexed `sm_120a` Interactive `TriFP4` MoE GEMV (`B = 1..4`, ZERO `moe_align`, ZERO `X_sum`!)
template <int KW, bool FUSE_RELU2>
__global__ void __launch_bounds__(KW * 32, (KW >= 8 ? 4 : 8))
trifp4_moe_sm120_gemv16_dp4a_kernel(
    const uint4 * __restrict__ W_a8,         // [E, N/64, num_g, 4, 32]
    const __half2 * __restrict__ S_a8,       // [E, N/64, num_g, 4, 8]
    const int32_t * __restrict__ X_i8_u32,   // [B_in, K/4]
    const float * __restrict__ X_sc,         // [B_in, K/128]
    const int32_t * __restrict__ expert_ids, // [M]
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y,          // [M, N]
    int top_k_div, int N, int K
) {
    __shared__ float sm_red[KW][17];
    int strip = blockIdx.x;
    int m     = blockIdx.z;
    int nt    = strip >> 2;
    int wid   = strip & 3;
    int tid   = threadIdx.x;
    int kw    = tid >> 5;
    int lane  = tid & 31;
    int g     = lane >> 2;
    int tg    = lane & 3;

    int num_nt = N >> 6;
    int num_g  = K >> 7;
    int k4     = K >> 2;
    int expert_id = __ldg(&expert_ids[m]);
    int in_row    = (top_k_div > 1) ? (m / top_k_div) : m;

    size_t exp_nt_g = ((size_t)expert_id * num_nt + nt) * num_g;
    const uint4   *W_base  = W_a8     + exp_nt_g * 128 + wid * 32 + lane;
    const __half2 *S_base  = S_a8     + exp_nt_g * 32  + wid * 8  + g;
    const int32_t *X_base  = X_i8_u32 + (size_t)in_row * k4;
    const float   *Xs_base = X_sc     + (size_t)in_row * num_g;

    float tot_lo = 0.0f, tot_hi = 0.0f;
    if (kw < num_g) {
        uint4   w_cur = __ldg(W_base + (size_t)kw * 128);
        __half2 s_cur = __ldg(S_base + (size_t)kw * 32);
        for (int gk = kw; gk < num_g; gk += KW) {
            int g_nxt = gk + KW;
            uint4 w_nxt; __half2 s_nxt;
            if (g_nxt < num_g) {
                w_nxt = __ldg(W_base + (size_t)g_nxt * 128);
                s_nxt = __ldg(S_base + (size_t)g_nxt * 32);
            }
            const int32_t *xp = X_base + (size_t)gk * 32 + tg;
            float xs = __ldg(Xs_base + gk);
            int32_t alo = 0, ahi = 0;
            trifp4_a8_word_dp4a(w_cur.x, __ldg(xp + 0),  __ldg(xp + 4),  alo, ahi);
            trifp4_a8_word_dp4a(w_cur.y, __ldg(xp + 8),  __ldg(xp + 12), alo, ahi);
            trifp4_a8_word_dp4a(w_cur.z, __ldg(xp + 16), __ldg(xp + 20), alo, ahi);
            trifp4_a8_word_dp4a(w_cur.w, __ldg(xp + 24), __ldg(xp + 28), alo, ahi);
            tot_lo = fmaf(static_cast<float>(alo), __low2float(s_cur)  * xs, tot_lo);
            tot_hi = fmaf(static_cast<float>(ahi), __high2float(s_cur) * xs, tot_hi);
            w_cur = w_nxt; s_cur = s_nxt;
        }
    }
    tot_lo += __shfl_xor_sync(0xFFFFFFFFu, tot_lo, 2, 4);
    tot_lo += __shfl_xor_sync(0xFFFFFFFFu, tot_lo, 1, 4);
    tot_hi += __shfl_xor_sync(0xFFFFFFFFu, tot_hi, 2, 4);
    tot_hi += __shfl_xor_sync(0xFFFFFFFFu, tot_hi, 1, 4);
    if (tg == 0) {
        sm_red[kw][g]     = tot_lo;
        sm_red[kw][g + 8] = tot_hi;
    }
    __syncthreads();
    if (tid < 16) {
        float sum = 0.0f;
        #pragma unroll
        for (int w_i = 0; w_i < KW; ++w_i) sum += sm_red[w_i][tid];
        if constexpr (FUSE_RELU2) { float r = fmaxf(sum, 0.0f); sum = r * r; }
        if (routing_weights) sum *= __ldg(&routing_weights[m]);
        Y[(size_t)m * N + strip * 16 + tid] = __float2bfloat16(sum);
    }
}

template <bool FUSE_RELU2>
__global__ void __launch_bounds__(128, 8)
trifp4_moe_sm120_gemv64_dp4a_kernel(
    const uint4 * __restrict__ W_a8,
    const __half2 * __restrict__ S_a8,
    const int32_t * __restrict__ X_i8_u32,
    const float * __restrict__ X_sc,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y,
    int top_k_div, int N, int K
) {
    int nt   = blockIdx.x;
    int m    = blockIdx.z;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int num_nt = N >> 6;
    int num_g  = K >> 7;
    int k4     = K >> 2;
    int expert_id = __ldg(&expert_ids[m]);
    int in_row    = (top_k_div > 1) ? (m / top_k_div) : m;

    size_t exp_nt_g = ((size_t)expert_id * num_nt + nt) * num_g;
    const uint4   *W_base  = W_a8     + exp_nt_g * 128 + wid * 32 + lane;
    const __half2 *S_base  = S_a8     + exp_nt_g * 32  + wid * 8  + g;
    const int32_t *X_base  = X_i8_u32 + (size_t)in_row * k4;
    const float   *Xs_base = X_sc     + (size_t)in_row * num_g;

    float tot_lo = 0.0f, tot_hi = 0.0f;
    uint4   w_cur = __ldg(W_base);
    __half2 s_cur = __ldg(S_base);
    for (int gk = 0; gk < num_g; ++gk) {
        uint4 w_nxt; __half2 s_nxt;
        if (gk + 1 < num_g) {
            w_nxt = __ldg(W_base + (size_t)(gk + 1) * 128);
            s_nxt = __ldg(S_base + (size_t)(gk + 1) * 32);
        }
        const int32_t *xp = X_base + (size_t)gk * 32 + tg;
        float xs = __ldg(Xs_base + gk);
        int32_t alo = 0, ahi = 0;
        trifp4_a8_word_dp4a(w_cur.x, __ldg(xp + 0),  __ldg(xp + 4),  alo, ahi);
        trifp4_a8_word_dp4a(w_cur.y, __ldg(xp + 8),  __ldg(xp + 12), alo, ahi);
        trifp4_a8_word_dp4a(w_cur.z, __ldg(xp + 16), __ldg(xp + 20), alo, ahi);
        trifp4_a8_word_dp4a(w_cur.w, __ldg(xp + 24), __ldg(xp + 28), alo, ahi);
        tot_lo = fmaf(static_cast<float>(alo), __low2float(s_cur)  * xs, tot_lo);
        tot_hi = fmaf(static_cast<float>(ahi), __high2float(s_cur) * xs, tot_hi);
        w_cur = w_nxt; s_cur = s_nxt;
    }
    tot_lo += __shfl_xor_sync(0xFFFFFFFFu, tot_lo, 2, 4);
    tot_lo += __shfl_xor_sync(0xFFFFFFFFu, tot_lo, 1, 4);
    tot_hi += __shfl_xor_sync(0xFFFFFFFFu, tot_hi, 2, 4);
    tot_hi += __shfl_xor_sync(0xFFFFFFFFu, tot_hi, 1, 4);
    if (tg == 0) {
        if constexpr (FUSE_RELU2) {
            float r0 = fmaxf(tot_lo, 0.0f); tot_lo = r0 * r0;
            float r1 = fmaxf(tot_hi, 0.0f); tot_hi = r1 * r1;
        }
        if (routing_weights) {
            float rw = __ldg(&routing_weights[m]);
            tot_lo *= rw; tot_hi *= rw;
        }
        int row_lo = nt * 64 + wid * 16 + g;
        Y[(size_t)m * N + row_lo]     = __float2bfloat16(tot_lo);
        Y[(size_t)m * N + row_lo + 8] = __float2bfloat16(tot_hi);
    }
}

template <int B_T, bool FUSE_RELU2>
__global__ void __launch_bounds__(128, (B_T <= 2 ? 8 : 4))
trifp4_moe_sm120_grouped_gemv64_dp4a_kernel(
    const uint4 * __restrict__ W_a8,
    const __half2 * __restrict__ S_a8,
    const int32_t * __restrict__ X_i8_u32,
    const float * __restrict__ X_sc,
    const int32_t * __restrict__ sorted_token_ids,
    const int32_t * __restrict__ block_expert_ids,
    const int32_t * __restrict__ num_active_blocks,
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y,
    int top_k_div, int N, int K
) {
    int bt = blockIdx.z;
    if (bt >= num_active_blocks[0]) return;
    int nt   = blockIdx.x;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int out_slot[B_T], in_row[B_T];
    int n_act = 0;
    #pragma unroll
    for (int i = 0; i < B_T; ++i) {
        int pid = __ldg(&sorted_token_ids[bt * B_T + i]);
        out_slot[i] = pid;
        in_row[i] = (pid >= 0) ? ((top_k_div > 1) ? (pid / top_k_div) : pid) : -1;
        if (pid >= 0) n_act = i + 1;
    }
    if (n_act <= 0) return;

    int num_nt = N >> 6;
    int num_g  = K >> 7;
    int k4     = K >> 2;
    int expert_id = __ldg(&block_expert_ids[bt]);
    size_t exp_nt_g = ((size_t)expert_id * num_nt + nt) * num_g;
    const uint4   *W_base = W_a8 + exp_nt_g * 128 + wid * 32 + lane;
    const __half2 *S_base = S_a8 + exp_nt_g * 32  + wid * 8  + g;

    float tot_lo[B_T], tot_hi[B_T];
    #pragma unroll
    for (int b = 0; b < B_T; ++b) { tot_lo[b] = 0.0f; tot_hi[b] = 0.0f; }

    uint4   w_cur = __ldg(W_base);
    __half2 s_cur = __ldg(S_base);
    for (int gk = 0; gk < num_g; ++gk) {
        uint4 w_nxt; __half2 s_nxt;
        if (gk + 1 < num_g) {
            w_nxt = __ldg(W_base + (size_t)(gk + 1) * 128);
            s_nxt = __ldg(S_base + (size_t)(gk + 1) * 32);
        }
        float sw_lo = __low2float(s_cur), sw_hi = __high2float(s_cur);
        for (int b = 0; b < n_act; ++b) {
            int ir = in_row[b];
            if (ir < 0) continue;
            const int32_t *xp = X_i8_u32 + (size_t)ir * k4 + (size_t)gk * 32 + tg;
            float xs = __ldg(X_sc + (size_t)ir * num_g + gk);
            int32_t alo = 0, ahi = 0;
            trifp4_a8_word_dp4a(w_cur.x, __ldg(xp + 0),  __ldg(xp + 4),  alo, ahi);
            trifp4_a8_word_dp4a(w_cur.y, __ldg(xp + 8),  __ldg(xp + 12), alo, ahi);
            trifp4_a8_word_dp4a(w_cur.z, __ldg(xp + 16), __ldg(xp + 20), alo, ahi);
            trifp4_a8_word_dp4a(w_cur.w, __ldg(xp + 24), __ldg(xp + 28), alo, ahi);
            tot_lo[b] = fmaf(static_cast<float>(alo), sw_lo * xs, tot_lo[b]);
            tot_hi[b] = fmaf(static_cast<float>(ahi), sw_hi * xs, tot_hi[b]);
        }
        w_cur = w_nxt; s_cur = s_nxt;
    }

    int row_lo = nt * 64 + wid * 16 + g;
    for (int b = 0; b < n_act; ++b) {
        tot_lo[b] += __shfl_xor_sync(0xFFFFFFFFu, tot_lo[b], 2, 4);
        tot_lo[b] += __shfl_xor_sync(0xFFFFFFFFu, tot_lo[b], 1, 4);
        tot_hi[b] += __shfl_xor_sync(0xFFFFFFFFu, tot_hi[b], 2, 4);
        tot_hi[b] += __shfl_xor_sync(0xFFFFFFFFu, tot_hi[b], 1, 4);
        int os = out_slot[b];
        if (tg == 0 && os >= 0) {
            float v0 = tot_lo[b], v1 = tot_hi[b];
            if constexpr (FUSE_RELU2) {
                float r0 = fmaxf(v0, 0.0f); v0 = r0 * r0;
                float r1 = fmaxf(v1, 0.0f); v1 = r1 * r1;
            }
            if (routing_weights) { float rw = __ldg(&routing_weights[os]); v0 *= rw; v1 *= rw; }
            Y[(size_t)os * N + row_lo]     = __float2bfloat16(v0);
            Y[(size_t)os * N + row_lo + 8] = __float2bfloat16(v1);
        }
    }
}

// Direct-Indexed Interactive `TriFP4-A4` MoE GEMV (operating DIRECTLY on `W_a4, S_a4, alpha_row` via `half2`!)
template <int KW, bool FUSE_RELU2>
__global__ void __launch_bounds__(KW * 32, (KW >= 8 ? 4 : 8))
trifp4_moe_sm120_gemv_a4_h2_kernel(
    const uint4 * __restrict__ W_a4,         // [E, N/64, num_g, 4, 32]
    const uint16_t * __restrict__ S_a4,      // [E, N/64, num_g, 4, 8]
    const float * __restrict__ alpha_row,    // [E, N]
    const __nv_bfloat16 * __restrict__ X,    // [B_in, K]
    const int32_t * __restrict__ expert_ids, // [M]
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y,          // [M, N]
    int top_k_div, int N, int K
) {
    __shared__ float sm_red[KW][17];
    int strip = blockIdx.x;
    int m     = blockIdx.z;
    int nt    = strip >> 2;
    int wid   = strip & 3;
    int tid   = threadIdx.x;
    int kw    = tid >> 5;
    int lane  = tid & 31;
    int g     = lane >> 2;
    int tg    = lane & 3;

    int num_nt = N >> 6;
    int num_g  = K >> 7;
    int expert_id = __ldg(&expert_ids[m]);
    int in_row    = (top_k_div > 1) ? (m / top_k_div) : m;

    size_t exp_nt_g = ((size_t)expert_id * num_nt + nt) * num_g;
    const uint4    *W_base = W_a4 + exp_nt_g * 128 + wid * 32 + lane;
    const uint16_t *S_base = S_a4 + exp_nt_g * 32  + wid * 8  + g;
    const __nv_bfloat16 *X_row = X + (size_t)in_row * K;

    float tot_lo = 0.0f, tot_hi = 0.0f;
    for (int gk = kw; gk < num_g; gk += KW) {
        uint4    w = __ldg(W_base + (size_t)gk * 128);
        uint16_t s = __ldg(S_base + (size_t)gk * 32);
        float sw_lo = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(s & 0xFFu), __NV_E4M3));
        float sw_hi = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(s >> 8),    __NV_E4M3));

        const __nv_bfloat16 *p = X_row + (size_t)gk * 128 + tg * 8;
        __half2 alo = __floats2half2_rn(0.0f, 0.0f);
        __half2 ahi = __floats2half2_rn(0.0f, 0.0f);
        uint32_t xa[4], xb[4];

        bf16x8_to_h2_a4(__ldg(reinterpret_cast<const uint4*>(p + 0)),  xa[0], xa[1], xa[2], xa[3]);
        bf16x8_to_h2_a4(__ldg(reinterpret_cast<const uint4*>(p + 32)), xb[0], xb[1], xb[2], xb[3]);
        trifp4_a4_word_h2(w.x, xa, xb, alo);
        trifp4_a4_word_h2(w.y, xa, xb, ahi);

        bf16x8_to_h2_a4(__ldg(reinterpret_cast<const uint4*>(p + 64)), xa[0], xa[1], xa[2], xa[3]);
        bf16x8_to_h2_a4(__ldg(reinterpret_cast<const uint4*>(p + 96)), xb[0], xb[1], xb[2], xb[3]);
        trifp4_a4_word_h2(w.z, xa, xb, alo);
        trifp4_a4_word_h2(w.w, xa, xb, ahi);

        tot_lo = fmaf(__low2float(alo) + __high2float(alo), sw_lo, tot_lo);
        tot_hi = fmaf(__low2float(ahi) + __high2float(ahi), sw_hi, tot_hi);
    }

    tot_lo += __shfl_xor_sync(0xFFFFFFFFu, tot_lo, 2, 4);
    tot_lo += __shfl_xor_sync(0xFFFFFFFFu, tot_lo, 1, 4);
    tot_hi += __shfl_xor_sync(0xFFFFFFFFu, tot_hi, 2, 4);
    tot_hi += __shfl_xor_sync(0xFFFFFFFFu, tot_hi, 1, 4);
    if (tg == 0) {
        sm_red[kw][g]     = tot_lo;
        sm_red[kw][g + 8] = tot_hi;
    }
    __syncthreads();
    if (tid < 16) {
        int row = strip * 16 + tid;
        float sum = 0.0f;
        #pragma unroll
        for (int w_i = 0; w_i < KW; ++w_i) sum += sm_red[w_i][tid];
        sum *= __ldg(&alpha_row[(size_t)expert_id * N + row]);
        if constexpr (FUSE_RELU2) { float r = fmaxf(sum, 0.0f); sum = r * r; }
        if (routing_weights) sum *= __ldg(&routing_weights[m]);
        Y[(size_t)m * N + row] = __float2bfloat16(sum);
    }
}

// 1D. Zero-Spill Persistent Stream-K `sm_120a` `TriFP4-A4` MoE (`m16n8k64.mxf4nvf4`, `K_STAGE=256`, `STG.128`!)
template <int N_T, int M_T, int WARPS_N, int WARPS_M, bool SORTED_OUT, bool FUSE_RELU2>
__global__ void __launch_bounds__(WARPS_N * WARPS_M * 32, (WARPS_N * WARPS_M == 8) ? 2 : 4)
trifp4_moe_streamk_sm120_a4_kernel(
    const uint4 * __restrict__ W_a4,              // [E, N/64, num_g, 4, 32]
    const uint16_t * __restrict__ S_a4,           // [E, N/64, num_g, 4, 8]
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
    int N, int K, int enable_sk
) {
    constexpr int NUM_WARPS = WARPS_N * WARPS_M;
    constexpr int THREADS   = NUM_WARPS * 32;
    constexpr int WN        = N_T / WARPS_N;
    constexpr int WM        = M_T / WARPS_M;
    constexpr int RN        = WN / 16;
    constexpr int NB        = WM / 8;
    constexpr int STAGES    = (M_T == 128) ? 2 : 3;
    constexpr int EPI_M_BLK = (M_T >= 32) ? 32 : M_T;

    constexpr size_t X_BYTES        = STAGES * M_T * 8 * sizeof(uint4);
    constexpr size_t XSF_BYTES      = STAGES * M_T * sizeof(uint4);
    constexpr size_t EPI_STRIDE_U16 = N_T + 8;
    constexpr size_t EPI_BYTES      = EPI_M_BLK * EPI_STRIDE_U16 * sizeof(uint16_t);
    constexpr size_t MAIN_BYTES     = (X_BYTES + XSF_BYTES > EPI_BYTES) ? (X_BYTES + XSF_BYTES) : EPI_BYTES;

    __shared__ alignas(128) uint8_t smem_raw[MAIN_BYTES];
    __shared__ int32_t s_out_ids[M_T];
    __shared__ float   s_rw[M_T];
    __shared__ int     s_is_last;

    auto X_smem   = reinterpret_cast<uint4(*)[M_T][8]>(smem_raw);
    auto Xsf_smem = reinterpret_cast<uint32_t(*)[M_T][4]>(smem_raw + X_BYTES);
    auto EPI_u16  = reinterpret_cast<uint16_t(*)[EPI_STRIDE_U16]>(smem_raw);

    int tid  = threadIdx.x;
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
        const uint4    *W_base = W_a4 + base_tile * 128 + wsub0 * 32 + lane;
        const uint16_t *S_base = S_a4 + base_tile * 32  + wsub0 * 8  + g;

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
            #pragma unroll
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
                const uint4    *W_g = W_base + (size_t)gk * 128;
                const uint16_t *S_g = S_base + (size_t)gk * 32;

                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) {
                    const uint2 *wp_u2 = reinterpret_cast<const uint2*>(W_g + rn * 32);
                    uint2 w2 = __ldg(&wp_u2[hi]);
                    uint16_t s16 = __ldg(S_g + rn * 8);
                    uint32_t sv  = ((tg & 1) == 0) ? (s16 & 0xFFu) : ((s16 >> 8) & 0xFFu);
                    uint32_t sfa = sv * 0x01010101u;

                    // Exact Z3 Theorem T1 2-instruction TriFP4 -> OCP E2M1 unpack!
                    uint32_t a0 = w2.x & 0xAAAAAAAAu;
                    uint32_t a2 = (w2.x + w2.x) & 0xAAAAAAAAu;
                    uint32_t a1 = w2.y & 0xAAAAAAAAu;
                    uint32_t a3 = (w2.y + w2.y) & 0xAAAAAAAAu;

                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        mma_sm120_nvfp4_m16n8k64_tri(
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
                if constexpr (SORTED_OUT) {
                    int out_r = (r < row_count) ? (row_start + r) : -1;
                    s_out_ids[r] = out_r;
                    s_rw[r] = (out_r >= 0 && routing_weights) ? __ldg(&routing_weights[out_r]) : 1.0f;
                } else {
                    int pid = (r < row_count) ? sorted_token_ids[row_start + r] : -1;
                    s_out_ids[r] = pid;
                    s_rw[r] = (pid >= 0 && routing_weights) ? __ldg(&routing_weights[pid]) : 1.0f;
                }
            }
            __syncthreads();

            auto cvt_bf16 = [&](float v, float rw) -> uint16_t {
                if constexpr (FUSE_RELU2) { float r = fmaxf(v, 0.0f); v = r * r; }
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

// 1E. Zero-Spill Persistent Stream-K `sm_120a` `TriFP4-A8` MoE (`m16n8k32.f8f6f4` `E2M3`, `K_STAGE=128`, `STG.128`!)
template <int N_T, int M_T, int WARPS_N, int WARPS_M, bool SORTED_OUT, bool FUSE_RELU2>
__global__ void __launch_bounds__(WARPS_N * WARPS_M * 32, (WARPS_N * WARPS_M == 8) ? 2 : 4)
trifp4_moe_streamk_sm120_a8_kernel(
    const uint4 * __restrict__ W_a8,              // [E, N/64, num_g, 4, 32]
    const __half2 * __restrict__ S_a8,            // [E, N/64, num_g, 4, 8]
    const uint4 * __restrict__ X_fp8_u4,          // [M_rows, K/16]
    const float * __restrict__ X_scale,           // [M_rows, K/128]
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_row_start,
    const int32_t * __restrict__ tile_row_count,
    const int32_t * __restrict__ num_active_tiles,
    const int32_t * __restrict__ sorted_token_ids,
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int N, int K, int enable_sk
) {
    constexpr int NUM_WARPS = WARPS_N * WARPS_M;
    constexpr int THREADS   = NUM_WARPS * 32;
    constexpr int WN        = N_T / WARPS_N;
    constexpr int WM        = M_T / WARPS_M;
    constexpr int RN        = WN / 16;
    constexpr int NB        = WM / 8;
    constexpr int STAGES    = 3;
    constexpr int EPI_M_BLK = (M_T >= 32) ? 32 : M_T;

    constexpr size_t X_BYTES        = STAGES * M_T * 8 * sizeof(uint4); // 128B/row = K=128 FP8!
    constexpr size_t XSC_BYTES      = STAGES * M_T * sizeof(float);
    constexpr size_t EPI_STRIDE_U16 = N_T + 8;
    constexpr size_t EPI_BYTES      = EPI_M_BLK * EPI_STRIDE_U16 * sizeof(uint16_t);
    constexpr size_t MAIN_BYTES     = (X_BYTES + XSC_BYTES > EPI_BYTES) ? (X_BYTES + XSC_BYTES) : EPI_BYTES;

    __shared__ alignas(128) uint8_t smem_raw[MAIN_BYTES];
    __shared__ int32_t s_out_ids[M_T];
    __shared__ float   s_rw[M_T];
    __shared__ int     s_is_last;

    auto X8_smem  = reinterpret_cast<uint4(*)[M_T][8]>(smem_raw);
    auto Xsc_smem = reinterpret_cast<float(*)[M_T]>(smem_raw + X_BYTES);
    auto EPI_u16  = reinterpret_cast<uint16_t(*)[EPI_STRIDE_U16]>(smem_raw);

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int wn   = wid % WARPS_N;
    int wm   = wid / WARPS_N;

    int num_nt64 = N >> 6;
    int num_nt   = N / N_T;
    int num_g    = K >> 7;
    int k_u4     = K >> 4;
    int active_m = num_active_tiles[0];

    StreamKIter iter;
    iter.init(active_m, num_nt, num_g, blockIdx.x, gridDim.x, enable_sk);
    if (iter.total_tiles <= 0) return;

    int ldm_sub_m = lane >> 4;
    int ldm_sub_k = (lane >> 3) & 1;
    int ldm_r7    = lane & 7;

    int t_idx, g_beg, g_end, t_local, p_first, p_last;
    bool is_split;
    while (iter.next(t_idx, g_beg, g_end, is_split, t_local, p_first, p_last)) {
        int bt = t_idx / num_nt;
        int nt = t_idx % num_nt;
        int expert_id = tile_expert[bt];
        int row_start = tile_row_start ? tile_row_start[bt] : (bt * M_T);
        int row_count = tile_row_count ? tile_row_count[bt] : M_T;
        int seg_g     = g_end - g_beg;

        auto issue_load_g128 = [&](int stg, int gk) {
            constexpr int TOT_U4 = M_T * 8;
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += THREADS) {
                int r    = idx >> 3;
                int c    = idx & 7;
                int sw_c = c ^ (r & 7);
                bool valid = (r < row_count);
                const uint4 *src = valid ? (X_fp8_u4 + (size_t)(row_start + r) * k_u4 + (size_t)gk * 8 + c) : X_fp8_u4;
                cp_async_cg_16_z(&X8_smem[stg][r][sw_c], src, valid ? 16 : 0);
            }
            for (int r = tid; r < M_T; r += THREADS) {
                Xsc_smem[stg][r] = (r < row_count) ? __ldg(&X_scale[(size_t)(row_start + r) * num_g + gk]) : 0.0f;
            }
        };

        int strip0 = nt * (N_T >> 4) + wn * RN;
        int nt64_i = strip0 >> 2;
        int wsub0  = strip0 & 3;
        size_t base_tile = ((size_t)expert_id * num_nt64 + nt64_i) * num_g;
        const uint4   *W_base = W_a8 + base_tile * 128 + wsub0 * 32 + lane;
        const __half2 *S_base = S_a8 + base_tile * 32  + wsub0 * 8  + g;

        float acc[RN][NB][4];
        #pragma unroll
        for (int rn = 0; rn < RN; ++rn)
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb)
                acc[rn][nb][0] = acc[rn][nb][1] = acc[rn][nb][2] = acc[rn][nb][3] = 0.0f;

        int preload = (seg_g < (STAGES - 1)) ? seg_g : (STAGES - 1);
        for (int p = 0; p < preload; ++p) {
            issue_load_g128(p, g_beg + p);
            cp_async_commit();
        }

        for (int gs = 0; gs < seg_g; ++gs) {
            int cur = gs % STAGES;
            int gk  = g_beg + gs;

            if (gs + 1 < seg_g) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncthreads();

            if (gs + preload < seg_g) {
                issue_load_g128((gs + preload) % STAGES, g_beg + gs + preload);
                cp_async_commit();
            }

            const uint4   *W_g = W_base + (size_t)gk * 128;
            const __half2 *S_g = S_base + (size_t)gk * 32;

            // Process 16-row `rn` and 16-col `np` chunks with only 8 temp regs (`t0[4], t1[4]`) -> <=96 regs, 0 spills!
            #pragma unroll 1
            for (int rn = 0; rn < RN; ++rn) {
                uint4   w4 = __ldg(W_g + rn * 32);
                __half2 sh = __ldg(S_g + rn * 8);
                float sw_lo = __low2float(sh), sw_hi = __high2float(sh);

                if constexpr (NB == 1) {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    int r_loc = wm * WM + ldm_r7;
                    #define DO_A8_NB1(K32, WORD) do { \
                        uint32_t _w = (WORD); \
                        uint32_t a0 = (_w >> 2) & 0x28282828u, a1 = (_w >> 1) & 0x28282828u; \
                        uint32_t a2 = (_w << 2) & 0x28282828u, a3 = (_w << 3) & 0x28282828u; \
                        int c_loc = ((K32) * 2 + ldm_sub_k) ^ (r_loc & 7); \
                        uint32_t b0, b1; \
                        ldmatrix_x2(b0, b1, &X8_smem[cur][r_loc][c_loc]); \
                        mma_sm120_f8f6f4_m16n8k32_tri(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, t0, t1, t2, t3); \
                    } while(0)
                    DO_A8_NB1(0, w4.x);
                    DO_A8_NB1(1, w4.y);
                    DO_A8_NB1(2, w4.z);
                    DO_A8_NB1(3, w4.w);
                    #undef DO_A8_NB1
                    float xsc0 = Xsc_smem[cur][wm * WM + tg * 2 + 0];
                    float xsc1 = Xsc_smem[cur][wm * WM + tg * 2 + 1];
                    acc[rn][0][0] = fmaf(t0, sw_lo * xsc0, acc[rn][0][0]);
                    acc[rn][0][1] = fmaf(t1, sw_lo * xsc1, acc[rn][0][1]);
                    acc[rn][0][2] = fmaf(t2, sw_hi * xsc0, acc[rn][0][2]);
                    acc[rn][0][3] = fmaf(t3, sw_hi * xsc1, acc[rn][0][3]);
                } else {
                    #pragma unroll 1
                    for (int np = 0; np < NB; np += 2) {
                        float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
                        float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
                        int r_loc = wm * WM + (np + ldm_sub_m) * 8 + ldm_r7;
                        #define DO_A8_NB2(K32, WORD) do { \
                            uint32_t _w = (WORD); \
                            uint32_t a0 = (_w >> 2) & 0x28282828u, a1 = (_w >> 1) & 0x28282828u; \
                            uint32_t a2 = (_w << 2) & 0x28282828u, a3 = (_w << 3) & 0x28282828u; \
                            int c_loc = ((K32) * 2 + ldm_sub_k) ^ (r_loc & 7); \
                            uint32_t b00, b01, b10, b11; \
                            ldmatrix_x4(b00, b01, b10, b11, &X8_smem[cur][r_loc][c_loc]); \
                            mma_sm120_f8f6f4_m16n8k32_tri(t00, t01, t02, t03, a0, a1, a2, a3, b00, b01, t00, t01, t02, t03); \
                            mma_sm120_f8f6f4_m16n8k32_tri(t10, t11, t12, t13, a0, a1, a2, a3, b10, b11, t10, t11, t12, t13); \
                        } while(0)
                        DO_A8_NB2(0, w4.x);
                        DO_A8_NB2(1, w4.y);
                        DO_A8_NB2(2, w4.z);
                        DO_A8_NB2(3, w4.w);
                        #undef DO_A8_NB2
                        float x00 = Xsc_smem[cur][wm * WM + (np + 0) * 8 + tg * 2 + 0];
                        float x01 = Xsc_smem[cur][wm * WM + (np + 0) * 8 + tg * 2 + 1];
                        float x10 = Xsc_smem[cur][wm * WM + (np + 1) * 8 + tg * 2 + 0];
                        float x11 = Xsc_smem[cur][wm * WM + (np + 1) * 8 + tg * 2 + 1];
                        acc[rn][np + 0][0] = fmaf(t00, sw_lo * x00, acc[rn][np + 0][0]);
                        acc[rn][np + 0][1] = fmaf(t01, sw_lo * x01, acc[rn][np + 0][1]);
                        acc[rn][np + 0][2] = fmaf(t02, sw_hi * x00, acc[rn][np + 0][2]);
                        acc[rn][np + 0][3] = fmaf(t03, sw_hi * x01, acc[rn][np + 0][3]);
                        acc[rn][np + 1][0] = fmaf(t10, sw_lo * x10, acc[rn][np + 1][0]);
                        acc[rn][np + 1][1] = fmaf(t11, sw_lo * x11, acc[rn][np + 1][1]);
                        acc[rn][np + 1][2] = fmaf(t12, sw_hi * x10, acc[rn][np + 1][2]);
                        acc[rn][np + 1][3] = fmaf(t13, sw_hi * x11, acc[rn][np + 1][3]);
                    }
                }
            }
        }

        __syncthreads();

        bool do_write_output = true;
        if (is_split) {
            int my_slot = 2 * iter.my_p + ((g_beg > 0) ? 0 : 1);
            constexpr size_t TILE_ELEMS = (size_t)N_T * M_T;
            float4 *dst_p4 = reinterpret_cast<float4*>(sk_partials + (size_t)my_slot * TILE_ELEMS);
            #pragma unroll
            for (int rn = 0; rn < RN; ++rn)
                #pragma unroll
                for (int nb = 0; nb < NB; ++nb)
                    dst_p4[(size_t)(rn * NB + nb) * THREADS + tid] = make_float4(
                        acc[rn][nb][0], acc[rn][nb][1], acc[rn][nb][2], acc[rn][nb][3]);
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
            }
        }

        if (do_write_output) {
            for (int r = tid; r < M_T; r += THREADS) {
                if constexpr (SORTED_OUT) {
                    int out_r = (r < row_count) ? (row_start + r) : -1;
                    s_out_ids[r] = out_r;
                    s_rw[r] = (out_r >= 0 && routing_weights) ? __ldg(&routing_weights[out_r]) : 1.0f;
                } else {
                    int pid = (r < row_count) ? sorted_token_ids[row_start + r] : -1;
                    s_out_ids[r] = pid;
                    s_rw[r] = (pid >= 0 && routing_weights) ? __ldg(&routing_weights[pid]) : 1.0f;
                }
            }
            __syncthreads();

            auto cvt_bf16 = [&](float v, float rw) -> uint16_t {
                if constexpr (FUSE_RELU2) { float r = fmaxf(v, 0.0f); v = r * r; }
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
                            EPI_u16[t0][n_lo] = cvt_bf16(acc[rn][nb][0], rw0);
                            EPI_u16[t1][n_lo] = cvt_bf16(acc[rn][nb][1], rw1);
                            EPI_u16[t0][n_hi] = cvt_bf16(acc[rn][nb][2], rw0);
                            EPI_u16[t1][n_hi] = cvt_bf16(acc[rn][nb][3], rw1);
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

template <int N_T, int M_T, int WARPS_N, int WARPS_M, bool SORTED_OUT, bool FUSE_RELU2>
static void launch_sm120_tri_a4(
    const uint4 *W_a4, const uint16_t *S_a4, const float *alpha_row,
    const uint8_t *X_fp4, const uint8_t *X_sf,
    const int32_t *te, const int32_t *trs, const int32_t *trc, const int32_t *nat,
    const int32_t *sids, const float *rw, __nv_bfloat16 *Y, float *skp, int *ctr,
    int N, int K, int num_ctas, int enable_sk, cudaStream_t st
) {
    trifp4_moe_streamk_sm120_a4_kernel<N_T, M_T, WARPS_N, WARPS_M, SORTED_OUT, FUSE_RELU2>
        <<<num_ctas, WARPS_N * WARPS_M * 32, 0, st>>>(
            W_a4, S_a4, alpha_row,
            reinterpret_cast<const uint4*>(X_fp4), reinterpret_cast<const uint4*>(X_sf),
            te, trs, trc, nat, sids, rw, Y, skp, ctr, N, K, enable_sk);
}

template <int N_T, int M_T, int WARPS_N, int WARPS_M, bool SORTED_OUT, bool FUSE_RELU2>
static void launch_sm120_tri_a8(
    const uint4 *W_a8, const __half2 *S_a8, const uint8_t *X_fp8, const float *X_scale,
    const int32_t *te, const int32_t *trs, const int32_t *trc, const int32_t *nat,
    const int32_t *sids, const float *rw, __nv_bfloat16 *Y, float *skp, int *ctr,
    int N, int K, int num_ctas, int enable_sk, cudaStream_t st
) {
    trifp4_moe_streamk_sm120_a8_kernel<N_T, M_T, WARPS_N, WARPS_M, SORTED_OUT, FUSE_RELU2>
        <<<num_ctas, WARPS_N * WARPS_M * 32, 0, st>>>(
            W_a8, S_a8, reinterpret_cast<const uint4*>(X_fp8), X_scale,
            te, trs, trc, nat, sids, rw, Y, skp, ctr, N, K, enable_sk);
}

#endif // SUBFP4_ARCH_SM120

// =============================================================================
// PART 2: Datacenter Blackwell (`sm_103a`, B300) `TriFP4` MoE Engine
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
        "{\n\t.reg .pred P1;\n\tLAB_TRI_SW:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 10000000;\n\t"
        "@!P1 bra LAB_TRI_SW;\n\t}\n" :: "r"(addr), "r"(parity));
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
            : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7])
            : "r"(tmem_addr));
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = __uint_as_float(r[i]);
    } else if constexpr (N_CHUNK == 16) {
        uint32_t r[16];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
            : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
              "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15])
            : "r"(tmem_addr));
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
              "=r"(r[24]),"=r"(r[25]),"=r"(r[26]),"=r"(r[27]),"=r"(r[28]),"=r"(r[29]),"=r"(r[30]),"=r"(r[31])
            : "r"(tmem_addr));
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        #pragma unroll
        for (int i = 0; i < 32; ++i) dst[i] = __uint_as_float(r[i]);
    }
}

__device__ __forceinline__ void unpack_tri32_to_bf16_tmem16(
    uint32_t W0, uint32_t W1, uint16_t s_bf, uint32_t tmem_addr
) {
    uint32_t r[16];
    auto do16 = [&](uint32_t W, int base) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t S = (half == 0) ? W : (W << 1);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int sh0 = 8 * p;
                int sh1 = 8 * p + 4;
                uint16_t m0 = -(uint16_t)((S >> (sh0 + 1)) & 1u);
                uint16_t v0 = (s_bf & m0) ^ (uint16_t)(((S >> (sh0 + 3)) & 1u) << 15);
                uint16_t m1 = -(uint16_t)((S >> (sh1 + 1)) & 1u);
                uint16_t v1 = (s_bf & m1) ^ (uint16_t)(((S >> (sh1 + 3)) & 1u) << 15);
                r[base + half * 4 + p] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
            }
        }
    };
    do16(W0, 0);
    do16(W1, 8);
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
        "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
        :: "r"(tmem_addr),
           "r"(r[0]),"r"(r[1]),"r"(r[2]),"r"(r[3]),"r"(r[4]),"r"(r[5]),"r"(r[6]),"r"(r[7]),
           "r"(r[8]),"r"(r[9]),"r"(r[10]),"r"(r[11]),"r"(r[12]),"r"(r[13]),"r"(r[14]),"r"(r[15]));
}

// 2A. Unified `sm_103a` Contiguous `TriFP4` MoE Packer (`[E, N/128, K/128, 2, 128]` `uint4`, ZERO weight duplication!)
__global__ void pack_trifp4_moe_tcgen05_kernel(
    const int8_t * __restrict__ codes,       // [E, N, K] in {-1, 0, +1}
    const __half * __restrict__ scales_f16,  // [E, N, K/128]
    const float * __restrict__ alpha_row,    // [E, N]
    uint4 * __restrict__ W_tc,               // [E, N/128, K/128, 2, 128]
    __half * __restrict__ S_f16_tc,          // [E, N/128, K/128, 128]
    uint8_t * __restrict__ S_ue4m3_tc,       // [E, N/128, K/128, 128]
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
    const int8_t *p = codes + ((size_t)e * N + row) * K + (size_t)g * 128;

    auto pack64 = [](const int8_t *q64) -> uint4 {
        uint32_t words[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int8_t *q = q64 + j * 16;
            uint32_t W = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int8_t ev = q[i], od = q[i + 8];
                if (ev != 0) W |= (1u << (4 * i + 1));
                if (ev <  0) W |= (1u << (4 * i + 3));
                if (od != 0) W |= (1u << (4 * i + 0));
                if (od <  0) W |= (1u << (4 * i + 2));
            }
            words[j] = W;
        }
        return make_uint4(words[0], words[1], words[2], words[3]);
    };

    size_t tile_idx = ((size_t)e * num_nt + nt) * num_g + g;
    W_tc[(tile_idx * 2 + 0) * 128 + r] = pack64(p);
    W_tc[(tile_idx * 2 + 1) * 128 + r] = pack64(p + 64);

    __half sf = scales_f16[((size_t)e * N + row) * num_g + g];
    if (S_f16_tc) S_f16_tc[tile_idx * 128 + r] = sf;

    if (S_ue4m3_tc) {
        float ar = alpha_row[(size_t)e * N + row];
        float ratio = (ar > 1e-12f) ? (__half2float(sf) / ar) : 0.0f;
        ratio = fminf(fmaxf(ratio, 0.0f), 448.0f);
        __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(ratio, __NV_SATFINITE, __NV_E4M3);
        int sf_slot = (r & 31) * 4 + (r >> 5);
        S_ue4m3_tc[tile_idx * 128 + sf_slot] = static_cast<uint8_t>(q8) & 0x7Fu;
    }
}

// 2B. Direct-Indexed `Shared-LUT8` `TriFP4` MoE GEMV (`B = 1..4`, ZERO Quantizer, `cos_sim = 1.000000`, `0` Spills!)
__device__ __forceinline__ void build_lut8_tri_k128(
    const float * __restrict__ sx, float (* __restrict__ lut)[256], int wid, int lane
) {
    int w0 = static_cast<int>(static_cast<int8_t>((((lane >> 2) & 1) * 0xFEu) + ((lane >> 0) & 1)));
    int w1 = static_cast<int>(static_cast<int8_t>((((lane >> 3) & 1) * 0xFEu) + ((lane >> 1) & 1)));
    int n2 = (lane >> 4) & 1;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        int m = wid * 8 + t;
        int j = m >> 2;
        int bb = m & 3;
        int b_off = j * 16 + 2 * bb;
        float x0 = sx[b_off + 8], x1 = sx[b_off + 0], x2 = sx[b_off + 9], x3 = sx[b_off + 1];
        float lo = (float)w0 * x0 + (float)w1 * x1;
        #pragma unroll
        for (int hi = 0; hi < 8; ++hi) {
            int n3 = (hi >> 0) & 1, s2 = (hi >> 1) & 1, s3 = (hi >> 2) & 1;
            int w2 = static_cast<int>(static_cast<int8_t>((s2 * 0xFEu) + n2));
            int w3 = static_cast<int>(static_cast<int8_t>((s3 * 0xFEu) + n3));
            lut[m][hi * 32 + lane] = lo + (float)w2 * x2 + (float)w3 * x3;
        }
    }
}

__device__ __forceinline__ float eval_lut8_tri(const float (* __restrict__ lut)[256], uint4 w0, uint4 w1) {
    #define _L4T(M0, U) ((lut[(M0)+0][(U) & 0xFFu] + lut[(M0)+1][((U) >> 8) & 0xFFu]) + \
                         (lut[(M0)+2][((U) >> 16) & 0xFFu] + lut[(M0)+3][(U) >> 24]))
    return ((_L4T(0, w0.x) + _L4T(4, w0.y)) + (_L4T(8, w0.z) + _L4T(12, w0.w)))
         + ((_L4T(16, w1.x) + _L4T(20, w1.y)) + (_L4T(24, w1.z) + _L4T(28, w1.w)));
    #undef _L4T
}

// Direct-Indexed Multi-Expert `Shared-LUT8` `e1`: builds `32 KB` LUT ONCE across ALL `TOP_K` experts (1, 2, 4, 8)!
// Uses 1-expert-ahead pipelining inside each `g` -> ~48 regs total, `0` spills, `6` CTAs/SM!
template <int TOP_K, bool FUSE_RELU2>
__global__ void __launch_bounds__(128, 4)
trifp4_moe_sm103_lut8_e1_kernel(
    const uint4 * __restrict__ W_tc,            // [E, N/128, K/128, 2, 128]
    const __half * __restrict__ S_f16,          // [E, N/128, K/128, 128]
    const __nv_bfloat16 * __restrict__ X_bf16,  // [B, K]
    const int32_t * __restrict__ expert_ids,    // [B * TOP_K]
    const float * __restrict__ routing_weights, // [B * TOP_K] or nullptr
    __nv_bfloat16 * __restrict__ Y_bf16,        // [B * TOP_K, N]
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K
) {
    __shared__ float sx[128];
    __shared__ float lut[32][256];
    __shared__ int   is_last_cta;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int b       = blockIdx.z;
    int split_k = gridDim.y;
    int num_nt  = gridDim.x;
    int tid     = threadIdx.x;
    int wid     = tid >> 5;
    int lane    = tid & 31;

    int num_g   = K >> 7;
    int base_g  = num_g / split_k;
    int rem_g   = num_g % split_k;
    int g_start = sk * base_g + min(sk, rem_g);
    int g_steps = base_g + (sk < rem_g ? 1 : 0);
    if (g_steps <= 0) return;

    int eids[TOP_K];
    float acc[TOP_K];
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        eids[k] = __ldg(&expert_ids[b * TOP_K + k]);
        acc[k]  = 0.0f;
    }

    const __nv_bfloat16 *Xb = X_bf16 + (size_t)b * K;
    for (int gs = 0; gs < g_steps; ++gs) {
        int g = g_start + gs;
        sx[tid] = __bfloat162float(__ldg(&Xb[(size_t)g * 128 + tid]));
        __syncthreads();
        build_lut8_tri_k128(sx, lut, wid, lane);
        __syncthreads();

        size_t idx0 = ((size_t)eids[0] * num_nt + nt) * num_g + g;
        uint4  w0_c = __ldg(W_tc  + idx0 * 256 + 0   + tid);
        uint4  w1_c = __ldg(W_tc  + idx0 * 256 + 128 + tid);
        __half s_c  = __ldg(S_f16 + idx0 * 128 + tid);

        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            uint4 w0_n, w1_n; __half s_n;
            if (k + 1 < TOP_K) {
                size_t idxn = ((size_t)eids[k + 1] * num_nt + nt) * num_g + g;
                w0_n = __ldg(W_tc  + idxn * 256 + 0   + tid);
                w1_n = __ldg(W_tc  + idxn * 256 + 128 + tid);
                s_n  = __ldg(S_f16 + idxn * 128 + tid);
            }
            acc[k] = fmaf(eval_lut8_tri(lut, w0_c, w1_c), __half2float(s_c), acc[k]);
            w0_c = w0_n; w1_c = w1_n; s_c = s_n;
        }
        if (gs + 1 < g_steps) __syncthreads();
    }

    int row = nt * 128 + tid;
    auto write_k = [&](int k, float v) {
        int slot = b * TOP_K + k;
        if constexpr (FUSE_RELU2) { float r = fmaxf(v, 0.0f); v = r * r; }
        if (routing_weights) v *= __ldg(&routing_weights[slot]);
        Y_bf16[(size_t)slot * N + row] = __float2bfloat16(v);
    };

    if (split_k == 1) {
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) write_k(k, acc[k]);
    } else {
        int tile_id = b * num_nt + nt;
        float *my_p = sk_partials + (((size_t)tile_id * split_k + sk) * TOP_K) * 128 + tid;
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) my_p[k * 128] = acc[k];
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

// Direct-Indexed Expanded `Shared-LUT8` `e2` (`R_TILES = 2`, fused `routing_weights`, optional `ReLU^2`!)
template <int R_TILES, bool FUSE_RELU2>
__global__ void __launch_bounds__(128, 4)
trifp4_moe_sm103_lut8_e2_kernel(
    const uint4 * __restrict__ W_tc,
    const __half * __restrict__ S_f16,
    const __nv_bfloat16 * __restrict__ X_bf16,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int M, int top_k_div, int N, int K
) {
    __shared__ float sx[128];
    __shared__ float lut[32][256];
    __shared__ int   is_last_cta;

    int nt_grp     = blockIdx.x;
    int sk         = blockIdx.y;
    int m          = blockIdx.z;
    int split_k    = gridDim.y;
    int num_nt_grp = gridDim.x;
    int num_nt     = N >> 7;
    int tid        = threadIdx.x;
    int wid        = tid >> 5;
    int lane       = tid & 31;

    int num_g   = K >> 7;
    int base_g  = num_g / split_k;
    int rem_g   = num_g % split_k;
    int g_start = sk * base_g + min(sk, rem_g);
    int g_steps = base_g + (sk < rem_g ? 1 : 0);
    if (g_steps <= 0) return;

    int eid = __ldg(&expert_ids[m]);
    int nts[R_TILES];
    bool val[R_TILES];
    float acc[R_TILES];
    uint4  w0_c[R_TILES], w1_c[R_TILES];
    __half s_c[R_TILES];
    #pragma unroll
    for (int r = 0; r < R_TILES; ++r) {
        nts[r] = nt_grp * R_TILES + r;
        val[r] = (nts[r] < num_nt);
        acc[r] = 0.0f;
        if (val[r]) {
            size_t idx = ((size_t)eid * num_nt + nts[r]) * num_g + g_start;
            w0_c[r] = __ldg(W_tc  + idx * 256 + 0   + tid);
            w1_c[r] = __ldg(W_tc  + idx * 256 + 128 + tid);
            s_c[r]  = __ldg(S_f16 + idx * 128 + tid);
        }
    }

    int in_row = (top_k_div > 1) ? (m / top_k_div) : m;
    const __nv_bfloat16 *Xm = X_bf16 + (size_t)in_row * K;
    for (int gs = 0; gs < g_steps; ++gs) {
        int g = g_start + gs;
        sx[tid] = __bfloat162float(__ldg(&Xm[(size_t)g * 128 + tid]));
        __syncthreads();
        build_lut8_tri_k128(sx, lut, wid, lane);
        __syncthreads();

        uint4 w0_n[R_TILES], w1_n[R_TILES];
        __half s_n[R_TILES];
        if (gs + 1 < g_steps) {
            #pragma unroll
            for (int r = 0; r < R_TILES; ++r) {
                if (val[r]) {
                    size_t idx = ((size_t)eid * num_nt + nts[r]) * num_g + (g + 1);
                    w0_n[r] = __ldg(W_tc  + idx * 256 + 0   + tid);
                    w1_n[r] = __ldg(W_tc  + idx * 256 + 128 + tid);
                    s_n[r]  = __ldg(S_f16 + idx * 128 + tid);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R_TILES; ++r) {
            if (val[r]) {
                acc[r] = fmaf(eval_lut8_tri(lut, w0_c[r], w1_c[r]), __half2float(s_c[r]), acc[r]);
                w0_c[r] = w0_n[r]; w1_c[r] = w1_n[r]; s_c[r] = s_n[r];
            }
        }
        if (gs + 1 < g_steps) __syncthreads();
    }

    float rw = routing_weights ? __ldg(&routing_weights[m]) : 1.0f;
    auto finalize = [&](int r, float v) {
        if (!val[r]) return;
        if constexpr (FUSE_RELU2) { float rv = fmaxf(v, 0.0f); v = rv * rv; }
        Y_bf16[(size_t)m * N + nts[r] * 128 + tid] = __float2bfloat16(v * rw);
    };

    if (split_k == 1) {
        #pragma unroll
        for (int r = 0; r < R_TILES; ++r) finalize(r, acc[r]);
    } else {
        int tile_id = m * num_nt_grp + nt_grp;
        float *my_p = sk_partials + (((size_t)tile_id * split_k + sk) * R_TILES) * 128 + tid;
        #pragma unroll
        for (int r = 0; r < R_TILES; ++r) my_p[r * 128] = acc[r];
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
            for (int r = 0; r < R_TILES; ++r) {
                float s = 0.0f;
                for (int ss = 0; ss < split_k; ++ss)
                    s += __ldcg(&sk_partials[(((size_t)tile_id * split_k + ss) * R_TILES + r) * 128 + tid]);
                finalize(r, s);
            }
        }
    }
}

__global__ void moe_gather_bf16_sm103_tri_kernel(
    const __nv_bfloat16 * __restrict__ X_bf16,
    const int32_t * __restrict__ sorted_ids,
    const int32_t * __restrict__ num_active_blocks,
    __nv_bfloat16 * __restrict__ X_out_bf16,
    int M_T, int top_k_div, int K
) {
    int slot = blockIdx.x;
    if (slot >= num_active_blocks[0] * M_T) return;
    int pid = sorted_ids[slot];
    int tid = threadIdx.x;
    int k_u4 = K >> 3;
    uint4 *dst4 = reinterpret_cast<uint4*>(X_out_bf16 + (size_t)slot * K);
    if (pid < 0) {
        for (int i = tid; i < k_u4; i += blockDim.x) dst4[i] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    int in_row = (top_k_div > 1) ? (pid / top_k_div) : pid;
    const uint4 *src4 = reinterpret_cast<const uint4*>(X_bf16 + (size_t)in_row * K);
    for (int i = tid; i < k_u4; i += blockDim.x) dst4[i] = __ldg(&src4[i]);
}

// 2C. 1-Pass Coalesced `STG.128` Grouped/Dynamic BF16 -> NVFP4 + Per-Tile TMA `SFB_swiz` (`sm_103a`)
template <int N_T, bool IS_GATHER>
__global__ void quant_nvfp4_grouped_tile_swiz_tri_kernel(
    const __nv_bfloat16 * __restrict__ X_bf16,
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

    reinterpret_cast<uint4*>(sm_sfb)[tid] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
    int row_count = tile_row_count ? tile_row_count[bt] : N_T;
    int sb_row0   = sb * 128;
    int rows_sb   = min(128, max(0, row_count - sb_row0));

    int ksub = lane >> 3;
    bool is_sf_lane = ((lane & 7) == 0);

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
            const uint4 *src4 = reinterpret_cast<const uint4*>(X_bf16 + (size_t)src_row * K + (size_t)ks * 256);
            uint4 raw = __ldg(&src4[lane]);
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));

            float m = fmaxf(
                fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))),
                fmaxf(fmaxf(fabsf(f45.x), fabsf(f45.y)), fmaxf(fabsf(f67.x), fabsf(f67.y))));
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1, 2));

            float sf_raw = fminf(fmaxf(m * (1.0f / 6.0f), 1e-6f), 448.0f);
            uint8_t sf_byte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_raw, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
            float sf_val = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(sf_byte, __NV_E4M3)), 1e-6f);
            float inv = __frcp_rn(sf_val);

            auto c2 = [&](float2 f) -> uint32_t {
                return static_cast<uint32_t>(static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
                    make_float2(fminf(fmaxf(f.x * inv, -6.0f), 6.0f), fminf(fmaxf(f.y * inv, -6.0f), 6.0f)),
                    __NV_E2M1, cudaRoundNearest)));
            };
            reinterpret_cast<uint32_t*>(X_fp4 + (size_t)dst_slot * (K >> 1) + (size_t)ks * 128)[lane] =
                c2(f01) | (c2(f23) << 8) | (c2(f45) << 16) | (c2(f67) << 24);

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

// 2D. 4-CTA/SM (`592` CTAs!) TMA-Weight-Pipelined Persistent Stream-K `1SM` `TS`-mode `tcgen05` `TriFP4-A4` MoE
template <int N_T, bool SORTED_OUT, bool FUSE_RELU2>
__global__ void __launch_bounds__(192, (N_T <= 32) ? 4 : 2)
trifp4_moe_streamk_1sm_ts_a4_kernel(
    const uint4 * __restrict__ W_tc,              // [E, N/128, K/128, 2, 128]
    const uint8_t * __restrict__ S_ue4m3_tc,      // [E, N/128, K/128, 128]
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
    int N, int K, int enable_sk
) {
    // SMEM: NT8=47.5KB(4x), NT16=51.5KB(4x), NT32=53.5KB(4x), NT64=84KB(2x) <= 228 KB!
    constexpr int TMA_STAGES  = (N_T == 32) ? 3 : 4;
    constexpr int TMEM_STAGES = 2;
    constexpr int D_COLS      = (N_T <= 32) ? 32 : N_T;
    constexpr int TMEM_COLS   = (N_T <= 32) ? 128 : 256;
    constexpr int SF_BASE     = D_COLS;
    constexpr int A_BASE      = D_COLS + 24;
    constexpr bool USE_STG128 = (N_T >= 32);
    constexpr int LD_CHUNK    = (N_T >= 32) ? 32 : ((N_T == 8) ? 8 : 16);

    extern __shared__ uint8_t smem_buf[];
    uint32_t raw_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    uint8_t *smem_base = smem_buf + ((512u - (raw_addr & 511u)) & 511u);

    constexpr size_t B_SMEM_OFF   = 0;
    constexpr size_t W_RAW_OFF    = B_SMEM_OFF   + TMA_STAGES * 2 * N_T * 4 * sizeof(uint4);
    constexpr size_t SFB_SMEM_OFF = W_RAW_OFF    + TMA_STAGES * 8192;
    constexpr size_t SFA_SMEM_OFF = SFB_SMEM_OFF + TMA_STAGES * 4 * 128 * sizeof(uint32_t);
    constexpr size_t S_RAW_OFF    = SFA_SMEM_OFF + TMEM_STAGES * 2 * 128 * sizeof(uint32_t);
    constexpr size_t EPI_SMEM_OFF = (S_RAW_OFF   + TMA_STAGES * 256 + 255) & ~size_t(255);

    auto B_smem   = reinterpret_cast<uint4(*)[2][N_T][4]>(smem_base + B_SMEM_OFF);
    auto W_raw    = reinterpret_cast<uint4(*)[4][128]>(smem_base + W_RAW_OFF);
    auto SFB_smem = reinterpret_cast<uint32_t(*)[4][128]>(smem_base + SFB_SMEM_OFF);
    auto SFA_smem = reinterpret_cast<uint32_t(*)[2][128]>(smem_base + SFA_SMEM_OFF);
    auto S_raw    = reinterpret_cast<uint8_t(*)[2][128]>(smem_base + S_RAW_OFF);
    auto EPI_u32  = reinterpret_cast<uint32_t(*)[64]>(smem_base + EPI_SMEM_OFF);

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
                constexpr uint32_t TX_BYTES = static_cast<uint32_t>(N_T) * 128u + 2048u + 8192u + 256u;
                int r = 0, gstep = 0;
                uint32_t p_emp = 0u;
                while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                    int bt = t_idx / num_nt;
                    int nt = t_idx % num_nt;
                    int expert_id = tile_expert[bt];
                    int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
                    size_t exp_nt = ((size_t)expert_id * num_nt + nt) * num_g;
                    const uint4   *W_nt = W_tc       + exp_nt * 256;
                    const uint8_t *S_nt = S_ue4m3_tc + exp_nt * 128;
                    for (int ks = k_beg; ks < k_end; ++ks, ++gstep) {
                        if (gstep >= TMA_STAGES) {
                            mbar_wait_sleep(&mbar_w_empty[r], p_emp);
                            mbar_wait_sleep(&mbar_b_empty[r], p_emp);
                        }
                        int g0 = ks * 2;
                        mbar_arrive_expect_tx(&mbar_tma_full[r], TX_BYTES);
                        tma_load_1d(W_raw[r], W_nt + (size_t)ks * 512, 8192u, &mbar_tma_full[r]);
                        tma_load_1d(S_raw[r], S_nt + (size_t)ks * 256, 256u,  &mbar_tma_full[r]);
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
                uint32_t tmem_sfa1 = tmem_base + SF_BASE + 4;
                uint32_t tmem_sfb0 = tmem_base + SF_BASE + 8;
                uint32_t tmem_sfb1 = tmem_base + SF_BASE + 12;
                uint32_t tmem_sfb2 = tmem_base + SF_BASE + 16;
                uint32_t tmem_sfb3 = tmem_base + SF_BASE + 20;

                uint32_t idesc0 = static_cast<uint32_t>(UMMA::make_runtime_instr_desc_block_scaled<
                    float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 128, N_T, UMMA::Major::K, UMMA::Major::K>(tmem_sfa0, tmem_sfb0) >> 32);
                uint32_t idesc1 = static_cast<uint32_t>(UMMA::make_runtime_instr_desc_block_scaled<
                    float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 128, N_T, UMMA::Major::K, UMMA::Major::K>(tmem_sfa0, tmem_sfb1) >> 32);
                uint32_t idesc2 = static_cast<uint32_t>(UMMA::make_runtime_instr_desc_block_scaled<
                    float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 128, N_T, UMMA::Major::K, UMMA::Major::K>(tmem_sfa1, tmem_sfb2) >> 32);
                uint32_t idesc3 = static_cast<uint32_t>(UMMA::make_runtime_instr_desc_block_scaled<
                    float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 128, N_T, UMMA::Major::K, UMMA::Major::K>(tmem_sfa1, tmem_sfb3) >> 32);

                const uint64_t sfa_base_d = make_desc_noswizzle_addr(static_cast<uint32_t>(__cvta_generic_to_shared(SFA_smem[0][0])));
                const uint64_t sfb_base_d = make_desc_noswizzle_addr(static_cast<uint32_t>(__cvta_generic_to_shared(SFB_smem[0][0])));

                int s = 0, r = 0, t_iter = 0;
                uint32_t p_a = 0u;
                while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                    if (t_iter >= 1) mbar_wait_sleep(&mbar_tile_free, (t_iter - 1) & 1u);
                    uint32_t af = 0u;
                    for (int ks = k_beg; ks < k_end; ++ks) {
                        mbar_wait_sleep(&mbar_a_full[s], p_a);
                        uint32_t ta = tmem_base + A_BASE + s * 32;
                        uint64_t sfa0_d = sfa_base_d + static_cast<uint64_t>(s * 64);
                        uint64_t sfa1_d = sfa0_d + 32ULL;
                        uint64_t sfb0_d = sfb_base_d + static_cast<uint64_t>(r * 128);

                        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa0), "l"(sfa0_d));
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
                            :: "r"(tmem_d), "r"(ta + 8), "l"(bd1), "r"(idesc1), "r"(tmem_sfa0), "r"(tmem_sfb1));

                        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa1), "l"(sfa1_d));
                        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb2), "l"(sfb0_d + 64ULL));
                        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb3), "l"(sfb0_d + 96ULL));

                        uint64_t bd2 = make_desc_swizzle64(B_smem[r][1], 0);
                        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, 1, 0;\n\t"
                            "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                            :: "r"(tmem_d), "r"(ta + 16), "l"(bd2), "r"(idesc2), "r"(tmem_sfa1), "r"(tmem_sfb2));

                        uint64_t bd3 = make_desc_swizzle64(B_smem[r][1], 32);
                        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, 1, 0;\n\t"
                            "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                            :: "r"(tmem_d), "r"(ta + 24), "l"(bd3), "r"(idesc3), "r"(tmem_sfa1), "r"(tmem_sfb3));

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
            // Warps 0..3 (tid = 0..127): Zero global loads! Z3 T1 2-op TriFP4 unpack -> TMEM + epilogue!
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

                    uint32_t s0 = static_cast<uint32_t>(S_raw[r][0][tid]) * 0x01010101u;
                    uint32_t s1 = static_cast<uint32_t>(S_raw[r][1][tid]) * 0x01010101u;
                    uint32_t ta = (tmem_base + A_BASE + s * 32) + row_off;

                    #define STREAM_TRI_TS_ST8(IDX, OFF) do { \
                        uint4 w = W_raw[r][(IDX)][tid]; \
                        uint32_t a0 = w.x & 0xAAAAAAAAu, a1 = (w.x + w.x) & 0xAAAAAAAAu; \
                        uint32_t a2 = w.y & 0xAAAAAAAAu, a3 = (w.y + w.y) & 0xAAAAAAAAu; \
                        uint32_t a4 = w.z & 0xAAAAAAAAu, a5 = (w.z + w.z) & 0xAAAAAAAAu; \
                        uint32_t a6 = w.w & 0xAAAAAAAAu, a7 = (w.w + w.w) & 0xAAAAAAAAu; \
                        asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" \
                            :: "r"(ta + (OFF)), "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)); \
                    } while(0)
                    STREAM_TRI_TS_ST8(0,  0);
                    STREAM_TRI_TS_ST8(1,  8);
                    STREAM_TRI_TS_ST8(2, 16);
                    STREAM_TRI_TS_ST8(3, 24);
                    #undef STREAM_TRI_TS_ST8

                    SFA_smem[s][0][tid] = s0;
                    SFA_smem[s][1][tid] = s1;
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
                                    int rr = SORTED_OUT ? (row_start + c0 + tid) : sorted_token_ids[row_start + c0 + tid];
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
                                if constexpr (FUSE_RELU2) {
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
                                    int out_r = SORTED_OUT ? (row_start + c0 + ci) : sorted_token_ids[row_start + c0 + ci];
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
                                        int out_r = SORTED_OUT ? (row_start + c) : sorted_token_ids[row_start + c];
                                        if (out_r >= 0) {
                                            float v = vals[i] * ar;
                                            if constexpr (FUSE_RELU2) { float r_v = fmaxf(v, 0.0f); v = r_v * r_v; }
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
                                    int out_r = SORTED_OUT ? (row_start + c + j) : sorted_token_ids[row_start + c + j];
                                    if (out_r >= 0) {
                                        float v = s4[j];
                                        if constexpr (FUSE_RELU2) { float r_v = fmaxf(v, 0.0f); v = r_v * r_v; }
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

// 2E. Zero-Spill TMA-Weight-Pipelined Persistent Stream-K `2SM` `SM103_MXF4_ULTRA` (`K=96`) `TriFP4-A4` MoE
template <int N_T, bool USE_K96, bool SORTED_OUT, bool FUSE_RELU2>
__global__ __cluster_dims__(2, 1, 1)
void __launch_bounds__(320, 1)
trifp4_moe_streamk_2sm_ultra_kernel(
    const uint4 * __restrict__ W_tc,
    const uint8_t * __restrict__ S_ue4m3_tc,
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
    int N, int K, int num_clusters, int enable_sk
) {
    constexpr int U_WARPS    = 4;
    constexpr int B_HALF     = N_T / 2;
    constexpr int SFB_BLKS   = (N_T == 256) ? 2 : 1;
    constexpr int D_COLS     = (N_T <= 32) ? 32 : N_T;
    constexpr int D_STAGES   = (N_T <= 128) ? 2 : 1;
    constexpr int STAGES     = (N_T == 256) ? 4 : 5;
    constexpr int EPI_HALVES = (N_T >= 128) ? 2 : 1;
    constexpr int EPI_ROWS   = N_T / EPI_HALVES;
    constexpr int EPI_LD     = (EPI_ROWS >= 32) ? 32 : EPI_ROWS;
    constexpr int EPI_WID0   = 4;
    constexpr int MMA_WID    = 8;
    constexpr int TMA_WID    = 9;
    constexpr int TMEM_COLS  = 512;

    extern __shared__ uint8_t smem_buf[];
    uint32_t raw_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    uint8_t *smem_base = smem_buf + ((1024u - (raw_addr & 1023u)) & 1023u);

    constexpr size_t A_SMEM_OFF   = 0;
    constexpr size_t B_SMEM_OFF   = A_SMEM_OFF   + STAGES * 16384;
    constexpr size_t W_RAW_OFF    = B_SMEM_OFF   + STAGES * B_HALF * 128;
    constexpr size_t SFA_SMEM_OFF = W_RAW_OFF    + STAGES * 8192;
    constexpr size_t SFB_SMEM_OFF = SFA_SMEM_OFF + STAGES * 1024;
    constexpr size_t S_RAW_OFF    = SFB_SMEM_OFF + STAGES * SFB_BLKS * 2048;
    constexpr size_t EPI_SMEM_OFF = (S_RAW_OFF   + STAGES * 256 + 255) & ~size_t(255);

    auto A_smem   = reinterpret_cast<uint4(*)[128][8]>(smem_base + A_SMEM_OFF);
    auto B_smem   = reinterpret_cast<uint4(*)[B_HALF][8]>(smem_base + B_SMEM_OFF);
    auto W_raw    = reinterpret_cast<uint4(*)[4][128]>(smem_base + W_RAW_OFF);
    auto SFA_smem = reinterpret_cast<uint32_t(*)[2][128]>(smem_base + SFA_SMEM_OFF);
    auto SFB_smem = reinterpret_cast<uint32_t(*)[SFB_BLKS][4][128]>(smem_base + SFB_SMEM_OFF);
    auto S_raw    = reinterpret_cast<uint8_t(*)[2][128]>(smem_base + S_RAW_OFF);
    auto EPI_u32  = reinterpret_cast<uint32_t(*)[64]>(smem_base + EPI_SMEM_OFF);

    __shared__ uint32_t tmem_base;
    __shared__ uint64_t mbar_tma_w[STAGES];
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

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < STAGES; ++i) {
            mbar_init(&mbar_tma_w[i], 1);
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
                constexpr uint32_t W_TX = 8192u + 256u;
                uint64_t *mbar_tma_b = (cta_rank == 0) ? mbar_b_full : mbar_b_local;
                int s = 0, gstep = 0;
                uint32_t p_ab = 0u;
                while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                    int bt = t_idx / num_np;
                    int np = t_idx % num_np;
                    int expert_id = tile_expert[bt];
                    int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
                    int b_my = row_start + static_cast<int>(cta_rank) * B_HALF;
                    int nt   = np * 2 + static_cast<int>(cta_rank);
                    size_t exp_nt = ((size_t)expert_id * num_nt128 + nt) * num_g;
                    const uint4   *W_nt = W_tc       + exp_nt * 256;
                    const uint8_t *S_nt = S_ue4m3_tc + exp_nt * 128;

                    for (int ks = k_beg; ks < k_end; ++ks, ++gstep) {
                        if (gstep >= STAGES) mbar_wait_sleep(&mbar_ab_empty[s], p_ab);
                        mbar_arrive_expect_tx(&mbar_tma_w[s], W_TX);
                        tma_load_1d(W_raw[s], W_nt + (size_t)ks * 512, 8192u, &mbar_tma_w[s]);
                        tma_load_1d(S_raw[s], S_nt + (size_t)ks * 256, 256u,  &mbar_tma_w[s]);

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
                    uint64_t da  = sfa_base_d + static_cast<uint64_t>(stg * 64 + (ksub >> 1) * 32);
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

                    int full768 = USE_K96 ? (seg_k / 3) : 0;
                    int tail256 = USE_K96 ? (seg_k % 3) : seg_k;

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
            int total_k_steps = 0;
            while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                total_k_steps += (k_end - k_beg);
            }
            uint32_t row_sw = static_cast<uint32_t>(tid) & 7u;
            int s = 0;
            uint32_t p_w = 0u;
            for (int step = 0; step < total_k_steps; ++step) {
                mbar_wait_sleep(&mbar_tma_w[s], p_w);
                uint32_t s0 = static_cast<uint32_t>(S_raw[s][0][tid]) * 0x01010101u;
                uint32_t s1 = static_cast<uint32_t>(S_raw[s][1][tid]) * 0x01010101u;
                #define STS_TRI_V3_TMA(IDX, C0, C1) do { \
                    uint4 W = W_raw[s][(IDX)][tid]; \
                    A_smem[s][tid][(C0) ^ row_sw] = make_uint4(W.x & 0xAAAAAAAAu, (W.x + W.x) & 0xAAAAAAAAu, W.y & 0xAAAAAAAAu, (W.y + W.y) & 0xAAAAAAAAu); \
                    A_smem[s][tid][(C1) ^ row_sw] = make_uint4(W.z & 0xAAAAAAAAu, (W.z + W.z) & 0xAAAAAAAAu, W.w & 0xAAAAAAAAu, (W.w + W.w) & 0xAAAAAAAAu); \
                } while(0)
                STS_TRI_V3_TMA(0, 0, 1);
                STS_TRI_V3_TMA(1, 2, 3);
                STS_TRI_V3_TMA(2, 4, 5);
                STS_TRI_V3_TMA(3, 6, 7);
                #undef STS_TRI_V3_TMA
                SFA_smem[s][0][tid] = s0;
                SFA_smem[s][1][tid] = s1;
                asm volatile("fence.proxy.async.shared::cta;");
                __syncwarp();
                if (cute::elect_one_sync()) mbar_arrive_cluster(&mbar_a_full[s], 0);
                if (++s == STAGES) { s = 0; p_w ^= 1u; }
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
                                int rr = SORTED_OUT ? (row_start + c_half + e_tid) : sorted_token_ids[row_start + c_half + e_tid];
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
                                if constexpr (FUSE_RELU2) {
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
                                int out_r = SORTED_OUT ? (row_start + c_half + ci) : sorted_token_ids[row_start + c_half + ci];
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
                                    if constexpr (FUSE_RELU2) {
                                        float r0 = fmaxf(v0, 0.0f); v0 = r0 * r0;
                                        float r1 = fmaxf(v1, 0.0f); v1 = r1 * r1;
                                    }
                                    if (has_rw) {
                                        int c0 = c_blk + sub + j;
                                        int r0 = (c0 < row_count) ? (SORTED_OUT ? (row_start + c0) : sorted_token_ids[row_start + c0]) : -1;
                                        int r1 = (c0 + 1 < row_count) ? (SORTED_OUT ? (row_start + c0 + 1) : sorted_token_ids[row_start + c0 + 1]) : -1;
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
                                    int out_r = SORTED_OUT ? (row_start + c_blk + ci) : sorted_token_ids[row_start + c_blk + ci];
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

// 2F. Persistent Stream-K `1SM` Lossless `BF16` (`W2A16` / `A8`, `N_T = 8, 16, 32, 64`) `tcgen05` `TriFP4` MoE
//     - Cross-tile TMA weight prefetch (`W_raw` 4 KB + `S_raw` 256 B) + `4` CTAs/SM (`592` CTAs) for `N_T <= 32`!
//     - ZERO activation quantizer, `cos_sim >= 0.99998`, `0.0` exact-int error, works for ALL `N%128==0, K%128==0`!
template <int N_T, bool SORTED_OUT, bool FUSE_RELU2>
__global__ void __launch_bounds__(192, (N_T <= 32) ? 4 : 2)
trifp4_moe_streamk_1sm_bf16_kernel(
    const uint4 * __restrict__ W_tc,              // [E, N/128, K/128, 2, 128]
    const __half * __restrict__ S_f16_tc,         // [E, N/128, K/128, 128]
    const __grid_constant__ CUtensorMap tmap_x_bf16,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_row_start,
    const int32_t * __restrict__ tile_row_count,
    const int32_t * __restrict__ num_active_tiles,
    const int32_t * __restrict__ sorted_token_ids,
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int N, int K, int enable_sk
) {
    constexpr int B_STAGES    = 4;
    constexpr int W_STAGES    = 4;
    constexpr int TMEM_STAGES = (N_T <= 32) ? 3 : 4;
    constexpr int D_COLS      = (N_T <= 32) ? 32 : N_T;
    constexpr int TMEM_COLS   = (N_T <= 32) ? 128 : 256;
    constexpr int A_BASE      = D_COLS;
    constexpr int LD_CHUNK    = (N_T >= 32) ? 32 : ((N_T == 8) ? 8 : 16);

    extern __shared__ uint8_t smem_buf[];
    uint32_t raw_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    uint8_t *smem_base = smem_buf + ((1024u - (raw_addr & 1023u)) & 1023u);

    constexpr size_t B_SMEM_OFF = 0;
    constexpr size_t W_RAW_OFF  = B_SMEM_OFF + B_STAGES * N_T * 8 * sizeof(uint4);
    constexpr size_t S_RAW_OFF  = W_RAW_OFF  + W_STAGES * 4096;

    auto B_smem = reinterpret_cast<uint4(*)[N_T][8]>(smem_base + B_SMEM_OFF);
    auto W_raw  = reinterpret_cast<uint4(*)[2][128]>(smem_base + W_RAW_OFF);
    auto S_raw  = reinterpret_cast<__half(*)[128]>(smem_base + S_RAW_OFF);

    __shared__ uint32_t tmem_base;
    __shared__ uint64_t mbar_b_full[B_STAGES];
    __shared__ uint64_t mbar_b_empty[B_STAGES];
    __shared__ uint64_t mbar_w_full[W_STAGES];
    __shared__ uint64_t mbar_w_empty[W_STAGES];
    __shared__ uint64_t mbar_a_full[TMEM_STAGES];
    __shared__ uint64_t mbar_a_empty[TMEM_STAGES];
    __shared__ uint64_t mbar_tile_done;
    __shared__ uint64_t mbar_tile_free;
    __shared__ int      s_is_last;

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int num_nt   = N >> 7;
    int num_g    = K >> 7;
    int active_m = num_active_tiles[0];

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < B_STAGES; ++i) {
            mbar_init(&mbar_b_full[i], 1);
            mbar_init(&mbar_b_empty[i], 1);
        }
        #pragma unroll
        for (int i = 0; i < W_STAGES; ++i) {
            mbar_init(&mbar_w_full[i], 1);
            mbar_init(&mbar_w_empty[i], 4);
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
    iter.init(active_m, num_nt, num_g, blockIdx.x, gridDim.x, enable_sk);

    if (iter.total_tiles > 0) {
        int t_idx, g_beg, g_end, t_local, p_first, p_last;
        bool is_split;

        if (warp_id == 5) {
            if (cute::elect_one_sync()) {
                constexpr uint32_t B_TX = static_cast<uint32_t>(N_T) * 128u;
                constexpr uint32_t W_TX = 4096u + 256u;
                int rb = 0, rw_s = 0, bstep = 0, wstep = 0;
                uint32_t pb = 0u, pw = 0u;
                while (iter.next(t_idx, g_beg, g_end, is_split, t_local, p_first, p_last)) {
                    int bt = t_idx / num_nt;
                    int nt = t_idx % num_nt;
                    int expert_id = tile_expert[bt];
                    int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
                    size_t exp_nt = ((size_t)expert_id * num_nt + nt) * num_g;
                    const uint4  *W_nt = W_tc     + exp_nt * 256;
                    const __half *S_nt = S_f16_tc + exp_nt * 128;

                    for (int g = g_beg; g < g_end; ++g) {
                        if (wstep >= W_STAGES) mbar_wait_sleep(&mbar_w_empty[rw_s], pw);
                        mbar_arrive_expect_tx(&mbar_w_full[rw_s], W_TX);
                        tma_load_1d(W_raw[rw_s], W_nt + (size_t)g * 256, 4096u, &mbar_w_full[rw_s]);
                        tma_load_1d(S_raw[rw_s], S_nt + (size_t)g * 128, 256u,  &mbar_w_full[rw_s]);
                        if (++rw_s == W_STAGES) { rw_s = 0; if (wstep >= W_STAGES) pw ^= 1u; }
                        ++wstep;

                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            if (bstep >= B_STAGES) mbar_wait_sleep(&mbar_b_empty[rb], pb);
                            mbar_arrive_expect_tx(&mbar_b_full[rb], B_TX);
                            tma_load_2d(B_smem[rb], &tmap_x_bf16, (g * 2 + h) * 128, row_start, &mbar_b_full[rb]);
                            if (++rb == B_STAGES) { rb = 0; if (bstep >= B_STAGES) pb ^= 1u; }
                            ++bstep;
                        }
                    }
                }
            }
        } else if (warp_id == 4) {
            if (cute::elect_one_sync()) {
                uint32_t idesc = static_cast<uint32_t>(UMMA::make_instr_desc<
                    bfloat16_t, bfloat16_t, float, 128, N_T, UMMA::Major::K, UMMA::Major::K>().desc_);
                uint32_t m0=0, m1=0, m2=0, m3=0;
                const uint32_t b_base = static_cast<uint32_t>(__cvta_generic_to_shared(B_smem[0]));
                int s = 0, rb = 0, t_iter = 0;
                uint32_t p_a = 0u, p_b = 0u;
                while (iter.next(t_idx, g_beg, g_end, is_split, t_local, p_first, p_last)) {
                    if (t_iter >= 1) mbar_wait_sleep(&mbar_tile_free, (t_iter - 1) & 1u);
                    int seg_k64 = (g_end - g_beg) * 2;
                    for (int k64 = 0; k64 < seg_k64; ++k64) {
                        mbar_wait_sleep(&mbar_a_full[s], p_a);
                        mbar_wait_sleep(&mbar_b_full[rb], p_b);
                        uint32_t ta = tmem_base + A_BASE + s * 32;
                        uint32_t ba = b_base + static_cast<uint32_t>(rb) * (N_T * 128u);
                        #pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            uint64_t bd = make_desc_swizzle128_addr(ba + sub * 32);
                            uint32_t af = (k64 == 0 && sub == 0) ? 0u : 1u;
                            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %8, 0;\n\t"
                                "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, {%4,%5,%6,%7}, p;\n\t}\n"
                                :: "r"(tmem_base), "r"(ta + sub * 8), "l"(bd), "r"(idesc),
                                   "r"(m0),"r"(m1),"r"(m2),"r"(m3), "r"(af));
                        }
                        tcgen05_commit_1sm(&mbar_a_empty[s]);
                        tcgen05_commit_1sm(&mbar_b_empty[rb]);
                        if (++s == TMEM_STAGES) { s = 0; p_a ^= 1u; }
                        if (++rb == B_STAGES)   { rb = 0; p_b ^= 1u; }
                    }
                    tcgen05_commit_1sm(&mbar_tile_done);
                    ++t_iter;
                }
            }
        } else {
            uint32_t row_off = (warp_id * 32) << 16;
            int s = 0, rw_s = 0, step = 0, t_iter = 0;
            uint32_t p_emp = 0u, p_wf = 0u;
            bool has_rw = (routing_weights != nullptr);

            while (iter.next(t_idx, g_beg, g_end, is_split, t_local, p_first, p_last)) {
                int bt = t_idx / num_nt;
                int nt = t_idx % num_nt;
                int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
                int row_count = tile_row_count ? tile_row_count[bt] : N_T;
                int seg_g = g_end - g_beg;

                for (int gi = 0; gi < seg_g; ++gi) {
                    mbar_wait_sleep(&mbar_w_full[rw_s], p_wf);
                    uint16_t s_bf = __bfloat16_as_ushort(__float2bfloat16(__half2float(S_raw[rw_s][tid])));
                    uint4 w0 = W_raw[rw_s][0][tid];
                    uint4 w1 = W_raw[rw_s][1][tid];
                    __syncwarp();
                    if (cute::elect_one_sync()) mbar_arrive_one(&mbar_w_empty[rw_s]);
                    if (++rw_s == W_STAGES) { rw_s = 0; p_wf ^= 1u; }

                    if (step >= TMEM_STAGES) mbar_wait_sleep(&mbar_a_empty[s], p_emp);
                    uint32_t ta0 = (tmem_base + A_BASE + s * 32) + row_off;
                    unpack_tri32_to_bf16_tmem16(w0.x, w0.y, s_bf, ta0 + 0);
                    unpack_tri32_to_bf16_tmem16(w0.z, w0.w, s_bf, ta0 + 16);
                    asm volatile("tcgen05.wait::st.sync.aligned;\n\ttcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (cute::elect_one_sync()) mbar_arrive_one(&mbar_a_full[s]);
                    if (++s == TMEM_STAGES) { s = 0; if (step >= TMEM_STAGES) p_emp ^= 1u; }
                    ++step;

                    if (step >= TMEM_STAGES) mbar_wait_sleep(&mbar_a_empty[s], p_emp);
                    uint32_t ta1 = (tmem_base + A_BASE + s * 32) + row_off;
                    unpack_tri32_to_bf16_tmem16(w1.x, w1.y, s_bf, ta1 + 0);
                    unpack_tri32_to_bf16_tmem16(w1.z, w1.w, s_bf, ta1 + 16);
                    asm volatile("tcgen05.wait::st.sync.aligned;\n\ttcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (cute::elect_one_sync()) mbar_arrive_one(&mbar_a_full[s]);
                    if (++s == TMEM_STAGES) { s = 0; if (step >= TMEM_STAGES) p_emp ^= 1u; }
                    ++step;
                }

                mbar_wait_sleep(&mbar_tile_done, t_iter & 1u);
                asm volatile("tcgen05.fence::after_thread_sync;");
                int row0 = nt * 128;

                if (!is_split) {
                    #pragma unroll
                    for (int c0 = 0; c0 < N_T; c0 += LD_CHUNK) {
                        if (c0 < row_count) {
                            float vals[LD_CHUNK];
                            tcgen05_ld_chunk<LD_CHUNK>(tmem_base + row_off + c0, vals);
                            #pragma unroll
                            for (int i = 0; i < LD_CHUNK; ++i) {
                                int c = c0 + i;
                                if (c < row_count) {
                                    int out_r = SORTED_OUT ? (row_start + c) : sorted_token_ids[row_start + c];
                                    if (out_r >= 0) {
                                        float v = vals[i];
                                        if constexpr (FUSE_RELU2) { float r_v = fmaxf(v, 0.0f); v = r_v * r_v; }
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
                } else {
                    int my_slot = 2 * static_cast<int>(blockIdx.x) + ((g_beg > 0) ? 0 : 1);
                    constexpr size_t PART_STRIDE = (size_t)N_T * 128;
                    float *dst_p = sk_partials + (size_t)my_slot * PART_STRIDE + tid;
                    #pragma unroll
                    for (int c0 = 0; c0 < N_T; c0 += LD_CHUNK) {
                        if (c0 < row_count) {
                            float vals[LD_CHUNK];
                            tcgen05_ld_chunk<LD_CHUNK>(tmem_base + row_off + c0, vals);
                            #pragma unroll
                            for (int i = 0; i < LD_CHUNK; ++i)
                                if (c0 + i < row_count) dst_p[(c0 + i) * 128] = vals[i];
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
                                    int out_r = SORTED_OUT ? (row_start + c + j) : sorted_token_ids[row_start + c + j];
                                    if (out_r >= 0) {
                                        float v = s4[j];
                                        if constexpr (FUSE_RELU2) { float r_v = fmaxf(v, 0.0f); v = r_v * r_v; }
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

// 2G. Persistent Stream-K `2SM` Lossless `BF16` (`W2A16` / `A8`) `tcgen05` `TriFP4` MoE
template <int N_T, bool SORTED_OUT, bool FUSE_RELU2>
__global__ __cluster_dims__(2, 1, 1)
void __launch_bounds__(320, 1)
trifp4_moe_streamk_2sm_bf16_kernel(
    const uint4 * __restrict__ W_tc,
    const __half * __restrict__ S_f16_tc,
    const __grid_constant__ CUtensorMap tmap_x_bf16,
    const int32_t * __restrict__ tile_expert,
    const int32_t * __restrict__ tile_row_start,
    const int32_t * __restrict__ tile_row_count,
    const int32_t * __restrict__ num_active_tiles,
    const int32_t * __restrict__ sorted_token_ids,
    const float * __restrict__ routing_weights,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int N, int K, int num_clusters, int enable_sk
) {
    constexpr int B_HALF     = N_T / 2;
    constexpr int TMA_STAGES = 6;
    constexpr int A_STAGES   = 4;
    constexpr int D_COLS     = (N_T <= 32) ? 32 : N_T;
    constexpr int D_STAGES   = (N_T <= 128) ? 2 : 1;
    constexpr int EPI_HALVES = (N_T >= 128) ? 2 : 1;
    constexpr int EPI_ROWS   = N_T / EPI_HALVES;
    constexpr int EPI_LD     = (EPI_ROWS >= 32) ? 32 : EPI_ROWS;

    extern __shared__ uint8_t smem_buf[];
    uint32_t raw_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    uint8_t *smem_base = smem_buf + ((1024u - (raw_addr & 1023u)) & 1023u);
    auto B_smem  = reinterpret_cast<uint4(*)[B_HALF][8]>(smem_base);
    auto EPI_u32 = reinterpret_cast<uint32_t(*)[64]>(smem_base + TMA_STAGES * B_HALF * 128);

    __shared__ uint32_t tmem_base;
    __shared__ uint64_t mbar_a_full[A_STAGES];
    __shared__ uint64_t mbar_a_empty[A_STAGES];
    __shared__ uint64_t mbar_b_full[TMA_STAGES];
    __shared__ uint64_t mbar_b_local[TMA_STAGES];
    __shared__ uint64_t mbar_b_empty[TMA_STAGES];
    __shared__ uint64_t mbar_d_full[D_STAGES];
    __shared__ uint64_t mbar_d_empty[D_STAGES];
    __shared__ int      s_epi_is_last;

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    uint32_t cta_rank = get_cta_rank();

    int cluster_id = blockIdx.x >> 1;
    int num_nt128  = N >> 7;
    int num_np     = num_nt128 >> 1;
    int num_g      = K >> 7;
    int active_m   = num_active_tiles[0];

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < A_STAGES; ++i) {
            mbar_init(&mbar_a_full[i], 8);
            mbar_init(&mbar_a_empty[i], 1);
        }
        #pragma unroll
        for (int i = 0; i < TMA_STAGES; ++i) {
            mbar_init(&mbar_b_full[i], 2);
            mbar_init(&mbar_b_local[i], 1);
            mbar_init(&mbar_b_empty[i], 1);
        }
        #pragma unroll
        for (int i = 0; i < D_STAGES; ++i) {
            mbar_init(&mbar_d_full[i], 1);
            mbar_init(&mbar_d_empty[i], 8);
        }
    }
    if (warp_id == 8) {
        uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sp));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }
    __syncthreads();
    my_cluster_sync();

    StreamKIter iter;
    iter.init(active_m, num_np, num_g, cluster_id, num_clusters, enable_sk);

    if (iter.total_tiles > 0) {
        int t_idx, g_beg, g_end, t_local, p_first, p_last;
        bool is_split;

        if (warp_id == 9) {
            if (cute::elect_one_sync()) {
                constexpr uint32_t B_TX = static_cast<uint32_t>(B_HALF) * 128u;
                uint64_t *mbar_tma = (cta_rank == 0) ? mbar_b_full : mbar_b_local;
                int r = 0, gstep = 0;
                uint32_t p_emp = 0u;
                while (iter.next(t_idx, g_beg, g_end, is_split, t_local, p_first, p_last)) {
                    int bt = t_idx / num_np;
                    int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
                    int b_my = row_start + static_cast<int>(cta_rank) * B_HALF;
                    for (int k64 = g_beg * 2; k64 < g_end * 2; ++k64, ++gstep) {
                        if (gstep >= TMA_STAGES) mbar_wait_sleep(&mbar_b_empty[r], p_emp);
                        mbar_arrive_expect_tx(&mbar_tma[r], B_TX);
                        tma_load_2d(B_smem[r], &tmap_x_bf16, k64 * 128, b_my, &mbar_tma[r]);
                        if (++r == TMA_STAGES) { r = 0; if (gstep >= TMA_STAGES) p_emp ^= 1u; }
                    }
                }
            }
        } else if (warp_id == 8) {
            if (cta_rank == 1 && cute::elect_one_sync()) {
                int r = 0; uint32_t p_loc = 0u;
                while (iter.next(t_idx, g_beg, g_end, is_split, t_local, p_first, p_last)) {
                    for (int k64 = g_beg * 2; k64 < g_end * 2; ++k64) {
                        mbar_wait_sleep(&mbar_b_local[r], p_loc);
                        mbar_arrive_cluster(&mbar_b_full[r], 0);
                        if (++r == TMA_STAGES) { r = 0; p_loc ^= 1u; }
                    }
                }
            } else if (cta_rank == 0 && cute::elect_one_sync()) {
                uint32_t idesc = static_cast<uint32_t>(UMMA::make_instr_desc<
                    bfloat16_t, bfloat16_t, float, 256, N_T, UMMA::Major::K, UMMA::Major::K>().desc_);
                uint32_t m0=0,m1=0,m2=0,m3=0,m4=0,m5=0,m6=0,m7=0;
                const uint32_t b_base = static_cast<uint32_t>(__cvta_generic_to_shared(B_smem[0]));
                int s = 0, r = 0, t_iter = 0;
                uint32_t p_a = 0u, p_b = 0u;
                while (iter.next(t_idx, g_beg, g_end, is_split, t_local, p_first, p_last)) {
                    int d_buf = (D_STAGES == 2) ? (t_iter & 1) : 0;
                    if (t_iter >= D_STAGES) {
                        uint32_t p_de = (D_STAGES == 2) ? (((t_iter - 2) >> 1) & 1u) : ((t_iter - 1) & 1u);
                        mbar_wait_sleep(&mbar_d_empty[d_buf], p_de);
                    }
                    uint32_t tmem_d = tmem_base + d_buf * D_COLS;
                    int seg_k64 = (g_end - g_beg) * 2;
                    for (int k64 = 0; k64 < seg_k64; ++k64) {
                        mbar_wait_sleep(&mbar_a_full[s], p_a);
                        mbar_wait_sleep(&mbar_b_full[r], p_b);
                        uint32_t ta = tmem_base + 256 + s * 32;
                        uint32_t ba = b_base + static_cast<uint32_t>(r) * (B_HALF * 128u);
                        #pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            uint64_t bd = make_desc_swizzle128_addr(ba + sub * 32);
                            uint32_t af = (k64 == 0 && sub == 0) ? 0u : 1u;
                            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %12, 0;\n\t"
                                "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, {%4,%5,%6,%7,%8,%9,%10,%11}, p;\n\t}\n"
                                :: "r"(tmem_d), "r"(ta + sub * 8), "l"(bd), "r"(idesc),
                                   "r"(m0),"r"(m1),"r"(m2),"r"(m3),"r"(m4),"r"(m5),"r"(m6),"r"(m7), "r"(af));
                        }
                        tcgen05_commit_2sm_both(&mbar_a_empty[s]);
                        tcgen05_commit_2sm_both(&mbar_b_empty[r]);
                        if (++s == A_STAGES)   { s = 0; p_a ^= 1u; }
                        if (++r == TMA_STAGES) { r = 0; p_b ^= 1u; }
                    }
                    tcgen05_commit_2sm_both(&mbar_d_full[d_buf]);
                    ++t_iter;
                }
            }
        } else if (warp_id < 4) {
            uint32_t row_off = (warp_id * 32) << 16;
            int s = 0, step = 0;
            uint32_t p_emp = 0u;
            while (iter.next(t_idx, g_beg, g_end, is_split, t_local, p_first, p_last)) {
                int bt = t_idx / num_np;
                int np = t_idx % num_np;
                int expert_id = tile_expert[bt];
                int nt = np * 2 + static_cast<int>(cta_rank);
                size_t exp_nt = ((size_t)expert_id * num_nt128 + nt) * num_g;
                const uint4  *W_nt = W_tc     + exp_nt * 256 + tid;
                const __half *S_nt = S_f16_tc + exp_nt * 128 + tid;
                for (int g = g_beg; g < g_end; ++g) {
                    uint16_t s_bf = __bfloat16_as_ushort(__float2bfloat16(__half2float(__ldg(S_nt + (size_t)g * 128))));
                    uint4 w0 = __ldg(W_nt + (size_t)g * 256 + 0);
                    uint4 w1 = __ldg(W_nt + (size_t)g * 256 + 128);

                    if (step >= A_STAGES) mbar_wait_sleep(&mbar_a_empty[s], p_emp);
                    uint32_t ta0 = (tmem_base + 256 + s * 32) + row_off;
                    unpack_tri32_to_bf16_tmem16(w0.x, w0.y, s_bf, ta0 + 0);
                    unpack_tri32_to_bf16_tmem16(w0.z, w0.w, s_bf, ta0 + 16);
                    asm volatile("tcgen05.wait::st.sync.aligned;\n\ttcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (cute::elect_one_sync()) mbar_arrive_cluster(&mbar_a_full[s], 0);
                    if (++s == A_STAGES) { s = 0; if (step >= A_STAGES) p_emp ^= 1u; }
                    ++step;

                    if (step >= A_STAGES) mbar_wait_sleep(&mbar_a_empty[s], p_emp);
                    uint32_t ta1 = (tmem_base + 256 + s * 32) + row_off;
                    unpack_tri32_to_bf16_tmem16(w1.x, w1.y, s_bf, ta1 + 0);
                    unpack_tri32_to_bf16_tmem16(w1.z, w1.w, s_bf, ta1 + 16);
                    asm volatile("tcgen05.wait::st.sync.aligned;\n\ttcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (cute::elect_one_sync()) mbar_arrive_cluster(&mbar_a_full[s], 0);
                    if (++s == A_STAGES) { s = 0; if (step >= A_STAGES) p_emp ^= 1u; }
                    ++step;
                }
            }
        } else {
            int e_wid = warp_id - 4;
            int e_tid = e_wid * 32 + lane;
            uint32_t row_off = (e_wid * 32) << 16;
            int is_odd = lane & 1;
            int col_u32_my = is_odd ? ((e_tid >> 1) ^ 16) : (e_tid >> 1);
            int epi_c0 = e_tid >> 4;
            int epi_vx = e_tid & 15;
            bool has_rw = (routing_weights != nullptr);

            int t_iter = 0;
            while (iter.next(t_idx, g_beg, g_end, is_split, t_local, p_first, p_last)) {
                int bt = t_idx / num_np;
                int np = t_idx % num_np;
                int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
                int row_count = tile_row_count ? tile_row_count[bt] : N_T;
                int nt   = np * 2 + static_cast<int>(cta_rank);
                int row0 = nt * 128;

                int d_buf = (D_STAGES == 2) ? (t_iter & 1) : 0;
                uint32_t p_df = (D_STAGES == 2) ? ((t_iter >> 1) & 1u) : (t_iter & 1u);
                mbar_wait_sleep(&mbar_d_full[d_buf], p_df);
                asm volatile("tcgen05.fence::after_thread_sync;");
                uint32_t tmem_d = tmem_base + d_buf * D_COLS;

                if (!is_split) {
                    #pragma unroll
                    for (int half = 0; half < EPI_HALVES; ++half) {
                        int c_half = half * EPI_ROWS;
                        #pragma unroll
                        for (int sub = 0; sub < EPI_ROWS; sub += EPI_LD) {
                            float vals[EPI_LD];
                            tcgen05_ld_chunk<EPI_LD>(tmem_d + row_off + c_half + sub, vals);
                            if (half == EPI_HALVES - 1 && sub + EPI_LD == EPI_ROWS) {
                                asm volatile("tcgen05.fence::before_thread_sync;");
                                __syncwarp();
                                if (cute::elect_one_sync()) mbar_arrive_cluster(&mbar_d_empty[d_buf], 0);
                            }
                            #pragma unroll
                            for (int i = 0; i < EPI_LD; i += 2) {
                                float v0 = vals[i], v1 = vals[i + 1];
                                if constexpr (FUSE_RELU2) {
                                    float r0 = fmaxf(v0, 0.0f); v0 = r0 * r0;
                                    float r1 = fmaxf(v1, 0.0f); v1 = r1 * r1;
                                }
                                if (has_rw) {
                                    int c0 = c_half + sub + i;
                                    int r0 = (c0 < row_count) ? (SORTED_OUT ? (row_start + c0) : sorted_token_ids[row_start + c0]) : -1;
                                    int r1 = (c0 + 1 < row_count) ? (SORTED_OUT ? (row_start + c0 + 1) : sorted_token_ids[row_start + c0 + 1]) : -1;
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
                                EPI_u32[sub + i + is_odd][col_u32_my] = packed;
                            }
                        }
                        asm volatile("bar.sync 2, 128;");
                        #pragma unroll
                        for (int p = 0; p < (EPI_ROWS / 8); ++p) {
                            int ci = p * 8 + epi_c0;
                            int c_abs = c_half + ci;
                            if (c_abs < row_count) {
                                int out_r = SORTED_OUT ? (row_start + c_abs) : sorted_token_ids[row_start + c_abs];
                                if (out_r >= 0) {
                                    uint4 out_v = reinterpret_cast<const uint4*>(EPI_u32[ci])[epi_vx ^ ((ci & 1) << 2)];
                                    reinterpret_cast<uint4*>(Y_bf16 + (size_t)out_r * N + row0)[epi_vx] = out_v;
                                }
                            }
                        }
                        asm volatile("bar.sync 2, 128;");
                    }
                } else {
                    int my_slot = (2 * cluster_id + ((g_beg > 0) ? 0 : 1)) * 2 + static_cast<int>(cta_rank);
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
                                if (c0 + i < row_count) dst_p[(c0 + i) * 128] = vals[i];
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
                        for (int c = 0; c < row_count; c += 4) {
                            float s4[4] = {0.f, 0.f, 0.f, 0.f};
                            for (int q = p_first; q <= p_last; ++q) {
                                int q_slot = (2 * q + ((q == p_first) ? 1 : 0)) * 2 + static_cast<int>(cta_rank);
                                const float *sp = sk_partials + (size_t)q_slot * PART_STRIDE + (size_t)c * 128 + e_tid;
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) if (c + j < row_count) s4[j] += __ldcg(&sp[j * 128]);
                            }
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (c + j < row_count) {
                                    int out_r = SORTED_OUT ? (row_start + c + j) : sorted_token_ids[row_start + c + j];
                                    if (out_r >= 0) {
                                        float v = s4[j];
                                        if constexpr (FUSE_RELU2) { float r = fmaxf(v, 0.0f); v = r * r; }
                                        if (has_rw) v *= __ldg(&routing_weights[out_r]);
                                        Y_bf16[(size_t)out_r * N + row0 + e_tid] = __float2bfloat16(v);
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

    my_cluster_sync();
    __syncthreads();
    if (warp_id == 8) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_base), "n"(512));
    }
}

static inline void make_tmap_2d_u8_tri(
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
        fprintf(stderr, "[SubFP4-TriMoE] cuTensorMapEncodeTiled failed: err=%d (W=%llu H=%llu box=%ux%u)\n",
                (int)r, (unsigned long long)width_bytes, (unsigned long long)height_rows, box_w, box_h);
    }
}

template <int N_T, bool SORTED_OUT, bool FUSE_RELU2>
static void launch_sm103_tri_1sm_a4(
    const uint4 *W_tc, const uint8_t *S_ue, const float *alpha_row,
    const uint8_t *X_fp4, const uint32_t *SFB_swiz_tile, int M_rows,
    const int32_t *te, const int32_t *trs, const int32_t *trc, const int32_t *nat,
    const int32_t *sids, const float *rw, __nv_bfloat16 *Y, float *skp, int *ctr,
    int N, int K, int num_ctas, int enable_sk, cudaStream_t st
) {
    constexpr int TMA_STAGES  = (N_T == 32) ? 3 : 4;
    constexpr int TMEM_STAGES = 2;
    constexpr size_t EPI_BYTES = (N_T >= 32) ? (32 * 256 + 256) : 0;
    constexpr size_t SMEM = TMA_STAGES * (N_T * 128 + 8192 + 2048 + 256) + TMEM_STAGES * 1024 + EPI_BYTES + 512;
    CUtensorMap tm;
    make_tmap_2d_u8_tri(&tm, X_fp4, static_cast<uint64_t>(K / 2), static_cast<uint64_t>(M_rows), 64, N_T, CU_TENSOR_MAP_SWIZZLE_64B);
    auto fn = trifp4_moe_streamk_1sm_ts_a4_kernel<N_T, SORTED_OUT, FUSE_RELU2>;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if constexpr (SMEM > 48 * 1024)
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cfg = true;
    }
    fn<<<num_ctas, 192, SMEM, st>>>(
        W_tc, S_ue, alpha_row, tm, SFB_swiz_tile, te, trs, trc, nat, sids, rw, Y, skp, ctr, N, K, enable_sk);
}

template <int N_T, bool USE_K96, bool SORTED_OUT, bool FUSE_RELU2>
static void launch_sm103_tri_2sm_ultra(
    const uint4 *W_tc, const uint8_t *S_ue, const float *alpha_row,
    const uint8_t *X_fp4, const uint32_t *SFB_swiz_tile, int M_rows,
    const int32_t *te, const int32_t *trs, const int32_t *trc, const int32_t *nat,
    const int32_t *sids, const float *rw, __nv_bfloat16 *Y, float *skp, int *ctr,
    int N, int K, int num_clusters, int enable_sk, cudaStream_t st
) {
    constexpr int B_HALF     = N_T / 2;
    constexpr int SFB_BLKS   = (N_T == 256) ? 2 : 1;
    constexpr int STAGES     = (N_T == 256) ? 4 : 5;
    constexpr int EPI_HALVES = (N_T >= 128) ? 2 : 1;
    constexpr int EPI_ROWS   = N_T / EPI_HALVES;
    constexpr size_t SMEM    = STAGES * (16384 + B_HALF * 128 + 8192 + 1024 + SFB_BLKS * 2048 + 256) + EPI_ROWS * 256 + 1280;
    CUtensorMap tm;
    make_tmap_2d_u8_tri(&tm, X_fp4, static_cast<uint64_t>(K / 2), static_cast<uint64_t>(M_rows), 128, B_HALF, CU_TENSOR_MAP_SWIZZLE_128B);
    auto fn = trifp4_moe_streamk_2sm_ultra_kernel<N_T, USE_K96, SORTED_OUT, FUSE_RELU2>;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cfg = true;
    }
    fn<<<num_clusters * 2, 320, SMEM, st>>>(
        W_tc, S_ue, alpha_row, tm, SFB_swiz_tile, te, trs, trc, nat, sids, rw, Y, skp, ctr, N, K, num_clusters, enable_sk);
}

template <int N_T, bool SORTED_OUT, bool FUSE_RELU2>
static void launch_sm103_tri_1sm_bf16(
    const uint4 *W_tc, const __half *S_f16, const __nv_bfloat16 *X_bf16, int M_rows,
    const int32_t *te, const int32_t *trs, const int32_t *trc, const int32_t *nat,
    const int32_t *sids, const float *rw, __nv_bfloat16 *Y, float *skp, int *ctr,
    int N, int K, int num_ctas, int enable_sk, cudaStream_t st
) {
    constexpr size_t SMEM = 4 * (N_T * 128 + 4096 + 256) + 1024;
    CUtensorMap tm;
    make_tmap_2d_u8_tri(&tm, X_bf16, static_cast<uint64_t>(K * 2), static_cast<uint64_t>(M_rows), 128, N_T, CU_TENSOR_MAP_SWIZZLE_128B);
    auto fn = trifp4_moe_streamk_1sm_bf16_kernel<N_T, SORTED_OUT, FUSE_RELU2>;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if constexpr (SMEM > 48 * 1024)
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cfg = true;
    }
    fn<<<num_ctas, 192, SMEM, st>>>(
        W_tc, S_f16, tm, te, trs, trc, nat, sids, rw, Y, skp, ctr, N, K, enable_sk);
}

template <int N_T, bool SORTED_OUT, bool FUSE_RELU2>
static void launch_sm103_tri_2sm_bf16(
    const uint4 *W_tc, const __half *S_f16, const __nv_bfloat16 *X_bf16, int M_rows,
    const int32_t *te, const int32_t *trs, const int32_t *trc, const int32_t *nat,
    const int32_t *sids, const float *rw, __nv_bfloat16 *Y, float *skp, int *ctr,
    int N, int K, int num_clusters, int enable_sk, cudaStream_t st
) {
    constexpr int B_HALF     = N_T / 2;
    constexpr int EPI_HALVES = (N_T >= 128) ? 2 : 1;
    constexpr int EPI_ROWS   = N_T / EPI_HALVES;
    constexpr size_t SMEM    = 6 * B_HALF * 128 + EPI_ROWS * 256 + 1024;
    CUtensorMap tm;
    make_tmap_2d_u8_tri(&tm, X_bf16, static_cast<uint64_t>(K * 2), static_cast<uint64_t>(M_rows), 128, B_HALF, CU_TENSOR_MAP_SWIZZLE_128B);
    auto fn = trifp4_moe_streamk_2sm_bf16_kernel<N_T, SORTED_OUT, FUSE_RELU2>;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cfg = true;
    }
    fn<<<num_clusters * 2, 320, SMEM, st>>>(
        W_tc, S_f16, tm, te, trs, trc, nat, sids, rw, Y, skp, ctr, N, K, num_clusters, enable_sk);
}

#endif // SUBFP4_ARCH_SM103

} // namespace sf4tri

// =============================================================================
// C ABI Exports (`SubFP4 v0.3.1 TriFP4 MoE`)
// =============================================================================
extern "C" {

void trifp4_moe_build_grouped_tiles(
    const void *expert_offs, void *tile_expert, void *tile_row_start,
    void *tile_row_count, void *num_active_tiles, int E, int M_T, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    sf4tri::build_grouped_tiles_from_offsets_kernel<<<1, 256, 0, st>>>(
        reinterpret_cast<const int32_t*>(expert_offs),
        reinterpret_cast<int32_t*>(tile_expert),
        reinterpret_cast<int32_t*>(tile_row_start),
        reinterpret_cast<int32_t*>(tile_row_count),
        reinterpret_cast<int32_t*>(num_active_tiles), E, M_T);
}

#ifdef SUBFP4_ARCH_SM120

void trifp4_pack_moe_sm120(
    const void *codes, const void *scales_f16, const void *alpha_row,
    void *W_a4, void *S_a4, void *W_a8, void *S_a8,
    int E, int N, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 64, K / 128, E);
    sf4tri::pack_trifp4_moe_sm120_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const int8_t*>(codes),
        reinterpret_cast<const __half*>(scales_f16),
        reinterpret_cast<const float*>(alpha_row),
        reinterpret_cast<uint4*>(W_a4),
        reinterpret_cast<uint16_t*>(S_a4),
        reinterpret_cast<uint4*>(W_a8),
        reinterpret_cast<__half2*>(S_a8),
        E, N, K);
}

void trifp4_moe_quant_nvfp4_sm120(
    const void *X_bf16, void *X_fp4, void *X_sf, int M, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int grid = static_cast<int>(((size_t)M * (K >> 4) + 255) / 256);
    sf4tri::quant_bf16_to_nvfp4_sm120_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        reinterpret_cast<uint8_t*>(X_fp4), reinterpret_cast<uint8_t*>(X_sf), M, K);
}

void trifp4_moe_gather_quant_nvfp4_sm120(
    const void *X_bf16, const void *sorted_ids, const void *num_active_blocks,
    void *X_out_fp4, void *X_out_sf, int max_slots, int M_T, int top_k_div, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    sf4tri::moe_gather_quant_nvfp4_sm120_kernel<<<max_slots, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        reinterpret_cast<const int32_t*>(sorted_ids),
        reinterpret_cast<const int32_t*>(num_active_blocks),
        reinterpret_cast<uint8_t*>(X_out_fp4), reinterpret_cast<uint8_t*>(X_out_sf), M_T, top_k_div, K);
}

void trifp4_moe_quant_fp8_sm120(
    const void *X_bf16, void *X_fp8, void *X_sc, int M, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int blocks = ((M * (K / 128)) * 32 + 255) / 256;
    sf4tri::quant_bf16_to_fp8_gs128_sm120_kernel<<<blocks, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        reinterpret_cast<uint8_t*>(X_fp8), reinterpret_cast<float*>(X_sc), M, K);
}

void trifp4_moe_gather_quant_fp8_sm120(
    const void *X_bf16, const void *sorted_ids, const void *num_active_blocks,
    void *X_out_fp8, void *X_out_sc, int max_slots, int M_T, int top_k_div, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    sf4tri::moe_gather_quant_fp8_sm120_kernel<<<max_slots, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        reinterpret_cast<const int32_t*>(sorted_ids),
        reinterpret_cast<const int32_t*>(num_active_blocks),
        reinterpret_cast<uint8_t*>(X_out_fp8), reinterpret_cast<float*>(X_out_sc), M_T, top_k_div, K);
}

void trifp4_moe_quant_i8_sm120(
    const void *X_bf16, void *X_i8, void *X_sc, int B, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int blocks = ((B * (K / 128)) * 32 + 255) / 256;
    sf4tri::quant_bf16_to_i8_gs128_tri_sm120_kernel<<<blocks, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        reinterpret_cast<int8_t*>(X_i8), reinterpret_cast<float*>(X_sc), B, K);
}

void trifp4_moe_sm120_gemv_a8_dp4a(
    const void *W_a8, const void *S_a8,
    const void *X_i8, const void *X_sc,
    const void *expert_ids, const void *rw, void *Y,
    int M, int top_k_div, int N, int K, int fuse_relu2, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto w = reinterpret_cast<const uint4*>(W_a8);
    auto s = reinterpret_cast<const __half2*>(S_a8);
    auto xi = reinterpret_cast<const int32_t*>(X_i8);
    auto xs = reinterpret_cast<const float*>(X_sc);
    auto ei = reinterpret_cast<const int32_t*>(expert_ids);
    auto rwp = reinterpret_cast<const float*>(rw);
    auto y = reinterpret_cast<__nv_bfloat16*>(Y);

    if ((N / 64) * M < 170) {
        int num_g = K / 128;
        int kw = (num_g >= 8) ? 8 : 4;
        dim3 g16(N / 16, 1, M);
        if (fuse_relu2) {
            if (kw == 8) sf4tri::trifp4_moe_sm120_gemv16_dp4a_kernel<8, true ><<<g16, 256, 0, st>>>(w, s, xi, xs, ei, rwp, y, top_k_div, N, K);
            else         sf4tri::trifp4_moe_sm120_gemv16_dp4a_kernel<4, true ><<<g16, 128, 0, st>>>(w, s, xi, xs, ei, rwp, y, top_k_div, N, K);
        } else {
            if (kw == 8) sf4tri::trifp4_moe_sm120_gemv16_dp4a_kernel<8, false><<<g16, 256, 0, st>>>(w, s, xi, xs, ei, rwp, y, top_k_div, N, K);
            else         sf4tri::trifp4_moe_sm120_gemv16_dp4a_kernel<4, false><<<g16, 128, 0, st>>>(w, s, xi, xs, ei, rwp, y, top_k_div, N, K);
        }
        return;
    }
    dim3 grid(N / 64, 1, M);
    if (fuse_relu2) sf4tri::trifp4_moe_sm120_gemv64_dp4a_kernel<true ><<<grid, 128, 0, st>>>(w, s, xi, xs, ei, rwp, y, top_k_div, N, K);
    else            sf4tri::trifp4_moe_sm120_gemv64_dp4a_kernel<false><<<grid, 128, 0, st>>>(w, s, xi, xs, ei, rwp, y, top_k_div, N, K);
}

void trifp4_moe_sm120_grouped_gemv_a8_dp4a(
    const void *W_a8, const void *S_a8,
    const void *X_i8, const void *X_sc,
    const void *sorted_ids, const void *block_experts, const void *num_active_blocks,
    const void *rw, void *Y,
    int max_blocks, int top_k_div, int N, int K, int bt, int fuse_relu2, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto w   = reinterpret_cast<const uint4*>(W_a8);
    auto s   = reinterpret_cast<const __half2*>(S_a8);
    auto xi  = reinterpret_cast<const int32_t*>(X_i8);
    auto xs  = reinterpret_cast<const float*>(X_sc);
    auto sid = reinterpret_cast<const int32_t*>(sorted_ids);
    auto be  = reinterpret_cast<const int32_t*>(block_experts);
    auto nb  = reinterpret_cast<const int32_t*>(num_active_blocks);
    auto rwp = reinterpret_cast<const float*>(rw);
    auto y   = reinterpret_cast<__nv_bfloat16*>(Y);
    dim3 grid(N / 64, 1, max_blocks);
    if (bt == 2) {
        if (fuse_relu2) sf4tri::trifp4_moe_sm120_grouped_gemv64_dp4a_kernel<2, true ><<<grid, 128, 0, st>>>(w, s, xi, xs, sid, be, nb, rwp, y, top_k_div, N, K);
        else            sf4tri::trifp4_moe_sm120_grouped_gemv64_dp4a_kernel<2, false><<<grid, 128, 0, st>>>(w, s, xi, xs, sid, be, nb, rwp, y, top_k_div, N, K);
    } else {
        if (fuse_relu2) sf4tri::trifp4_moe_sm120_grouped_gemv64_dp4a_kernel<4, true ><<<grid, 128, 0, st>>>(w, s, xi, xs, sid, be, nb, rwp, y, top_k_div, N, K);
        else            sf4tri::trifp4_moe_sm120_grouped_gemv64_dp4a_kernel<4, false><<<grid, 128, 0, st>>>(w, s, xi, xs, sid, be, nb, rwp, y, top_k_div, N, K);
    }
}

void trifp4_moe_sm120_gemv_a4_h2(
    const void *W_a4, const void *S_a4, const void *alpha_row,
    const void *X_bf16, const void *expert_ids, const void *rw, void *Y,
    int M, int top_k_div, int N, int K, int fuse_relu2, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto w   = reinterpret_cast<const uint4*>(W_a4);
    auto s   = reinterpret_cast<const uint16_t*>(S_a4);
    auto al  = reinterpret_cast<const float*>(alpha_row);
    auto x   = reinterpret_cast<const __nv_bfloat16*>(X_bf16);
    auto ei  = reinterpret_cast<const int32_t*>(expert_ids);
    auto rwp = reinterpret_cast<const float*>(rw);
    auto y   = reinterpret_cast<__nv_bfloat16*>(Y);
    int kw = ((K / 128) >= 8 && (N / 16) * M < 680) ? 8 : 4;
    dim3 g16(N / 16, 1, M);
    if (fuse_relu2) {
        if (kw == 8) sf4tri::trifp4_moe_sm120_gemv_a4_h2_kernel<8, true ><<<g16, 256, 0, st>>>(w, s, al, x, ei, rwp, y, top_k_div, N, K);
        else         sf4tri::trifp4_moe_sm120_gemv_a4_h2_kernel<4, true ><<<g16, 128, 0, st>>>(w, s, al, x, ei, rwp, y, top_k_div, N, K);
    } else {
        if (kw == 8) sf4tri::trifp4_moe_sm120_gemv_a4_h2_kernel<8, false><<<g16, 256, 0, st>>>(w, s, al, x, ei, rwp, y, top_k_div, N, K);
        else         sf4tri::trifp4_moe_sm120_gemv_a4_h2_kernel<4, false><<<g16, 128, 0, st>>>(w, s, al, x, ei, rwp, y, top_k_div, N, K);
    }
}

void trifp4_moe_streamk_sm120_a4(
    const void *W_a4, const void *S_a4, const void *alpha_row,
    const void *X_fp4, const void *X_sf,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int M_T, int sorted_out, int fuse_relu2, int num_ctas, int enable_sk, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto w   = reinterpret_cast<const uint4*>(W_a4);
    auto s   = reinterpret_cast<const uint16_t*>(S_a4);
    auto al  = reinterpret_cast<const float*>(alpha_row);
    auto x4  = reinterpret_cast<const uint8_t*>(X_fp4);
    auto xs  = reinterpret_cast<const uint8_t*>(X_sf);
    auto te  = reinterpret_cast<const int32_t*>(tile_expert);
    auto trs = reinterpret_cast<const int32_t*>(tile_row_start);
    auto trc = reinterpret_cast<const int32_t*>(tile_row_count);
    auto nat = reinterpret_cast<const int32_t*>(num_active_tiles);
    auto sid = reinterpret_cast<const int32_t*>(sorted_ids);
    auto rwp = reinterpret_cast<const float*>(rw);
    auto y   = reinterpret_cast<__nv_bfloat16*>(Y_bf16);
    auto skp = reinterpret_cast<float*>(sk_partials);
    auto ctr = reinterpret_cast<int*>(tile_counters);

    auto dispatch = [&](auto n_tag, auto m_tag, auto wn_tag, auto wm_tag) {
        constexpr int NT = decltype(n_tag)::value, MT = decltype(m_tag)::value;
        constexpr int WN = decltype(wn_tag)::value, WM = decltype(wm_tag)::value;
        if (sorted_out) {
            if (fuse_relu2) sf4tri::launch_sm120_tri_a4<NT, MT, WN, WM, true,  true >(w, s, al, x4, xs, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4tri::launch_sm120_tri_a4<NT, MT, WN, WM, true,  false>(w, s, al, x4, xs, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        } else {
            if (fuse_relu2) sf4tri::launch_sm120_tri_a4<NT, MT, WN, WM, false, true >(w, s, al, x4, xs, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4tri::launch_sm120_tri_a4<NT, MT, WN, WM, false, false>(w, s, al, x4, xs, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        }
    };
    if (M_T >= 64 && (N % 128 == 0))      dispatch(std::integral_constant<int,128>{}, std::integral_constant<int,64>{}, std::integral_constant<int,4>{}, std::integral_constant<int,2>{});
    else if (M_T == 32 && (N % 128 == 0)) dispatch(std::integral_constant<int,128>{}, std::integral_constant<int,32>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
    else if (M_T == 16)                   dispatch(std::integral_constant<int, 64>{}, std::integral_constant<int,16>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
    else                                  dispatch(std::integral_constant<int, 64>{}, std::integral_constant<int, 8>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
}

void trifp4_moe_streamk_sm120_a8(
    const void *W_a8, const void *S_a8,
    const void *X_fp8, const void *X_scale,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int M_T, int sorted_out, int fuse_relu2, int num_ctas, int enable_sk, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto w   = reinterpret_cast<const uint4*>(W_a8);
    auto s   = reinterpret_cast<const __half2*>(S_a8);
    auto x8  = reinterpret_cast<const uint8_t*>(X_fp8);
    auto xsc = reinterpret_cast<const float*>(X_scale);
    auto te  = reinterpret_cast<const int32_t*>(tile_expert);
    auto trs = reinterpret_cast<const int32_t*>(tile_row_start);
    auto trc = reinterpret_cast<const int32_t*>(tile_row_count);
    auto nat = reinterpret_cast<const int32_t*>(num_active_tiles);
    auto sid = reinterpret_cast<const int32_t*>(sorted_ids);
    auto rwp = reinterpret_cast<const float*>(rw);
    auto y   = reinterpret_cast<__nv_bfloat16*>(Y_bf16);
    auto skp = reinterpret_cast<float*>(sk_partials);
    auto ctr = reinterpret_cast<int*>(tile_counters);

    auto dispatch = [&](auto n_tag, auto m_tag, auto wn_tag, auto wm_tag) {
        constexpr int NT = decltype(n_tag)::value, MT = decltype(m_tag)::value;
        constexpr int WN = decltype(wn_tag)::value, WM = decltype(wm_tag)::value;
        if (sorted_out) {
            if (fuse_relu2) sf4tri::launch_sm120_tri_a8<NT, MT, WN, WM, true,  true >(w, s, x8, xsc, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4tri::launch_sm120_tri_a8<NT, MT, WN, WM, true,  false>(w, s, x8, xsc, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        } else {
            if (fuse_relu2) sf4tri::launch_sm120_tri_a8<NT, MT, WN, WM, false, true >(w, s, x8, xsc, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4tri::launch_sm120_tri_a8<NT, MT, WN, WM, false, false>(w, s, x8, xsc, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        }
    };
    if (M_T >= 64 && (N % 128 == 0))      dispatch(std::integral_constant<int,128>{}, std::integral_constant<int,64>{}, std::integral_constant<int,4>{}, std::integral_constant<int,2>{});
    else if (M_T == 32 && (N % 128 == 0)) dispatch(std::integral_constant<int,128>{}, std::integral_constant<int,32>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
    else if (M_T == 16)                   dispatch(std::integral_constant<int, 64>{}, std::integral_constant<int,16>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
    else                                  dispatch(std::integral_constant<int, 64>{}, std::integral_constant<int, 8>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
}

#endif // SUBFP4_ARCH_SM120

#ifdef SUBFP4_ARCH_SM103

void trifp4_pack_moe_tcgen05(
    const void *codes, const void *scales_f16, const void *alpha_row,
    void *W_tc, void *S_f16_tc, void *S_ue4m3_tc,
    int E, int N, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    dim3 grid(N / 128, K / 128, E);
    sf4tri::pack_trifp4_moe_tcgen05_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const int8_t*>(codes),
        reinterpret_cast<const __half*>(scales_f16),
        reinterpret_cast<const float*>(alpha_row),
        reinterpret_cast<uint4*>(W_tc),
        reinterpret_cast<__half*>(S_f16_tc),
        reinterpret_cast<uint8_t*>(S_ue4m3_tc),
        E, N, K);
}

void trifp4_moe_sm103_lut8_e1(
    const void *W_tc, const void *S_f16, const void *X_bf16,
    const void *expert_ids, const void *rw, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int top_k, int N, int K, int fuse_relu2, int sk_override, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int num_nt = N / 128;
    int num_g  = K / 128;
    int sk = (sk_override > 0) ? sk_override : max(1, min(min(8, max(1, num_g / 4)), (592 + B * num_nt - 1) / max(1, B * num_nt)));
    if (sk > num_g) sk = num_g;
    if (B * num_nt > 32768) sk = 1;
    dim3 grid(num_nt, sk, B);
    auto w   = reinterpret_cast<const uint4*>(W_tc);
    auto s   = reinterpret_cast<const __half*>(S_f16);
    auto x   = reinterpret_cast<const __nv_bfloat16*>(X_bf16);
    auto ei  = reinterpret_cast<const int32_t*>(expert_ids);
    auto rwp = reinterpret_cast<const float*>(rw);
    auto y   = reinterpret_cast<__nv_bfloat16*>(Y_bf16);
    auto skp = reinterpret_cast<float*>(sk_partials);
    auto ctr = reinterpret_cast<int*>(tile_counters);

    auto run_k = [&](auto k_tag) {
        constexpr int TK = decltype(k_tag)::value;
        if (fuse_relu2) sf4tri::trifp4_moe_sm103_lut8_e1_kernel<TK, true ><<<grid, 128, 0, st>>>(w, s, x, ei, rwp, y, skp, ctr, B, N, K);
        else            sf4tri::trifp4_moe_sm103_lut8_e1_kernel<TK, false><<<grid, 128, 0, st>>>(w, s, x, ei, rwp, y, skp, ctr, B, N, K);
    };
    if (top_k == 8)      run_k(std::integral_constant<int, 8>{});
    else if (top_k == 4) run_k(std::integral_constant<int, 4>{});
    else if (top_k == 2) run_k(std::integral_constant<int, 2>{});
    else                 run_k(std::integral_constant<int, 1>{});
}

void trifp4_moe_sm103_lut8_e2(
    const void *W_tc, const void *S_f16, const void *X_bf16,
    const void *expert_ids, const void *rw, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int M, int top_k_div, int N, int K, int fuse_relu2, int sk_override, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    int num_nt = N / 128;
    int num_nt_grp = (num_nt + 1) / 2;
    int num_g  = K / 128;
    int sk = (sk_override > 0) ? sk_override : max(1, min(min(8, max(1, num_g / 4)), (592 + M * num_nt_grp - 1) / max(1, M * num_nt_grp)));
    if (sk > num_g) sk = num_g;
    if (M * num_nt_grp > 32768) sk = 1;
    dim3 grid(num_nt_grp, sk, M);
    auto w   = reinterpret_cast<const uint4*>(W_tc);
    auto s   = reinterpret_cast<const __half*>(S_f16);
    auto x   = reinterpret_cast<const __nv_bfloat16*>(X_bf16);
    auto ei  = reinterpret_cast<const int32_t*>(expert_ids);
    auto rwp = reinterpret_cast<const float*>(rw);
    auto y   = reinterpret_cast<__nv_bfloat16*>(Y_bf16);
    auto skp = reinterpret_cast<float*>(sk_partials);
    auto ctr = reinterpret_cast<int*>(tile_counters);
    if (fuse_relu2) sf4tri::trifp4_moe_sm103_lut8_e2_kernel<2, true ><<<grid, 128, 0, st>>>(w, s, x, ei, rwp, y, skp, ctr, M, top_k_div, N, K);
    else            sf4tri::trifp4_moe_sm103_lut8_e2_kernel<2, false><<<grid, 128, 0, st>>>(w, s, x, ei, rwp, y, skp, ctr, M, top_k_div, N, K);
}

void trifp4_moe_gather_bf16_sm103(
    const void *X_bf16, const void *sorted_ids, const void *num_active_blocks,
    void *X_out_bf16, int max_slots, int M_T, int top_k_div, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    sf4tri::moe_gather_bf16_sm103_tri_kernel<<<max_slots, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        reinterpret_cast<const int32_t*>(sorted_ids),
        reinterpret_cast<const int32_t*>(num_active_blocks),
        reinterpret_cast<__nv_bfloat16*>(X_out_bf16), M_T, top_k_div, K);
}

void trifp4_moe_quant_nvfp4_grouped_swiz_sm103(
    const void *X_bf16, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids,
    void *X_fp4, void *SFB_swiz_tile,
    int max_tiles, int N_T, int is_gather, int top_k_div, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto dispatch_q = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int SFB_BLKS = (NT == 256) ? 2 : 1;
        dim3 grid(max_tiles, K / 256, SFB_BLKS);
        if (is_gather) {
            sf4tri::quant_nvfp4_grouped_tile_swiz_tri_kernel<NT, true><<<grid, 128, 0, st>>>(
                reinterpret_cast<const __nv_bfloat16*>(X_bf16),
                reinterpret_cast<const int32_t*>(tile_row_start),
                reinterpret_cast<const int32_t*>(tile_row_count),
                reinterpret_cast<const int32_t*>(num_active_tiles),
                reinterpret_cast<const int32_t*>(sorted_ids),
                reinterpret_cast<uint8_t*>(X_fp4),
                reinterpret_cast<uint32_t*>(SFB_swiz_tile), top_k_div, K);
        } else {
            sf4tri::quant_nvfp4_grouped_tile_swiz_tri_kernel<NT, false><<<grid, 128, 0, st>>>(
                reinterpret_cast<const __nv_bfloat16*>(X_bf16),
                reinterpret_cast<const int32_t*>(tile_row_start),
                reinterpret_cast<const int32_t*>(tile_row_count),
                reinterpret_cast<const int32_t*>(num_active_tiles),
                reinterpret_cast<const int32_t*>(sorted_ids),
                reinterpret_cast<uint8_t*>(X_fp4),
                reinterpret_cast<uint32_t*>(SFB_swiz_tile), top_k_div, K);
        }
    };
    if (N_T == 256)      dispatch_q(std::integral_constant<int, 256>{});
    else if (N_T == 128) dispatch_q(std::integral_constant<int, 128>{});
    else if (N_T == 64)  dispatch_q(std::integral_constant<int,  64>{});
    else if (N_T == 32)  dispatch_q(std::integral_constant<int,  32>{});
    else if (N_T == 16)  dispatch_q(std::integral_constant<int,  16>{});
    else                 dispatch_q(std::integral_constant<int,   8>{});
}

void trifp4_moe_streamk_1sm_a4_sm103(
    const void *W_tc, const void *S_ue, const void *alpha_row,
    const void *X_fp4, const void *SFB_swiz_tile, int M_rows,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int N_T, int sorted_out, int fuse_relu2, int num_ctas, int enable_sk, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto w   = reinterpret_cast<const uint4*>(W_tc);
    auto s   = reinterpret_cast<const uint8_t*>(S_ue);
    auto al  = reinterpret_cast<const float*>(alpha_row);
    auto x4  = reinterpret_cast<const uint8_t*>(X_fp4);
    auto sfb = reinterpret_cast<const uint32_t*>(SFB_swiz_tile);
    auto te  = reinterpret_cast<const int32_t*>(tile_expert);
    auto trs = reinterpret_cast<const int32_t*>(tile_row_start);
    auto trc = reinterpret_cast<const int32_t*>(tile_row_count);
    auto nat = reinterpret_cast<const int32_t*>(num_active_tiles);
    auto sid = reinterpret_cast<const int32_t*>(sorted_ids);
    auto rwp = reinterpret_cast<const float*>(rw);
    auto y   = reinterpret_cast<__nv_bfloat16*>(Y_bf16);
    auto skp = reinterpret_cast<float*>(sk_partials);
    auto ctr = reinterpret_cast<int*>(tile_counters);

    auto run_1sm = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        if (sorted_out) {
            if (fuse_relu2) sf4tri::launch_sm103_tri_1sm_a4<NT, true,  true >(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4tri::launch_sm103_tri_1sm_a4<NT, true,  false>(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        } else {
            if (fuse_relu2) sf4tri::launch_sm103_tri_1sm_a4<NT, false, true >(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4tri::launch_sm103_tri_1sm_a4<NT, false, false>(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        }
    };
    if (N_T == 64)       run_1sm(std::integral_constant<int, 64>{});
    else if (N_T == 32)  run_1sm(std::integral_constant<int, 32>{});
    else if (N_T == 16)  run_1sm(std::integral_constant<int, 16>{});
    else                 run_1sm(std::integral_constant<int,  8>{});
}

void trifp4_moe_streamk_2sm_ultra_sm103(
    const void *W_tc, const void *S_ue, const void *alpha_row,
    const void *X_fp4, const void *SFB_swiz_tile, int M_rows,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int N_T, int use_k96, int sorted_out, int fuse_relu2, int num_clusters, int enable_sk, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto w   = reinterpret_cast<const uint4*>(W_tc);
    auto s   = reinterpret_cast<const uint8_t*>(S_ue);
    auto al  = reinterpret_cast<const float*>(alpha_row);
    auto x4  = reinterpret_cast<const uint8_t*>(X_fp4);
    auto sfb = reinterpret_cast<const uint32_t*>(SFB_swiz_tile);
    auto te  = reinterpret_cast<const int32_t*>(tile_expert);
    auto trs = reinterpret_cast<const int32_t*>(tile_row_start);
    auto trc = reinterpret_cast<const int32_t*>(tile_row_count);
    auto nat = reinterpret_cast<const int32_t*>(num_active_tiles);
    auto sid = reinterpret_cast<const int32_t*>(sorted_ids);
    auto rwp = reinterpret_cast<const float*>(rw);
    auto y   = reinterpret_cast<__nv_bfloat16*>(Y_bf16);
    auto skp = reinterpret_cast<float*>(sk_partials);
    auto ctr = reinterpret_cast<int*>(tile_counters);

    auto run_nt = [&](auto nt_tag, auto k96_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr bool K96 = decltype(k96_tag)::value;
        if (sorted_out) {
            if (fuse_relu2) sf4tri::launch_sm103_tri_2sm_ultra<NT, K96, true,  true >(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
            else            sf4tri::launch_sm103_tri_2sm_ultra<NT, K96, true,  false>(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
        } else {
            if (fuse_relu2) sf4tri::launch_sm103_tri_2sm_ultra<NT, K96, false, true >(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
            else            sf4tri::launch_sm103_tri_2sm_ultra<NT, K96, false, false>(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
        }
    };
    if (N_T == 256)      { if (use_k96) run_nt(std::integral_constant<int,256>{}, std::true_type{}); else run_nt(std::integral_constant<int,256>{}, std::false_type{}); }
    else if (N_T == 128) { if (use_k96) run_nt(std::integral_constant<int,128>{}, std::true_type{}); else run_nt(std::integral_constant<int,128>{}, std::false_type{}); }
    else                 { if (use_k96) run_nt(std::integral_constant<int, 64>{}, std::true_type{}); else run_nt(std::integral_constant<int, 64>{}, std::false_type{}); }
}

void trifp4_moe_streamk_1sm_bf16_sm103(
    const void *W_tc, const void *S_f16, const void *X_bf16, int M_rows,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int N_T, int sorted_out, int fuse_relu2, int num_ctas, int enable_sk, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto w   = reinterpret_cast<const uint4*>(W_tc);
    auto s   = reinterpret_cast<const __half*>(S_f16);
    auto xb  = reinterpret_cast<const __nv_bfloat16*>(X_bf16);
    auto te  = reinterpret_cast<const int32_t*>(tile_expert);
    auto trs = reinterpret_cast<const int32_t*>(tile_row_start);
    auto trc = reinterpret_cast<const int32_t*>(tile_row_count);
    auto nat = reinterpret_cast<const int32_t*>(num_active_tiles);
    auto sid = reinterpret_cast<const int32_t*>(sorted_ids);
    auto rwp = reinterpret_cast<const float*>(rw);
    auto y   = reinterpret_cast<__nv_bfloat16*>(Y_bf16);
    auto skp = reinterpret_cast<float*>(sk_partials);
    auto ctr = reinterpret_cast<int*>(tile_counters);

    auto run_bf1 = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        if (sorted_out) {
            if (fuse_relu2) sf4tri::launch_sm103_tri_1sm_bf16<NT, true,  true >(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4tri::launch_sm103_tri_1sm_bf16<NT, true,  false>(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        } else {
            if (fuse_relu2) sf4tri::launch_sm103_tri_1sm_bf16<NT, false, true >(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4tri::launch_sm103_tri_1sm_bf16<NT, false, false>(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        }
    };
    if (N_T == 64)      run_bf1(std::integral_constant<int, 64>{});
    else if (N_T == 32) run_bf1(std::integral_constant<int, 32>{});
    else if (N_T == 16) run_bf1(std::integral_constant<int, 16>{});
    else                run_bf1(std::integral_constant<int,  8>{});
}

void trifp4_moe_streamk_2sm_bf16_sm103(
    const void *W_tc, const void *S_f16, const void *X_bf16, int M_rows,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int N_T, int sorted_out, int fuse_relu2, int num_clusters, int enable_sk, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto w   = reinterpret_cast<const uint4*>(W_tc);
    auto s   = reinterpret_cast<const __half*>(S_f16);
    auto xb  = reinterpret_cast<const __nv_bfloat16*>(X_bf16);
    auto te  = reinterpret_cast<const int32_t*>(tile_expert);
    auto trs = reinterpret_cast<const int32_t*>(tile_row_start);
    auto trc = reinterpret_cast<const int32_t*>(tile_row_count);
    auto nat = reinterpret_cast<const int32_t*>(num_active_tiles);
    auto sid = reinterpret_cast<const int32_t*>(sorted_ids);
    auto rwp = reinterpret_cast<const float*>(rw);
    auto y   = reinterpret_cast<__nv_bfloat16*>(Y_bf16);
    auto skp = reinterpret_cast<float*>(sk_partials);
    auto ctr = reinterpret_cast<int*>(tile_counters);

    auto run_bf2 = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        if (sorted_out) {
            if (fuse_relu2) sf4tri::launch_sm103_tri_2sm_bf16<NT, true,  true >(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
            else            sf4tri::launch_sm103_tri_2sm_bf16<NT, true,  false>(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
        } else {
            if (fuse_relu2) sf4tri::launch_sm103_tri_2sm_bf16<NT, false, true >(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
            else            sf4tri::launch_sm103_tri_2sm_bf16<NT, false, false>(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
        }
    };
    if (N_T == 256)      run_bf2(std::integral_constant<int, 256>{});
    else if (N_T == 128) run_bf2(std::integral_constant<int, 128>{});
    else if (N_T == 64)  run_bf2(std::integral_constant<int,  64>{});
    else                 run_bf2(std::integral_constant<int,  32>{});
}

#endif // SUBFP4_ARCH_SM103

} // extern "C"
