/*
 * SubFP4 v0.3 (`subfp4_moe_v3_streamk.cu`):
 * Zero-Spill Persistent Stream-K `GROUPED_CONTIGUOUS` & Dynamic-Routed `BiFP4` (`GS=128`, `1.063 bpw`) MoE Engine
 * =================================================================================================================
 * Targets BOTH Consumer Blackwell (`sm_120a`, RTX 5090 — 170 SMs) AND Datacenter Blackwell (`sm_103a`, B300 — 148 SMs / 74 2SM clusters)
 * operating 100% directly on existing `pack_bifp4_moe` tensors (ZERO weight repacking, `21%` smaller than Humming `GS=32`!).
 *
 * v0.3 Iteration-2 Hardware-Tuned Upgrades (driven by live PTXAS + `ncu` X-ray):
 *   1. Single-Loop `StreamKIter` (replaces double-inlined lambda -> eliminates register spills on BOTH GPUs!).
 *      Smart hybrid threshold: skips unnecessary Stream-K splits when wave utilization is already high,
 *      and uses vectorized 8-row-unrolled coalesced split-tile reductions (only storing/reducing `c < row_count`!).
 *   2. `sm_120a` (RTX 5090):
 *      - Native `K_STAGE = 256` (`X_smem[STAGES][M_T][8]` with proven 0-BC swizzle `c ^ (r & 7)` -> 2x fewer `__syncthreads()`!).
 *      - Single `W`/`S` base pointer + per-`rn` weight streaming -> ZERO register spills across ALL tile sizes
 *        `(128,128)`, `(128,64)`, `(128,32)`, `(64,16)`, `(64,8)`!
 *      - 4 CTAs/SM (`680` CTAs) for `128`-thread tiles & 2 CTAs/SM (`340` CTAs) for `256`-thread tiles!
 *      - Vectorized `uint4` (8 BF16/thread, 2 threads/vec16, `uint32_t` FP4 store) quantizer!
 *   3. `sm_103a` (B300):
 *      - `2SM` `SM103_MXF4_ULTRA` (`K=96`, `256 x {32,64,128,256}`, `U_WARPS=8` with `0` spills!) + fast `0-BC` `STG.128` epilogue!
 *      - NEW 4-CTA/SM (`592` resident CTAs!) Persistent Stream-K `1SM` `TS`-mode `tcgen05` `A4` (`N_T = 8, 16, 32, 64`):
 *        ZERO `A_smem`, 2-deep `__ldg` weight prefetch directly into TMEM (`128` TMEM cols/CTA -> `4` CTAs/SM!),
 *        pre-swizzled TMA `SFB` (`0` per-tile swizzle!), `tcgen05.alloc` ONCE per CTA -> saturates `8 TB/s` HBM3e on sparse `E=288`!
 *      - `2SM` Persistent Stream-K Lossless `BF16` (`W1A16`/`A8`) `tcgen05.mma.kind::f16` MoE (`cos >= 0.99999`, `0.0` int err!).
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <stdio.h>
#include <type_traits>

#ifdef SUBFP4_ARCH_SM103
#include <cute/arch/mma_sm100_umma.hpp>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cute/arch/util.hpp>
using namespace cute;
#endif

namespace sf4v3 {

// =============================================================================
// PART 0: Shared GPU Tile Builder & Single-Loop Lock-Free Hybrid Stream-K Iterator
// =============================================================================

__global__ void build_grouped_tiles_from_offsets_kernel(
    const int32_t * __restrict__ expert_offs,    // [E] cumulative end offsets
    int32_t * __restrict__ tile_expert,          // [max_tiles]
    int32_t * __restrict__ tile_row_start,       // [max_tiles]
    int32_t * __restrict__ tile_row_count,       // [max_tiles]
    int32_t * __restrict__ num_active_tiles,     // [1]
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

    // Fast parallel prefix sum over E <= 512 (2 phases of 256 threads -> ~15x faster than serial!)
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

    for (int e = tid; e < E; e += 256) {
        s_tile_off[e] += s_warp_tot[e >> 5];
    }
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
        int rs = s_start[e] + local_t * M_T;
        int rc = min(M_T, s_cnt[e] - local_t * M_T);
        tile_expert[t]    = e;
        tile_row_start[t] = rs;
        tile_row_count[t] = rc;
    }
}

// Single-loop stateful Stream-K iterator: eliminates double lambda inlining and saves ~12-16 registers!
struct StreamKIter {
    int total_tiles;
    int dp_tiles;
    int sk_tiles;
    int num_k;
    int sk_iters;
    int active_p;
    int my_p;
    int total_p;
    int dp_cur;
    int sk_cur;
    int sk_end;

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
            // Mode 1: Tail-Only Smart Stream-K — full waves run 100% pure DP (0 splits, 0 partials!),
            // only sparse tail waves (< 70% full) use Stream-K!
            if (rem_tiles * 10 >= p_count * 7) {
                dp_tiles = total_tiles;
                sk_tiles = 0;
            } else {
                dp_tiles = full_waves * p_count;
                sk_tiles = rem_tiles;
            }
        } else {
            // Mode 2: Classic 2-Wave Stream-K (merges last full wave + tail wave)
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
            sk_cur = 0;
            sk_end = 0;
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
            p_first  = 0;
            p_last   = 0;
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
// PART 1: Consumer Blackwell (`sm_120a`, RTX 5090) Zero-Spill K=256 Stream-K MoE
// =============================================================================
#ifdef SUBFP4_ARCH_SM120

// Ultra-fast 1-thread-per-vec16 (2x uint4 loads, ZERO amax shuffle, uint2 FP4 store, uint32 SF store!)
__global__ void quant_bf16_to_nvfp4_vec_sm120_kernel(
    const __nv_bfloat16 * __restrict__ X,    // [M, K]
    uint8_t * __restrict__ X_fp4,            // [M, K/2]
    uint8_t * __restrict__ X_sf,             // [M, K/16]
    int M, int K
) {
    int num_k16 = K >> 4;
    size_t blk  = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= (size_t)M * num_k16) return;

    int row = static_cast<int>(blk / num_k16);
    int k16 = static_cast<int>(blk % num_k16);

    const uint4 *src4 = reinterpret_cast<const uint4*>(X + (size_t)row * K + (size_t)k16 * 16);
    uint4 r0 = __ldg(&src4[0]);
    uint4 r1 = __ldg(&src4[1]);

    float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.x));
    float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.y));
    float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.z));
    float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.w));
    float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.x));
    float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.y));
    float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.z));
    float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.w));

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

// 1-pass Fused Dynamic MoE Gather + Vectorized `uint4` NVFP4 Quantizer for `sm_120a`
__global__ void moe_gather_quant_nvfp4_vec_sm120_kernel(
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
        int n4 = K >> 5;
        for (int i = tid; i < n4; i += blockDim.x) d4[i] = make_uint4(0, 0, 0, 0);
        uint32_t *ds4 = reinterpret_cast<uint32_t*>(dst_s);
        int ns4 = K >> 6;
        for (int i = tid; i < ns4; i += blockDim.x) ds4[i] = 0u;
        return;
    }
    int in_row = (top_k_div > 1) ? (pid / top_k_div) : pid;
    const __nv_bfloat16 *src = X_bf16 + (size_t)in_row * K;

    int half = tid & 1;
    int k16_step = blockDim.x >> 1;
    for (int k16 = (tid >> 1); k16 < num_k16; k16 += k16_step) {
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + k16 * 16 + half * 8));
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
        float inv = 1.0f / sf_val;

        uint8_t p0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
            make_float2(fminf(fmaxf(f01.x * inv, -6.0f), 6.0f), fminf(fmaxf(f01.y * inv, -6.0f), 6.0f)), __NV_E2M1, cudaRoundNearest));
        uint8_t p1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
            make_float2(fminf(fmaxf(f23.x * inv, -6.0f), 6.0f), fminf(fmaxf(f23.y * inv, -6.0f), 6.0f)), __NV_E2M1, cudaRoundNearest));
        uint8_t p2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
            make_float2(fminf(fmaxf(f45.x * inv, -6.0f), 6.0f), fminf(fmaxf(f45.y * inv, -6.0f), 6.0f)), __NV_E2M1, cudaRoundNearest));
        uint8_t p3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
            make_float2(fminf(fmaxf(f67.x * inv, -6.0f), 6.0f), fminf(fmaxf(f67.y * inv, -6.0f), 6.0f)), __NV_E2M1, cudaRoundNearest));
        reinterpret_cast<uint32_t*>(dst_x)[k16 * 2 + half] =
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 8) |
            (static_cast<uint32_t>(p2) << 16) | (static_cast<uint32_t>(p3) << 24);
        if (half == 0) dst_s[k16] = sf_byte;
    }
}

__device__ __forceinline__ void mma_sm120_nvfp4_m16n8k64_v3(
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
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t &r0, uint32_t &r1, const void *smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void cp_async_cg_16_z(void *smem_dst, const void *gmem_src, int src_bytes) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

// =============================================================================
// Zero-Spill Native `K=256` Persistent Stream-K `sm_120a` `BiFP4-A4` MoE Kernel
//   - 128B-row `X_smem[STAGES][M_T][8]` with 0-BC swizzle `c ^ (r & 7)`!
//   - 16B `cp.async.cg` for BOTH `X_fp4` AND `X_sf` (16 UE4M3 bytes = K=256!)!
//   - Single `W_base`/`S_base` pointer + streamed per-`rn` loads -> ZERO spills!
//   - 4 CTAs/SM (`MT8/16/32`, 128T) and 2 CTAs/SM (`MT64/128`, 256T) -> <=128 regs, 0 spills!
// =============================================================================
template <int N_T, int M_T, int WARPS_N, int WARPS_M, bool SORTED_OUT, bool FUSE_RELU2>
__global__ void __launch_bounds__(WARPS_N * WARPS_M * 32, (WARPS_N * WARPS_M == 8) ? 2 : 4)
bifp4_moe_v3_streamk_sm120_a4_kernel(
    const uint4 * __restrict__ W_a4,              // [E, N/64, num_k256, 4, 32]
    const uint32_t * __restrict__ S_a4,           // [E, N/64, num_k256, 4, 8]
    const float * __restrict__ alpha_row,         // [E, N]
    const uint4 * __restrict__ X_fp4_u4,          // [M_rows, K/32]
    const uint4 * __restrict__ X_sf_u4,           // [M_rows, K/256] (16B = 16 UE4M3 bytes = K=256!)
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
    // STAGES=2 for MT128 (34KB/CTA -> 2 CTAs/SM = 68KB <= 99KB); STAGES=3 for MT64 (27KB -> 2 CTAs = 54KB), MT32 (13.5KB -> 4 CTAs = 54KB)!
    constexpr int STAGES    = (M_T == 128) ? 2 : 3;
    constexpr int EPI_M_BLK = (M_T >= 32) ? 32 : M_T;

    constexpr size_t X_BYTES        = STAGES * M_T * 8 * sizeof(uint4); // 128B/row
    constexpr size_t XSF_BYTES      = STAGES * M_T * sizeof(uint4);     // 16B/row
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
    int num_k256 = (num_g + 1) >> 1; // K/256 (exact for all K%256==0)
    int k_u4     = K >> 5;           // K/32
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

        // Single base pointer per warp (all RN strips are consecutive w_sub=0..RN-1 inside the SAME nt64!)
        // Check: for N_T=128 WARPS_N=2 => WN=64 => RN=4 => strip0 = nt*8 + wn*4 => wsub=0, nt64 = nt*2 + wn!
        //        for N_T=128 WARPS_N=4 => WN=32 => RN=2 => strip0 = nt*8 + wn*2 => wsub=(wn&1)*2, nt64 = nt*2 + (wn>>1)!
        //        for N_T=64  WARPS_N=4 => WN=16 => RN=1 => strip0 = nt*4 + wn   => wsub=wn, nt64 = nt!
        // In ALL 5 configs, all RN strips of a warp live in the SAME `nt64` at consecutive `wsub + rn`!!
        int strip0 = nt * (N_T >> 4) + wn * RN;
        int nt64_i = strip0 >> 2;
        int wsub0  = strip0 & 3;
        size_t base_tile = ((size_t)expert_id * num_nt64 + nt64_i) * num_k256;
        const uint4    *W_base = W_a4 + base_tile * 128 + wsub0 * 32 + lane;
        const uint32_t *S_base = S_a4 + base_tile * 32  + wsub0 * 8  + g;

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

            // Zero-spill weight loading: hoist uint4 for RN==2 (MT32/64) and stream per-c64 for RN>=4!
            const uint4    *W_k = W_base + (size_t)k256 * 128;
            const uint32_t *S_k = S_base + (size_t)k256 * 32;
            uint4    w4[RN];
            uint32_t s4[RN];
            if constexpr (RN <= 2 && M_T <= 32) {
                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) {
                    w4[rn] = __ldg(W_k + rn * 32);
                    s4[rn] = __ldg(S_k + rn * 8);
                }
            }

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

                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) {
                    uint32_t w, s;
                    if constexpr (RN <= 2 && M_T <= 32) {
                        w = (c64 == 0) ? w4[rn].x : ((c64 == 1) ? w4[rn].y : ((c64 == 2) ? w4[rn].z : w4[rn].w));
                        s = s4[rn];
                    } else {
                        const uint32_t *wp_u32 = reinterpret_cast<const uint32_t*>(W_k + rn * 32);
                        w = __ldg(&wp_u32[c64]);
                        s = __ldg(S_k + rn * 8);
                    }
                    uint32_t sh = (c64 < 2) ? (s & 0xFFFFu) : (s >> 16);
                    uint32_t sv = ((tg & 1) == 0) ? (sh & 0xFFu) : ((sh >> 8) & 0xFFu);
                    uint32_t sfa = sv * 0x01010101u;

                    uint32_t a0 = ( w       & 0x88888888u) | 0x22222222u;
                    uint32_t a1 = ((w << 1) & 0x88888888u) | 0x22222222u;
                    uint32_t a2 = ((w << 2) & 0x88888888u) | 0x22222222u;
                    uint32_t a3 = ((w << 3) & 0x88888888u) | 0x22222222u;
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        mma_sm120_nvfp4_m16n8k64_v3(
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
            for (int rn = 0; rn < RN; ++rn) {
                #pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    dst_p4[(size_t)(rn * NB + nb) * THREADS + tid] = make_float4(
                        acc[rn][nb][0] * ar_lo[rn], acc[rn][nb][1] * ar_lo[rn],
                        acc[rn][nb][2] * ar_hi[rn], acc[rn][nb][3] * ar_hi[rn]);
                }
            }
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
                    for (int rn = 0; rn < RN; ++rn) {
                        #pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            float4 v = __ldcg(&src_p4[(size_t)(rn * NB + nb) * THREADS + tid]);
                            acc[rn][nb][0] += v.x; acc[rn][nb][1] += v.y;
                            acc[rn][nb][2] += v.z; acc[rn][nb][3] += v.w;
                        }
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
                            float rw0 = s_rw[m_blk + t0];
                            float rw1 = s_rw[m_blk + t1];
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

template <int N_T, int M_T, int WARPS_N, int WARPS_M, bool SORTED_OUT, bool FUSE_RELU2>
static void launch_sm120_v3_streamk_a4(
    const uint4 *W_a4, const uint32_t *S_a4, const float *alpha_row,
    const uint8_t *X_fp4, const uint8_t *X_sf,
    const int32_t *tile_expert, const int32_t *tile_row_start, const int32_t *tile_row_count,
    const int32_t *num_active_tiles, const int32_t *sorted_ids, const float *rw,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int N, int K, int num_ctas, int enable_sk, cudaStream_t st
) {
    constexpr int THREADS = WARPS_N * WARPS_M * 32;
    bifp4_moe_v3_streamk_sm120_a4_kernel<N_T, M_T, WARPS_N, WARPS_M, SORTED_OUT, FUSE_RELU2>
        <<<num_ctas, THREADS, 0, st>>>(
            W_a4, S_a4, alpha_row,
            reinterpret_cast<const uint4*>(X_fp4), reinterpret_cast<const uint4*>(X_sf),
            tile_expert, tile_row_start, tile_row_count, num_active_tiles,
            sorted_ids, rw, Y_bf16, sk_partials, tile_counters, N, K, enable_sk);
}

#endif // SUBFP4_ARCH_SM120

// =============================================================================
// PART 2: Datacenter Blackwell (`sm_103a`, B300) Zero-Spill Persistent Stream-K MoE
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
        "{\n\t.reg .pred P1;\n\tLAB_V3_SW:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 10000000;\n\t"
        "@!P1 bra LAB_V3_SW;\n\t}\n" :: "r"(addr), "r"(parity));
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

__device__ __forceinline__ void unpack_bi32_to_bf16_tmem16_v3(uint32_t W, uint32_t s_bf2, uint32_t tmem_addr) {
    uint32_t r[16];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t S = W << k;
        r[k * 4 + 0] = s_bf2 ^ (((S & 0x00000008u) << 12) | ((S & 0x00000080u) << 24));
        r[k * 4 + 1] = s_bf2 ^ (((S & 0x00000800u) <<  4) | ((S & 0x00008000u) << 16));
        r[k * 4 + 2] = s_bf2 ^ (((S & 0x00080000u) >>  4) | ((S & 0x00800000u) <<  8));
        r[k * 4 + 3] = s_bf2 ^ (((S & 0x08000000u) >> 12) |  (S & 0x80000000u));
    }
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
        "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
        :: "r"(tmem_addr),
           "r"(r[0]),"r"(r[1]),"r"(r[2]),"r"(r[3]),"r"(r[4]),"r"(r[5]),"r"(r[6]),"r"(r[7]),
           "r"(r[8]),"r"(r[9]),"r"(r[10]),"r"(r[11]),"r"(r[12]),"r"(r[13]),"r"(r[14]),"r"(r[15]));
}

// 2A. 1-Pass Coalesced `STG.128` Grouped/Dynamic BF16 -> NVFP4 + Per-Tile TMA `SFB_swiz`
//     Grid: (max_tiles, K/256, SFB_BLKS) — 2 KB SMEM (16 CTAs/SM), 100%-coalesced uint4 SFB write!
template <int N_T, bool IS_GATHER>
__global__ void quant_nvfp4_grouped_tile_swiz_v3_kernel(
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
    constexpr int N_WARPS  = 4;
    __shared__ uint32_t sm_sfb[4][128];

    int num_k256 = K >> 8;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    // 1 single coalesced 16B zero per thread (4 cycles to zero entire 2 KB SFB tile!)
    reinterpret_cast<uint4*>(sm_sfb)[tid] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
    int row_count = tile_row_count ? tile_row_count[bt] : N_T;
    int sb_row0   = sb * 128;
    int rows_sb   = min(128, max(0, row_count - sb_row0));

    int ksub = lane >> 3;
    bool is_sf_lane = ((lane & 7) == 0);

    for (int r = wid; r < rows_sb; r += N_WARPS) {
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

            uint8_t p0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(fminf(fmaxf(f01.x * inv, -6.0f), 6.0f), fminf(fmaxf(f01.y * inv, -6.0f), 6.0f)), __NV_E2M1, cudaRoundNearest));
            uint8_t p1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(fminf(fmaxf(f23.x * inv, -6.0f), 6.0f), fminf(fmaxf(f23.y * inv, -6.0f), 6.0f)), __NV_E2M1, cudaRoundNearest));
            uint8_t p2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(fminf(fmaxf(f45.x * inv, -6.0f), 6.0f), fminf(fmaxf(f45.y * inv, -6.0f), 6.0f)), __NV_E2M1, cudaRoundNearest));
            uint8_t p3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(fminf(fmaxf(f67.x * inv, -6.0f), 6.0f), fminf(fmaxf(f67.y * inv, -6.0f), 6.0f)), __NV_E2M1, cudaRoundNearest));
            reinterpret_cast<uint32_t*>(X_fp4 + (size_t)dst_slot * (K >> 1) + (size_t)ks * 128)[lane] =
                static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 8) |
                (static_cast<uint32_t>(p2) << 16) | (static_cast<uint32_t>(p3) << 24);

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

// =============================================================================
// 2B. Zero-Spill TMA-Weight-Pipelined Persistent Stream-K `2SM` `SM103_MXF4_ULTRA` (`K=96`) `BiFP4-A4` MoE
//     - `TMA_WID` bulk-loads BOTH `B_smem + SFB_smem` AND `W_raw (4KB) + S_raw (256B)` across tile boundaries!
//     - 6-7 stages in flight across 148 CTAs = `3.8-4.4 MB` HBM3e weight concurrency (saturates 8 TB/s!)
//     - 4 Unpack Warps read `W_raw` from SMEM in ~35 cycles (0% long_scoreboard stall, 320 threads = 0 spills!)
//     - Dedicated 4-warp 0-BC `STG.128` epilogue with branch-free fast path when `routing_weights == nullptr`!
// =============================================================================
template <int N_T, bool USE_K96, bool SORTED_OUT, bool FUSE_RELU2>
__global__ __cluster_dims__(2, 1, 1)
void __launch_bounds__(320, 1)
bifp4_moe_v3_streamk_2sm_ultra_kernel(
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
    constexpr int STAGES     = (N_T == 256) ? 4 : ((N_T >= 64) ? 6 : 7);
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
    constexpr size_t SFA_SMEM_OFF = W_RAW_OFF    + STAGES * 4096;
    constexpr size_t SFB_SMEM_OFF = SFA_SMEM_OFF + STAGES * 1024;
    constexpr size_t S_RAW_OFF    = SFB_SMEM_OFF + STAGES * SFB_BLKS * 2048;
    constexpr size_t EPI_SMEM_OFF = (S_RAW_OFF   + STAGES * 256 + 255) & ~size_t(255);

    auto A_smem   = reinterpret_cast<uint4(*)[128][8]>(smem_base + A_SMEM_OFF);
    auto B_smem   = reinterpret_cast<uint4(*)[B_HALF][8]>(smem_base + B_SMEM_OFF);
    auto W_raw    = reinterpret_cast<uint4(*)[2][128]>(smem_base + W_RAW_OFF);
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
                constexpr uint32_t W_TX = 4096u + 256u;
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
                    const uint4   *W_nt = W_tc       + exp_nt * 128;
                    const uint8_t *S_nt = S_ue4m3_tc + exp_nt * 128;

                    for (int ks = k_beg; ks < k_end; ++ks, ++gstep) {
                        if (gstep >= STAGES) mbar_wait_sleep(&mbar_ab_empty[s], p_ab);
                        // Fire Weight+Scale TMA AND Activation+SFB TMA concurrently!
                        mbar_arrive_expect_tx(&mbar_tma_w[s], W_TX);
                        tma_load_1d(W_raw[s], W_nt + (size_t)ks * 256, 4096u, &mbar_tma_w[s]);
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
            // 4 Unpack Warps (tid = 0..127): ZERO global loads! Pure SMEM -> SMEM unpack at ~35 cyc/stage!
            int total_k_steps = 0;
            while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                total_k_steps += (k_end - k_beg);
            }
            uint32_t row_sw = static_cast<uint32_t>(tid) & 7u;
            int s = 0;
            uint32_t p_w = 0u;
            for (int step = 0; step < total_k_steps; ++step) {
                mbar_wait_sleep(&mbar_tma_w[s], p_w);
                uint4 wa = W_raw[s][0][tid];
                uint4 wb = W_raw[s][1][tid];
                uint32_t s0 = static_cast<uint32_t>(S_raw[s][0][tid]) * 0x01010101u;
                uint32_t s1 = static_cast<uint32_t>(S_raw[s][1][tid]) * 0x01010101u;
                #define STS_BI_V3_TMA(U, C) do { \
                    A_smem[s][tid][(C) ^ row_sw] = make_uint4( \
                        ( (U)       & 0x88888888u) | 0x22222222u, \
                        (((U) << 1) & 0x88888888u) | 0x22222222u, \
                        (((U) << 2) & 0x88888888u) | 0x22222222u, \
                        (((U) << 3) & 0x88888888u) | 0x22222222u); \
                } while(0)
                STS_BI_V3_TMA(wa.x, 0); STS_BI_V3_TMA(wa.y, 1); STS_BI_V3_TMA(wa.z, 2); STS_BI_V3_TMA(wa.w, 3);
                STS_BI_V3_TMA(wb.x, 4); STS_BI_V3_TMA(wb.y, 5); STS_BI_V3_TMA(wb.z, 6); STS_BI_V3_TMA(wb.w, 7);
                #undef STS_BI_V3_TMA
                SFA_smem[s][0][tid] = s0;
                SFA_smem[s][1][tid] = s1;
                asm volatile("fence.proxy.async.shared::cta;");
                __syncwarp();
                if (cute::elect_one_sync()) mbar_arrive_cluster(&mbar_a_full[s], 0);
                if (++s == STAGES) { s = 0; p_w ^= 1u; }
            }
        } else {
            // 4 Epilogue Warps (e_tid = 0..127)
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
                            if (!has_rw) {
                                #pragma unroll
                                for (int i = 0; i < EPI_LD; i += 2) {
                                    float v0 = vals[i]     * ar;
                                    float v1 = vals[i + 1] * ar;
                                    if constexpr (FUSE_RELU2) {
                                        float r0 = fmaxf(v0, 0.0f); v0 = r0 * r0;
                                        float r1 = fmaxf(v1, 0.0f); v1 = r1 * r1;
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
                            } else {
                                #pragma unroll
                                for (int i = 0; i < EPI_LD; i += 2) {
                                    float v0 = vals[i]     * ar;
                                    float v1 = vals[i + 1] * ar;
                                    if constexpr (FUSE_RELU2) {
                                        float r0 = fmaxf(v0, 0.0f); v0 = r0 * r0;
                                        float r1 = fmaxf(v1, 0.0f); v1 = r1 * r1;
                                    }
                                    v0 *= s_epi_rw[sub + i];
                                    v1 *= s_epi_rw[sub + i + 1];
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
                        }
                        asm volatile("bar.sync 2, 128;");
                        #pragma unroll
                        for (int p = 0; p < (EPI_ROWS / 8); ++p) {
                            int ci = p * 8 + epi_c0;
                            if (ci < rem_in_half) {
                                int c_abs = c_half + ci;
                                int out_r = SORTED_OUT ? (row_start + c_abs) : sorted_token_ids[row_start + c_abs];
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
                            for (int i = 0; i < EPI_LD; ++i) {
                                if (c0 + i < row_count) dst_p[(c0 + i) * 128] = vals[i] * ar;
                            }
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
                                    for (int j = 0; j < 8; ++j) {
                                        if (sub + j < blk_cnt) acc8[j] += __ldcg(&sp[j * 128]);
                                    }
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

// =============================================================================
// 2C. 4-CTA/SM (`592` Resident CTAs!) TMA-Weight-Pipelined Persistent Stream-K `1SM` `TS`-mode `tcgen05` `A4` MoE
//     - `TMA_WID` bulk-loads `W_raw + S_raw + B_smem + SFB_smem` (`4` stages × `592` CTAs = `10 MB` in flight!)
//     - Cross-tile TMA weight prefetch hides HBM3e latency across tile boundaries!
//     - `TMEM_COLS = 128` for `N_T <= 32` (<= 45 KB SMEM -> 4 CTAs/SM = `592` CTAs!)
// =============================================================================
template <int N_T, bool SORTED_OUT, bool FUSE_RELU2>
__global__ void __launch_bounds__(192, (N_T <= 32) ? 4 : 2)
bifp4_moe_v3_streamk_1sm_ts_a4_kernel(
    const uint4 * __restrict__ W_tc,
    const uint8_t * __restrict__ S_ue4m3_tc,
    const float * __restrict__ alpha_row,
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
    constexpr int TMA_STAGES  = 4;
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
    constexpr size_t SFB_SMEM_OFF = W_RAW_OFF    + TMA_STAGES * 4096;
    constexpr size_t SFA_SMEM_OFF = SFB_SMEM_OFF + TMA_STAGES * 4 * 128 * sizeof(uint32_t);
    constexpr size_t S_RAW_OFF    = SFA_SMEM_OFF + TMEM_STAGES * 2 * 128 * sizeof(uint32_t);
    constexpr size_t EPI_SMEM_OFF = (S_RAW_OFF   + TMA_STAGES * 256 + 255) & ~size_t(255);

    auto B_smem   = reinterpret_cast<uint4(*)[2][N_T][4]>(smem_base + B_SMEM_OFF);
    auto W_raw    = reinterpret_cast<uint4(*)[2][128]>(smem_base + W_RAW_OFF);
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
                constexpr uint32_t TX_BYTES = static_cast<uint32_t>(N_T) * 128u + 2048u + 4096u + 256u;
                int r = 0, gstep = 0;
                uint32_t p_emp = 0u;
                while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
                    int bt = t_idx / num_nt;
                    int nt = t_idx % num_nt;
                    int expert_id = tile_expert[bt];
                    int row_start = tile_row_start ? tile_row_start[bt] : (bt * N_T);
                    size_t exp_nt = ((size_t)expert_id * num_nt + nt) * num_g;
                    const uint4   *W_nt = W_tc       + exp_nt * 128;
                    const uint8_t *S_nt = S_ue4m3_tc + exp_nt * 128;
                    for (int ks = k_beg; ks < k_end; ++ks, ++gstep) {
                        if (gstep >= TMA_STAGES) {
                            mbar_wait_sleep(&mbar_w_empty[r], p_emp);
                            mbar_wait_sleep(&mbar_b_empty[r], p_emp);
                        }
                        int g0 = ks * 2;
                        mbar_arrive_expect_tx(&mbar_tma_full[r], TX_BYTES);
                        tma_load_1d(W_raw[r], W_nt + (size_t)ks * 256, 4096u, &mbar_tma_full[r]);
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
                        // mbar_a_full[s] guarantees BOTH TMEM A[s] AND TMA B_smem[r]/SFB_smem[r] are complete!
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
            // Warps 0..3 (tid = 0..127): Zero global loads! Unpack TMA W_raw -> TMEM + epilogue!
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

                    uint4 w0 = W_raw[r][0][tid];
                    uint4 w1 = W_raw[r][1][tid];
                    uint32_t s0 = static_cast<uint32_t>(S_raw[r][0][tid]) * 0x01010101u;
                    uint32_t s1 = static_cast<uint32_t>(S_raw[r][1][tid]) * 0x01010101u;

                    uint32_t ta = (tmem_base + A_BASE + s * 32) + row_off;
                    #define STREAM_TS_ST8(U0, U1, OFF) do { \
                        uint32_t a0 = ( (U0)       & 0x88888888u) | 0x22222222u; \
                        uint32_t a1 = (((U0) << 1) & 0x88888888u) | 0x22222222u; \
                        uint32_t a2 = (((U0) << 2) & 0x88888888u) | 0x22222222u; \
                        uint32_t a3 = (((U0) << 3) & 0x88888888u) | 0x22222222u; \
                        uint32_t a4 = ( (U1)       & 0x88888888u) | 0x22222222u; \
                        uint32_t a5 = (((U1) << 1) & 0x88888888u) | 0x22222222u; \
                        uint32_t a6 = (((U1) << 2) & 0x88888888u) | 0x22222222u; \
                        uint32_t a7 = (((U1) << 3) & 0x88888888u) | 0x22222222u; \
                        asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" \
                            :: "r"(ta + (OFF)), "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)); \
                    } while(0)
                    STREAM_TS_ST8(w0.x, w0.y,  0);
                    STREAM_TS_ST8(w0.z, w0.w,  8);
                    STREAM_TS_ST8(w1.x, w1.y, 16);
                    STREAM_TS_ST8(w1.z, w1.w, 24);
                    #undef STREAM_TS_ST8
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

                // Wait for MMA tile completion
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
                            if (!has_rw) {
                                #pragma unroll
                                for (int i = 0; i < 32; i += 2) {
                                    float v0 = vals[i]     * ar;
                                    float v1 = vals[i + 1] * ar;
                                    if constexpr (FUSE_RELU2) {
                                        float r0 = fmaxf(v0, 0.0f); v0 = r0 * r0;
                                        float r1 = fmaxf(v1, 0.0f); v1 = r1 * r1;
                                    }
                                    uint16_t b_ev = __bfloat16_as_ushort(__float2bfloat16(v0));
                                    uint16_t b_od = __bfloat16_as_ushort(__float2bfloat16(v1));
                                    uint16_t p_ev = __shfl_xor_sync(0xFFFFFFFFu, b_ev, 1);
                                    uint16_t p_od = __shfl_xor_sync(0xFFFFFFFFu, b_od, 1);
                                    uint32_t packed = is_odd
                                        ? (static_cast<uint32_t>(p_od) | (static_cast<uint32_t>(b_od) << 16))
                                        : (static_cast<uint32_t>(b_ev) | (static_cast<uint32_t>(p_ev) << 16));
                                    EPI_u32[i + is_odd][col_u32_my] = packed;
                                }
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 32; i += 2) {
                                    float v0 = vals[i]     * ar;
                                    float v1 = vals[i + 1] * ar;
                                    if constexpr (FUSE_RELU2) {
                                        float r0 = fmaxf(v0, 0.0f); v0 = r0 * r0;
                                        float r1 = fmaxf(v1, 0.0f); v1 = r1 * r1;
                                    }
                                    v0 *= s_1sm_rw[i];
                                    v1 *= s_1sm_rw[i + 1];
                                    uint16_t b_ev = __bfloat16_as_ushort(__float2bfloat16(v0));
                                    uint16_t b_od = __bfloat16_as_ushort(__float2bfloat16(v1));
                                    uint16_t p_ev = __shfl_xor_sync(0xFFFFFFFFu, b_ev, 1);
                                    uint16_t p_od = __shfl_xor_sync(0xFFFFFFFFu, b_od, 1);
                                    uint32_t packed = is_odd
                                        ? (static_cast<uint32_t>(p_od) | (static_cast<uint32_t>(b_od) << 16))
                                        : (static_cast<uint32_t>(b_ev) | (static_cast<uint32_t>(p_ev) << 16));
                                    EPI_u32[i + is_odd][col_u32_my] = packed;
                                }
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
                            for (int i = 0; i < LD_CHUNK; ++i) {
                                if (c0 + i < row_count) dst_p[(c0 + i) * 128] = vals[i] * ar;
                            }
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
                                for (int j = 0; j < 4; ++j) {
                                    if (c + j < row_count) s4[j] += __ldcg(&sp[j * 128]);
                                }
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

// =============================================================================
// 2D. Persistent Stream-K `2SM` Lossless `BF16` (`W1A16` / `A8`) `tcgen05` MoE
// =============================================================================
template <int N_T, bool SORTED_OUT, bool FUSE_RELU2>
__global__ __cluster_dims__(2, 1, 1)
void __launch_bounds__(320, 1)
bifp4_moe_v3_streamk_2sm_bf16_kernel(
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
                const uint4  *W_nt = W_tc     + exp_nt * 128 + tid;
                const __half *S_nt = S_f16_tc + exp_nt * 128 + tid;
                for (int g = g_beg; g < g_end; ++g) {
                    uint16_t s_bf = __bfloat16_as_ushort(__float2bfloat16(__half2float(__ldg(S_nt + (size_t)g * 128))));
                    uint32_t s_bf2 = static_cast<uint32_t>(s_bf) | (static_cast<uint32_t>(s_bf) << 16);
                    uint4 w = __ldg(W_nt + (size_t)g * 128);

                    if (step >= A_STAGES) mbar_wait_sleep(&mbar_a_empty[s], p_emp);
                    uint32_t ta0 = (tmem_base + 256 + s * 32) + row_off;
                    unpack_bi32_to_bf16_tmem16_v3(w.x, s_bf2, ta0 + 0);
                    unpack_bi32_to_bf16_tmem16_v3(w.y, s_bf2, ta0 + 16);
                    asm volatile("tcgen05.wait::st.sync.aligned;\n\ttcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (cute::elect_one_sync()) mbar_arrive_cluster(&mbar_a_full[s], 0);
                    if (++s == A_STAGES) { s = 0; if (step >= A_STAGES) p_emp ^= 1u; }
                    ++step;

                    if (step >= A_STAGES) mbar_wait_sleep(&mbar_a_empty[s], p_emp);
                    uint32_t ta1 = (tmem_base + 256 + s * 32) + row_off;
                    unpack_bi32_to_bf16_tmem16_v3(w.z, s_bf2, ta1 + 0);
                    unpack_bi32_to_bf16_tmem16_v3(w.w, s_bf2, ta1 + 16);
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
                            for (int i = 0; i < EPI_LD; ++i) {
                                if (c0 + i < row_count) dst_p[(c0 + i) * 128] = vals[i];
                            }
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
                            float s4[4] = {0.f,0.f,0.f,0.f};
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

static inline void make_tmap_2d_u8_v3(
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
        fprintf(stderr, "[SubFP4-v3] cuTensorMapEncodeTiled failed: err=%d (W=%llu H=%llu box=%ux%u)\n",
                (int)r, (unsigned long long)width_bytes, (unsigned long long)height_rows, box_w, box_h);
    }
}

template <int N_T, bool USE_K96, bool SORTED_OUT, bool FUSE_RELU2>
static void launch_sm103_2sm_ultra(
    const uint4 *W_tc, const uint8_t *S_ue, const float *alpha_row,
    const uint8_t *X_fp4, const uint32_t *SFB_swiz_tile, int M_rows,
    const int32_t *tile_expert, const int32_t *tile_row_start, const int32_t *tile_row_count,
    const int32_t *num_active_tiles, const int32_t *sorted_ids, const float *rw,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int N, int K, int num_clusters, int enable_sk, cudaStream_t st
) {
    constexpr int B_HALF     = N_T / 2;
    constexpr int SFB_BLKS   = (N_T == 256) ? 2 : 1;
    constexpr int STAGES     = (N_T == 256) ? 4 : ((N_T >= 64) ? 6 : 7);
    constexpr int EPI_HALVES = (N_T >= 128) ? 2 : 1;
    constexpr int EPI_ROWS   = N_T / EPI_HALVES;
    constexpr size_t SMEM    = STAGES * (16384 + B_HALF * 128 + 4096 + 1024 + SFB_BLKS * 2048 + 256) + EPI_ROWS * 256 + 1280;

    CUtensorMap tm;
    make_tmap_2d_u8_v3(&tm, X_fp4, static_cast<uint64_t>(K / 2), static_cast<uint64_t>(M_rows), 128, B_HALF, CU_TENSOR_MAP_SWIZZLE_128B);

    auto fn = bifp4_moe_v3_streamk_2sm_ultra_kernel<N_T, USE_K96, SORTED_OUT, FUSE_RELU2>;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cfg = true;
    }
    fn<<<num_clusters * 2, 320, SMEM, st>>>(
        W_tc, S_ue, alpha_row, tm, SFB_swiz_tile,
        tile_expert, tile_row_start, tile_row_count, num_active_tiles,
        sorted_ids, rw, Y_bf16, sk_partials, tile_counters, N, K, num_clusters, enable_sk);
}

template <int N_T, bool SORTED_OUT, bool FUSE_RELU2>
static void launch_sm103_1sm_ts_a4(
    const uint4 *W_tc, const uint8_t *S_ue, const float *alpha_row,
    const uint8_t *X_fp4, const uint32_t *SFB_swiz_tile, int M_rows,
    const int32_t *tile_expert, const int32_t *tile_row_start, const int32_t *tile_row_count,
    const int32_t *num_active_tiles, const int32_t *sorted_ids, const float *rw,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int N, int K, int num_ctas, int enable_sk, cudaStream_t st
) {
    constexpr int TMA_STAGES  = 4;
    constexpr int TMEM_STAGES = 2;
    constexpr size_t EPI_BYTES = (N_T >= 32) ? (32 * 256 + 256) : 0;
    constexpr size_t SMEM = TMA_STAGES * (N_T * 128 + 4096 + 2048 + 256) + TMEM_STAGES * 1024 + EPI_BYTES + 512;
    CUtensorMap tm;
    make_tmap_2d_u8_v3(&tm, X_fp4, static_cast<uint64_t>(K / 2), static_cast<uint64_t>(M_rows), 64, N_T, CU_TENSOR_MAP_SWIZZLE_64B);
    auto fn = bifp4_moe_v3_streamk_1sm_ts_a4_kernel<N_T, SORTED_OUT, FUSE_RELU2>;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if constexpr (SMEM > 48 * 1024)
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cfg = true;
    }
    fn<<<num_ctas, 192, SMEM, st>>>(
        W_tc, S_ue, alpha_row, tm, SFB_swiz_tile,
        tile_expert, tile_row_start, tile_row_count, num_active_tiles,
        sorted_ids, rw, Y_bf16, sk_partials, tile_counters, N, K, enable_sk);
}

template <int N_T, bool SORTED_OUT, bool FUSE_RELU2>
static void launch_sm103_2sm_bf16(
    const uint4 *W_tc, const __half *S_f16,
    const __nv_bfloat16 *X_bf16, int M_rows,
    const int32_t *tile_expert, const int32_t *tile_row_start, const int32_t *tile_row_count,
    const int32_t *num_active_tiles, const int32_t *sorted_ids, const float *rw,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int N, int K, int num_clusters, int enable_sk, cudaStream_t st
) {
    constexpr int B_HALF     = N_T / 2;
    constexpr int EPI_HALVES = (N_T >= 128) ? 2 : 1;
    constexpr int EPI_ROWS   = N_T / EPI_HALVES;
    constexpr size_t SMEM    = 6 * B_HALF * 128 + EPI_ROWS * 256 + 1024;
    CUtensorMap tm;
    make_tmap_2d_u8_v3(&tm, X_bf16, static_cast<uint64_t>(K * 2), static_cast<uint64_t>(M_rows), 128, B_HALF, CU_TENSOR_MAP_SWIZZLE_128B);
    auto fn = bifp4_moe_v3_streamk_2sm_bf16_kernel<N_T, SORTED_OUT, FUSE_RELU2>;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cfg = true;
    }
    fn<<<num_clusters * 2, 320, SMEM, st>>>(
        W_tc, S_f16, tm, tile_expert, tile_row_start, tile_row_count, num_active_tiles,
        sorted_ids, rw, Y_bf16, sk_partials, tile_counters, N, K, num_clusters, enable_sk);
}

#endif // SUBFP4_ARCH_SM103

} // namespace sf4v3

// =============================================================================
// C ABI Exports
// =============================================================================
extern "C" {

void subfp4_v3_build_grouped_tiles(
    const void *expert_offs, void *tile_expert, void *tile_row_start,
    void *tile_row_count, void *num_active_tiles, int E, int M_T, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    sf4v3::build_grouped_tiles_from_offsets_kernel<<<1, 256, 0, st>>>(
        reinterpret_cast<const int32_t*>(expert_offs),
        reinterpret_cast<int32_t*>(tile_expert),
        reinterpret_cast<int32_t*>(tile_row_start),
        reinterpret_cast<int32_t*>(tile_row_count),
        reinterpret_cast<int32_t*>(num_active_tiles), E, M_T);
}

#ifdef SUBFP4_ARCH_SM120

void subfp4_v3_quant_nvfp4_sm120(
    const void *X_bf16, void *X_fp4, void *X_sf, int M, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    size_t total_threads = (size_t)M * (K >> 4);
    int grid = static_cast<int>((total_threads + 255) / 256);
    sf4v3::quant_bf16_to_nvfp4_vec_sm120_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        reinterpret_cast<uint8_t*>(X_fp4),
        reinterpret_cast<uint8_t*>(X_sf), M, K);
}

void subfp4_v3_moe_gather_quant_nvfp4_sm120(
    const void *X_bf16, const void *sorted_ids, const void *num_active_blocks,
    void *X_out_fp4, void *X_out_sf, int max_slots, int M_T, int top_k_div, int K, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    sf4v3::moe_gather_quant_nvfp4_vec_sm120_kernel<<<max_slots, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        reinterpret_cast<const int32_t*>(sorted_ids),
        reinterpret_cast<const int32_t*>(num_active_blocks),
        reinterpret_cast<uint8_t*>(X_out_fp4),
        reinterpret_cast<uint8_t*>(X_out_sf), M_T, top_k_div, K);
}

void bifp4_moe_v3_streamk_sm120_a4(
    const void *W_a4, const void *S_a4, const void *alpha_row,
    const void *X_fp4, const void *X_sf,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int M_T, int sorted_out, int fuse_relu2, int num_ctas, int enable_sk, void *stream_p
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_p);
    auto w   = reinterpret_cast<const uint4*>(W_a4);
    auto s   = reinterpret_cast<const uint32_t*>(S_a4);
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

    auto dispatch_flags = [&](auto n_tag, auto m_tag, auto wn_tag, auto wm_tag) {
        constexpr int NT = decltype(n_tag)::value;
        constexpr int MT = decltype(m_tag)::value;
        constexpr int WN = decltype(wn_tag)::value;
        constexpr int WM = decltype(wm_tag)::value;
        if (sorted_out) {
            if (fuse_relu2) sf4v3::launch_sm120_v3_streamk_a4<NT, MT, WN, WM, true,  true >(w, s, al, x4, xs, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4v3::launch_sm120_v3_streamk_a4<NT, MT, WN, WM, true,  false>(w, s, al, x4, xs, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        } else {
            if (fuse_relu2) sf4v3::launch_sm120_v3_streamk_a4<NT, MT, WN, WM, false, true >(w, s, al, x4, xs, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4v3::launch_sm120_v3_streamk_a4<NT, MT, WN, WM, false, false>(w, s, al, x4, xs, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        }
    };

    // All active tiles (64x8, 64x16, 128x32, 128x64) compile with 0 spills! (128x32 beat 128x128 across all B<=2048)
    if (M_T >= 64 && (N % 128 == 0))         dispatch_flags(std::integral_constant<int,128>{}, std::integral_constant<int, 64>{}, std::integral_constant<int,4>{}, std::integral_constant<int,2>{});
    else if (M_T == 32 && (N % 128 == 0))    dispatch_flags(std::integral_constant<int,128>{}, std::integral_constant<int, 32>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
    else if (M_T == 16)                      dispatch_flags(std::integral_constant<int, 64>{}, std::integral_constant<int, 16>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
    else                                     dispatch_flags(std::integral_constant<int, 64>{}, std::integral_constant<int,  8>{}, std::integral_constant<int,4>{}, std::integral_constant<int,1>{});
}

#endif // SUBFP4_ARCH_SM120

#ifdef SUBFP4_ARCH_SM103

void subfp4_v3_quant_nvfp4_grouped_swiz_sm103(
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
            sf4v3::quant_nvfp4_grouped_tile_swiz_v3_kernel<NT, true><<<grid, 128, 0, st>>>(
                reinterpret_cast<const __nv_bfloat16*>(X_bf16),
                reinterpret_cast<const int32_t*>(tile_row_start),
                reinterpret_cast<const int32_t*>(tile_row_count),
                reinterpret_cast<const int32_t*>(num_active_tiles),
                reinterpret_cast<const int32_t*>(sorted_ids),
                reinterpret_cast<uint8_t*>(X_fp4),
                reinterpret_cast<uint32_t*>(SFB_swiz_tile), top_k_div, K);
        } else {
            sf4v3::quant_nvfp4_grouped_tile_swiz_v3_kernel<NT, false><<<grid, 128, 0, st>>>(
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

void bifp4_moe_v3_streamk_2sm_ultra_sm103(
    const void *W_tc, const void *S_ue, const void *alpha_row,
    const void *X_fp4, const void *SFB_swiz_tile, int M_rows,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *num_active_tiles, const void *sorted_ids, const void *rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int N, int K, int N_T, int u_warps, int use_k96, int sorted_out, int fuse_relu2, int num_clusters, int enable_sk, void *stream_p
) {
    (void)u_warps;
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
            if (fuse_relu2) sf4v3::launch_sm103_2sm_ultra<NT, K96, true,  true >(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
            else            sf4v3::launch_sm103_2sm_ultra<NT, K96, true,  false>(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
        } else {
            if (fuse_relu2) sf4v3::launch_sm103_2sm_ultra<NT, K96, false, true >(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
            else            sf4v3::launch_sm103_2sm_ultra<NT, K96, false, false>(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
        }
    };

    if (N_T == 256)      { if (use_k96) run_nt(std::integral_constant<int,256>{}, std::true_type{}); else run_nt(std::integral_constant<int,256>{}, std::false_type{}); }
    else if (N_T == 128) { if (use_k96) run_nt(std::integral_constant<int,128>{}, std::true_type{}); else run_nt(std::integral_constant<int,128>{}, std::false_type{}); }
    else if (N_T == 64)  { if (use_k96) run_nt(std::integral_constant<int, 64>{}, std::true_type{}); else run_nt(std::integral_constant<int, 64>{}, std::false_type{}); }
    else if (N_T == 32)  { if (use_k96) run_nt(std::integral_constant<int, 32>{}, std::true_type{}); else run_nt(std::integral_constant<int, 32>{}, std::false_type{}); }
    else                 { run_nt(std::integral_constant<int, 16>{}, std::false_type{}); }
}

void bifp4_moe_v3_streamk_1sm_a4_sm103(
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
            if (fuse_relu2) sf4v3::launch_sm103_1sm_ts_a4<NT, true,  true >(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4v3::launch_sm103_1sm_ts_a4<NT, true,  false>(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        } else {
            if (fuse_relu2) sf4v3::launch_sm103_1sm_ts_a4<NT, false, true >(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
            else            sf4v3::launch_sm103_1sm_ts_a4<NT, false, false>(w, s, al, x4, sfb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_ctas, enable_sk, st);
        }
    };
    if (N_T == 64)       run_1sm(std::integral_constant<int,  64>{});
    else if (N_T == 32)  run_1sm(std::integral_constant<int,  32>{});
    else if (N_T == 16)  run_1sm(std::integral_constant<int,  16>{});
    else                 run_1sm(std::integral_constant<int,   8>{});
}

void bifp4_moe_v3_streamk_2sm_bf16_sm103(
    const void *W_tc, const void *S_f16,
    const void *X_bf16, int M_rows,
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

    auto run_bf = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        if (sorted_out) {
            if (fuse_relu2) sf4v3::launch_sm103_2sm_bf16<NT, true,  true >(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
            else            sf4v3::launch_sm103_2sm_bf16<NT, true,  false>(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
        } else {
            if (fuse_relu2) sf4v3::launch_sm103_2sm_bf16<NT, false, true >(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
            else            sf4v3::launch_sm103_2sm_bf16<NT, false, false>(w, s, xb, M_rows, te, trs, trc, nat, sid, rwp, y, skp, ctr, N, K, num_clusters, enable_sk, st);
        }
    };
    if (N_T == 256)      run_bf(std::integral_constant<int, 256>{});
    else if (N_T == 128) run_bf(std::integral_constant<int, 128>{});
    else if (N_T == 64)  run_bf(std::integral_constant<int,  64>{});
    else                 run_bf(std::integral_constant<int,  32>{});
}

#endif // SUBFP4_ARCH_SM103

} // extern "C"
