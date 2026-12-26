/*
 * SubFP4-SM103: Zero-SMEM-Staging `TMEM-A` (`TS` Mode) Blackwell Data-Center Kernels (`B300`, `sm_103a`)
 * ======================================================================================================
 * Unified Blackwell `sm_103a` (`B300`, 148 SMs, 8.0 TB/s HBM3e) `tcgen05` engine:
 *   1. `BiFP4-A4` (`1-Bit W1A4-FP4`, 1.0625 bpw — 4.0x fewer weight bytes than NVFP4!):
 *      4-stage 4 KB TMA weight ring -> 1-shift+1-LOP3 register unpack (Z3 Theorem T6) ->
 *      Zero-SMEM `TMEM-A` streaming `4x tcgen05.st.32x32b.x8` -> `tcgen05.mma.kind::mxf4nvf4`.
 *   2. `BiFP4-A8` (`1-Bit W1A8-FP8`, 1.125 bpw — 4-stage 2 KB TMA ring -> `tcgen05.mma.kind::f8f6f4`).
 *   3. `TriFP4-A4` (`1.58-Bit W2A4-FP4`, 2.0625 bpw — proven Zero-SMEM `TMEM-A` v8 kernel!).
 *   4. `TriFP4-A8` (`1.58-Bit W2A8-FP8`, 2.125 bpw — 2D-TMA swizzled `tcgen05.mma.kind::f8f6f4`).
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

#include <cute/arch/mma_sm100_umma.hpp>
#include <cute/arch/mma_sm100_desc.hpp>

using namespace cute;

// =============================================================================
// UMMA Descriptors + 1D/2D Hardware TMA + Hardware-Sleep Mbarrier Primitives
// =============================================================================
__device__ __forceinline__ uint64_t make_desc_noswizzle(const void *ptr, uint32_t sbo_16b, uint32_t lbo_16b) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    UMMA::SmemDescriptor d;
    d.desc_ = 0;
    d.start_address_       = (addr >> 4) & 0x3FFFu;
    d.leading_byte_offset_ = lbo_16b & 0x3FFFu;
    d.stride_byte_offset_  = sbo_16b & 0x3FFFu;
    d.version_             = 1;
    d.layout_type_         = static_cast<uint8_t>(UMMA::LayoutType::SWIZZLE_NONE);
    return d.desc_;
}

__device__ __forceinline__ uint64_t make_desc_swizzle64(const void *ptr, uint32_t byte_off) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr)) + byte_off;
    UMMA::SmemDescriptor d;
    d.desc_ = 0;
    d.start_address_       = (addr >> 4) & 0x3FFFu;
    d.leading_byte_offset_ = 1;
    d.stride_byte_offset_  = 32;
    d.version_             = 1;
    d.layout_type_         = static_cast<uint8_t>(UMMA::LayoutType::SWIZZLE_64B);
    return d.desc_;
}

__device__ __forceinline__ uint64_t make_desc_swizzle128(const void *ptr, uint32_t byte_off) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr)) + byte_off;
    UMMA::SmemDescriptor d;
    d.desc_ = 0;
    d.start_address_       = (addr >> 4) & 0x3FFFu;
    d.leading_byte_offset_ = 1;
    d.stride_byte_offset_  = 64;
    d.version_             = 1;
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
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_SF4_SW:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 10000000;\n\t"
        "@!P1 bra LAB_SF4_SW;\n\t"
        "}\n"
        :: "r"(addr), "r"(parity));
}

__device__ __forceinline__ void mbar_arrive_one(uint64_t *mbar) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr));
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
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(mbar_addr)
        : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void *smem_dst, const CUtensorMap *tmap, int32_t coord_x, int32_t coord_y, uint64_t *mbar
) {
    uint32_t dst_addr  = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst_addr), "l"(tmap), "r"(coord_x), "r"(coord_y), "r"(mbar_addr)
        : "memory");
}

__device__ __forceinline__ void tcgen05_commit_mbar(uint64_t *mbar) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(addr));
}

__device__ __forceinline__ void unpack_bar_sync() {
    asm volatile("bar.sync 1, 128;");
}

template <int N_CHUNK>
__device__ __forceinline__ void tcgen05_ld_chunk(uint32_t tmem_addr, float *dst) {
    if constexpr (N_CHUNK == 8) {
        uint32_t r[8];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7])
            : "r"(tmem_addr));
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = __uint_as_float(r[i]);
    } else if constexpr (N_CHUNK == 16) {
        uint32_t r[16];
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
            : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
              "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15])
            : "r"(tmem_addr));
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        #pragma unroll
        for (int i = 0; i < 16; ++i) dst[i] = __uint_as_float(r[i]);
    }
}

// =============================================================================
// PACKER A: Unified `BiFP4` Packer for `sm_103a` (1.00 bpw weights for BOTH A4 & A8!)
//   W_bi: [N/128, K/128, 128] of uint4 (2048 B per 128x128 group, 4096 B per 128x256 tile!)
// =============================================================================
__global__ void pack_bifp4_tcgen05_kernel(
    const int8_t * __restrict__ signs,       // [N, K] in {-1, +1}
    const __half * __restrict__ scales_f16,  // [N, K/128]
    const float * __restrict__ alpha_row,    // [N]
    uint4 * __restrict__ W_bi,               // [N/128, K/128, 128]
    __half * __restrict__ S_f16_tc,          // [N/128, K/128, 128]
    uint8_t * __restrict__ S_ue4m3_tc,       // [N/128, K/128, 128]
    int N, int K
) {
    int nt = blockIdx.x;
    int g  = blockIdx.y;
    int r  = threadIdx.x;
    int num_g = K >> 7;
    if (nt >= (N >> 7) || g >= num_g) return;

    int row = nt * 128 + r;
    const int8_t *p = signs + (size_t)row * K + (size_t)g * 128;

    // Z3 Theorem T6 layout: each uint32 packs 32 consecutive weights q[0..31]:
    //   k=0 (q[0..7])  -> bit 4*i + 3
    //   k=1 (q[8..15]) -> bit 4*i + 2
    //   k=2 (q[16..23])-> bit 4*i + 1
    //   k=3 (q[24..31])-> bit 4*i + 0
    uint32_t words[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int8_t *q = p + j * 32;
        uint32_t W = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (q[i]      < 0) W |= (1u << (4 * i + 3));
            if (q[i + 8]  < 0) W |= (1u << (4 * i + 2));
            if (q[i + 16] < 0) W |= (1u << (4 * i + 1));
            if (q[i + 24] < 0) W |= (1u << (4 * i + 0));
        }
        words[j] = W;
    }

    size_t tile_idx = (size_t)nt * num_g + g;
    W_bi[tile_idx * 128 + r] = make_uint4(words[0], words[1], words[2], words[3]);

    __half sf = scales_f16[(size_t)row * num_g + g];
    if (S_f16_tc) S_f16_tc[tile_idx * 128 + r] = sf;

    if (S_ue4m3_tc) {
        float ar = alpha_row[row];
        float ratio = (ar > 1e-12f) ? (__half2float(sf) / ar) : 0.0f;
        ratio = fminf(fmaxf(ratio, 0.0f), 448.0f);
        __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(ratio, __NV_SATFINITE, __NV_E4M3);
        int sf_slot = (r & 31) * 4 + (r >> 5);
        S_ue4m3_tc[tile_idx * 128 + sf_slot] = static_cast<uint8_t>(q8) & 0x7Fu;
    }
}

// =============================================================================
// PACKER A2: Contiguous `BiFP4` MoE Packer for `sm_103a` (`[E, N/128, K/128, 128]`)
// =============================================================================
__global__ void pack_bifp4_moe_tcgen05_kernel(
    const int8_t * __restrict__ signs,       // [E, N, K] in {-1, +1}
    const __half * __restrict__ scales_f16,  // [E, N, K/128]
    const float * __restrict__ alpha_row,    // [E, N]
    uint4 * __restrict__ W_bi,               // [E, N/128, K/128, 128]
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
    const int8_t *p = signs + ((size_t)e * N + row) * K + (size_t)g * 128;

    uint32_t words[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int8_t *q = p + j * 32;
        uint32_t W = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (q[i]      < 0) W |= (1u << (4 * i + 3));
            if (q[i + 8]  < 0) W |= (1u << (4 * i + 2));
            if (q[i + 16] < 0) W |= (1u << (4 * i + 1));
            if (q[i + 24] < 0) W |= (1u << (4 * i + 0));
        }
        words[j] = W;
    }

    size_t tile_idx = ((size_t)e * num_nt + nt) * num_g + g;
    W_bi[tile_idx * 128 + r] = make_uint4(words[0], words[1], words[2], words[3]);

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

// =============================================================================
// PACKER B: Unified `TriFP4` Packer for `sm_103a`
// =============================================================================
__global__ void pack_trifp4_tcgen05_kernel(
    const int8_t * __restrict__ codes,
    const __half * __restrict__ scales_f16,
    const float * __restrict__ alpha_row,
    uint4 * __restrict__ W_tc,
    __half * __restrict__ S_f16_tc,
    uint8_t * __restrict__ S_ue4m3_tc,
    int N, int K
) {
    int nt = blockIdx.x;
    int g  = blockIdx.y;
    int r  = threadIdx.x;
    int num_g = K >> 7;
    if (nt >= (N >> 7) || g >= num_g) return;

    int row = nt * 128 + r;
    const int8_t *p = codes + (size_t)row * K + (size_t)g * 128;

    auto pack64 = [&](const int8_t *q64) -> uint4 {
        uint32_t words[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int8_t *q = q64 + j * 16;
            uint32_t W = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int8_t e = q[i], o = q[i + 8];
                if (e != 0) W |= (1u << (4 * i + 1));
                if (e <  0) W |= (1u << (4 * i + 3));
                if (o != 0) W |= (1u << (4 * i + 0));
                if (o <  0) W |= (1u << (4 * i + 2));
            }
            words[j] = W;
        }
        return make_uint4(words[0], words[1], words[2], words[3]);
    };

    size_t tile_idx = (size_t)nt * num_g + g;
    W_tc[(tile_idx * 2 + 0) * 128 + r] = pack64(p);
    W_tc[(tile_idx * 2 + 1) * 128 + r] = pack64(p + 64);

    __half sf = scales_f16[(size_t)row * num_g + g];
    if (S_f16_tc) S_f16_tc[tile_idx * 128 + r] = sf;

    if (S_ue4m3_tc) {
        float ar = alpha_row[row];
        float ratio = (ar > 1e-12f) ? (__half2float(sf) / ar) : 0.0f;
        ratio = fminf(fmaxf(ratio, 0.0f), 448.0f);
        __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(ratio, __NV_SATFINITE, __NV_E4M3);
        int sf_slot = (r & 31) * 4 + (r >> 5);
        S_ue4m3_tc[tile_idx * 128 + sf_slot] = static_cast<uint8_t>(q8) & 0x7Fu;
    }
}

// =============================================================================
// KERNEL 1 (`sm_103a`): Zero-SMEM `TMEM-A` `BiFP4-A4` (4 KB TMA -> 4x fewer weight bytes than NVFP4!)
// =============================================================================
template <int N_T, bool IS_BIFP4, bool IS_MOE = false>
__global__ void __launch_bounds__(192, (N_T <= 16 ? 4 : (N_T == 32 ? 3 : 2)))
subfp4_v8_a4_kernel(
    const uint4 * __restrict__ W_tc,
    const uint8_t * __restrict__ S_ue4m3_tc,
    const float * __restrict__ alpha_row,
    const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_xsf,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K,
    const int32_t * __restrict__ sorted_token_ids = nullptr,
    const int32_t * __restrict__ block_expert_ids = nullptr,
    const int32_t * __restrict__ num_active_blocks = nullptr,
    const float * __restrict__ routing_weights = nullptr
) {
    constexpr int TMA_STAGES   = 4;
    constexpr int W_TILE_U4    = IS_BIFP4 ? 256 : 512;
    constexpr uint32_t W_BYTES = IS_BIFP4 ? 4096u : 8192u;
    constexpr int W_G_STRIDE   = IS_BIFP4 ? 128 : 256;

    extern __shared__ uint8_t smem_buf[];
    uint32_t raw_smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    uint32_t pad_bytes     = (512u - (raw_smem_addr & 511u)) & 511u;
    uint8_t *smem_base     = smem_buf + pad_bytes;

    constexpr size_t B_SMEM_OFF   = 0;
    constexpr size_t W_RAW_OFF    = B_SMEM_OFF   + TMA_STAGES * 2 * N_T * 4 * sizeof(uint4);
    constexpr size_t S_RAW_OFF    = W_RAW_OFF    + TMA_STAGES * W_TILE_U4 * sizeof(uint4);
    constexpr size_t XSF_RAW_OFF  = S_RAW_OFF    + TMA_STAGES * 256;
    constexpr size_t SFA_SMEM_OFF = XSF_RAW_OFF  + TMA_STAGES * N_T * 16;
    constexpr size_t SFB_SMEM_OFF = SFA_SMEM_OFF + 2 * 2 * 128 * sizeof(uint32_t);

    auto B_smem   = reinterpret_cast<uint4(*)[2][N_T][4]>(smem_base + B_SMEM_OFF);
    auto W_raw    = reinterpret_cast<uint4(*)[W_TILE_U4]>(smem_base + W_RAW_OFF);
    auto S_raw    = reinterpret_cast<uint8_t(*)[2][128]>(smem_base + S_RAW_OFF);
    auto Xsf_raw  = reinterpret_cast<uint4(*)[N_T]>(smem_base + XSF_RAW_OFF);
    auto SFA_smem = reinterpret_cast<uint32_t(*)[2][128]>(smem_base + SFA_SMEM_OFF);
    auto SFB_smem = reinterpret_cast<uint32_t(*)[4][128]>(smem_base + SFB_SMEM_OFF);

    __shared__ uint32_t tmem_base;
    __shared__ uint64_t mbar_tma_full[4];
    __shared__ uint64_t mbar_w_empty[4];
    __shared__ uint64_t mbar_b_empty[4];
    __shared__ uint64_t mbar_mma_full[2];
    __shared__ uint64_t mbar_a_empty[2];
    __shared__ uint64_t mbar_tile_done;
    __shared__ int      is_last_cta;

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int bt      = blockIdx.z;
    int split_k = gridDim.y;
    int num_nt  = gridDim.x;
    int b0      = bt * N_T;

    if constexpr (IS_MOE) {
        if (bt >= num_active_blocks[0]) return;
    }

    int num_g    = K >> 7;
    int num_k256 = num_g >> 1;
    int base_k   = num_k256 / split_k;
    int rem_k    = num_k256 % split_k;
    int k_start  = sk * base_k + min(sk, rem_k);
    int k_steps  = base_k + (sk < rem_k ? 1 : 0);
    if (k_steps <= 0) return;

    constexpr int D_COLS    = (N_T <= 32) ? 32 : N_T;
    constexpr int TMEM_COLS = (N_T <= 32) ? 128 : 256;
    constexpr int A0_COL    = (N_T <= 32) ? 64 : ((N_T == 64) ? 128 : 160);
    constexpr int A1_COL    = A0_COL + 32;

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            mbar_init(&mbar_tma_full[i], 1);
            mbar_init(&mbar_w_empty[i], 4);
            mbar_init(&mbar_b_empty[i], 1);
        }
        mbar_init(&mbar_mma_full[0], 4); mbar_init(&mbar_mma_full[1], 4);
        mbar_init(&mbar_a_empty[0], 1);  mbar_init(&mbar_a_empty[1], 1);
        mbar_init(&mbar_tile_done, 1);
    }
    if (warp_id == 4) {
        uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(sp), "n"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (warp_id < 4) {
        int sf_slot = lane * 4 + warp_id;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) SFB_smem[s][k][sf_slot] = 0u;
        }
    }
    __syncthreads();

    uint32_t tmem_d  = tmem_base;
    uint32_t tmem_a0 = tmem_base + A0_COL;
    uint32_t tmem_a1 = tmem_base + A1_COL;

    if (warp_id == 5) {
        if (lane == 0) {
            constexpr uint32_t TX_BYTES = W_BYTES + 256u + static_cast<uint32_t>(N_T) * (128u + 16u);
            int expert_id = IS_MOE ? block_expert_ids[bt] : 0;
            const uint4   *W_nt = W_tc + (((size_t)expert_id * num_nt + nt) * num_g) * W_G_STRIDE;
            const uint8_t *S_nt = S_ue4m3_tc + (((size_t)expert_id * num_nt + nt) * num_g) * 128;

            for (int ks = 0; ks < k_steps; ++ks) {
                int r = ks & 3;
                if (ks >= 4) {
                    uint32_t p_emp = ((ks - 4) >> 2) & 1u;
                    mbar_wait_sleep(&mbar_w_empty[r], p_emp);
                    mbar_wait_sleep(&mbar_b_empty[r], p_emp);
                }
                int k_tile = k_start + ks;
                int g0     = k_tile * 2;
                mbar_arrive_expect_tx(&mbar_tma_full[r], TX_BYTES);
                tma_load_1d(W_raw[r], W_nt + (size_t)g0 * W_G_STRIDE, W_BYTES, &mbar_tma_full[r]);
                tma_load_1d(S_raw[r], S_nt + (size_t)g0 * 128, 256u, &mbar_tma_full[r]);
                tma_load_2d(B_smem[r][0], &tmap_x,   g0 * 64,       b0, &mbar_tma_full[r]);
                tma_load_2d(B_smem[r][1], &tmap_x,   (g0 + 1) * 64, b0, &mbar_tma_full[r]);
                tma_load_2d(Xsf_raw[r],   &tmap_xsf, k_tile * 16,   b0, &mbar_tma_full[r]);
            }
        }
    } else if (warp_id == 4) {
        if (lane == 0) {
            uint32_t tmem_sfa0 = tmem_base + D_COLS + 0;
            uint32_t tmem_sfb0 = tmem_base + D_COLS + 4;
            uint32_t tmem_sfa1 = tmem_base + D_COLS + 8;
            uint32_t tmem_sfb1 = tmem_base + D_COLS + 12;

            uint32_t idesc_p0 = static_cast<uint32_t>(UMMA::make_runtime_instr_desc_block_scaled<
                float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 128, N_T, UMMA::Major::K, UMMA::Major::K>(tmem_sfa0, tmem_sfb0) >> 32);
            uint32_t idesc_p1 = static_cast<uint32_t>(UMMA::make_runtime_instr_desc_block_scaled<
                float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 128, N_T, UMMA::Major::K, UMMA::Major::K>(tmem_sfa1, tmem_sfb1) >> 32);

            for (int ks = 0; ks < k_steps; ++ks) {
                int r = ks & 3;
                int s = ks & 1;
                mbar_wait_sleep(&mbar_mma_full[s], (ks >> 1) & 1u);
                uint32_t ta = (s == 0) ? tmem_a0 : tmem_a1;

                uint64_t sfa0_d = make_desc_noswizzle(SFA_smem[s][0], 8, 1);
                uint64_t sfa1_d = make_desc_noswizzle(SFA_smem[s][1], 8, 1);
                uint64_t sfb0_d = make_desc_noswizzle(SFB_smem[s][0], 8, 1);
                uint64_t sfb1_d = make_desc_noswizzle(SFB_smem[s][1], 8, 1);
                uint64_t sfb2_d = make_desc_noswizzle(SFB_smem[s][2], 8, 1);
                uint64_t sfb3_d = make_desc_noswizzle(SFB_smem[s][3], 8, 1);

                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa0), "l"(sfa0_d));
                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb0), "l"(sfb0_d));
                uint64_t bd0 = make_desc_swizzle64(B_smem[r][0], 0);
                uint32_t af0 = (ks == 0) ? 0u : 1u;
                asm volatile(
                    "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
                    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                    :: "r"(tmem_d), "r"(ta + 0), "l"(bd0), "r"(idesc_p0), "r"(tmem_sfa0), "r"(tmem_sfb0), "r"(af0));

                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa1), "l"(sfa0_d));
                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb1), "l"(sfb1_d));
                uint64_t bd1 = make_desc_swizzle64(B_smem[r][0], 32);
                asm volatile(
                    "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, 1, 0;\n\t"
                    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                    :: "r"(tmem_d), "r"(ta + 8), "l"(bd1), "r"(idesc_p1), "r"(tmem_sfa1), "r"(tmem_sfb1));

                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa0), "l"(sfa1_d));
                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb0), "l"(sfb2_d));
                uint64_t bd2 = make_desc_swizzle64(B_smem[r][1], 0);
                asm volatile(
                    "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, 1, 0;\n\t"
                    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                    :: "r"(tmem_d), "r"(ta + 16), "l"(bd2), "r"(idesc_p0), "r"(tmem_sfa0), "r"(tmem_sfb0));

                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfa1), "l"(sfa1_d));
                asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_sfb1), "l"(sfb3_d));
                uint64_t bd3 = make_desc_swizzle64(B_smem[r][1], 32);
                asm volatile(
                    "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, 1, 0;\n\t"
                    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], [%1], %2, %3, [%4], [%5], p;\n\t}\n"
                    :: "r"(tmem_d), "r"(ta + 24), "l"(bd3), "r"(idesc_p1), "r"(tmem_sfa1), "r"(tmem_sfb1));

                tcgen05_commit_mbar(&mbar_a_empty[s]);
                tcgen05_commit_mbar(&mbar_b_empty[r]);
            }
            tcgen05_commit_mbar(&mbar_tile_done);
        }
    } else {
        int sf_slot = lane * 4 + warp_id;
        uint32_t row_off = (warp_id * 32) << 16;
        constexpr int CHUNK = (N_T == 8) ? 8 : 16;

        for (int ks = 0; ks < k_steps; ++ks) {
            int r = ks & 3;
            int s = ks & 1;

            mbar_wait_sleep(&mbar_tma_full[r], (ks >> 2) & 1u);
            if (ks >= 2) mbar_wait_sleep(&mbar_a_empty[s], ((ks - 2) >> 1) & 1u);

            uint32_t ta = ((s == 0) ? tmem_a0 : tmem_a1) + row_off;

            if constexpr (IS_BIFP4) {
                uint4 w0 = W_raw[r][0 * 128 + tid];
                uint4 w1 = W_raw[r][1 * 128 + tid];
                #define STREAM_BI_ST8(U0, U1, OFF) do { \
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
                STREAM_BI_ST8(w0.x, w0.y, 0);
                STREAM_BI_ST8(w0.z, w0.w, 8);
                STREAM_BI_ST8(w1.x, w1.y, 16);
                STREAM_BI_ST8(w1.z, w1.w, 24);
                #undef STREAM_BI_ST8
            } else {
                #define STREAM_TRI_ST8(IDX, OFF) do { \
                    uint4 w = W_raw[r][(IDX) * 128 + tid]; \
                    uint32_t a0=w.x&0xAAAAAAAAu, a1=(w.x+w.x)&0xAAAAAAAAu, a2=w.y&0xAAAAAAAAu, a3=(w.y+w.y)&0xAAAAAAAAu; \
                    uint32_t a4=w.z&0xAAAAAAAAu, a5=(w.z+w.z)&0xAAAAAAAAu, a6=w.w&0xAAAAAAAAu, a7=(w.w+w.w)&0xAAAAAAAAu; \
                    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" \
                        :: "r"(ta + (OFF)), "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(a4),"r"(a5),"r"(a6),"r"(a7)); \
                } while(0)
                STREAM_TRI_ST8(0, 0);
                STREAM_TRI_ST8(1, 8);
                STREAM_TRI_ST8(2, 16);
                STREAM_TRI_ST8(3, 24);
                #undef STREAM_TRI_ST8
            }

            SFA_smem[s][0][tid] = static_cast<uint32_t>(S_raw[r][0][tid]) * 0x01010101u;
            SFA_smem[s][1][tid] = static_cast<uint32_t>(S_raw[r][1][tid]) * 0x01010101u;

            if constexpr (N_T <= 32) {
                if (warp_id == 0) {
                    uint4 xsf = (lane < N_T) ? Xsf_raw[r][lane] : make_uint4(0u, 0u, 0u, 0u);
                    SFB_smem[s][0][sf_slot] = xsf.x;
                    SFB_smem[s][1][sf_slot] = xsf.y;
                    SFB_smem[s][2][sf_slot] = xsf.z;
                    SFB_smem[s][3][sf_slot] = xsf.w;
                }
            } else {
                uint4 xsf = (tid < N_T) ? Xsf_raw[r][tid] : make_uint4(0u, 0u, 0u, 0u);
                SFB_smem[s][0][sf_slot] = xsf.x;
                SFB_smem[s][1][sf_slot] = xsf.y;
                SFB_smem[s][2][sf_slot] = xsf.z;
                SFB_smem[s][3][sf_slot] = xsf.w;
            }

            asm volatile("tcgen05.wait::st.sync.aligned;");
            asm volatile("fence.proxy.async.shared::cta;");
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            if (lane == 0) {
                mbar_arrive_one(&mbar_w_empty[r]);
                mbar_arrive_one(&mbar_mma_full[s]);
            }
        }

        mbar_wait_sleep(&mbar_tile_done, 0);
        asm volatile("tcgen05.fence::after_thread_sync;");

        int row = nt * 128 + tid;
        int expert_id = IS_MOE ? block_expert_ids[bt] : 0;
        float ar = __ldg(&alpha_row[(size_t)expert_id * N + row]);

        if (split_k == 1) {
            #pragma unroll
            for (int c0 = 0; c0 < N_T; c0 += CHUNK) {
                float vals[CHUNK];
                tcgen05_ld_chunk<CHUNK>(tmem_d + row_off + c0, vals);
                #pragma unroll
                for (int i = 0; i < CHUNK; ++i) {
                    int gb = b0 + c0 + i;
                    if constexpr (IS_MOE) {
                        int out_row = sorted_token_ids[gb];
                        if (out_row >= 0) {
                            float rw = routing_weights ? __ldg(&routing_weights[out_row]) : 1.0f;
                            Y_bf16[(size_t)out_row * N + row] = __float2bfloat16(vals[i] * ar * rw);
                        }
                    } else {
                        if (gb < B) Y_bf16[(size_t)gb * N + row] = __float2bfloat16(vals[i] * ar);
                    }
                }
            }
        } else {
            int tile_id = bt * num_nt + nt;
            float *my_p = sk_partials + (((size_t)tile_id * split_k + sk) * N_T) * 128 + tid;
            #pragma unroll
            for (int c0 = 0; c0 < N_T; c0 += CHUNK) {
                float vals[CHUNK];
                tcgen05_ld_chunk<CHUNK>(tmem_d + row_off + c0, vals);
                #pragma unroll
                for (int i = 0; i < CHUNK; ++i) my_p[(c0 + i) * 128] = vals[i] * ar;
            }
            unpack_bar_sync();
            if (tid == 0) {
                __threadfence();
                int arrived = atomicAdd(&tile_counters[tile_id], 1) + 1;
                is_last_cta = (arrived == split_k) ? 1 : 0;
                if (is_last_cta) tile_counters[tile_id] = 0;
            }
            unpack_bar_sync();
            if (is_last_cta) {
                #pragma unroll
                for (int c0 = 0; c0 < N_T; c0 += CHUNK) {
                    float sum[CHUNK];
                    #pragma unroll
                    for (int i = 0; i < CHUNK; ++i) sum[i] = 0.0f;
                    for (int ss = 0; ss < split_k; ++ss) {
                        const float *sp = sk_partials + (((size_t)tile_id * split_k + ss) * N_T + c0) * 128 + tid;
                        #pragma unroll
                        for (int i = 0; i < CHUNK; ++i) sum[i] += __ldcg(&sp[i * 128]);
                    }
                    #pragma unroll
                    for (int i = 0; i < CHUNK; ++i) {
                        int gb = b0 + c0 + i;
                        if constexpr (IS_MOE) {
                            int out_row = sorted_token_ids[gb];
                            if (out_row >= 0) {
                                float rw = routing_weights ? __ldg(&routing_weights[out_row]) : 1.0f;
                                Y_bf16[(size_t)out_row * N + row] = __float2bfloat16(sum[i] * rw);
                            }
                        } else {
                            if (gb < B) Y_bf16[(size_t)gb * N + row] = __float2bfloat16(sum[i]);
                        }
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

// =============================================================================
// KERNEL 2 (`sm_103a`): 2D-TMA Swizzled `BiFP4-A8` & `TriFP4-A8` (`kind::f8f6f4`)
// =============================================================================
template <int N_T, bool IS_BIFP4, bool IS_MOE = false>
__global__ void __launch_bounds__(192, (N_T == 8 ? 4 : (N_T == 16 ? 3 : 2)))
subfp4_v8_a8_kernel(
    const uint4 * __restrict__ W_tc,
    const __half * __restrict__ S_f16_tc,
    const __grid_constant__ CUtensorMap tmap_x8,
    const float * __restrict__ X_scale,
    __nv_bfloat16 * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int * __restrict__ tile_counters,
    int B, int N, int K,
    const int32_t * __restrict__ sorted_token_ids = nullptr,
    const int32_t * __restrict__ block_expert_ids = nullptr,
    const int32_t * __restrict__ num_active_blocks = nullptr,
    const float * __restrict__ routing_weights = nullptr
) {
    constexpr int TMA_STAGES   = 4;
    constexpr int W_TILE_U4    = IS_BIFP4 ? 128 : 256;
    constexpr uint32_t W_BYTES = IS_BIFP4 ? 2048u : 4096u;

    extern __shared__ uint8_t smem_buf[];
    uint32_t raw_smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_buf));
    uint32_t pad_bytes     = (1024u - (raw_smem_addr & 1023u)) & 1023u;
    uint8_t *smem_base     = smem_buf + pad_bytes;

    constexpr size_t B_SMEM_OFF = 0;
    constexpr size_t A_SMEM_OFF = B_SMEM_OFF + TMA_STAGES * N_T * 8 * sizeof(uint4);
    constexpr size_t W_RAW_OFF  = A_SMEM_OFF + 2 * 8 * 128 * sizeof(uint4);
    constexpr size_t S_RAW_OFF  = W_RAW_OFF  + TMA_STAGES * W_TILE_U4 * sizeof(uint4);
    constexpr size_t XSC_OFF    = S_RAW_OFF  + TMA_STAGES * 128 * sizeof(__half);

    auto B_smem   = reinterpret_cast<uint4(*)[N_T][8]>(smem_base + B_SMEM_OFF);
    auto A_smem   = reinterpret_cast<uint4(*)[8][128]>(smem_base + A_SMEM_OFF);
    auto W_raw    = reinterpret_cast<uint4(*)[W_TILE_U4]>(smem_base + W_RAW_OFF);
    auto S_raw    = reinterpret_cast<__half(*)[128]>(smem_base + S_RAW_OFF);
    auto Xsc_smem = reinterpret_cast<float(*)[N_T]>(smem_base + XSC_OFF);

    __shared__ uint32_t tmem_base;
    __shared__ uint64_t mbar_tma_full[4];
    __shared__ uint64_t mbar_w_empty[4];
    __shared__ uint64_t mbar_b_empty[4];
    __shared__ uint64_t mbar_mma_full[2];
    __shared__ uint64_t mbar_mma_done[2];
    __shared__ uint64_t mbar_tmem_free[2];
    __shared__ int      is_last_cta;

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int bt      = blockIdx.z;
    int split_k = gridDim.y;
    int num_nt  = gridDim.x;
    int b0      = bt * N_T;

    if constexpr (IS_MOE) {
        if (bt >= num_active_blocks[0]) return;
    }

    int num_g   = K >> 7;
    int base_g  = num_g / split_k;
    int rem_g   = num_g % split_k;
    int g_start = sk * base_g + min(sk, rem_g);
    int g_steps = base_g + (sk < rem_g ? 1 : 0);
    if (g_steps <= 0) return;

    constexpr int D_STRIDE  = (N_T <= 32) ? 32 : N_T;
    constexpr int TMEM_COLS = D_STRIDE * 2;

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            mbar_init(&mbar_tma_full[i], 1);
            mbar_init(&mbar_w_empty[i], 4);
            mbar_init(&mbar_b_empty[i], 1);
        }
        mbar_init(&mbar_mma_full[0], 4);  mbar_init(&mbar_mma_full[1], 4);
        mbar_init(&mbar_mma_done[0], 1);  mbar_init(&mbar_mma_done[1], 1);
        mbar_init(&mbar_tmem_free[0], 1); mbar_init(&mbar_tmem_free[1], 1);
    }
    if (warp_id == 4) {
        uint32_t sp = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(sp), "n"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    __syncthreads();

    uint32_t tmem_d0 = tmem_base;
    uint32_t tmem_d1 = tmem_base + D_STRIDE;

    if (warp_id == 5) {
        if (lane == 0) {
            constexpr uint32_t TX_BYTES = W_BYTES + 256u + static_cast<uint32_t>(N_T) * 128u;
            int expert_id = IS_MOE ? block_expert_ids[bt] : 0;
            const uint4  *W_nt = W_tc + (((size_t)expert_id * num_nt + nt) * num_g) * W_TILE_U4;
            const __half *S_nt = S_f16_tc + (((size_t)expert_id * num_nt + nt) * num_g) * 128;

            for (int gs = 0; gs < g_steps; ++gs) {
                int r = gs & 3;
                if (gs >= 4) {
                    uint32_t p_emp = ((gs - 4) >> 2) & 1u;
                    mbar_wait_sleep(&mbar_w_empty[r], p_emp);
                    mbar_wait_sleep(&mbar_b_empty[r], p_emp);
                }
                int g = g_start + gs;
                mbar_arrive_expect_tx(&mbar_tma_full[r], TX_BYTES);
                tma_load_1d(W_raw[r], W_nt + (size_t)g * W_TILE_U4, W_BYTES, &mbar_tma_full[r]);
                tma_load_1d(S_raw[r], S_nt + (size_t)g * 128, 256u, &mbar_tma_full[r]);
                tma_load_2d(B_smem[r], &tmap_x8, g * 128, b0, &mbar_tma_full[r]);
            }
        }
    } else if (warp_id == 4) {
        if (lane == 0) {
            uint32_t idesc = static_cast<uint32_t>(UMMA::make_runtime_instr_desc<
                detail::float_e2m1_unpacksmem_t, float_e4m3_t, float,
                128, N_T, UMMA::Major::K, UMMA::Major::K>() >> 32);
            uint32_t mask[4] = {0, 0, 0, 0};
            for (int gs = 0; gs < g_steps; ++gs) {
                int r = gs & 3;
                int s = gs & 1;
                if (gs >= 2) mbar_wait_sleep(&mbar_tmem_free[s], ((gs - 2) >> 1) & 1u);
                mbar_wait_sleep(&mbar_mma_full[s], (gs >> 1) & 1u);
                uint32_t td = (s == 0) ? tmem_d0 : tmem_d1;
                #pragma unroll
                for (int k32 = 0; k32 < 4; ++k32) {
                    uint64_t ad = make_desc_noswizzle(A_smem[s][k32 * 2], 8, 128);
                    uint64_t bd = make_desc_swizzle128(B_smem[r], k32 * 32);
                    uint32_t af = (k32 == 0) ? 0u : 1u;
                    asm volatile(
                        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5,%6,%7,%8}, p;\n\t}\n"
                        :: "r"(td), "l"(ad), "l"(bd), "r"(idesc), "r"(af),
                           "r"(mask[0]), "r"(mask[1]), "r"(mask[2]), "r"(mask[3]));
                }
                tcgen05_commit_mbar(&mbar_mma_done[s]);
                tcgen05_commit_mbar(&mbar_b_empty[r]);
            }
        }
    } else {
        uint32_t row_off = (warp_id * 32) << 16;
        constexpr int CHUNK = 8;
        int actual_b = IS_MOE ? N_T : min(N_T, max(0, B - b0));

        float acc[N_T];
        #pragma unroll
        for (int c = 0; c < N_T; ++c) acc[c] = 0.0f;

        auto unpack_step = [&](int gs) -> float {
            int r = gs & 3;
            int s = gs & 1;
            int g = g_start + gs;

            float xsc_val = (tid < actual_b) ? __ldg(&X_scale[(size_t)(b0 + tid) * num_g + g]) : 0.0f;
            mbar_wait_sleep(&mbar_tma_full[r], (gs >> 2) & 1u);

            float sw = __half2float(S_raw[r][tid]);
            if constexpr (IS_BIFP4) {
                uint4 w = W_raw[r][tid];
                #define UNPACK_BI_SMEM(U, J0, J1) do { \
                    uint32_t e0 = ( (U)       & 0x88888888u) | 0x22222222u; \
                    uint32_t e1 = (((U) << 1) & 0x88888888u) | 0x22222222u; \
                    uint32_t e2 = (((U) << 2) & 0x88888888u) | 0x22222222u; \
                    uint32_t e3 = (((U) << 3) & 0x88888888u) | 0x22222222u; \
                    A_smem[s][J0][tid] = make_uint4(e0, e1, 0u, 0u); \
                    A_smem[s][J1][tid] = make_uint4(e2, e3, 0u, 0u); \
                } while(0)
                UNPACK_BI_SMEM(w.x, 0, 1);
                UNPACK_BI_SMEM(w.y, 2, 3);
                UNPACK_BI_SMEM(w.z, 4, 5);
                UNPACK_BI_SMEM(w.w, 6, 7);
                #undef UNPACK_BI_SMEM
            } else {
                uint4 w0 = W_raw[r][0 * 128 + tid];
                uint4 w1 = W_raw[r][1 * 128 + tid];
                A_smem[s][0][tid] = make_uint4(w0.x & 0xAAAAAAAAu, (w0.x + w0.x) & 0xAAAAAAAAu, 0u, 0u);
                A_smem[s][1][tid] = make_uint4(w0.y & 0xAAAAAAAAu, (w0.y + w0.y) & 0xAAAAAAAAu, 0u, 0u);
                A_smem[s][2][tid] = make_uint4(w0.z & 0xAAAAAAAAu, (w0.z + w0.z) & 0xAAAAAAAAu, 0u, 0u);
                A_smem[s][3][tid] = make_uint4(w0.w & 0xAAAAAAAAu, (w0.w + w0.w) & 0xAAAAAAAAu, 0u, 0u);
                A_smem[s][4][tid] = make_uint4(w1.x & 0xAAAAAAAAu, (w1.x + w1.x) & 0xAAAAAAAAu, 0u, 0u);
                A_smem[s][5][tid] = make_uint4(w1.y & 0xAAAAAAAAu, (w1.y + w1.y) & 0xAAAAAAAAu, 0u, 0u);
                A_smem[s][6][tid] = make_uint4(w1.z & 0xAAAAAAAAu, (w1.z + w1.z) & 0xAAAAAAAAu, 0u, 0u);
                A_smem[s][7][tid] = make_uint4(w1.w & 0xAAAAAAAAu, (w1.w + w1.w) & 0xAAAAAAAAu, 0u, 0u);
            }

            if (tid < N_T) Xsc_smem[s][tid] = xsc_val;

            asm volatile("fence.proxy.async.shared::cta;");
            __syncwarp();
            if (lane == 0) {
                mbar_arrive_one(&mbar_w_empty[r]);
                mbar_arrive_one(&mbar_mma_full[s]);
            }
            return sw;
        };

        auto drain_step = [&](int gs, float sw) {
            int s = gs & 1;
            mbar_wait_sleep(&mbar_mma_done[s], (gs >> 1) & 1u);
            asm volatile("tcgen05.fence::after_thread_sync;");
            uint32_t td = (s == 0) ? tmem_d0 : tmem_d1;
            #pragma unroll
            for (int c0 = 0; c0 < N_T; c0 += CHUNK) {
                float d_loc[CHUNK];
                tcgen05_ld_chunk<CHUNK>(td + row_off + c0, d_loc);
                #pragma unroll
                for (int i = 0; i < CHUNK; ++i) {
                    acc[c0 + i] = fmaf(d_loc[i], sw * Xsc_smem[s][c0 + i], acc[c0 + i]);
                }
            }
            unpack_bar_sync();
            if (tid == 0) mbar_arrive_one(&mbar_tmem_free[s]);
        };

        float sw_prev = unpack_step(0);
        for (int gs = 1; gs < g_steps; ++gs) {
            float sw_cur = unpack_step(gs);
            drain_step(gs - 1, sw_prev);
            sw_prev = sw_cur;
        }
        drain_step(g_steps - 1, sw_prev);

        int row = nt * 128 + tid;
        if (split_k == 1) {
            #pragma unroll
            for (int c = 0; c < N_T; ++c) {
                int gb = b0 + c;
                if constexpr (IS_MOE) {
                    int out_row = sorted_token_ids[gb];
                    if (out_row >= 0) {
                        float rw = routing_weights ? __ldg(&routing_weights[out_row]) : 1.0f;
                        Y_bf16[(size_t)out_row * N + row] = __float2bfloat16(acc[c] * rw);
                    }
                } else {
                    if (gb < B) Y_bf16[(size_t)gb * N + row] = __float2bfloat16(acc[c]);
                }
            }
        } else {
            int tile_id = bt * num_nt + nt;
            float *my_p = sk_partials + (((size_t)tile_id * split_k + sk) * N_T) * 128 + tid;
            #pragma unroll
            for (int c = 0; c < N_T; ++c) my_p[c * 128] = acc[c];
            unpack_bar_sync();
            if (tid == 0) {
                __threadfence();
                int arrived = atomicAdd(&tile_counters[tile_id], 1) + 1;
                is_last_cta = (arrived == split_k) ? 1 : 0;
                if (is_last_cta) tile_counters[tile_id] = 0;
            }
            unpack_bar_sync();
            if (is_last_cta) {
                #pragma unroll
                for (int c = 0; c < N_T; ++c) {
                    int gb = b0 + c;
                    if constexpr (IS_MOE) {
                        int out_row = sorted_token_ids[gb];
                        if (out_row >= 0) {
                            float sum = 0.0f;
                            for (int ss = 0; ss < split_k; ++ss) {
                                sum += __ldcg(&sk_partials[(((size_t)tile_id * split_k + ss) * N_T + c) * 128 + tid]);
                            }
                            float rw = routing_weights ? __ldg(&routing_weights[out_row]) : 1.0f;
                            Y_bf16[(size_t)out_row * N + row] = __float2bfloat16(sum * rw);
                        }
                    } else if (gb < B) {
                        float sum = 0.0f;
                        for (int ss = 0; ss < split_k; ++ss) {
                            sum += __ldcg(&sk_partials[(((size_t)tile_id * split_k + ss) * N_T + c) * 128 + tid]);
                        }
                        Y_bf16[(size_t)gb * N + row] = __float2bfloat16(sum);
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

// =============================================================================
// Host TMA Descriptor Helpers + Launchers + C ABI
// =============================================================================
static inline void make_tmap_2d_u8(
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
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "[SubFP4-sm103] cuTensorMapEncodeTiled failed: err=%d (W=%llu H=%llu box=%ux%u)\n",
                (int)r, (unsigned long long)width_bytes, (unsigned long long)height_rows, box_w, box_h);
    }
}

template <int N_T, bool IS_BIFP4>
static void launch_a4_v8(
    const uint4 *W_tc, const uint8_t *S_ue4m3_tc, const float *alpha_row,
    const uint8_t *X_fp4, const uint8_t *X_sf,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int B, int N, int K, int sk_in, cudaStream_t stream
) {
    constexpr int TMA_STAGES = 4;
    constexpr int W_TILE_U4  = IS_BIFP4 ? 256 : 512;
    constexpr size_t SMEM_BYTES = TMA_STAGES * 2 * N_T * 64 + TMA_STAGES * W_TILE_U4 * sizeof(uint4)
                                + TMA_STAGES * 256 + TMA_STAGES * N_T * 16 + 2048 + 4096 + 512;
    CUtensorMap tmap_x, tmap_xsf;
    make_tmap_2d_u8(&tmap_x,   X_fp4, (uint64_t)(K / 2),  (uint64_t)B, 64, N_T, CU_TENSOR_MAP_SWIZZLE_64B);
    make_tmap_2d_u8(&tmap_xsf, X_sf,  (uint64_t)(K / 16), (uint64_t)B, 16, N_T, CU_TENSOR_MAP_SWIZZLE_NONE);

    auto fn = subfp4_v8_a4_kernel<N_T, IS_BIFP4>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if constexpr (SMEM_BYTES > 48 * 1024) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
        }
        configured = true;
    }
    int num_nt = N / 128;
    int num_bt = (B + N_T - 1) / N_T;
    int num_k256 = K / 256;
    int sk = (sk_in > 0) ? sk_in : max(1, ((N_T <= 16 ? 592 : (N_T == 32 ? 444 : 296)) / (num_nt * num_bt)));
    if (sk > num_k256) sk = num_k256;
    dim3 grid(num_nt, sk, num_bt);
    fn<<<grid, 192, SMEM_BYTES, stream>>>(
        W_tc, S_ue4m3_tc, alpha_row, tmap_x, tmap_xsf, Y_bf16, sk_partials, tile_counters, B, N, K,
        nullptr, nullptr, nullptr, nullptr);
}

template <int N_T, bool IS_BIFP4>
static void launch_a8_v8(
    const uint4 *W_tc, const __half *S_f16_tc,
    const uint8_t *X_fp8, const float *X_scale,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int B, int N, int K, int sk_in, cudaStream_t stream
) {
    constexpr int TMA_STAGES = 4;
    constexpr int W_TILE_U4  = IS_BIFP4 ? 128 : 256;
    constexpr size_t SMEM_BYTES = TMA_STAGES * N_T * 128 + 2 * 8 * 128 * sizeof(uint4)
                                + TMA_STAGES * W_TILE_U4 * sizeof(uint4) + TMA_STAGES * 256
                                + 2 * N_T * 4 + 1024;
    CUtensorMap tmap_x8;
    make_tmap_2d_u8(&tmap_x8, X_fp8, (uint64_t)K, (uint64_t)B, 128, N_T, CU_TENSOR_MAP_SWIZZLE_128B);

    auto fn = subfp4_v8_a8_kernel<N_T, IS_BIFP4>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if constexpr (SMEM_BYTES > 48 * 1024) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
        }
        configured = true;
    }
    int num_nt = N / 128;
    int num_bt = (B + N_T - 1) / N_T;
    int num_g  = K / 128;
    int sk = (sk_in > 0) ? sk_in : max(1, ((N_T == 8 ? 592 : (N_T == 16 ? 444 : 296)) / (num_nt * num_bt)));
    if (sk > num_g) sk = num_g;
    dim3 grid(num_nt, sk, num_bt);
    fn<<<grid, 192, SMEM_BYTES, stream>>>(
        W_tc, S_f16_tc, tmap_x8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K,
        nullptr, nullptr, nullptr, nullptr);
}

template <int N_T, bool IS_BIFP4>
static void launch_a4_v8_moe(
    const uint4 *W_tc, const uint8_t *S_ue4m3_tc, const float *alpha_row,
    const uint8_t *X_fp4_gathered, const uint8_t *X_sf_gathered,
    const int32_t *sorted_token_ids, const int32_t *block_expert_ids, const int32_t *num_active_blocks,
    const float *routing_weights,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int max_blocks, int N, int K, int sk_in, cudaStream_t stream
) {
    constexpr int TMA_STAGES = 4;
    constexpr int W_TILE_U4  = IS_BIFP4 ? 256 : 512;
    constexpr size_t SMEM_BYTES = TMA_STAGES * 2 * N_T * 64 + TMA_STAGES * W_TILE_U4 * sizeof(uint4)
                                + TMA_STAGES * 256 + TMA_STAGES * N_T * 16 + 2048 + 4096 + 512;
    int B_gath = max_blocks * N_T;
    CUtensorMap tmap_x, tmap_xsf;
    make_tmap_2d_u8(&tmap_x,   X_fp4_gathered, (uint64_t)(K / 2),  (uint64_t)B_gath, 64, N_T, CU_TENSOR_MAP_SWIZZLE_64B);
    make_tmap_2d_u8(&tmap_xsf, X_sf_gathered,  (uint64_t)(K / 16), (uint64_t)B_gath, 16, N_T, CU_TENSOR_MAP_SWIZZLE_NONE);

    auto fn = subfp4_v8_a4_kernel<N_T, IS_BIFP4, true>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if constexpr (SMEM_BYTES > 48 * 1024) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
        }
        configured = true;
    }
    int num_nt = N / 128;
    int num_k256 = K / 256;
    int sk = (sk_in > 0) ? sk_in : max(1, ((N_T <= 16 ? 592 : (N_T == 32 ? 444 : 296)) / max(1, num_nt * max_blocks)));
    if (sk > num_k256) sk = num_k256;
    if (max_blocks * num_nt > 32768) sk = 1;
    dim3 grid(num_nt, sk, max_blocks);
    fn<<<grid, 192, SMEM_BYTES, stream>>>(
        W_tc, S_ue4m3_tc, alpha_row, tmap_x, tmap_xsf, Y_bf16, sk_partials, tile_counters,
        B_gath, N, K, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights);
}

template <int N_T, bool IS_BIFP4>
static void launch_a8_v8_moe(
    const uint4 *W_tc, const __half *S_f16_tc,
    const uint8_t *X_fp8_gathered, const float *X_scale_gathered,
    const int32_t *sorted_token_ids, const int32_t *block_expert_ids, const int32_t *num_active_blocks,
    const float *routing_weights,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int max_blocks, int N, int K, int sk_in, cudaStream_t stream
) {
    constexpr int TMA_STAGES = 4;
    constexpr int W_TILE_U4  = IS_BIFP4 ? 128 : 256;
    constexpr size_t SMEM_BYTES = TMA_STAGES * N_T * 128 + 2 * 8 * 128 * sizeof(uint4)
                                + TMA_STAGES * W_TILE_U4 * sizeof(uint4) + TMA_STAGES * 256
                                + 2 * N_T * 4 + 1024;
    int B_gath = max_blocks * N_T;
    CUtensorMap tmap_x8;
    make_tmap_2d_u8(&tmap_x8, X_fp8_gathered, (uint64_t)K, (uint64_t)B_gath, 128, N_T, CU_TENSOR_MAP_SWIZZLE_128B);

    auto fn = subfp4_v8_a8_kernel<N_T, IS_BIFP4, true>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if constexpr (SMEM_BYTES > 48 * 1024) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
        }
        configured = true;
    }
    int num_nt = N / 128;
    int num_g  = K / 128;
    int sk = (sk_in > 0) ? sk_in : max(1, ((N_T == 8 ? 592 : (N_T == 16 ? 444 : 296)) / max(1, num_nt * max_blocks)));
    if (sk > num_g) sk = num_g;
    if (max_blocks * num_nt > 32768) sk = 1;
    dim3 grid(num_nt, sk, max_blocks);
    fn<<<grid, 192, SMEM_BYTES, stream>>>(
        W_tc, S_f16_tc, tmap_x8, X_scale_gathered, Y_bf16, sk_partials, tile_counters,
        B_gath, N, K, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights);
}

extern "C" {

void bifp4_pack_tcgen05(
    const int8_t *signs, const __half *scales_f16, const float *alpha_row,
    uint4 *W_bi, __half *S_f16_tc, uint8_t *S_ue4m3_tc,
    int N, int K, cudaStream_t stream
) {
    dim3 grid(N / 128, K / 128);
    pack_bifp4_tcgen05_kernel<<<grid, 128, 0, stream>>>(signs, scales_f16, alpha_row, W_bi, S_f16_tc, S_ue4m3_tc, N, K);
}

void bifp4_tcgen05_a4_forward(
    const uint4 *W_bi, const uint8_t *S_ue4m3_tc, const float *alpha_row,
    const uint8_t *X_fp4, const uint8_t *X_sf,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int B, int N, int K, int nt_override, int sk_override, cudaStream_t stream
) {
    int nt = (nt_override > 0) ? nt_override : (B <= 8 ? 8 : (B <= 16 ? 16 : (B <= 32 ? 32 : (B <= 64 ? 64 : 128))));
    if (nt == 8)       launch_a4_v8<8,   true>(W_bi, S_ue4m3_tc, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else if (nt == 16) launch_a4_v8<16,  true>(W_bi, S_ue4m3_tc, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else if (nt == 32) launch_a4_v8<32,  true>(W_bi, S_ue4m3_tc, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else if (nt == 64) launch_a4_v8<64,  true>(W_bi, S_ue4m3_tc, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else               launch_a4_v8<128, true>(W_bi, S_ue4m3_tc, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
}

void bifp4_tcgen05_a8_forward(
    const uint4 *W_bi, const __half *S_f16_tc,
    const uint8_t *X_fp8, const float *X_scale,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int B, int N, int K, int nt_override, int sk_override, cudaStream_t stream
) {
    int nt = (nt_override > 0) ? min(nt_override, 64) : (B <= 8 ? 8 : (B <= 16 ? 16 : (B <= 32 ? 32 : 64)));
    if (nt == 8)       launch_a8_v8<8,  true>(W_bi, S_f16_tc, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else if (nt == 16) launch_a8_v8<16, true>(W_bi, S_f16_tc, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else if (nt == 32) launch_a8_v8<32, true>(W_bi, S_f16_tc, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else               launch_a8_v8<64, true>(W_bi, S_f16_tc, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
}

void trifp4_pack_tcgen05(
    const int8_t *codes, const __half *scales_f16, const float *alpha_row,
    uint4 *W_tc, __half *S_f16_tc, uint8_t *S_ue4m3_tc,
    int N, int K, cudaStream_t stream
) {
    dim3 grid(N / 128, K / 128);
    pack_trifp4_tcgen05_kernel<<<grid, 128, 0, stream>>>(codes, scales_f16, alpha_row, W_tc, S_f16_tc, S_ue4m3_tc, N, K);
}

void trifp4_tcgen05_a4_forward(
    const uint4 *W_tc, const uint8_t *S_ue4m3_tc, const float *alpha_row,
    const uint8_t *X_fp4, const uint8_t *X_sf,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int B, int N, int K, int nt_override, int sk_override, cudaStream_t stream
) {
    int nt = (nt_override > 0) ? nt_override : (B <= 8 ? 8 : (B <= 16 ? 16 : (B <= 32 ? 32 : (B <= 64 ? 64 : 128))));
    if (nt == 8)       launch_a4_v8<8,   false>(W_tc, S_ue4m3_tc, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else if (nt == 16) launch_a4_v8<16,  false>(W_tc, S_ue4m3_tc, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else if (nt == 32) launch_a4_v8<32,  false>(W_tc, S_ue4m3_tc, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else if (nt == 64) launch_a4_v8<64,  false>(W_tc, S_ue4m3_tc, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else               launch_a4_v8<128, false>(W_tc, S_ue4m3_tc, alpha_row, X_fp4, X_sf, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
}

void trifp4_tcgen05_a8_forward(
    const uint4 *W_tc, const __half *S_f16_tc,
    const uint8_t *X_fp8, const float *X_scale,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int B, int N, int K, int nt_override, int sk_override, cudaStream_t stream
) {
    int nt = (nt_override > 0) ? min(nt_override, 64) : (B <= 8 ? 8 : (B <= 16 ? 16 : (B <= 32 ? 32 : 64)));
    if (nt == 8)       launch_a8_v8<8,  false>(W_tc, S_f16_tc, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else if (nt == 16) launch_a8_v8<16, false>(W_tc, S_f16_tc, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else if (nt == 32) launch_a8_v8<32, false>(W_tc, S_f16_tc, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
    else               launch_a8_v8<64, false>(W_tc, S_f16_tc, X_fp8, X_scale, Y_bf16, sk_partials, tile_counters, B, N, K, sk_override, stream);
}

void bifp4_pack_moe_tcgen05(
    const int8_t *signs, const __half *scales_f16, const float *alpha_row,
    uint4 *W_bi, __half *S_f16_tc, uint8_t *S_ue4m3_tc,
    int E, int N, int K, cudaStream_t stream
) {
    dim3 grid(N / 128, K / 128, E);
    pack_bifp4_moe_tcgen05_kernel<<<grid, 128, 0, stream>>>(signs, scales_f16, alpha_row, W_bi, S_f16_tc, S_ue4m3_tc, E, N, K);
}

void bifp4_moe_tcgen05_a4_forward(
    const uint4 *W_bi, const uint8_t *S_ue4m3_tc, const float *alpha_row,
    const uint8_t *X_fp4_gathered, const uint8_t *X_sf_gathered,
    const int32_t *sorted_token_ids, const int32_t *block_expert_ids, const int32_t *num_active_blocks,
    const float *routing_weights,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int max_blocks, int N, int K, int nt, int sk_override, cudaStream_t stream
) {
    if (nt == 8)       launch_a4_v8_moe<8,  true>(W_bi, S_ue4m3_tc, alpha_row, X_fp4_gathered, X_sf_gathered, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, max_blocks, N, K, sk_override, stream);
    else if (nt == 16) launch_a4_v8_moe<16, true>(W_bi, S_ue4m3_tc, alpha_row, X_fp4_gathered, X_sf_gathered, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, max_blocks, N, K, sk_override, stream);
    else if (nt == 32) launch_a4_v8_moe<32, true>(W_bi, S_ue4m3_tc, alpha_row, X_fp4_gathered, X_sf_gathered, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, max_blocks, N, K, sk_override, stream);
    else               launch_a4_v8_moe<64, true>(W_bi, S_ue4m3_tc, alpha_row, X_fp4_gathered, X_sf_gathered, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, max_blocks, N, K, sk_override, stream);
}

void bifp4_moe_tcgen05_a8_forward(
    const uint4 *W_bi, const __half *S_f16_tc,
    const uint8_t *X_fp8_gathered, const float *X_scale_gathered,
    const int32_t *sorted_token_ids, const int32_t *block_expert_ids, const int32_t *num_active_blocks,
    const float *routing_weights,
    __nv_bfloat16 *Y_bf16, float *sk_partials, int *tile_counters,
    int max_blocks, int N, int K, int nt, int sk_override, cudaStream_t stream
) {
    if (nt == 8)       launch_a8_v8_moe<8,  true>(W_bi, S_f16_tc, X_fp8_gathered, X_scale_gathered, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, max_blocks, N, K, sk_override, stream);
    else if (nt == 16) launch_a8_v8_moe<16, true>(W_bi, S_f16_tc, X_fp8_gathered, X_scale_gathered, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, max_blocks, N, K, sk_override, stream);
    else if (nt == 32) launch_a8_v8_moe<32, true>(W_bi, S_f16_tc, X_fp8_gathered, X_scale_gathered, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, max_blocks, N, K, sk_override, stream);
    else               launch_a8_v8_moe<64, true>(W_bi, S_f16_tc, X_fp8_gathered, X_scale_gathered, sorted_token_ids, block_expert_ids, num_active_blocks, routing_weights, Y_bf16, sk_partials, tile_counters, max_blocks, N, K, sk_override, stream);
}

} // extern "C"
