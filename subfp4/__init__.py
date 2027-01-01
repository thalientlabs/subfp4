"""
SubFP4 v0.8.0: Zero-Spill Multi-Arch Mixed-Codec E8/Trellis, 1M `E8-KV`, `TriFP4`, & `BiFP4` Serving Stack
===========================================================================================================
Unified Blackwell inference stack covering consumer/workstation (`sm_120a`) and datacenter
(`NVIDIA B300 sm_103a`) GPUs with automatic compute-capability and batch-size dispatch,
`vLLM` general-plugin integration, `MTP`, `DSpark`, and `DFlash-2` speculative decoding:
  - `BiFP4` (1-bit) & `TriFP4` (1.58-bit) Dense + Single-Launch Fused MoE (`sm_120a` & `sm_103a`).
  - `E8-SubFP4` (`E8-E2M1-1KB-RM13`, `2.0625 bpw` GS=128 / `2.500 bpw` deduplicated GS=16):
    Unified zero-duplication Dense + Single-Launch Fused MoE + `W2A16` / `W2A8` / `W2A4` + fused `RHT_128`.
  - `12b/16b` Heterogeneous E8 (`1.5625 bpw` 12b + `2.0625 bpw` 16b): Zero-divergence 4-bucket MoE,
    hybrid Dense (`packed_e8_12b_v1`, `packed_e8_het12_16_v1`), & NVMe Engram LRU cache.
  - `Mixed-Codec Dense` (`muse_mixed_v2`: `e8_table16` + `trellis_l14` + `e8_res24` + `q8_0` +
    `e8_hot_nvfp4_r64` compact `lm_head`) and backward-compatible `packed_e8_scale4_v5`:
    Zero-spill `sm_120a` W2A16/W2A8 kernels, direct-to-pinned-CPU `embed_tokens`, and init-time RoPE clamping.
  - `2-Bit E8-KV` (`e8_k4v2`, `e8_k2v2_qjl`, `e8_k2v2_gt`): Zero-spill `sm_120a` paged KV cache,
    collision-free scheduler-owned request slots, flattened split scratch, GQA-native fused prefill,
    and Split-K GQA FlashDecoding verified up to `1,048,576` (`1M`) context tokens.
"""
from __future__ import annotations

__version__ = "0.8.0"

__all__ = [
    "__version__",
    "PACKED_E8_FORMAT",
    "PACKED_E8_SCALE4_V5_FORMAT",
    "PACKED_MUSE_MIXED_V2_FORMAT",
    "resolve_model_dir",
    "export_e8_checkpoint",
    "verify_e8_checkpoint",
    "append_mtp_shard",
    "detect_blackwell_arch",
    "SubFP4Runtime",
    "SubFP4MoEV3Runtime",
    "SubFP4TriMoERuntime",
    "SubFP4E8Runtime",
    "SubFP4E8MoERuntime",
    "SubFP4E8W2A8Runtime",
    "SubFP4MixedRuntime",
    "SubFP4Linear",
    "SubFP4E8Linear",
    "pack_bifp4",
    "pack_bifp4_moe",
    "pack_trifp4",
    "pack_trifp4_moe",
    "pack_e8",
    "pack_e8_moe",
    "bifp4_gemm",
    "bifp4_moe_gemm",
    "bifp4_moe_grouped_gemm",
    "bifp4_moe_v3_grouped_gemm",
    "bifp4_moe_v3_grouped_gemm_ko",
    "bifp4_moe_ffn",
    "trifp4_gemm",
    "trifp4_moe_gemm",
    "trifp4_moe_grouped_gemm",
    "trifp4_moe_grouped_gemm_ko",
    "e8_gemm",
    "e8_gemm_w2a8",
    "e8_gemm_w2a16",
    "e8_dequant",
    "e8_moe_gemm",
    "e8_moe_gemm_w2a8",
    "e8_moe_grouped_gemm",
    "e8_moe_grouped_gemm_ko",
    "e8_moe_dequant",
    "rht128_forward",
    "fused_rmsnorm_bifp4_gemv",
    "fused_gateup_swiglu_gemv",
    "pack_lm_head_q4",
    "pack_lm_head_fp8",
    "subfp4_lm_head_q4",
    "subfp4_lm_head_fp8",
    "E8KVCacheSideState",
    "SUPPORTED_HEAD_DIMS",
    "page_bytes",
    "bytes_per_head_tok",
    "compile_e8_kv_lib",
    "choose_num_splits",
    "compute_max_bs_product",
    "clear_stream_scratch_cache",
    "e8_kv_build_tok_meta",
    "e8_kv_rht_bf16",
    "e8_kv_rht128_bf16",
    "e8_kv_update_ctrl_and_mu",
    "e8_kv_store",
    "e8_kv_flash_decode",
    "e8_kv_dequant_range",
    "e8_kv_prefill_attention_single_seq",
    "HetMoEBucket",
    "pack_e8_12b_u16",
    "pack_e8_12b_u8",
    "repack_e8_12b_schema2c",
    "e8_12b_dequant",
    "e8_12b_dense_gemm",
    "e8_het_moe_forward",
    "NVMePreadLRUEngramTable",
    "MuseV5Runtime",
    "DEFAULT_SCALE4_LEVELS",
    "pack_idx4_u16",
    "unpack_idx4_u16",
    "pack_e8_scale4_sm120",
    "e8_scale4_dequant",
    "e8_scale4_gemm_w2a16",
    "e8_scale4_gemm_w2a8",
    "q8_0_linear",
    "nvfp4_r64_lm_head",
    "pack_t4x4_e4m3_to_u32",
    "pack_trellis_l14_cpu",
    "trellis_1mad_decode_u14_cpu",
    "apply_rht128_cpu",
    "unapply_rht128_cpu",
    "pack_e8_table16_sm120",
    "pack_e8_res24_sm120",
    "e8_table16_dequant_sm120",
    "trellis_l14_dequant_sm120",
    "e8_res24_dequant_sm120",
    "e8_table16_gemm",
    "e8_table16_fused2_gemm",
    "trellis_l14_gemm",
    "e8_res24_gemm",
    "e8_hot_nvfp4_r64_lm_head",
    "compute_cold_row_ids",
    "dequant_e8_table16_cpu",
    "dequant_trellis_l14_cpu",
    "dequant_e8_res24_cpu",
    "dequant_e8_hot_nvfp4_r64_cpu",
]

_E8_EXPORTS = frozenset({
    "SubFP4E8Runtime",
    "SubFP4E8MoERuntime",
    "SubFP4E8W2A8Runtime",
    "SubFP4E8Linear",
    "pack_e8",
    "pack_e8_moe",
    "e8_gemm",
    "e8_gemm_w2a8",
    "e8_gemm_w2a16",
    "e8_dequant",
    "e8_moe_gemm",
    "e8_moe_gemm_w2a8",
    "e8_moe_grouped_gemm",
    "e8_moe_grouped_gemm_ko",
    "e8_moe_dequant",
    "rht128_forward",
})


_E8_KV_EXPORTS = frozenset({
    "E8KVCacheSideState",
    "SUPPORTED_HEAD_DIMS",
    "page_bytes",
    "bytes_per_head_tok",
    "compile_e8_kv_lib",
    "choose_num_splits",
    "compute_max_bs_product",
    "clear_stream_scratch_cache",
    "e8_kv_build_tok_meta",
    "e8_kv_rht_bf16",
    "e8_kv_rht128_bf16",
    "e8_kv_update_ctrl_and_mu",
    "e8_kv_store",
    "e8_kv_flash_decode",
    "e8_kv_dequant_range",
    "e8_kv_prefill_attention_single_seq",
})

_MIXED_EXPORTS = frozenset({
    "SubFP4MixedRuntime",
    "pack_t4x4_e4m3_to_u32",
    "pack_trellis_l14_cpu",
    "trellis_1mad_decode_u14_cpu",
    "apply_rht128_cpu",
    "unapply_rht128_cpu",
    "pack_e8_table16_sm120",
    "pack_e8_res24_sm120",
    "e8_table16_dequant_sm120",
    "trellis_l14_dequant_sm120",
    "e8_res24_dequant_sm120",
    "e8_table16_gemm",
    "e8_table16_fused2_gemm",
    "trellis_l14_gemm",
    "e8_res24_gemm",
    "e8_hot_nvfp4_r64_lm_head",
    "compute_cold_row_ids",
    "dequant_e8_table16_cpu",
    "dequant_trellis_l14_cpu",
    "dequant_e8_res24_cpu",
    "dequant_e8_hot_nvfp4_r64_cpu",
})

_E8_HET12B_EXPORTS = frozenset({
    "HetMoEBucket",
    "pack_e8_12b_u16",
    "pack_e8_12b_u8",
    "repack_e8_12b_schema2c",
    "e8_12b_dequant",
    "e8_12b_dense_gemm",
    "e8_het_moe_forward",
})


_MUSE_V5_EXPORTS = frozenset({
    "MuseV5Runtime",
    "DEFAULT_SCALE4_LEVELS",
    "pack_idx4_u16",
    "unpack_idx4_u16",
    "pack_e8_scale4_sm120",
    "e8_scale4_dequant",
    "e8_scale4_gemm_w2a16",
    "e8_scale4_gemm_w2a8",
    "q8_0_linear",
    "nvfp4_r64_lm_head",
})


def __getattr__(name: str):
    if name in (
        "PACKED_E8_FORMAT",
        "PACKED_E8_SCALE4_V5_FORMAT",
        "PACKED_MUSE_MIXED_V2_FORMAT",
        "resolve_model_dir",
        "export_e8_checkpoint",
        "verify_e8_checkpoint",
        "append_mtp_shard",
    ):
        from . import checkpoint
        return getattr(checkpoint, name)
    if name in _MIXED_EXPORTS:
        from . import ops_mixed
        return getattr(ops_mixed, name)
    if name in _MUSE_V5_EXPORTS:
        from . import ops_muse_v5
        return getattr(ops_muse_v5, name)
    if name in _E8_EXPORTS:
        from . import ops_e8
        return getattr(ops_e8, name)
    if name in _E8_KV_EXPORTS:
        from . import ops_e8_kv
        return getattr(ops_e8_kv, name)
    if name in _E8_HET12B_EXPORTS:
        from . import ops_e8_het12b
        return getattr(ops_e8_het12b, name)
    if name == "NVMePreadLRUEngramTable":
        from . import nvme_engram_lru
        return getattr(nvme_engram_lru, name)
    if name in ("SubFP4MoEV3Runtime", "bifp4_moe_v3_grouped_gemm", "bifp4_moe_v3_grouped_gemm_ko"):
        from . import ops_moe_v3
        return getattr(ops_moe_v3, name)
    if name == "bifp4_moe_grouped_gemm":
        from .ops_moe_v3 import bifp4_moe_v3_grouped_gemm
        return bifp4_moe_v3_grouped_gemm
    if name in ("SubFP4TriMoERuntime", "pack_trifp4_moe", "trifp4_moe_gemm", "trifp4_moe_grouped_gemm", "trifp4_moe_grouped_gemm_ko"):
        from . import ops_trifp4_moe
        return getattr(ops_trifp4_moe, name)
    if name in __all__ and name != "__version__":
        from . import ops
        return getattr(ops, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
