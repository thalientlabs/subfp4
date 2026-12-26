"""
SubFP4 v0.5.3: 1-Bit (`BiFP4`), 1.58-Bit (`TriFP4`), & 2-Bit Lattice (`E8-SubFP4`) Blackwell Serving Stack
=========================================================================================================
Unified Blackwell inference stack covering consumer (`RTX 5090 sm_120a`) and datacenter
(`NVIDIA B300 sm_103a`) GPUs with automatic compute-capability and batch-size dispatch,
`vLLM 0.35.0` plugin integration (`Muse-Glimmer-1.5`, `Qwen4-35B-A3B`, `GLM-5.3-Flash`,
`DeepSeek-V4.1-Flash`, `gpt-oss-120b`), plus `MTP`, `DSpark`, and `DFlash-2` speculative decoding:
  - `BiFP4` (1-bit) & `TriFP4` (1.58-bit) Dense + Single-Launch Fused MoE (`sm_120a` & `sm_103a`).
  - `E8-SubFP4` (`E8-E2M1-1KB-RM13`, `2.0625 bpw` core weight+group-scale payload GS=128 /
    `2.500 bpw` GS=16): Unified zero-duplication Dense + Single-Launch Fused MoE + online fused `RHT_128`.
"""
from __future__ import annotations

__version__ = "0.5.5"

__all__ = [
    "__version__",
    "PACKED_E8_FORMAT",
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


def __getattr__(name: str):
    if name in ("PACKED_E8_FORMAT", "resolve_model_dir", "export_e8_checkpoint", "verify_e8_checkpoint", "append_mtp_shard"):
        from . import checkpoint
        return getattr(checkpoint, name)
    if name in _E8_EXPORTS:
        from . import ops_e8
        return getattr(ops_e8, name)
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
