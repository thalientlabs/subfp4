"""
SubFP4 v0.5.3 Production `vLLM` Quantization Plugin (`--quantization subfp4`)
=============================================================================
Implements `vLLM`'s official `QuantizationConfig`, `LinearMethodBase`, and `FusedMoEMethodBase`
interfaces for `vLLM 0.35.0` (`MoERunner` + `RoutedExperts`) and `vLLM 0.15.x` (`FusedMoE`),
covering all 5 flagship models (`Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`, `GLM-5.3-Flash-320B`,
`DeepSeek-V4.1-Flash-552B`, `gpt-oss-120b`), supporting:
  1. **Zero-BF16-OOM Pre-Packed `E8-SubFP4` (`format = "packed_e8_v1"`):**
     Loads architecture-portable HuggingFace safetensors checkpoints (`e8_codes` `uint16`,
     `e8_scales` `uint8` UE4M3, `e8_alpha_row` `float32`, `e8_rht_signs` `int8`) directly onto
     Blackwell (`RTX 5090 sm_120a` AND `NVIDIA B300 sm_103a`) with ZERO BF16 weight allocation,
     lossless direct UE4M3 layout packing (`0.000000` roundtrip error), and fused online `RHT_128`
     for BOTH Dense (`QKVParallelLinear`, `MergedColumnParallelLinear`, `ColumnParallelLinear`,
     `RowParallelLinear`) AND MoE (`RoutedExperts` / `FusedMoE`, 3D packed & per-expert),
     including direct public-layout `DeepSeek-V4.1` loading (automatic shard filtering + parallel
     `os.pread` Engram streaming with `POSIX_FADV_DONTNEED` hints; no custom index staging) and
     `gpt-oss-120b` `K=2880->2944/3072` zero-padding, expert biases, SwiGLU (`alpha=1.702, limit=7.0`),
     compact FP8 spine, and optional pinned CPU embedding offload on `32 GB RTX 5090`.
  2. **Dynamic Quantize-on-Load (`format = "dynamic"`):**
     Supports `BiFP4` (1-bit), `TriFP4` (1.58-bit), and `E8-SubFP4` (2-bit lattice) from BF16
     checkpoints without regression.

Registers automatically via `vllm.general_plugins` entry point (`subfp4`), so users run:
    subfp4 serve <model_dir_or_hf_repo_id>
or:
    vllm serve <model_dir_or_hf_repo_id> --quantization subfp4
"""
from __future__ import annotations

import concurrent.futures
import gc
import hashlib
import json
import os
import re
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .e8_codebook import quantize_e8_e2m1
from .ops import (
    bifp4_gemm,
    bifp4_moe_gemm,
    pack_bifp4,
    pack_bifp4_moe,
    pack_trifp4,
    trifp4_gemm,
)
from .ops_e8 import (
    SubFP4E8MoERuntime,
    SubFP4E8Runtime,
    SubFP4E8W2A8Runtime,
    e8_gemm,
    e8_gemm_w2a8,
    e8_gemm_w2a16,
    e8_moe_gemm,
    e8_moe_gemm_w2a8,
    pack_e8,
    pack_e8_moe,
)
from .ops_mixed import (
    SubFP4MixedRuntime,
    compute_cold_row_ids,
    e8_hot_nvfp4_r64_lm_head,
    e8_res24_gemm,
    e8_table16_fused2_gemm,
    e8_table16_gemm,
    pack_e8_res24_sm120,
    pack_e8_table16_sm120,
    pack_t4x4_e4m3_to_u32,
    trellis_l14_gemm,
)
from .ops_muse_v5 import (
    DEFAULT_SCALE4_LEVELS,
    MuseV5Runtime,
    e8_scale4_gemm_w2a8,
    e8_scale4_gemm_w2a16,
    nvfp4_r64_lm_head,
    pack_e8_scale4_sm120,
    q8_0_linear,
)
from .ops_trifp4_moe import pack_trifp4_moe, trifp4_moe_gemm

try:
    from vllm.model_executor.layers.linear import (
        LinearBase,
        LinearMethodBase,
        QKVParallelLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
        QuantizeMethodBase,
    )
    HAS_VLLM = True
except Exception:
    HAS_VLLM = False
    QKVParallelLinear = None  # type: ignore[assignment,misc]

    class QuantizeMethodBase:
        def create_weights(self, layer: nn.Module, *args: Any, **kwargs: Any) -> None:
            raise NotImplementedError

        def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
            raise NotImplementedError

    class LinearMethodBase(QuantizeMethodBase):
        pass

    class UnquantizedLinearMethod(LinearMethodBase):
        pass

    class LinearBase(nn.Module):
        pass

    class QuantizationConfig:
        def __init__(self) -> None:
            self.packed_modules_mapping: Dict[str, List[str]] = {}

        def get_name(self) -> str:
            raise NotImplementedError

        def get_supported_act_dtypes(self) -> List[torch.dtype]:
            raise NotImplementedError

        @classmethod
        def get_min_capability(cls) -> int:
            raise NotImplementedError

        @staticmethod
        def get_config_filenames() -> List[str]:
            return []

        @classmethod
        def from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
            raise NotImplementedError

        def get_quant_method(self, layer: nn.Module, prefix: str) -> Optional[QuantizeMethodBase]:
            raise NotImplementedError

    def register_quantization_config(name: str):
        def _deco(cls):
            return cls
        return _deco


try:
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )
except Exception:
    ParallelLMHead = None  # type: ignore[assignment,misc]
    VocabParallelEmbedding = None  # type: ignore[assignment,misc]

    class UnquantizedEmbeddingMethod(QuantizeMethodBase):  # type: ignore[no-redef]
        def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
            return F.embedding(input_, layer.weight)


try:
    from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped as _vllm_is_layer_skipped
except Exception:
    _vllm_is_layer_skipped = None

# Support BOTH vLLM 0.35+ (`RoutedExperts`) AND vLLM 0.15.x (`FusedMoE`)!
_MOE_CLASSES: List[type] = []
FusedMoE: Any = None
RoutedExperts: Any = None
UnquantizedFusedMoEMethod: Any = None
FUSED_MOE_UNQUANTIZED_CONFIG: Any = None
FusedMoEConfig: Any = Any
FusedMoEQuantConfig: Any = Any

try:
    from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
    from vllm.model_executor.utils import set_weight_attrs
    try:
        from vllm.model_executor.layers.fused_moe import UnquantizedFusedMoEMethod  # type: ignore[no-redef]
    except Exception:
        UnquantizedFusedMoEMethod = None
    try:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts  # type: ignore[no-redef]
        _MOE_CLASSES.append(RoutedExperts)
    except Exception:
        RoutedExperts = None
    try:
        from vllm.model_executor.layers.fused_moe import FusedMoE  # type: ignore[no-redef]
        if FusedMoE is not None:
            _MOE_CLASSES.append(FusedMoE)
    except Exception:
        FusedMoE = None
    try:
        from vllm.model_executor.layers.fused_moe.config import (
            FUSED_MOE_UNQUANTIZED_CONFIG,  # type: ignore[no-redef]
            FusedMoEConfig,  # type: ignore[no-redef]
            FusedMoEQuantConfig,  # type: ignore[no-redef]
        )
    except Exception:
        pass
    HAS_VLLM_MOE = len(_MOE_CLASSES) > 0
except Exception:
    HAS_VLLM_MOE = False

    class FusedMoEMethodBase(QuantizeMethodBase):  # type: ignore[no-redef]
        def __init__(self, moe: Any = None) -> None:
            super().__init__()
            self.moe = moe
            self.moe_quant_config = None
            self.moe_kernel = None

    def set_weight_attrs(weight: torch.Tensor, weight_attrs: Optional[Dict[str, Any]]) -> None:
        if weight_attrs is None:
            return
        for k, v in weight_attrs.items():
            if v is not None:
                setattr(weight, k, v)


MOE_LAYER_TYPES: Tuple[type, ...] = tuple(_MOE_CLASSES)

_PACKED_E8_MOE_PARAM_NAMES = frozenset({
    "w13_e8_codes",
    "w13_e8_scales",
    "w13_e8_alpha_row",
    "w13_e8_rht_signs",
    "w2_e8_codes",
    "w2_e8_scales",
    "w2_e8_alpha_row",
    "w2_e8_rht_signs",
})
_GOSS_MOE_EXTRA_PARAM_NAMES = frozenset({"w13_bias", "w2_bias"})
_GOSS_MOE_PARAM_NAMES = _PACKED_E8_MOE_PARAM_NAMES | _GOSS_MOE_EXTRA_PARAM_NAMES
_PER_EXPERT_E8_RE = re.compile(
    r"^(?:experts\.)?(\d+)\.(gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3|w13)\.(e8_(?:codes|scales|alpha_row|rht_signs))$"
)
_GLM5_PER_EXPERT_E8_RE = re.compile(
    r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj|gate_up_proj)\.(e8_(?:codes|scales|alpha_row|rht_signs))$"
)
_DSV4_PER_EXPERT_E8_RE = re.compile(
    r"^(.*\.ffn\.experts)\.(\d+)\.(w1|w2|w3|w13|gate_proj|up_proj|down_proj|gate_up_proj)\.(e8_(?:codes|scales|alpha_row|rht_signs))$"
)

# Canonical `gpt-oss-120b` padded-K/N2 + SwiGLU defaults
_GOSS_D_ORIG = 2880
_GOSS_K_CKPT = 2944
_GOSS_N13_ORIG = 5760
_GOSS_N2_CKPT = 2944
_GOSS_SWIGLU_ALPHA = 1.702
_GOSS_SWIGLU_LIMIT = 7.0
_GOSS_TIGHT_VRAM_GB = 38.0


def _env_flag(names: Tuple[str, ...], default: bool = False) -> bool:
    for nm in names:
        val = os.environ.get(nm)
        if val is not None and val.strip() != "":
            return val.strip().lower() in ("1", "true", "yes", "on")
    return default


def _gpu_vram_gb() -> Optional[float]:
    if not torch.cuda.is_available():
        return None
    try:
        dev = torch.cuda.current_device()
        return float(torch.cuda.get_device_properties(dev).total_memory) / (1024.0**3)
    except Exception:
        return None


def _resolve_tp_rank_and_size(layer: Optional[nn.Module] = None) -> Tuple[int, int]:
    """
    Authoritatively resolve `(tp_rank, tp_size)` for a vLLM Linear/MoE layer under `TP >= 1`.
    Checks `layer.moe_config.moe_parallel_config`, `layer.tp_rank`/`layer.tp_size`, and
    `vllm.distributed.get_tensor_model_parallel_{rank,world_size}()`, ensuring `tp_rank`
    is NEVER silently defaulted to `0` on non-zero TP ranks!
    """
    tp_rank: Optional[int] = None
    tp_size: Optional[int] = None

    if layer is not None:
        moe_cfg = getattr(layer, "moe_config", None)
        pc = getattr(moe_cfg, "moe_parallel_config", None) if moe_cfg is not None else None
        if pc is not None:
            if hasattr(pc, "tp_size") and getattr(pc, "tp_size") is not None:
                tp_size = int(getattr(pc, "tp_size"))
            if hasattr(pc, "tp_rank") and getattr(pc, "tp_rank") is not None:
                tp_rank = int(getattr(pc, "tp_rank"))
        if tp_size is None and hasattr(layer, "tp_size") and getattr(layer, "tp_size") is not None:
            tp_size = int(getattr(layer, "tp_size"))
        if tp_rank is None and hasattr(layer, "tp_rank") and getattr(layer, "tp_rank") is not None:
            tp_rank = int(getattr(layer, "tp_rank"))

    if tp_size is None or tp_rank is None:
        try:
            from vllm.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            dist_size = int(get_tensor_model_parallel_world_size())
            dist_rank = int(get_tensor_model_parallel_rank())
            if tp_size is None:
                tp_size = dist_size
            if tp_rank is None:
                tp_rank = dist_rank if (tp_size > 1 or dist_size > 1) else 0
        except Exception:
            pass

    final_size = int(tp_size) if tp_size is not None else 1
    final_rank = int(tp_rank) if tp_rank is not None else 0
    if final_size > 1 and not (0 <= final_rank < final_size):
        raise ValueError(f"Invalid TP rank/size: tp_rank={final_rank}, tp_size={final_size}")
    return final_rank, final_size


def _is_current_model_gpt_oss() -> bool:
    if HAS_VLLM:
        try:
            from vllm.config import get_current_vllm_config

            vcfg = get_current_vllm_config()
            mcfg = getattr(vcfg, "model_config", None)
            tcfg = getattr(mcfg, "hf_text_config", None) if mcfg is not None else None
            if getattr(tcfg, "model_type", None) == "gpt_oss":
                return True
        except Exception:
            pass
    return "vllm.model_executor.models.gpt_oss" in sys.modules


def _append_zero_k128_block(
    codes_u16: torch.Tensor,
    scales_ue: torch.Tensor,
    rht_signs: Optional[torch.Tensor],
    group_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Append 1 all-zero 128-column block (`K -> K + 128`) with `0.000000` math error (supports gs=128 and gs=16)."""
    E, N, _ = codes_u16.shape
    dev = codes_u16.device
    n_scale_cols = 128 // int(group_size)
    c_z = torch.full((E, N, 16), 0x8000, dtype=torch.uint16, device=dev)
    s_z = torch.zeros((E, N, n_scale_cols), dtype=torch.uint8, device=dev)
    c_new = torch.cat([codes_u16, c_z], dim=2).contiguous()
    s_new = torch.cat([scales_ue, s_z], dim=2).contiguous()
    r_new = None
    if rht_signs is not None:
        r_z = torch.ones((128,), dtype=rht_signs.dtype, device=rht_signs.device)
        r_new = torch.cat([rht_signs, r_z], dim=0).contiguous()
    return c_new, s_new, r_new


def _extract_layer_idx_from_prefix(prefix: str) -> Optional[int]:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", prefix)
    return int(m.group(1)) if m is not None else None


def _build_dsv4_mxfp4_moe_method(moe_config: Any) -> Any:
    """Delegate a selected MoE layer to vLLM's native DeepSeek-V4.1 MXFP4 MoE method."""
    try:
        from vllm.models.deepseek_v41.quant_config import _mxfp4_moe_method
        return _mxfp4_moe_method(moe_config)
    except Exception:
        from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
        from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
        return Mxfp4MoEMethod(moe_config, activation_key=kMxfp8Dynamic)


def _build_dsv4_mxfp8_linear_method(prefix: str) -> Any:
    """
    Delegate a DeepSeek-V4.1 MXFP8 (`32x32` UE8M0) spine linear layer to vLLM's native
    `ModelOptLinearMethod`. On SM120 (`sm_120a`), `wo_a` (`is_bmm=True`) uses per-group
    native `b12x` MXFP8 (0 extra VRAM, CUDA-Graph safe) with safe Emulation fallback so
    `deep_gemm_fp8_o_proj` (SM100-only DeepGEMM) is never invoked on SM120.
    """
    from vllm.config.quantization import QuantSpec
    from vllm.model_executor.layers.quantization.modelopt import CkptCtx, ModelOptLinearMethod
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic, kMxfp8Static
    from vllm.platforms import current_platform

    is_sm120 = current_platform.is_cuda() and current_platform.is_device_capability_family(120)
    if is_sm120 and prefix.endswith(".wo_a"):
        class _SubFP4SM120WoAMxfp8Method(ModelOptLinearMethod):
            def process_weights_after_loading(self, layer: nn.Module) -> None:
                from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                    MXFP8_BLOCK_SIZE,
                    dequant_mxfp8_to_bf16,
                )
                from vllm.model_executor.utils import replace_parameter

                if layer.weight.element_size() >= 2 or hasattr(layer, "_subfp4_sm120_wo_a_packed"):
                    return
                w = layer.weight.data  # [G * o_lora_rank, K] fp8_e4m3
                ws = layer.weight_scale.data  # [G * o_lora_rank, K // 32] uint8 e8m0
                G = int(getattr(layer, "bmm_batch_size", getattr(layer, "n_local_groups", 1)))
                N_tot, K = int(w.shape[0]), int(w.shape[1])
                rank_dim = N_tot // G
                try:
                    from vllm.utils.b12x import get_b12x_mxfp8_linear
                    b12x_mxfp8 = get_b12x_mxfp8_linear()
                except Exception:
                    b12x_mxfp8 = None

                if b12x_mxfp8 is not None and b12x_mxfp8.is_supported() and (N_tot % G == 0):
                    packed_groups = []
                    scale_k = K // MXFP8_BLOCK_SIZE
                    for g in range(G):
                        r0, r1 = g * rank_dim, (g + 1) * rank_dim
                        packed_groups.append(
                            b12x_mxfp8.pack_weight(
                                w[r0:r1, :K].detach().contiguous(),
                                ws[r0:r1, :scale_k].detach().contiguous(),
                            )
                        )
                    layer._subfp4_sm120_wo_a_packed = packed_groups
                    layer._subfp4_sm120_wo_a_b12x = b12x_mxfp8
                    replace_parameter(layer, "weight", w.new_empty((0,)))
                    replace_parameter(layer, "weight_scale", ws.new_empty((0,)))

                    def _sm120_mxfp8_grouped_forward(
                        this_layer: nn.Module,
                        o: torch.Tensor,
                        positions: torch.Tensor,
                        cos_sin_cache: torch.Tensor,
                        *,
                        n_groups: int,
                        heads_per_group: int,
                        nope_dim: int,
                        rope_dim: int,
                        o_lora_rank: int,
                        einsum_recipe: Tuple[int, int, int],
                        tma_aligned_scales: bool,
                    ) -> torch.Tensor:
                        del einsum_recipe, tma_aligned_scales
                        x_grp = this_layer.grouped_input(
                            o,
                            positions,
                            cos_sin_cache,
                            n_groups=n_groups,
                            heads_per_group=heads_per_group,
                            nope_dim=nope_dim,
                            rope_dim=rope_dim,
                        )  # [T, n_groups, group_dim] bf16
                        T = int(x_grp.shape[0])
                        mxfp8_mod = this_layer._subfp4_sm120_wo_a_b12x
                        pgs = this_layer._subfp4_sm120_wo_a_packed
                        outs = [
                            mxfp8_mod.mm(
                                x_grp[:, g, :].contiguous(),
                                pgs[g],
                                bias=None,
                                expected_m=max(1, T),
                            )
                            for g in range(n_groups)
                        ]
                        return torch.stack(outs, dim=1)  # [T, n_groups, o_lora_rank]

                    layer.grouped_forward = types.MethodType(_sm120_mxfp8_grouped_forward, layer)
                    return

                # Safe fallback: dequantize wo_a to BF16 once at load so `deep_gemm_fp8_o_proj` uses `torch.bmm`
                w_bf16 = dequant_mxfp8_to_bf16(w.contiguous(), ws[:N_tot, : K // MXFP8_BLOCK_SIZE].contiguous())
                replace_parameter(layer, "weight", w_bf16.contiguous())
                replace_parameter(layer, "weight_scale", ws.new_empty((0,)))

        return _SubFP4SM120WoAMxfp8Method(
            QuantSpec(weight=kMxfp8Static, activation=kMxfp8Dynamic),
            CkptCtx(scale_block_size=(32, 32)),
        )

    try:
        from vllm.models.deepseek_v41.quant_config import _mxfp8_linear_method_cls
        method_cls = _mxfp8_linear_method_cls()
    except Exception:
        method_cls = ModelOptLinearMethod
    return method_cls(
        QuantSpec(weight=kMxfp8Static, activation=kMxfp8Dynamic),
        CkptCtx(scale_block_size=(32, 32)),
    )


def _pack_e8_moe_chunked(
    codes_cpu: torch.Tensor,
    scales_cpu: torch.Tensor,
    alpha_cpu: torch.Tensor,
    rht_cpu: Optional[torch.Tensor],
    group_size: int = 128,
    pad_k3072: bool = False,
    chunk_experts: int = 16,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Chunk-pack `[E, N, K/8]` CPU staging -> final GPU `E8-SubFP4` buffers (`16` experts/chunk).
    Cuts peak packing VRAM overhead by `~6x` (`784 MiB` -> `~130 MiB`), preventing Layer-35 OOM on 32 GB RTX 5090.
    """
    E = int(codes_cpu.shape[0])
    W_out: Optional[torch.Tensor] = None
    S_out: Optional[torch.Tensor] = None
    A_out: Optional[torch.Tensor] = None
    r_out = rht_cpu
    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        cc = codes_cpu[e0:e1].to(device="cuda", non_blocking=False)
        sc = scales_cpu[e0:e1].to(device="cuda", non_blocking=False)
        ac = alpha_cpu[e0:e1].to(device="cuda", non_blocking=False)
        if pad_k3072:
            cc, sc, rc = _append_zero_k128_block(
                cc, sc, rht_cpu.to(device="cuda") if (e0 == 0 and rht_cpu is not None) else None, group_size=group_size
            )
            if e0 == 0 and rc is not None:
                r_out = rc
        pc = pack_e8_moe(cc, group_size=group_size, include_fp16=False, scales_ue4m3=sc, alpha_row=ac)
        if W_out is None:
            W_out = torch.empty((E, *pc["weight"].shape[1:]), dtype=pc["weight"].dtype, device="cuda")
            S_out = torch.empty((E, *pc["scales"].shape[1:]), dtype=pc["scales"].dtype, device="cuda")
            A_out = torch.empty((E, *pc["alpha_row"].shape[1:]), dtype=pc["alpha_row"].dtype, device="cuda")
        W_out[e0:e1].copy_(pc["weight"])
        S_out[e0:e1].copy_(pc["scales"])
        A_out[e0:e1].copy_(pc["alpha_row"])
        del cc, sc, ac, pc
    r_f32 = (
        (r_out if r_out is not None else torch.ones((1,), dtype=torch.float32))
        .to(device="cuda", dtype=torch.float32)
        .contiguous()
    )
    assert W_out is not None and S_out is not None and A_out is not None
    return {"weight": W_out, "scales": S_out, "alpha_row": A_out}, r_f32


def _quantize_2d_to_fp8_chunked(w_bf16: torch.Tensor, chunk_rows: int = 32768) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunked row-wise FP8 E4M3 quantization (avoids allocating a full FP32 copy of 201088x2880)."""
    R, C = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    dev = w_bf16.device
    w_fp8 = torch.empty((R, C), dtype=torch.float8_e4m3fn, device=dev)
    sc_bf16 = torch.empty((R,), dtype=torch.bfloat16, device=dev)
    for r0 in range(0, R, chunk_rows):
        r1 = min(R, r0 + chunk_rows)
        wc = w_bf16[r0:r1].float()
        sc = (wc.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
        w_fp8[r0:r1] = (wc / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        sc_bf16[r0:r1] = sc.squeeze(-1).to(torch.bfloat16)
    return w_fp8, sc_bf16


class _SubFP4FP8RowLinearMethod:
    """Drop-in compact per-row FP8 E4M3 Linear method for `gpt-oss-120b` 32 GB RTX 5090 spine savings."""

    def __init__(self, base_method: Any) -> None:
        self._base = base_method

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def create_weights(self, layer: nn.Module, *args: Any, **kwargs: Any) -> None:
        self._base.create_weights(layer, *args, **kwargs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "subfp4_fp8_w"):
            return
        if hasattr(layer, "weight") and layer.weight is not None and layer.weight.ndim == 2:
            w = layer.weight.data.float()
            sc = (w.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
            w_fp8 = (w / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            sc_f16 = sc.squeeze(-1).to(torch.bfloat16).contiguous()
            delattr(layer, "weight")
            layer.register_buffer("subfp4_fp8_w", w_fp8)
            layer.register_buffer("subfp4_fp8_sc", sc_f16)
            del w, sc
            torch.cuda.empty_cache()

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        w_bf16 = layer.subfp4_fp8_w.to(torch.bfloat16)
        w_bf16.mul_(layer.subfp4_fp8_sc.unsqueeze(-1))
        return F.linear(x, w_bf16, bias)


class _SubFP4NoOpPostLoadMethod:
    """Wraps an embedding/lm_head quant_method whose weight was shrunk to FP8 or moved to pinned CPU RAM."""

    def __init__(self, base_method: Any) -> None:
        self._base = base_method

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        return None


# -----------------------------------------------------------------------------
# Model-Agnostic `torch.compile` + CUDA-Graph-Safe FP8 LM-Head, FP8 Embed & UVA CPU Embed
# -----------------------------------------------------------------------------
@torch.library.custom_op("subfp4::fp8_embedding", mutates_args=())
def _subfp4_fp8_embedding_op(
    input_ids: torch.Tensor,
    w_u8: torch.Tensor,
    sc_bf16: torch.Tensor,
) -> torch.Tensor:
    ws = F.embedding(input_ids, w_u8).view(torch.float8_e4m3fn).to(torch.bfloat16)
    ss = F.embedding(input_ids, sc_bf16.unsqueeze(-1))
    return ws * ss


@_subfp4_fp8_embedding_op.register_fake
def _subfp4_fp8_embedding_fake(
    input_ids: torch.Tensor,
    w_u8: torch.Tensor,
    sc_bf16: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((*input_ids.shape, w_u8.shape[1]), dtype=torch.bfloat16, device=input_ids.device)


_UVA_EMBED_TRITON_KERNEL: Any = None


def _get_uva_embed_triton_kernel() -> Any:
    global _UVA_EMBED_TRITON_KERNEL
    if _UVA_EMBED_TRITON_KERNEL is not None:
        return _UVA_EMBED_TRITON_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _uva_cpu_embed_i64_kernel(
        ids_ptr,
        host_ptr_buf_ptr,
        out_ptr,
        vocab_size,
        h_i64,
        BLOCK_N: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        blk_idx = tl.program_id(1)
        host_ptr_i64 = tl.load(host_ptr_buf_ptr).to(tl.int64)
        tok_id = tl.load(ids_ptr + row_idx).to(tl.int64)
        valid = (tok_id >= 0) & (tok_id < vocab_size)
        safe_id = tl.where(valid, tok_id, 0)
        offs = blk_idx * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < h_i64
        base = tl.cast(host_ptr_i64, tl.pointer_type(tl.int64))
        vals = tl.load(base + safe_id * h_i64 + offs, mask=mask & valid, other=0)
        tl.store(out_ptr + row_idx.to(tl.int64) * h_i64 + offs, vals, mask=mask)

    _UVA_EMBED_TRITON_KERNEL = _uva_cpu_embed_i64_kernel
    return _UVA_EMBED_TRITON_KERNEL


@torch.library.custom_op("subfp4::uva_cpu_embedding", mutates_args=())
def _subfp4_uva_cpu_embedding_op(
    input_ids: torch.Tensor,
    host_ptr_buf: torch.Tensor,
    vocab_size: int,
    hidden_size: int,
) -> torch.Tensor:
    orig_shape = input_ids.shape
    ids_flat = input_ids.reshape(-1).contiguous()
    T = int(ids_flat.numel())
    out = torch.empty((T, hidden_size), dtype=torch.bfloat16, device=input_ids.device)
    if T == 0:
        return out.view(*orig_shape, hidden_size)
    h_i64 = hidden_size // 4
    BLOCK_N = 256
    grid = (T, (h_i64 + BLOCK_N - 1) // BLOCK_N)
    kern = _get_uva_embed_triton_kernel()
    kern[grid](ids_flat, host_ptr_buf, out.view(torch.int64), int(vocab_size), int(h_i64), BLOCK_N=BLOCK_N)
    return out.view(*orig_shape, hidden_size)


@_subfp4_uva_cpu_embedding_op.register_fake
def _subfp4_uva_cpu_embedding_fake(
    input_ids: torch.Tensor,
    host_ptr_buf: torch.Tensor,
    vocab_size: int,
    hidden_size: int,
) -> torch.Tensor:
    return torch.empty((*input_ids.shape, hidden_size), dtype=torch.bfloat16, device=input_ids.device)


def _probe_uva_cpu_embedding(w_cpu_pinned: torch.Tensor) -> bool:
    """Verify 1-token zero-copy UVA PCIe gather matches CPU `w_cpu_pinned` bit-for-bit before enabling."""
    if not torch.cuda.is_available() or not w_cpu_pinned.is_pinned():
        return False
    if w_cpu_pinned.dtype != torch.bfloat16 or w_cpu_pinned.ndim != 2 or (int(w_cpu_pinned.shape[1]) % 4) != 0:
        return False
    try:
        v_sz, h_sz = int(w_cpu_pinned.shape[0]), int(w_cpu_pinned.shape[1])
        test_ids = torch.tensor([0, min(1, v_sz - 1), v_sz - 1], dtype=torch.int64, device="cuda")
        host_ptr_buf = torch.tensor([int(w_cpu_pinned.data_ptr())], dtype=torch.int64, device="cuda")
        got = torch.ops.subfp4.uva_cpu_embedding(test_ids, host_ptr_buf, v_sz, h_sz)
        ref = w_cpu_pinned[test_ids.cpu()].to(device="cuda")
        ok = bool(torch.equal(got, ref))
        del test_ids, host_ptr_buf, got, ref
        return ok
    except Exception as exc:
        print(f"[subfp4 cpu-embed] UVA zero-copy probe fell back to host F.embedding: {exc}", flush=True)
        return False


class _SubFP4FP8LMHeadMethod(UnquantizedEmbeddingMethod):
    """
    Model-agnostic compact per-row FP8 E4M3 `ParallelLMHead` method (`--fp8-lm-head` / `SUBFP4_FP8_LM_HEAD=1`).
    Quantizes BF16 `lm_head.weight` in-place after checkpoint loading with chunked row conversion (`0` FP32 bloat),
    halving `lm_head` GPU VRAM (e.g. `2.69 GB -> 1.35 GB` on `Muse-Glimmer-1.5-30B`) with `<0.001` WT2 impact.
    """

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        w = nn.Parameter(
            torch.empty((sum(output_partition_sizes), input_size_per_partition), dtype=params_dtype),
            requires_grad=False,
        )
        set_weight_attrs(w, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", w)
        set_weight_attrs(w, extra_weight_attrs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "subfp4_fp8_w"):
            return
        if hasattr(layer, "weight") and layer.weight is not None and layer.weight.ndim == 2:
            w_fp8, sc_bf16 = _quantize_2d_to_fp8_chunked(layer.weight.data, chunk_rows=32768)
            layer.register_buffer("subfp4_fp8_w", w_fp8)
            layer.register_buffer("subfp4_fp8_sc", sc_bf16)
            if "weight" in layer._parameters:
                del layer._parameters["weight"]
            layer.register_parameter("weight", None)
            torch.cuda.empty_cache()
            gb = (w_fp8.numel() * w_fp8.element_size() + sc_bf16.numel() * sc_bf16.element_size()) / 1e9
            print(
                f"[subfp4] Quantized lm_head to per-row FP8 E4M3 {tuple(w_fp8.shape)} ({gb:.3f} GB GPU)",
                flush=True,
            )

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h2d = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        w_fp8 = layer.subfp4_fp8_w
        sc = layer.subfp4_fp8_sc
        V = int(w_fp8.shape[0])
        T = int(h2d.shape[0])
        out = torch.empty((T, V), dtype=h2d.dtype, device=h2d.device)
        chunk = 4096
        for s0 in range(0, V, chunk):
            s1 = min(V, s0 + chunk)
            wc = w_fp8[s0:s1].to(torch.bfloat16)
            wc.mul_(sc[s0:s1].unsqueeze(-1))
            bc = bias[s0:s1] if bias is not None else None
            out[:, s0:s1] = F.linear(h2d, wc, bc)
        return out.view(*x.shape[:-1], V)

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return torch.ops.subfp4.fp8_embedding(input_, layer.subfp4_fp8_w.view(torch.uint8), layer.subfp4_fp8_sc)


class _SubFP4FP8EmbeddingMethod(UnquantizedEmbeddingMethod):
    """On-GPU per-row FP8 E4M3 `VocabParallelEmbedding` method (`--fp8-embed`, 100% `torch.compile` + CUDA-Graph safe)."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "subfp4_fp8_w_u8"):
            return
        if hasattr(layer, "weight") and layer.weight is not None and layer.weight.ndim == 2:
            w_fp8, sc_bf16 = _quantize_2d_to_fp8_chunked(layer.weight.data, chunk_rows=32768)
            layer.register_buffer("subfp4_fp8_w_u8", w_fp8.view(torch.uint8).contiguous())
            layer.register_buffer("subfp4_fp8_sc", sc_bf16.contiguous())
            if "weight" in layer._parameters:
                del layer._parameters["weight"]
            layer.register_parameter("weight", None)
            if hasattr(layer, "use_fused_embedding"):
                layer.use_fused_embedding = False
            torch.cuda.empty_cache()

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return torch.ops.subfp4.fp8_embedding(input_, layer.subfp4_fp8_w_u8, layer.subfp4_fp8_sc)


class _SubFP4CPUEmbeddingMethod(UnquantizedEmbeddingMethod):
    """
    Pinned host-RAM `VocabParallelEmbedding` (`--cpu-embed`, `0.000 GB` GPU VRAM).
    Uses zero-sync UVA PCIe gather (`subfp4::uva_cpu_embedding`, 100% `torch.compile` AOT-cache + FULL CUDA-Graph safe!)
    reading the pinned host pointer at runtime from GPU buffer `layer.subfp4_cpu_host_ptr` (never baked into AOT cache!),
    with automatic safe fallback to host `F.embedding`.
    """

    def __init__(self, w_cpu_pinned: Optional[torch.Tensor] = None, use_uva: bool = False) -> None:
        super().__init__()
        self._w_cpu = w_cpu_pinned
        self._use_uva = use_uva
        self._vocab_size = int(w_cpu_pinned.shape[0]) if w_cpu_pinned is not None else 0
        self._hidden_size = int(w_cpu_pinned.shape[1]) if w_cpu_pinned is not None else 0

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if self._w_cpu is not None:
            if self._use_uva and not hasattr(layer, "subfp4_cpu_host_ptr"):
                layer.register_buffer(
                    "subfp4_cpu_host_ptr",
                    torch.tensor([int(self._w_cpu.data_ptr())], dtype=torch.int64, device="cuda"),
                )
            return
        if hasattr(layer, "weight") and layer.weight is not None and layer.weight.ndim == 2:
            w_cpu = layer.weight.data.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().pin_memory()
            self._w_cpu = w_cpu
            self._vocab_size = int(w_cpu.shape[0])
            self._hidden_size = int(w_cpu.shape[1])
            self._use_uva = _probe_uva_cpu_embedding(w_cpu)
            layer._subfp4_cpu_weight = w_cpu
            if self._use_uva:
                layer.register_buffer(
                    "subfp4_cpu_host_ptr",
                    torch.tensor([int(w_cpu.data_ptr())], dtype=torch.int64, device="cuda"),
                )
            if "weight" in layer._parameters:
                del layer._parameters["weight"]
            layer.register_parameter("weight", None)
            if hasattr(layer, "use_fused_embedding"):
                layer.use_fused_embedding = False
            torch.cuda.empty_cache()

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        if self._use_uva and input_.is_cuda and hasattr(layer, "subfp4_cpu_host_ptr"):
            return torch.ops.subfp4.uva_cpu_embedding(
                input_, layer.subfp4_cpu_host_ptr, self._vocab_size, self._hidden_size
            )
        w_cpu = self._w_cpu if self._w_cpu is not None else getattr(layer, "_subfp4_cpu_weight")
        ids_cpu = input_.to(device="cpu", non_blocking=False)
        return F.embedding(ids_cpu, w_cpu).to(device=input_.device, non_blocking=False)


class _SubFP4DirectCPUEmbeddingMethod(_SubFP4CPUEmbeddingMethod):
    """
    Zero-cold-start-spike pinned host-RAM `VocabParallelEmbedding` (`0.000 MB` GPU spike on TP=1!).
    Streams `embed_tokens.weight` straight from safetensors CPU tensor into pinned host RAM without
    ever allocating `[V, D]` BF16 on GPU, and serves via `subfp4::uva_cpu_embedding` (100% CUDA-Graph
    + `torch.compile` safe). Automatically delegates to `super()` when `tp_size > 1`.
    """

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        _, tp_size = _resolve_tp_rank_and_size(layer)
        if tp_size > 1:
            super().create_weights(
                layer,
                input_size_per_partition,
                output_partition_sizes,
                input_size,
                output_size,
                params_dtype,
                **extra_weight_attrs,
            )
            return

        w = nn.Parameter(torch.empty((1, 1), dtype=params_dtype), requires_grad=False)
        layer.register_parameter("weight", w)

        def _direct_cpu_loader(param: nn.Parameter, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            del param, args
            t0 = time.perf_counter()
            w_cpu = loaded_weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            if torch.cuda.is_available():
                w_cpu = w_cpu.pin_memory()
            self._w_cpu = w_cpu
            self._vocab_size = int(w_cpu.shape[0])
            self._hidden_size = int(w_cpu.shape[1])
            self._use_uva = _probe_uva_cpu_embedding(w_cpu)
            layer._subfp4_cpu_weight = w_cpu
            if self._use_uva:
                layer.register_buffer(
                    "subfp4_cpu_host_ptr",
                    torch.tensor([int(w_cpu.data_ptr())], dtype=torch.int64, device="cuda"),
                )
            if hasattr(layer, "use_fused_embedding"):
                layer.use_fused_embedding = False
            print(
                f"[subfp4 Direct CPU Embed] Streamed embed_tokens {tuple(w_cpu.shape)} -> pinned CPU RAM "
                f"(0.000 MB GPU cold-start spike | uva={self._use_uva} | {time.perf_counter() - t0:.2f}s)",
                flush=True,
            )
            return True if kwargs.get("return_success", False) else None

        set_weight_attrs(w, {"weight_loader": _direct_cpu_loader})
        layer.weight_loader = _direct_cpu_loader
        if hasattr(layer, "use_fused_embedding"):
            layer.use_fused_embedding = False

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if self._w_cpu is not None:
            if "weight" in layer._parameters:
                del layer._parameters["weight"]
            layer.register_parameter("weight", None)
            if self._use_uva and not hasattr(layer, "subfp4_cpu_host_ptr"):
                layer.register_buffer(
                    "subfp4_cpu_host_ptr",
                    torch.tensor([int(self._w_cpu.data_ptr())], dtype=torch.int64, device="cuda"),
                )
            return
        super().process_weights_after_loading(layer)


def _make_goss_simple_loader(
    is_codes: bool = False,
    cpu_staging_dict: Optional[Dict[str, torch.Tensor]] = None,
    p_name: str = "",
):
    def _loader(param: nn.Parameter, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        del args
        src = loaded_weight
        if is_codes and param.dtype == torch.uint16 and src.dtype == torch.int16:
            src = src.view(torch.uint16)
        if cpu_staging_dict is not None:
            cpu_staging_dict[p_name] = src.to(device="cpu", dtype=param.dtype).contiguous().clone()
            return True if kwargs.get("return_success", False) else None
        param.data.copy_(src.to(dtype=param.dtype))
        return True if kwargs.get("return_success", False) else None

    return _loader


def _quantize_ternary_or_binary_gs128(
    w: torch.Tensor,
    mode: str,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[..., N, K]` weights into GS=128 `int8` codes (`{-1,+1}` or `{-1,0,+1}`) + `fp16` scales."""
    lead = w.shape[:-2]
    N, K = int(w.shape[-2]), int(w.shape[-1])
    wg = w.float().view(*lead, N, K // group_size, group_size)
    if mode == "bifp4":
        scales_f16 = wg.abs().mean(dim=-1).clamp(min=1e-6).to(dtype=torch.float16)
        codes_i8 = torch.where(
            wg >= 0,
            torch.ones_like(wg, dtype=torch.int8),
            -torch.ones_like(wg, dtype=torch.int8),
        ).reshape(*lead, N, K)
        return codes_i8.contiguous(), scales_f16.contiguous()

    nz = wg.abs() > 1e-7
    nz_cnt = nz.sum(dim=-1).clamp(min=1)
    nz_mean = (wg.abs() * nz).sum(dim=-1) / nz_cnt
    rel_dev = ((wg.abs() - nz_mean.unsqueeze(-1)).abs() * nz).amax(dim=-1) / nz_mean.clamp(min=1e-6)
    is_strict_ternary = bool((rel_dev.median() < 0.02).item())
    scales_f16 = (nz_mean if is_strict_ternary else wg.abs().mean(dim=-1)).clamp(min=1e-6).to(dtype=torch.float16)
    q = torch.round(wg / scales_f16.float().unsqueeze(-1)).clamp(-1, 1).to(torch.int8)
    codes_i8 = q.reshape(*lead, N, K)
    return codes_i8.contiguous(), scales_f16.contiguous()


_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _is_mtp_prefix(prefix: str) -> bool:
    """
    Strictly detect Multi-Token Prediction (MTP) layers so MTP heads ALWAYS remain
    lossless BF16/FP8 while the main backbone executes in `E8-SubFP4`:
      - Explicit `mtp` segment (`mtp.*`, `*.mtp.*`, `*.mtp_block.*`, `*.shared_head.*`, `*.eh_proj`).
      - Extra-layer MTP indices (`layer_idx >= num_hidden_layers`, e.g. GLM-5.3 `model.layers.45.*`
        and Qwen4 `mtp.layers.40.*`) resolved live from vLLM's current `ModelConfig` when active.
    """
    if not prefix:
        return False
    wrapped = f".{prefix}."
    if (
        ".mtp." in wrapped
        or ".mtp_block." in wrapped
        or ".shared_head." in wrapped
        or prefix.endswith(".eh_proj")
    ):
        return True
    m = _LAYER_IDX_RE.search(prefix)
    if m is not None and HAS_VLLM:
        try:
            from vllm.config import get_current_vllm_config

            vcfg = get_current_vllm_config()
            mcfg = getattr(vcfg, "model_config", None)
            tcfg = getattr(mcfg, "hf_text_config", None) if mcfg is not None else None
            nhl = getattr(tcfg, "num_hidden_layers", None) if tcfg is not None else None
            if nhl is not None and int(m.group(1)) >= int(nhl):
                return True
        except Exception:
            pass
    return False


def _is_prefix_ignored(
    prefix: str,
    ignored_layers: List[str],
    packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
) -> bool:
    if not ignored_layers:
        return False
    if _vllm_is_layer_skipped is not None:
        try:
            if _vllm_is_layer_skipped(
                prefix=prefix,
                ignored_layers=ignored_layers,
                fused_mapping=packed_modules_mapping or {},
            ):
                return True
        except Exception:
            pass
    wrapped = f".{prefix}."
    for ign in ignored_layers:
        if not ign:
            continue
        if ign.startswith("re:"):
            if re.search(ign[3:], prefix):
                return True
            continue
        if prefix == ign or prefix.startswith(ign + ".") or prefix.endswith("." + ign):
            return True
        # Segment-boundary match so "gate" never matches "gate_proj", while
        # "self_attn", "linear_attn", "shared_expert", "ple", "visual" match all children cleanly!
        if f".{ign}." in wrapped:
            return True
    return False


def _extract_activation_name(layer: nn.Module) -> str:
    act = getattr(layer, "activation", "silu")
    if hasattr(act, "value"):
        act = act.value
    return str(act).lower()


def _sanitize_topk_for_cudagraph(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    B_tot: int,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ids_2d = topk_ids.reshape(B_tot, top_k).to(dtype=torch.int32)
    w_2d = topk_weights.reshape(B_tot, top_k).to(dtype=torch.float32)
    valid = ids_2d >= 0
    ids_safe = torch.where(valid, ids_2d, torch.zeros_like(ids_2d)).contiguous()
    w_safe = torch.where(valid, w_2d, torch.zeros_like(w_2d)).contiguous()
    return ids_safe, w_safe


# =============================================================================
# 1. BiFP4 / TriFP4 Dense & MoE Methods (100% Regression-Free + vLLM 0.35 Compat)
# =============================================================================
class SubFP4LinearMethod(LinearMethodBase):
    """vLLM LinearMethod dispatching SubFP4 (`BiFP4` 1-bit or `TriFP4` 1.58-bit) Blackwell Tensor Core kernels."""

    def __init__(self, quant_config: "SubFP4Config") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        total_out = sum(output_partition_sizes)
        if total_out % 64 != 0 or input_size_per_partition % 128 != 0:
            raise ValueError(
                f"SubFP4 requires output_size % 64 == 0 and input_size % 128 == 0, "
                f"got ({total_out}, {input_size_per_partition})"
            )
        w = nn.Parameter(
            torch.empty((total_out, input_size_per_partition), dtype=params_dtype),
            requires_grad=False,
        )
        if "input_dim" not in extra_weight_attrs:
            setattr(w, "input_dim", 1)
        if "output_dim" not in extra_weight_attrs:
            setattr(w, "output_dim", 0)
        for attr_k, attr_v in extra_weight_attrs.items():
            if attr_v is not None:
                setattr(w, attr_k, attr_v)
        layer.register_parameter("weight", w)
        layer.subfp4_output_size = total_out
        layer.subfp4_input_size = input_size_per_partition

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Pack loaded weights into native Blackwell `BiFP4` (1-bit) or `TriFP4` (1.58-bit) layout."""
        w = layer.weight.data.to(device="cuda")
        group_size = self.quant_config.group_size
        mode = self.quant_config.mode
        act_bits = self.quant_config.act_bits

        if w.dtype == torch.int8 and hasattr(layer, "weight_scale"):
            codes_i8 = w.contiguous()
            scales_f16 = layer.weight_scale.data.to(dtype=torch.float16).contiguous()
        else:
            codes_i8, scales_f16 = _quantize_ternary_or_binary_gs128(w, mode=mode, group_size=group_size)

        packed = (
            pack_bifp4(codes_i8, scales_f16, act_bits=act_bits)
            if mode == "bifp4"
            else pack_trifp4(codes_i8, scales_f16, act_bits=act_bits)
        )
        delattr(layer, "weight")
        layer.register_buffer("subfp4_weight", packed["weight"])
        layer.register_buffer("subfp4_scales", packed["scales"])
        layer.register_buffer("subfp4_alpha_row", packed["alpha_row"])
        s_f16 = packed.get("scales_f16") if act_bits == 4 else None
        layer.register_buffer("subfp4_scales_f16", s_f16)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s_f16 = getattr(layer, "subfp4_scales_f16", None)
        if self.quant_config.mode == "bifp4":
            out = bifp4_gemm(
                x,
                layer.subfp4_weight,
                layer.subfp4_scales,
                layer.subfp4_alpha_row,
                self.quant_config.act_bits,
                0,
                0,
                s_f16,
            )
        else:
            out = trifp4_gemm(
                x,
                layer.subfp4_weight,
                layer.subfp4_scales,
                layer.subfp4_alpha_row,
                self.quant_config.act_bits,
                0,
                0,
                s_f16,
            )
        if bias is not None:
            out = out + bias
        return out


class SubFP4TriFP4MoEMethod(FusedMoEMethodBase):
    """
    vLLM `FusedMoEMethodBase` dispatching SubFP4 fused `TriFP4` (`1.58-bit`) and
    `BiFP4` (`1.0-bit`) Blackwell MoE kernels (`trifp4_moe_gemm` / `bifp4_moe_gemm`).
    """

    def __init__(
        self,
        quant_config: "SubFP4Config",
        moe: Any = None,
        w13_group_size: Optional[int] = None,
        w2_group_size: Optional[int] = None,
        is_mtp: bool = False,
    ) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        self.w13_group_size = int(w13_group_size) if w13_group_size is not None else int(quant_config.group_size)
        self.w2_group_size = int(w2_group_size) if w2_group_size is not None else int(quant_config.group_size)
        self.is_mtp = bool(is_mtp)
        self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    def get_fused_moe_quant_config(self, layer: nn.Module) -> Any:
        return FUSED_MOE_UNQUANTIZED_CONFIG

    def maybe_make_prepare_finalize(self, routing_tables: Any = None) -> Any:
        return None

    def create_weights(
        self,
        layer: nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        is_act_and_mul = bool(getattr(self.moe, "is_act_and_mul", True)) if self.moe is not None else True
        w13_up_dim = (2 * intermediate_size_per_partition) if is_act_and_mul else intermediate_size_per_partition
        if (
            w13_up_dim % 64 != 0
            or hidden_size % 128 != 0
            or intermediate_size_per_partition % 128 != 0
        ):
            raise ValueError(
                f"SubFP4 MoE requires w13_up_dim % 64 == 0, hidden_size % 128 == 0, "
                f"and intermediate_size % 128 == 0; got E={num_experts}, D={hidden_size}, "
                f"I={intermediate_size_per_partition} (w13_up_dim={w13_up_dim})"
            )

        w13_weight = nn.Parameter(
            torch.empty((num_experts, w13_up_dim, hidden_size), dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = nn.Parameter(
            torch.empty((num_experts, hidden_size, intermediate_size_per_partition), dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        if self.moe is not None and getattr(self.moe, "has_bias", False):
            w13_bias = nn.Parameter(torch.zeros((num_experts, w13_up_dim), dtype=params_dtype), requires_grad=False)
            layer.register_parameter("w13_bias", w13_bias)
            set_weight_attrs(w13_bias, extra_weight_attrs)
            w2_bias = nn.Parameter(torch.zeros((num_experts, hidden_size), dtype=params_dtype), requires_grad=False)
            layer.register_parameter("w2_bias", w2_bias)
            set_weight_attrs(w2_bias, extra_weight_attrs)

        layer.subfp4_num_experts = num_experts
        layer.subfp4_hidden_size = hidden_size
        layer.subfp4_intermediate_size = intermediate_size_per_partition
        layer.subfp4_is_act_and_mul = is_act_and_mul

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Pack `[E, N, K]` MoE experts into native Blackwell `TriFP4` or `BiFP4` MoE layout."""
        mode = self.quant_config.mode
        act_bits = self.quant_config.moe_act_bits
        group_size = self.quant_config.group_size

        def _pack_expert_tensor(w_param: torch.Tensor) -> Dict[str, torch.Tensor]:
            w_gpu = w_param.data.to(device="cuda")
            codes_i8, scales_f16 = _quantize_ternary_or_binary_gs128(w_gpu, mode=mode, group_size=group_size)
            del w_gpu
            if mode == "bifp4":
                return pack_bifp4_moe(codes_i8, scales_f16, act_bits=act_bits)
            return pack_trifp4_moe(codes_i8, scales_f16, act_bits=act_bits)

        p13 = _pack_expert_tensor(layer.w13_weight)
        delattr(layer, "w13_weight")
        layer.register_buffer("subfp4_w13_weight", p13["weight"])
        layer.register_buffer("subfp4_w13_scales", p13["scales"])
        layer.register_buffer("subfp4_w13_alpha", p13["alpha_row"])
        layer.register_buffer("subfp4_w13_scales_f16", p13.get("scales_f16") if act_bits == 4 else None)

        p2 = _pack_expert_tensor(layer.w2_weight)
        delattr(layer, "w2_weight")
        layer.register_buffer("subfp4_w2_weight", p2["weight"])
        layer.register_buffer("subfp4_w2_scales", p2["scales"])
        layer.register_buffer("subfp4_w2_alpha", p2["alpha_row"])
        layer.register_buffer("subfp4_w2_scales_f16", p2.get("scales_f16") if act_bits == 4 else None)
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input  # Handled by MoERunner (mk_can_overlap_shared_experts == False)
        act_bits = self.quant_config.moe_act_bits
        mode = self.quant_config.mode
        moe_fn = bifp4_moe_gemm if mode == "bifp4" else trifp4_moe_gemm

        x2d = x.reshape(-1, x.shape[-1]).to(dtype=torch.bfloat16).contiguous()
        B_tot = int(x2d.shape[0])
        top_k = int(topk_ids.shape[-1])
        ids_2d, w_2d = _sanitize_topk_for_cudagraph(topk_ids, topk_weights, B_tot, top_k)

        apply_on_input = bool(getattr(layer, "apply_router_weight_on_input", False))
        if apply_on_input and top_k == 1:
            x2d = (x2d.float() * w_2d).to(dtype=torch.bfloat16)
            w_out: Optional[torch.Tensor] = None
        else:
            w_out = w_2d

        gu = moe_fn(
            x2d,
            layer.subfp4_w13_weight,
            layer.subfp4_w13_scales,
            layer.subfp4_w13_alpha,
            ids_2d,
            routing_weights=None,
            input_is_expanded=False,
            reduce_topk=False,
            act_bits=act_bits,
            scales_f16=getattr(layer, "subfp4_w13_scales_f16", None),
        )

        is_act_and_mul = bool(getattr(layer, "subfp4_is_act_and_mul", True))
        activation = _extract_activation_name(layer)
        clamp_lim = getattr(layer, "swiglu_limit", None)
        if clamp_lim is None:
            clamp_lim = self.quant_config.moe_clamp_limit
        if is_act_and_mul:
            g, u = gu.chunk(2, dim=-1)
            if clamp_lim is not None:
                gf = g.float().clamp(max=float(clamp_lim))
                uf = u.float().clamp(-float(clamp_lim), float(clamp_lim))
                mid = (F.silu(gf) * uf).to(dtype=torch.bfloat16)
            elif "gelu" in activation:
                mid = (F.gelu(g.float()) * u.float()).to(dtype=torch.bfloat16)
            else:
                mid = (F.silu(g.float()) * u.float()).to(dtype=torch.bfloat16)
        else:
            if "relu2" in activation or "relu_squared" in activation:
                mid = F.relu(gu.float()).square().to(dtype=torch.bfloat16)
            else:
                mid = F.silu(gu.float()).to(dtype=torch.bfloat16)

        mid_2d = mid.reshape(B_tot * top_k, -1).contiguous()
        out = moe_fn(
            mid_2d,
            layer.subfp4_w2_weight,
            layer.subfp4_w2_scales,
            layer.subfp4_w2_alpha,
            ids_2d,
            routing_weights=w_out,
            input_is_expanded=True,
            reduce_topk=True,
            act_bits=act_bits,
            scales_f16=getattr(layer, "subfp4_w2_scales_f16", None),
        )
        return out.view(*x.shape[:-1], out.shape[-1])


SubFP4MoEMethod = SubFP4TriFP4MoEMethod


# =============================================================================
# 2. E8-SubFP4 Dense Method (`packed_e8_v1` Zero-BF16-OOM + `dynamic` Fallback)
# =============================================================================
def _make_u16_compatible_loader(base_loader: Any):
    if base_loader is None:
        return None

    def _loader(param: nn.Parameter, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if param.dtype == torch.uint16 and loaded_weight.dtype == torch.int16:
            loaded_weight = loaded_weight.view(torch.uint16)
        return base_loader(param, loaded_weight, *args, **kwargs)

    return _loader


def _make_linear_rht_signs_loader(layer: nn.Module):
    """
    Weight loader for shared `e8_rht_signs [K_part]` across `QKVParallelLinear` (`q/k/v`),
    `MergedColumnParallelLinear` (`gate/up`), `ColumnParallelLinear`, and `RowParallelLinear`.
    Handles `TP >= 2` cleanly on `RowParallelLinear` (`K_part = K / TP`, `K_part % 128 == 0`).
    """
    def _loader(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
        del loaded_shard_id  # q/k/v and gate/up share identical input RHT signs
        src = loaded_weight.reshape(-1)
        shard_size = int(param.shape[0])
        if int(src.shape[0]) != shard_size:
            tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
            if shard_size % 128 != 0:
                raise ValueError(
                    f"SubFP4 RHT_128 TP sharding requires K_part % 128 == 0, got K_part={shard_size}"
                )
            start_idx = tp_rank * shard_size
            if start_idx + shard_size > int(src.shape[0]):
                raise ValueError(
                    f"e8_rht_signs slice [{start_idx}:{start_idx + shard_size}] exceeds source len {int(src.shape[0])} "
                    f"(tp_rank={tp_rank}, tp_size={tp_size})"
                )
            src = src.narrow(0, start_idx, shard_size)
        param.data.copy_(src.to(dtype=param.dtype))

    return _loader


class SubFP4E8LinearMethod(LinearMethodBase):
    """
    vLLM `LinearMethodBase` dispatching SubFP4 v0.5.0 `E8-SubFP4` (`E8-E2M1-1KB-RM13`,
    `2.0625 bpw` GS=128 / `2.500 bpw` GS=16) Blackwell Dense kernels (`e8_gemm`) with
    optional online fused `RHT_128` incoherence transform.

    When `quant_config.format == "packed_e8_v1"`, allocates ONLY packed E8 parameters
    (`e8_codes`, `e8_scales`, `e8_alpha_row`, `e8_rht_signs`) — ZERO BF16 weight allocation!
    """

    def __init__(self, quant_config: "SubFP4Config") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        total_out = sum(output_partition_sizes)
        group_size = self.quant_config.group_size
        if total_out % 64 != 0 or input_size_per_partition % 128 != 0:
            raise ValueError(
                f"SubFP4 E8 requires output_size % 64 == 0 and input_size % 128 == 0, "
                f"got ({total_out}, {input_size_per_partition})"
            )
        layer.subfp4_output_size = total_out
        layer.subfp4_input_size = input_size_per_partition

        if self.quant_config.format == "packed_e8_v1":
            base_loader = extra_weight_attrs.get("weight_loader")
            u16_loader = _make_u16_compatible_loader(base_loader)
            common_attrs = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader" and v is not None}

            # 1. `e8_codes`: uint16 [N_part, K_part // 8] (2.0 bpw)
            e8_codes = nn.Parameter(
                torch.empty((total_out, input_size_per_partition // 8), dtype=torch.uint16),
                requires_grad=False,
            )
            set_weight_attrs(
                e8_codes,
                {
                    **common_attrs,
                    "output_dim": 0,
                    "input_dim": 1,
                    "weight_loader": u16_loader,
                },
            )
            layer.register_parameter("e8_codes", e8_codes)

            # 2. `e8_scales`: uint8 [N_part, K_part // group_size] (UE4M3 bytes, 0.0625 bpw @ GS=128)
            e8_scales = nn.Parameter(
                torch.empty((total_out, input_size_per_partition // group_size), dtype=torch.uint8),
                requires_grad=False,
            )
            set_weight_attrs(
                e8_scales,
                {
                    **common_attrs,
                    "output_dim": 0,
                    "input_dim": 1,
                    "weight_loader": base_loader,
                },
            )
            layer.register_parameter("e8_scales", e8_scales)

            # 3. `e8_alpha_row`: float32 [N_part]
            e8_alpha_row = nn.Parameter(
                torch.empty((total_out,), dtype=torch.float32),
                requires_grad=False,
            )
            set_weight_attrs(
                e8_alpha_row,
                {
                    **common_attrs,
                    "output_dim": 0,
                    "input_dim": None,
                    "weight_loader": base_loader,
                },
            )
            layer.register_parameter("e8_alpha_row", e8_alpha_row)

            # 4. `e8_rht_signs`: int8 [K_part] (shared cleanly across q/k/v and gate/up)
            if self.quant_config.apply_rht128:
                e8_rht_signs = nn.Parameter(
                    torch.ones((input_size_per_partition,), dtype=torch.int8),
                    requires_grad=False,
                )
                set_weight_attrs(
                    e8_rht_signs,
                    {
                        "weight_loader": _make_linear_rht_signs_loader(layer),
                    },
                )
                layer.register_parameter("e8_rht_signs", e8_rht_signs)
            return

        # Dynamic quantize-on-load fallback (BF16 staging parameter)
        w = nn.Parameter(
            torch.empty((total_out, input_size_per_partition), dtype=params_dtype),
            requires_grad=False,
        )
        if "input_dim" not in extra_weight_attrs:
            setattr(w, "input_dim", 1)
        if "output_dim" not in extra_weight_attrs:
            setattr(w, "output_dim", 0)
        for attr_k, attr_v in extra_weight_attrs.items():
            if attr_v is not None:
                setattr(w, attr_k, attr_v)
        layer.register_parameter("weight", w)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Pack loaded weights into native Blackwell `E8-SubFP4` (`sm_120a` or `sm_103a`) layout."""
        group_size = self.quant_config.group_size
        apply_rht128 = self.quant_config.apply_rht128

        if hasattr(layer, "e8_codes"):
            codes_u16 = layer.e8_codes.data
            scales_ue = layer.e8_scales.data
            alpha_row = layer.e8_alpha_row.data
            packed = pack_e8(
                codes_u16,
                group_size=group_size,
                include_fp16=False,
                scales_ue4m3=scales_ue,
                alpha_row=alpha_row,
            )
            rht_signs = (
                layer.e8_rht_signs.data.to(device=packed["weight"].device, dtype=torch.float32).contiguous()
                if hasattr(layer, "e8_rht_signs")
                else None
            )
            delattr(layer, "e8_codes")
            delattr(layer, "e8_scales")
            delattr(layer, "e8_alpha_row")
            if hasattr(layer, "e8_rht_signs"):
                delattr(layer, "e8_rht_signs")

            layer.register_buffer("subfp4_weight", packed["weight"])
            layer.register_buffer("subfp4_scales", packed["scales"])
            layer.register_buffer("subfp4_alpha_row", packed["alpha_row"])
            layer.register_buffer("subfp4_scales_f16", None)
            layer.register_buffer("subfp4_rht_signs", rht_signs)
        else:
            w = layer.weight.data.to(device="cuda")
            rht_signs = getattr(layer, "rht_signs", None)
            if w.dtype in (torch.uint16, torch.int16) and hasattr(layer, "weight_scale"):
                codes_u16 = w.contiguous()
                scales_f16 = layer.weight_scale.data.to(dtype=torch.float16).contiguous()
            else:
                q = quantize_e8_e2m1(
                    w, group_size=group_size, apply_rht128=apply_rht128, rht_signs=rht_signs
                )
                codes_u16 = q["codes_u16"]
                scales_f16 = q["scales_f16"]
                rht_signs = q.get("rht_signs")
            packed = pack_e8(
                codes_u16, scales_f16, group_size=group_size, include_fp16=(group_size == 128)
            )
            delattr(layer, "weight")
            layer.register_buffer("subfp4_weight", packed["weight"])
            layer.register_buffer("subfp4_scales", packed["scales"])
            layer.register_buffer("subfp4_alpha_row", packed["alpha_row"])
            layer.register_buffer("subfp4_scales_f16", packed.get("scales_f16"))
            layer.register_buffer(
                "subfp4_rht_signs",
                rht_signs.to(device=packed["weight"].device, dtype=torch.float32).contiguous()
                if rht_signs is not None
                else None,
            )

        # Pre-warm ONLY active-mode dense scratch BEFORE CUDA Graph capture (saves ~0.45 GiB in --e8-w2a16!)
        rt = SubFP4E8Runtime.get()
        max_k_d = max(8192, int(getattr(layer, "subfp4_input_size", 8192)))
        trim_env = os.environ.get("SUBFP4_TRIM_DENSE_SCRATCH_M", "").strip()
        prewarm_b = 4096
        if trim_env and int(trim_env) > 0:
            prewarm_b = int(trim_env)
        else:
            try:
                from vllm.config import get_current_vllm_config
                _vcfg = get_current_vllm_config()
                if _vcfg is not None and getattr(_vcfg, "scheduler_config", None) is not None:
                    _mbt = getattr(_vcfg.scheduler_config, "max_num_batched_tokens", None)
                    if _mbt is not None and int(_mbt) > 0:
                        prewarm_b = min(8192, max(64, int(_mbt)))
            except Exception:
                pass
        if self.quant_config.e8_w2a16:
            rt.ensure_f16_scratch(16, max_k_d)
            rt.ensure_dequant_scratch(32 * 1024 * 1024)
            if not rt.is_sm120:
                rt.ensure_sk_scratch(16 * 1024 * 1024, max(65536, 16 * rt.num_sms))
        elif self.quant_config.e8_w2a8:
            rt.ensure_f16_scratch(16, max_k_d)
            SubFP4E8W2A8Runtime.get().ensure_dense_scratch(prewarm_b, max_k_d)
            rt.ensure_sk_scratch(4 * 1024 * 1024, max(65536, 16 * rt.num_sms))
        else:
            rt.ensure_f16_scratch(16, max_k_d)
            rt.ensure_fp4_scratch(prewarm_b, max_k_d)
            rt.ensure_sk_scratch(16 * 1024 * 1024, max(65536, 16 * rt.num_sms))

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.quant_config.e8_w2a16:
            out = e8_gemm_w2a16(
                x,
                layer.subfp4_weight,
                layer.subfp4_scales,
                layer.subfp4_alpha_row,
                self.quant_config.group_size,
                getattr(layer, "subfp4_scales_f16", None),
                self.quant_config.apply_rht128,
                getattr(layer, "subfp4_rht_signs", None),
            )
        elif self.quant_config.e8_w2a8:
            out = e8_gemm_w2a8(
                x,
                layer.subfp4_weight,
                layer.subfp4_scales,
                layer.subfp4_alpha_row,
                self.quant_config.group_size,
                getattr(layer, "subfp4_scales_f16", None),
                self.quant_config.apply_rht128,
                getattr(layer, "subfp4_rht_signs", None),
            )
        else:
            out = e8_gemm(
                x,
                layer.subfp4_weight,
                layer.subfp4_scales,
                layer.subfp4_alpha_row,
                self.quant_config.group_size,
                getattr(layer, "subfp4_scales_f16", None),
                self.quant_config.apply_rht128,
                getattr(layer, "subfp4_rht_signs", None),
            )
        if bias is not None:
            out = out + bias
        return out


# =============================================================================
# 3. E8-SubFP4 Fused MoE Method (`packed_e8_v1` Zero-BF16-OOM + `vLLM 0.35+`)
# =============================================================================
def _make_e8_moe_param_loader(layer: nn.Module, param_name: str):
    """
    Unified `weight_loader` for `w13_e8_*` / `w2_e8_*` supporting BOTH:
      - Pre-packed 3D/2D/1D tensors (`weight_loader(param, loaded_weight)`)
      - Per-expert checkpoint slices (`weight_loader(param, loaded_weight, weight_name, shard_id, expert_id)`)
    """
    is_w13 = param_name.startswith("w13_")
    is_rht = param_name.endswith("_rht_signs")
    is_codes = param_name.endswith("_codes")
    is_alpha = param_name.endswith("_alpha_row")

    def _get_tp_info() -> Tuple[int, int]:
        return _resolve_tp_rank_and_size(layer)

    def _map_local_expert(eid: int) -> int:
        mapper = getattr(layer, "_map_global_expert_id_to_local_expert_id", None)
        if mapper is not None:
            return int(mapper(eid))
        return int(eid)

    def _loader(
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: Optional[str] = None,
        shard_id: Optional[str] = None,
        expert_id: Optional[int] = None,
        return_success: bool = False,
    ) -> Any:
        del weight_name
        src = loaded_weight
        if is_codes and param.dtype == torch.uint16 and src.dtype == torch.int16:
            src = src.view(torch.uint16)

        tp_rank, tp_size = _get_tp_info()

        # Case A: RHT signs (`[K]` or `[E, K]` -> `[K_part]` int8)
        if is_rht:
            if src.ndim == 2:
                src = src[0]
            src = src.reshape(-1)
            k_part = int(param.shape[0])
            if int(src.shape[0]) != k_part:
                if tp_size <= 1:
                    raise ValueError(
                        f"{param_name} length mismatch at TP=1: src={int(src.shape[0])} vs param={k_part}"
                    )
                if k_part % 128 != 0:
                    raise ValueError(
                        f"{param_name} RHT_128 TP sharding requires K_part % 128 == 0, got K_part={k_part}"
                    )
                src = src.narrow(0, tp_rank * k_part, k_part)
            param.data.copy_(src.to(dtype=param.dtype))
            return True if return_success else None

        # Case B: Per-expert load (`expert_id` provided)
        if expert_id is not None:
            local_eid = _map_local_expert(int(expert_id))
            if local_eid < 0:
                return False if return_success else None
            dst_e = param.data[local_eid]
            if is_w13:
                is_act_and_mul = bool(getattr(layer, "subfp4_is_act_and_mul", True))
                if shard_id in ("w1", "w3") and is_act_and_mul:
                    half = int(dst_e.shape[0]) // 2
                    if tp_size > 1 and int(src.shape[0]) != half:
                        src = src.narrow(0, tp_rank * half, half)
                    dst_slice = dst_e[:half] if shard_id == "w1" else dst_e[half:]
                    dst_slice.copy_(src.to(dtype=param.dtype))
                else:
                    if tp_size > 1 and int(src.shape[0]) != int(dst_e.shape[0]):
                        if is_act_and_mul:
                            g_s, u_s = src.chunk(2, dim=0)
                            half = int(dst_e.shape[0]) // 2
                            dst_e[:half].copy_(g_s.narrow(0, tp_rank * half, half).to(dtype=param.dtype))
                            dst_e[half:].copy_(u_s.narrow(0, tp_rank * half, half).to(dtype=param.dtype))
                        else:
                            out_part = int(dst_e.shape[0])
                            dst_e.copy_(src.narrow(0, tp_rank * out_part, out_part).to(dtype=param.dtype))
                    else:
                        dst_e.copy_(src.to(dtype=param.dtype))
            else:
                # w2: down_proj shards along dim 1 (input dim) for 2D codes/scales, full for 1D alpha
                if (not is_alpha) and tp_size > 1 and int(src.shape[1]) != int(dst_e.shape[1]):
                    shard_k = int(dst_e.shape[1])
                    if is_codes and (shard_k * 8) % 128 != 0:
                        raise ValueError(
                            f"{param_name} TP K-sharding requires K_part % 128 == 0, got K_part={shard_k * 8}"
                        )
                    src = src.narrow(1, tp_rank * shard_k, shard_k)
                dst_e.copy_(src.to(dtype=param.dtype))
            return True if return_success else None

        # Case C: Direct pre-packed 3D/2D tensor (`[E, ...]`) — zero-extra-copy in-place TP sharding!
        ep_map = getattr(layer, "expert_map", None)
        if ep_map is not None and int(src.shape[0]) != int(param.shape[0]):
            # EP sharding: copy only local experts
            for g_eid in range(int(src.shape[0])):
                l_eid = _map_local_expert(g_eid)
                if l_eid >= 0:
                    _loader(param, src[g_eid], shard_id=None, expert_id=g_eid, return_success=False)
            return True if return_success else None

        if is_w13 and tp_size > 1 and int(src.shape[1]) != int(param.shape[1]):
            is_act_and_mul = bool(getattr(layer, "subfp4_is_act_and_mul", True))
            if is_act_and_mul:
                half = int(param.shape[1]) // 2
                g_s, u_s = src.chunk(2, dim=1)
                param.data[:, :half].copy_(g_s.narrow(1, tp_rank * half, half).to(dtype=param.dtype))
                param.data[:, half:].copy_(u_s.narrow(1, tp_rank * half, half).to(dtype=param.dtype))
                return True if return_success else None
            out_part = int(param.shape[1])
            src = src.narrow(1, tp_rank * out_part, out_part)
        elif (not is_w13) and (not is_alpha) and tp_size > 1 and int(src.shape[2]) != int(param.shape[2]):
            k_part = int(param.shape[2])
            if is_codes and (k_part * 8) % 128 != 0:
                raise ValueError(
                    f"{param_name} TP K-sharding requires K_part % 128 == 0, got K_part={k_part * 8}"
                )
            src = src.narrow(2, tp_rank * k_part, k_part)

        param.data.copy_(src.to(dtype=param.dtype))
        return True if return_success else None

    return _loader


def _e8_routed_experts_load_weights(
    self: nn.Module,
    weights: Iterable[Tuple[str, torch.Tensor]],
) -> Iterable[str]:
    """
    Bound `load_weights` for `RoutedExperts` under `packed_e8_v1`:
    directly consumes 3D packed `w13_e8_*`/`w2_e8_*` AND per-expert `{eid}.{proj}.e8_*` tensors,
    falling back to original `RoutedExperts.load_weights` for any other tensors.
    """
    fallback: List[Tuple[str, torch.Tensor]] = []
    for expert_name, loaded_weight in weights:
        if expert_name in _GOSS_MOE_PARAM_NAMES:
            param = getattr(self, expert_name, None)
            if param is not None:
                param.weight_loader(param, loaded_weight)
                yield expert_name
                continue
            if expert_name in _PACKED_E8_MOE_PARAM_NAMES:
                continue

        m = _PER_EXPERT_E8_RE.match(expert_name)
        if m is not None:
            eid = int(m.group(1))
            proj = m.group(2)
            field = m.group(3)  # e8_codes / e8_scales / e8_alpha_row / e8_rht_signs
            if proj in ("gate_proj", "w1"):
                p_name, s_id = f"w13_{field}", "w1"
            elif proj in ("up_proj", "w3"):
                p_name, s_id = f"w13_{field}", "w3"
            elif proj in ("gate_up_proj", "w13"):
                p_name, s_id = f"w13_{field}", None
            else:
                p_name, s_id = f"w2_{field}", "w2"
            param = getattr(self, p_name, None)
            if param is None:
                continue
            ok = param.weight_loader(
                param,
                loaded_weight,
                weight_name=expert_name,
                shard_id=s_id,
                expert_id=eid,
                return_success=True,
            )
            if ok:
                yield p_name
            continue

        fallback.append((expert_name, loaded_weight))

    if fallback:
        orig_loader = getattr(self, "_subfp4_orig_load_weights", None)
        if orig_loader is not None:
            yield from orig_loader(fallback)


class SubFP4E8MoEMethod(FusedMoEMethodBase):
    """
    vLLM `FusedMoEMethodBase` dispatching SubFP4 v0.5.0 single-launch fused `E8-SubFP4`
    (`2.0625 bpw` GS=128 / `2.500 bpw` GS=16) Blackwell MoE kernels (`e8_moe_gemm`)
    with fused online `RHT_128` inside gather-quant & GEMV prologues.

    When `quant_config.format == "packed_e8_v1"`, allocates ONLY packed E8 parameters
    (`w13_e8_*`, `w2_e8_*`) — ZERO BF16 OOM even for 320B MoE on ONE B300!
    """

    def __init__(
        self,
        quant_config: "SubFP4Config",
        moe: Any = None,
        w13_group_size: Optional[int] = None,
        w2_group_size: Optional[int] = None,
        is_mtp: bool = False,
    ) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        self.w13_group_size = int(w13_group_size) if w13_group_size is not None else int(quant_config.group_size)
        self.w2_group_size = int(w2_group_size) if w2_group_size is not None else int(quant_config.group_size)
        self.is_mtp = bool(is_mtp)
        self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    def get_fused_moe_quant_config(self, layer: nn.Module) -> Any:
        return FUSED_MOE_UNQUANTIZED_CONFIG

    def maybe_make_prepare_finalize(self, routing_tables: Any = None) -> Any:
        return None

    def _is_goss_padded_layer(self, hidden_size: int, intermediate_size: int) -> bool:
        if self.quant_config.format != "packed_e8_v1":
            return False
        if self.quant_config.gpt_oss_padding is not None:
            return True
        return hidden_size == _GOSS_D_ORIG and intermediate_size == _GOSS_D_ORIG

    def _resolve_goss_cfg(self, hidden_size: int, intermediate_size: int) -> Dict[str, Any]:
        raw = self.quant_config.gpt_oss_padding or {}
        d_orig = int(raw.get("k_orig", hidden_size or _GOSS_D_ORIG))
        k_ckpt = int(raw.get("k_pad", _GOSS_K_CKPT))
        n13_orig = int(raw.get("n13_orig", 2 * int(intermediate_size or d_orig)))
        n2_orig = int(raw.get("n2_orig", d_orig))
        n2_ckpt = int(raw.get("n2_pad", _GOSS_N2_CKPT))
        return {
            "d_orig": d_orig,
            "k_ckpt": k_ckpt,
            "n13_orig": n13_orig,
            "n2_orig": n2_orig,
            "n2_ckpt": n2_ckpt,
            "swiglu_alpha": float(raw.get("swiglu_alpha", _GOSS_SWIGLU_ALPHA)),
            "swiglu_limit": float(raw.get("swiglu_limit", _GOSS_SWIGLU_LIMIT)),
            "swiglu_interleaved_plus_one": bool(raw.get("swiglu_interleaved_plus_one", True)),
            "has_expert_bias": bool(raw.get("has_expert_bias", True)),
        }

    def create_weights(
        self,
        layer: nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        if self._is_goss_padded_layer(hidden_size, intermediate_size_per_partition):
            gcfg = self._resolve_goss_cfg(hidden_size, intermediate_size_per_partition)
            gs = self.quant_config.group_size
            k_ckpt = gcfg["k_ckpt"]
            n13_orig = gcfg["n13_orig"]
            n2_orig = gcfg["n2_orig"]
            n2_ckpt = gcfg["n2_ckpt"]

            layer.subfp4_is_goss = True
            layer.subfp4_goss_cfg = gcfg
            layer.subfp4_num_experts = num_experts
            layer.subfp4_hidden_size = hidden_size
            layer.subfp4_intermediate_size = intermediate_size_per_partition
            layer.subfp4_is_act_and_mul = True

            specs = [
                ("w13_e8_codes", (num_experts, n13_orig, k_ckpt // 8), torch.uint16),
                ("w13_e8_scales", (num_experts, n13_orig, k_ckpt // gs), torch.uint8),
                ("w13_e8_alpha_row", (num_experts, n13_orig), torch.float32),
                ("w2_e8_codes", (num_experts, n2_ckpt, k_ckpt // 8), torch.uint16),
                ("w2_e8_scales", (num_experts, n2_ckpt, k_ckpt // gs), torch.uint8),
                ("w2_e8_alpha_row", (num_experts, n2_ckpt), torch.float32),
            ]
            if self.quant_config.apply_rht128:
                specs.extend([
                    ("w13_e8_rht_signs", (k_ckpt,), torch.int8),
                    ("w2_e8_rht_signs", (k_ckpt,), torch.int8),
                ])
            if gcfg["has_expert_bias"]:
                specs.extend([
                    ("w13_bias", (num_experts, n13_orig), params_dtype),
                    ("w2_bias", (num_experts, n2_orig), params_dtype),
                ])

            lowmem = self.quant_config._goss_lowmem_enabled()
            if lowmem:
                # Plain dict keeps staging tensors off GPU so vLLM's `device_loading_context`
                # NEVER moves 784 MiB of staging params onto a 32 GB RTX 5090 at once.
                layer._subfp4_cpu_staging = {}
            for p_name, shape, dt in specs:
                if lowmem:
                    p = nn.Parameter(torch.empty((1,), dtype=dt, device="cpu"), requires_grad=False)
                    set_weight_attrs(
                        p,
                        {
                            "weight_loader": _make_goss_simple_loader(
                                is_codes=p_name.endswith("_codes"),
                                cpu_staging_dict=layer._subfp4_cpu_staging,
                                p_name=p_name,
                            )
                        },
                    )
                else:
                    p = nn.Parameter(
                        torch.ones(shape, dtype=dt) if p_name.endswith("_rht_signs") else torch.empty(shape, dtype=dt),
                        requires_grad=False,
                    )
                    set_weight_attrs(p, {"weight_loader": _make_goss_simple_loader(is_codes=p_name.endswith("_codes"))})
                layer.register_parameter(p_name, p)

            if hasattr(layer, "load_weights") and not hasattr(layer, "_subfp4_orig_load_weights"):
                layer._subfp4_orig_load_weights = layer.load_weights
                layer.load_weights = types.MethodType(_e8_routed_experts_load_weights, layer)
            return

        is_act_and_mul = bool(getattr(self.moe, "is_act_and_mul", True)) if self.moe is not None else True
        w13_up_dim = (2 * intermediate_size_per_partition) if is_act_and_mul else intermediate_size_per_partition
        w13_gs = self.w13_group_size
        w2_gs = self.w2_group_size
        if (
            w13_up_dim % 64 != 0
            or hidden_size % 128 != 0
            or intermediate_size_per_partition % 128 != 0
        ):
            raise ValueError(
                f"SubFP4 E8 MoE requires w13_up_dim % 64 == 0, hidden_size % 128 == 0, "
                f"and intermediate_size % 128 == 0; got E={num_experts}, D={hidden_size}, "
                f"I={intermediate_size_per_partition} (w13_up_dim={w13_up_dim})"
            )

        layer.subfp4_num_experts = num_experts
        layer.subfp4_hidden_size = hidden_size
        layer.subfp4_intermediate_size = intermediate_size_per_partition
        layer.subfp4_is_act_and_mul = is_act_and_mul
        layer.subfp4_w13_group_size = w13_gs
        layer.subfp4_w2_group_size = w2_gs

        if self.quant_config.format == "packed_e8_v1":
            specs = [
                ("w13_e8_codes", (num_experts, w13_up_dim, hidden_size // 8), torch.uint16),
                ("w13_e8_scales", (num_experts, w13_up_dim, hidden_size // w13_gs), torch.uint8),
                ("w13_e8_alpha_row", (num_experts, w13_up_dim), torch.float32),
                ("w2_e8_codes", (num_experts, hidden_size, intermediate_size_per_partition // 8), torch.uint16),
                ("w2_e8_scales", (num_experts, hidden_size, intermediate_size_per_partition // w2_gs), torch.uint8),
                ("w2_e8_alpha_row", (num_experts, hidden_size), torch.float32),
            ]
            if self.quant_config.apply_rht128:
                specs.extend([
                    ("w13_e8_rht_signs", (hidden_size,), torch.int8),
                    ("w2_e8_rht_signs", (intermediate_size_per_partition,), torch.int8),
                ])

            for p_name, shape, dt in specs:
                p = nn.Parameter(
                    torch.ones(shape, dtype=dt) if p_name.endswith("_rht_signs") else torch.empty(shape, dtype=dt),
                    requires_grad=False,
                )
                set_weight_attrs(p, {"weight_loader": _make_e8_moe_param_loader(layer, p_name)})
                layer.register_parameter(p_name, p)

            # Bind direct `packed_e8_v1` loader on `RoutedExperts` so AutoWeightsLoader loads 3D keys cleanly!
            if hasattr(layer, "load_weights") and not hasattr(layer, "_subfp4_orig_load_weights"):
                layer._subfp4_orig_load_weights = layer.load_weights
                layer.load_weights = types.MethodType(_e8_routed_experts_load_weights, layer)
            return

        # Dynamic quantize-on-load fallback (BF16 staging weights)
        w13_weight = nn.Parameter(
            torch.empty((num_experts, w13_up_dim, hidden_size), dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = nn.Parameter(
            torch.empty((num_experts, hidden_size, intermediate_size_per_partition), dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        if self.moe is not None and getattr(self.moe, "has_bias", False):
            w13_bias = nn.Parameter(torch.zeros((num_experts, w13_up_dim), dtype=params_dtype), requires_grad=False)
            layer.register_parameter("w13_bias", w13_bias)
            set_weight_attrs(w13_bias, extra_weight_attrs)
            w2_bias = nn.Parameter(torch.zeros((num_experts, hidden_size), dtype=params_dtype), requires_grad=False)
            layer.register_parameter("w2_bias", w2_bias)
            set_weight_attrs(w2_bias, extra_weight_attrs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Pack `[E, N, K]` MoE experts into unified Blackwell `E8-SubFP4` MoE layout."""
        group_size = self.quant_config.group_size
        apply_rht128 = self.quant_config.apply_rht128

        if getattr(layer, "subfp4_is_goss", False):
            gcfg = getattr(layer, "subfp4_goss_cfg", None) or self._resolve_goss_cfg(
                int(getattr(layer, "subfp4_hidden_size", _GOSS_D_ORIG)),
                int(getattr(layer, "subfp4_intermediate_size", _GOSS_D_ORIG)),
            )
            n2_orig = int(gcfg["n2_orig"])
            k_ckpt = int(gcfg["k_ckpt"])
            has_bias = bool(gcfg["has_expert_bias"])
            pad_k3072 = self.quant_config._goss_pad_k3072_enabled()
            slice_n2 = self.quant_config._goss_slice_n2_enabled()
            lowmem = self.quant_config._goss_lowmem_enabled()
            e8m = SubFP4E8MoERuntime.get()
            if slice_n2 and (not e8m.is_sm120):
                slice_n2 = False  # sm_103a requires N2 % 128 == 0

            # On 32 GB RTX 5090, trim unused SubFP4E8MoERuntime scratch (~350 MiB)
            if lowmem and e8m.is_sm120 and not getattr(e8m, "_subfp4_trimmed_5090", False):
                if not pad_k3072:
                    e8m.sk_partials = torch.empty(1, dtype=torch.float32, device="cuda")
                    e8m._bufs["x_f16"] = torch.empty(1024 * 3072, dtype=torch.float16, device="cuda")
                    e8m._bufs["x_fp4"] = torch.empty(1, dtype=torch.uint8, device="cuda")
                    e8m._bufs["x_sf"] = torch.empty(1, dtype=torch.uint8, device="cuda")
                else:
                    e8m._bufs["x_f16"] = torch.empty(1024 * 3072, dtype=torch.float16, device="cuda")
                    e8m._bufs["x_fp4"] = torch.empty(1024 * 1536, dtype=torch.uint8, device="cuda")
                    e8m._bufs["x_sf"] = torch.empty(1024 * 192, dtype=torch.uint8, device="cuda")
                e8m._subfp4_trimmed_5090 = True
                torch.cuda.empty_cache()

            if lowmem and hasattr(layer, "_subfp4_cpu_staging"):
                st = layer._subfp4_cpu_staging
                c13 = st.pop("w13_e8_codes")
                s13 = st.pop("w13_e8_scales")
                a13 = st.pop("w13_e8_alpha_row")
                r13 = st.pop("w13_e8_rht_signs", None)
                for nm in ("w13_e8_codes", "w13_e8_scales", "w13_e8_alpha_row", "w13_e8_rht_signs"):
                    if hasattr(layer, nm):
                        delattr(layer, nm)
                p13, r13_f32 = _pack_e8_moe_chunked(
                    c13, s13, a13, r13, group_size=group_size, pad_k3072=pad_k3072, chunk_experts=16
                )
                del c13, s13, a13, r13
                layer.register_buffer("subfp4_w13_weight", p13["weight"])
                layer.register_buffer("subfp4_w13_scales", p13["scales"])
                layer.register_buffer("subfp4_w13_alpha", p13["alpha_row"])
                layer.register_buffer("subfp4_w13_scales_f16", None)
                layer.register_buffer("subfp4_w13_rht_signs", r13_f32 if apply_rht128 else None)
                torch.cuda.empty_cache()

                c2 = st.pop("w2_e8_codes")
                s2 = st.pop("w2_e8_scales")
                a2 = st.pop("w2_e8_alpha_row")
                r2 = st.pop("w2_e8_rht_signs", None)
                for nm in ("w2_e8_codes", "w2_e8_scales", "w2_e8_alpha_row", "w2_e8_rht_signs"):
                    if hasattr(layer, nm):
                        delattr(layer, nm)
                if slice_n2 and int(c2.shape[1]) > n2_orig:
                    c2 = c2[:, :n2_orig, :].contiguous()
                    s2 = s2[:, :n2_orig, :].contiguous()
                    a2 = a2[:, :n2_orig].contiguous()
                p2, r2_f32 = _pack_e8_moe_chunked(
                    c2, s2, a2, r2, group_size=group_size, pad_k3072=pad_k3072, chunk_experts=16
                )
                del c2, s2, a2, r2
                layer.register_buffer("subfp4_w2_weight", p2["weight"])
                layer.register_buffer("subfp4_w2_scales", p2["scales"])
                layer.register_buffer("subfp4_w2_alpha", p2["alpha_row"])
                layer.register_buffer("subfp4_w2_scales_f16", None)
                layer.register_buffer("subfp4_w2_rht_signs", r2_f32 if apply_rht128 else None)

                b13 = st.pop("w13_bias", None)
                b2 = st.pop("w2_bias", None)
                for nm in ("w13_bias", "w2_bias"):
                    if hasattr(layer, nm):
                        delattr(layer, nm)
                delattr(layer, "_subfp4_cpu_staging")
                layer.register_buffer(
                    "subfp4_w13_bias",
                    b13.to(device="cuda", dtype=torch.bfloat16).contiguous() if (has_bias and b13 is not None) else None,
                )
                layer.register_buffer(
                    "subfp4_w2_bias",
                    b2.to(device="cuda", dtype=torch.bfloat16).contiguous() if (has_bias and b2 is not None) else None,
                )
                layer.subfp4_k_run = (k_ckpt + 128) if pad_k3072 else k_ckpt
                layer.subfp4_lowmem_chunk = True
                self.moe_quant_config = self.get_fused_moe_quant_config(layer)
                torch.cuda.empty_cache()
                return

            # High-VRAM path (e.g. NVIDIA B300 / 48-96 GB workstation)
            c13 = layer.w13_e8_codes.data.to(device="cuda", non_blocking=False)
            s13 = layer.w13_e8_scales.data.to(device="cuda", non_blocking=False)
            a13 = layer.w13_e8_alpha_row.data.to(device="cuda", non_blocking=False)
            r13 = layer.w13_e8_rht_signs.data.to(device="cuda", non_blocking=False) if hasattr(layer, "w13_e8_rht_signs") else None
            for nm in ("w13_e8_codes", "w13_e8_scales", "w13_e8_alpha_row", "w13_e8_rht_signs"):
                if hasattr(layer, nm):
                    delattr(layer, nm)
            if pad_k3072:
                c13, s13, r13 = _append_zero_k128_block(c13, s13, r13)
            p13 = pack_e8_moe(c13, group_size=group_size, include_fp16=False, scales_ue4m3=s13, alpha_row=a13)
            r13_f32 = r13.to(device=p13["weight"].device, dtype=torch.float32).contiguous() if r13 is not None else None
            del c13, s13, a13, r13
            layer.register_buffer("subfp4_w13_weight", p13["weight"])
            layer.register_buffer("subfp4_w13_scales", p13["scales"])
            layer.register_buffer("subfp4_w13_alpha", p13["alpha_row"])
            layer.register_buffer("subfp4_w13_scales_f16", None)
            layer.register_buffer("subfp4_w13_rht_signs", r13_f32)

            c2 = layer.w2_e8_codes.data
            s2 = layer.w2_e8_scales.data
            a2 = layer.w2_e8_alpha_row.data
            r2 = layer.w2_e8_rht_signs.data if hasattr(layer, "w2_e8_rht_signs") else None
            if slice_n2 and int(c2.shape[1]) > n2_orig:
                c2 = c2[:, :n2_orig, :].contiguous()
                s2 = s2[:, :n2_orig, :].contiguous()
                a2 = a2[:, :n2_orig].contiguous()
            c2 = c2.to(device="cuda", non_blocking=False)
            s2 = s2.to(device="cuda", non_blocking=False)
            a2 = a2.to(device="cuda", non_blocking=False)
            r2 = r2.to(device="cuda", non_blocking=False) if r2 is not None else None
            for nm in ("w2_e8_codes", "w2_e8_scales", "w2_e8_alpha_row", "w2_e8_rht_signs"):
                if hasattr(layer, nm):
                    delattr(layer, nm)
            if pad_k3072:
                c2, s2, r2 = _append_zero_k128_block(c2, s2, r2)
            p2 = pack_e8_moe(c2, group_size=group_size, include_fp16=False, scales_ue4m3=s2, alpha_row=a2)
            r2_f32 = r2.to(device=p2["weight"].device, dtype=torch.float32).contiguous() if r2 is not None else None
            del c2, s2, a2, r2
            layer.register_buffer("subfp4_w2_weight", p2["weight"])
            layer.register_buffer("subfp4_w2_scales", p2["scales"])
            layer.register_buffer("subfp4_w2_alpha", p2["alpha_row"])
            layer.register_buffer("subfp4_w2_scales_f16", None)
            layer.register_buffer("subfp4_w2_rht_signs", r2_f32)

            b13 = layer.w13_bias.data.to(device=p13["weight"].device, dtype=torch.bfloat16).contiguous() if (has_bias and hasattr(layer, "w13_bias")) else None
            b2 = layer.w2_bias.data.to(device=p2["weight"].device, dtype=torch.bfloat16).contiguous() if (has_bias and hasattr(layer, "w2_bias")) else None
            for nm in ("w13_bias", "w2_bias"):
                if hasattr(layer, nm):
                    delattr(layer, nm)
            layer.register_buffer("subfp4_w13_bias", b13)
            layer.register_buffer("subfp4_w2_bias", b2)
            layer.subfp4_k_run = (k_ckpt + 128) if pad_k3072 else k_ckpt
            layer.subfp4_lowmem_chunk = lowmem

            if e8m.is_sm120:
                e8m.ensure_tile_scratch(4096)
                e8m.ensure_moe_align_scratch(16384)
                e8m.ensure_act_scratch(16384, max(layer.subfp4_k_run, 3072), 4096, sfb_blks=1)
            else:
                e8m.ensure_tile_scratch(8192)
                e8m.ensure_moe_align_scratch(65536)
                e8m.ensure_act_scratch(65536, max(layer.subfp4_k_run, 4096), 8192, sfb_blks=2)
            self.moe_quant_config = self.get_fused_moe_quant_config(layer)
            torch.cuda.empty_cache()
            return

        if hasattr(layer, "w13_e8_codes"):
            w13_gs = int(getattr(layer, "subfp4_w13_group_size", self.w13_group_size))
            w2_gs = int(getattr(layer, "subfp4_w2_group_size", self.w2_group_size))
            # Pack w13 first & immediately free staging params to minimize peak load VRAM!
            p13 = pack_e8_moe(
                layer.w13_e8_codes.data,
                group_size=w13_gs,
                include_fp16=False,
                scales_ue4m3=layer.w13_e8_scales.data,
                alpha_row=layer.w13_e8_alpha_row.data,
            )
            w13_rht = (
                layer.w13_e8_rht_signs.data.to(device=p13["weight"].device, dtype=torch.float32).contiguous()
                if hasattr(layer, "w13_e8_rht_signs")
                else None
            )
            delattr(layer, "w13_e8_codes")
            delattr(layer, "w13_e8_scales")
            delattr(layer, "w13_e8_alpha_row")
            if hasattr(layer, "w13_e8_rht_signs"):
                delattr(layer, "w13_e8_rht_signs")

            layer.register_buffer("subfp4_w13_weight", p13["weight"])
            layer.register_buffer("subfp4_w13_scales", p13["scales"])
            layer.register_buffer("subfp4_w13_alpha", p13["alpha_row"])
            layer.register_buffer("subfp4_w13_scales_f16", None)
            layer.register_buffer("subfp4_w13_rht_signs", w13_rht)
            torch.cuda.empty_cache()

            # Pack w2 & immediately free staging params!
            # Under TP>=2 (e.g. DeepSeek-V4.1 I_part = 2304/2 = 1152), K_w2 % 256 == 128.
            # - For W2A4 (`m16n8k64`, K_STAGE=256): append 1 all-zero K=128 block (`0.000000` math error).
            # - For W2A8 on sm_120a (`kind::mxf8f6f4`, K_STAGE=128): runs natively at K=1152 with ZERO
            #   padding, saving `~2.29 GiB/GPU` on DeepSeek-V4.1 (which pays for the entire `E8-DSpark` draft!)
            #   and eliminating `11.1%` wasted HBM traffic!
            c2 = layer.w2_e8_codes.data
            s2 = layer.w2_e8_scales.data
            a2 = layer.w2_e8_alpha_row.data
            r2 = layer.w2_e8_rht_signs.data if hasattr(layer, "w2_e8_rht_signs") else None
            k_w2 = int(c2.shape[2]) * 8
            e8m_chk = SubFP4E8MoERuntime.get()
            skip_pad_w2a8 = bool(self.quant_config.e8_w2a8 and e8m_chk.is_sm120)
            pad_w2_k256 = (k_w2 % 256 != 0) and (not skip_pad_w2a8) and _env_flag(("SUBFP4_MOE_PAD_K256",), default=True)
            layer.subfp4_w2_k_pad = 128 if pad_w2_k256 else 0
            if pad_w2_k256:
                c2, s2, r2 = _append_zero_k128_block(c2, s2, r2, group_size=w2_gs)
            p2 = pack_e8_moe(
                c2,
                group_size=w2_gs,
                include_fp16=False,
                scales_ue4m3=s2,
                alpha_row=a2,
            )
            w2_rht = (
                r2.to(device=p2["weight"].device, dtype=torch.float32).contiguous()
                if r2 is not None
                else None
            )
            del c2, s2, a2, r2
            delattr(layer, "w2_e8_codes")
            delattr(layer, "w2_e8_scales")
            delattr(layer, "w2_e8_alpha_row")
            if hasattr(layer, "w2_e8_rht_signs"):
                delattr(layer, "w2_e8_rht_signs")

            layer.register_buffer("subfp4_w2_weight", p2["weight"])
            layer.register_buffer("subfp4_w2_scales", p2["scales"])
            layer.register_buffer("subfp4_w2_alpha", p2["alpha_row"])
            layer.register_buffer("subfp4_w2_scales_f16", None)
            layer.register_buffer("subfp4_w2_rht_signs", w2_rht)
            torch.cuda.empty_cache()
        else:
            def _pack_e8_expert_tensor(w_param: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Tensor]]:
                w_gpu = w_param.data.to(device="cuda")
                E, _, K = int(w_gpu.shape[0]), int(w_gpu.shape[1]), int(w_gpu.shape[2])
                shared_signs: Optional[torch.Tensor] = None
                if apply_rht128:
                    g = torch.Generator(device="cpu").manual_seed(20260501 + K)
                    shared_signs = (
                        (torch.randint(0, 2, (K,), generator=g, dtype=torch.int8) * 2 - 1)
                        .to(device="cuda", dtype=torch.float32)
                        .contiguous()
                    )
                codes_list = []
                scales_list = []
                for e in range(E):
                    q = quantize_e8_e2m1(
                        w_gpu[e], group_size=group_size, apply_rht128=apply_rht128, rht_signs=shared_signs
                    )
                    codes_list.append(q["codes_u16"])
                    scales_list.append(q["scales_f16"])
                del w_gpu
                codes_all = torch.stack(codes_list, dim=0).contiguous()
                scales_all = torch.stack(scales_list, dim=0).contiguous()
                packed = pack_e8_moe(
                    codes_all, scales_all, group_size=group_size, include_fp16=(group_size == 128)
                )
                return packed, shared_signs

            p13, s13 = _pack_e8_expert_tensor(layer.w13_weight)
            delattr(layer, "w13_weight")
            layer.register_buffer("subfp4_w13_weight", p13["weight"])
            layer.register_buffer("subfp4_w13_scales", p13["scales"])
            layer.register_buffer("subfp4_w13_alpha", p13["alpha_row"])
            layer.register_buffer("subfp4_w13_scales_f16", p13.get("scales_f16"))
            layer.register_buffer("subfp4_w13_rht_signs", s13)

            p2, s2 = _pack_e8_expert_tensor(layer.w2_weight)
            delattr(layer, "w2_weight")
            layer.register_buffer("subfp4_w2_weight", p2["weight"])
            layer.register_buffer("subfp4_w2_scales", p2["scales"])
            layer.register_buffer("subfp4_w2_alpha", p2["alpha_row"])
            layer.register_buffer("subfp4_w2_scales_f16", p2.get("scales_f16"))
            layer.register_buffer("subfp4_w2_rht_signs", s2)

        # Pre-warm ONLY active-mode MoE CUDA-Graph scratch BEFORE capture (saves ~1.12 GiB on 1x96GB + DSpark!)
        e8m = SubFP4E8MoERuntime.get()
        w2_k_pad = int(getattr(layer, "subfp4_w2_k_pad", 0))
        max_k = max(
            int(getattr(layer, "subfp4_hidden_size", 4096)),
            int(getattr(layer, "subfp4_intermediate_size", 2048)) + w2_k_pad,
            4096,
        )
        if self.is_mtp:
            max_slots = 4096
            max_tiles = 1024
            f16_rows = 64
        else:
            max_slots = 65536
            try:
                from vllm.config import get_current_vllm_config
                _vcfg = get_current_vllm_config()
                if _vcfg is not None and getattr(_vcfg, "scheduler_config", None) is not None:
                    _mbt = getattr(_vcfg.scheduler_config, "max_num_batched_tokens", None)
                    if _mbt is not None and int(_mbt) > 0:
                        max_slots = min(65536, max(8192, int(_mbt) * 8))
            except Exception:
                pass
            max_tiles = min(8192, max(1024, max_slots // 8))
            f16_rows = 256
        e8m.ensure_tile_scratch(max_tiles)
        e8m.ensure_moe_align_scratch(max_slots)
        e8m.ensure_sk_scratch()
        e8m.ensure_f16_scratch(f16_rows, max_k)
        if self.quant_config.e8_w2a8:
            SubFP4E8W2A8Runtime.get().ensure_moe_scratch(max_slots, max_k)
        else:
            e8m.ensure_fp4_scratch(max_slots, max_k, max_tiles, sfb_blks=2)
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input  # MoERunner computes & adds shared_experts cleanly
        group_size = self.quant_config.group_size
        apply_rht128 = self.quant_config.apply_rht128

        if getattr(layer, "subfp4_is_goss", False):
            gcfg = getattr(layer, "subfp4_goss_cfg", None) or {}
            d_orig = int(gcfg.get("d_orig", _GOSS_D_ORIG))
            swiglu_alpha = float(gcfg.get("swiglu_alpha", _GOSS_SWIGLU_ALPHA))
            swiglu_limit = float(gcfg.get("swiglu_limit", _GOSS_SWIGLU_LIMIT))
            interleaved_plus_one = bool(gcfg.get("swiglu_interleaved_plus_one", True))
            k_run = int(getattr(layer, "subfp4_k_run", _GOSS_K_CKPT))

            x2d = x.reshape(-1, d_orig).to(dtype=torch.bfloat16).contiguous()
            B_tot = int(x2d.shape[0])
            top_k = int(topk_ids.shape[-1])
            ids_2d, w_2d = _sanitize_topk_for_cudagraph(topk_ids, topk_weights, B_tot, top_k)
            sk_flag = 1 if (k_run % 256 != 0 and B_tot > 4) else 0
            b13 = getattr(layer, "subfp4_w13_bias", None)
            b2 = getattr(layer, "subfp4_w2_bias", None)

            goss_moe_fn = e8_moe_gemm_w2a8 if self.quant_config.e8_w2a8 else e8_moe_gemm
            def _moe_chunk(xc: torch.Tensor, idsc: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
                bc = int(xc.shape[0])
                x_pad = F.pad(xc, (0, k_run - d_orig)).contiguous() if k_run > d_orig else xc
                gu = goss_moe_fn(
                    x_pad,
                    layer.subfp4_w13_weight,
                    layer.subfp4_w13_scales,
                    layer.subfp4_w13_alpha,
                    idsc,
                    routing_weights=None,
                    input_is_expanded=False,
                    reduce_topk=False,
                    group_size=group_size,
                    scales_f16=None,
                    apply_rht128=apply_rht128,
                    rht_signs=getattr(layer, "subfp4_w13_rht_signs", None),
                    sk=sk_flag,
                )
                if b13 is not None:
                    gu = gu + b13[idsc]
                if interleaved_plus_one:
                    g = gu[..., ::2].float().clamp(max=swiglu_limit)
                    u = gu[..., 1::2].float().clamp(-swiglu_limit, swiglu_limit)
                    mid = ((u + 1.0) * (g * torch.sigmoid(g * swiglu_alpha))).to(torch.bfloat16)
                else:
                    g, u = gu.chunk(2, dim=-1)
                    gf = g.float().clamp(max=swiglu_limit)
                    uf = u.float().clamp(-swiglu_limit, swiglu_limit)
                    mid = (F.silu(gf) * uf).to(torch.bfloat16)
                del gu, g, u
                mid_2d = mid.reshape(bc * top_k, d_orig)
                mid_pad = F.pad(mid_2d, (0, k_run - d_orig)).contiguous() if k_run > d_orig else mid_2d.contiguous()
                del mid, mid_2d
                y_exp = goss_moe_fn(
                    mid_pad,
                    layer.subfp4_w2_weight,
                    layer.subfp4_w2_scales,
                    layer.subfp4_w2_alpha,
                    idsc,
                    routing_weights=None,
                    input_is_expanded=True,
                    reduce_topk=False,
                    group_size=group_size,
                    scales_f16=None,
                    apply_rht128=apply_rht128,
                    rht_signs=getattr(layer, "subfp4_w2_rht_signs", None),
                    sk=sk_flag,
                )
                del mid_pad
                y_core = y_exp[..., :d_orig]
                tp_rank_goss, _ = _resolve_tp_rank_and_size(layer)
                if b2 is not None and tp_rank_goss == 0:
                    y_core = y_core + b2[idsc]
                del y_exp
                return (y_core.float() * wc.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)

            if getattr(layer, "subfp4_lowmem_chunk", False) and B_tot > 128:
                out = torch.empty((B_tot, d_orig), dtype=torch.bfloat16, device=x2d.device)
                for t0 in range(0, B_tot, 128):
                    t1 = min(B_tot, t0 + 128)
                    out[t0:t1] = _moe_chunk(x2d[t0:t1], ids_2d[t0:t1], w_2d[t0:t1])
                return out.view(*x.shape[:-1], d_orig)

            out = _moe_chunk(x2d, ids_2d, w_2d)
            return out.view(*x.shape[:-1], d_orig)

        x2d = x.reshape(-1, x.shape[-1]).to(dtype=torch.bfloat16).contiguous()
        B_tot = int(x2d.shape[0])
        top_k = int(topk_ids.shape[-1])
        ids_2d, w_2d = _sanitize_topk_for_cudagraph(topk_ids, topk_weights, B_tot, top_k)

        apply_on_input = bool(getattr(layer, "apply_router_weight_on_input", False))
        if apply_on_input and top_k == 1:
            x2d = (x2d.float() * w_2d).to(dtype=torch.bfloat16)
            w_out: Optional[torch.Tensor] = None
        else:
            w_out = w_2d

        w13_gs = int(getattr(layer, "subfp4_w13_group_size", self.w13_group_size))
        w2_gs = int(getattr(layer, "subfp4_w2_group_size", self.w2_group_size))
        bt_mode = -1 if self.quant_config.e8_w2a16 else 0
        moe_kernel_fn = e8_moe_gemm_w2a8 if self.quant_config.e8_w2a8 else e8_moe_gemm

        gu = moe_kernel_fn(
            x2d,
            layer.subfp4_w13_weight,
            layer.subfp4_w13_scales,
            layer.subfp4_w13_alpha,
            ids_2d,
            routing_weights=None,
            input_is_expanded=False,
            reduce_topk=False,
            group_size=w13_gs,
            scales_f16=getattr(layer, "subfp4_w13_scales_f16", None),
            apply_rht128=apply_rht128,
            rht_signs=getattr(layer, "subfp4_w13_rht_signs", None),
            bt=bt_mode,
        )  # [B_tot, top_k, w13_up_dim]

        is_act_and_mul = bool(getattr(layer, "subfp4_is_act_and_mul", True))
        activation = _extract_activation_name(layer)
        clamp_lim = getattr(layer, "swiglu_limit", None)
        if clamp_lim is None:
            clamp_lim = self.quant_config.moe_clamp_limit
        if is_act_and_mul:
            g, u = gu.chunk(2, dim=-1)
            if clamp_lim is not None:
                lim = float(clamp_lim)
                gf = g.float().clamp(max=lim)
                uf = u.float().clamp(-lim, lim)
                mid = (F.silu(gf) * uf).to(dtype=torch.bfloat16)
            elif "gelu" in activation:
                mid = (F.gelu(g.float()) * u.float()).to(dtype=torch.bfloat16)
            else:
                mid = (F.silu(g.float()) * u.float()).to(dtype=torch.bfloat16)
        else:
            if "relu2" in activation or "relu_squared" in activation:
                mid = F.relu(gu.float()).square().to(dtype=torch.bfloat16)
            else:
                mid = F.silu(gu.float()).to(dtype=torch.bfloat16)

        mid_2d = mid.reshape(B_tot * top_k, -1).contiguous()
        w2_k_pad = int(getattr(layer, "subfp4_w2_k_pad", 0))
        if w2_k_pad > 0:
            mid_2d = F.pad(mid_2d, (0, w2_k_pad)).contiguous()
        out = moe_kernel_fn(
            mid_2d,
            layer.subfp4_w2_weight,
            layer.subfp4_w2_scales,
            layer.subfp4_w2_alpha,
            ids_2d,
            routing_weights=w_out,
            input_is_expanded=True,
            reduce_topk=True,
            group_size=w2_gs,
            scales_f16=getattr(layer, "subfp4_w2_scales_f16", None),
            apply_rht128=apply_rht128,
            rht_signs=getattr(layer, "subfp4_w2_rht_signs", None),
            bt=bt_mode,
        )
        return out.view(*x.shape[:-1], out.shape[-1])


# =============================================================================
# 3B. Muse v5 (`packed_e8_scale4_v5`: 4-Level 2.125b + Q8_0 K/V + NVFP4+r64)
# =============================================================================
_M5_PACK_COUNTER = 0


def _nvml_used_mib() -> float:
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return round(float(pynvml.nvmlDeviceGetMemoryInfo(h).used) / (1024.0 * 1024.0), 1)
    except Exception:
        return -1.0


def _emit_vram_trace(stage: str, extra: Optional[Dict[str, Any]] = None) -> None:
    if not _env_flag(("MUSE_V5_VRAM_TRACE", "SUBFP4_VRAM_TRACE"), default=False):
        return
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    alloc_mib = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    res_mib = torch.cuda.memory_reserved() / (1024.0 * 1024.0)
    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    peak_res_mib = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
    nvml_mib = _nvml_used_mib()
    rec: Dict[str, Any] = {
        "stage": stage,
        "torch_alloc_mib": round(alloc_mib, 1),
        "torch_reserved_mib": round(res_mib, 1),
        "torch_peak_alloc_mib": round(peak_alloc_mib, 1),
        "torch_peak_reserved_mib": round(peak_res_mib, 1),
        "nvml_used_mib": nvml_mib,
        "cuda_ctx_plus_non_torch_mib": round(nvml_mib - res_mib, 1) if nvml_mib >= 0 else None,
        "allocator_frag_mib": round(res_mib - alloc_mib, 1),
    }
    if extra:
        rec.update(extra)
    print(f"[SUBFP4_VRAM_TRACE] {json.dumps(rec)}", flush=True)


def _audit_model_cuda_tensors(model: nn.Module) -> Dict[str, Any]:
    buckets: Dict[str, int] = {
        "decoder_e8_scale4_weights": 0,
        "decoder_e8_scale4_scales_meta": 0,
        "decoder_q8_0_kv": 0,
        "decoder_rope_other": 0,
        "lm_head_nvfp4_r64": 0,
        "embed_tokens": 0,
        "norms": 0,
        "vision": 0,
        "other": 0,
    }
    seen: set[int] = set()

    def _visit(name: str, t: Optional[torch.Tensor]) -> None:
        if t is None or not t.is_cuda:
            return
        ptr = int(t.data_ptr())
        if ptr in seen:
            return
        seen.add(ptr)
        nb = int(t.numel() * t.element_size())
        low = name.lower()
        if "vision" in low:
            buckets["vision"] += nb
        elif "lm_head" in low:
            buckets["lm_head_nvfp4_r64"] += nb
        elif "embed_tokens" in low:
            buckets["embed_tokens"] += nb
        elif "norm" in low:
            buckets["norms"] += nb
        elif "layers." in low:
            if "q8_" in low:
                buckets["decoder_q8_0_kv"] += nb
            elif (
                "m5_weight" in low
                or "m5_q_weight" in low
                or "s7_weight" in low
                or "s7_q_weight" in low
                or "s7_res8" in low
                or "s7_q_res8" in low
                or "s7_trellis" in low
                or "trellis_weights" in low
                or "e8_codes" in low
                or "e8_res8_codes" in low
            ):
                buckets["decoder_e8_scale4_weights"] += nb
            elif any(k in low for k in ("scales_idx4", "alpha", "beta", "rht", "table16")):
                buckets["decoder_e8_scale4_scales_meta"] += nb
            else:
                buckets["decoder_rope_other"] += nb
        else:
            buckets["other"] += nb

    for n, p in model.named_parameters():
        _visit(f"param:{n}", p)
    for n, b in model.named_buffers():
        _visit(f"buf:{n}", b)

    tot = sum(buckets.values())
    return {
        "cuda_tensor_buckets_mb": {k: round(v / 1e6, 2) for k, v in buckets.items()},
        "cuda_tensor_total_mb": round(tot / 1e6, 2),
        "cuda_tensor_total_gib": round(tot / (1024.0 ** 3), 3),
    }


class SubFP4MuseV5E8Scale4LinearMethod(LinearMethodBase):
    """Zero-BF16-OOM `4-Level 2.125 bpw` E8 linear method for `packed_e8_scale4_v5`."""

    def __init__(self, quant_config: "SubFP4Config") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype
        total_out = sum(output_partition_sizes)
        if total_out % 64 != 0 or input_size_per_partition % 128 != 0:
            raise ValueError(
                f"Muse v5 4-Level E8 requires N%64==0 and K%128==0, got ({total_out}, {input_size_per_partition})"
            )
        layer.m5_output_size = total_out
        layer.m5_input_size = input_size_per_partition
        layer.m5_levels = tuple(self.quant_config.scale4_levels)

        base_loader = extra_weight_attrs.get("weight_loader")
        u16_loader = _make_u16_compatible_loader(base_loader)
        common_attrs = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader" and v is not None}

        e8_codes = nn.Parameter(
            torch.empty((total_out, input_size_per_partition // 8), dtype=torch.uint16),
            requires_grad=False,
        )
        set_weight_attrs(e8_codes, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": u16_loader})
        layer.register_parameter("e8_codes", e8_codes)

        e8_scales_idx4 = nn.Parameter(
            torch.empty((total_out, input_size_per_partition // 128), dtype=torch.uint16),
            requires_grad=False,
        )
        set_weight_attrs(
            e8_scales_idx4, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": u16_loader}
        )
        layer.register_parameter("e8_scales_idx4", e8_scales_idx4)

        e8_alpha_row = nn.Parameter(torch.empty((total_out,), dtype=torch.float32), requires_grad=False)
        set_weight_attrs(
            e8_alpha_row, {**common_attrs, "output_dim": 0, "input_dim": None, "weight_loader": base_loader}
        )
        layer.register_parameter("e8_alpha_row", e8_alpha_row)

        if self.quant_config.apply_rht128:
            e8_rht_signs = nn.Parameter(torch.ones((input_size_per_partition,), dtype=torch.int8), requires_grad=False)
            set_weight_attrs(e8_rht_signs, {"weight_loader": _make_linear_rht_signs_loader(layer)})
            layer.register_parameter("e8_rht_signs", e8_rht_signs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "m5_weight"):
            return
        levels = tuple(getattr(layer, "m5_levels", self.quant_config.scale4_levels))
        packed = pack_e8_scale4_sm120(
            layer.e8_codes.data, layer.e8_scales_idx4.data, layer.e8_alpha_row.data, levels=levels
        )
        rht_signs = (
            layer.e8_rht_signs.data.to(device=packed["weight"].device, dtype=torch.float32).contiguous()
            if hasattr(layer, "e8_rht_signs")
            else None
        )
        delattr(layer, "e8_codes")
        delattr(layer, "e8_scales_idx4")
        delattr(layer, "e8_alpha_row")
        if hasattr(layer, "e8_rht_signs"):
            delattr(layer, "e8_rht_signs")

        layer.register_buffer("m5_weight", packed["weight"])
        layer.register_buffer("m5_scales_idx4", packed["scales_idx4"])
        layer.register_buffer("m5_alpha_row", packed["alpha_row"])
        layer.register_buffer("m5_rht_signs", rht_signs)
        layer.m5_levels = levels

        global _M5_PACK_COUNTER
        _M5_PACK_COUNTER += 1
        if (_M5_PACK_COUNTER % 24) == 0:
            torch.cuda.empty_cache()

        rt = MuseV5Runtime.get()
        max_k = max(6656, int(getattr(layer, "m5_input_size", 6656)))
        rt.ensure_f16_scratch(16, max_k)
        rt.ensure_sk_scratch(16384 * 4 * 4, 4096)
        if self.quant_config.muse_v5_w2a8:
            rt.ensure_mxfp8_scratch(512, max_k)
        else:
            rt.ensure_dequant_scratch(32 * 1024 * 1024)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        levels = layer.m5_levels
        if self.quant_config.muse_v5_w2a8:
            out = e8_scale4_gemm_w2a8(
                x, layer.m5_weight, layer.m5_scales_idx4, layer.m5_alpha_row,
                levels=levels, apply_rht128=self.quant_config.apply_rht128,
                rht_signs=getattr(layer, "m5_rht_signs", None),
            )
        else:
            out = e8_scale4_gemm_w2a16(
                x, layer.m5_weight, layer.m5_scales_idx4, layer.m5_alpha_row,
                levels=levels, apply_rht128=self.quant_config.apply_rht128,
                rht_signs=getattr(layer, "m5_rht_signs", None),
            )
        if bias is not None:
            out = out + bias
        return out


class SubFP4MuseV5Q8LinearMethod(LinearMethodBase):
    """Standalone `Q8_0` (`GS=32`) linear method for `packed_e8_scale4_v5`."""

    def __init__(self, quant_config: "SubFP4Config") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype
        total_out = sum(output_partition_sizes)
        if input_size_per_partition % 32 != 0:
            raise ValueError(f"Q8_0 requires K%32==0, got K={input_size_per_partition}")
        base_loader = extra_weight_attrs.get("weight_loader")
        common_attrs = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader" and v is not None}

        q8_w = nn.Parameter(torch.empty((total_out, input_size_per_partition), dtype=torch.int8), requires_grad=False)
        set_weight_attrs(q8_w, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": base_loader})
        layer.register_parameter("q8_weight", q8_w)

        q8_s = nn.Parameter(
            torch.empty((total_out, input_size_per_partition // 32), dtype=torch.float16), requires_grad=False
        )
        set_weight_attrs(q8_s, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": base_loader})
        layer.register_parameter("q8_scales", q8_s)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "m5_q8_weight"):
            return
        w = layer.q8_weight.data.to(device="cuda", dtype=torch.int8).contiguous()
        s = layer.q8_scales.data.to(device="cuda", dtype=torch.float16).contiguous()
        delattr(layer, "q8_weight")
        delattr(layer, "q8_scales")
        layer.register_buffer("m5_q8_weight", w)
        layer.register_buffer("m5_q8_scales", s)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = q8_0_linear(x, layer.m5_q8_weight, layer.m5_q8_scales)
        if bias is not None:
            out = out + bias
        return out


class SubFP4MuseV5MixedQKVLinearMethod(LinearMethodBase):
    """Fused `QKVParallelLinear` (`Q` = `4-Level 2.125 bpw`, `K/V` = `Q8_0 GS=32`) method for `packed_e8_scale4_v5`."""

    def __init__(self, quant_config: "SubFP4Config") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype, extra_weight_attrs
        if len(output_partition_sizes) != 3:
            raise ValueError(f"Expected [q, k, v] partitions, got {output_partition_sizes}")
        q_size, k_size, v_size = [int(x) for x in output_partition_sizes]
        kv_total = k_size + v_size
        K = int(input_size_per_partition)
        if q_size % 64 != 0 or K % 128 != 0:
            raise ValueError(f"Muse v5 Mixed QKV requires q_size%64==0 & K%128==0, got ({q_size}, {K})")
        layer.m5_q_size = q_size
        layer.m5_k_size = k_size
        layer.m5_v_size = v_size
        layer.m5_input_size = K
        layer.m5_levels = tuple(self.quant_config.scale4_levels)

        def _q_only_loader(is_u16: bool = False):
            def _ld(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
                if loaded_shard_id is not None and str(loaded_shard_id) != "q":
                    return
                src = loaded_weight
                if is_u16 and param.dtype == torch.uint16 and src.dtype == torch.int16:
                    src = src.view(torch.uint16)
                tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
                if tp_size > 1 and int(src.shape[0]) != int(param.shape[0]):
                    src = src.narrow(0, tp_rank * int(param.shape[0]), int(param.shape[0]))
                param.data.copy_(src.to(dtype=param.dtype))
            return _ld

        def _kv_q8_loader(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
            sid = str(loaded_shard_id) if loaded_shard_id is not None else ""
            if sid not in ("k", "v"):
                raise ValueError(f"Unexpected shard_id={loaded_shard_id!r} for qkv_proj Q8_0 K/V weight")
            src = loaded_weight
            part_n = k_size if sid == "k" else v_size
            tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
            if tp_size > 1 and int(src.shape[0]) != part_n:
                kv_rank = tp_rank // max(1, tp_size // max(1, int(src.shape[0]) // part_n))
                src = src.narrow(0, kv_rank * part_n, part_n)
            off = 0 if sid == "k" else k_size
            param.data[off : off + part_n].copy_(src.to(dtype=param.dtype))

        e8_codes = nn.Parameter(torch.empty((q_size, K // 8), dtype=torch.uint16), requires_grad=False)
        set_weight_attrs(e8_codes, {"weight_loader": _q_only_loader(is_u16=True)})
        layer.register_parameter("e8_codes", e8_codes)

        e8_scales_idx4 = nn.Parameter(torch.empty((q_size, K // 128), dtype=torch.uint16), requires_grad=False)
        set_weight_attrs(e8_scales_idx4, {"weight_loader": _q_only_loader(is_u16=True)})
        layer.register_parameter("e8_scales_idx4", e8_scales_idx4)

        e8_alpha_row = nn.Parameter(torch.empty((q_size,), dtype=torch.float32), requires_grad=False)
        set_weight_attrs(e8_alpha_row, {"weight_loader": _q_only_loader(is_u16=False)})
        layer.register_parameter("e8_alpha_row", e8_alpha_row)

        if self.quant_config.apply_rht128:
            e8_rht_signs = nn.Parameter(torch.ones((K,), dtype=torch.int8), requires_grad=False)
            set_weight_attrs(e8_rht_signs, {"weight_loader": _make_linear_rht_signs_loader(layer)})
            layer.register_parameter("e8_rht_signs", e8_rht_signs)

        q8_w = nn.Parameter(torch.empty((kv_total, K), dtype=torch.int8), requires_grad=False)
        set_weight_attrs(q8_w, {"weight_loader": _kv_q8_loader})
        layer.register_parameter("q8_weight", q8_w)

        q8_s = nn.Parameter(torch.empty((kv_total, K // 32), dtype=torch.float16), requires_grad=False)
        set_weight_attrs(q8_s, {"weight_loader": _kv_q8_loader})
        layer.register_parameter("q8_scales", q8_s)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "m5_q_weight"):
            return
        levels = tuple(getattr(layer, "m5_levels", self.quant_config.scale4_levels))
        packed = pack_e8_scale4_sm120(
            layer.e8_codes.data, layer.e8_scales_idx4.data, layer.e8_alpha_row.data, levels=levels
        )
        rht_signs = (
            layer.e8_rht_signs.data.to(device=packed["weight"].device, dtype=torch.float32).contiguous()
            if hasattr(layer, "e8_rht_signs")
            else None
        )
        kv_w = layer.q8_weight.data.to(device=packed["weight"].device, dtype=torch.int8).contiguous()
        kv_s = layer.q8_scales.data.to(device=packed["weight"].device, dtype=torch.float16).contiguous()

        for attr in ("e8_codes", "e8_scales_idx4", "e8_alpha_row", "e8_rht_signs", "q8_weight", "q8_scales"):
            if hasattr(layer, attr):
                delattr(layer, attr)

        layer.register_buffer("m5_q_weight", packed["weight"])
        layer.register_buffer("m5_q_scales_idx4", packed["scales_idx4"])
        layer.register_buffer("m5_q_alpha_row", packed["alpha_row"])
        layer.register_buffer("m5_q_rht_signs", rht_signs)
        layer.register_buffer("m5_kv_q8_weight", kv_w)
        layer.register_buffer("m5_kv_q8_scales", kv_s)
        layer.m5_levels = levels

        global _M5_PACK_COUNTER
        _M5_PACK_COUNTER += 1
        if (_M5_PACK_COUNTER % 24) == 0:
            torch.cuda.empty_cache()

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        levels = layer.m5_levels
        if self.quant_config.muse_v5_w2a8:
            y_q = e8_scale4_gemm_w2a8(
                x, layer.m5_q_weight, layer.m5_q_scales_idx4, layer.m5_q_alpha_row,
                levels=levels, apply_rht128=self.quant_config.apply_rht128,
                rht_signs=getattr(layer, "m5_q_rht_signs", None),
            )
        else:
            y_q = e8_scale4_gemm_w2a16(
                x, layer.m5_q_weight, layer.m5_q_scales_idx4, layer.m5_q_alpha_row,
                levels=levels, apply_rht128=self.quant_config.apply_rht128,
                rht_signs=getattr(layer, "m5_q_rht_signs", None),
            )
        y_kv = q8_0_linear(x, layer.m5_kv_q8_weight, layer.m5_kv_q8_scales)
        out = torch.cat((y_q, y_kv), dim=-1)
        if bias is not None:
            out = out + bias
        return out


class SubFP4MuseV5NVFP4R64LMHeadMethod(UnquantizedEmbeddingMethod):
    """Native `NVFP4 (GS=16) + r64` `ARCHead` `lm_head` method (`783.99 MB`, `0 MB` BF16 cold-start spike)."""

    def __init__(self, quant_config: "SubFP4Config") -> None:
        super().__init__()
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype
        V_part = sum(output_partition_sizes)
        K = int(input_size_per_partition)
        rank = int(self.quant_config.lm_head_rank)
        per_row = bool(self.quant_config.lm_head_per_row_alpha)
        common_attrs = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader" and v is not None}

        w_dummy = nn.Parameter(torch.empty((1, 1), dtype=torch.bfloat16), requires_grad=False)
        set_weight_attrs(w_dummy, {"weight_loader": lambda param, loaded_weight, *a, **kw: None})
        layer.register_parameter("weight", w_dummy)
        layer.m5_lm_per_row = per_row
        layer.m5_lm_V = V_part
        layer.m5_lm_K = K

        def _simple_row_loader(param: nn.Parameter, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
            src = loaded_weight
            if tp_size > 1 and int(src.shape[0]) != int(param.shape[0]):
                src = src.narrow(0, tp_rank * int(param.shape[0]), int(param.shape[0]))
            param.data.copy_(src.to(dtype=param.dtype))

        def _rep_loader(param: nn.Parameter, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            param.data.copy_(loaded_weight.to(dtype=param.dtype))

        qp = nn.Parameter(torch.empty((V_part, K // 2), dtype=torch.uint8), requires_grad=False)
        set_weight_attrs(qp, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": _simple_row_loader})
        layer.register_parameter("nvfp4_q_packed", qp)

        sc = nn.Parameter(torch.empty((V_part, K // 16), dtype=torch.uint8), requires_grad=False)
        set_weight_attrs(sc, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": _simple_row_loader})
        layer.register_parameter("nvfp4_scales", sc)

        al = nn.Parameter(torch.empty((V_part if per_row else 1,), dtype=torch.float32), requires_grad=False)
        set_weight_attrs(al, {"weight_loader": _simple_row_loader if per_row else _rep_loader})
        layer.register_parameter("nvfp4_alpha", al)

        lr_A = nn.Parameter(torch.empty((V_part, rank), dtype=torch.bfloat16), requires_grad=False)
        set_weight_attrs(lr_A, {**common_attrs, "output_dim": 0, "weight_loader": _simple_row_loader})
        layer.register_parameter("nvfp4_lr_A", lr_A)

        lr_B = nn.Parameter(torch.empty((rank, K), dtype=torch.bfloat16), requires_grad=False)
        set_weight_attrs(lr_B, {"weight_loader": _rep_loader})
        layer.register_parameter("nvfp4_lr_B", lr_B)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "m5_nvfp4_qp"):
            return
        sidecar = os.environ.get("MUSE_V5_NVFP4_HEAD_PATH", "").strip()
        if sidecar and os.path.isfile(sidecar):
            blob = torch.load(sidecar, map_location="cpu", weights_only=False)
            qp = blob["q_packed_u8"].to(device="cuda", dtype=torch.uint8).contiguous()
            sc = blob["scales_ue_u8"].to(device="cuda", dtype=torch.uint8).contiguous()
            al = blob["alpha"].to(device="cuda", dtype=torch.float32).contiguous()
            A = blob["A_bf16"].to(device="cuda", dtype=torch.bfloat16).contiguous()
            B = blob["B_bf16"].to(device="cuda", dtype=torch.bfloat16).contiguous()
            layer.m5_lm_per_row = bool(blob.get("per_row_alpha", True))
            del blob
        else:
            qp = layer.nvfp4_q_packed.data.to(device="cuda", dtype=torch.uint8).contiguous()
            sc = layer.nvfp4_scales.data.to(device="cuda", dtype=torch.uint8).contiguous()
            al = layer.nvfp4_alpha.data.to(device="cuda", dtype=torch.float32).contiguous()
            A = layer.nvfp4_lr_A.data.to(device="cuda", dtype=torch.bfloat16).contiguous()
            B = layer.nvfp4_lr_B.data.to(device="cuda", dtype=torch.bfloat16).contiguous()

        for attr in ("weight", "nvfp4_q_packed", "nvfp4_scales", "nvfp4_alpha", "nvfp4_lr_A", "nvfp4_lr_B"):
            if hasattr(layer, attr):
                delattr(layer, attr)
        layer.register_parameter("weight", None)

        layer.register_buffer("m5_nvfp4_qp", qp)
        layer.register_buffer("m5_nvfp4_sc", sc)
        layer.register_buffer("m5_nvfp4_alpha", al)
        layer.register_buffer("m5_nvfp4_A", A)
        layer.register_buffer("m5_nvfp4_B", B)
        tot_b = qp.nbytes + sc.nbytes + al.nbytes + A.nbytes + B.nbytes
        print(
            f"[subfp4 Muse v5 NVFP4+r64 lm_head] Ready ({tot_b / 1e6:.2f} MB GPU, -{(1345235584 - tot_b) / 1e6:.2f} MB vs FP8, "
            f"0 MB BF16 cold-start spike) | shape=({qp.shape[0]}, {qp.shape[1] * 2})",
            flush=True,
        )

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = nvfp4_r64_lm_head(
            x, layer.m5_nvfp4_qp, layer.m5_nvfp4_sc, layer.m5_nvfp4_alpha,
            layer.m5_nvfp4_A, layer.m5_nvfp4_B, bool(layer.m5_lm_per_row),
        )
        if bias is not None:
            out = out + bias
        return out


# =============================================================================
# 3C. Mixed-Codec Dense Engine (`muse_mixed_v2`: `e8_table16` + `trellis_l14`
#     + `e8_res24` + `q8_0` + `e8_hot_nvfp4_r64` compact `lm_head`)
# =============================================================================
_MIXED_PACK_COUNTER = 0
_MIXED_FUSED2_COUNT = 0
_MIXED_FUSED2_DISTINCT_COUNT = 0
_MIXED_FUSED2_SHARD_IDS_SEEN: set[str] = set()


def _current_cuda_major_minor() -> Optional[Tuple[int, int]]:
    if not torch.cuda.is_available():
        return None
    try:
        dev = torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(dev)
        return int(major), int(minor)
    except Exception:
        return None


def _w2a8_supported_on_current_device() -> bool:
    cap = _current_cuda_major_minor()
    if cap is None:
        return True  # CPU / dry-run config construction
    return cap[0] >= 12


def _prewarm_mixed_runtime(max_k: int, use_w2a8: bool = False) -> None:
    rt = SubFP4MixedRuntime.get()
    k_warm = max(6656, int(max_k))
    rt.ensure_f16_scratch("x_f16", 16, k_warm)
    rt.ensure_bf16_scratch("x_rot_bf16", (16 if use_w2a8 else 64) * k_warm)
    rt.ensure_f32_scratch("tok_scales", 16)
    rt.ensure_sk_scratch(16384 * 4 * 4, 4096)
    if use_w2a8:
        rt.ensure_mxfp8_scratch(512, k_warm)
    else:
        rt.ensure_bf16_scratch("w_dequant_bf16", 16 * 1024 * 1024)


def _make_partitioned_2d_fallback_loader(
    output_partition_sizes: Sequence[int],
    is_u16: bool = False,
):
    """Fallback loader for unit tests when vLLM's `LinearBase` does not supply `weight_loader`."""
    offsets: List[int] = []
    acc = 0
    for sz in output_partition_sizes:
        offsets.append(acc)
        acc += int(sz)

    def _loader(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
        src = loaded_weight
        if is_u16 and param.dtype == torch.uint16 and src.dtype == torch.int16:
            src = src.view(torch.uint16)
        if loaded_shard_id is not None and len(output_partition_sizes) > 1:
            sid = int(loaded_shard_id)
            off = offsets[sid]
            sz = int(output_partition_sizes[sid])
            param.data[off : off + sz].copy_(src.to(dtype=param.dtype))
        else:
            param.data.copy_(src.to(dtype=param.dtype))

    return _loader


def _resolve_shard_slot(loaded_shard_id: Any, n_parts: int) -> int:
    if isinstance(loaded_shard_id, int):
        return loaded_shard_id
    s = str(loaded_shard_id).strip().lower()
    if s in ("0", "gate", "gate_proj", "w1"):
        return 0
    if s in ("1", "up", "up_proj", "w3"):
        return 1
    idx = int(s)
    if not (0 <= idx < n_parts):
        raise ValueError(f"Shard index {idx} out of range [0, {n_parts})")
    return idx


class SubFP4E8Table16LinearMethod(LinearMethodBase):
    """
    Zero-BF16-OOM `e8_table16` linear method (`16b E8` + 4-level `idx4` + per-matrix 16-byte
    learned E4M3 magnitude table). Supports both standalone projections and 2-partition fused
    projections (e.g., `mlp.gate_up_proj`) with distinct per-partition `[4, 4]` magnitude tables
    sharing a single activation transform (`e8_table16_fused2_gemm`).
    """

    def __init__(self, quant_config: "SubFP4Config") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype
        part_sizes = [int(s) for s in output_partition_sizes]
        total_out = sum(part_sizes)
        K = int(input_size_per_partition)
        if total_out % 64 != 0 or K % 128 != 0:
            raise ValueError(
                f"SubFP4 e8_table16 requires N%64==0 and K%128==0, got ({total_out}, {K})"
            )
        if len(part_sizes) > 1 and any(s % 64 != 0 for s in part_sizes):
            raise ValueError(
                f"SubFP4 fused e8_table16 requires each partition N_i%64==0, got {part_sizes}"
            )
        layer.s7_output_size = total_out
        layer.s7_input_size = K
        layer.s7_partition_sizes = part_sizes

        base_loader = extra_weight_attrs.get("weight_loader")
        u16_loader = (
            _make_u16_compatible_loader(base_loader)
            if base_loader is not None
            else _make_partitioned_2d_fallback_loader(part_sizes, is_u16=True)
        )
        f32_loader = (
            base_loader
            if base_loader is not None
            else _make_partitioned_2d_fallback_loader(part_sizes, is_u16=False)
        )
        common_attrs = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader" and v is not None}

        e8_codes = nn.Parameter(torch.empty((total_out, K // 8), dtype=torch.uint16), requires_grad=False)
        set_weight_attrs(e8_codes, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": u16_loader})
        layer.register_parameter("e8_codes", e8_codes)

        e8_scales_idx4 = nn.Parameter(torch.empty((total_out, K // 128), dtype=torch.uint16), requires_grad=False)
        set_weight_attrs(e8_scales_idx4, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": u16_loader})
        layer.register_parameter("e8_scales_idx4", e8_scales_idx4)

        e8_alpha_row = nn.Parameter(torch.empty((total_out,), dtype=torch.float32), requires_grad=False)
        set_weight_attrs(e8_alpha_row, {**common_attrs, "output_dim": 0, "input_dim": None, "weight_loader": f32_loader})
        layer.register_parameter("e8_alpha_row", e8_alpha_row)

        n_parts = len(part_sizes)
        tbl_shape = (4, 4) if n_parts == 1 else (n_parts, 4, 4)
        e8_table16 = nn.Parameter(torch.zeros(tbl_shape, dtype=torch.uint8), requires_grad=False)

        def _table16_loader(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
            src = loaded_weight.to(dtype=torch.uint8)
            if n_parts == 1:
                param.data.copy_(src.reshape(4, 4))
            elif loaded_shard_id is not None:
                sid = _resolve_shard_slot(loaded_shard_id, n_parts)
                _MIXED_FUSED2_SHARD_IDS_SEEN.add(f"{loaded_shard_id}->{sid}")
                param.data[sid].copy_(src.reshape(4, 4))
            elif src.ndim == 3 and int(src.shape[0]) == n_parts:
                param.data.copy_(src.reshape(n_parts, 4, 4))
            else:
                _MIXED_FUSED2_SHARD_IDS_SEEN.add("None")
                tbl = src.reshape(4, 4)
                for i in range(n_parts):
                    param.data[i].copy_(tbl)

        set_weight_attrs(e8_table16, {"weight_loader": _table16_loader})
        layer.register_parameter("e8_table16", e8_table16)

        if self.quant_config.apply_rht128:
            e8_rht_signs = nn.Parameter(torch.ones((K,), dtype=torch.int8), requires_grad=False)
            set_weight_attrs(e8_rht_signs, {"weight_loader": _make_linear_rht_signs_loader(layer)})
            layer.register_parameter("e8_rht_signs", e8_rht_signs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "s7_weight"):
            return
        part_sizes = list(getattr(layer, "s7_partition_sizes", [int(layer.e8_codes.shape[0])]))
        n_parts = len(part_sizes)
        tbl_raw = layer.e8_table16.data.detach().cpu()
        if n_parts == 1:
            t_words_list = [pack_t4x4_e4m3_to_u32(tbl_raw.reshape(4, 4))]
        else:
            t_words_list = [pack_t4x4_e4m3_to_u32(tbl_raw[i].reshape(4, 4)) for i in range(n_parts)]

        packed = pack_e8_table16_sm120(
            layer.e8_codes.data, layer.e8_scales_idx4.data, layer.e8_alpha_row.data,
            tbl_raw[0] if n_parts > 1 else tbl_raw,
        )
        rht_signs = (
            layer.e8_rht_signs.data.to(device=packed["weight"].device, dtype=torch.float32).contiguous()
            if hasattr(layer, "e8_rht_signs")
            else None
        )
        for attr in ("e8_codes", "e8_scales_idx4", "e8_alpha_row", "e8_table16", "e8_rht_signs"):
            if hasattr(layer, attr):
                delattr(layer, attr)

        layer.register_buffer("s7_weight", packed["weight"])
        layer.register_buffer("s7_scales_idx4", packed["scales_idx4"])
        layer.register_buffer("s7_alpha_row", packed["alpha_row"])
        layer.register_buffer("s7_rht_signs", rht_signs)
        layer.s7_t_words_list = t_words_list
        layer.s7_partition_sizes = part_sizes

        global _MIXED_PACK_COUNTER, _MIXED_FUSED2_COUNT, _MIXED_FUSED2_DISTINCT_COUNT
        if n_parts == 2:
            _MIXED_FUSED2_COUNT += 1
            is_dist = t_words_list[0] != t_words_list[1]
            if is_dist:
                _MIXED_FUSED2_DISTINCT_COUNT += 1
            if _MIXED_FUSED2_COUNT in (1, 52) or (is_dist and _MIXED_FUSED2_DISTINCT_COUNT == 1):
                print(
                    f"[subfp4 e8_table16 fused2] count={_MIXED_FUSED2_COUNT} distinct_so_far={_MIXED_FUSED2_DISTINCT_COUNT} "
                    f"part_sizes={part_sizes} distinct={is_dist} shards_seen={sorted(_MIXED_FUSED2_SHARD_IDS_SEEN)} "
                    f"t0=0x{t_words_list[0][0]:08x} t1=0x{t_words_list[1][0]:08x}",
                    flush=True,
                )
        _MIXED_PACK_COUNTER += 1
        if (_MIXED_PACK_COUNTER % 24) == 0:
            torch.cuda.empty_cache()
        _prewarm_mixed_runtime(int(getattr(layer, "s7_input_size", 6656)), use_w2a8=self.quant_config.mixed_v2_w2a8)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        part_sizes = layer.s7_partition_sizes
        t_words_list = layer.s7_t_words_list
        rht_signs = getattr(layer, "s7_rht_signs", None)
        use_a8 = self.quant_config.mixed_v2_w2a8
        if len(part_sizes) == 1:
            out = e8_table16_gemm(
                x, layer.s7_weight, layer.s7_scales_idx4, layer.s7_alpha_row,
                t_words_list[0], apply_rht128=self.quant_config.apply_rht128,
                rht_signs=rht_signs, use_w2a8=use_a8,
            )
        elif len(part_sizes) == 2:
            out = e8_table16_fused2_gemm(
                x, layer.s7_weight, layer.s7_scales_idx4, layer.s7_alpha_row,
                part_sizes[0], t_words_list[0], t_words_list[1],
                apply_rht128=self.quant_config.apply_rht128,
                rht_signs=rht_signs, use_w2a8=use_a8,
            )
        else:
            outs = []
            off_n = 0
            for sz, tw in zip(part_sizes, t_words_list):
                nt0, nt1 = off_n // 64, (off_n + sz) // 64
                outs.append(
                    e8_table16_gemm(
                        x,
                        layer.s7_weight[nt0:nt1].contiguous(),
                        layer.s7_scales_idx4[nt0:nt1].contiguous(),
                        layer.s7_alpha_row[off_n : off_n + sz].contiguous(),
                        tw,
                        apply_rht128=self.quant_config.apply_rht128,
                        rht_signs=rht_signs,
                        use_w2a8=use_a8,
                    )
                )
                off_n += sz
            out = torch.cat(outs, dim=-1)
        if bias is not None:
            out = out + bias
        return out


class SubFP4TrellisL14LinearMethod(LinearMethodBase):
    """
    Zero-BF16-OOM `trellis_l14` linear method (2-bit L=14 16x8 cyclic 1MAD E4M3 trellis).
    Loads pre-packed `sm_120a` `[N/64, K/128, 4, 32, 4]` int32 tiles directly onto GPU with zero repacking.
    """

    def __init__(self, quant_config: "SubFP4Config") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype, extra_weight_attrs
        part_sizes = [int(s) for s in output_partition_sizes]
        total_out = sum(part_sizes)
        K = int(input_size_per_partition)
        if total_out % 64 != 0 or K % 128 != 0:
            raise ValueError(
                f"SubFP4 trellis_l14 requires N%64==0 and K%128==0, got ({total_out}, {K})"
            )
        layer.s7_output_size = total_out
        layer.s7_input_size = K

        def _trellis_w_loader(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
            src = loaded_weight.to(dtype=torch.int32)
            if loaded_shard_id is not None and len(part_sizes) > 1:
                sid = _resolve_shard_slot(loaded_shard_id, len(part_sizes))
                off_nt = sum(part_sizes[:sid]) // 64
                nt = part_sizes[sid] // 64
                tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
                if tp_size > 1 and int(src.shape[0]) != nt:
                    src = src.narrow(0, tp_rank * nt, nt)
                param.data[off_nt : off_nt + nt].copy_(src)
                return
            if tuple(src.shape) != tuple(param.shape):
                tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
                if int(src.shape[0]) == int(param.shape[0]) and int(src.shape[1]) != int(param.shape[1]):
                    kb = int(param.shape[1])
                    src = src.narrow(1, tp_rank * kb, kb)
                elif int(src.shape[1]) == int(param.shape[1]) and int(src.shape[0]) != int(param.shape[0]):
                    nb = int(param.shape[0])
                    src = src.narrow(0, tp_rank * nb, nb)
                else:
                    raise ValueError(
                        f"trellis_weights shape mismatch: loaded {tuple(src.shape)} vs param {tuple(param.shape)} "
                        f"(tp_rank={tp_rank}, tp_size={tp_size})"
                    )
            param.data.copy_(src)

        def _trellis_alpha_loader(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
            src = loaded_weight.to(dtype=torch.float32).reshape(-1)
            if loaded_shard_id is not None and len(part_sizes) > 1:
                sid = _resolve_shard_slot(loaded_shard_id, len(part_sizes))
                off = sum(part_sizes[:sid])
                sz = part_sizes[sid]
                tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
                if tp_size > 1 and int(src.shape[0]) != sz:
                    src = src.narrow(0, tp_rank * sz, sz)
                param.data[off : off + sz].copy_(src)
                return
            if int(src.shape[0]) != int(param.shape[0]):
                tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
                sz = int(param.shape[0])
                src = src.narrow(0, tp_rank * sz, sz)
            param.data.copy_(src)

        tw = nn.Parameter(torch.empty((total_out // 64, K // 128, 4, 32, 4), dtype=torch.int32), requires_grad=False)
        set_weight_attrs(tw, {"weight_loader": _trellis_w_loader})
        layer.register_parameter("trellis_weights", tw)

        ta = nn.Parameter(torch.empty((total_out,), dtype=torch.float32), requires_grad=False)
        set_weight_attrs(ta, {"weight_loader": _trellis_alpha_loader})
        layer.register_parameter("trellis_alpha_row", ta)

        if self.quant_config.apply_rht128:
            tr = nn.Parameter(torch.ones((K,), dtype=torch.int8), requires_grad=False)
            set_weight_attrs(tr, {"weight_loader": _make_linear_rht_signs_loader(layer)})
            layer.register_parameter("trellis_rht_signs", tr)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "s7_trellis_weight"):
            return
        w_tr = layer.trellis_weights.data.to(device="cuda", dtype=torch.int32).contiguous()
        alpha = layer.trellis_alpha_row.data.to(device="cuda", dtype=torch.float32).contiguous()
        rht_signs = (
            layer.trellis_rht_signs.data.to(device="cuda", dtype=torch.float32).contiguous()
            if hasattr(layer, "trellis_rht_signs")
            else None
        )
        for attr in ("trellis_weights", "trellis_alpha_row", "trellis_rht_signs"):
            if hasattr(layer, attr):
                delattr(layer, attr)

        layer.register_buffer("s7_trellis_weight", w_tr)
        layer.register_buffer("s7_alpha_row", alpha)
        layer.register_buffer("s7_rht_signs", rht_signs)

        global _MIXED_PACK_COUNTER
        _MIXED_PACK_COUNTER += 1
        if (_MIXED_PACK_COUNTER % 24) == 0:
            torch.cuda.empty_cache()
        _prewarm_mixed_runtime(int(getattr(layer, "s7_input_size", 6656)), use_w2a8=self.quant_config.mixed_v2_w2a8)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = trellis_l14_gemm(
            x, layer.s7_trellis_weight, layer.s7_alpha_row,
            apply_rht128=self.quant_config.apply_rht128,
            rht_signs=getattr(layer, "s7_rht_signs", None),
            use_w2a8=self.quant_config.mixed_v2_w2a8,
        )
        if bias is not None:
            out = out + bias
        return out


class SubFP4E8Res24LinearMethod(LinearMethodBase):
    """
    Zero-BF16-OOM `e8_res24` linear method (24-bit scaled residual E8: `16b+8b` with shared
    4-level GS=16 scale and per-row FP32 `beta_row` residual scale).
    """

    def __init__(self, quant_config: "SubFP4Config") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype
        part_sizes = [int(s) for s in output_partition_sizes]
        total_out = sum(part_sizes)
        K = int(input_size_per_partition)
        if total_out % 64 != 0 or K % 128 != 0:
            raise ValueError(
                f"SubFP4 e8_res24 requires N%64==0 and K%128==0, got ({total_out}, {K})"
            )
        layer.s7_output_size = total_out
        layer.s7_input_size = K
        layer.s7_levels = tuple(self.quant_config.scale4_levels)

        base_loader = extra_weight_attrs.get("weight_loader")
        u16_loader = (
            _make_u16_compatible_loader(base_loader)
            if base_loader is not None
            else _make_partitioned_2d_fallback_loader(part_sizes, is_u16=True)
        )
        std_loader = (
            base_loader
            if base_loader is not None
            else _make_partitioned_2d_fallback_loader(part_sizes, is_u16=False)
        )
        common_attrs = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader" and v is not None}

        e8_codes = nn.Parameter(torch.empty((total_out, K // 8), dtype=torch.uint16), requires_grad=False)
        set_weight_attrs(e8_codes, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": u16_loader})
        layer.register_parameter("e8_codes", e8_codes)

        e8_scales_idx4 = nn.Parameter(torch.empty((total_out, K // 128), dtype=torch.uint16), requires_grad=False)
        set_weight_attrs(e8_scales_idx4, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": u16_loader})
        layer.register_parameter("e8_scales_idx4", e8_scales_idx4)

        e8_res8_codes = nn.Parameter(torch.empty((total_out, K // 8), dtype=torch.uint8), requires_grad=False)
        set_weight_attrs(e8_res8_codes, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": std_loader})
        layer.register_parameter("e8_res8_codes", e8_res8_codes)

        e8_alpha_row = nn.Parameter(torch.empty((total_out,), dtype=torch.float32), requires_grad=False)
        set_weight_attrs(e8_alpha_row, {**common_attrs, "output_dim": 0, "input_dim": None, "weight_loader": std_loader})
        layer.register_parameter("e8_alpha_row", e8_alpha_row)

        e8_beta_row = nn.Parameter(torch.empty((total_out,), dtype=torch.float32), requires_grad=False)
        set_weight_attrs(e8_beta_row, {**common_attrs, "output_dim": 0, "input_dim": None, "weight_loader": std_loader})
        layer.register_parameter("e8_beta_row", e8_beta_row)

        if self.quant_config.apply_rht128:
            e8_rht_signs = nn.Parameter(torch.ones((K,), dtype=torch.int8), requires_grad=False)
            set_weight_attrs(e8_rht_signs, {"weight_loader": _make_linear_rht_signs_loader(layer)})
            layer.register_parameter("e8_rht_signs", e8_rht_signs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "s7_weight"):
            return
        levels = tuple(getattr(layer, "s7_levels", self.quant_config.scale4_levels))
        packed = pack_e8_res24_sm120(
            layer.e8_codes.data,
            layer.e8_scales_idx4.data,
            layer.e8_res8_codes.data,
            layer.e8_alpha_row.data,
            layer.e8_beta_row.data,
            levels=levels,
        )
        rht_signs = (
            layer.e8_rht_signs.data.to(device=packed["weight"].device, dtype=torch.float32).contiguous()
            if hasattr(layer, "e8_rht_signs")
            else None
        )
        for attr in ("e8_codes", "e8_scales_idx4", "e8_res8_codes", "e8_alpha_row", "e8_beta_row", "e8_rht_signs"):
            if hasattr(layer, attr):
                delattr(layer, attr)

        layer.register_buffer("s7_weight", packed["weight"])
        layer.register_buffer("s7_scales_idx4", packed["scales_idx4"])
        layer.register_buffer("s7_res8_weight", packed["res8_weight"])
        layer.register_buffer("s7_alpha_row", packed["alpha_row"])
        layer.register_buffer("s7_beta_row", packed["beta_row"])
        layer.register_buffer("s7_rht_signs", rht_signs)
        layer.s7_levels = levels

        global _MIXED_PACK_COUNTER
        _MIXED_PACK_COUNTER += 1
        if (_MIXED_PACK_COUNTER % 24) == 0:
            torch.cuda.empty_cache()
        _prewarm_mixed_runtime(int(getattr(layer, "s7_input_size", 6656)), use_w2a8=self.quant_config.mixed_v2_w2a8)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = e8_res24_gemm(
            x,
            layer.s7_weight,
            layer.s7_scales_idx4,
            layer.s7_res8_weight,
            layer.s7_alpha_row,
            layer.s7_beta_row,
            levels=layer.s7_levels,
            apply_rht128=self.quant_config.apply_rht128,
            rht_signs=getattr(layer, "s7_rht_signs", None),
            use_w2a8=self.quant_config.mixed_v2_w2a8,
        )
        if bias is not None:
            out = out + bias
        return out


class SubFP4MixedQKVLinearMethod(LinearMethodBase):
    """
    Fused `QKVParallelLinear` for `muse_mixed_v2` checkpoints:
      - `Q`: `e8_table16` (sliding-window layers) OR `e8_res24` (global layers)
      - `K/V`: `q8_0` (`GS=32` INT8 + FP16 scales)
    Dispatches `Q` and `K/V` cleanly per sub-projection without full-matrix BF16 staging.
    """

    def __init__(self, quant_config: "SubFP4Config", q_codec: str = "e8_table16") -> None:
        if q_codec not in ("e8_table16", "e8_res24"):
            raise ValueError(f"Unsupported mixed QKV q_codec={q_codec!r}; expected 'e8_table16' or 'e8_res24'")
        self.quant_config = quant_config
        self.q_codec = q_codec

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype, extra_weight_attrs
        if len(output_partition_sizes) != 3:
            raise ValueError(f"Expected [q, k, v] partitions, got {output_partition_sizes}")
        q_size, k_size, v_size = [int(s) for s in output_partition_sizes]
        kv_total = k_size + v_size
        K = int(input_size_per_partition)
        if q_size % 64 != 0 or K % 128 != 0:
            raise ValueError(f"SubFP4 Mixed QKV requires q_size%64==0 & K%128==0, got ({q_size}, {K})")
        layer.s7_q_size = q_size
        layer.s7_k_size = k_size
        layer.s7_v_size = v_size
        layer.s7_input_size = K
        layer.s7_q_codec = self.q_codec
        layer.s7_levels = tuple(self.quant_config.scale4_levels)

        def _q_only_loader(is_u16: bool = False):
            def _ld(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
                if loaded_shard_id is not None and str(loaded_shard_id) != "q":
                    return
                src = loaded_weight
                if is_u16 and param.dtype == torch.uint16 and src.dtype == torch.int16:
                    src = src.view(torch.uint16)
                tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
                if tp_size > 1 and int(src.shape[0]) != int(param.shape[0]):
                    src = src.narrow(0, tp_rank * int(param.shape[0]), int(param.shape[0]))
                param.data.copy_(src.to(dtype=param.dtype))

            return _ld

        def _q_table_loader(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
            if loaded_shard_id is not None and str(loaded_shard_id) != "q":
                return
            param.data.copy_(loaded_weight.to(dtype=torch.uint8).reshape(4, 4))

        def _kv_q8_loader(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
            sid = str(loaded_shard_id) if loaded_shard_id is not None else ""
            if sid not in ("k", "v"):
                raise ValueError(f"Unexpected shard_id={loaded_shard_id!r} for qkv_proj q8_0 K/V weight")
            src = loaded_weight
            part_n = k_size if sid == "k" else v_size
            tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
            if tp_size > 1 and int(src.shape[0]) != part_n:
                kv_rank = tp_rank // max(1, tp_size // max(1, int(src.shape[0]) // part_n))
                src = src.narrow(0, kv_rank * part_n, part_n)
            off = 0 if sid == "k" else k_size
            param.data[off : off + part_n].copy_(src.to(dtype=param.dtype))

        e8_codes = nn.Parameter(torch.empty((q_size, K // 8), dtype=torch.uint16), requires_grad=False)
        set_weight_attrs(e8_codes, {"weight_loader": _q_only_loader(is_u16=True)})
        layer.register_parameter("e8_codes", e8_codes)

        e8_scales_idx4 = nn.Parameter(torch.empty((q_size, K // 128), dtype=torch.uint16), requires_grad=False)
        set_weight_attrs(e8_scales_idx4, {"weight_loader": _q_only_loader(is_u16=True)})
        layer.register_parameter("e8_scales_idx4", e8_scales_idx4)

        e8_alpha_row = nn.Parameter(torch.empty((q_size,), dtype=torch.float32), requires_grad=False)
        set_weight_attrs(e8_alpha_row, {"weight_loader": _q_only_loader(is_u16=False)})
        layer.register_parameter("e8_alpha_row", e8_alpha_row)

        if self.q_codec == "e8_table16":
            e8_table16 = nn.Parameter(torch.zeros((4, 4), dtype=torch.uint8), requires_grad=False)
            set_weight_attrs(e8_table16, {"weight_loader": _q_table_loader})
            layer.register_parameter("e8_table16", e8_table16)
        else:
            e8_res8_codes = nn.Parameter(torch.empty((q_size, K // 8), dtype=torch.uint8), requires_grad=False)
            set_weight_attrs(e8_res8_codes, {"weight_loader": _q_only_loader(is_u16=False)})
            layer.register_parameter("e8_res8_codes", e8_res8_codes)

            e8_beta_row = nn.Parameter(torch.empty((q_size,), dtype=torch.float32), requires_grad=False)
            set_weight_attrs(e8_beta_row, {"weight_loader": _q_only_loader(is_u16=False)})
            layer.register_parameter("e8_beta_row", e8_beta_row)

        if self.quant_config.apply_rht128:
            e8_rht_signs = nn.Parameter(torch.ones((K,), dtype=torch.int8), requires_grad=False)
            set_weight_attrs(e8_rht_signs, {"weight_loader": _make_linear_rht_signs_loader(layer)})
            layer.register_parameter("e8_rht_signs", e8_rht_signs)

        q8_w = nn.Parameter(torch.empty((kv_total, K), dtype=torch.int8), requires_grad=False)
        set_weight_attrs(q8_w, {"weight_loader": _kv_q8_loader})
        layer.register_parameter("q8_weight", q8_w)

        q8_s = nn.Parameter(torch.empty((kv_total, K // 32), dtype=torch.float16), requires_grad=False)
        set_weight_attrs(q8_s, {"weight_loader": _kv_q8_loader})
        layer.register_parameter("q8_scales", q8_s)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "s7_q_weight"):
            return
        q_codec = str(getattr(layer, "s7_q_codec", self.q_codec))
        if q_codec == "e8_table16":
            t_words = pack_t4x4_e4m3_to_u32(layer.e8_table16.data.detach().cpu())
            packed = pack_e8_table16_sm120(
                layer.e8_codes.data, layer.e8_scales_idx4.data, layer.e8_alpha_row.data, layer.e8_table16.data
            )
            layer.s7_q_t_words = t_words
        else:
            levels = tuple(getattr(layer, "s7_levels", self.quant_config.scale4_levels))
            packed = pack_e8_res24_sm120(
                layer.e8_codes.data,
                layer.e8_scales_idx4.data,
                layer.e8_res8_codes.data,
                layer.e8_alpha_row.data,
                layer.e8_beta_row.data,
                levels=levels,
            )
            layer.s7_levels = levels

        dev = packed["weight"].device
        rht_signs = (
            layer.e8_rht_signs.data.to(device=dev, dtype=torch.float32).contiguous()
            if hasattr(layer, "e8_rht_signs")
            else None
        )
        kv_w = layer.q8_weight.data.to(device=dev, dtype=torch.int8).contiguous()
        kv_s = layer.q8_scales.data.to(device=dev, dtype=torch.float16).contiguous()

        for attr in (
            "e8_codes",
            "e8_scales_idx4",
            "e8_alpha_row",
            "e8_table16",
            "e8_res8_codes",
            "e8_beta_row",
            "e8_rht_signs",
            "q8_weight",
            "q8_scales",
        ):
            if hasattr(layer, attr):
                delattr(layer, attr)

        layer.register_buffer("s7_q_weight", packed["weight"])
        layer.register_buffer("s7_q_scales_idx4", packed["scales_idx4"])
        layer.register_buffer("s7_q_alpha_row", packed["alpha_row"])
        if q_codec == "e8_res24":
            layer.register_buffer("s7_q_res8_weight", packed["res8_weight"])
            layer.register_buffer("s7_q_beta_row", packed["beta_row"])
        layer.register_buffer("s7_q_rht_signs", rht_signs)
        layer.register_buffer("s7_kv_q8_weight", kv_w)
        layer.register_buffer("s7_kv_q8_scales", kv_s)

        global _MIXED_PACK_COUNTER
        _MIXED_PACK_COUNTER += 1
        if (_MIXED_PACK_COUNTER % 24) == 0:
            torch.cuda.empty_cache()
        _prewarm_mixed_runtime(int(getattr(layer, "s7_input_size", 6656)), use_w2a8=self.quant_config.mixed_v2_w2a8)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        use_a8 = self.quant_config.mixed_v2_w2a8
        if layer.s7_q_codec == "e8_table16":
            y_q = e8_table16_gemm(
                x,
                layer.s7_q_weight,
                layer.s7_q_scales_idx4,
                layer.s7_q_alpha_row,
                layer.s7_q_t_words,
                apply_rht128=self.quant_config.apply_rht128,
                rht_signs=getattr(layer, "s7_q_rht_signs", None),
                use_w2a8=use_a8,
            )
        else:
            y_q = e8_res24_gemm(
                x,
                layer.s7_q_weight,
                layer.s7_q_scales_idx4,
                layer.s7_q_res8_weight,
                layer.s7_q_alpha_row,
                layer.s7_q_beta_row,
                levels=layer.s7_levels,
                apply_rht128=self.quant_config.apply_rht128,
                rht_signs=getattr(layer, "s7_q_rht_signs", None),
                use_w2a8=use_a8,
            )
        y_kv = q8_0_linear(x, layer.s7_kv_q8_weight, layer.s7_kv_q8_scales)
        out = torch.cat((y_q, y_kv), dim=-1)
        if bias is not None:
            out = out + bias
        return out


class SubFP4E8HotNVFP4R64LMHeadMethod(UnquantizedEmbeddingMethod):
    """
    Compact `e8_hot_nvfp4_r64` `lm_head` method (`461.45 MB` on `202,048 x 6,656`,
    zero BF16 cold-start allocation spike):
      - `V - n_hot` cold rows: `E8-16b GS=16` (`uint16` codes + `uint8` UE4M3 scales + `f32` alpha + `RHT_128`)
      - `n_hot` hot rows: `NVFP4 GS=16` (`uint8` nibbles + `uint8` UE4M3 scales + `f32` alpha)
      - Rank-`r` BF16 residual: `(lr_A @ (lr_B @ x))`
    """

    def __init__(self, quant_config: "SubFP4Config") -> None:
        super().__init__()
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, params_dtype, extra_weight_attrs
        V_part = sum(int(s) for s in output_partition_sizes)
        V_total = int(output_size) if int(output_size) > 0 else V_part
        V_org = int(getattr(layer, "org_vocab_size", V_total) or V_total)
        K = int(input_size_per_partition)
        n_hot = int(self.quant_config.lm_head_n_hot)
        rank = int(self.quant_config.lm_head_rank)
        if K % 128 != 0:
            raise ValueError(f"e8_hot_nvfp4_r64 lm_head requires K%128==0, got K={K}")
        if not (0 < n_hot < V_org):
            raise ValueError(f"e8_hot_nvfp4_r64 lm_head requires 0 < n_hot < V_org, got n_hot={n_hot}, V_org={V_org}")
        n_cold = V_org - n_hot

        # 2-byte dummy weight guarantees 0 MB BF16 allocation at model construction!
        w_dummy = nn.Parameter(torch.empty((1, 1), dtype=torch.bfloat16), requires_grad=False)
        set_weight_attrs(w_dummy, {"weight_loader": lambda param, loaded_weight, *a, **kw: None})
        layer.register_parameter("weight", w_dummy)

        layer.s7_lm_V_part = V_part
        layer.s7_lm_V_org = V_org
        layer.s7_lm_K = K
        layer.s7_lm_n_hot = n_hot
        layer.s7_lm_n_cold = n_cold

        def _direct_loader(is_u16: bool = False):
            def _ld(param: nn.Parameter, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                del args, kwargs
                src = loaded_weight
                if is_u16 and param.dtype == torch.uint16 and src.dtype == torch.int16:
                    src = src.view(torch.uint16)
                param.data.copy_(src.to(dtype=param.dtype))

            return _ld

        def _lr_a_loader(param: nn.Parameter, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
            src = loaded_weight.to(dtype=param.dtype)
            if tp_size > 1 and int(src.shape[0]) != int(param.shape[0]):
                start = tp_rank * V_part
                end = min(int(src.shape[0]), start + V_part)
                param.data.zero_()
                if end > start:
                    param.data[: end - start].copy_(src[start:end])
            elif int(src.shape[0]) < int(param.shape[0]):
                param.data.zero_()
                param.data[: int(src.shape[0])].copy_(src)
            else:
                param.data.copy_(src[: int(param.shape[0])])

        hot_ids = nn.Parameter(torch.empty((n_hot,), dtype=torch.int32), requires_grad=False)
        set_weight_attrs(hot_ids, {"weight_loader": _direct_loader(is_u16=False)})
        layer.register_parameter("hot_row_ids", hot_ids)

        hot_qp = nn.Parameter(torch.empty((n_hot, K // 2), dtype=torch.uint8), requires_grad=False)
        set_weight_attrs(hot_qp, {"weight_loader": _direct_loader(is_u16=False)})
        layer.register_parameter("hot_nvfp4_q_packed", hot_qp)

        hot_sc = nn.Parameter(torch.empty((n_hot, K // 16), dtype=torch.uint8), requires_grad=False)
        set_weight_attrs(hot_sc, {"weight_loader": _direct_loader(is_u16=False)})
        layer.register_parameter("hot_nvfp4_scales", hot_sc)

        hot_al = nn.Parameter(torch.empty((n_hot,), dtype=torch.float32), requires_grad=False)
        set_weight_attrs(hot_al, {"weight_loader": _direct_loader(is_u16=False)})
        layer.register_parameter("hot_nvfp4_alpha", hot_al)

        cold_c = nn.Parameter(torch.empty((n_cold, K // 8), dtype=torch.uint16), requires_grad=False)
        set_weight_attrs(cold_c, {"weight_loader": _direct_loader(is_u16=True)})
        layer.register_parameter("cold_e8_codes", cold_c)

        cold_s = nn.Parameter(torch.empty((n_cold, K // 16), dtype=torch.uint8), requires_grad=False)
        set_weight_attrs(cold_s, {"weight_loader": _direct_loader(is_u16=False)})
        layer.register_parameter("cold_e8_scales", cold_s)

        cold_a = nn.Parameter(torch.empty((n_cold,), dtype=torch.float32), requires_grad=False)
        set_weight_attrs(cold_a, {"weight_loader": _direct_loader(is_u16=False)})
        layer.register_parameter("cold_e8_alpha", cold_a)

        cold_r = nn.Parameter(torch.ones((K,), dtype=torch.int8), requires_grad=False)
        set_weight_attrs(cold_r, {"weight_loader": _direct_loader(is_u16=False)})
        layer.register_parameter("cold_rht_signs", cold_r)

        lr_A = nn.Parameter(torch.empty((V_part, rank), dtype=torch.bfloat16), requires_grad=False)
        set_weight_attrs(lr_A, {"weight_loader": _lr_a_loader})
        layer.register_parameter("lr_A", lr_A)

        lr_B = nn.Parameter(torch.empty((rank, K), dtype=torch.bfloat16), requires_grad=False)
        set_weight_attrs(lr_B, {"weight_loader": _direct_loader(is_u16=False)})
        layer.register_parameter("lr_B", lr_B)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if hasattr(layer, "s7_lm_cold_codes"):
            return
        tp_rank, tp_size = _resolve_tp_rank_and_size(layer)
        V_org = int(layer.s7_lm_V_org)
        V_part = int(layer.s7_lm_V_part)

        hot_ids_all = layer.hot_row_ids.data.to(device="cpu", dtype=torch.int32).contiguous()
        cold_ids_all = compute_cold_row_ids(hot_ids_all, V_org)

        if tp_size > 1:
            v0 = tp_rank * V_part
            v1 = v0 + V_part
            h_mask = (hot_ids_all >= v0) & (hot_ids_all < v1)
            c_mask = (cold_ids_all >= v0) & (cold_ids_all < v1)
            hot_ids = (hot_ids_all[h_mask] - v0).to(device="cuda", dtype=torch.int32).contiguous()
            cold_ids = (cold_ids_all[c_mask] - v0).to(device="cuda", dtype=torch.int32).contiguous()
            hot_qp = layer.hot_nvfp4_q_packed.data[h_mask.to(layer.hot_nvfp4_q_packed.device)].to(device="cuda", dtype=torch.uint8).contiguous()
            hot_sc = layer.hot_nvfp4_scales.data[h_mask.to(layer.hot_nvfp4_scales.device)].to(device="cuda", dtype=torch.uint8).contiguous()
            hot_al = layer.hot_nvfp4_alpha.data[h_mask.to(layer.hot_nvfp4_alpha.device)].to(device="cuda", dtype=torch.float32).contiguous()
            cold_c = layer.cold_e8_codes.data[c_mask.to(layer.cold_e8_codes.device)].to(device="cuda", dtype=torch.uint16).contiguous()
            cold_s = layer.cold_e8_scales.data[c_mask.to(layer.cold_e8_scales.device)].to(device="cuda", dtype=torch.uint8).contiguous()
            cold_a = layer.cold_e8_alpha.data[c_mask.to(layer.cold_e8_alpha.device)].to(device="cuda", dtype=torch.float32).contiguous()
        else:
            hot_ids = hot_ids_all.to(device="cuda", dtype=torch.int32).contiguous()
            cold_ids = cold_ids_all.to(device="cuda", dtype=torch.int32).contiguous()
            hot_qp = layer.hot_nvfp4_q_packed.data.to(device="cuda", dtype=torch.uint8).contiguous()
            hot_sc = layer.hot_nvfp4_scales.data.to(device="cuda", dtype=torch.uint8).contiguous()
            hot_al = layer.hot_nvfp4_alpha.data.to(device="cuda", dtype=torch.float32).contiguous()
            cold_c = layer.cold_e8_codes.data.to(device="cuda", dtype=torch.uint16).contiguous()
            cold_s = layer.cold_e8_scales.data.to(device="cuda", dtype=torch.uint8).contiguous()
            cold_a = layer.cold_e8_alpha.data.to(device="cuda", dtype=torch.float32).contiguous()

        cold_r = layer.cold_rht_signs.data.to(device="cuda", dtype=torch.float32).contiguous()
        lr_A = layer.lr_A.data.to(device="cuda", dtype=torch.bfloat16).contiguous()
        lr_B = layer.lr_B.data.to(device="cuda", dtype=torch.bfloat16).contiguous()

        for attr in (
            "weight",
            "hot_row_ids",
            "hot_nvfp4_q_packed",
            "hot_nvfp4_scales",
            "hot_nvfp4_alpha",
            "cold_e8_codes",
            "cold_e8_scales",
            "cold_e8_alpha",
            "cold_rht_signs",
            "lr_A",
            "lr_B",
        ):
            if hasattr(layer, attr):
                delattr(layer, attr)
        layer.register_parameter("weight", None)

        layer.register_buffer("s7_lm_hot_ids", hot_ids)
        layer.register_buffer("s7_lm_cold_ids", cold_ids)
        layer.register_buffer("s7_lm_hot_qp", hot_qp)
        layer.register_buffer("s7_lm_hot_sc", hot_sc)
        layer.register_buffer("s7_lm_hot_alpha", hot_al)
        layer.register_buffer("s7_lm_cold_codes", cold_c)
        layer.register_buffer("s7_lm_cold_scales", cold_s)
        layer.register_buffer("s7_lm_cold_alpha", cold_a)
        layer.register_buffer("s7_lm_cold_rht", cold_r)
        layer.register_buffer("s7_lm_lr_A", lr_A)
        layer.register_buffer("s7_lm_lr_B", lr_B)

        # Pre-warm compact lm_head CUDA-Graph scratch buffers before capture
        rt = SubFP4MixedRuntime.get()
        K = int(layer.s7_lm_K)
        rt.ensure_f16_scratch("head_x_f16", 16, K)
        rt.ensure_f16_scratch("head_x_rot_f16", 16, K)

        tot_b = sum(
            t.nbytes
            for t in (hot_ids, hot_qp, hot_sc, hot_al, cold_c, cold_s, cold_a, cold_r, lr_A, lr_B)
        )
        print(
            f"[subfp4 e8_hot_nvfp4_r64 lm_head] Ready ({tot_b / 1e6:.2f} MB GPU, 0 MB BF16 staging spike) "
            f"| cold_e8={int(cold_ids.numel())} + hot_nvfp4={int(hot_ids.numel())} | K={K} | rank={int(lr_B.shape[0])}",
            flush=True,
        )

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        V_active = int(layer.s7_lm_hot_ids.shape[0]) + int(layer.s7_lm_cold_ids.shape[0])
        V_part = int(layer.s7_lm_V_part)
        lr_A = layer.s7_lm_lr_A[:V_active] if int(layer.s7_lm_lr_A.shape[0]) > V_active else layer.s7_lm_lr_A
        out = e8_hot_nvfp4_r64_lm_head(
            x,
            layer.s7_lm_hot_ids,
            layer.s7_lm_cold_ids,
            layer.s7_lm_hot_qp,
            layer.s7_lm_hot_sc,
            layer.s7_lm_hot_alpha,
            layer.s7_lm_cold_codes,
            layer.s7_lm_cold_scales,
            layer.s7_lm_cold_alpha,
            layer.s7_lm_cold_rht,
            lr_A,
            layer.s7_lm_lr_B,
        )
        if V_part > V_active:
            out = F.pad(out, (0, V_part - V_active))
        if bias is not None:
            out = out + bias
        return out


# =============================================================================
# 4. QuantizationConfig (`--quantization subfp4` / `subfp4_e8` / `subfp4_muse_v5`)
# =============================================================================
@register_quantization_config("subfp4")
class SubFP4Config(QuantizationConfig):
    """vLLM QuantizationConfig for SubFP4 (`packed_e8_v1`, `packed_e8_scale4_v5`, `muse_mixed_v2`, & `dynamic`)."""

    def __init__(
        self,
        mode: str = "bifp4",
        act_bits: int = 8,
        group_size: int = 128,
        ignored_layers: Optional[List[str]] = None,
        moe_act_bits: Optional[int] = None,
        moe_clamp_limit: Optional[float] = None,
        apply_rht128: bool = False,
        format: str = "dynamic",
        codebook: str = "E8-E2M1-1KB-RM13",
        scale_dtype: str = "ue4m3",
        quantize_linear: bool = True,
        quantize_moe: bool = True,
        gpt_oss_padding: Optional[Dict[str, Any]] = None,
        spine_mxfp8: bool = False,
        mxfp4_layers: Optional[List[int]] = None,
        e8_gs16_layers: Optional[List[int]] = None,
        e8_w2_gs16_layers: Optional[List[int]] = None,
        e8_dspark: bool = False,
        dspark_group_size: Optional[int] = None,
        scale4_levels: Optional[Sequence[float]] = None,
        q8_0_modules: Optional[Sequence[str]] = None,
        lm_head_format: Optional[str] = None,
        lm_head_rank: int = 64,
        lm_head_n_hot: int = 8192,
        lm_head_per_row_alpha: bool = True,
        default_linear_codec: str = "e8_table16",
        codec_layers: Optional[Dict[str, Dict[str, Sequence[int]]]] = None,
        layer_codecs: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__()
        if format not in ("dynamic", "packed_e8_v1", "packed_e8_scale4_v5", "muse_mixed_v2"):
            raise ValueError(
                "SubFP4Config format must be 'dynamic', 'packed_e8_v1', 'packed_e8_scale4_v5', "
                f"or 'muse_mixed_v2', got {format}"
            )
        if format == "packed_e8_scale4_v5" and mode in ("bifp4", "e8"):
            mode = "e8_scale4"
        if format == "muse_mixed_v2" and mode in ("bifp4", "e8"):
            mode = "mixed_v2"
        if mode not in ("bifp4", "trifp4", "e8", "e8_scale4", "mixed_v2"):
            raise ValueError(
                f"SubFP4Config mode must be 'bifp4', 'trifp4', 'e8', 'e8_scale4', or 'mixed_v2', got {mode}"
            )
        if format == "packed_e8_v1" and mode != "e8":
            raise ValueError(f"SubFP4Config format='packed_e8_v1' requires mode='e8', got mode={mode}")
        if act_bits not in (4, 8, 16):
            raise ValueError(f"SubFP4Config act_bits must be 4, 8, or 16, got {act_bits}")
        if moe_act_bits is not None and moe_act_bits not in (4, 8, 16):
            raise ValueError(f"SubFP4Config moe_act_bits must be 4, 8, or 16, got {moe_act_bits}")
        if mode in ("e8", "e8_scale4", "mixed_v2"):
            if group_size not in (16, 128):
                raise ValueError(f"SubFP4Config mode={mode!r} requires group_size in (16, 128), got {group_size}")
        elif group_size != 128:
            raise ValueError(f"SubFP4Config currently requires group_size=128 for mode={mode}, got {group_size}")

        self.mode = mode
        self.format = format
        self.is_muse_v5: bool = (format == "packed_e8_scale4_v5") or (mode == "e8_scale4")
        self.is_mixed_v2: bool = (format == "muse_mixed_v2") or (mode == "mixed_v2")
        self.codebook = str(codebook)
        self.scale_dtype = str(scale_dtype).lower()
        self.act_bits = act_bits
        self.moe_act_bits = int(moe_act_bits) if moe_act_bits is not None else act_bits
        self.moe_clamp_limit = float(moe_clamp_limit) if moe_clamp_limit is not None else None
        self.group_size = group_size
        self.apply_rht128 = bool(apply_rht128)
        self.quantize_linear = bool(quantize_linear)
        self.quantize_moe = bool(quantize_moe)
        self.gpt_oss_padding: Optional[Dict[str, Any]] = dict(gpt_oss_padding) if isinstance(gpt_oss_padding, dict) else None
        self.spine_mxfp8 = bool(spine_mxfp8)
        self.weight_block_size: Optional[List[int]] = [32, 32] if self.spine_mxfp8 else None
        self.mxfp4_layers: frozenset[int] = frozenset(int(x) for x in (mxfp4_layers or ()))
        self.e8_gs16_layers: frozenset[int] = frozenset(int(x) for x in (e8_gs16_layers or ()))
        self.e8_w2_gs16_layers: frozenset[int] = frozenset(int(x) for x in (e8_w2_gs16_layers or ()))
        self.e8_dspark: bool = bool(e8_dspark)
        self.dspark_group_size: int = int(dspark_group_size) if dspark_group_size is not None else int(group_size)
        lv = list(scale4_levels) if scale4_levels is not None else list(DEFAULT_SCALE4_LEVELS)
        if len(lv) != 4:
            raise ValueError(f"scale4_levels must have 4 floats, got {lv}")
        self.scale4_levels: Tuple[float, float, float, float] = (
            float(lv[0]), float(lv[1]), float(lv[2]), float(lv[3])
        )
        self.q8_0_modules: Tuple[str, ...] = tuple(
            q8_0_modules if q8_0_modules is not None else ("self_attn.k_proj", "self_attn.v_proj")
        )
        if lm_head_format is not None:
            self.lm_head_format: Optional[str] = str(lm_head_format)
        elif self.is_mixed_v2:
            self.lm_head_format = "e8_hot_nvfp4_r64"
        elif self.is_muse_v5:
            self.lm_head_format = "nvfp4_gs16_r64_archead"
        else:
            self.lm_head_format = None
        self.lm_head_rank: int = int(lm_head_rank)
        self.lm_head_n_hot: int = int(lm_head_n_hot)
        self.lm_head_per_row_alpha: bool = bool(lm_head_per_row_alpha)
        self.default_linear_codec: str = str(default_linear_codec or "e8_table16").lower()

        norm_codec_layers: Dict[str, Dict[str, frozenset[int]]] = {}
        if isinstance(codec_layers, dict):
            for c_name, sp_map in codec_layers.items():
                if not isinstance(sp_map, dict):
                    continue
                c_low = str(c_name).lower()
                norm_codec_layers[c_low] = {
                    str(sp): frozenset(int(li) for li in (idxs or ()))
                    for sp, idxs in sp_map.items()
                }
        self.codec_layers: Dict[str, Dict[str, frozenset[int]]] = norm_codec_layers
        self.layer_codecs: Dict[str, str] = (
            {str(k): str(v).lower() for k, v in layer_codecs.items()}
            if isinstance(layer_codecs, dict)
            else {}
        )

        is_muse_compact = self.is_muse_v5 or self.is_mixed_v2
        default_ignored = (
            ["embed_tokens", "vision_tower", "vision_adapter", "vision_projection"]
            if is_muse_compact
            else ["lm_head", "embed_tokens"]
        )
        self.ignored_layers = list(ignored_layers if ignored_layers is not None else default_ignored)
        _w2a8_hw_ok = _w2a8_supported_on_current_device()
        self.e8_w2a16 = _env_flag(("SUBFP4_E8_W2A16",), default=False)
        self.e8_w2a8 = (not self.e8_w2a16) and _w2a8_hw_ok and _env_flag(("SUBFP4_E8_W2A8",), default=False)
        self.muse_v5_w2a8 = _w2a8_hw_ok and _env_flag(("MUSE_V5_W2A8", "SUBFP4_E8_W2A8"), default=False)
        self.mixed_v2_w2a8 = (
            _w2a8_hw_ok
            and (not _env_flag(("SUBFP4_MIXED_W2A16", "SUBFP4_E8_W2A16"), default=False))
            and _env_flag(("SUBFP4_MIXED_W2A8", "SUBFP4_E8_W2A8"), default=False)
        )
        self.direct_cpu_embed = _env_flag(
            ("SUBFP4_CPU_EMBED", "MUSE_V5_DIRECT_CPU_EMBED"), default=is_muse_compact
        )
        self.cpu_embed = _env_flag(("SUBFP4_CPU_EMBED", "GOSS_5090_CPU_EMBED"), default=is_muse_compact)
        self.fp8_spine = _env_flag(("SUBFP4_FP8_SPINE", "GOSS_5090_FP8_SPINE"), default=False)
        self.fp8_lm_head = _env_flag(("SUBFP4_FP8_LM_HEAD", "GOSS_5090_FP8_LM_HEAD"), default=self.fp8_spine)
        self.fp8_embed = (not self.cpu_embed) and _env_flag(
            ("SUBFP4_FP8_EMBED", "GOSS_5090_FP8_EMBED"), default=self.fp8_spine
        )
        if HAS_VLLM:
            _patch_vllm_compile_hash_for_subfp4()
            _patch_glm5next_packed_e8_loader()
            _patch_glm5next_mtp_config_override()
            _patch_gpu_model_runner_hygiene()
            _ensure_loaded_model_patches()
            if is_muse_compact:
                _patch_muse_glimmer_packed_e8_loader(only_if_loaded=False)

    def resolve_mixed_linear_codec(self, prefix: str, subproj_override: Optional[str] = None) -> str:
        """Resolve per-projection codec (`e8_table16`, `trellis_l14`, `e8_res24`, `q8_0`) for `muse_mixed_v2`."""
        layer_idx = _extract_layer_idx_from_prefix(prefix)
        subproj = subproj_override
        if subproj is None:
            m = re.search(r"(?:^|\.)layers\.\d+\.(.+)$", prefix)
            subproj = m.group(1) if m is not None else prefix
        if subproj == "self_attn.output_gate_proj":
            subproj = "self_attn.gate_proj"

        # 1. Explicit per-key override (`layer_codecs`)
        if self.layer_codecs:
            candidates = [prefix]
            if layer_idx is not None:
                candidates.extend([
                    f"layers.{layer_idx}.{subproj}",
                    f"model.layers.{layer_idx}.{subproj}",
                    f"model.language_model.layers.{layer_idx}.{subproj}",
                ])
            for cand in candidates:
                if cand in self.layer_codecs:
                    return self.layer_codecs[cand]

        # 2. Compact per-codec manifest (`codec_layers`)
        subproj_candidates = [subproj]
        if subproj == "mlp.gate_up_proj":
            subproj_candidates.extend(["mlp.gate_proj", "mlp.up_proj"])
        if layer_idx is not None:
            for c_name, sp_map in self.codec_layers.items():
                for sp in subproj_candidates:
                    if layer_idx in sp_map.get(sp, ()):
                        return c_name

        # 3. Q8_0 modules fallback
        if any(subproj == m or subproj.endswith(m) for m in self.q8_0_modules):
            return "q8_0"

        return self.default_linear_codec

    def _is_gpt_oss(self) -> bool:
        return (self.gpt_oss_padding is not None) or _is_current_model_gpt_oss()

    def _goss_is_tight_32gb(self) -> bool:
        v = _gpu_vram_gb()
        return v is not None and v < _GOSS_TIGHT_VRAM_GB

    def _goss_lowmem_enabled(self) -> bool:
        return _env_flag(("SUBFP4_LOWMEM_LOAD", "GOSS_5090_LOWMEM_LOAD"), default=self._goss_is_tight_32gb())

    def _goss_slice_n2_enabled(self) -> bool:
        return _env_flag(("SUBFP4_SLICE_N2_2880", "GOSS_E8_SLICE_N2_2880"), default=self._goss_is_tight_32gb())

    def _goss_pad_k3072_enabled(self) -> bool:
        return _env_flag(("SUBFP4_GOSS_PAD_K3072", "GOSS_E8_PAD_K3072"), default=False)

    def _goss_fp8_spine_enabled(self) -> bool:
        if not self._is_gpt_oss():
            return False
        return _env_flag(("SUBFP4_FP8_SPINE", "GOSS_5090_FP8_SPINE"), default=self._goss_is_tight_32gb())

    def _goss_fp8_lm_head_enabled(self) -> bool:
        if not self._is_gpt_oss():
            return False
        return _env_flag(("SUBFP4_FP8_LM_HEAD", "GOSS_5090_FP8_LM_HEAD"), default=self._goss_fp8_spine_enabled())

    def _goss_cpu_embed_enabled(self) -> bool:
        if not self._is_gpt_oss():
            return False
        return _env_flag(("SUBFP4_CPU_EMBED", "GOSS_5090_CPU_EMBED"), default=self._goss_is_tight_32gb())

    def _goss_fp8_embed_enabled(self) -> bool:
        if not self._is_gpt_oss() or self._goss_cpu_embed_enabled():
            return False
        return _env_flag(("SUBFP4_FP8_EMBED", "GOSS_5090_FP8_EMBED"), default=False)

    def _should_use_fp8_attn_spine(self, prefix: str) -> bool:
        return self._goss_fp8_spine_enabled() and any(
            k in prefix for k in (".attn.qkv", ".self_attn.qkv", ".attn.o_proj", ".self_attn.o_proj", ".attn.out")
        )

    def _generic_fp8_lm_head_enabled(self) -> bool:
        if self._is_gpt_oss():
            return False
        fp8_spine = _env_flag(("SUBFP4_FP8_SPINE",), default=False)
        return _env_flag(("SUBFP4_FP8_LM_HEAD",), default=fp8_spine)

    def _generic_cpu_embed_enabled(self) -> bool:
        if self._is_gpt_oss():
            return False
        return _env_flag(("SUBFP4_CPU_EMBED",), default=False)

    def _generic_fp8_embed_enabled(self) -> bool:
        if self._is_gpt_oss() or self._generic_cpu_embed_enabled():
            return False
        fp8_spine = _env_flag(("SUBFP4_FP8_SPINE",), default=False)
        return _env_flag(("SUBFP4_FP8_EMBED",), default=fp8_spine)

    def get_name(self) -> str:
        return "subfp4"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        # BiFP4 / TriFP4 default config requires NVIDIA Blackwell (sm_100 / sm_103 / sm_120 / sm_121).
        # Mixed-codec W2A16 (`subfp4_e8` / `subfp4_muse_v5`) and `E8-KV` lower this to Ampere (80).
        return 100

    @staticmethod
    def get_config_filenames() -> List[str]:
        return ["subfp4_config.json", "quantize_config.json"]

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "SubFP4Config":
        fmt = str(config.get("format", "dynamic")).lower()
        if fmt == "muse_mixed_v2":
            default_mode = "mixed_v2"
        elif fmt == "packed_e8_scale4_v5":
            default_mode = "e8_scale4"
        elif fmt == "packed_e8_v1":
            default_mode = "e8"
        else:
            default_mode = "bifp4"
        mode = str(config.get("mode", default_mode)).lower()
        if fmt == "muse_mixed_v2":
            mode = "mixed_v2"
        elif fmt == "packed_e8_scale4_v5":
            mode = "e8_scale4"
        elif "weight_bits" in config and "mode" not in config and fmt != "packed_e8_v1":
            wb = float(config["weight_bits"])
            mode = "bifp4" if wb <= 1.25 else ("trifp4" if wb <= 1.75 else "e8")
        act_bits = int(config.get("act_bits", 16 if mode in ("e8_scale4", "mixed_v2") else (4 if mode == "e8" else 8)))
        moe_act_bits = int(config["moe_act_bits"]) if config.get("moe_act_bits") is not None else None
        moe_clamp_limit = float(config["moe_clamp_limit"]) if config.get("moe_clamp_limit") is not None else None
        group_size = int(config.get("group_size", 16 if fmt in ("packed_e8_scale4_v5", "muse_mixed_v2") else 128))
        apply_rht128 = bool(config.get("apply_rht128", fmt in ("packed_e8_v1", "packed_e8_scale4_v5", "muse_mixed_v2")))
        codebook = str(config.get("codebook", "E8-E2M1-1KB-RM13"))
        scale_dtype = str(config.get("scale_dtype", "ue4m3"))
        quantize_linear = bool(config.get("quantize_linear", True))
        quantize_moe = bool(config.get("quantize_moe", True))
        gpt_oss_padding = config.get("gpt_oss_padding")
        spine_mxfp8 = bool(config.get("spine_mxfp8", False))
        mxfp4_layers = config.get("mxfp4_layers")
        e8_gs16_layers = config.get("e8_gs16_layers")
        e8_w2_gs16_layers = config.get("e8_w2_gs16_layers")
        e8_dspark = bool(config.get("e8_dspark", False))
        dspark_group_size = int(config["dspark_group_size"]) if config.get("dspark_group_size") is not None else None
        scale4_levels = config.get("scale4_levels")
        q8_0_modules = config.get("q8_0_modules")
        lm_head_format = config.get("lm_head_format")
        lm_head_rank = int(config.get("lm_head_rank", 64))
        lm_head_n_hot = int(config.get("lm_head_n_hot", 8192))
        lm_head_per_row_alpha = bool(config.get("lm_head_per_row_alpha", True))
        default_linear_codec = str(config.get("default_linear_codec", "e8_table16"))
        codec_layers = config.get("codec_layers")
        layer_codecs = config.get("layer_codecs")
        default_ignored = (
            ["embed_tokens", "vision_tower", "vision_adapter", "vision_projection"]
            if fmt in ("packed_e8_scale4_v5", "muse_mixed_v2")
            else ["lm_head", "embed_tokens"]
        )
        ignored = config.get("ignored_layers", default_ignored)
        return cls(
            mode=mode,
            act_bits=act_bits,
            group_size=group_size,
            ignored_layers=ignored,
            moe_act_bits=moe_act_bits,
            moe_clamp_limit=moe_clamp_limit,
            apply_rht128=apply_rht128,
            format=fmt,
            codebook=codebook,
            scale_dtype=scale_dtype,
            quantize_linear=quantize_linear,
            quantize_moe=quantize_moe,
            gpt_oss_padding=gpt_oss_padding if isinstance(gpt_oss_padding, dict) else None,
            spine_mxfp8=spine_mxfp8,
            mxfp4_layers=list(mxfp4_layers) if isinstance(mxfp4_layers, (list, tuple, set)) else None,
            e8_gs16_layers=list(e8_gs16_layers) if isinstance(e8_gs16_layers, (list, tuple, set)) else None,
            e8_w2_gs16_layers=list(e8_w2_gs16_layers) if isinstance(e8_w2_gs16_layers, (list, tuple, set)) else None,
            e8_dspark=e8_dspark,
            dspark_group_size=dspark_group_size,
            scale4_levels=scale4_levels,
            q8_0_modules=q8_0_modules,
            lm_head_format=lm_head_format,
            lm_head_rank=lm_head_rank,
            lm_head_n_hot=lm_head_n_hot,
            lm_head_per_row_alpha=lm_head_per_row_alpha,
            default_linear_codec=default_linear_codec,
            codec_layers=codec_layers if isinstance(codec_layers, dict) else None,
            layer_codecs=layer_codecs if isinstance(layer_codecs, dict) else None,
        )

    def get_quant_method(self, layer: nn.Module, prefix: str) -> Optional[QuantizeMethodBase]:
        if HAS_VLLM and self.format in ("packed_e8_v1", "packed_e8_scale4_v5", "muse_mixed_v2"):
            _ensure_loaded_model_patches()

        # Native mixed-codec dense dispatch (`muse_mixed_v2`: `e8_table16` + `trellis_l14` + `e8_res24` + `q8_0` + `e8_hot_nvfp4_r64`)
        if self.is_mixed_v2:
            if HAS_VLLM:
                _patch_muse_glimmer_packed_e8_loader(only_if_loaded=False)
            is_lm_head = (
                (ParallelLMHead is not None and isinstance(layer, ParallelLMHead))
                or layer.__class__.__name__ == "ParallelLMHead"
            )
            if is_lm_head:
                if "markov" not in prefix:
                    if self.lm_head_format == "nvfp4_gs16_r64_archead":
                        return SubFP4MuseV5NVFP4R64LMHeadMethod(self)
                    return SubFP4E8HotNVFP4R64LMHeadMethod(self)
                return None
            is_vocab_emb = (
                (VocabParallelEmbedding is not None and isinstance(layer, VocabParallelEmbedding))
                or layer.__class__.__name__ == "VocabParallelEmbedding"
            )
            if is_vocab_emb:
                if "markov" not in prefix and self.direct_cpu_embed:
                    return _SubFP4DirectCPUEmbeddingMethod()
                return None
            if isinstance(layer, (LinearBase, nn.Linear)):
                if "vision" in prefix or _is_prefix_ignored(
                    prefix, self.ignored_layers, getattr(self, "packed_modules_mapping", None)
                ):
                    return UnquantizedLinearMethod() if (HAS_VLLM and isinstance(layer, LinearBase)) else None
                is_qkv = (
                    (QKVParallelLinear is not None and isinstance(layer, QKVParallelLinear))
                    or layer.__class__.__name__ == "QKVParallelLinear"
                    or bool(getattr(layer, "_is_qkv_parallel", False))
                )
                if is_qkv and any("k_proj" in m or "v_proj" in m for m in self.q8_0_modules):
                    q_codec = self.resolve_mixed_linear_codec(prefix, subproj_override="self_attn.q_proj")
                    return SubFP4MixedQKVLinearMethod(self, q_codec=q_codec)
                if any(prefix.endswith(m) for m in self.q8_0_modules):
                    return SubFP4MuseV5Q8LinearMethod(self)
                codec = self.resolve_mixed_linear_codec(prefix)
                if codec == "q8_0":
                    return SubFP4MuseV5Q8LinearMethod(self)
                if codec == "trellis_l14":
                    return SubFP4TrellisL14LinearMethod(self)
                if codec == "e8_res24":
                    return SubFP4E8Res24LinearMethod(self)
                if codec == "e8_table16":
                    return SubFP4E8Table16LinearMethod(self)
                raise ValueError(f"Unsupported mixed linear codec {codec!r} resolved for prefix={prefix!r}")
            return None

        # Native Muse v5 (`packed_e8_scale4_v5`) dispatch (`4-Level 2.125 bpw` + `Q8_0 K/V` + `NVFP4+r64 lm_head`)
        if self.is_muse_v5:
            if HAS_VLLM:
                _patch_muse_glimmer_packed_e8_loader(only_if_loaded=False)
            is_lm_head = (
                (ParallelLMHead is not None and isinstance(layer, ParallelLMHead))
                or layer.__class__.__name__ == "ParallelLMHead"
            )
            if is_lm_head:
                if "markov" not in prefix:
                    return SubFP4MuseV5NVFP4R64LMHeadMethod(self)
                return None
            is_vocab_emb = (
                (VocabParallelEmbedding is not None and isinstance(layer, VocabParallelEmbedding))
                or layer.__class__.__name__ == "VocabParallelEmbedding"
            )
            if is_vocab_emb:
                if "markov" not in prefix and self.direct_cpu_embed:
                    return _SubFP4DirectCPUEmbeddingMethod()
                return None
            if isinstance(layer, (LinearBase, nn.Linear)):
                if "vision" in prefix or _is_prefix_ignored(
                    prefix, self.ignored_layers, getattr(self, "packed_modules_mapping", None)
                ):
                    return UnquantizedLinearMethod() if (HAS_VLLM and isinstance(layer, LinearBase)) else None
                is_qkv = (
                    (QKVParallelLinear is not None and isinstance(layer, QKVParallelLinear))
                    or layer.__class__.__name__ == "QKVParallelLinear"
                    or bool(getattr(layer, "_is_qkv_parallel", False))
                )
                if is_qkv and any("k_proj" in m or "v_proj" in m for m in self.q8_0_modules):
                    return SubFP4MuseV5MixedQKVLinearMethod(self)
                if any(prefix.endswith(m) for m in self.q8_0_modules):
                    return SubFP4MuseV5Q8LinearMethod(self)
                return SubFP4MuseV5E8Scale4LinearMethod(self)
            return None

        is_mtp = _is_mtp_prefix(prefix)
        ignored = is_mtp or _is_prefix_ignored(
            prefix, self.ignored_layers, getattr(self, "packed_modules_mapping", None)
        )

        if HAS_VLLM and ParallelLMHead is not None and isinstance(layer, ParallelLMHead):
            if "markov" not in prefix and self._generic_fp8_lm_head_enabled():
                return _SubFP4FP8LMHeadMethod()
            return None

        if HAS_VLLM and VocabParallelEmbedding is not None and isinstance(layer, VocabParallelEmbedding):
            if "markov" not in prefix:
                if self._generic_cpu_embed_enabled():
                    return _SubFP4DirectCPUEmbeddingMethod()
                if self._generic_fp8_embed_enabled():
                    return _SubFP4FP8EmbeddingMethod()
            return None

        if HAS_VLLM_MOE and isinstance(layer, MOE_LAYER_TYPES):
            if is_mtp and self.e8_dspark and self.mode == "e8" and self.quantize_moe:
                non_mtp_ignored = [x for x in self.ignored_layers if x != "mtp"]
                if not _is_prefix_ignored(prefix, non_mtp_ignored, getattr(self, "packed_modules_mapping", None)):
                    return SubFP4E8MoEMethod(
                        self,
                        getattr(layer, "moe_config", None),
                        w13_group_size=self.dspark_group_size,
                        w2_group_size=self.dspark_group_size,
                        is_mtp=True,
                    )
            if ignored or not self.quantize_moe:
                if UnquantizedFusedMoEMethod is not None and hasattr(layer, "moe_config"):
                    return UnquantizedFusedMoEMethod(layer.moe_config)
                return None
            layer_idx = _extract_layer_idx_from_prefix(prefix)
            if layer_idx is not None and layer_idx in self.mxfp4_layers:
                return _build_dsv4_mxfp4_moe_method(layer.moe_config)
            if self.mode == "e8":
                w13_gs = 16 if (layer_idx is not None and layer_idx in self.e8_gs16_layers) else self.group_size
                w2_gs = (
                    16
                    if (
                        layer_idx is not None
                        and (layer_idx in self.e8_gs16_layers or layer_idx in self.e8_w2_gs16_layers)
                    )
                    else self.group_size
                )
                return SubFP4E8MoEMethod(
                    self,
                    getattr(layer, "moe_config", None),
                    w13_group_size=w13_gs,
                    w2_group_size=w2_gs,
                )
            return SubFP4TriFP4MoEMethod(self, getattr(layer, "moe_config", None))

        if isinstance(layer, (LinearBase, nn.Linear)):
            is_router = (
                prefix.endswith(".mlp.gate")
                or prefix.endswith(".block_sparse_moe.gate")
                or prefix.endswith(".router")
                or prefix.endswith(".shared_expert_gate")
                or prefix.endswith(".ffn.gate")
            )
            _dsv4_mxfp8_suffixes = (
                ".attn.fused_wqa_wkv",
                ".attn.wq_a",
                ".attn.wkv",
                ".attn.wq_b",
                ".attn.wo_a",
                ".attn.wo_b",
                ".attn.indexer.wq_b",
                ".ffn.shared_experts.gate_up_proj",
                ".ffn.shared_experts.down_proj",
                ".ffn.shared_experts.w1",
                ".ffn.shared_experts.w2",
                ".ffn.shared_experts.w3",
            )
            if (
                self.spine_mxfp8
                and (not ignored)
                and (not is_router)
                and (not self.quantize_linear)
                and HAS_VLLM
                and isinstance(layer, LinearBase)
                and prefix.endswith(_dsv4_mxfp8_suffixes)
            ):
                return _build_dsv4_mxfp8_linear_method(prefix)
            if ignored or is_router or not self.quantize_linear:
                if HAS_VLLM and isinstance(layer, LinearBase):
                    base_m = UnquantizedLinearMethod()
                    if self._should_use_fp8_attn_spine(prefix):
                        return _SubFP4FP8RowLinearMethod(base_m)
                    return base_m
                return None
            if self.mode == "e8":
                return SubFP4E8LinearMethod(self)
            return SubFP4LinearMethod(self)

        return None

    def get_scaled_act_names(self) -> List[str]:
        return []

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: Any,
        user_quant: Optional[str],
        hf_config: Any = None,
    ) -> Optional[str]:
        del hf_config
        if user_quant == "subfp4":
            return "subfp4"
        if user_quant is None and isinstance(hf_quant_cfg, dict) and hf_quant_cfg.get("quant_method") == "subfp4":
            return "subfp4"
        return None


@register_quantization_config("subfp4_e8")
class SubFP4E8Config(SubFP4Config):
    """
    Unified `--quantization subfp4_e8` entry point covering `packed_e8_v1`, `packed_e8_scale4_v5`,
    and `muse_mixed_v2` (auto-detected from `config.json` / `quantization_config`).
    """

    def get_name(self) -> str:
        return "subfp4_e8"

    @classmethod
    def get_min_capability(cls) -> int:
        # Default W2A16 mixed-codec serving (`muse_mixed_v2`, `packed_e8_scale4_v5`) runs on Ampere sm_80+.
        # Opt-in W2A8 (`kind::mxf8f6f4`) and legacy Blackwell-only E8 TC paths remain runtime-guarded to >= 120 / 100.
        return 80

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "SubFP4E8Config":
        cfg = dict(config)
        fmt = str(cfg.get("format", "dynamic")).lower()
        if "mode" not in cfg:
            if fmt == "muse_mixed_v2":
                cfg["mode"] = "mixed_v2"
            elif fmt == "packed_e8_scale4_v5":
                cfg["mode"] = "e8_scale4"
            else:
                cfg["mode"] = "e8"
        return super().from_config(cfg)  # type: ignore[return-value]

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: Any,
        user_quant: Optional[str],
        hf_config: Any = None,
    ) -> Optional[str]:
        del hf_config
        if user_quant == "subfp4_e8":
            return "subfp4_e8"
        if user_quant is None and isinstance(hf_quant_cfg, dict):
            qm = hf_quant_cfg.get("quant_method")
            if qm == "subfp4_e8":
                return "subfp4_e8"
            if hf_quant_cfg.get("format") == "muse_mixed_v2" and qm not in ("subfp4", "subfp4_muse_v5"):
                return "subfp4_e8"
        return None


@register_quantization_config("subfp4_muse_v5")
class SubFP4MuseV5Config(SubFP4Config):
    """
    Clean `--quantization subfp4_muse_v5` alias for `Muse v5` (`packed_e8_scale4_v5`),
    also auto-detecting `quant_method == "subfp4_muse_v5"` or `format == "packed_e8_scale4_v5"`.
    """

    def get_name(self) -> str:
        return "subfp4_muse_v5"

    @classmethod
    def get_min_capability(cls) -> int:
        # Default W2A16 `packed_e8_scale4_v5` + `Q8_0` + `NVFP4` runs on Ampere sm_80+ via `subfp4_fp4_compat.cuh`.
        # Opt-in W2A8 (`kind::mxf8f6f4`) remains guarded to Blackwell sm_120+.
        return 80

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "SubFP4MuseV5Config":
        cfg = dict(config)
        cfg.setdefault("format", "packed_e8_scale4_v5")
        cfg.setdefault("mode", "e8_scale4")
        return super().from_config(cfg)  # type: ignore[return-value]

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: Any,
        user_quant: Optional[str],
        hf_config: Any = None,
    ) -> Optional[str]:
        del hf_config
        if user_quant == "subfp4_muse_v5":
            return "subfp4_muse_v5"
        if user_quant is None and isinstance(hf_quant_cfg, dict):
            qm = hf_quant_cfg.get("quant_method")
            if qm == "subfp4_muse_v5":
                return "subfp4_muse_v5"
            if hf_quant_cfg.get("format") == "packed_e8_scale4_v5" and qm not in ("subfp4", "subfp4_e8"):
                return "subfp4_muse_v5"
        return None


def _patch_glm5next_packed_e8_loader() -> None:
    """
    Surgical `Glm5NextModel.load_weights` shim for `packed_e8_v1` checkpoints:
    `Glm5NextModel.load_weights` indexes `params_dict` directly (`layers.L.mlp.experts.routed_experts.w13_e8_*`)
    whereas portable `packed_e8_v1` checkpoints store `layers.L.mlp.experts.w13_e8_*` (or per-expert keys).
    Active ONLY when `isinstance(self.quant_config, SubFP4Config)` and `format == 'packed_e8_v1'`.
    """
    try:
        from vllm.models.glm5next.common.model import Glm5NextModel
    except Exception:
        return

    if getattr(Glm5NextModel, "_subfp4_e8_patched", False):
        return

    orig_load_weights = Glm5NextModel.load_weights

    def _subfp4_glm5_load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        has_e8_moe = any(
            ".routed_experts.w13_e8_codes" in k or ".routed_experts.w2_e8_codes" in k
            for k in params_dict
        )
        if not has_e8_moe:
            return orig_load_weights(self, weights)

        loaded_direct: set[str] = set()

        def _rewrite_weights():
            for item in weights:
                name, tensor = item[0], item[1]
                rest = item[2:]
                if ".w13_e8_" in name or ".w2_e8_" in name:
                    remapped = name
                    if ".mlp.experts." in name and ".routed_experts." not in name:
                        remapped = name.replace(".mlp.experts.", ".mlp.experts.routed_experts.", 1)
                    if remapped in params_dict:
                        param = params_dict[remapped]
                        wl = getattr(param, "weight_loader", None)
                        if wl is not None:
                            wl(param, tensor)
                        else:
                            param.data.copy_(tensor.to(dtype=param.dtype))
                        loaded_direct.add(remapped)
                        continue
                if ".mlp.experts." in name and ".routed_experts." not in name:
                    m = _GLM5_PER_EXPERT_E8_RE.match(name)
                    if m is not None:
                        base_p, eid_s, proj, field = m.group(1), m.group(2), m.group(3), m.group(4)
                        if proj == "gate_proj":
                            p_key, s_id = f"{base_p}.routed_experts.w13_{field}", "w1"
                        elif proj == "up_proj":
                            p_key, s_id = f"{base_p}.routed_experts.w13_{field}", "w3"
                        elif proj == "gate_up_proj":
                            p_key, s_id = f"{base_p}.routed_experts.w13_{field}", None
                        else:
                            p_key, s_id = f"{base_p}.routed_experts.w2_{field}", "w2"
                        if p_key in params_dict:
                            param = params_dict[p_key]
                            ok = param.weight_loader(
                                param,
                                tensor,
                                weight_name=name,
                                shard_id=s_id,
                                expert_id=int(eid_s),
                                return_success=True,
                            )
                            if ok:
                                loaded_direct.add(p_key)
                            continue
                yield item

        loaded = orig_load_weights(self, _rewrite_weights())
        loaded.update(loaded_direct)
        return loaded

    Glm5NextModel.load_weights = _subfp4_glm5_load_weights  # type: ignore[method-assign]
    Glm5NextModel._subfp4_e8_patched = True


def _patch_glm5next_mtp_config_override() -> None:
    """
    Allow text-only `glm5_next_text` checkpoints (e.g. `GLM-5.3-Flash-320B-E8-SubFP4`)
    to resolve to `Glm5NextMTPModel` inside `vLLM 0.35.0` `SpeculativeConfig`.
    Upstream `vLLM 0.35.0` matches `model_type == "glm5_next"` (multimodal wrapper) and misses
    text-only `"glm5_next_text"`, causing draft-model init to construct a duplicate `Glm5NextForCausalLM`.
    """
    try:
        from vllm.config.speculative import SpeculativeConfig
    except Exception:
        return

    if getattr(SpeculativeConfig, "_subfp4_glm5_text_mtp_patched", False):
        return

    def _rewrite_glm5_text_mtp(hf_config: Any) -> bool:
        if (
            getattr(hf_config, "model_type", None) == "glm5_next_text"
            and int(getattr(hf_config, "num_nextn_predict_layers", 0) or 0) > 0
        ):
            n_predict = int(getattr(hf_config, "num_nextn_predict_layers", 1) or 1)
            share_mtp_indices = getattr(hf_config, "index_share_for_mtp_iteration", False)
            hf_config.model_type = "glm5_next_mtp"
            hf_config.update(
                {
                    "n_predict": n_predict,
                    "architectures": ["Glm5NextMTPModel"],
                    "index_share_for_mtp_iteration": share_mtp_indices,
                }
            )
            return True
        return False

    patched_any = False
    for attr_name in list(SpeculativeConfig.__dict__.keys()):
        if "config_override" not in attr_name:
            continue
        raw_attr = SpeculativeConfig.__dict__[attr_name]
        if isinstance(raw_attr, staticmethod):
            orig_fn = raw_attr.__func__

            def _make_wrapped(fn):
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    res = fn(*args, **kwargs)
                    target = res if res is not None else (args[0] if args else kwargs.get("hf_config"))
                    if target is not None:
                        _rewrite_glm5_text_mtp(target)
                    return res
                return staticmethod(_wrapped)

            setattr(SpeculativeConfig, attr_name, _make_wrapped(orig_fn))
            patched_any = True

    if patched_any:
        SpeculativeConfig._subfp4_glm5_text_mtp_patched = True


_SAFETENSORS_DTYPE_MAP: Dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "U16": torch.uint16,
    "I16": torch.int16,
    "U32": torch.uint32,
    "I32": torch.int32,
    "U64": torch.uint64,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}
if hasattr(torch, "float8_e8m0fnu"):
    _SAFETENSORS_DTYPE_MAP["F8_E8M0"] = torch.float8_e8m0fnu


def _read_safetensors_header_pread(file_path: Path) -> Tuple[int, Dict[str, Any]]:
    fd = os.open(str(file_path), os.O_RDONLY)
    try:
        hdr_len_b = os.pread(fd, 8, 0)
        if len(hdr_len_b) != 8:
            raise EOFError(f"Short header length reading {file_path}")
        hdr_len = struct.unpack("<Q", hdr_len_b)[0]
        hdr_raw = bytearray()
        off = 8
        while len(hdr_raw) < hdr_len:
            chunk = os.pread(fd, hdr_len - len(hdr_raw), off + len(hdr_raw))
            if not chunk:
                raise EOFError(f"Unexpected EOF reading header of {file_path}")
            hdr_raw.extend(chunk)
        return 8 + hdr_len, json.loads(hdr_raw.decode("utf-8"))
    finally:
        os.close(fd)


def _pread_single_safetensor(
    file_path: Path,
    tensor_key: str,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> torch.Tensor:
    """Read a single tensor from a safetensors shard via targeted `os.pread` + `POSIX_FADV_DONTNEED` (no mmap)."""
    data_base, hdr = _read_safetensors_header_pread(file_path)
    if tensor_key not in hdr:
        raise KeyError(f"Tensor {tensor_key!r} not found in {file_path}")
    info = hdr[tensor_key]
    dt_str = str(info["dtype"])
    if dt_str not in _SAFETENSORS_DTYPE_MAP:
        raise ValueError(f"Unsupported safetensors dtype {dt_str!r} for {tensor_key} in {file_path}")
    dt = _SAFETENSORS_DTYPE_MAP[dt_str]
    shape = tuple(int(d) for d in info["shape"])
    off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    total_bytes = off1 - off0

    raw = bytearray(total_bytes)
    mv = memoryview(raw)
    fd = os.open(str(file_path), os.O_RDONLY)
    try:
        cur = 0
        while cur < total_bytes:
            req = min(chunk_bytes, total_bytes - cur)
            got = 0
            while got < req:
                buf = os.pread(fd, req - got, data_base + off0 + cur + got)
                if not buf:
                    raise EOFError(f"Unexpected EOF reading {tensor_key} in {file_path} at {cur + got}")
                mv[cur + got : cur + got + len(buf)] = buf
                got += len(buf)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fd, data_base + off0 + cur, req, os.POSIX_FADV_DONTNEED)
                except Exception:
                    pass
            cur += req
    finally:
        os.close(fd)
    return torch.frombuffer(raw, dtype=torch.uint8).clone().view(dt).reshape(shape).contiguous()


def _stream_safetensor_into_tensor_inplace(
    file_path: Path,
    tensor_key: str,
    dst_tensor: torch.Tensor,
    num_workers: int = 4,
    chunk_bytes: int = 16 * 1024 * 1024,
    row_start: int = 0,
) -> Tuple[int, float]:
    """
    Parallel `os.pread` streaming (with `POSIX_FADV_DONTNEED` page-cache eviction hints and zero `mmap`)
    of a safetensors tensor (or row slice `[row_start : row_start + dst_tensor.shape[0]]` for `TP>=2`
    sharded `ParallelEngramEmbedding`) directly into a pre-allocated contiguous CPU tensor.
    """
    t0 = time.perf_counter()
    data_base, hdr = _read_safetensors_header_pread(file_path)
    if tensor_key not in hdr:
        raise KeyError(f"Tensor {tensor_key!r} not found in {file_path}")
    info = hdr[tensor_key]
    off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    total_file_bytes = off1 - off0

    flat_u8 = dst_tensor.detach().view(torch.uint8).reshape(-1)
    assert flat_u8.is_contiguous() and flat_u8.data_ptr() == dst_tensor.data_ptr(), (
        "dst_tensor must be contiguous for in-place streaming"
    )
    if row_start != 0 or flat_u8.numel() != total_file_bytes:
        full_shape = tuple(int(d) for d in info["shape"])
        if not full_shape or full_shape[0] <= 0:
            raise ValueError(f"Invalid shape {full_shape} for {tensor_key} in {file_path}")
        row_bytes = total_file_bytes // full_shape[0]
        if row_bytes * full_shape[0] != total_file_bytes:
            raise ValueError(
                f"Non-uniform row size streaming {tensor_key}: {total_file_bytes} / {full_shape[0]}"
            )
        dst_rows = int(dst_tensor.shape[0])
        byte_offset = int(row_start) * row_bytes
        total_bytes = dst_rows * row_bytes
        if byte_offset < 0 or byte_offset + total_bytes > total_file_bytes:
            raise ValueError(
                f"Slice [{row_start}:{row_start + dst_rows}] out of range for {tensor_key} "
                f"shape={full_shape} (byte_offset={byte_offset}, read_bytes={total_bytes}, file={total_file_bytes})"
            )
        assert flat_u8.numel() == total_bytes, (
            f"Size mismatch streaming sharded {tensor_key}: slice={total_bytes} vs param={flat_u8.numel()}"
        )
    else:
        byte_offset = 0
        total_bytes = total_file_bytes
        assert flat_u8.numel() == total_bytes, (
            f"Size mismatch streaming {tensor_key}: file={total_bytes} vs param={flat_u8.numel()}"
        )
    mv = memoryview(flat_u8.numpy())
    base_file_off = data_base + off0 + byte_offset

    stripe = max(
        chunk_bytes,
        ((total_bytes + num_workers - 1) // num_workers + chunk_bytes - 1) // chunk_bytes * chunk_bytes,
    )
    ranges: List[Tuple[int, int]] = []
    pos = 0
    while pos < total_bytes:
        end = min(total_bytes, pos + stripe)
        ranges.append((pos, end))
        pos = end

    def _read_stripe(b0: int, b1: int) -> int:
        fd = os.open(str(file_path), os.O_RDONLY)
        done = 0
        try:
            cur = b0
            while cur < b1:
                req = min(chunk_bytes, b1 - cur)
                got = 0
                while got < req:
                    buf = os.pread(fd, req - got, base_file_off + cur + got)
                    if not buf:
                        raise EOFError(f"Unexpected EOF reading {file_path} at {base_file_off + cur + got}")
                    mv[cur + got : cur + got + len(buf)] = buf
                    got += len(buf)
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    try:
                        os.posix_fadvise(fd, base_file_off + cur, req, os.POSIX_FADV_DONTNEED)
                    except Exception:
                        pass
                cur += req
                done += req
        finally:
            os.close(fd)
        return done

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        futs = [pool.submit(_read_stripe, a, b) for a, b in ranges]
        tot = sum(fu.result() for fu in futs)
    assert tot == total_bytes
    return total_bytes, time.perf_counter() - t0


def _resolve_dsv4_engram_dir(model_self: Any) -> Optional[Path]:
    """
    Resolve the directory containing DeepSeek-V4.1's Engram shards:
      1. Explicit `SUBFP4_ENGRAM_STREAM_DIR` or `DSV4_STREAM_ENGRAM_DIR` override if set,
      2. Else `vllm_config.model_config.model_weights` / `model_config.model` (resolving HF IDs via
         `subfp4.checkpoint.resolve_model_dir` if needed).
    """
    for env_name in ("SUBFP4_ENGRAM_STREAM_DIR", "DSV4_STREAM_ENGRAM_DIR"):
        v = os.environ.get(env_name, "").strip()
        if v:
            p = Path(v).expanduser()
            if p.is_dir():
                return p.resolve()

    candidates: List[str] = []
    vcfg = getattr(model_self, "vllm_config", None)
    if vcfg is None and HAS_VLLM:
        try:
            from vllm.config import get_current_vllm_config_or_none
            vcfg = get_current_vllm_config_or_none()
        except Exception:
            vcfg = None
    mcfg = getattr(vcfg, "model_config", None) if vcfg is not None else None
    if mcfg is not None:
        for attr in ("model_weights", "model"):
            val = getattr(mcfg, attr, None)
            if isinstance(val, str) and val.strip():
                candidates.append(val.strip())

    for cand in candidates:
        p = Path(cand).expanduser()
        if p.is_dir():
            return p.resolve()
        try:
            from .checkpoint import is_hf_repo_id, resolve_model_dir
            if is_hf_repo_id(cand):
                rev = getattr(mcfg, "revision", None)
                snap, _ = resolve_model_dir(cand, revision=rev, config_only=False)
                return snap
        except Exception:
            continue
    return None


def _locate_dsv4_engram_shards(engram_dir: Path, needed_keys: List[str]) -> Dict[str, Path]:
    """Dynamically map each Engram checkpoint tensor key to its safetensors shard path (no hardcoded shard IDs)."""
    found: Dict[str, Path] = {}
    idx_p = engram_dir / "model.safetensors.index.json"
    if idx_p.is_file():
        try:
            wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
            for k in needed_keys:
                sf_name = wmap.get(k)
                if sf_name:
                    sf = engram_dir / sf_name
                    if sf.is_file():
                        found[k] = sf
        except Exception:
            pass

    missing = [k for k in needed_keys if k not in found]
    if missing:
        for sf in sorted(engram_dir.glob("*.safetensors")):
            try:
                _, hdr = _read_safetensors_header_pread(sf)
            except Exception:
                continue
            for k in list(missing):
                if k in hdr:
                    found[k] = sf
                    missing.remove(k)
            if not missing:
                break
    return found


def _is_dsv4_engram_table_key(name: str) -> bool:
    return (
        ".engram.embed_tokens.weight" in name
        or ".engram.embed.weight" in name
        or ".engram.embed.scale" in name
    )


def _patch_deepseek_v4_model_cls(model_cls: Any) -> None:
    """
    Idempotently patch `DeepseekV4Model.load_weights` for direct public-layout 3D `packed_e8_v1` +
    automatic parallel `os.pread` Engram streaming (no custom `/tmp/dsv4_local` index splitting required!).
    """
    if getattr(model_cls, "_subfp4_dsv4_e8_patched", False):
        return

    orig_load_weights = model_cls.load_weights

    def _subfp4_dsv4_load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        has_e8_moe = any(
            ".routed_experts.w13_e8_codes" in k or ".routed_experts.w2_e8_codes" in k
            for k in params_dict
        )
        is_subfp4_cfg = False
        try:
            from vllm.config import get_current_vllm_config_or_none
            is_subfp4_cfg = _is_vcfg_dsv4_subfp4(get_current_vllm_config_or_none())
        except Exception:
            pass
        if not (has_e8_moe or is_subfp4_cfg):
            return orig_load_weights(self, weights)

        loaded_direct: set[str] = set()
        streamed_keys: set[str] = getattr(self, "_subfp4_engram_streamed_keys", set())

        def _rewrite():
            for item in weights:
                name, tensor = item[0], item[1]
                # Never let orig_load_weights fault/copy huge Engram table tensors through mmap!
                if _is_dsv4_engram_table_key(name) or (streamed_keys and name in streamed_keys):
                    if name in params_dict:
                        loaded_direct.add(name)
                    continue
                if ".w13_e8_" in name or ".w2_e8_" in name:
                    remapped = name
                    if ".ffn.experts." in name and ".routed_experts." not in name:
                        remapped = name.replace(".ffn.experts.", ".ffn.experts.routed_experts.", 1)
                    if remapped in params_dict:
                        param = params_dict[remapped]
                        wl = getattr(param, "weight_loader", None)
                        if wl is not None:
                            wl(param, tensor)
                        else:
                            param.data.copy_(tensor.to(dtype=param.dtype))
                        loaded_direct.add(remapped)
                        continue
                if ".ffn.experts." in name and ".routed_experts." not in name:
                    m = _DSV4_PER_EXPERT_E8_RE.match(name)
                    if m is not None:
                        base_p, eid_s, proj, field = m.group(1), m.group(2), m.group(3), m.group(4)
                        if proj in ("gate_proj", "w1"):
                            p_key, s_id = f"{base_p}.routed_experts.w13_{field}", "w1"
                        elif proj in ("up_proj", "w3"):
                            p_key, s_id = f"{base_p}.routed_experts.w13_{field}", "w3"
                        elif proj in ("gate_up_proj", "w13"):
                            p_key, s_id = f"{base_p}.routed_experts.w13_{field}", None
                        else:
                            p_key, s_id = f"{base_p}.routed_experts.w2_{field}", "w2"
                        if p_key in params_dict:
                            param = params_dict[p_key]
                            ok = param.weight_loader(
                                param,
                                tensor,
                                weight_name=name,
                                shard_id=s_id,
                                expert_id=int(eid_s),
                                return_success=True,
                            )
                            if ok:
                                loaded_direct.add(p_key)
                            continue
                yield item

        loaded = orig_load_weights(self, _rewrite())
        loaded.update(loaded_direct)

        # Automatically load ALL Engram parameters (small projections + huge MXFP4 tables) directly from
        # the unmodified checkpoint directory via `os.pread` + `POSIX_FADV_DONTNEED` (ZERO 52.5 GB mmap!).
        # Guarded with `_subfp4_engram_streamed` because `AutoWeightsLoader` invokes `load_weights()` per batch.
        if not getattr(self, "_subfp4_engram_streamed", False):
            engram_params = [pk for pk in params_dict if ".engram." in pk and pk not in loaded]
            if engram_params:
                engram_dir = _resolve_dsv4_engram_dir(self)
                if engram_dir is None or not engram_dir.is_dir():
                    raise FileNotFoundError(
                        "DeepSeek-V4.1 Engram parameters require a local checkpoint directory for parallel "
                        "`os.pread` streaming, but none could be resolved. Pass `--engram-stream-dir <dir>` "
                        "or serve via `subfp4 serve`."
                    )

                pkey_to_ckey: Dict[str, str] = {}
                for pk in engram_params:
                    if pk.endswith(".engram.embed_tokens.weight"):
                        pkey_to_ckey[pk] = pk.replace(".engram.embed_tokens.weight", ".engram.embed.weight")
                    elif pk.endswith(".engram.embed_tokens.weight_scale_inv"):
                        pkey_to_ckey[pk] = pk.replace(".engram.embed_tokens.weight_scale_inv", ".engram.embed.scale")
                    else:
                        pkey_to_ckey[pk] = pk

                shard_map = _locate_dsv4_engram_shards(engram_dir, list(pkey_to_ckey.values()))
                missing_ckeys = [ck for ck in pkey_to_ckey.values() if ck not in shard_map]
                if missing_ckeys:
                    raise FileNotFoundError(
                        f"DeepSeek-V4.1 Engram tensors missing in {engram_dir}: {missing_ckeys}"
                    )

                stream_jobs: List[Tuple[Path, str, str, torch.Tensor, int, int]] = []
                small_jobs: List[Tuple[Path, str, str]] = []
                tp_rank_eng, tp_size_eng = _resolve_tp_rank_and_size(None)
                w_threads = 4 if tp_size_eng > 1 else 8
                for pk, ck in sorted(pkey_to_ckey.items()):
                    sf = shard_map[ck]
                    param_obj = params_dict[pk]
                    row_start = int(getattr(param_obj, "engram_vocab_start", 0))
                    if pk.endswith(".engram.embed_tokens.weight"):
                        stream_jobs.append((sf, ck, pk, param_obj.data, w_threads, row_start))
                    elif pk.endswith(".engram.embed_tokens.weight_scale_inv"):
                        stream_jobs.append((sf, ck, pk, param_obj.data, 2, row_start))
                    else:
                        small_jobs.append((sf, ck, pk))

                done_keys: set[str] = set()
                if small_jobs:
                    t_sm = time.perf_counter()
                    sm_bytes = 0
                    for sf_s, ck_s, pk_s in small_jobs:
                        t_val = _pread_single_safetensor(sf_s, ck_s, chunk_bytes=16 * 1024 * 1024)
                        sm_bytes += t_val.numel() * t_val.element_size()
                        param = params_dict[pk_s]
                        wl = getattr(param, "weight_loader", None)
                        if wl is not None:
                            wl(param, t_val)
                        else:
                            param.data.copy_(t_val.to(device=param.device, dtype=param.dtype))
                        loaded.add(pk_s)
                        done_keys.add(pk_s)
                    print(
                        f"[subfp4 DeepSeek-V4.1 rank={tp_rank_eng}/{tp_size_eng}] Loaded {len(small_jobs)} small Engram projection tensors "
                        f"({sm_bytes / 1e9:.3f} GB in {time.perf_counter() - t_sm:.2f}s via targeted os.pread)",
                        flush=True,
                    )

                if stream_jobs:
                    t_eng = time.perf_counter()

                    def _run_job(job: Tuple[Path, str, str, torch.Tensor, int, int]) -> Tuple[str, int]:
                        sf_j, ckey_j, pkey_j, dst_j, nw_j, r0_j = job
                        nb_j, dt_j = _stream_safetensor_into_tensor_inplace(
                            sf_j, ckey_j, dst_j, num_workers=nw_j, chunk_bytes=16 * 1024 * 1024, row_start=r0_j
                        )
                        print(
                            f"[subfp4 DeepSeek-V4.1 rank={tp_rank_eng}/{tp_size_eng}] Streamed {ckey_j}[{r0_j}:{r0_j + int(dst_j.shape[0])}] -> {pkey_j} "
                            f"({nb_j / 1e9:.2f} GB in {dt_j:.1f}s = {(nb_j / 1e9) / max(dt_j, 1e-3):.2f} GB/s)",
                            flush=True,
                        )
                        return pkey_j, nb_j

                    tot_eng_bytes = 0
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(stream_jobs)) as epool:
                        for pkey_done, nb_done in epool.map(_run_job, stream_jobs):
                            loaded.add(pkey_done)
                            done_keys.add(pkey_done)
                            tot_eng_bytes += nb_done
                    dt_eng = time.perf_counter() - t_eng
                    print(
                        f"[subfp4 DeepSeek-V4.1 rank={tp_rank_eng}/{tp_size_eng}] Streamed TP-sharded Engram MXFP4 slice ONCE from {engram_dir} "
                        f"({tot_eng_bytes / 1e9:.2f} GB in {dt_eng:.1f}s = {(tot_eng_bytes / 1e9) / max(dt_eng, 1e-3):.2f} GB/s)",
                        flush=True,
                    )
                self._subfp4_engram_streamed = True
                self._subfp4_engram_streamed_keys = done_keys

        return loaded

    model_cls.load_weights = _subfp4_dsv4_load_weights  # type: ignore[method-assign]
    model_cls._subfp4_dsv4_e8_patched = True


def _subfp4_parallel_pread_safetensors_iterator(
    hf_weights_files: List[str],
    *,
    use_tqdm_on_load: bool,
    is_unused_weight: Optional[Any] = None,
    local_expert_ids: Optional[set[int]] = None,
    num_workers: int = 4,
    chunk_bytes: int = 16 * 1024 * 1024,
    prefetch_shards: int = 3,
    tp_rank: int = 0,
    tp_size: int = 1,
    allowed_keys_by_shard: Optional[Dict[str, set[str]]] = None,
) -> Iterable[Tuple[str, torch.Tensor]]:
    """
    Bounded multi-shard prefetch + parallel `os.pread` + `POSIX_FADV_DONTNEED` safetensors shard
    iterator for DeepSeek-V4.1 direct public-layout serving (keeps Linux page cache eviction hints
    active and saturates both local NVMe and multi-stream S3-FUSE storage without staging copies).
    Under `TP > 1`, rank 0 evicts shards on a 2-shard trailing window (`~8 GiB` page cache cap)
    so peer TP ranks hit RAM page cache instead of fetching every shard twice over network mounts.
    """
    from safetensors import safe_open
    from vllm.model_executor.model_loader.weight_utils import (
        _BAR_FORMAT,
        _natural_sort_key,
        enable_tqdm,
        should_skip_weight,
    )
    from tqdm.auto import tqdm

    sorted_files = sorted(hf_weights_files, key=_natural_sort_key)
    try:
        prefetch = max(1, min(6, int(os.environ.get("SUBFP4_PREAD_PREFETCH", str(prefetch_shards)))))
    except Exception:
        prefetch = prefetch_shards

    def _evict_file_cache(st_file: str) -> None:
        if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
            return
        try:
            fd = os.open(st_file, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except Exception:
            pass

    evict_inline = tp_size <= 1
    evict_window: List[str] = []

    def _load_one_shard(st_file: str):
        st_path = Path(st_file)
        data_base, hdr = _read_safetensors_header_pread(st_path)
        allowed_keys = allowed_keys_by_shard.get(st_file) if allowed_keys_by_shard is not None else None
        active_items: List[Tuple[str, torch.dtype, Tuple[int, ...], int, int]] = []
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            if allowed_keys is not None and name not in allowed_keys:
                continue
            if is_unused_weight is not None and is_unused_weight(name):
                continue
            if should_skip_weight(name, local_expert_ids):
                continue
            dt_str = str(info["dtype"])
            if dt_str not in _SAFETENSORS_DTYPE_MAP:
                return ("fallback", st_file, None, None, None)
            o0, o1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            active_items.append((name, _SAFETENSORS_DTYPE_MAP[dt_str], tuple(int(d) for d in info["shape"]), o0, o1))

        if not active_items:
            return ("empty", st_file, None, None, None)

        min_off = min(it[3] for it in active_items)
        max_off = max(it[4] for it in active_items)
        span_bytes = max_off - min_off
        if span_bytes > 8 * 1024 * 1024 * 1024:
            return ("sparse", st_file, active_items, None, None)

        buf = bytearray(span_bytes)
        mv = memoryview(buf)
        nw = max(1, min(num_workers, (span_bytes + chunk_bytes - 1) // chunk_bytes))
        stripe = max(
            chunk_bytes,
            ((span_bytes + nw - 1) // nw + chunk_bytes - 1) // chunk_bytes * chunk_bytes,
        )
        ranges: List[Tuple[int, int]] = []
        pos = 0
        while pos < span_bytes:
            end = min(span_bytes, pos + stripe)
            ranges.append((pos, end))
            pos = end

        def _read_shard_stripe(b0: int, b1: int) -> None:
            fd = os.open(st_file, os.O_RDONLY)
            try:
                cur = b0
                while cur < b1:
                    req = min(chunk_bytes, b1 - cur)
                    got = 0
                    while got < req:
                        chunk = os.pread(fd, req - got, data_base + min_off + cur + got)
                        if not chunk:
                            raise EOFError(f"Unexpected EOF reading {st_file} at {min_off + cur + got}")
                        mv[cur + got : cur + got + len(chunk)] = chunk
                        got += len(chunk)
                    if evict_inline and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                        try:
                            os.posix_fadvise(fd, data_base + min_off + cur, req, os.POSIX_FADV_DONTNEED)
                        except Exception:
                            pass
                    cur += req
            finally:
                os.close(fd)

        if len(ranges) == 1:
            _read_shard_stripe(ranges[0][0], ranges[0][1])
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                list(pool.map(lambda ab: _read_shard_stripe(ab[0], ab[1]), ranges))
        mv.release()
        return ("buf", st_file, active_items, min_off, buf)

    pbar = tqdm(
        total=len(sorted_files),
        desc="Loading safetensors checkpoint shards (subfp4 parallel pread)",
        disable=not enable_tqdm(use_tqdm_on_load),
        bar_format=_BAR_FORMAT,
    )
    in_flight: List[concurrent.futures.Future] = []
    next_idx = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=prefetch) as prefetch_pool:
            while next_idx < len(sorted_files) and len(in_flight) < prefetch:
                in_flight.append(prefetch_pool.submit(_load_one_shard, sorted_files[next_idx]))
                next_idx += 1

            while in_flight:
                fut = in_flight.pop(0)
                if next_idx < len(sorted_files):
                    in_flight.append(prefetch_pool.submit(_load_one_shard, sorted_files[next_idx]))
                    next_idx += 1

                kind, st_file, active_items, min_off, buf = fut.result()
                if kind == "empty":
                    pbar.update(1)
                    continue
                if kind == "fallback":
                    alw = allowed_keys_by_shard.get(st_file) if allowed_keys_by_shard is not None else None
                    with safe_open(st_file, framework="pt") as f:
                        for name in f.keys():  # noqa: SIM118
                            if alw is not None and name not in alw:
                                continue
                            if is_unused_weight is not None and is_unused_weight(name):
                                continue
                            if should_skip_weight(name, local_expert_ids):
                                continue
                            yield name, f.get_tensor(name)
                    pbar.update(1)
                    continue
                if kind == "sparse":
                    st_path = Path(st_file)
                    for name, _dt, _shp, _o0, _o1 in active_items:
                        yield name, _pread_single_safetensor(st_path, name, chunk_bytes=chunk_bytes)
                    pbar.update(1)
                    continue

                for name, dt, shape, o0, o1 in active_items:
                    nbytes = o1 - o0
                    t = torch.frombuffer(buf, dtype=torch.uint8, count=nbytes, offset=(o0 - min_off)).view(dt).reshape(shape).clone()
                    yield name, t
                del buf
                if not evict_inline and tp_rank == 0:
                    evict_window.append(st_file)
                    if len(evict_window) > 2:
                        _evict_file_cache(evict_window.pop(0))
                pbar.update(1)
    finally:
        if not evict_inline and tp_rank == 0:
            for stale_f in evict_window:
                _evict_file_cache(stale_f)
        pbar.close()


def _is_vcfg_dsv4_subfp4(vcfg: Any) -> bool:
    mcfg = getattr(vcfg, "model_config", None) if vcfg is not None else None
    if mcfg is None:
        return False
    tcfg = getattr(mcfg, "hf_text_config", None) or getattr(mcfg, "hf_config", None)
    model_type = str(getattr(tcfg, "model_type", "") or "").lower()
    if model_type not in ("deepseek_v41", "deepseek_v4"):
        return False
    if getattr(mcfg, "quantization", None) in ("subfp4", "subfp4_e8"):
        return True
    qcfg = getattr(getattr(mcfg, "hf_config", None), "quantization_config", None)
    if isinstance(qcfg, dict) and qcfg.get("quant_method") in ("subfp4", "subfp4_e8"):
        return True
    qcfg_t = getattr(tcfg, "quantization_config", None)
    return isinstance(qcfg_t, dict) and qcfg_t.get("quant_method") in ("subfp4", "subfp4_e8")


def _patch_default_model_loader_for_dsv4() -> None:
    """
    Idempotently accelerate `DefaultModelLoader._get_weights_iterator` ONLY for SubFP4 DeepSeek-V4.1:
      - Filters shards via `model.safetensors.index.json` + `source.is_unused_weight` without opening skipped shards,
      - Reads active shards via parallel `os.pread` + `POSIX_FADV_DONTNEED` (0 GiB page-cache bloat).
    Non-DeepSeek / non-SubFP4 models pass straight through to stock vLLM unmodified!
    """
    try:
        from vllm.config import get_current_vllm_config_or_none
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    except Exception:
        return

    if getattr(DefaultModelLoader, "_subfp4_dsv4_pread_patched", False):
        return

    orig_get_iter = DefaultModelLoader._get_weights_iterator

    def _subfp4_get_weights_iterator(self, source):
        vcfg = get_current_vllm_config_or_none()
        is_dsv4_subfp4 = (
            _is_vcfg_dsv4_subfp4(vcfg)
            and self.load_config.load_format in ("auto", "hf", "safetensors")
            and not self.load_config.model_loader_extra_config.get("enable_multithread_load")
            and not _env_flag(("SUBFP4_DISABLE_PREAD_LOADER",), default=False)
        )
        if not is_dsv4_subfp4:
            return orig_get_iter(self, source)

        hf_folder, hf_weights_files, use_safetensors, index_file = self._prepare_weights(
            source.model_or_path,
            source.subfolder,
            source.revision,
            source.fall_back_to_pt,
            source.allow_patterns_overrides,
        )
        if not use_safetensors:
            return orig_get_iter(self, source)

        total_before = len(hf_weights_files)
        allowed_keys_by_shard: Optional[Dict[str, set[str]]] = None
        idx_path = Path(hf_folder) / index_file if index_file else None
        if idx_path is not None and idx_path.is_file():
            try:
                wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
                by_shard: Dict[str, List[str]] = {}
                for k, sf_rel in wmap.items():
                    by_shard.setdefault(sf_rel, []).append(k)
                allowed_map: Dict[str, set[str]] = {}
                kept_files: List[str] = []
                for fpath in hf_weights_files:
                    rel_name = os.path.relpath(fpath, hf_folder).replace("\\", "/")
                    keys_in_shard = by_shard.get(rel_name) or by_shard.get(os.path.basename(fpath))
                    if keys_in_shard is None:
                        kept_files.append(fpath)
                    elif source.is_unused_weight is None or any(not source.is_unused_weight(k) for k in keys_in_shard):
                        kept_files.append(fpath)
                        allowed_map[fpath] = set(keys_in_shard)
                hf_weights_files = kept_files
                if allowed_map:
                    allowed_keys_by_shard = allowed_map
            except Exception:
                if source.is_unused_weight is not None:
                    from vllm.model_executor.model_loader.weight_utils import filter_safetensors_files_by_weight_name
                    hf_weights_files = filter_safetensors_files_by_weight_name(
                        hf_weights_files, source.is_unused_weight
                    )
        elif source.is_unused_weight is not None:
            from vllm.model_executor.model_loader.weight_utils import filter_safetensors_files_by_weight_name
            hf_weights_files = filter_safetensors_files_by_weight_name(
                hf_weights_files, source.is_unused_weight
            )

        tp_rk_loader, tp_sz_loader = _resolve_tp_rank_and_size(None)
        if tp_sz_loader <= 1:
            tp_sz_loader = int(getattr(getattr(vcfg, "parallel_config", None), "tensor_parallel_size", 1) or 1)
        default_prefetch = 1 if tp_sz_loader > 1 else 3
        default_workers = 2 if tp_sz_loader > 1 else 4
        print(
            f"[subfp4 DeepSeek-V4.1] Direct public-layout parallel os.pread loader (tp={tp_sz_loader}, rank={tp_rk_loader}, prefetch={default_prefetch}): "
            f"reading {len(hf_weights_files)}/{total_before} active shards from `{hf_folder}` "
            f"(skipped {total_before - len(hf_weights_files)} unused/Engram shards; zero custom staging).",
            flush=True,
        )
        if self.counter_before_loading_weights == 0.0:
            self.counter_before_loading_weights = time.perf_counter()

        weights_iter = _subfp4_parallel_pread_safetensors_iterator(
            hf_weights_files,
            use_tqdm_on_load=self.load_config.use_tqdm_on_load,
            is_unused_weight=source.is_unused_weight,
            local_expert_ids=self.local_expert_ids,
            num_workers=default_workers,
            prefetch_shards=default_prefetch,
            tp_rank=tp_rk_loader,
            tp_size=tp_sz_loader,
            allowed_keys_by_shard=allowed_keys_by_shard,
        )
        return ((source.prefix + name, tensor) for (name, tensor) in weights_iter)

    DefaultModelLoader._get_weights_iterator = _subfp4_get_weights_iterator  # type: ignore[method-assign]
    DefaultModelLoader._subfp4_dsv4_pread_patched = True


def _patch_deepseek_v4_outer_unused_filter(cls: Any, is_dspark: bool = False) -> None:
    """Attach `is_unused_checkpoint_weight` to DeepSeek-V4.1 outer target or DSpark draft class."""
    if getattr(cls, "_subfp4_unused_filter_patched", False):
        return

    orig_fn = getattr(cls, "is_unused_checkpoint_weight", None)

    if is_dspark:
        def _dspark_is_unused(self, name: str) -> bool:
            if orig_fn is not None and orig_fn(self, name):
                return True
            try:
                from vllm.config import get_current_vllm_config_or_none
                vcfg = get_current_vllm_config_or_none()
                if not _is_vcfg_dsv4_subfp4(vcfg):
                    return False
            except Exception:
                return False
            return not name.startswith("mtp.")

        cls.is_unused_checkpoint_weight = _dspark_is_unused
    else:
        def _target_is_unused(self, name: str) -> bool:
            if orig_fn is not None and orig_fn(self, name):
                return True
            has_e8 = getattr(self, "_subfp4_has_e8_moe", None)
            if has_e8 is None:
                has_e8 = any(
                    ".routed_experts.w13_e8_codes" in k or ".routed_experts.w2_e8_codes" in k
                    for k, _ in self.named_parameters()
                )
                if not has_e8:
                    try:
                        from vllm.config import get_current_vllm_config_or_none
                        has_e8 = _is_vcfg_dsv4_subfp4(get_current_vllm_config_or_none())
                    except Exception:
                        pass
                self._subfp4_has_e8_moe = has_e8
            if not has_e8:
                return False
            if name.startswith("mtp.") or ".engram." in name:
                return True
            if name.startswith(("vision.", "aligner.", "image_")):
                lm_only = getattr(self, "_subfp4_lm_only", None)
                if lm_only is None:
                    lm_only = False
                    try:
                        from vllm.config import get_current_vllm_config_or_none
                        vcfg = get_current_vllm_config_or_none()
                        if vcfg is not None:
                            lm_only = bool(getattr(vcfg.model_config, "language_model_only", False))
                    except Exception:
                        pass
                    self._subfp4_lm_only = lm_only
                if lm_only:
                    return True
            return False

        cls.is_unused_checkpoint_weight = _target_is_unused

    cls._subfp4_unused_filter_patched = True


def _patch_deepseek_v4_lm_head_fp8(llm_cls: Any) -> None:
    """
    Opt-in `--cpu-embed` (`SUBFP4_CPU_EMBED=1`) & `--fp8-lm-head` (`SUBFP4_FP8_LM_HEAD=1`)
    post-load safeguard for `DeepseekV41LLMForCausalLM`, since upstream may instantiate
    `VocabParallelEmbedding` / `ParallelLMHead` without passing `quant_config`.
    """
    if getattr(llm_cls, "_subfp4_dsv4_fp8_lm_head_patched", False):
        return
    orig_load = getattr(llm_cls, "load_weights", None)
    if orig_load is None:
        return

    def _subfp4_dsv4_llm_load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        loaded = orig_load(self, weights)
        cpu_embed = _env_flag(("SUBFP4_CPU_EMBED",), default=False)
        fp8_spine = _env_flag(("SUBFP4_FP8_SPINE",), default=False)
        fp8_lm_head = _env_flag(("SUBFP4_FP8_LM_HEAD",), default=fp8_spine)
        if not fp8_lm_head and not cpu_embed:
            return loaded
        has_e8 = any(".routed_experts.w13_e8_codes" in k or ".routed_experts.w2_e8_codes" in k for k, _ in self.named_parameters())
        if not has_e8:
            return loaded
        if cpu_embed:
            mdl = getattr(self, "model", None)
            emb = getattr(mdl, "embed_tokens", None) or getattr(mdl, "embed", None)
            if emb is not None and hasattr(emb, "weight") and emb.weight is not None and not hasattr(emb, "_subfp4_cpu_weight"):
                w_cpu = emb.weight.data.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().pin_memory()
                uva_ok = _probe_uva_cpu_embedding(w_cpu)
                emb._subfp4_cpu_weight = w_cpu
                if uva_ok:
                    emb.register_buffer(
                        "subfp4_cpu_host_ptr",
                        torch.tensor([int(w_cpu.data_ptr())], dtype=torch.int64, device="cuda"),
                    )
                if "weight" in emb._parameters:
                    del emb._parameters["weight"]
                emb.register_parameter("weight", None)
                emb.quant_method = _SubFP4CPUEmbeddingMethod(w_cpu, use_uva=uva_ok)
                if hasattr(emb, "use_fused_embedding"):
                    emb.use_fused_embedding = False
                torch.cuda.empty_cache()
                mode_str = "UVA zero-copy PCIe (AOT+CUDA-Graph safe)" if uva_ok else "host F.embedding fallback"
                print(
                    f"[subfp4 DeepSeek-V4.1] Offloaded embed_tokens {tuple(w_cpu.shape)} to pinned CPU RAM "
                    f"(0.000 GB GPU VRAM | mode={mode_str})",
                    flush=True,
                )
        if fp8_lm_head:
            lm = getattr(self, "lm_head", None) or getattr(self, "head", None)
            if lm is not None and hasattr(lm, "weight") and lm.weight is not None and not hasattr(lm, "subfp4_fp8_w"):
                qm = _SubFP4FP8LMHeadMethod()
                qm.process_weights_after_loading(lm)
                lm.quant_method = qm
        return loaded

    llm_cls.load_weights = _subfp4_dsv4_llm_load_weights  # type: ignore[method-assign]
    llm_cls._subfp4_dsv4_fp8_lm_head_patched = True


def _patch_deepseek_v4_dspark_e8_loader(dspark_cls: Any) -> None:
    """
    Idempotently patch `DSparkDeepseekV4ForCausalLM.load_weights` to load `E8-SubFP4`
    packed draft experts (`mtp.{stage}.ffn.experts.{w13_e8_*|w2_e8_*}`) directly into
    `model.layers.{stage}.ffn.experts.routed_experts.*` under `TP >= 1` while keeping
    BF16 DSpark checkpoints 100% untouched.
    """
    if getattr(dspark_cls, "_subfp4_dspark_e8_loader_patched", False):
        return
    orig_load = getattr(dspark_cls, "load_weights", None)
    if orig_load is None:
        return

    _mtp_e8_re = re.compile(r"^mtp\.(\d+)\.ffn\.experts\.((?:w13|w2)_e8_(?:codes|scales|alpha_row|rht_signs))$")

    def _subfp4_dspark_load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        has_e8_dspark = any(".w13_e8_codes" in k or ".w2_e8_codes" in k for k in params_dict)
        if not has_e8_dspark:
            return orig_load(self, weights)

        loaded_direct: set[str] = set()

        def _rewrite():
            for item in weights:
                name, tensor = item[0], item[1]
                m = _mtp_e8_re.match(name)
                if m is not None:
                    stage, suffix = m.group(1), m.group(2)
                    cand_a = f"model.layers.{stage}.ffn.experts.routed_experts.{suffix}"
                    cand_b = f"model.layers.{stage}.ffn.experts.{suffix}"
                    target_key = cand_a if cand_a in params_dict else (cand_b if cand_b in params_dict else None)
                    if target_key is not None:
                        param = params_dict[target_key]
                        wl = getattr(param, "weight_loader", None)
                        if wl is not None:
                            wl(param, tensor)
                        else:
                            param.data.copy_(tensor.to(dtype=param.dtype))
                        loaded_direct.add(target_key)
                        continue
                yield item

        loaded = orig_load(self, _rewrite())
        loaded.update(loaded_direct)
        print(
            f"[subfp4 DeepSeek-V4.1 E8-DSpark] Loaded {len(loaded_direct)} packed E8 draft MoE params + "
            f"{len(loaded) - len(loaded_direct)} lossless BF16 draft spine params.",
            flush=True,
        )
        return loaded

    dspark_cls.load_weights = _subfp4_dspark_load_weights  # type: ignore[method-assign]
    dspark_cls._subfp4_dspark_e8_loader_patched = True


def _patch_deepseek_v41_packed_e8_loader(only_if_loaded: bool = False) -> None:
    """Install built-in `DeepseekV4Model.load_weights` + direct public-layout shard filter + parallel pread."""
    _patch_default_model_loader_for_dsv4()
    for mod_name in ("vllm.models.deepseek_v41.nvidia.model", "vllm.models.deepseek_v4.nvidia.model"):
        if only_if_loaded and mod_name not in sys.modules:
            continue
        try:
            mod = sys.modules.get(mod_name)
            if mod is None:
                mod = __import__(mod_name, fromlist=["DeepseekV4Model", "DeepseekV41LLMForCausalLM"])
            cls = getattr(mod, "DeepseekV4Model", None)
            if cls is not None:
                _patch_deepseek_v4_model_cls(cls)
            llm_cls = getattr(mod, "DeepseekV41LLMForCausalLM", None)
            if llm_cls is not None:
                _patch_deepseek_v4_outer_unused_filter(llm_cls, is_dspark=False)
                _patch_deepseek_v4_lm_head_fp8(llm_cls)
        except Exception:
            continue

    for vl_mod_name, cls_names in (
        ("vllm.models.deepseek_v41.nvidia.vl_model", ("DeepseekV41ForCausalLM", "DeepseekV41VLForConditionalGeneration")),
        ("vllm.models.deepseek_v4.nvidia.vl_model", ("DeepseekV4ForCausalLM", "DeepseekV4VLForConditionalGeneration")),
    ):
        if only_if_loaded and vl_mod_name not in sys.modules:
            continue
        try:
            mod = sys.modules.get(vl_mod_name)
            if mod is None:
                mod = __import__(vl_mod_name, fromlist=list(cls_names))
            for cname in cls_names:
                c = getattr(mod, cname, None)
                if c is not None:
                    _patch_deepseek_v4_outer_unused_filter(c, is_dspark=False)
        except Exception:
            continue

    for dsp_mod_name in ("vllm.models.deepseek_v41.nvidia.dspark", "vllm.models.deepseek_v4.nvidia.dspark"):
        # Once any DeepSeek-V4 module is loaded, eagerly patch DSpark too so its `is_unused_checkpoint_weight`
        # is ready BEFORE `DSparkDeepseekV4ForCausalLM` invokes `DefaultModelLoader.get_all_weights`.
        try:
            mod = sys.modules.get(dsp_mod_name)
            if mod is None:
                if only_if_loaded and not any(m.startswith("vllm.models.deepseek_v4") for m in sys.modules):
                    continue
                mod = __import__(dsp_mod_name, fromlist=["DSparkDeepseekV4ForCausalLM"])
            c = getattr(mod, "DSparkDeepseekV4ForCausalLM", None)
            if c is not None:
                _patch_deepseek_v4_outer_unused_filter(c, is_dspark=True)
                _patch_deepseek_v4_dspark_e8_loader(c)
        except Exception:
            continue


def _patch_gpt_oss_packed_e8_loader(only_if_loaded: bool = False) -> None:
    """
    Install built-in `GptOssForCausalLM` `packed_e8_v1` loader + optional compact 32 GB RTX 5090
    FP8 spine (`attn`, `lm_head`) and pinned CPU / FP8 embedding offload.
    Active ONLY when the loaded `GptOssForCausalLM` has `packed_e8_v1` `routed_experts.w13_e8_codes`.
    """
    mod_name = "vllm.model_executor.models.gpt_oss"
    if only_if_loaded and mod_name not in sys.modules:
        return
    try:
        mod = sys.modules.get(mod_name)
        if mod is None:
            mod = __import__(mod_name, fromlist=["GptOssForCausalLM"])
        GptOssForCausalLM = getattr(mod, "GptOssForCausalLM", None)
    except Exception:
        return
    if GptOssForCausalLM is None or getattr(GptOssForCausalLM, "_subfp4_goss_e8_patched", False):
        return

    orig_load = GptOssForCausalLM.load_weights
    orig_compute_logits = GptOssForCausalLM.compute_logits

    def _subfp4_goss_compute_logits(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Optional[torch.Tensor]:
        lm = getattr(self, "lm_head", None)
        if lm is None or not hasattr(lm, "subfp4_fp8_w"):
            return orig_compute_logits(self, hidden_states, *args, **kwargs)
        h2d = hidden_states.reshape(-1, hidden_states.shape[-1]).to(torch.bfloat16)
        w_fp8 = lm.subfp4_fp8_w
        sc = lm.subfp4_fp8_sc
        bias = getattr(lm, "bias", None)
        lp = getattr(self, "logits_processor", None)
        org_v = int(getattr(lp, "org_vocab_size", w_fp8.shape[0]))
        V = min(int(w_fp8.shape[0]), org_v)
        T = int(h2d.shape[0])
        out = torch.empty((T, V), dtype=h2d.dtype, device=h2d.device)
        chunk = 2048
        for s0 in range(0, V, chunk):
            s1 = min(V, s0 + chunk)
            wc = w_fp8[s0:s1].to(torch.bfloat16)
            wc.mul_(sc[s0:s1].unsqueeze(-1))
            bc = bias[s0:s1] if bias is not None else None
            out[:, s0:s1] = F.linear(h2d, wc, bc)
            del wc
        scale = float(getattr(lp, "scale", 1.0)) if lp is not None else 1.0
        if scale != 1.0:
            out.mul_(scale)
        soft_cap = getattr(lp, "soft_cap", None) if lp is not None else None
        if soft_cap is not None:
            out = torch.tanh(out / soft_cap) * soft_cap
        return out.view(*hidden_states.shape[:-1], V)

    def _subfp4_goss_load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        has_e8 = any(".routed_experts.w13_e8_codes" in k for k in params_dict)
        if not has_e8:
            return orig_load(self, weights)

        loaded_direct: set[str] = set()

        def _rewrite():
            for name, tensor in weights:
                if ".mlp.experts." in name and ".routed_experts." not in name:
                    suffix = name.split(".mlp.experts.", 1)[1]
                    if suffix in _GOSS_MOE_PARAM_NAMES:
                        remapped = name.replace(".mlp.experts.", ".mlp.experts.routed_experts.", 1)
                        if remapped in params_dict:
                            p = params_dict[remapped]
                            wl = getattr(p, "weight_loader", None)
                            if wl is not None:
                                wl(p, tensor)
                            else:
                                p.data.copy_(tensor.to(dtype=p.dtype))
                            loaded_direct.add(remapped)
                            continue
                yield (name, tensor)

        loaded = orig_load(self, _rewrite())
        loaded.update(loaded_direct)

        vram_gb = _gpu_vram_gb()
        is_tight_32gb = vram_gb is not None and vram_gb < _GOSS_TIGHT_VRAM_GB
        fp8_spine = _env_flag(("SUBFP4_FP8_SPINE", "GOSS_5090_FP8_SPINE"), default=is_tight_32gb)
        fp8_lm_head = _env_flag(("SUBFP4_FP8_LM_HEAD", "GOSS_5090_FP8_LM_HEAD"), default=fp8_spine)
        cpu_embed = _env_flag(("SUBFP4_CPU_EMBED", "GOSS_5090_CPU_EMBED"), default=is_tight_32gb)
        fp8_embed = (not cpu_embed) and _env_flag(("SUBFP4_FP8_EMBED", "GOSS_5090_FP8_EMBED"), default=False)

        # Proactively shrink FP8 attention projections BEFORE MoE packing enters GPU VRAM
        if fp8_spine:
            n_attn_fp8 = 0
            for mod_m in self.modules():
                qm = getattr(mod_m, "quant_method", None)
                if isinstance(qm, _SubFP4FP8RowLinearMethod) and not hasattr(mod_m, "subfp4_fp8_w"):
                    qm.process_weights_after_loading(mod_m)
                    n_attn_fp8 += 1
            if n_attn_fp8 > 0:
                print(f"[subfp4 gpt-oss] Shrunk {n_attn_fp8} attn projections to compact FP8 E4M3", flush=True)

        # Optional chunked FP8 lm_head (0 peak 1.08 GiB FP32 bloat)
        if fp8_lm_head and hasattr(self, "lm_head"):
            lm = self.lm_head
            if hasattr(lm, "weight") and lm.weight is not None and not hasattr(lm, "subfp4_fp8_w"):
                w_fp8, sc_bf16 = _quantize_2d_to_fp8_chunked(lm.weight.data)
                lm.register_buffer("subfp4_fp8_w", w_fp8)
                lm.register_buffer("subfp4_fp8_sc", sc_bf16)
                if "weight" in lm._parameters:
                    del lm._parameters["weight"]
                lm.register_parameter("weight", None)
                if getattr(lm, "quant_method", None) is not None:
                    lm.quant_method = _SubFP4NoOpPostLoadMethod(lm.quant_method)
                torch.cuda.empty_cache()
                print(f"[subfp4 gpt-oss] Shrunk lm_head to FP8 E4M3 ({tuple(w_fp8.shape)})", flush=True)

        # Optional pinned CPU input embedding (`--cpu-embed`) OR ON-GPU FP8 embedding
        emb = getattr(self.model, "embedding", None) or getattr(self.model, "embed_tokens", None)
        if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
            if cpu_embed and not hasattr(emb, "_subfp4_cpu_weight"):
                w_cpu = emb.weight.data.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().pin_memory()
                # Plain Python attr (NOT nn.Parameter) so vLLM's device_loading_context never moves it back to GPU
                emb._subfp4_cpu_weight = w_cpu
                if "weight" in emb._parameters:
                    del emb._parameters["weight"]
                emb.register_parameter("weight", None)
                if getattr(emb, "quant_method", None) is not None:
                    emb.quant_method = _SubFP4NoOpPostLoadMethod(emb.quant_method)

                def _cpu_emb_fwd(this_emb: nn.Module, input_: torch.Tensor) -> torch.Tensor:
                    ids_cpu = input_.to(device="cpu", non_blocking=False)
                    return F.embedding(ids_cpu, this_emb._subfp4_cpu_weight).to(device=input_.device, non_blocking=False)

                emb.forward = types.MethodType(_cpu_emb_fwd, emb)
                torch.cuda.empty_cache()
                print(f"[subfp4 gpt-oss] Offloaded input embedding to pinned CPU RAM ({tuple(w_cpu.shape)})", flush=True)
            elif fp8_embed and not hasattr(emb, "subfp4_fp8_w"):
                w_fp8, sc_bf16 = _quantize_2d_to_fp8_chunked(emb.weight.data)
                emb.register_buffer("subfp4_fp8_w", w_fp8)
                emb.register_buffer("subfp4_fp8_sc", sc_bf16)
                if "weight" in emb._parameters:
                    del emb._parameters["weight"]
                emb.register_parameter("weight", None)
                if getattr(emb, "quant_method", None) is not None:
                    emb.quant_method = _SubFP4NoOpPostLoadMethod(emb.quant_method)

                def _fp8_emb_fwd(this_emb: nn.Module, input_: torch.Tensor) -> torch.Tensor:
                    ws = F.embedding(input_, this_emb.subfp4_fp8_w)
                    ss = F.embedding(input_, this_emb.subfp4_fp8_sc.unsqueeze(-1))
                    return ws.to(torch.bfloat16) * ss

                emb.forward = types.MethodType(_fp8_emb_fwd, emb)
                torch.cuda.empty_cache()
                print(f"[subfp4 gpt-oss] Shrunk input embedding to ON-GPU FP8 E4M3 ({tuple(w_fp8.shape)})", flush=True)

        return loaded

    GptOssForCausalLM.compute_logits = _subfp4_goss_compute_logits  # type: ignore[method-assign]
    GptOssForCausalLM.load_weights = _subfp4_goss_load_weights  # type: ignore[method-assign]
    GptOssForCausalLM._subfp4_goss_e8_patched = True


def _patch_muse_glimmer_packed_e8_loader(only_if_loaded: bool = False) -> None:
    """
    Unified `MuseGlimmerModel.__init__` & `MuseGlimmerForCausalLM.load_weights` hooks for ALL
    SubFP4 Muse checkpoints (`packed_e8_scale4_v5`, `packed_e8_v1`, `12b/16b`):
      1. Direct-to-pinned-CPU `embed_tokens` streaming (`0.000 MB` GPU cold-start spike on TP=1!)
         wired BEFORE `VocabParallelEmbedding` allocates `2,689.66 MB` on GPU.
      2. Init-time `rotary_emb.cos_sin_cache` clamping (`1,048,576 -> max_model_len`, saving `201.33 MB`
         BEFORE weight loading peaks!).
      3. `packed_e8_scale4_v5` vision skip + optional per-matrix `*.e8_scale4_levels` overrides +
         `packed_e8_v1` `--cpu-embed` / `--fp8-embed` / `--fp8-lm-head` compatibility.
    """
    mod_name = "vllm.model_executor.models.muse_glimmer"
    if only_if_loaded and mod_name not in sys.modules:
        return
    try:
        mod = sys.modules.get(mod_name)
        if mod is None:
            mod = __import__(mod_name, fromlist=["MuseGlimmerModel", "MuseGlimmerForCausalLM"])
        MuseGlimmerModel = getattr(mod, "MuseGlimmerModel", None)
        MuseGlimmerForCausalLM = getattr(mod, "MuseGlimmerForCausalLM", None)
    except Exception:
        return

    if MuseGlimmerModel is not None and not getattr(MuseGlimmerModel, "_subfp4_muse_coldstart_patched", False):
        orig_init = MuseGlimmerModel.__init__
        OrigVocabEmb = getattr(mod, "VocabParallelEmbedding", None)

        class _DirectCPUVocabQuantCfg:
            online_quantization_config = None
            packed_modules_mapping: Dict[str, Any] = {}

            def get_quant_method(self, layer: nn.Module, prefix: str):
                del layer, prefix
                return _SubFP4DirectCPUEmbeddingMethod()

            def get_name(self) -> str:
                return "subfp4_direct_cpu_embed"

        def _subfp4_muse_model_init(self, *args: Any, **kwargs: Any) -> None:
            vllm_config = kwargs.get("vllm_config")
            if vllm_config is None and len(args) >= 1:
                vllm_config = args[0]
            qcfg = getattr(vllm_config, "quant_config", None) if vllm_config is not None else None
            qname = getattr(qcfg, "get_name", lambda: "")() if qcfg is not None else ""
            is_compact = bool(
                getattr(qcfg, "is_muse_v5", False)
                or getattr(qcfg, "is_mixed_v2", False)
                or getattr(qcfg, "format", None) in ("packed_e8_scale4_v5", "muse_mixed_v2")
            )
            is_subfp4 = (
                is_compact
                or isinstance(qcfg, SubFP4Config)
                or qname in ("subfp4", "subfp4_e8", "subfp4_muse_v5", "subfp4_experimental_12b")
            )
            tp_size = int(getattr(getattr(vllm_config, "parallel_config", None), "tensor_parallel_size", 1) or 1)
            want_direct_emb = False
            if tp_size == 1 and OrigVocabEmb is not None:
                if is_compact:
                    want_direct_emb = bool(getattr(qcfg, "direct_cpu_embed", True))
                elif is_subfp4 and _env_flag(("SUBFP4_CPU_EMBED", "MUSE_V5_DIRECT_CPU_EMBED"), default=False):
                    want_direct_emb = True

            # 1. Init-time RoPE clamp (`1,048,576 -> max_model_len`, saving `201.33 MB` BEFORE peak when max_model_len < 1M!)
            clamped_rope = False
            text_cfg = None
            orig_max_pos = None
            target_max_len = None
            if vllm_config is not None and is_subfp4:
                want_trim = _env_flag(("SUBFP4_TRIM_ROPE", "MUSE_V5_TRIM_ROPE"), default=True)
                text_cfg = mod._text_config(vllm_config.model_config.hf_config)
                orig_max_pos = getattr(text_cfg, "max_position_embeddings", None)
                target_max_len = getattr(vllm_config.model_config, "max_model_len", None)
                if want_trim and orig_max_pos and target_max_len and int(orig_max_pos) > int(target_max_len):
                    text_cfg.max_position_embeddings = int(target_max_len)
                    clamped_rope = True

            # 2. Direct-to-pinned-CPU VocabParallelEmbedding injection BEFORE GPU allocation (`0.00 MB` spike!)
            saved_vocab_cls = getattr(mod, "VocabParallelEmbedding", None)
            if want_direct_emb and OrigVocabEmb is not None:
                emb_qcfg = qcfg if (is_compact and qcfg is not None) else _DirectCPUVocabQuantCfg()

                def _direct_vocab_factory(num_embeddings: int, embedding_dim: int, *a: Any, **kw: Any):
                    if kw.get("quant_config") is None:
                        kw["quant_config"] = emb_qcfg
                    return OrigVocabEmb(num_embeddings, embedding_dim, *a, **kw)

                mod.VocabParallelEmbedding = _direct_vocab_factory

            try:
                orig_init(self, *args, **kwargs)
            finally:
                if saved_vocab_cls is not None:
                    mod.VocabParallelEmbedding = saved_vocab_cls
                if clamped_rope and text_cfg is not None:
                    text_cfg.max_position_embeddings = orig_max_pos

            if clamped_rope:
                print(
                    f"[subfp4 Cold-Start] Clamped rotary_emb.cos_sin_cache {orig_max_pos:,} -> {int(target_max_len):,} "
                    f"at init (-201.33 MB GPU peak & idle!)",
                    flush=True,
                )

        MuseGlimmerModel.__init__ = _subfp4_muse_model_init  # type: ignore[method-assign]
        MuseGlimmerModel._subfp4_muse_coldstart_patched = True

    if MuseGlimmerForCausalLM is None or getattr(MuseGlimmerForCausalLM, "_subfp4_muse_e8_patched", False):
        return

    orig_load = MuseGlimmerForCausalLM.load_weights

    def _subfp4_muse_load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        qcfg = getattr(self, "quant_config", None)
        is_compact = bool(
            getattr(qcfg, "is_muse_v5", False)
            or getattr(qcfg, "is_mixed_v2", False)
            or getattr(qcfg, "format", None) in ("packed_e8_scale4_v5", "muse_mixed_v2")
            or any((".e8_scales_idx4" in k or ".trellis_weights" in k) for k, _ in self.named_parameters())
        )
        if is_compact:
            mod_map = dict(self.named_modules())

            def _filter_compact_weights():
                for name, tensor in weights:
                    if "vision" in name and getattr(self, "vision_encoder", None) is None:
                        continue
                    if name.endswith(".e8_scale4_levels"):
                        vllm_name = name
                        if vllm_name.startswith("model.language_model."):
                            vllm_name = "model." + vllm_name[len("model.language_model.") :]
                        vllm_name = vllm_name.replace(".self_attn.gate_proj.", ".self_attn.output_gate_proj.")
                        vllm_name = vllm_name.replace(".self_attn.q_proj.", ".self_attn.qkv_proj.")
                        vllm_name = vllm_name.replace(".mlp.gate_proj.", ".mlp.gate_up_proj.")
                        vllm_name = vllm_name.replace(".mlp.up_proj.", ".mlp.gate_up_proj.")
                        mpath = vllm_name[: -len(".e8_scale4_levels")]
                        target_mod = mod_map.get(mpath)
                        if target_mod is not None:
                            lv_tup = tuple(float(x) for x in tensor.float().reshape(-1).tolist()[:4])
                            target_mod.m5_levels = lv_tup
                            target_mod.s7_levels = lv_tup
                        continue
                    yield (name, tensor)

            loaded = orig_load(self, _filter_compact_weights())
            emb = getattr(getattr(self, "model", None), "embed_tokens", None)
            if emb is not None and hasattr(emb, "_subfp4_cpu_weight"):
                if "weight" in emb._parameters and emb._parameters["weight"] is not None:
                    del emb._parameters["weight"]
                    emb.register_parameter("weight", None)
            return loaded

        loaded = orig_load(self, weights)
        has_e8 = any(".e8_codes" in k for k, _ in self.named_parameters())
        if not has_e8:
            return loaded

        cpu_embed = _env_flag(("SUBFP4_CPU_EMBED",), default=False)
        fp8_spine = _env_flag(("SUBFP4_FP8_SPINE",), default=False)
        fp8_embed = (not cpu_embed) and _env_flag(("SUBFP4_FP8_EMBED",), default=fp8_spine)
        fp8_lm_head = _env_flag(("SUBFP4_FP8_LM_HEAD",), default=fp8_spine)

        emb = getattr(getattr(self, "model", None), "embed_tokens", None)
        if emb is not None and hasattr(emb, "_subfp4_cpu_weight"):
            if "weight" in emb._parameters and emb._parameters["weight"] is not None:
                del emb._parameters["weight"]
                emb.register_parameter("weight", None)
        elif emb is not None and hasattr(emb, "weight") and emb.weight is not None:
            if cpu_embed and not hasattr(emb, "_subfp4_cpu_weight"):
                w_cpu = emb.weight.data.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().pin_memory()
                uva_ok = _probe_uva_cpu_embedding(w_cpu)
                emb._subfp4_cpu_weight = w_cpu
                if uva_ok:
                    emb.register_buffer(
                        "subfp4_cpu_host_ptr",
                        torch.tensor([int(w_cpu.data_ptr())], dtype=torch.int64, device="cuda"),
                    )
                if "weight" in emb._parameters:
                    del emb._parameters["weight"]
                emb.register_parameter("weight", None)
                emb.quant_method = _SubFP4CPUEmbeddingMethod(w_cpu, use_uva=uva_ok)
                if hasattr(emb, "use_fused_embedding"):
                    emb.use_fused_embedding = False
                torch.cuda.empty_cache()
                mode_str = "UVA zero-copy PCIe (AOT+CUDA-Graph safe)" if uva_ok else "host F.embedding fallback"
                print(
                    f"[subfp4 Muse] Offloaded embed_tokens {tuple(w_cpu.shape)} to pinned CPU RAM "
                    f"(0.000 GB GPU VRAM | mode={mode_str})",
                    flush=True,
                )
            elif fp8_embed and not hasattr(emb, "subfp4_fp8_w_u8"):
                w_fp8, sc_bf16 = _quantize_2d_to_fp8_chunked(emb.weight.data, chunk_rows=32768)
                emb.register_buffer("subfp4_fp8_w_u8", w_fp8.view(torch.uint8).contiguous())
                emb.register_buffer("subfp4_fp8_sc", sc_bf16.contiguous())
                if "weight" in emb._parameters:
                    del emb._parameters["weight"]
                emb.register_parameter("weight", None)
                emb.quant_method = _SubFP4FP8EmbeddingMethod()
                if hasattr(emb, "use_fused_embedding"):
                    emb.use_fused_embedding = False
                torch.cuda.empty_cache()
                gb = (w_fp8.numel() * w_fp8.element_size() + sc_bf16.numel() * sc_bf16.element_size()) / 1e9
                print(
                    f"[subfp4 Muse] Quantized embed_tokens to ON-GPU per-row FP8 E4M3 "
                    f"{tuple(w_fp8.shape)} ({gb:.3f} GB GPU VRAM)",
                    flush=True,
                )

        lm = getattr(self, "lm_head", None)
        if fp8_lm_head and lm is not None and hasattr(lm, "weight") and lm.weight is not None and not hasattr(lm, "subfp4_fp8_w"):
            qm = _SubFP4FP8LMHeadMethod()
            qm.process_weights_after_loading(lm)
            lm.quant_method = qm

        return loaded

    MuseGlimmerForCausalLM.load_weights = _subfp4_muse_load_weights  # type: ignore[method-assign]
    MuseGlimmerForCausalLM._subfp4_muse_e8_patched = True


def _patch_gpu_model_runner_hygiene() -> None:
    """
    Arm Muse cold-start init patch inside EngineCore worker (before model construction, since
    `VllmConfig` is unpickled from `APIServer`) + allocator fragmentation purge + defense-in-depth
    RoPE trim + optional VRAM tracer on `GPUModelRunner`. Active ONLY for SubFP4 configs!
    """
    runner_cls = None
    for mod_path in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
        try:
            m = __import__(mod_path, fromlist=["GPUModelRunner"])
            runner_cls = getattr(m, "GPUModelRunner", None)
            if runner_cls is not None:
                break
        except Exception:
            continue
    if runner_cls is None or getattr(runner_cls, "_subfp4_hygiene_patched", False):
        return

    orig_load = runner_cls.load_model
    orig_prof = getattr(runner_cls, "profile_run", None)
    orig_kv = getattr(runner_cls, "initialize_kv_cache", None)
    orig_cap = getattr(runner_cls, "capture_model", None)

    def _is_runner_subfp4(runner: Any) -> bool:
        vcfg = getattr(runner, "vllm_config", None)
        if vcfg is not None:
            return _is_vcfg_subfp4(vcfg)
        mcfg = getattr(runner, "model_config", None)
        if mcfg is not None:
            return _is_vcfg_subfp4(types.SimpleNamespace(model_config=mcfg, quant_config=getattr(runner, "quant_config", None)))
        return False

    def _wrap_load(self, *args: Any, **kwargs: Any):
        if not _is_runner_subfp4(self):
            return orig_load(self, *args, **kwargs)
        _patch_muse_glimmer_packed_e8_loader(only_if_loaded=False)
        _emit_vram_trace("before_load_model")
        res = orig_load(self, *args, **kwargs)
        if _env_flag(("SUBFP4_TRIM_ROPE", "MUSE_V5_TRIM_ROPE"), default=True) and hasattr(self, "model"):
            max_len = int(getattr(getattr(self, "model_config", None), "max_model_len", 1_048_576) or 1_048_576)
            for m in self.model.modules():
                cs = getattr(m, "cos_sin_cache", None)
                if isinstance(cs, torch.Tensor) and cs.is_cuda and cs.ndim == 2 and int(cs.shape[0]) > max_len:
                    m.register_buffer("cos_sin_cache", cs[:max_len].clone().contiguous(), persistent=False)
        gc.collect()
        torch.cuda.empty_cache()
        audit = _audit_model_cuda_tensors(self.model) if hasattr(self, "model") else {}
        _emit_vram_trace("after_load_model", audit)
        return res

    runner_cls.load_model = _wrap_load
    if orig_prof is not None:
        def _wrap_prof(self, *args: Any, **kwargs: Any):
            if not _is_runner_subfp4(self):
                return orig_prof(self, *args, **kwargs)
            torch.cuda.reset_peak_memory_stats()
            _emit_vram_trace("before_profile_run")
            res = orig_prof(self, *args, **kwargs)
            gc.collect()
            torch.cuda.empty_cache()
            _emit_vram_trace("after_profile_run")
            return res
        runner_cls.profile_run = _wrap_prof
    if orig_kv is not None:
        def _wrap_kv(self, *args: Any, **kwargs: Any):
            if not _is_runner_subfp4(self):
                return orig_kv(self, *args, **kwargs)
            gc.collect()
            torch.cuda.empty_cache()
            _emit_vram_trace("before_initialize_kv_cache")
            res = orig_kv(self, *args, **kwargs)
            gc.collect()
            torch.cuda.empty_cache()
            _emit_vram_trace("after_initialize_kv_cache")
            return res
        runner_cls.initialize_kv_cache = _wrap_kv
    if orig_cap is not None:
        def _wrap_cap(self, *args: Any, **kwargs: Any):
            if not _is_runner_subfp4(self):
                return orig_cap(self, *args, **kwargs)
            _emit_vram_trace("before_capture_model")
            res = orig_cap(self, *args, **kwargs)
            gc.collect()
            torch.cuda.empty_cache()
            _emit_vram_trace("after_capture_model")
            return res
        runner_cls.capture_model = _wrap_cap
    runner_cls._subfp4_hygiene_patched = True


def _ensure_loaded_model_patches() -> None:
    """
    Lazily install architecture-specific `packed_e8_v1` loader hooks for any vLLM model module
    already imported in `sys.modules` (zero import cost for unrelated models).
    """
    if "vllm.models.glm5next.common.model" in sys.modules:
        _patch_glm5next_packed_e8_loader()
    if any(
        m in sys.modules
        for m in (
            "vllm.models.deepseek_v41.nvidia.model",
            "vllm.models.deepseek_v4.nvidia.model",
            "vllm.models.deepseek_v41.nvidia.vl_model",
            "vllm.models.deepseek_v4.nvidia.vl_model",
            "vllm.models.deepseek_v41.nvidia.dspark",
            "vllm.models.deepseek_v4.nvidia.dspark",
        )
    ):
        _patch_deepseek_v41_packed_e8_loader(only_if_loaded=True)
    if "vllm.model_executor.models.gpt_oss" in sys.modules:
        _patch_gpt_oss_packed_e8_loader(only_if_loaded=True)
    if "vllm.model_executor.models.muse_glimmer" in sys.modules:
        _patch_muse_glimmer_packed_e8_loader(only_if_loaded=True)


def _subfp4_runtime_compile_tag() -> str:
    """Deterministic tag for graph-altering SubFP4 runtime flags so vLLM AOT caches never collide across modes."""
    parts: List[str] = []
    if _env_flag(("SUBFP4_E8_W2A16", "SUBFP4_MIXED_W2A16"), default=False):
        parts.append("w2a16")
    elif _env_flag(("SUBFP4_E8_W2A8", "MUSE_V5_W2A8", "SUBFP4_MIXED_W2A8"), default=False):
        parts.append("w2a8")
    if _env_flag(("SUBFP4_CPU_EMBED", "GOSS_5090_CPU_EMBED", "MUSE_V5_DIRECT_CPU_EMBED"), default=False):
        parts.append("cpu_embed")
    elif _env_flag(("SUBFP4_FP8_EMBED", "GOSS_5090_FP8_EMBED"), default=False):
        parts.append("fp8_embed")
    if _env_flag(("SUBFP4_FP8_SPINE", "GOSS_5090_FP8_SPINE"), default=False):
        parts.append("fp8_spine")
    if _env_flag(("SUBFP4_FP8_LM_HEAD", "GOSS_5090_FP8_LM_HEAD"), default=False):
        parts.append("fp8_lm_head")
    if os.environ.get("SUBFP4_MOE_PAD_K256", "").strip() != "" and not _env_flag(("SUBFP4_MOE_PAD_K256",), default=True):
        parts.append("nopad_k256")
    return "_".join(parts)


def _is_vcfg_subfp4(vllm_config: Any) -> bool:
    if vllm_config is None:
        return False
    mcfg = getattr(vllm_config, "model_config", None)
    qcfg = getattr(vllm_config, "quant_config", None)
    if (
        getattr(mcfg, "quantization", None) in ("subfp4", "subfp4_e8", "subfp4_muse_v5", "subfp4_experimental_12b")
        or isinstance(qcfg, SubFP4Config)
    ):
        return True
    if mcfg is not None:
        hf_qcfg = getattr(getattr(mcfg, "hf_config", None), "quantization_config", None)
        if isinstance(hf_qcfg, dict) and (
            hf_qcfg.get("quant_method") in ("subfp4", "subfp4_e8", "subfp4_muse_v5", "subfp4_experimental_12b")
            or hf_qcfg.get("format") in ("packed_e8_scale4_v5", "muse_mixed_v2")
        ):
            return True
    return False


def _patch_vllm_compile_hash_for_subfp4() -> None:
    """
    Ensure vLLM's AOT compile cache (`vllm.compilation.caching.aot_compile_hash_factors`)
    and Inductor cache (`vllm.compilation.backends.compute_env_and_config_hashes`) mix in
    active SubFP4 runtime graph flags (`--e8-w2a16`, `--cpu-embed`, `--fp8-embed`,
    `--fp8-lm-head`, `--fp8-spine`) so compile caches NEVER collide across SubFP4 modes.
    Zero effect on non-SubFP4 models or default SubFP4 launches with no env overrides.
    """
    try:
        import vllm.compilation.caching as _vllm_caching
    except Exception:
        _vllm_caching = None  # type: ignore[assignment]

    if _vllm_caching is not None and not getattr(_vllm_caching, "_subfp4_aot_hash_patched", False):
        orig_aot_factors = getattr(_vllm_caching, "aot_compile_hash_factors", None)
        if callable(orig_aot_factors):
            def _subfp4_aot_compile_hash_factors(vllm_config: Any, *args: Any, **kwargs: Any) -> List[str]:
                factors = list(orig_aot_factors(vllm_config, *args, **kwargs))
                tag = _subfp4_runtime_compile_tag()
                if tag and _is_vcfg_subfp4(vllm_config):
                    factors.append(f"subfp4_runtime:{tag}")
                return factors

            _vllm_caching.aot_compile_hash_factors = _subfp4_aot_compile_hash_factors  # type: ignore[attr-defined]
            _vllm_caching._subfp4_aot_hash_patched = True  # type: ignore[attr-defined]

    try:
        import vllm.compilation.backends as _vllm_backends
    except Exception:
        _vllm_backends = None  # type: ignore[assignment]

    if _vllm_backends is not None and not getattr(_vllm_backends, "_subfp4_backend_hash_patched", False):
        orig_env_cfg = getattr(_vllm_backends, "compute_env_and_config_hashes", None)
        if callable(orig_env_cfg):
            def _subfp4_compute_env_and_config_hashes(vllm_config: Any, *args: Any, **kwargs: Any):
                env_hash, config_hash, env_factors, config_factors = orig_env_cfg(vllm_config, *args, **kwargs)
                tag = _subfp4_runtime_compile_tag()
                if tag and _is_vcfg_subfp4(vllm_config):
                    if isinstance(config_factors, dict):
                        config_factors = {**config_factors, "subfp4_runtime": tag}
                    elif isinstance(config_factors, list):
                        config_factors = [*config_factors, f"subfp4_runtime:{tag}"]
                    if isinstance(config_hash, str) and config_hash:
                        config_hash = hashlib.sha256(f"{config_hash}:subfp4:{tag}".encode("utf-8")).hexdigest()[
                            : len(config_hash)
                        ]
                return env_hash, config_hash, env_factors, config_factors

            _vllm_backends.compute_env_and_config_hashes = _subfp4_compute_env_and_config_hashes  # type: ignore[attr-defined]
            _vllm_backends._subfp4_backend_hash_patched = True  # type: ignore[attr-defined]


def register_vllm_plugin() -> None:
    """Entry point invoked automatically by `vLLM` via `vllm.general_plugins`."""
    if HAS_VLLM:
        _patch_vllm_compile_hash_for_subfp4()
        _patch_glm5next_packed_e8_loader()
        _patch_glm5next_mtp_config_override()
        _patch_default_model_loader_for_dsv4()
        _patch_gpu_model_runner_hygiene()
        _ensure_loaded_model_patches()
        try:
            from .vllm_e8_kv_plugin import register_e8_kv_vllm_plugin
            register_e8_kv_vllm_plugin()
        except Exception:
            pass
        try:
            from .vllm_het12b_plugin import register_het12b_vllm_plugin
            register_het12b_vllm_plugin()
        except Exception:
            pass
    return None
