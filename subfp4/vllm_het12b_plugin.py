"""
SubFP4 v0.6.0 (`vllm_het12b_plugin.py`):
Unified `vLLM 0.36+` Plugin for Blackwell `sm_120a` `12b/16b` Heterogeneous MoE & Dense `12b/16b`
==================================================================================================
Enables production `FULL_AND_PIECEWISE` CUDA-Graph serving with zero host syncs & zero graph breaks:
  1. Heterogeneous `12b/16b` MoE (`packed_e8_v2_het` / `SUBFP4_HET12B_LAYERS_DIR`):
     - Directly loads per-layer heterogeneous `layer_XX.safetensors` via `os.pread` +
       `POSIX_FADV_DONTNEED` (zero S3-FUSE mmap) and GPU zero-expansion repackers
       (`repack_e8_12b_schema2c`, `pack_e8_16b_u16`, `pack_s128_ue`) for `TP=1` & `TP=2`.
     - Safely permutes router weights/biases by `expert_perm` (preserving shared-parameter
       identity) and applies accepted `A2 MXFP8` shared-expert folds before packing.
  2. Pure `12b` (`packed_e8_12b_v1`) & Hybrid `12b/16b` (`packed_e8_het12_16_v1`) Dense models:
     - Registers `"subfp4_experimental_12b"` + `SubFP4E8Dense12bLinearMethod` using zero-spill
       `ops_e8_het12b.e8_12b_dense_gemm` (`W2A16` GEMV + `kind::mxf8f6f4` `W2A8`).
     - When `layer_bits` specifies per-layer `{12, 16}` bitwidths, automatically dispatches `12b`
       layers to `SubFP4E8Dense12bLinearMethod` and `16b` layers to `SubFP4E8LinearMethod`.
     - Supports `--cpu-embed` (zero-copy UVA pinned CPU RAM) and `--fp8-lm-head`.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import torch
import torch.nn as nn

from . import ops_e8_het12b as het_ops

_REGISTERED = False
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _parse_layer_spec(spec: str, layers_dir: Path) -> Set[int]:
    """Parse `SUBFP4_HET12B_LAYERS` ('all', '0-39', '0-24,26-39') intersected with files on disk."""
    avail: Set[int] = set()
    if layers_dir.is_dir():
        for p in layers_dir.glob("layer_*.safetensors"):
            m = re.match(r"^layer_(\d+)\.safetensors$", p.name)
            if m:
                avail.add(int(m.group(1)))
    if not avail:
        return set()
    s = (spec or "all").strip().lower()
    if s in ("", "all", "*"):
        return avail
    chosen: Set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            chosen.update(range(int(a), int(b) + 1))
        else:
            chosen.add(int(part))
    return chosen & avail


def _read_het_layer_tensors_pread(layer_path: Path) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Read an entire heterogeneous layer safetensors via single-pass `os.pread` + `POSIX_FADV_DONTNEED`."""
    from .vllm_plugin import _SAFETENSORS_DTYPE_MAP, _read_safetensors_header_pread

    data_base, hdr = _read_safetensors_header_pread(layer_path)
    meta = hdr.get("__metadata__", {}) or {}
    items: List[Tuple[str, torch.dtype, Tuple[int, ...], int, int]] = []
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        dt = _SAFETENSORS_DTYPE_MAP[str(info["dtype"])]
        shape = tuple(int(d) for d in info["shape"])
        o0, o1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        items.append((k, dt, shape, o0, o1))
    if not items:
        return meta, {}

    min_off = min(it[3] for it in items)
    max_off = max(it[4] for it in items)
    span = max_off - min_off
    buf = bytearray(span)
    mv = memoryview(buf)
    chunk = 16 * 1024 * 1024
    fd = os.open(str(layer_path), os.O_RDONLY)
    try:
        cur = 0
        while cur < span:
            req = min(chunk, span - cur)
            got = 0
            while got < req:
                b = os.pread(fd, req - got, data_base + min_off + cur + got)
                if not b:
                    raise EOFError(f"Unexpected EOF reading {layer_path}")
                mv[cur + got : cur + got + len(b)] = b
                got += len(b)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fd, data_base + min_off + cur, req, os.POSIX_FADV_DONTNEED)
                except Exception:
                    pass
            cur += req
    finally:
        os.close(fd)
    mv.release()

    tensors: Dict[str, torch.Tensor] = {}
    for k, dt, shape, o0, o1 in items:
        nbytes = o1 - o0
        tensors[k] = (
            torch.frombuffer(buf, dtype=torch.uint8, count=nbytes, offset=(o0 - min_off))
            .view(dt)
            .reshape(shape)
            .clone()
        )
    del buf
    return meta, tensors


def _infer_tier_specs(meta: Dict[str, Any], tensors: Dict[str, torch.Tensor]) -> List[Dict[str, Any]]:
    """Infer 1..4 heterogeneous tier definitions (`start_e`, `end_e`, `width`, `bits`, `format`)."""
    del meta
    specs: List[Dict[str, Any]] = []
    e_cursor = 0
    for ti in range(4):
        qk13 = f"w13_q_t{ti}"
        ak13 = f"w13_alpha_t{ti}"
        if qk13 not in tensors or ak13 not in tensors:
            continue
        q13 = tensors[qk13]
        a13 = tensors[ak13]
        E_t = int(a13.shape[0])
        I_full = int(a13.shape[1]) // 2
        if q13.dtype in (torch.uint32, torch.int32) and q13.ndim == 4 and q13.shape[-2:] == (3, 32):
            bits = 12
            fmt = "schema2c"
        elif q13.dtype in (torch.uint16, torch.int16) and q13.ndim == 3:
            bits = 16
            fmt = "u16"
        else:
            raise ValueError(f"Unsupported tier {ti} w13 tensor: dtype={q13.dtype}, shape={tuple(q13.shape)}")
        specs.append({
            "ti": ti,
            "start_e": e_cursor,
            "end_e": e_cursor + E_t,
            "E_t": E_t,
            "I_full": I_full,
            "bits": bits,
            "fmt": fmt,
        })
        e_cursor += E_t
    return specs


def _resolve_active_max_batched_tokens(default_val: int = 1024, cap: int = 2048) -> int:
    """Resolve active `max_num_batched_tokens` from vLLM config so dense scratch never over-allocates."""
    trim_env = os.environ.get("SUBFP4_TRIM_DENSE_SCRATCH_M", "").strip()
    if trim_env and int(trim_env) > 0:
        return int(trim_env)
    try:
        from vllm.config import get_current_vllm_config
        vcfg = get_current_vllm_config()
        if vcfg is not None and getattr(vcfg, "scheduler_config", None) is not None:
            mbt = getattr(vcfg.scheduler_config, "max_num_batched_tokens", None)
            if mbt is not None and int(mbt) > 0:
                return min(int(cap), max(64, int(mbt)))
    except Exception:
        pass
    return int(default_val)


# =============================================================================
# 1. Heterogeneous `12b/16b` MoE Method (`TP=1` & `TP=2`)
# =============================================================================
_HET_MOE_METHOD_CLS = None


def get_het12b_moe_method_cls():
    global _HET_MOE_METHOD_CLS
    if _HET_MOE_METHOD_CLS is not None:
        return _HET_MOE_METHOD_CLS

    from .vllm_plugin import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
        FusedMoEMethodBase,
        _resolve_tp_rank_and_size,
        _sanitize_topk_for_cudagraph,
    )

    class SubFP4E8Het12bMoEMethod(FusedMoEMethodBase):
        """
        Zero-OOM, Zero-Host-Sync `vLLM` `FusedMoEMethodBase` running certified zero-spill
        Blackwell `sm_120a` 4-bucket `12b/16b` MoE kernels (`ops_e8_het12b`).
        """

        def __init__(
            self,
            quant_config: Any,
            moe: Any,
            layer_idx: int,
            het_layer_path: Path,
        ) -> None:
            super().__init__(moe)
            self.quant_config = quant_config
            self.layer_idx = int(layer_idx)
            self.het_layer_path = Path(het_layer_path)
            self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

        def get_fused_moe_quant_config(self, layer: nn.Module) -> Any:
            del layer
            return FUSED_MOE_UNQUANTIZED_CONFIG

        def maybe_make_prepare_finalize(self, routing_tables: Any = None) -> Any:
            del routing_tables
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
            del intermediate_size_per_partition, params_dtype, extra_weight_attrs
            layer.het12b_layer_idx = self.layer_idx
            layer.het12b_layer_path = str(self.het_layer_path)
            layer.het12b_num_experts = int(num_experts)
            layer.het12b_hidden_size = int(hidden_size)
            layer.het12b_loaded = False

        def load_het12b_layer_into_module(
            self,
            routed_layer: nn.Module,
            ffn_module: Optional[nn.Module] = None,
            preloaded: Optional[Tuple[Dict[str, Any], Dict[str, torch.Tensor]]] = None,
        ) -> Dict[str, Any]:
            if getattr(routed_layer, "het12b_loaded", False):
                return {"skipped": True}

            t0 = time.perf_counter()
            tp_rank, tp_size = _resolve_tp_rank_and_size(routed_layer)
            dev = torch.device("cuda", torch.cuda.current_device())
            D = int(getattr(routed_layer, "het12b_hidden_size", 5120))
            meta, tensors = preloaded if preloaded is not None else _read_het_layer_tensors_pread(self.het_layer_path)
            specs = _infer_tier_specs(meta, tensors)
            assert len(specs) >= 1, f"No valid tiers found in {self.het_layer_path}"

            perm_applied = False
            if ffn_module is not None and "expert_perm" in tensors:
                perm_cpu = tensors["expert_perm"].to(torch.int64)
                gate = getattr(ffn_module, "gate", None)
                exps_parent = getattr(ffn_module, "experts", None)
                permuted_ids: Set[int] = set()
                if gate is not None:
                    for attr in ("weight", "e_score_correction_bias", "bias_vl"):
                        p = getattr(gate, attr, None)
                        if p is not None and isinstance(p, torch.Tensor) and p.numel() > 0 and id(p) not in permuted_ids:
                            p_idx = perm_cpu.to(device=p.device)
                            p.data.copy_(p.data.index_select(0, p_idx))
                            permuted_ids.add(id(p))
                    perm_applied = True
                for holder in (exps_parent, routed_layer):
                    if holder is None:
                        continue
                    for attr in ("e_score_correction_bias", "bias_vl"):
                        p = getattr(holder, attr, None)
                        if p is not None and isinstance(p, torch.Tensor) and p.numel() > 0 and id(p) not in permuted_ids:
                            p_idx = perm_cpu.to(device=p.device)
                            p.data.copy_(p.data.index_select(0, p_idx))
                            permuted_ids.add(id(p))

            a2_folded = False
            a2_flag_t = tensors.get("a2_accepted")
            a2_accepted = bool(int(a2_flag_t.item()) != 0) if a2_flag_t is not None else False
            if (
                a2_accepted
                and ffn_module is not None
                and "shared_w2_weight_f8" in tensors
                and "shared_w2_scale_e8m0" in tensors
            ):
                sh = getattr(ffn_module, "shared_experts", None)
                dp = getattr(sh, "down_proj", None) if sh is not None else None
                if dp is not None and hasattr(dp, "weight") and hasattr(dp, "weight_scale") and dp.weight is not None:
                    w_f8_u8 = tensors["shared_w2_weight_f8"].view(torch.uint8)
                    s_e8_u8 = tensors["shared_w2_scale_e8m0"].view(torch.uint8)
                    if s_e8_u8.ndim == 2 and int(s_e8_u8.shape[0]) * 32 == int(dp.weight_scale.shape[0]):
                        s_e8_u8 = s_e8_u8.repeat_interleave(32, dim=0)
                    if tp_size > 1 and int(w_f8_u8.shape[1]) != int(dp.weight.shape[1]):
                        k_part = int(dp.weight.shape[1])
                        w_f8_u8 = w_f8_u8.narrow(1, tp_rank * k_part, k_part)
                        s_part = int(dp.weight_scale.shape[1])
                        s_e8_u8 = s_e8_u8.narrow(1, tp_rank * s_part, s_part)
                    dp.weight.data.copy_(w_f8_u8.contiguous().to(device=dp.weight.device).view(dp.weight.dtype))
                    dp.weight_scale.data.copy_(s_e8_u8.contiguous().to(device=dp.weight_scale.device).view(dp.weight_scale.dtype))
                    a2_folded = True

            rht1_cpu = tensors.get("w13_rht_signs")
            rht1_gpu = rht1_cpu.to(device=dev, dtype=torch.float32).contiguous() if rht1_cpu is not None else None
            routed_layer.register_buffer("het12b_rht1", rht1_gpu)

            bucket_meta: List[Tuple[int, int, int, int]] = []
            gpu_bytes = 0
            for idx, sp in enumerate(specs):
                ti = sp["ti"]
                I_full = sp["I_full"]
                I_part = I_full // tp_size
                bits = sp["bits"]

                q13_g = tensors[f"w13_q_t{ti}"].to(device=dev, non_blocking=False)
                s13_g = tensors[f"w13_s_t{ti}"].to(device=dev, non_blocking=False)
                a13_g = tensors[f"w13_alpha_t{ti}"].to(device=dev, dtype=torch.float32, non_blocking=False)
                if bits == 12:
                    W13 = het_ops.repack_e8_12b_schema2c(q13_g, 2 * I_full, D, tp_size=tp_size, tp_rank=tp_rank, is_w13=True)
                else:
                    W13 = het_ops.pack_e8_16b_u16(q13_g.view(torch.uint16), tp_size=tp_size, tp_rank=tp_rank, is_w13=True)
                S13 = het_ops.pack_s128_ue(s13_g, tp_size=tp_size, tp_rank=tp_rank, is_w13=True)
                if tp_size > 1:
                    g_a, u_a = a13_g.chunk(2, dim=1)
                    A13 = torch.cat([g_a.narrow(1, tp_rank * I_part, I_part), u_a.narrow(1, tp_rank * I_part, I_part)], dim=1).contiguous()
                else:
                    A13 = a13_g.contiguous()
                del q13_g, s13_g, a13_g

                q2_g = tensors[f"w2_q_t{ti}"].to(device=dev, non_blocking=False)
                s2_g = tensors[f"w2_s_t{ti}"].to(device=dev, non_blocking=False)
                a2_g = tensors[f"w2_alpha_t{ti}"].to(device=dev, dtype=torch.float32, non_blocking=False)
                if bits == 12:
                    W2 = het_ops.repack_e8_12b_schema2c(q2_g, D, I_full, tp_size=tp_size, tp_rank=tp_rank, is_w13=False)
                else:
                    W2 = het_ops.pack_e8_16b_u16(q2_g.view(torch.uint16), tp_size=tp_size, tp_rank=tp_rank, is_w13=False)
                S2 = het_ops.pack_s128_ue(s2_g, tp_size=tp_size, tp_rank=tp_rank, is_w13=False)
                A2 = a2_g.contiguous()
                del q2_g, s2_g, a2_g

                rht2_key = f"w2_rht_signs_{I_full}"
                rht2_cpu = tensors.get(rht2_key)
                if rht2_cpu is not None:
                    r2_slice = rht2_cpu.narrow(0, tp_rank * I_part, I_part) if tp_size > 1 else rht2_cpu
                    R2 = r2_slice.to(device=dev, dtype=torch.float32).contiguous()
                else:
                    R2 = torch.empty((0,), dtype=torch.float32, device=dev)

                routed_layer.register_buffer(f"het12b_w13_{idx}", W13)
                routed_layer.register_buffer(f"het12b_s13_{idx}", S13)
                routed_layer.register_buffer(f"het12b_a13_{idx}", A13)
                routed_layer.register_buffer(f"het12b_w2_{idx}", W2)
                routed_layer.register_buffer(f"het12b_s2_{idx}", S2)
                routed_layer.register_buffer(f"het12b_a2_{idx}", A2)
                routed_layer.register_buffer(f"het12b_rht2_{idx}", R2)
                for tt in (W13, S13, A13, W2, S2, A2, R2):
                    gpu_bytes += int(tt.numel() * tt.element_size())
                bucket_meta.append((sp["start_e"], sp["end_e"], I_part, bits))

            del tensors
            routed_layer.het12b_bucket_meta = bucket_meta
            routed_layer.het12b_n_buckets = len(bucket_meta)
            routed_layer.het12b_start_e = [m[0] for m in bucket_meta]
            routed_layer.het12b_end_e = [m[1] for m in bucket_meta]
            routed_layer.het12b_widths = [m[2] for m in bucket_meta]
            routed_layer.het12b_bits = [m[3] for m in bucket_meta]
            routed_layer.het12b_loaded = True
            self.moe_quant_config = self.get_fused_moe_quant_config(routed_layer)

            max_I = max(routed_layer.het12b_widths)
            het_ops.preallocate_het12b_scratch(
                dev, max_B_moe=1024, top_k=8, D=D, max_I=max_I, E=max(routed_layer.het12b_end_e),
                max_B_dense=1, max_K_dense=128, max_N_dense=64,
            )
            dt = time.perf_counter() - t0
            return {
                "layer_idx": self.layer_idx,
                "gpu_gb": round(gpu_bytes / 1e9, 4),
                "perm_applied": perm_applied,
                "a2_folded": a2_folded,
                "load_s": round(dt, 3),
            }

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            if not getattr(layer, "het12b_loaded", False):
                self.load_het12b_layer_into_module(layer, ffn_module=None)

        def apply(
            self,
            layer: nn.Module,
            x: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            shared_experts: Any = None,
            shared_experts_input: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            del shared_experts, shared_experts_input
            x2d = x.reshape(-1, x.shape[-1]).to(dtype=torch.bfloat16).contiguous()
            B_tot = int(x2d.shape[0])
            top_k = int(topk_ids.shape[-1])
            ids_2d, w_2d = _sanitize_topk_for_cudagraph(topk_ids, topk_weights, B_tot, top_k)
            e_max = int(getattr(layer, "het12b_num_experts", max(layer.het12b_end_e)))
            valid_hi = ids_2d < e_max
            ids_2d = torch.where(valid_hi, ids_2d, torch.zeros_like(ids_2d)).contiguous()
            w_2d = torch.where(valid_hi, w_2d, torch.zeros_like(w_2d)).contiguous()

            n_b = int(layer.het12b_n_buckets)
            clamp_lim = getattr(layer, "swiglu_limit", None)
            if clamp_lim is None:
                clamp_lim = self.quant_config.moe_clamp_limit
            lim = float(clamp_lim) if clamp_lim is not None else 0.0
            gemv_thresh = int(os.environ.get("SUBFP4_HET12B_GEMV_THRESH", "32"))

            def _run_chunk(xc: torch.Tensor, idsc: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
                return torch.ops.subfp4_het12b.het_moe_forward(
                    xc,
                    idsc,
                    wc,
                    [getattr(layer, f"het12b_w13_{i}") for i in range(n_b)],
                    [getattr(layer, f"het12b_s13_{i}") for i in range(n_b)],
                    [getattr(layer, f"het12b_a13_{i}") for i in range(n_b)],
                    [getattr(layer, f"het12b_w2_{i}") for i in range(n_b)],
                    [getattr(layer, f"het12b_s2_{i}") for i in range(n_b)],
                    [getattr(layer, f"het12b_a2_{i}") for i in range(n_b)],
                    [getattr(layer, f"het12b_rht2_{i}") for i in range(n_b)],
                    list(layer.het12b_start_e),
                    list(layer.het12b_end_e),
                    list(layer.het12b_widths),
                    list(layer.het12b_bits),
                    getattr(layer, "het12b_rht1", None),
                    lim,
                    "auto",
                    0,
                    gemv_thresh,
                )

            if B_tot > 1024:
                out = torch.empty_like(x2d)
                for b0 in range(0, B_tot, 1024):
                    b1 = min(B_tot, b0 + 1024)
                    out[b0:b1] = _run_chunk(x2d[b0:b1], ids_2d[b0:b1], w_2d[b0:b1])
                return out.view(*x.shape[:-1], out.shape[-1])

            out = _run_chunk(x2d, ids_2d, w_2d)
            return out.view(*x.shape[:-1], out.shape[-1])

    _HET_MOE_METHOD_CLS = SubFP4E8Het12bMoEMethod
    return _HET_MOE_METHOD_CLS


# =============================================================================
# 2. Pure `12b` & Hybrid `12b/16b` Dense Linear Method + Config
# =============================================================================
_DENSE12B_CLASSES = None


def get_dense12b_classes():
    global _DENSE12B_CLASSES
    if _DENSE12B_CLASSES is not None:
        return _DENSE12B_CLASSES

    from .vllm_plugin import (
        HAS_VLLM,
        LinearBase,
        LinearMethodBase,
        ParallelLMHead,
        QuantizationConfig,
        QuantizeMethodBase,
        SubFP4Config,
        SubFP4E8LinearMethod,
        UnquantizedLinearMethod,
        VocabParallelEmbedding,
        _SubFP4CPUEmbeddingMethod,
        _SubFP4FP8EmbeddingMethod,
        _SubFP4FP8LMHeadMethod,
        _env_flag,
        _is_prefix_ignored,
        _make_linear_rht_signs_loader,
        register_quantization_config,
        set_weight_attrs,
    )

    class SubFP4E8Dense12bLinearMethod(LinearMethodBase):
        """
        Zero-BF16-OOM `packed_e8_12b_v1` / `packed_e8_het12_16_v1` `LinearMethodBase`:
        loads `e8_12b_codes_packed` (`uint8 [N, (K/8)*3/2]`), `e8_scales` (`uint8 [N, K/128]`),
        `e8_alpha_row` (`float32 [N]`), `e8_rht_signs` (`int8 [K]`) directly onto GPU, packs via
        `pack_e8_12b_u8`, and dispatches zero-spill `e8_12b_dense_gemm` (CUDA-Graph safe).
        """

        def __init__(self, quant_config: Any) -> None:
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
            K = int(input_size_per_partition)
            assert total_out % 64 == 0 and K % 128 == 0, f"Dense 12b requires N%64==0, K%128==0, got ({total_out}, {K})"
            layer.het12b_out = total_out
            layer.het12b_in = K

            base_loader = extra_weight_attrs.get("weight_loader")
            common_attrs = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader" and v is not None}

            row_bytes = (K // 8) * 3 // 2
            p_codes = nn.Parameter(torch.empty((total_out, row_bytes), dtype=torch.uint8), requires_grad=False)
            set_weight_attrs(p_codes, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": base_loader})
            layer.register_parameter("e8_12b_codes_packed", p_codes)

            p_scales = nn.Parameter(torch.empty((total_out, K // 128), dtype=torch.uint8), requires_grad=False)
            set_weight_attrs(p_scales, {**common_attrs, "output_dim": 0, "input_dim": 1, "weight_loader": base_loader})
            layer.register_parameter("e8_scales", p_scales)

            p_alpha = nn.Parameter(torch.empty((total_out,), dtype=torch.float32), requires_grad=False)
            set_weight_attrs(p_alpha, {**common_attrs, "output_dim": 0, "input_dim": None, "weight_loader": base_loader})
            layer.register_parameter("e8_alpha_row", p_alpha)

            if self.quant_config.apply_rht128:
                p_rht = nn.Parameter(torch.ones((K,), dtype=torch.int8), requires_grad=False)
                set_weight_attrs(p_rht, {"weight_loader": _make_linear_rht_signs_loader(layer)})
                layer.register_parameter("e8_rht_signs", p_rht)

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            if hasattr(layer, "het12b_w"):
                return
            dev = torch.device("cuda", torch.cuda.current_device())
            c_u8 = layer.e8_12b_codes_packed.data.to(device=dev, non_blocking=False)
            s_ue = layer.e8_scales.data.to(device=dev, non_blocking=False)
            alpha = layer.e8_alpha_row.data.to(device=dev, dtype=torch.float32, non_blocking=False).contiguous()
            rht = (
                layer.e8_rht_signs.data.to(device=dev, dtype=torch.float32, non_blocking=False).contiguous()
                if hasattr(layer, "e8_rht_signs")
                else None
            )
            W_12b, S_128 = het_ops.pack_e8_12b_u8(c_u8, s_ue)
            del c_u8, s_ue
            for nm in ("e8_12b_codes_packed", "e8_scales", "e8_alpha_row", "e8_rht_signs"):
                if hasattr(layer, nm):
                    delattr(layer, nm)
            layer.register_buffer("het12b_w", W_12b)
            layer.register_buffer("het12b_s", S_128)
            layer.register_buffer("het12b_a", alpha)
            layer.register_buffer("het12b_rht", rht)

            max_b_dense = _resolve_active_max_batched_tokens(default_val=1024, cap=2048)
            het_ops.preallocate_het12b_scratch(
                dev, max_B_moe=1, top_k=1, D=128, max_I=128, E=1,
                max_B_dense=max_b_dense,
                max_K_dense=max(19968, int(layer.het12b_in)),
                max_N_dense=max(39936, int(layer.het12b_out)),
            )

        def apply(
            self,
            layer: nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            out = het_ops.e8_12b_dense_gemm(
                x, layer.het12b_w, layer.het12b_s, layer.het12b_a, getattr(layer, "het12b_rht", None)
            )
            if bias is not None:
                out = out + bias
            return out

    @register_quantization_config("subfp4_experimental_12b")
    class SubFP4Experimental12bConfig(QuantizationConfig):
        """
        Drop-in vLLM QuantizationConfig for pure `12b` (`packed_e8_12b_v1`) and hybrid `12b/16b`
        (`packed_e8_het12_16_v1`, with per-layer `layer_bits`) Dense checkpoints.
        """

        def __init__(
            self,
            group_size: int = 128,
            apply_rht128: bool = True,
            ignored_layers: Optional[List[str]] = None,
            layer_bits: Optional[List[int]] = None,
            **kwargs: Any,
        ) -> None:
            super().__init__()
            del kwargs
            self.group_size = int(group_size)
            self.apply_rht128 = bool(apply_rht128)
            self.ignored_layers = list(ignored_layers if ignored_layers is not None else ["lm_head", "embed_tokens", "vision"])
            self.layer_bits: Optional[List[int]] = [int(b) for b in layer_bits] if layer_bits else None
            self._cfg_16b: Optional[Any] = None
            if self.layer_bits and any(b == 16 for b in self.layer_bits):
                self._cfg_16b = SubFP4Config(
                    mode="e8",
                    format="packed_e8_v1",
                    group_size=self.group_size,
                    apply_rht128=self.apply_rht128,
                    ignored_layers=self.ignored_layers,
                )
            _patch_muse_12b_loader()

        def get_name(self) -> str:
            return "subfp4_experimental_12b"

        def get_supported_act_dtypes(self) -> List[torch.dtype]:
            return [torch.bfloat16, torch.float16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 120

        @staticmethod
        def get_config_filenames() -> List[str]:
            return []

        @classmethod
        def from_config(cls, config: Dict[str, Any]) -> "SubFP4Experimental12bConfig":
            return cls(
                group_size=int(config.get("group_size", 128)),
                apply_rht128=bool(config.get("apply_rht128", True)),
                ignored_layers=config.get("ignored_layers"),
                layer_bits=config.get("layer_bits"),
            )

        def get_quant_method(self, layer: nn.Module, prefix: str) -> Optional[QuantizeMethodBase]:
            _patch_muse_12b_loader()
            if HAS_VLLM and ParallelLMHead is not None and isinstance(layer, ParallelLMHead):
                if _env_flag(("SUBFP4_FP8_LM_HEAD", "SUBFP4_FP8_SPINE"), default=False):
                    return _SubFP4FP8LMHeadMethod()
                return None
            if HAS_VLLM and VocabParallelEmbedding is not None and isinstance(layer, VocabParallelEmbedding):
                if _env_flag(("SUBFP4_CPU_EMBED",), default=False):
                    return _SubFP4CPUEmbeddingMethod()
                if _env_flag(("SUBFP4_FP8_EMBED", "SUBFP4_FP8_SPINE"), default=False):
                    return _SubFP4FP8EmbeddingMethod()
                return None
            if isinstance(layer, (LinearBase, nn.Linear)):
                if _is_prefix_ignored(prefix, self.ignored_layers, getattr(self, "packed_modules_mapping", None)) or "vision" in prefix:
                    return UnquantizedLinearMethod() if (HAS_VLLM and isinstance(layer, LinearBase)) else None
                if self._cfg_16b is not None and self.layer_bits is not None:
                    m = _LAYER_RE.search(prefix)
                    if m is not None:
                        li = int(m.group(1))
                        if 0 <= li < len(self.layer_bits) and self.layer_bits[li] == 16:
                            return SubFP4E8LinearMethod(self._cfg_16b)
                return SubFP4E8Dense12bLinearMethod(self)
            return None

        def get_scaled_act_names(self) -> List[str]:
            return []

        @classmethod
        def override_quantization_method(cls, hf_quant_cfg: Any, user_quant: Optional[str], hf_config: Any = None) -> Optional[str]:
            del hf_config
            if user_quant == "subfp4_experimental_12b":
                return "subfp4_experimental_12b"
            if isinstance(hf_quant_cfg, dict):
                if hf_quant_cfg.get("quant_method") == "subfp4_experimental_12b":
                    return "subfp4_experimental_12b"
                if hf_quant_cfg.get("format") in ("packed_e8_12b_v1", "packed_e8_het12_16_v1"):
                    return "subfp4_experimental_12b"
            return None

    _DENSE12B_CLASSES = (SubFP4E8Dense12bLinearMethod, SubFP4Experimental12bConfig)
    return _DENSE12B_CLASSES


def _patch_muse_12b_loader() -> None:
    """
    Patch `MuseGlimmerForCausalLM` & `MuseGlimmerForConditionalGeneration` so `packed_e8_12b_v1`
    and `packed_e8_het12_16_v1` checkpoints (with `e8_12b_lut_u32` and `model.language_model.*`
    keys) load cleanly with `--cpu-embed` (UVA zero-copy PCIe) & `--fp8-lm-head`.
    """
    from .vllm_plugin import (
        _SubFP4CPUEmbeddingMethod,
        _SubFP4FP8EmbeddingMethod,
        _SubFP4FP8LMHeadMethod,
        _env_flag,
        _probe_uva_cpu_embedding,
        _quantize_2d_to_fp8_chunked,
    )

    for mod_name, cls_names in (
        ("vllm.model_executor.models.muse_glimmer", ("MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration")),
    ):
        try:
            mod = sys.modules.get(mod_name) or __import__(mod_name, fromlist=list(cls_names))
        except Exception:
            continue
        for cname in cls_names:
            cls = getattr(mod, cname, None)
            if cls is None or getattr(cls, "_het12b_muse_patched", False):
                continue
            orig_load = cls.load_weights

            def _make_load(o_load):
                def _het12b_muse_load(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
                    has_12b = any(".e8_12b_codes_packed" in k for k, _ in self.named_parameters())
                    if not has_12b:
                        return o_load(self, weights)
                    is_causal = not hasattr(self, "language_model") and hasattr(self, "model") and not hasattr(self.model, "language_model")

                    def _filter_weights():
                        for name, tensor in weights:
                            if name == "e8_12b_lut_u32" or "vision" in name:
                                continue
                            if is_causal and name.startswith("model.language_model."):
                                name = "model." + name[len("model.language_model.") :]
                            yield (name, tensor)

                    loaded = o_load(self, _filter_weights())

                    cpu_embed = _env_flag(("SUBFP4_CPU_EMBED",), default=False)
                    fp8_lm_head = _env_flag(("SUBFP4_FP8_LM_HEAD", "SUBFP4_FP8_SPINE"), default=False)
                    fp8_embed = (not cpu_embed) and _env_flag(("SUBFP4_FP8_EMBED", "SUBFP4_FP8_SPINE"), default=False)
                    lm_root = getattr(getattr(self, "model", None), "language_model", None) or getattr(self, "language_model", None) or self
                    emb = getattr(getattr(lm_root, "model", lm_root), "embed_tokens", None)
                    if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
                        if cpu_embed and not hasattr(emb, "_subfp4_cpu_weight"):
                            w_cpu = emb.weight.data.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().pin_memory()
                            uva_ok = _probe_uva_cpu_embedding(w_cpu)
                            emb._subfp4_cpu_weight = w_cpu
                            if uva_ok:
                                emb.register_buffer("subfp4_cpu_host_ptr", torch.tensor([int(w_cpu.data_ptr())], dtype=torch.int64, device="cuda"))
                            if "weight" in emb._parameters:
                                del emb._parameters["weight"]
                            emb.register_parameter("weight", None)
                            emb.quant_method = _SubFP4CPUEmbeddingMethod(w_cpu, use_uva=uva_ok)
                            if hasattr(emb, "use_fused_embedding"):
                                emb.use_fused_embedding = False
                            torch.cuda.empty_cache()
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
                    lm = getattr(self, "lm_head", None) or getattr(lm_root, "lm_head", None)
                    if fp8_lm_head and lm is not None and hasattr(lm, "weight") and lm.weight is not None and not hasattr(lm, "subfp4_fp8_w"):
                        qm = _SubFP4FP8LMHeadMethod()
                        qm.process_weights_after_loading(lm)
                        lm.quant_method = qm
                    return loaded

                return _het12b_muse_load

            cls.load_weights = _make_load(orig_load)  # type: ignore[method-assign]
            cls._het12b_muse_patched = True


def register_het12b_vllm_plugin() -> None:
    """
    Idempotently register `SubFP4Experimental12bConfig` (`packed_e8_12b_v1` & `packed_e8_het12_16_v1`)
    and optional `SUBFP4_HET12B_LAYERS_DIR` heterogeneous MoE hooks inside `vLLM`.
    """
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    from . import vllm_plugin as vp

    if not vp.HAS_VLLM:
        return

    try:
        get_dense12b_classes()
    except Exception:
        pass

    het_dir_str = os.environ.get("SUBFP4_HET12B_LAYERS_DIR", "").strip()
    if not het_dir_str:
        return
    het_dir = Path(het_dir_str)
    override_layers = _parse_layer_spec(os.environ.get("SUBFP4_HET12B_LAYERS", "all"), het_dir)
    if not override_layers:
        return

    HetMoEMethodCls = get_het12b_moe_method_cls()
    orig_get_qm = vp.SubFP4Config.get_quant_method

    def _het12b_get_quant_method(self, layer: nn.Module, prefix: str):
        if vp.HAS_VLLM_MOE and isinstance(layer, vp.MOE_LAYER_TYPES):
            is_mtp = vp._is_mtp_prefix(prefix) or prefix.startswith("mtp.")
            if not is_mtp:
                li = vp._extract_layer_idx_from_prefix(prefix)
                force_mxfp4 = os.environ.get("SUBFP4_HET12B_FORCE_OVER_MXFP4", "1").strip().lower() in ("1", "true", "yes")
                in_mxfp4 = (li is not None) and (li in self.mxfp4_layers)
                if li is not None and li in override_layers and (force_mxfp4 or not in_mxfp4):
                    return HetMoEMethodCls(
                        self,
                        getattr(layer, "moe_config", None),
                        layer_idx=li,
                        het_layer_path=het_dir / f"layer_{li:02d}.safetensors",
                    )
        return orig_get_qm(self, layer, prefix)

    vp.SubFP4Config.get_quant_method = _het12b_get_quant_method  # type: ignore[method-assign]

    def _is_overridden_dsv4_expert_weight(name: str) -> bool:
        if vp._is_mtp_prefix(name) or name.startswith("mtp."):
            return False
        if ".ffn.experts." not in name:
            return False
        m = _LAYER_RE.search(name)
        if m is None:
            return False
        li = int(m.group(1))
        if li not in override_layers:
            return False
        if "e_score_correction_bias" in name or "bias_vl" in name:
            return False
        return True

    def _load_het12b_layers_on_model(mdl_root: Any) -> None:
        inner = getattr(mdl_root, "model", None) or getattr(getattr(mdl_root, "language_model", None), "model", None) or mdl_root
        if getattr(inner, "_het12b_layers_loaded", False):
            return
        layers_list = getattr(inner, "layers", None)
        if not layers_list:
            return
        targets: List[Tuple[Any, Any, Any]] = []
        for layer_mod in layers_list:
            ffn = getattr(layer_mod, "ffn", None)
            exps = getattr(ffn, "experts", None) if ffn is not None else None
            rexp = getattr(exps, "routed_experts", exps) if exps is not None else None
            qm = getattr(rexp, "quant_method", None) if rexp is not None else None
            if qm is not None and isinstance(qm, HetMoEMethodCls) and not getattr(rexp, "het12b_loaded", False):
                targets.append((qm, rexp, ffn))
        if not targets:
            inner._het12b_layers_loaded = True
            return

        mem_avail_gib = 256.0
        try:
            for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if ln.startswith("MemAvailable:"):
                    mem_avail_gib = int(ln.split()[1]) / (1024.0 * 1024.0)
                    break
        except Exception:
            pass
        prefetch = 3 if mem_avail_gib >= 150.0 else 1
        if prefetch == 1:
            for qm, rexp, ffn in targets:
                qm.load_het12b_layer_into_module(rexp, ffn_module=ffn)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=prefetch) as pool:
                inflight: Dict[int, concurrent.futures.Future] = {}
                for i in range(min(prefetch, len(targets))):
                    inflight[i] = pool.submit(_read_het_layer_tensors_pread, targets[i][0].het_layer_path)
                for i, (qm, rexp, ffn) in enumerate(targets):
                    nxt = i + prefetch
                    if nxt < len(targets):
                        inflight[nxt] = pool.submit(_read_het_layer_tensors_pread, targets[nxt][0].het_layer_path)
                    preloaded = inflight.pop(i).result()
                    qm.load_het12b_layer_into_module(rexp, ffn_module=ffn, preloaded=preloaded)
                    del preloaded
        inner._het12b_layers_loaded = True

    def _patch_dsv4_classes_for_het12b() -> None:
        vp._patch_deepseek_v41_packed_e8_loader(only_if_loaded=False)
        for mod_name in ("vllm.models.deepseek_v41.nvidia.model", "vllm.models.deepseek_v4.nvidia.model"):
            mod = sys.modules.get(mod_name)
            if mod is None:
                continue
            mdl_cls = getattr(mod, "DeepseekV4Model", None)
            if mdl_cls is not None and not getattr(mdl_cls, "_het12b_load_patched", False):
                orig_mdl_load = mdl_cls.load_weights

                def _make_mdl_load(o_load):
                    def _het12b_mdl_load(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
                        filtered = ((k, v) for (k, v) in weights if not _is_overridden_dsv4_expert_weight(k))
                        return o_load(self, filtered)
                    return _het12b_mdl_load

                mdl_cls.load_weights = _make_mdl_load(orig_mdl_load)  # type: ignore[method-assign]
                mdl_cls._het12b_load_patched = True

            llm_cls = getattr(mod, "DeepseekV41LLMForCausalLM", None)
            if llm_cls is not None and not getattr(llm_cls, "_het12b_unused_patched", False):
                orig_unused = getattr(llm_cls, "is_unused_checkpoint_weight", None)

                def _make_unused(o_fn):
                    def _u(self, name: str) -> bool:
                        if _is_overridden_dsv4_expert_weight(name):
                            return True
                        return bool(o_fn(self, name)) if o_fn is not None else False
                    return _u

                llm_cls.is_unused_checkpoint_weight = _make_unused(orig_unused)
                orig_llm_load = llm_cls.load_weights

                def _make_llm_load(o_load):
                    def _het12b_llm_load(self, weights):
                        loaded = o_load(self, weights)
                        cpu_embed = vp._env_flag(("SUBFP4_CPU_EMBED",), default=False)
                        fp8_lm = vp._env_flag(("SUBFP4_FP8_LM_HEAD", "SUBFP4_FP8_SPINE"), default=False)
                        if cpu_embed:
                            mdl = getattr(self, "model", None)
                            emb = getattr(mdl, "embed_tokens", None) or getattr(mdl, "embed", None)
                            if emb is not None and hasattr(emb, "weight") and emb.weight is not None and not hasattr(emb, "_subfp4_cpu_weight"):
                                w_cpu = emb.weight.data.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().pin_memory()
                                uva_ok = vp._probe_uva_cpu_embedding(w_cpu)
                                emb._subfp4_cpu_weight = w_cpu
                                if uva_ok:
                                    emb.register_buffer("subfp4_cpu_host_ptr", torch.tensor([int(w_cpu.data_ptr())], dtype=torch.int64, device="cuda"))
                                if "weight" in emb._parameters:
                                    del emb._parameters["weight"]
                                emb.register_parameter("weight", None)
                                emb.quant_method = vp._SubFP4CPUEmbeddingMethod(w_cpu, use_uva=uva_ok)
                                if hasattr(emb, "use_fused_embedding"):
                                    emb.use_fused_embedding = False
                                torch.cuda.empty_cache()
                        if fp8_lm:
                            lm = getattr(self, "lm_head", None) or getattr(self, "head", None)
                            if lm is not None and hasattr(lm, "weight") and lm.weight is not None and not hasattr(lm, "subfp4_fp8_w"):
                                qm = vp._SubFP4FP8LMHeadMethod()
                                qm.process_weights_after_loading(lm)
                                lm.quant_method = qm
                        _load_het12b_layers_on_model(self)
                        return loaded
                    return _het12b_llm_load

                llm_cls.load_weights = _make_llm_load(orig_llm_load)  # type: ignore[method-assign]
                llm_cls._het12b_unused_patched = True

        for vl_mod_name, cls_names in (
            ("vllm.models.deepseek_v41.nvidia.vl_model", ("DeepseekV41ForCausalLM", "DeepseekV41VLForConditionalGeneration")),
            ("vllm.models.deepseek_v4.nvidia.vl_model", ("DeepseekV4ForCausalLM", "DeepseekV4VLForConditionalGeneration")),
        ):
            mod = sys.modules.get(vl_mod_name)
            if mod is None:
                continue
            for cname in cls_names:
                c = getattr(mod, cname, None)
                if c is not None and not getattr(c, "_het12b_unused_patched", False):
                    orig_u = getattr(c, "is_unused_checkpoint_weight", None)

                    def _make_u2(o_fn):
                        def _u2(self, name: str) -> bool:
                            if _is_overridden_dsv4_expert_weight(name):
                                return True
                            return bool(o_fn(self, name)) if o_fn is not None else False
                        return _u2

                    c.is_unused_checkpoint_weight = _make_u2(orig_u)
                    if hasattr(c, "load_weights"):
                        orig_vl_load = c.load_weights

                        def _make_vl_load(o_load):
                            def _vl_load(self, weights):
                                loaded = o_load(self, weights)
                                _load_het12b_layers_on_model(self)
                                return loaded
                            return _vl_load

                        c.load_weights = _make_vl_load(orig_vl_load)  # type: ignore[method-assign]
                    c._het12b_unused_patched = True

    orig_ensure = vp._ensure_loaded_model_patches

    def _het12b_ensure():
        orig_ensure()
        _patch_dsv4_classes_for_het12b()

    vp._ensure_loaded_model_patches = _het12b_ensure  # type: ignore[assignment]

    orig_tag = vp._subfp4_runtime_compile_tag

    def _het12b_tag() -> str:
        base = orig_tag()
        extra = f"het12b_{len(override_layers)}L"
        return f"{base}_{extra}" if base else extra

    vp._subfp4_runtime_compile_tag = _het12b_tag  # type: ignore[assignment]
    _patch_dsv4_classes_for_het12b()
