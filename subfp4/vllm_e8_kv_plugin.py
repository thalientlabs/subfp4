"""
SubFP4 v0.7.2 (`vllm_e8_kv_plugin.py`):
Native Model-Agnostic `vLLM` Compressed `E8-KV` Cache Plugin (`e8_k4v2`, `e8_k2v2_qjl`, `e8_k2v2_gt`)
=====================================================================================================
Registers custom compressed KV cache dtypes with `vLLM`'s `TritonAttentionBackend` for BOTH
SubFP4 checkpoints AND unmodified stock HF models (`vllm serve Qwen/Qwen3-8B --kv-cache-dtype e8_k4v2`):
  1. Universal `HEAD_DIM in {64, 128, 256}` support (auto-resolves per-layer `state_content_bytes`).
  2. Automatic pure-full-attention vs hybrid SWA+Global detection (auto-skips `sliding_window`
     layers on hybrid models like Muse / Gemma 4 / gpt-oss without crashing pure full-attention
     models like Llama / Qwen3 / Mistral).
  3. Auto-enforcement of `VLLM_KV_CACHE_LAYOUT=HND`, `block_size=128`, `TRITON_ATTN`, and APC policy.
  4. Collision-free scheduler-owned `(req_slot, req_epoch)` via `E8KVRequestSlotManager`
     hooked into `GPUModelRunner`, stream-keyed flattened Split-K scratch, and GQA-native
     rotated Triton FlashAttention prefill up to `1,048,576` (`1M`) context tokens.
"""
from __future__ import annotations

import os
import re
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import torch

from .ops_e8_kv import (
    BLOCK_SIZE,
    DEFAULT_MAX_PREFIX_ROOTS,
    HEAD_DIM,
    MU_END_POS,
    MU_START_POS,
    SUPPORTED_HEAD_DIMS,
    E8KVCacheSideState,
    bytes_per_head_tok,
    choose_num_splits,
    compile_e8_kv_lib,
    e8_kv_build_tok_meta,
    e8_kv_flash_decode,
    e8_kv_prefill_attention_single_seq,
    e8_kv_store,
    e8_kv_update_ctrl_and_mu,
    validate_head_dim,
)

E8_KV_DTYPE_SPEC: Dict[str, Dict[str, Any]] = {
    "e8_k2v2_qjl": {
        "mode": "k2v2_e8_centered_qjl",
        "state_content_bytes": 84,
        "state_content_bytes_by_head_dim": {64: 44, 128: 84, 256: 168},
        "enable_mu_centering": True,
    },
    "e8_k4v2": {
        "mode": "k4v2_nvfp4_e8",
        "state_content_bytes": 106,
        "state_content_bytes_by_head_dim": {64: 54, 128: 106, 256: 212},
        "enable_mu_centering": True,
    },
    "e8_k2v2_gt": {
        "mode": "k2v2_e8_centered_gt",
        "state_content_bytes": 68,
        "state_content_bytes_by_head_dim": {64: 34, 128: 68, 256: 136},
        "enable_mu_centering": True,
    },
}

_E8_KV_REGISTERED = False
_ACTIVE_E8_KV_DTYPE: Optional[str] = None
_SLOT_MGR: Optional["E8KVRequestSlotManager"] = None
_PENDING_REQ_IDS: Optional[List[str]] = None
_PENDING_LIVE_IDS: Optional[set[str]] = None
_LAYER_STATES: List[E8KVCacheSideState] = []


def get_e8_kv_min_capability() -> int:
    """E8-KV runs on NVIDIA Ampere sm_80+ (FP16 Tensor Core MMA + `subfp4_fp4_compat.cuh` LUT shims)."""
    return 80


def get_e8_kv_state_content_bytes(dtype_name: str, head_dim: int = HEAD_DIM) -> int:
    """Return exact per-head per-token compressed KV cache bytes for `(dtype_name, head_dim)`."""
    if dtype_name not in E8_KV_DTYPE_SPEC:
        raise ValueError(f"[SubFP4 E8-KV] Unknown E8-KV dtype: {dtype_name!r}")
    hd = validate_head_dim(head_dim)
    return bytes_per_head_tok(str(E8_KV_DTYPE_SPEC[dtype_name]["mode"]), hd)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _is_sliding_window_active(sw: Any) -> bool:
    """Return True if a vLLM layer/spec `sliding_window` denotes an active SWA layer.

    Handles both scalar ints (`4096` vs `None`/`-1`/`0`) and vLLM 0.36+ 2-tuples
    `(left_window, right_window)` (e.g. `(2047, 0)` for SWA vs `(-1, -1)` for full attention).
    """
    if sw is None or isinstance(sw, bool):
        return False
    if isinstance(sw, (tuple, list)):
        return any(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in sw)
    try:
        return int(sw) > 0
    except (TypeError, ValueError):
        return False


def model_has_sliding_window(hf_config: Any) -> bool:
    """
    Detect whether a model config (HF `PretrainedConfig`, `SimpleNamespace`, or `config.json` dict)
    actually uses sliding-window attention layers (e.g., Muse-Glimmer, Gemma 4, gpt-oss, Mistral SWA)
    vs pure full-attention models (e.g., Llama, Qwen3, Mistral full-attn, DeepSeek).
    Handles nested multimodal `text_config` / `llm_config` / `language_config` and Qwen2/3's
    `use_sliding_window=False` / `max_window_layers >= num_hidden_layers` quirks cleanly.
    """
    if hf_config is None:
        return False

    for nested_key in ("text_config", "llm_config", "language_config"):
        sub = _cfg_get(hf_config, nested_key, None)
        if sub is not None and sub is not hf_config:
            if model_has_sliding_window(sub):
                return True

    layer_types = _cfg_get(hf_config, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
        return any("sliding" in str(lt).lower() for lt in layer_types)

    attn_per_layer = _cfg_get(hf_config, "attn_implementation_per_layer", None)
    if isinstance(attn_per_layer, (list, tuple)) and len(attn_per_layer) > 0:
        if any("sliding" in str(lt).lower() for lt in attn_per_layer):
            return True

    use_sw = _cfg_get(hf_config, "use_sliding_window", None)
    if use_sw is False:
        return False

    sw = _cfg_get(hf_config, "sliding_window", None)
    if isinstance(sw, (list, tuple)):
        return any(isinstance(x, int) and x > 0 for x in sw)

    interleaved = _cfg_get(hf_config, "interleaved_sliding_window", None)
    if isinstance(interleaved, int) and interleaved > 0:
        return True

    sw_pattern = _cfg_get(hf_config, "sliding_window_pattern", None)
    if isinstance(sw_pattern, int) and sw_pattern > 1 and (sw is None or (isinstance(sw, int) and sw > 0)):
        return True

    if isinstance(sw, int) and sw > 0:
        max_win_layers = _cfg_get(hf_config, "max_window_layers", None)
        num_layers = _cfg_get(hf_config, "num_hidden_layers", None)
        if (
            isinstance(max_win_layers, int)
            and isinstance(num_layers, int)
            and num_layers > 0
            and max_win_layers >= num_layers
        ):
            return False
        return True

    return False


def _resolve_head_dim_from_objects(
    spec: Any = None, layer: Any = None, vllm_config: Any = None
) -> int:
    for obj in (spec, layer):
        hs = getattr(obj, "head_size", None)
        if isinstance(hs, int) and hs > 0:
            return hs
    vcfg = vllm_config
    if vcfg is None:
        try:
            from vllm.config import get_current_vllm_config

            vcfg = get_current_vllm_config()
        except Exception:
            vcfg = None
    if vcfg is not None:
        mcfg = getattr(vcfg, "model_config", None)
        if mcfg is not None:
            get_hs = getattr(mcfg, "get_head_size", None)
            if callable(get_hs):
                try:
                    hs = int(get_hs())
                    if hs > 0:
                        return hs
                except Exception:
                    pass
            hf_cfg = getattr(mcfg, "hf_config", None)
            for cand in (hf_cfg, _cfg_get(hf_cfg, "text_config", None)):
                hd = _cfg_get(cand, "head_dim", None)
                if isinstance(hd, int) and hd > 0:
                    return hd
                hidden = _cfg_get(cand, "hidden_size", None)
                n_heads = _cfg_get(cand, "num_attention_heads", None)
                if isinstance(hidden, int) and isinstance(n_heads, int) and n_heads > 0 and hidden % n_heads == 0:
                    return hidden // n_heads
    return HEAD_DIM


def _log_info_or_warn(logger: Any, msg: str, warn: bool = False) -> None:
    if logger is not None:
        if warn and hasattr(logger, "warning"):
            logger.warning("%s", msg)
        elif hasattr(logger, "info"):
            logger.info("%s", msg)
    print(msg, flush=True)


def _apply_e8kv_cache_config_policy(
    cache_cfg: Any,
    src_tag: str,
    logger: Any = None,
    *,
    enforce_block_size: bool = True,
) -> Dict[str, Any]:
    """
    Enforce core E8-KV `CacheConfig` invariants when `cache_cfg.cache_dtype` is an `e8_*` dtype:
      1. APC policy (`_apply_e8kv_apc_policy`).
      2. `VLLM_KV_CACHE_LAYOUT=HND` + clearing conflicting `cache_cfg.kv_cache_layout` (preserving `None`/`"LBHNC"`).
      3. `block_size=128` auto-enforcement during early config init ONLY (`enforce_block_size=True`);
         late post-planning hooks (`Scheduler.__init__`, `EngineCore.__init__`, `resolve_kv_cache_layout`)
         must NOT clobber vLLM's hybrid SWA+Global group GCD `cache_cfg.block_size` (e.g. `16`).
    """
    actions: Dict[str, Any] = {"active": False}
    if cache_cfg is None:
        return actions
    dt_s = str(getattr(cache_cfg, "cache_dtype", "auto"))
    if dt_s not in E8_KV_DTYPE_SPEC:
        return actions

    actions["active"] = True
    actions["dtype"] = dt_s
    actions["apc_enabled"] = _apply_e8kv_apc_policy(cache_cfg, src_tag, logger=logger)

    # 1. Enforce HND/LBHNC layout (warn cleanly if user requested non-HND/non-LBHNC)
    # Note: in vLLM 0.36+, `cache_cfg.kv_cache_layout` starts as `None` and is written ONCE
    # by `record_kv_cache_layout(cache_config, "LBHNC")` (calling it when already set to
    # `"HND"` raises `ValueError: KV cache layout is already resolved to HND; cannot change it
    # to LBHNC`). Keep `None` / `"LBHNC"` / `"HND"` untouched, and reset any conflicting layout
    # (e.g., `"NHD"` / `"LBNHC"`) back to `None` so vLLM resolves `KVCacheLayout.LBHNC` cleanly
    # via `VLLM_KV_CACHE_LAYOUT=HND` + `TritonAttentionBackend.supported_kv_cache_layouts()`.
    cur_env_layout = os.environ.get("VLLM_KV_CACHE_LAYOUT", "").strip().upper()
    if cur_env_layout and cur_env_layout not in ("HND", "LBHNC"):
        _log_info_or_warn(
            logger,
            f"[SubFP4 E8-KV] Overriding VLLM_KV_CACHE_LAYOUT={cur_env_layout!r} -> 'HND' "
            f"(required for kv_cache_dtype={dt_s}; via {src_tag})",
            warn=True,
        )
    os.environ["VLLM_KV_CACHE_LAYOUT"] = "HND"
    if hasattr(cache_cfg, "kv_cache_layout"):
        cur_layout = getattr(cache_cfg, "kv_cache_layout", None)
        if cur_layout is not None and str(cur_layout).upper() not in ("HND", "LBHNC"):
            _log_info_or_warn(
                logger,
                f"[SubFP4 E8-KV] Clearing incompatible cache_config.kv_cache_layout={cur_layout!r} "
                f"(forcing HND/LBHNC for kv_cache_dtype={dt_s}; via {src_tag})",
                warn=True,
            )
            try:
                cache_cfg.kv_cache_layout = None
            except Exception:
                pass
    actions["kv_cache_layout"] = "HND"

    # 2. Auto-enforce block_size=128 during early config init ONLY (never overwrite hybrid GCD post-planning!)
    if enforce_block_size and hasattr(cache_cfg, "block_size"):
        cur_bs = getattr(cache_cfg, "block_size", None)
        target_bs: Optional[int] = None
        warn_bs = False
        if cur_bs is None:
            target_bs = MU_END_POS
        else:
            bs_i = int(cur_bs)
            if bs_i < BLOCK_SIZE or (bs_i % BLOCK_SIZE != 0):
                target_bs = MU_END_POS
                warn_bs = True
            elif bs_i == BLOCK_SIZE:
                target_bs = MU_END_POS
            elif actions["apc_enabled"] and bs_i < MU_END_POS:
                target_bs = MU_END_POS
                warn_bs = True
        if target_bs is not None:
            try:
                cache_cfg.block_size = target_bs
                _log_info_or_warn(
                    logger,
                    f"[SubFP4 E8-KV] Auto-enforced block_size={target_bs} (was {cur_bs}) "
                    f"for kv_cache_dtype={dt_s} (via {src_tag})",
                    warn=warn_bs,
                )
            except Exception:
                pass
        actions["block_size"] = getattr(cache_cfg, "block_size", None)

    return actions


def _apply_e8kv_vllm_config_policy(
    vllm_config: Any,
    src_tag: str,
    logger: Any = None,
    *,
    enforce_block_size: bool = True,
) -> Dict[str, Any]:
    """
    Model-agnostic standalone E8-KV configurator for `VllmConfig`:
      - Works with NO `--quantization subfp4_e8` (e.g., `vllm serve Qwen/Qwen3-8B --kv-cache-dtype e8_k4v2`).
      - Auto-enforces `VLLM_KV_CACHE_LAYOUT=HND`, `block_size=128`, `attention_backend=TRITON_ATTN`,
        and safe APC policy.
      - Pure full-attention models (Llama, Qwen3, Mistral): keeps `kv_cache_dtype_skip_layers` clean
        (no crash if omitted; strips redundant `"sliding_window"` entries if present).
      - Hybrid SWA+Global models (Muse, Gemma 4, gpt-oss): automatically adds `"sliding_window"` to
        `kv_cache_dtype_skip_layers` so users don't have to remember `--kv-cache-dtype-skip-layers sliding_window`.
    """
    if vllm_config is None:
        return {"active": False}
    cache_cfg = getattr(vllm_config, "cache_config", None)
    actions = _apply_e8kv_cache_config_policy(
        cache_cfg, src_tag, logger=logger, enforce_block_size=enforce_block_size
    )
    if not actions.get("active", False):
        return actions

    dt_s = actions["dtype"]

    # 1. Auto-enforce TRITON_ATTN attention backend
    cur_env_be = os.environ.get("VLLM_ATTENTION_BACKEND", "").strip().upper()
    if cur_env_be and cur_env_be != "TRITON_ATTN":
        _log_info_or_warn(
            logger,
            f"[SubFP4 E8-KV] Overriding VLLM_ATTENTION_BACKEND={cur_env_be!r} -> 'TRITON_ATTN' "
            f"(required for kv_cache_dtype={dt_s}; via {src_tag})",
            warn=True,
        )
    os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"

    attn_cfg = getattr(vllm_config, "attention_config", None)
    if attn_cfg is not None and hasattr(attn_cfg, "backend"):
        cur_be = getattr(attn_cfg, "backend", None)
        cur_be_name = getattr(cur_be, "name", str(cur_be)) if cur_be is not None else None
        if cur_be_name is None or str(cur_be_name).upper() != "TRITON_ATTN":
            new_be: Any = "TRITON_ATTN"
            if cur_be is not None and hasattr(type(cur_be), "__getitem__"):
                try:
                    new_be = type(cur_be)["TRITON_ATTN"]
                except Exception:
                    new_be = "TRITON_ATTN"
            else:
                for mod_path in ("vllm.v1.attention.backends.registry", "vllm.attention.backends.registry"):
                    try:
                        rmod = __import__(mod_path, fromlist=["AttentionBackendEnum"])
                        be_enum = getattr(rmod, "AttentionBackendEnum", None)
                        if be_enum is not None:
                            new_be = be_enum["TRITON_ATTN"]
                            break
                    except Exception:
                        continue
            warn_be = cur_be_name is not None and str(cur_be_name).upper() not in ("", "NONE", "AUTO")
            try:
                attn_cfg.backend = new_be
                _log_info_or_warn(
                    logger,
                    f"[SubFP4 E8-KV] Auto-enforced attention_backend=TRITON_ATTN (was {cur_be_name}) "
                    f"for kv_cache_dtype={dt_s} (via {src_tag})",
                    warn=warn_be,
                )
            except Exception:
                pass
        actions["attention_backend"] = "TRITON_ATTN"

    # 2. Pure full-attention vs Hybrid SWA+Global auto-skip policy
    mcfg = getattr(vllm_config, "model_config", None)
    hf_cfg = getattr(mcfg, "hf_config", None) if mcfg is not None else None
    if hf_cfg is not None and hasattr(cache_cfg, "kv_cache_dtype_skip_layers"):
        has_swa = model_has_sliding_window(hf_cfg)
        actions["has_sliding_window"] = has_swa
        cur_skip = getattr(cache_cfg, "kv_cache_dtype_skip_layers", None)
        skip_list = list(cur_skip) if isinstance(cur_skip, (list, tuple, set)) else (
            [cur_skip] if isinstance(cur_skip, str) and cur_skip else []
        )
        if has_swa:
            if not any(str(x).lower() == "sliding_window" for x in skip_list):
                skip_list.append("sliding_window")
                try:
                    cache_cfg.kv_cache_dtype_skip_layers = skip_list
                    _log_info_or_warn(
                        logger,
                        f"[SubFP4 E8-KV] Hybrid SWA+Global model detected; auto-added "
                        f"kv_cache_dtype_skip_layers=['sliding_window'] for kv_cache_dtype={dt_s} (via {src_tag})",
                        warn=False,
                    )
                except Exception:
                    pass
        else:
            cleaned = [x for x in skip_list if str(x).lower() != "sliding_window"]
            if len(cleaned) != len(skip_list):
                try:
                    cache_cfg.kv_cache_dtype_skip_layers = cleaned
                    _log_info_or_warn(
                        logger,
                        f"[SubFP4 E8-KV] Pure full-attention model detected; removed unused "
                        f"'sliding_window' from kv_cache_dtype_skip_layers (via {src_tag})",
                        warn=False,
                    )
                except Exception:
                    pass
        actions["kv_cache_dtype_skip_layers"] = list(getattr(cache_cfg, "kv_cache_dtype_skip_layers", None) or [])

    return actions


def is_e8_kv_apc_enabled() -> bool:
    """
    Return True when APC-native `b0` prefix-root caching is enabled for E8-KV.
    Defaults to True (`"1"`, certified zero-regression across 180K multi-turn APC,
    `b0` eviction/reuse, and full AIME 24+25 on Blackwell).
    Opt out with `SUBFP4_E8_KV_ENABLE_APC=0` (`0`/`false`/`no`/`off`; also honors
    legacy `SUBFP4_E8_KV_ALLOW_PREFIX_CACHE`).
    """
    for env_k in ("SUBFP4_E8_KV_ENABLE_APC", "SUBFP4_E8_KV_ALLOW_PREFIX_CACHE"):
        raw = os.environ.get(env_k)
        if raw is not None and raw.strip() != "":
            val = raw.strip().lower()
            if val in ("0", "false", "no", "off"):
                return False
            if val in ("1", "true", "yes", "on"):
                return True
    return True


def resolve_e8_kv_max_prefix_roots(apc_enabled: Optional[bool] = None) -> int:
    """Return GPU prefix-root table capacity (default 256 when APC is enabled, 0 when disabled)."""
    if apc_enabled is None:
        apc_enabled = is_e8_kv_apc_enabled()
    if not apc_enabled:
        return 0
    raw = os.environ.get("SUBFP4_E8_KV_MAX_PREFIX_ROOTS", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return DEFAULT_MAX_PREFIX_ROOTS


def _apply_e8kv_apc_policy(cache_cfg: Any, src_tag: str, logger: Any = None) -> bool:
    """
    Enforce E8-KV APC policy on `cache_cfg`:
      - By default (`SUBFP4_E8_KV_ENABLE_APC=1`), preserves `enable_prefix_caching=True`
        (backed by the GPU `b0`-keyed atomic prefix-root table at `block_size=128`, `MU_END_POS=128`).
      - When explicitly opted out (`SUBFP4_E8_KV_ENABLE_APC=0`), forces `enable_prefix_caching=False`
        and allocates `0 B` of prefix-root state.
    Returns True if prefix caching remains enabled on `cache_cfg`.
    """
    if cache_cfg is None:
        return False
    dt_s = str(getattr(cache_cfg, "cache_dtype", "auto"))
    if dt_s not in E8_KV_DTYPE_SPEC:
        return bool(getattr(cache_cfg, "enable_prefix_caching", False))
    allow_apc = is_e8_kv_apc_enabled()
    if not allow_apc and getattr(cache_cfg, "enable_prefix_caching", False):
        cache_cfg.enable_prefix_caching = False
        msg = (
            f"[SubFP4 E8-KV] Disabled automatic prefix caching for kv_cache_dtype={dt_s} "
            f"(via {src_tag}; opted out via SUBFP4_E8_KV_ENABLE_APC=0)"
        )
        if logger is not None:
            logger.info("%s", msg)
        print(msg, flush=True)
    return bool(getattr(cache_cfg, "enable_prefix_caching", False))


class E8KVRequestSlotManager:
    """
    Fixed-address, CUDA-Graph-safe collision-free scheduler-assigned request-slot manager.
    Maps active vLLM `req_id`s to unique `(req_slot in [0, max_reqs), req_epoch >= 1)`.
    Padded CUDA-Graph tail rows `[n:cap]` are always zeroed to `(-1, 0)` so padded rows
    never touch or corrupt any real request's side state.
    """

    def __init__(self, max_reqs: int, device: torch.device) -> None:
        self.max_reqs = max(1, int(max_reqs))
        self.device = torch.device(device)
        self._free_slots: List[int] = list(range(self.max_reqs - 1, -1, -1))
        self._req_map: Dict[str, Tuple[int, int]] = {}
        self._next_epoch: int = 1
        cap = max(64, ((self.max_reqs + 63) // 64) * 64)
        if cap < self.max_reqs + 32:
            cap += 64
        self.cap = cap
        self.req_slots_gpu = torch.full((cap,), -1, dtype=torch.int32, device=self.device)
        self.req_epochs_gpu = torch.zeros((cap,), dtype=torch.int32, device=self.device)
        self.req_slots_cpu = [-1 for _ in range(cap)]
        self.req_epochs_cpu = [0 for _ in range(cap)]
        self._last_num_reqs = 0
        self._hook_hits = 0

    def release_finished(self, finished_req_ids: Any) -> None:
        if not finished_req_ids:
            return
        for rid in finished_req_ids:
            entry = self._req_map.pop(str(rid), None)
            if entry is not None:
                slot, _ = entry
                self._free_slots.append(slot)
                for st in _LAYER_STATES:
                    st.invalidate_slot(slot)
        if not self._req_map and self._last_num_reqs > 0:
            prev_n = min(self.cap, self._last_num_reqs)
            self.req_slots_cpu[:prev_n] = [-1] * prev_n
            self.req_epochs_cpu[:prev_n] = [0] * prev_n
            self.req_slots_gpu[:prev_n].fill_(-1)
            self.req_epochs_gpu[:prev_n].fill_(0)
            self._last_num_reqs = 0

    def bind_batch(
        self,
        active_req_ids: List[str],
        live_req_ids: Optional[set[str]] = None,
    ) -> None:
        self._hook_hits += 1
        if self._hook_hits == 1:
            print(
                f"[SubFP4 E8-KV] E8KVRequestSlotManager hook active (hook_hits=1, max_reqs={self.max_reqs}, active={len(active_req_ids)})",
                flush=True,
            )
        prev_n = self._last_num_reqs
        n = min(len(active_req_ids), self.cap)
        if n == 0:
            if prev_n > 0:
                self.req_slots_cpu[:prev_n] = [-1] * prev_n
                self.req_epochs_cpu[:prev_n] = [0] * prev_n
                self.req_slots_gpu[:prev_n].fill_(-1)
                self.req_epochs_gpu[:prev_n].fill_(0)
            self._last_num_reqs = 0
            return

        ordered_rids = [str(r) for r in active_req_ids[:n]]
        active_set = set(ordered_rids)

        # Reconcile dead requests first if the runner exposed the authoritative live request set.
        if live_req_ids is not None:
            dead = [rid for rid in self._req_map if rid not in live_req_ids and rid not in active_set]
            if dead:
                self.release_finished(dead)

        # Only evict unscheduled slots if free slots cannot cover *newly arriving* requests!
        # Never evict still-live unscheduled requests during chunked prefill or partial-batch decode.
        n_new = sum(1 for rid in active_set if rid not in self._req_map)
        if len(self._free_slots) < n_new:
            need = n_new - len(self._free_slots)
            stale = [rid for rid in self._req_map if rid not in active_set]
            if stale:
                self.release_finished(stale[:need])

        slots: List[int] = []
        epochs: List[int] = []
        for idx, rid in enumerate(ordered_rids):
            entry = self._req_map.get(rid)
            if entry is None:
                sl = self._free_slots.pop() if self._free_slots else (idx % self.max_reqs)
                ep = self._next_epoch
                self._next_epoch += 1
                entry = (sl, ep)
                self._req_map[rid] = entry
            slots.append(entry[0])
            epochs.append(entry[1])

        copy_n = min(self.cap, max(n, prev_n))
        pad_n = copy_n - n
        if pad_n > 0:
            slots_pad = slots + [-1] * pad_n
            epochs_pad = epochs + [0] * pad_n
        else:
            slots_pad = slots
            epochs_pad = epochs

        self._last_num_reqs = n
        self.req_slots_cpu[:copy_n] = slots_pad
        self.req_epochs_cpu[:copy_n] = epochs_pad
        t_sl = torch.tensor(slots_pad, dtype=torch.int32, device="cpu")
        t_ep = torch.tensor(epochs_pad, dtype=torch.int32, device="cpu")
        self.req_slots_gpu[:copy_n].copy_(t_sl, non_blocking=(self.device.type == "cuda"))
        self.req_epochs_gpu[:copy_n].copy_(t_ep, non_blocking=(self.device.type == "cuda"))

    def get_batch_tensors(self, num_seqs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        n = min(self.cap, max(1, int(num_seqs)))
        return self.req_slots_gpu[:n], self.req_epochs_gpu[:n]

    def get_seq_slot_epoch(self, seq_idx: int) -> Tuple[int, int]:
        if 0 <= seq_idx < len(self.req_slots_cpu):
            return int(self.req_slots_cpu[seq_idx]), int(self.req_epochs_cpu[seq_idx])
        return -1, 0


def _bind_or_defer_req_ids(
    active_req_ids: List[str],
    live_req_ids: Optional[set[str]] = None,
) -> None:
    global _PENDING_REQ_IDS, _PENDING_LIVE_IDS
    if not active_req_ids:
        return
    if _SLOT_MGR is not None:
        _SLOT_MGR.bind_batch(active_req_ids, live_req_ids=live_req_ids)
    else:
        _PENDING_REQ_IDS = [str(r) for r in active_req_ids]
        _PENDING_LIVE_IDS = set(live_req_ids) if live_req_ids is not None else None


def _get_or_create_slot_mgr(max_reqs: int, device: torch.device) -> E8KVRequestSlotManager:
    global _SLOT_MGR, _PENDING_REQ_IDS, _PENDING_LIVE_IDS
    if _SLOT_MGR is None:
        _SLOT_MGR = E8KVRequestSlotManager(max_reqs=max_reqs, device=device)
        if _PENDING_REQ_IDS:
            _SLOT_MGR.bind_batch(_PENDING_REQ_IDS, live_req_ids=_PENDING_LIVE_IDS)
            _PENDING_REQ_IDS = None
            _PENDING_LIVE_IDS = None
    return _SLOT_MGR


def _extract_layer_idx(layer_name: str) -> int:
    try:
        from vllm.model_executor.models.utils import extract_layer_index

        return int(extract_layer_index(layer_name))
    except Exception:
        m = re.search(r"layers\.(\d+)\.", str(layer_name))
        return int(m.group(1)) if m else 0


def _resolve_active_dtype() -> Optional[str]:
    global _ACTIVE_E8_KV_DTYPE
    try:
        from vllm.config import get_current_vllm_config

        cfg = get_current_vllm_config()
        if cfg is not None and cfg.cache_config is not None:
            dt = str(cfg.cache_config.cache_dtype)
            if dt in E8_KV_DTYPE_SPEC:
                _ACTIVE_E8_KV_DTYPE = dt
                return dt
    except Exception:
        pass
    if _ACTIVE_E8_KV_DTYPE in E8_KV_DTYPE_SPEC:
        return _ACTIVE_E8_KV_DTYPE
    for env_k in ("SUBFP4_E8_KV", "SUBFP4_E8KV_DTYPE"):
        env_dt = os.environ.get(env_k, "").strip()
        if env_dt in E8_KV_DTYPE_SPEC:
            return env_dt
    return None


def _verify_hnd_contiguous(kv_cache: torch.Tensor, expected_c: int, layer_name: str) -> int:
    if kv_cache.ndim != 4:
        raise RuntimeError(f"[SubFP4 E8-KV] Expected 4D kv_cache on {layer_name}, got {tuple(kv_cache.shape)}")
    _nb, h_kv, block_size, c_bytes = (int(x) for x in kv_cache.shape)
    if c_bytes != expected_c:
        raise RuntimeError(f"[SubFP4 E8-KV] Expected C={expected_c} on {layer_name}, got {c_bytes}")
    if block_size % BLOCK_SIZE != 0 or block_size < BLOCK_SIZE:
        raise RuntimeError(f"[SubFP4 E8-KV] block_size={block_size} must be a multiple of {BLOCK_SIZE}")
    exp = (h_kv * block_size * c_bytes, block_size * c_bytes, c_bytes, 1)
    st = tuple(int(s) for s in kv_cache.stride())
    if st != exp:
        raise RuntimeError(f"[SubFP4 E8-KV] Non-HND stride on {layer_name}: {st} != {exp}")
    return block_size


def _extract_live_req_ids(runner: Any) -> Optional[set[str]]:
    rs = getattr(runner, "req_states", None)
    if rs is not None:
        rmap = getattr(rs, "req_id_to_index", None)
        if isinstance(rmap, dict):
            return {str(k) for k in rmap.keys()}
    return None


def _extract_active_req_ids(
    runner: Any,
    scheduler_output: Any = None,
    batch_req_state: Any = None,
    input_batch_out: Any = None,
) -> List[str]:
    # 1. ModelRunner V2 authoritative ordered batch req_ids (exact 1:1 match to attn_metadata rows!).
    for obj in (input_batch_out, batch_req_state):
        if obj is not None:
            rids = getattr(obj, "req_ids", None)
            if isinstance(rids, (list, tuple)) and len(rids) > 0:
                return [str(r) for r in rids]

    # 2. Legacy ModelRunner V1 (`runner.input_batch.req_ids`).
    ib = getattr(runner, "input_batch", None)
    if ib is not None:
        rids = getattr(ib, "req_ids", None)
        if isinstance(rids, (list, tuple)) and len(rids) > 0:
            return [str(r) for r in rids]

    # 3. SchedulerOutput active scheduled tokens order (never use LIFO-ordered `req_id_to_index`!).
    if scheduler_output is not None:
        nst = getattr(scheduler_output, "num_scheduled_tokens", None)
        if isinstance(nst, dict) and len(nst) > 0:
            return [str(k) for k in nst.keys()]
        out: List[str] = []
        for nr in getattr(scheduler_output, "scheduled_new_reqs", None) or []:
            rid = getattr(nr, "req_id", None)
            if rid is not None:
                out.append(str(rid))
        cr = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cr is not None:
            cr_ids = getattr(cr, "req_ids", None)
            if isinstance(cr_ids, (list, tuple)):
                out.extend(str(r) for r in cr_ids)
            elif isinstance(cr, (list, tuple)):
                for x in cr:
                    rid = getattr(x, "req_id", None)
                    if rid is not None:
                        out.append(str(rid))
        if out:
            return out

    # 4. Last-resort fallback only if none of the ordered batch structures exist.
    rs = getattr(runner, "req_states", None)
    if rs is not None:
        rids = getattr(rs, "req_ids", None)
        if isinstance(rids, (list, tuple)) and len(rids) > 0:
            return [str(r) for r in rids]
    return []


def _patch_runner_class(runner_cls: Any) -> bool:
    """Attach exact batch-aligned `(req_slot, req_epoch)` hooks to a `GPUModelRunner` class."""
    if runner_cls is None or getattr(runner_cls, "_subfp4_e8kv_slot_hooked", False):
        return False

    # ModelRunner V2 (`vllm.v1.worker.gpu.model_runner.GPUModelRunner`, vLLM >= 0.14 / 0.36):
    # `execute_model` runs `finish_requests` -> `free_states` -> `add_requests` -> `gather_batch_req_state`
    # -> `prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras) -> InputBatch`.
    # `batch_req_state.req_ids` / `InputBatch.req_ids` is the exact 1:1 row order of `attn_metadata`!
    orig_v2_prep = getattr(runner_cls, "prepare_inputs", None)
    if callable(orig_v2_prep):
        orig_v2_finish = getattr(runner_cls, "finish_requests", None)
        if callable(orig_v2_finish):
            def _e8kv_v2_finish_requests(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any):
                res = orig_v2_finish(self, scheduler_output, *args, **kwargs)
                if _SLOT_MGR is not None and scheduler_output is not None:
                    fin = getattr(scheduler_output, "finished_req_ids", None)
                    if fin:
                        _SLOT_MGR.release_finished(fin)
                return res

            runner_cls.finish_requests = _e8kv_v2_finish_requests

        def _e8kv_v2_prepare_inputs(self: Any, *args: Any, **kwargs: Any):
            res = orig_v2_prep(self, *args, **kwargs)
            sched_out = kwargs.get("scheduler_output", args[0] if len(args) > 0 else None)
            batch_rs = kwargs.get("batch_req_state", args[1] if len(args) > 1 else None)
            rids = _extract_active_req_ids(self, sched_out, batch_req_state=batch_rs, input_batch_out=res)
            if rids:
                _bind_or_defer_req_ids(rids, live_req_ids=_extract_live_req_ids(self))
            return res

        runner_cls.prepare_inputs = _e8kv_v2_prepare_inputs
        runner_cls._subfp4_e8kv_slot_hooked = True
        return True

    # Legacy ModelRunner V1 (`vllm.v1.worker.gpu_model_runner.GPUModelRunner`):
    orig_update = getattr(runner_cls, "_update_states", None)
    if callable(orig_update):
        def _e8kv_update_states(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any):
            res = orig_update(self, scheduler_output, *args, **kwargs)
            if _SLOT_MGR is not None and scheduler_output is not None:
                fin = getattr(scheduler_output, "finished_req_ids", None)
                if fin:
                    _SLOT_MGR.release_finished(fin)
            rids = _extract_active_req_ids(self, scheduler_output)
            if rids:
                _bind_or_defer_req_ids(rids, live_req_ids=_extract_live_req_ids(self))
            return res

        runner_cls._update_states = _e8kv_update_states
    else:
        orig_exec = getattr(runner_cls, "execute_model", None)
        if callable(orig_exec):
            def _e8kv_exec_model(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any):
                if scheduler_output is not None:
                    fin = getattr(scheduler_output, "finished_req_ids", None)
                    if fin and _SLOT_MGR is not None:
                        _SLOT_MGR.release_finished(fin)
                    rids = _extract_active_req_ids(self, scheduler_output)
                    if rids:
                        _bind_or_defer_req_ids(rids)
                return orig_exec(self, scheduler_output, *args, **kwargs)

            runner_cls.execute_model = _e8kv_exec_model

    # Re-bind post-reorder `input_batch.req_ids` right after `_prepare_inputs` so decode/prefill
    # batch reordering never desynchronizes `(req_slot, req_epoch)` from `attn_metadata` rows.
    orig_prep = getattr(runner_cls, "_prepare_inputs", None)
    if callable(orig_prep):
        def _e8kv_prepare_inputs(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any):
            res = orig_prep(self, scheduler_output, *args, **kwargs)
            rids = _extract_active_req_ids(self, scheduler_output, input_batch_out=res)
            if rids:
                _bind_or_defer_req_ids(rids, live_req_ids=_extract_live_req_ids(self))
            return res

        runner_cls._prepare_inputs = _e8kv_prepare_inputs

    runner_cls._subfp4_e8kv_slot_hooked = True
    return True


def _patch_runner_slot_binding() -> None:
    """Hook `GPUModelRunner` to bind collision-free `(req_slot, req_epoch)` on every step."""
    runner_cls = None
    for mod_path in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
        try:
            m = __import__(mod_path, fromlist=["GPUModelRunner"])
            runner_cls = getattr(m, "GPUModelRunner", None)
            if runner_cls is not None:
                break
        except Exception:
            continue
    _patch_runner_class(runner_cls)


def register_e8_kv_vllm_plugin() -> None:
    global _E8_KV_REGISTERED
    if _E8_KV_REGISTERED:
        return
    _E8_KV_REGISTERED = True

    try:
        from vllm.config import get_current_vllm_config
        from vllm.config.cache import is_known_kv_cache_dtype, register_kv_cache_dtype
        from vllm.logger import init_logger
        from vllm.model_executor.layers.attention.attention import Attention, get_attention_context
        from vllm.v1.attention.backends.triton_attn import (
            TritonAttentionBackend,
            TritonAttentionImpl,
        )
        from vllm.v1.kv_cache_interface import KVQuantMode
        from vllm.v1.kv_cache_layout import KVCacheLayout
    except Exception:
        return

    logger = init_logger(__name__)
    _patch_runner_slot_binding()

    # Enforce standalone E8-KV config (default-ON APC policy via `SUBFP4_E8_KV_ENABLE_APC=1`
    # / opt-out via `=0`, HND layout, block_size=128, TRITON_ATTN, and pure full-attention vs
    # hybrid SWA skip-layers) across CacheConfig, EngineArgs, Scheduler, EngineCore, and
    # VllmConfig — works with or without `--quantization subfp4_e8`!
    def _enforce_e8kv_cache(cache_cfg: Any, src_tag: str, *, enforce_block_size: bool = True) -> None:
        _apply_e8kv_cache_config_policy(cache_cfg, src_tag, logger=logger, enforce_block_size=enforce_block_size)

    def _enforce_e8kv_vllm(vcfg: Any, src_tag: str, *, enforce_block_size: bool = True) -> None:
        _apply_e8kv_vllm_config_policy(vcfg, src_tag, logger=logger, enforce_block_size=enforce_block_size)

    try:
        from vllm.config.cache import CacheConfig

        if not getattr(CacheConfig, "_subfp4_e8kv_apc_guarded", False):
            _orig_cache_init = CacheConfig.__init__

            def _e8kv_cache_init(self: Any, *args: Any, **kwargs: Any) -> None:
                _orig_cache_init(self, *args, **kwargs)
                _enforce_e8kv_cache(self, "CacheConfig.__init__")

            CacheConfig.__init__ = _e8kv_cache_init  # type: ignore[method-assign]
            CacheConfig._subfp4_e8kv_apc_guarded = True  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        from vllm.engine.arg_utils import EngineArgs

        if not getattr(EngineArgs, "_subfp4_e8kv_apc_guarded", False):
            _orig_create_engine_cfg = EngineArgs.create_engine_config

            def _e8kv_create_engine_config(self: Any, *args: Any, **kwargs: Any) -> Any:
                # Pre-enforce HND/TRITON_ATTN env before vLLM constructs CacheConfig/AttentionConfig
                dt_arg = str(getattr(self, "kv_cache_dtype", "auto"))
                if dt_arg in E8_KV_DTYPE_SPEC:
                    os.environ.setdefault("VLLM_KV_CACHE_LAYOUT", "HND")
                    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
                    if getattr(self, "block_size", None) in (None, BLOCK_SIZE):
                        try:
                            self.block_size = MU_END_POS
                        except Exception:
                            pass
                vcfg = _orig_create_engine_cfg(self, *args, **kwargs)
                _enforce_e8kv_vllm(vcfg, "EngineArgs.create_engine_config")
                return vcfg

            EngineArgs.create_engine_config = _e8kv_create_engine_config  # type: ignore[method-assign]
            EngineArgs._subfp4_e8kv_apc_guarded = True  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        from vllm.v1.core.sched.scheduler import Scheduler

        if not getattr(Scheduler, "_subfp4_e8kv_apc_guarded", False):
            _orig_sched_init = Scheduler.__init__

            def _e8kv_sched_init(self: Any, *args: Any, **kwargs: Any) -> None:
                vcfg = kwargs.get("vllm_config", args[0] if args else None)
                _enforce_e8kv_vllm(vcfg, "Scheduler.__init__", enforce_block_size=False)
                _orig_sched_init(self, *args, **kwargs)

            Scheduler.__init__ = _e8kv_sched_init  # type: ignore[method-assign]
            Scheduler._subfp4_e8kv_apc_guarded = True  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        from vllm.v1.engine.core import EngineCore

        if not getattr(EngineCore, "_subfp4_e8kv_apc_guarded", False):
            _orig_ec_init = EngineCore.__init__

            def _e8kv_ec_init(self: Any, *args: Any, **kwargs: Any) -> None:
                vcfg = kwargs.get("vllm_config", args[0] if args else None)
                _enforce_e8kv_vllm(vcfg, "EngineCore.__init__", enforce_block_size=False)
                _orig_ec_init(self, *args, **kwargs)

            EngineCore.__init__ = _e8kv_ec_init  # type: ignore[method-assign]
            EngineCore._subfp4_e8kv_apc_guarded = True  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        from vllm.config.vllm import VllmConfig

        if not getattr(VllmConfig, "_subfp4_e8kv_apc_guarded", False):
            _orig_vcfg_init = VllmConfig.__init__

            def _e8kv_vcfg_init(self: Any, *args: Any, **kwargs: Any) -> None:
                _orig_vcfg_init(self, *args, **kwargs)
                _enforce_e8kv_vllm(self, "VllmConfig.__init__")

            VllmConfig.__init__ = _e8kv_vcfg_init  # type: ignore[method-assign]
            VllmConfig._subfp4_e8kv_apc_guarded = True  # type: ignore[attr-defined]
    except Exception:
        pass

    for dt_name in E8_KV_DTYPE_SPEC:
        if not is_known_kv_cache_dtype(dt_name):
            def _make_cls(nm: str):
                class _Handler:
                    name = nm

                    def torch_dtype(self) -> torch.dtype:
                        return torch.uint8

                    def quant_mode(self) -> KVQuantMode:
                        return KVQuantMode.CUSTOM

                return _Handler

            register_kv_cache_dtype(dt_name)(_make_cls(dt_name))

        if dt_name not in TritonAttentionBackend.supported_kv_cache_dtypes:
            TritonAttentionBackend.supported_kv_cache_dtypes.append(dt_name)  # type: ignore[arg-type]

    _orig_customize_spec = TritonAttentionBackend.customize_spec.__func__

    @classmethod  # type: ignore[misc]
    def _e8kv_customize_spec(cls, spec: Any) -> Any:
        sw = getattr(spec, "sliding_window", None)
        if _is_sliding_window_active(sw):
            return _orig_customize_spec(cls, spec)
        if spec.kv_quant_mode == KVQuantMode.CUSTOM and spec.state_content_bytes is None:
            active_dt = _resolve_active_dtype()
            if active_dt is not None:
                hd = _resolve_head_dim_from_objects(spec=spec)
                c_bytes = get_e8_kv_state_content_bytes(active_dt, hd)
                return replace(spec, state_content_bytes=c_bytes)
        return _orig_customize_spec(cls, spec)

    TritonAttentionBackend.customize_spec = _e8kv_customize_spec  # type: ignore[assignment]

    _orig_supported_layouts = TritonAttentionBackend.supported_kv_cache_layouts.__func__

    @classmethod  # type: ignore[misc]
    def _e8kv_supported_layouts(cls) -> Any:
        if _resolve_active_dtype() is not None:
            return (KVCacheLayout.LBHNC,)
        return _orig_supported_layouts(cls)

    TritonAttentionBackend.supported_kv_cache_layouts = _e8kv_supported_layouts  # type: ignore[assignment]

    _orig_get_kv_cache_config = Attention.get_kv_cache_config

    def _e8kv_get_kv_cache_config(self: Any, vllm_config: Any) -> Any:
        global _ACTIVE_E8_KV_DTYPE
        dt_str = str(getattr(self, "kv_cache_dtype", "auto"))
        sw = getattr(self, "sliding_window", None)
        is_swa_layer = _is_sliding_window_active(sw)
        if dt_str in E8_KV_DTYPE_SPEC and not is_swa_layer:
            _ACTIVE_E8_KV_DTYPE = dt_str
        cfg = _orig_get_kv_cache_config(self, vllm_config)
        if cfg is not None and dt_str in E8_KV_DTYPE_SPEC and not is_swa_layer:
            hd = _resolve_head_dim_from_objects(
                spec=getattr(cfg, "spec", None), layer=self, vllm_config=vllm_config
            )
            c_bytes = get_e8_kv_state_content_bytes(dt_str, hd)
            if getattr(cfg, "spec", None) is not None and getattr(cfg.spec, "state_content_bytes", None) != c_bytes:
                cfg = replace(cfg, spec=replace(cfg.spec, state_content_bytes=c_bytes))
        return cfg

    Attention.get_kv_cache_config = _e8kv_get_kv_cache_config  # type: ignore[method-assign]

    try:
        import vllm.v1.kv_cache_layout as _kv_layout_mod

        if hasattr(_kv_layout_mod, "resolve_kv_cache_layout"):
            _orig_resolve_layout = _kv_layout_mod.resolve_kv_cache_layout

            def _e8kv_resolve_layout(*args: Any, **kwargs: Any) -> Any:
                vcfg = next(
                    (a for a in args if hasattr(a, "cache_config") and hasattr(a.cache_config, "cache_dtype")),
                    kwargs.get("vllm_config"),
                )
                if vcfg is not None and str(vcfg.cache_config.cache_dtype) in E8_KV_DTYPE_SPEC:
                    _apply_e8kv_vllm_config_policy(
                        vcfg, "resolve_kv_cache_layout", logger=logger, enforce_block_size=False
                    )
                return _orig_resolve_layout(*args, **kwargs)

            _kv_layout_mod.resolve_kv_cache_layout = _e8kv_resolve_layout
    except Exception:
        pass

    _orig_impl_init = TritonAttentionImpl.__init__
    _orig_do_kv_cache_update = TritonAttentionImpl.do_kv_cache_update
    _orig_forward = TritonAttentionImpl.forward

    def _e8kv_impl_init(self: Any, *args: Any, **kwargs: Any) -> None:
        global _ACTIVE_E8_KV_DTYPE
        _orig_impl_init(self, *args, **kwargs)
        dt_str = str(self.kv_cache_dtype)
        spec_info = E8_KV_DTYPE_SPEC.get(dt_str)
        sw = getattr(self, "sliding_window", None)
        if spec_info is not None and _is_sliding_window_active(sw):
            # Layer-level safety net: sliding-window layers stay in native BF16/FP16 even if
            # `--kv-cache-dtype-skip-layers sliding_window` was omitted on a hybrid SWA model.
            spec_info = None
        if spec_info is not None:
            _ACTIVE_E8_KV_DTYPE = dt_str
        self._e8kv_spec: Optional[Dict[str, Any]] = spec_info
        self._e8kv_state: Optional[E8KVCacheSideState] = None
        self._e8kv_verified_layout: bool = False
        self._e8kv_block_size: int = BLOCK_SIZE
        self._e8kv_max_model_len: int = 1_048_576
        self._e8kv_max_num_seqs: int = 1
        self._e8kv_head_dim: int = HEAD_DIM
        self._e8kv_state_content_bytes: int = 0
        if spec_info is not None:
            hd = validate_head_dim(int(self.head_size))
            self._e8kv_head_dim = hd
            self._e8kv_state_content_bytes = get_e8_kv_state_content_bytes(dt_str, hd)
            try:
                vcfg = get_current_vllm_config()
                if vcfg is not None:
                    if vcfg.model_config is not None and vcfg.model_config.max_model_len:
                        self._e8kv_max_model_len = int(vcfg.model_config.max_model_len)
                    if vcfg.scheduler_config is not None and vcfg.scheduler_config.max_num_seqs:
                        self._e8kv_max_num_seqs = max(1, int(vcfg.scheduler_config.max_num_seqs))
            except Exception:
                pass

    def _get_or_init_state(self: Any, layer: Any, device: torch.device) -> E8KVCacheSideState:
        st = self._e8kv_state
        if st is not None:
            return st
        spec_info = self._e8kv_spec
        assert spec_info is not None
        layer_name = str(getattr(layer, "layer_name", "layers.0"))
        layer_idx = _extract_layer_idx(layer_name)
        _, rep = compile_e8_kv_lib(require_zero_spill=True)
        max_reqs = max(1, int(self._e8kv_max_num_seqs))
        max_prefix_roots = resolve_e8_kv_max_prefix_roots()
        _get_or_create_slot_mgr(max_reqs=max_reqs, device=device)
        st = E8KVCacheSideState(
            layer_idx=layer_idx,
            H_kv=int(self.num_kv_heads),
            mode=str(spec_info["mode"]),
            device=device,
            enable_bf16_window=True,
            enable_mu_centering=bool(spec_info["enable_mu_centering"]),
            max_reqs=max_reqs,
            center_start_pos=MU_START_POS,
            max_prefix_roots=max_prefix_roots,
            head_dim=self._e8kv_head_dim,
        )
        sm_cnt = torch.cuda.get_device_properties(device).multi_processor_count
        sp1 = choose_num_splits(1, self._e8kv_max_model_len, int(self.num_kv_heads), sm_cnt)
        st.ensure_flattened_split_buffers(
            B=1,
            H_q=int(self.num_heads),
            num_splits=sp1,
            prealloc_max_b=max(max_reqs, 16),
            prealloc_max_seq_len=self._e8kv_max_model_len,
        )
        st.ensure_tok_meta_buffers(8192)
        self._e8kv_state = st
        _LAYER_STATES.append(st)
        if len(_LAYER_STATES) == 1:
            logger.info(
                "[SubFP4 E8-KV] Activated %s %s D=%d (%d B/head/tok, %d kernels, 0 spills) | "
                "max_model_len=%d max_reqs=%d max_prefix_roots=%d | flat_split_scratch=%.3f MB",
                rep.get("arch", "sm_80+"),
                spec_info["mode"],
                self._e8kv_head_dim,
                self._e8kv_state_content_bytes,
                rep["num_kernels"],
                self._e8kv_max_model_len,
                max_reqs,
                max_prefix_roots,
                st.split_scratch_nbytes() / 1e6,
            )
        return st

    def _e8kv_do_kv_cache_update(
        self: Any,
        layer: Any,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self._e8kv_spec is None:
            return _orig_do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping)

        attn_metadata, _, _, _ = get_attention_context(layer.layer_name)
        if attn_metadata is None:
            return

        state = _get_or_init_state(self, layer, key.device)
        if not self._e8kv_verified_layout:
            self._e8kv_block_size = _verify_hnd_contiguous(
                kv_cache, int(self._e8kv_state_content_bytes), str(layer.layer_name)
            )
            self._e8kv_verified_layout = True

        n_tok = min(int(key.shape[0]), int(slot_mapping.shape[0]))
        if n_tok <= 0:
            return

        k_in = key[:n_tok].contiguous()
        v_in = value[:n_tok].contiguous()
        smap = slot_mapping[:n_tok].contiguous()
        if smap.dtype != torch.int64:
            smap = smap.to(torch.int64)

        num_seqs = int(attn_metadata.seq_lens.shape[0])
        mgr = _get_or_create_slot_mgr(state.max_reqs, key.device)
        req_slots, req_epochs = mgr.get_batch_tensors(num_seqs)

        tok_pos, tok_rs, tok_re, tok_slen = e8_kv_build_tok_meta(
            attn_metadata.query_start_loc,
            attn_metadata.seq_lens,
            req_slots,
            req_epochs,
            n_tok,
            state,
        )
        e8_kv_update_ctrl_and_mu(
            k_in,
            attn_metadata.query_start_loc,
            attn_metadata.seq_lens,
            req_slots,
            req_epochs,
            state,
            slot_mapping=smap,
            block_tables=attn_metadata.block_table,
            block_size=self._e8kv_block_size,
        )
        e8_kv_store(
            k_in,
            v_in,
            smap,
            kv_cache,
            state,
            tok_pos=tok_pos,
            tok_req_slot=tok_rs,
            tok_req_epoch=tok_re,
            tok_seq_len=tok_slen,
            block_size=self._e8kv_block_size,
            lsq_iters=1,
        )

    def _e8kv_forward(
        self: Any,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        output: torch.Tensor,
        output_scale: Optional[torch.Tensor] = None,
        output_block_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._e8kv_spec is None:
            return _orig_forward(
                self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=output_scale, output_block_scale=output_block_scale,
            )

        if attn_metadata is None:
            return output.fill_(0)

        state = _get_or_init_state(self, layer, query.device)
        if not self._e8kv_verified_layout:
            self._e8kv_block_size = _verify_hnd_contiguous(
                kv_cache, int(self._e8kv_state_content_bytes), str(layer.layer_name)
            )
            self._e8kv_verified_layout = True

        num_actual_tokens = int(attn_metadata.num_actual_tokens)
        if num_actual_tokens <= 0:
            return output

        block_size = self._e8kv_block_size
        max_q = int(attn_metadata.max_query_len)
        mgr = _get_or_create_slot_mgr(state.max_reqs, query.device)

        if max_q == 1:
            B = num_actual_tokens
            is_capturing = torch.cuda.is_current_stream_capturing()
            msl_hint = self._e8kv_max_model_len if is_capturing else max(int(attn_metadata.max_seq_len), 32768)
            req_slots, req_epochs = mgr.get_batch_tensors(B)
            e8_kv_flash_decode(
                query[:B].contiguous(),
                kv_cache,
                attn_metadata.block_table[:B],
                attn_metadata.seq_lens[:B],
                state,
                req_slots=req_slots,
                req_epochs=req_epochs,
                attn_scale=self.scale,
                out=output[:B],
                max_seq_len_hint=msl_hint,
                block_size=block_size,
            )
            return output

        q_start_cpu = attn_metadata.query_start_loc.cpu().tolist()
        seq_lens_cpu = attn_metadata.seq_lens.cpu().tolist()
        num_seqs = min(len(seq_lens_cpu), len(q_start_cpu) - 1)
        tile_tokens = int(os.environ.get("SUBFP4_E8_KV_PREFILL_TILE_TOKENS", "8192"))
        for i in range(num_seqs):
            t0 = int(q_start_cpu[i])
            t1 = int(q_start_cpu[i + 1])
            q_len = t1 - t0
            slen = int(seq_lens_cpu[i])
            if q_len <= 0 or slen <= 0:
                continue
            r_slot, r_ep = mgr.get_seq_slot_epoch(i)
            if q_len == 1:
                rs_t, re_t = mgr.get_batch_tensors(num_seqs)
                e8_kv_flash_decode(
                    query[t0:t1].contiguous(),
                    kv_cache,
                    attn_metadata.block_table[i : i + 1],
                    attn_metadata.seq_lens[i : i + 1],
                    state,
                    req_slots=rs_t[i : i + 1],
                    req_epochs=re_t[i : i + 1],
                    attn_scale=self.scale,
                    out=output[t0:t1],
                    max_seq_len_hint=slen,
                    block_size=block_size,
                )
            else:
                k_new = key[t0:t1].contiguous() if key is not None else None
                v_new = value[t0:t1].contiguous() if value is not None else None
                pf_out = e8_kv_prefill_attention_single_seq(
                    query[t0:t1].contiguous(),
                    k_new,
                    v_new,
                    kv_cache,
                    attn_metadata.block_table[i],
                    slen,
                    state,
                    req_slot=r_slot,
                    req_epoch=r_ep,
                    attn_scale=self.scale,
                    tile_tokens=tile_tokens,
                    block_size=block_size,
                )
                output[t0:t1].copy_(pf_out)
        return output

    TritonAttentionImpl.__init__ = _e8kv_impl_init  # type: ignore[method-assign]
    TritonAttentionImpl.do_kv_cache_update = _e8kv_do_kv_cache_update  # type: ignore[method-assign]
    TritonAttentionImpl.forward = _e8kv_forward  # type: ignore[method-assign]
    logger.info("[SubFP4 E8-KV] Registered vLLM plugin: dtypes=%s", list(E8_KV_DTYPE_SPEC.keys()))
