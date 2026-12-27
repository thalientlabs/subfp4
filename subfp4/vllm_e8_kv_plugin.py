"""
SubFP4 v0.6.0 (`vllm_e8_kv_plugin.py`):
Drop-In `vLLM 0.36+` General Plugin for Production Zero-Spill `2-Bit E8-KV` Cache
=================================================================================
Registers TWO custom `--kv-cache-dtype` formats via `vLLM`'s official `register_kv_cache_dtype` API:
  1. `e8_k2v2_qjl` (`2.625 bpw`, `84 B/head/tok`):
     Causal DC-mean centered + H_128 RHT + 16b E8 + 1b Haar-orthogonal QJL for K; H_128 RHT + 16b E8 for V;
     BF16 sink (`0..3`) + recent (`last 64`) side-cache.
  2. `e8_k4v2` (`3.3125 bpw`, `106 B/head/tok`):
     H_128 RHT + NVFP4 GS=16 FP8 for K; H_128 RHT + 16b E8 for V; BF16 sink + recent side-cache.

Combines natively with `--kv-cache-dtype-skip-layers sliding_window --block-size 128 --attention-backend TRITON_ATTN`
and `VLLM_KV_CACHE_LAYOUT=HND` so ONLY global NoPE attention layers use `E8-KV` while constant-memory
`SWA` layers remain in untouched native `BF16`.
"""
from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, Dict, Optional

import torch

from .ops_e8_kv import (
    BLOCK_SIZE,
    HEAD_DIM,
    E8KVCacheSideState,
    choose_num_splits,
    compile_e8_kv_lib,
    e8_kv_build_tok_meta,
    e8_kv_flash_decode,
    e8_kv_prefill_attention_single_seq,
    e8_kv_store,
    e8_kv_update_mu,
)

E8_KV_DTYPE_SPEC: Dict[str, Dict[str, Any]] = {
    "e8_k2v2_qjl": {
        "mode": "k2v2_e8_centered_qjl",
        "state_content_bytes": 84,
        "enable_mu_centering": True,
    },
    "e8_k4v2": {
        "mode": "k4v2_nvfp4_e8",
        "state_content_bytes": 106,
        "enable_mu_centering": False,
    },
}

_REGISTERED = False
_ACTIVE_E8_KV_DTYPE: Optional[str] = None


def _extract_layer_idx(layer_name: str) -> int:
    try:
        from vllm.model_executor.models.utils import extract_layer_index
        return int(extract_layer_index(layer_name))
    except Exception:
        import re
        m = re.search(r"layers\.(\d+)\.", str(layer_name))
        return int(m.group(1)) if m else 0


def _resolve_active_e8_kv_dtype() -> Optional[str]:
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
    """Verify `kv_cache` is C-contiguous HND `[num_blocks, H_kv, block_size, C]` and return `block_size`."""
    if kv_cache.ndim != 4:
        raise RuntimeError(
            f"[subfp4 E8-KV] Expected 4D kv_cache [num_blocks, H_kv, block_size, C] on {layer_name}, "
            f"got shape={tuple(kv_cache.shape)} stride={kv_cache.stride()}"
        )
    _nb, h_kv, block_size, c_bytes = (int(x) for x in kv_cache.shape)
    if c_bytes != expected_c:
        raise RuntimeError(
            f"[subfp4 E8-KV] Expected state_content_bytes={expected_c} on {layer_name}, got {c_bytes}"
        )
    if block_size % BLOCK_SIZE != 0 or block_size < BLOCK_SIZE:
        raise RuntimeError(
            f"[subfp4 E8-KV] block_size={block_size} on {layer_name} must be a positive multiple of {BLOCK_SIZE}"
        )
    exp_s3 = 1
    exp_s2 = c_bytes
    exp_s1 = block_size * c_bytes
    exp_s0 = h_kv * block_size * c_bytes
    st = tuple(int(s) for s in kv_cache.stride())
    if st != (exp_s0, exp_s1, exp_s2, exp_s3):
        raise RuntimeError(
            f"[subfp4 E8-KV] Non-HND-contiguous kv_cache layout on {layer_name}: "
            f"shape={tuple(kv_cache.shape)} stride={st} != expected {(exp_s0, exp_s1, exp_s2, exp_s3)}. "
            "Launch vLLM with `VLLM_KV_CACHE_LAYOUT=HND`!"
        )
    return block_size


def register_e8_kv_vllm_plugin() -> None:
    """Register `e8_k2v2_qjl` and `e8_k4v2` KV cache dtypes + zero-spill TritonAttentionBackend hooks."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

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

    # 1. Register both custom `--kv-cache-dtype` handlers officially with vLLM 0.36+
    if not is_known_kv_cache_dtype("e8_k2v2_qjl"):
        @register_kv_cache_dtype("e8_k2v2_qjl")
        class E8K2V2QJLHandler:
            name = "e8_k2v2_qjl"

            def torch_dtype(self) -> torch.dtype:
                return torch.uint8

            def quant_mode(self) -> KVQuantMode:
                return KVQuantMode.CUSTOM

    if not is_known_kv_cache_dtype("e8_k4v2"):
        @register_kv_cache_dtype("e8_k4v2")
        class E8K4V2Handler:
            name = "e8_k4v2"

            def torch_dtype(self) -> torch.dtype:
                return torch.uint8

            def quant_mode(self) -> KVQuantMode:
                return KVQuantMode.CUSTOM

    # 2. Allow `TritonAttentionBackend` to serve our E8-KV dtypes, customize page byte sizing,
    #    and officially declare `KVCacheLayout.LBHNC` (HND) preference when active
    for dt_name in E8_KV_DTYPE_SPEC:
        if dt_name not in TritonAttentionBackend.supported_kv_cache_dtypes:
            TritonAttentionBackend.supported_kv_cache_dtypes.append(dt_name)  # type: ignore[arg-type]

    _orig_customize_spec = TritonAttentionBackend.customize_spec.__func__

    @classmethod  # type: ignore[misc]
    def _e8_customize_spec(cls, spec: Any) -> Any:
        if spec.kv_quant_mode == KVQuantMode.CUSTOM and spec.state_content_bytes is None:
            active_dt = _resolve_active_e8_kv_dtype()
            if active_dt is not None:
                c_bytes = int(E8_KV_DTYPE_SPEC[active_dt]["state_content_bytes"])
                return replace(spec, state_content_bytes=c_bytes)
        return _orig_customize_spec(cls, spec)

    TritonAttentionBackend.customize_spec = _e8_customize_spec  # type: ignore[assignment]

    _orig_supported_layouts = TritonAttentionBackend.supported_kv_cache_layouts.__func__

    @classmethod  # type: ignore[misc]
    def _e8_supported_layouts(cls) -> Any:
        if _resolve_active_e8_kv_dtype() is not None:
            return (KVCacheLayout.LBHNC,)
        return _orig_supported_layouts(cls)

    TritonAttentionBackend.supported_kv_cache_layouts = _e8_supported_layouts  # type: ignore[assignment]

    # 2B. Hook `Attention.get_kv_cache_config` so full-attention `AttentionSpec` gets exact
    #     `state_content_bytes` (84 B for `e8_k2v2_qjl`, 106 B for `e8_k4v2`) directly
    _orig_get_kv_cache_config = Attention.get_kv_cache_config

    def _e8_get_kv_cache_config(self: Any, vllm_config: Any) -> Any:
        global _ACTIVE_E8_KV_DTYPE
        dt_str = str(getattr(self, "kv_cache_dtype", "auto"))
        if dt_str in E8_KV_DTYPE_SPEC:
            _ACTIVE_E8_KV_DTYPE = dt_str
        cfg = _orig_get_kv_cache_config(self, vllm_config)
        if cfg is not None and dt_str in E8_KV_DTYPE_SPEC:
            c_bytes = int(E8_KV_DTYPE_SPEC[dt_str]["state_content_bytes"])
            if getattr(cfg, "spec", None) is not None and getattr(cfg.spec, "state_content_bytes", None) != c_bytes:
                cfg = replace(cfg, spec=replace(cfg.spec, state_content_bytes=c_bytes))
        return cfg

    Attention.get_kv_cache_config = _e8_get_kv_cache_config  # type: ignore[method-assign]

    # 3. Auto-prefer HND (`LBHNC`) layout when user picks an E8-KV dtype without explicitly setting VLLM_KV_CACHE_LAYOUT
    try:
        import vllm.v1.kv_cache_layout as _kv_layout_mod
        if hasattr(_kv_layout_mod, "resolve_kv_cache_layout"):
            _orig_resolve_layout = _kv_layout_mod.resolve_kv_cache_layout

            def _e8_resolve_layout(*args: Any, **kwargs: Any) -> Any:
                vcfg = None
                for a in args:
                    if hasattr(a, "cache_config") and hasattr(a.cache_config, "cache_dtype"):
                        vcfg = a
                        break
                if vcfg is None:
                    vcfg = kwargs.get("vllm_config")
                if vcfg is not None and str(vcfg.cache_config.cache_dtype) in E8_KV_DTYPE_SPEC:
                    if not os.environ.get("VLLM_KV_CACHE_LAYOUT"):
                        os.environ["VLLM_KV_CACHE_LAYOUT"] = "HND"
                    if getattr(vcfg.cache_config, "kv_cache_layout", None) is None:
                        vcfg.cache_config.kv_cache_layout = "HND"
                return _orig_resolve_layout(*args, **kwargs)

            _kv_layout_mod.resolve_kv_cache_layout = _e8_resolve_layout
    except Exception:
        pass

    # 4. Patch `TritonAttentionImpl` ONLY for layers using `e8_k2v2_qjl` or `e8_k4v2`
    _orig_impl_init = TritonAttentionImpl.__init__
    _orig_do_kv_cache_update = TritonAttentionImpl.do_kv_cache_update
    _orig_forward = TritonAttentionImpl.forward

    def _e8_impl_init(self: Any, *args: Any, **kwargs: Any) -> None:
        global _ACTIVE_E8_KV_DTYPE
        _orig_impl_init(self, *args, **kwargs)
        dt_str = str(self.kv_cache_dtype)
        spec_info = E8_KV_DTYPE_SPEC.get(dt_str)
        if spec_info is not None:
            _ACTIVE_E8_KV_DTYPE = dt_str
        self._e8_kv_spec: Optional[Dict[str, Any]] = spec_info
        self._e8_kv_state: Optional[E8KVCacheSideState] = None
        self._e8_kv_verified_layout: bool = False
        self._e8_kv_block_size: int = BLOCK_SIZE
        self._e8_kv_max_model_len: int = 262144
        self._e8_kv_max_num_seqs: int = 8
        if spec_info is not None:
            assert int(self.head_size) == HEAD_DIM, (
                f"[subfp4 E8-KV] Requires head_size={HEAD_DIM}, got {self.head_size}"
            )
            try:
                vcfg = get_current_vllm_config()
                if vcfg is not None:
                    if vcfg.model_config is not None and vcfg.model_config.max_model_len:
                        self._e8_kv_max_model_len = int(vcfg.model_config.max_model_len)
                    if vcfg.scheduler_config is not None and vcfg.scheduler_config.max_num_seqs:
                        self._e8_kv_max_num_seqs = max(4, int(vcfg.scheduler_config.max_num_seqs))
            except Exception:
                pass

    def _get_or_init_e8_state(self: Any, layer: Any, device: torch.device) -> E8KVCacheSideState:
        st = self._e8_kv_state
        if st is not None:
            return st
        spec_info = self._e8_kv_spec
        assert spec_info is not None
        layer_name = str(getattr(layer, "layer_name", "layers.0"))
        layer_idx = _extract_layer_idx(layer_name)
        _, rep = compile_e8_kv_lib(require_zero_spill=True)
        st = E8KVCacheSideState(
            layer_idx=layer_idx,
            H_kv=int(self.num_kv_heads),
            mode=str(spec_info["mode"]),
            device=device,
            enable_bf16_window=True,
            enable_mu_centering=bool(spec_info["enable_mu_centering"]),
        )
        sm_cnt = torch.cuda.get_device_properties(device).multi_processor_count
        max_sp = choose_num_splits(1, self._e8_kv_max_model_len, int(self.num_kv_heads), sm_cnt)
        st.ensure_split_buffers(max(self._e8_kv_max_num_seqs, 8), int(self.num_heads), max_sp)
        st.ensure_tok_meta_buffers(16384)
        self._e8_kv_state = st
        logger.info_once(
            "[subfp4 E8-KV] Activated zero-spill sm_120a %s (%d B/head/tok, %d kernels, 0 spills) on global layer %s (idx=%d)",
            spec_info["mode"],
            spec_info["state_content_bytes"],
            rep["num_kernels"],
            layer_name,
            layer_idx,
        )
        return st

    def _e8_do_kv_cache_update(
        self: Any,
        layer: Any,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self._e8_kv_spec is None:
            return _orig_do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping)

        attn_metadata, _, _, _ = get_attention_context(layer.layer_name)
        if attn_metadata is None:
            return

        state = _get_or_init_e8_state(self, layer, key.device)
        if not self._e8_kv_verified_layout:
            self._e8_kv_block_size = _verify_hnd_contiguous(
                kv_cache, int(self._e8_kv_spec["state_content_bytes"]), str(layer.layer_name)
            )
            self._e8_kv_verified_layout = True
            if state.layer_idx == 3:
                print(
                    f"[subfp4 E8-KV] Verified HND layout on {layer.layer_name}: "
                    f"mode={state.mode_name} shape={tuple(kv_cache.shape)} stride={kv_cache.stride()} "
                    f"block_size={self._e8_kv_block_size} side_state_mb={state.side_state_nbytes()/1e6:.2f}",
                    flush=True,
                )

        n_tok = min(int(key.shape[0]), int(slot_mapping.shape[0]))
        if n_tok <= 0:
            return

        k_in = key[:n_tok].contiguous()
        v_in = value[:n_tok].contiguous()
        smap = slot_mapping[:n_tok]
        if smap.dtype != torch.int64:
            smap = smap.to(torch.int64)

        tok_pos, tok_b0, tok_seq_len = e8_kv_build_tok_meta(
            attn_metadata.query_start_loc,
            attn_metadata.seq_lens,
            attn_metadata.block_table,
            n_tok,
            state,
        )
        if state.enable_mu_centering:
            e8_kv_update_mu(
                k_in,
                attn_metadata.query_start_loc,
                attn_metadata.seq_lens,
                attn_metadata.block_table,
                state,
                slot_mapping=smap,
            )

        e8_kv_store(
            k_in,
            v_in,
            smap,
            kv_cache,
            state,
            tok_pos=tok_pos,
            tok_b0=tok_b0,
            tok_seq_len=tok_seq_len,
            block_size=self._e8_kv_block_size,
            lsq_iters=1,
        )

    def _e8_forward(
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
        if self._e8_kv_spec is None:
            return _orig_forward(
                self,
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
            )

        if attn_metadata is None:
            return output.fill_(0)

        state = _get_or_init_e8_state(self, layer, query.device)
        if not self._e8_kv_verified_layout:
            self._e8_kv_block_size = _verify_hnd_contiguous(
                kv_cache, int(self._e8_kv_spec["state_content_bytes"]), str(layer.layer_name)
            )
            self._e8_kv_verified_layout = True
            if state.layer_idx == 3:
                print(
                    f"[subfp4 E8-KV] Verified HND layout on {layer.layer_name}: "
                    f"mode={state.mode_name} shape={tuple(kv_cache.shape)} stride={kv_cache.stride()} "
                    f"block_size={self._e8_kv_block_size} side_state_mb={state.side_state_nbytes()/1e6:.2f}",
                    flush=True,
                )

        num_actual_tokens = int(attn_metadata.num_actual_tokens)
        if num_actual_tokens <= 0:
            return output

        block_size = self._e8_kv_block_size
        max_q = int(attn_metadata.max_query_len)

        if max_q == 1:
            B = num_actual_tokens
            is_capturing = torch.cuda.is_current_stream_capturing()
            msl_hint = self._e8_kv_max_model_len if is_capturing else max(int(attn_metadata.max_seq_len), 32768)
            q_in = query[:B].contiguous()
            out_view = output[:B]
            e8_kv_flash_decode(
                q_in,
                kv_cache,
                attn_metadata.block_table[:B],
                attn_metadata.seq_lens[:B],
                state,
                attn_scale=self.scale,
                out=out_view,
                max_seq_len_hint=msl_hint,
                block_size=block_size,
            )
            return output

        q_start_cpu = attn_metadata.query_start_loc.cpu().tolist()
        seq_lens_cpu = attn_metadata.seq_lens.cpu().tolist()
        num_seqs = min(len(seq_lens_cpu), len(q_start_cpu) - 1)
        for i in range(num_seqs):
            t0 = int(q_start_cpu[i])
            t1 = int(q_start_cpu[i + 1])
            q_len = t1 - t0
            slen = int(seq_lens_cpu[i])
            if q_len <= 0 or slen <= 0:
                continue
            if q_len == 1:
                e8_kv_flash_decode(
                    query[t0:t1].contiguous(),
                    kv_cache,
                    attn_metadata.block_table[i : i + 1],
                    attn_metadata.seq_lens[i : i + 1],
                    state,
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
                    attn_scale=self.scale,
                    tile_tokens=4096,
                    block_size=block_size,
                )
                output[t0:t1].copy_(pf_out)
        return output

    TritonAttentionImpl.__init__ = _e8_impl_init  # type: ignore[method-assign]
    TritonAttentionImpl.do_kv_cache_update = _e8_do_kv_cache_update  # type: ignore[method-assign]
    TritonAttentionImpl.forward = _e8_forward  # type: ignore[method-assign]
    logger.info("[subfp4 E8-KV] Registered vLLM general plugin: dtypes=%s", list(E8_KV_DTYPE_SPEC.keys()))
