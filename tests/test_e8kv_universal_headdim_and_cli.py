"""Zero-GPU CPU unit tests for Universal HEAD_DIM {64, 128, 256}, Standalone E8-KV Plugin, & `subfp4 serve --coding-agent`."""
from __future__ import annotations

import argparse
import enum
import json
import os
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import subfp4
from subfp4 import cli as subfp4_cli
from subfp4 import ops_e8_kv
from subfp4.ops_e8_kv import (
    BLOCK_SIZE,
    E8_KV_CU_PATH,
    EXPECTED_KERNEL_SUBSTRINGS,
    SUPPORTED_HEAD_DIMS,
    E8KVCacheSideState,
    bytes_per_head_tok,
    clear_stream_scratch_cache,
    get_layer_rht_qjl_constants,
    page_bytes,
    page_layout_offsets,
    parse_ptxas_verbose,
    rht_e8kv_cpu,
    validate_head_dim,
)
from subfp4.vllm_e8_kv_plugin import (
    E8_KV_DTYPE_SPEC,
    _apply_e8kv_vllm_config_policy,
    _is_sliding_window_active,
    get_e8_kv_state_content_bytes,
    model_has_sliding_window,
)


# =============================================================================
# 1. Universal HEAD_DIM in {64, 128, 256} Wire Layout, Alignment, RHT, & C-ABI
# =============================================================================
@pytest.mark.parametrize(
    "head_dim, expected_page_bytes, expected_bpt",
    [
        (64, (864, 704, 544), (54, 44, 34)),
        (128, (1696, 1344, 1088), (106, 84, 68)),
        (256, (3392, 2688, 2176), (212, 168, 136)),
    ],
)
def test_universal_headdim_wire_layout_and_16b_alignment(
    head_dim: int,
    expected_page_bytes: tuple[int, int, int],
    expected_bpt: tuple[int, int, int],
) -> None:
    """Verify exact 16-byte-aligned SoA page geometry for all 9 (MODE, HEAD_DIM) combinations."""
    assert head_dim in SUPPORTED_HEAD_DIMS
    assert validate_head_dim(head_dim) == head_dim

    modes = ("e8_k4v2", "e8_k2v2_qjl", "e8_k2v2_gt")
    for mode_id, mode_name in enumerate(modes):
        pb = page_bytes(mode_name, head_dim)
        bpt = bytes_per_head_tok(mode_name, head_dim)
        assert pb == expected_page_bytes[mode_id]
        assert bpt == expected_bpt[mode_id]
        assert pb == BLOCK_SIZE * bpt
        assert pb % 16 == 0
        assert page_bytes(mode_id, head_dim) == pb
        assert get_e8_kv_state_content_bytes(mode_name, head_dim) == bpt

        # Verify D=256 is an exact 2 x 128-dim half-page layout
        if head_dim == 256:
            assert pb == 2 * page_bytes(mode_id, 128)
            assert bpt == 2 * bytes_per_head_tok(mode_id, 128)

        # Verify EVERY section offset inside the segment page is strictly 16-byte aligned
        offs = page_layout_offsets(mode_id, head_dim)
        assert offs["page_bytes"] == pb
        assert offs["seg_page_bytes"] % 16 == 0
        assert offs["num_segs"] * offs["seg_page_bytes"] == pb
        for k, v in offs.items():
            if k.endswith("_off"):
                assert v % 16 == 0, f"Unaligned offset {k}={v} for mode={mode_name} D={head_dim}"

        # Exact 2.1250 bpw for e8_k2v2_gt across ALL head_dims {64, 128, 256}
        if mode_id == 2:
            assert (bpt * 8) / (2 * head_dim) == pytest.approx(2.125, abs=0.0)


def test_unsupported_head_dim_rejected() -> None:
    for bad_d in (0, 32, 96, 192, 512):
        with pytest.raises(ValueError, match="Unsupported head_dim"):
            validate_head_dim(bad_d)
        with pytest.raises(ValueError, match="Unsupported head_dim"):
            page_bytes("e8_k4v2", bad_d)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_rht_e8kv_cpu_orthogonal_involution_and_inner_product(head_dim: int) -> None:
    """Verify exact orthogonal involution & inner-product preservation for H_64, H_128, and 2xH_128."""
    g = torch.Generator().manual_seed(20260720 + head_dim)
    consts = get_layer_rht_qjl_constants(layer_idx=5, device=torch.device("cpu"), need_qjl=True, head_dim=head_dim)
    signs_k = consts["rht_signs_k"]
    assert tuple(signs_k.shape) == (head_dim,)
    expected_qjl_dim = 64 if head_dim == 64 else 128
    assert tuple(consts["qjl_s"].shape) == (expected_qjl_dim, expected_qjl_dim)

    # Verify QJL matrix S is exact scaled orthogonal: S^T S = qjl_dim * I
    s_mat = consts["qjl_s"]
    gram = s_mat.T @ s_mat
    assert torch.allclose(gram, torch.eye(expected_qjl_dim) * float(expected_qjl_dim), atol=1e-4, rtol=1e-4)

    q = torch.randn((4, 3, head_dim), generator=g, dtype=torch.float32)
    k = torch.randn((4, 3, head_dim), generator=g, dtype=torch.float32)

    q_rot = rht_e8kv_cpu(q, signs_k, inverse=False)
    k_rot = rht_e8kv_cpu(k, signs_k, inverse=False)
    k_rec = rht_e8kv_cpu(k_rot, signs_k, inverse=True)

    # 1. Exact involution: T^-1(T(k)) == k
    assert torch.allclose(k_rec, k, atol=1e-5, rtol=1e-5)

    # 2. Exact inner-product preservation: <T(q), T(k)> == <q, k>
    dot_orig = (q * k).sum(dim=-1)
    dot_rot = (q_rot * k_rot).sum(dim=-1)
    assert torch.allclose(dot_rot, dot_orig, atol=1e-4, rtol=1e-4)

    # 3. For D=256, confirm strict block-diagonal independence of seg=0 [0..127] and seg=1 [128..255]
    if head_dim == 256:
        k_pert = k.clone()
        k_pert[..., 128:] += 10.0
        k_pert_rot = rht_e8kv_cpu(k_pert, signs_k, inverse=False)
        assert torch.allclose(k_pert_rot[..., :128], k_rot[..., :128], atol=0.0, rtol=0.0)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_side_state_and_mixed_headdim_scratch_isolation(head_dim: int) -> None:
    """Verify E8KVCacheSideState tensor shapes & per-head_dim stream scratch isolation."""
    clear_stream_scratch_cache()
    st = E8KVCacheSideState(
        layer_idx=0,
        H_kv=4,
        mode="e8_k2v2_qjl",
        device="cpu",
        max_reqs=8,
        max_prefix_roots=16,
        head_dim=head_dim,
    )
    assert st.head_dim == head_dim
    assert st.page_bytes == page_bytes("e8_k2v2_qjl", head_dim)
    assert st.bytes_per_head_tok == bytes_per_head_tok("e8_k2v2_qjl", head_dim)
    assert st.mu_buf is not None and tuple(st.mu_buf.shape) == (8, 4, head_dim)
    assert st.bf16_sink_k is not None and tuple(st.bf16_sink_k.shape) == (8, 4, 4, head_dim)
    assert st.bf16_recent_k is not None and tuple(st.bf16_recent_k.shape) == (8, 64, 4, head_dim)
    assert st.prefix_root_mu is not None and tuple(st.prefix_root_mu.shape) == (16, 4, head_dim)
    assert st.prefix_root_sink_k is not None and tuple(st.prefix_root_sink_k.shape) == (16, 4, 4, head_dim)

    q_rot, q_qjl, _q_mu, po, _pm, _pl, _cap = st.ensure_flattened_split_buffers(B=2, H_q=16, num_splits=8)
    assert q_rot.shape[-1] == head_dim
    assert q_qjl is not None and q_qjl.shape[-1] == head_dim
    assert po.shape[-1] == head_dim

    kr, vr, zr, _cen, ao, _am, _al = st.ensure_gqa_prefill_scratch(tile_tokens=64, S_q=32, H_q=16, need_z=True, need_cen=True)
    assert tuple(kr.shape) == (4, 64, head_dim)
    assert tuple(vr.shape) == (4, 64, head_dim)
    assert zr is not None and tuple(zr.shape) == (4, 64, head_dim)
    assert tuple(ao.shape) == (16, 32, head_dim)

    # Confirm hybrid mixed-head_dim (e.g. D=128 + D=256 on same stream) does NOT clobber buffers
    other_hd = 256 if head_dim != 256 else 128
    st_other = E8KVCacheSideState(layer_idx=1, H_kv=4, mode="e8_k4v2", device="cpu", max_reqs=8, head_dim=other_hd)
    q_rot_o, _, _, po_o, _, _, _ = st_other.ensure_flattened_split_buffers(B=2, H_q=16, num_splits=8)
    assert q_rot_o.shape[-1] == other_hd and po_o.shape[-1] == other_hd
    assert q_rot.shape[-1] == head_dim and po.shape[-1] == head_dim
    clear_stream_scratch_cache()


def test_universal_cuda_c_abi_parity_and_ptxas_manifest() -> None:
    """Audit all 9 C-ABI launchers, 0 unshimmed FP4/FP8 intrinsics, and 54-kernel ptxas manifest."""
    kv_src = E8_KV_CU_PATH.read_text(encoding="utf-8")
    no_comments = re.sub(r"//.*?$|/\*.*?\*/", "", kv_src, flags=re.MULTILINE | re.DOTALL)
    assert '#include "subfp4_fp4_compat.cuh"' in kv_src
    assert "__nv_cvt_" not in no_comments
    assert "<cuda_fp4.h>" not in no_comments
    assert "<cuda_fp8.h>" not in no_comments

    class _DummyFn:
        def __init__(self) -> None:
            self.argtypes = None
            self.restype = None

    class _DummyLib:
        def __getattr__(self, name: str) -> _DummyFn:
            fn = _DummyFn()
            setattr(self, name, fn)
            return fn

    dlib = _DummyLib()
    ops_e8_kv._configure_cdll_argtypes(dlib)  # type: ignore[arg-type]

    all_launchers = (
        "e8_kv_build_tok_meta_launch",
        "e8_kv_update_ctrl_and_mu_launch",
        "e8_kv_store_launch",
        "e8_kv_flash_decode_launch",
        "e8_kv_dequant_range_launch",
        "e8_kv_dequant_rot_range_launch",
        "e8_kv_rht_bf16_launch",
        "e8_kv_rht128_bf16_launch",
        "e8_kv_fork_req_slot_launch",
    )
    for fn_name in all_launchers:
        m = re.search(rf"(?:void|int)\s+{fn_name}\s*\(([^)]+)\)", kv_src, flags=re.DOTALL)
        assert m is not None, f"Missing C prototype for {fn_name}"
        c_params = [p.strip() for p in m.group(1).split(",") if p.strip()]
        py_args = getattr(dlib, fn_name).argtypes
        assert len(c_params) == len(py_args), f"C-ABI mismatch on {fn_name}: C={len(c_params)} vs Py={len(py_args)}"

    # Verify 54 specialized kernels in EXPECTED_KERNEL_SUBSTRINGS & strict zero-spill parser
    assert len(EXPECTED_KERNEL_SUBSTRINGS) == 54
    fake_ptxas = []
    for sub in EXPECTED_KERNEL_SUBSTRINGS:
        fake_ptxas.append(f"ptxas info    : Compiling entry function '_ZN11subfp4_e8kv{sub}v' for 'sm_120'")
        fake_ptxas.append("ptxas info    : Function properties for _ZN11subfp4_e8kv")
        fake_ptxas.append("    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
        fake_ptxas.append("ptxas info    : Used 96 registers, 24576 bytes smem, 384 bytes cmem[0]")
    rep_ok = parse_ptxas_verbose("\n".join(fake_ptxas))
    assert rep_ok["strict_manifest_verified"] is True
    assert rep_ok["zero_spill_certified"] is True
    assert rep_ok["num_kernels"] == 54

    # Dropping one D=256 kernel MUST fail strict manifest verification
    rep_miss = parse_ptxas_verbose("\n".join(fake_ptxas[:-4]))
    assert rep_miss["strict_manifest_verified"] is False
    assert rep_miss["zero_spill_certified"] is False

    # Verify top-level public exports
    for sym in ("SUPPORTED_HEAD_DIMS", "page_bytes", "bytes_per_head_tok", "e8_kv_rht_bf16"):
        assert hasattr(subfp4, sym)


# =============================================================================
# 2. Standalone Model-Agnostic E8-KV Registration (Pure Full-Attn vs Hybrid SWA)
# =============================================================================
@pytest.mark.parametrize(
    "hf_cfg, expected_has_swa",
    [
        # Pure full-attention models (MUST NOT be misclassified as SWA!)
        ({"model_type": "llama", "num_hidden_layers": 32, "head_dim": 128}, False),
        ({"model_type": "qwen3", "num_hidden_layers": 36, "sliding_window": None, "use_sliding_window": False}, False),
        ({"model_type": "qwen2", "num_hidden_layers": 28, "sliding_window": 131072, "use_sliding_window": False}, False),
        ({"model_type": "qwen2", "num_hidden_layers": 28, "sliding_window": 4096, "max_window_layers": 28}, False),
        ({"model_type": "mistral", "num_hidden_layers": 32, "sliding_window": None}, False),
        ({"model_type": "custom", "layer_types": ["full_attention"] * 16, "sliding_window": 4096}, False),
        # Hybrid SWA+Global & SWA models (MUST auto-detect SWA!)
        (
            {
                "model_type": "muse_glimmer",
                "text_config": {
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "sliding_window": 4096,
                    "head_dim": 128,
                },
            },
            True,
        ),
        (
            {
                "model_type": "gemma4",
                "text_config": {
                    "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
                    "sliding_window": 1024,
                    "head_dim": 256,
                },
            },
            True,
        ),
        (
            {
                "model_type": "gpt_oss",
                "layer_types": ["sliding_attention", "full_attention"] * 18,
                "sliding_window": 128,
                "head_dim": 64,
            },
            True,
        ),
        ({"model_type": "mistral", "num_hidden_layers": 32, "sliding_window": 4096}, True),
    ],
)
def test_model_has_sliding_window_classifier(hf_cfg: dict, expected_has_swa: bool) -> None:
    assert model_has_sliding_window(hf_cfg) is expected_has_swa
    # Also verify attribute-style HuggingFace PretrainedConfig objects
    ns = SimpleNamespace(**{
        k: (SimpleNamespace(**v) if isinstance(v, dict) else v) for k, v in hf_cfg.items()
    })
    assert model_has_sliding_window(ns) is expected_has_swa


@pytest.mark.parametrize(
    "sw_val, expected",
    [
        (None, False),
        (False, False),
        (True, False),
        (-1, False),
        (0, False),
        ((-1, -1), False),
        ((0, 0), False),
        ([-1, -1], False),
        ("invalid", False),
        (512, True),
        (4096, True),
        ((511, 0), True),
        ((2047, 0), True),
        ((4095, 0), True),
        ([511, 0], True),
    ],
)
def test_is_sliding_window_active_int_and_vllm036_tuples(sw_val: object, expected: bool) -> None:
    """vLLM 0.36 TritonAttentionImpl uses `(left, right)` tuples like `(-1, -1)` and `(511, 0)`."""
    assert _is_sliding_window_active(sw_val) is expected


def test_standalone_e8kv_policy_pure_full_attn_vs_hybrid_swa(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify standalone `vllm serve <model> --kv-cache-dtype e8_k4v2` (NO --quantization subfp4_e8!)."""
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    monkeypatch.delenv("VLLM_ATTENTION_BACKEND", raising=False)
    monkeypatch.delenv("SUBFP4_E8_KV_ENABLE_APC", raising=False)

    class _FakeBackendEnum(enum.Enum):
        FLASH_ATTN = "FLASH_ATTN"
        TRITON_ATTN = "TRITON_ATTN"

    # 1. Pure full-attention model (Qwen3-8B) with omitted skip-layers, NHD/None layout, block_size=16, FLASH_ATTN
    vcfg_qwen3 = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype="e8_k4v2",
            enable_prefix_caching=True,
            kv_cache_layout=None,
            block_size=16,
            kv_cache_dtype_skip_layers=[],
        ),
        model_config=SimpleNamespace(
            quantization=None,
            hf_config=SimpleNamespace(model_type="qwen3", sliding_window=None, use_sliding_window=False, head_dim=128),
        ),
        attention_config=SimpleNamespace(backend=_FakeBackendEnum.FLASH_ATTN),
    )
    act_q = _apply_e8kv_vllm_config_policy(vcfg_qwen3, "test_qwen3")
    assert act_q["active"] is True
    assert act_q["has_sliding_window"] is False
    # vLLM 0.36 requires cache_config.kv_cache_layout to stay None until record_kv_cache_layout("LBHNC")
    assert os.environ.get("VLLM_KV_CACHE_LAYOUT") == "HND"
    assert vcfg_qwen3.cache_config.kv_cache_layout is None
    assert vcfg_qwen3.cache_config.block_size == 128
    assert vcfg_qwen3.cache_config.enable_prefix_caching is True  # certified default-ON APC when env unset
    assert vcfg_qwen3.cache_config.kv_cache_dtype_skip_layers == []
    assert vcfg_qwen3.attention_config.backend is _FakeBackendEnum.TRITON_ATTN

    # Once vLLM 0.36 resolves kv_cache_layout="LBHNC", subsequent policy calls must preserve it!
    vcfg_qwen3.cache_config.kv_cache_layout = "LBHNC"
    _apply_e8kv_vllm_config_policy(vcfg_qwen3, "test_qwen3_resolved_lbhnc")
    assert vcfg_qwen3.cache_config.kv_cache_layout == "LBHNC"

    # Explicit APC opt-out (`SUBFP4_E8_KV_ENABLE_APC=0`) disables enable_prefix_caching cleanly
    monkeypatch.setenv("SUBFP4_E8_KV_ENABLE_APC", "0")
    vcfg_qwen3.cache_config.enable_prefix_caching = True
    _apply_e8kv_vllm_config_policy(vcfg_qwen3, "test_qwen3_optout")
    assert vcfg_qwen3.cache_config.enable_prefix_caching is False
    monkeypatch.delenv("SUBFP4_E8_KV_ENABLE_APC", raising=False)
    vcfg_qwen3.cache_config.enable_prefix_caching = True

    # Also verify stale "sliding_window" entry on a pure full-attention model is cleaned cleanly
    vcfg_qwen3.cache_config.kv_cache_dtype_skip_layers = ["sliding_window"]
    _apply_e8kv_vllm_config_policy(vcfg_qwen3, "test_qwen3_clean")
    assert vcfg_qwen3.cache_config.kv_cache_dtype_skip_layers == []

    # 2. Hybrid SWA+Global model (Gemma 4, D=256) with omitted skip-layers + opt-in APC enabled
    monkeypatch.setenv("SUBFP4_E8_KV_ENABLE_APC", "1")
    vcfg_gemma4 = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype="e8_k4v2",
            enable_prefix_caching=True,
            kv_cache_layout="NHD",
            block_size=32,  # too small for APC (requires >= 128) -> auto-bumped to 128!
            kv_cache_dtype_skip_layers=None,
        ),
        model_config=SimpleNamespace(
            quantization=None,
            hf_config=SimpleNamespace(
                model_type="gemma4",
                text_config=SimpleNamespace(
                    layer_types=["sliding_attention", "sliding_attention", "full_attention"],
                    sliding_window=1024,
                    head_dim=256,
                ),
            ),
        ),
        attention_config=SimpleNamespace(backend=None),
    )
    act_g = _apply_e8kv_vllm_config_policy(vcfg_gemma4, "test_gemma4")
    assert act_g["active"] is True
    assert act_g["has_sliding_window"] is True
    assert os.environ.get("VLLM_KV_CACHE_LAYOUT") == "HND"
    assert vcfg_gemma4.cache_config.kv_cache_layout is None  # conflicting "NHD" cleared for LBHNC resolution
    assert vcfg_gemma4.cache_config.block_size == 128
    assert vcfg_gemma4.cache_config.enable_prefix_caching is True
    assert vcfg_gemma4.cache_config.kv_cache_dtype_skip_layers == ["sliding_window"]
    assert vcfg_gemma4.attention_config.backend == "TRITON_ATTN"

    # Late post-planning hooks (Scheduler.__init__, EngineCore.__init__, resolve_kv_cache_layout)
    # pass enforce_block_size=False so vLLM's hybrid SWA+Global group GCD block_size (16) is preserved!
    vcfg_gemma4.cache_config.block_size = 16
    _apply_e8kv_vllm_config_policy(vcfg_gemma4, "Scheduler.__init__", enforce_block_size=False)
    assert vcfg_gemma4.cache_config.block_size == 16

    # Verify vLLM plugin enables mu-centering for e8_k4v2 (essential for k_proj.bias models like Qwen2.5)
    # while explicit enable_mu_centering=True works cleanly on E8KVCacheSideState for all head_dims.
    assert E8_KV_DTYPE_SPEC["e8_k4v2"]["enable_mu_centering"] is True
    for hd in SUPPORTED_HEAD_DIMS:
        st_m0 = E8KVCacheSideState(
            layer_idx=0, H_kv=2, mode="e8_k4v2", device="cpu",
            enable_mu_centering=True, center_start_pos=ops_e8_kv.MU_START_POS,
            max_reqs=4, max_prefix_roots=16, head_dim=hd,
        )
        assert st_m0.enable_mu_centering is True
        assert st_m0.center_start_pos == ops_e8_kv.MU_START_POS
        assert st_m0.mu_buf is not None and tuple(st_m0.mu_buf.shape) == (4, 2, hd)
        assert st_m0.prefix_root_mu is not None and tuple(st_m0.prefix_root_mu.shape) == (16, 2, hd)

    # 3. Unrelated `auto` cache_dtype MUST stay completely untouched!
    vcfg_auto = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            enable_prefix_caching=True,
            kv_cache_layout="NHD",
            block_size=16,
            kv_cache_dtype_skip_layers=[],
        ),
        model_config=SimpleNamespace(quantization=None, hf_config=SimpleNamespace(model_type="llama")),
        attention_config=SimpleNamespace(backend=_FakeBackendEnum.FLASH_ATTN),
    )
    act_a = _apply_e8kv_vllm_config_policy(vcfg_auto, "test_auto")
    assert act_a["active"] is False
    assert vcfg_auto.cache_config.block_size == 16
    assert vcfg_auto.cache_config.kv_cache_layout == "NHD"
    assert vcfg_auto.attention_config.backend is _FakeBackendEnum.FLASH_ATTN


# =============================================================================
# 3. 1-Command Consumer UX (`subfp4 serve <model> --coding-agent [--ctx N]`)
# =============================================================================
def _plan_from_argv(argv: list[str]) -> tuple[int, list[str], dict[str, str]]:
    """Parse `subfp4 serve ...` argv through the real CLI parser and return `(rc, cmd, env)`."""
    # Reuse main()'s exact parser definition by intercepting `_build_serve_plan`
    captured: dict[str, object] = {}
    orig_fn = subfp4_cli._build_serve_plan

    def _spy(args: argparse.Namespace, extra: list[str]) -> tuple[int, list[str], dict[str, str]]:
        rc, cmd, env = orig_fn(args, extra)
        captured["result"] = (rc, cmd, env)
        return rc, cmd, env

    subfp4_cli._build_serve_plan = _spy
    try:
        rc_main = subfp4_cli.main(argv)
    finally:
        subfp4_cli._build_serve_plan = orig_fn
    rc, cmd, env = captured["result"]  # type: ignore[misc]
    assert rc_main == rc
    return rc, cmd, env


def test_cli_coding_agent_muse_subfp4_and_stock_qwen3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `--coding-agent` preset for both SubFP4 checkpoints and unmodified stock HF models."""
    for k in (
        "VLLM_KV_CACHE_LAYOUT",
        "SUBFP4_CPU_EMBED",
        "SUBFP4_E8_KV",
        "SUBFP4_E8KV_DTYPE",
        "SUBFP4_E8_KV_ENABLE_APC",
    ):
        monkeypatch.delenv(k, raising=False)
    # Keep dry-run 100% offline (zero network calls)
    monkeypatch.setattr(subfp4_cli, "resolve_model_dir", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("offline")))

    # A. Flagship 1-command Muse-Glimmer SubFP4 coding-agent launch (offline HF repo ID)
    rc_m, cmd_m, env_m = _plan_from_argv([
        "serve",
        "ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4",
        "--coding-agent",
        "--ctx",
        "262144",
        "--dry-run",
    ])
    assert rc_m == 0
    assert "--quantization" in cmd_m and cmd_m[cmd_m.index("--quantization") + 1] == "subfp4_e8"
    assert "--kv-cache-dtype" in cmd_m and cmd_m[cmd_m.index("--kv-cache-dtype") + 1] == "e8_k4v2"
    assert "--kv-cache-dtype-skip-layers" in cmd_m and cmd_m[cmd_m.index("--kv-cache-dtype-skip-layers") + 1] == "sliding_window"
    assert "--block-size" in cmd_m and cmd_m[cmd_m.index("--block-size") + 1] == "128"
    assert "--attention-backend" in cmd_m and cmd_m[cmd_m.index("--attention-backend") + 1] == "TRITON_ATTN"
    assert "--gpu-memory-utilization" in cmd_m and cmd_m[cmd_m.index("--gpu-memory-utilization") + 1] == "0.80"
    assert "--max-model-len" in cmd_m and cmd_m[cmd_m.index("--max-model-len") + 1] == "262144"
    assert "--enable-prefix-caching" in cmd_m
    assert "--enable-auto-tool-choice" in cmd_m
    assert "--language-model-only" in cmd_m
    assert "--tool-call-parser" in cmd_m and cmd_m[cmd_m.index("--tool-call-parser") + 1] == "muse"
    assert "--reasoning-parser" in cmd_m and cmd_m[cmd_m.index("--reasoning-parser") + 1] == "muse"
    assert env_m["VLLM_KV_CACHE_LAYOUT"] == "HND"
    assert env_m["SUBFP4_CPU_EMBED"] == "1"
    assert env_m["SUBFP4_E8_KV_ENABLE_APC"] == "1"
    assert env_m["SUBFP4_E8_KV"] == "e8_k4v2"

    # B. Unmodified stock HF model (`Qwen/Qwen3-8B`) with standalone E8-KV + APC
    rc_q, cmd_q, env_q = _plan_from_argv([
        "serve",
        "Qwen/Qwen3-8B",
        "--e8-kv",
        "e8_k4v2",
        "--coding-agent",
        "--dry-run",
    ])
    assert rc_q == 0
    assert "--quantization" not in cmd_q  # Stock FP8/BF16 weights preserved!
    assert "--kv-cache-dtype-skip-layers" not in cmd_q  # Pure full-attention -> no unused SWA skip!
    assert "--kv-cache-dtype" in cmd_q and cmd_q[cmd_q.index("--kv-cache-dtype") + 1] == "e8_k4v2"
    assert "--block-size" in cmd_q and cmd_q[cmd_q.index("--block-size") + 1] == "128"
    assert "--attention-backend" in cmd_q and cmd_q[cmd_q.index("--attention-backend") + 1] == "TRITON_ATTN"
    assert "--gpu-memory-utilization" in cmd_q and cmd_q[cmd_q.index("--gpu-memory-utilization") + 1] == "0.80"
    assert "--enable-prefix-caching" in cmd_q
    assert "--enable-auto-tool-choice" in cmd_q
    assert "--tool-call-parser" in cmd_q and cmd_q[cmd_q.index("--tool-call-parser") + 1] == "hermes"
    assert "--reasoning-parser" in cmd_q and cmd_q[cmd_q.index("--reasoning-parser") + 1] == "qwen3"
    assert env_q["VLLM_KV_CACHE_LAYOUT"] == "HND"
    assert env_q["SUBFP4_E8_KV_ENABLE_APC"] == "1"
    assert "SUBFP4_CPU_EMBED" not in env_q  # Do not force SubFP4 CPU embed on stock non-SubFP4 models!


def test_cli_local_config_autodetect_stock_fp8_hybrid_gemma4_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify local-dir config.json auto-detection for stock FP8, stock hybrid Gemma4 (D=256), and user overrides."""
    for k in ("VLLM_KV_CACHE_LAYOUT", "SUBFP4_CPU_EMBED", "SUBFP4_E8_KV", "SUBFP4_E8_KV_ENABLE_APC"):
        monkeypatch.delenv(k, raising=False)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Local stock FP8 Qwen3-8B checkpoint (pure full-attention)
        qwen_fp8 = root / "qwen3_fp8"
        qwen_fp8.mkdir()
        (qwen_fp8 / "config.json").write_text(
            json.dumps({
                "model_type": "qwen3",
                "head_dim": 128,
                "sliding_window": None,
                "use_sliding_window": False,
                "quantization_config": {"quant_method": "fp8"},
            }),
            encoding="utf-8",
        )
        rc1, cmd1, env1 = _plan_from_argv(["serve", str(qwen_fp8), "--coding-agent", "--dry-run"])
        assert rc1 == 0
        assert "--quantization" not in cmd1
        assert "--kv-cache-dtype-skip-layers" not in cmd1
        assert "--kv-cache-dtype" in cmd1 and cmd1[cmd1.index("--kv-cache-dtype") + 1] == "e8_k4v2"
        assert env1["SUBFP4_E8_KV_ENABLE_APC"] == "1"

        # 2. Local stock BF16 Gemma 4 (D=256, hybrid SWA+Global)
        gemma4_dir = root / "gemma4_bf16"
        gemma4_dir.mkdir()
        (gemma4_dir / "config.json").write_text(
            json.dumps({
                "model_type": "gemma4",
                "text_config": {
                    "head_dim": 256,
                    "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
                    "sliding_window": 1024,
                },
            }),
            encoding="utf-8",
        )
        rc2, cmd2, env2 = _plan_from_argv([
            "serve",
            str(gemma4_dir),
            "--coding-agent",
            "--e8-kv",
            "e8_k2v2_qjl",
            "--ctx",
            "131072",
            "--gpu-memory-utilization",
            "0.90",
            "--dry-run",
        ])
        assert rc2 == 0
        assert "--quantization" not in cmd2
        assert "--kv-cache-dtype" in cmd2 and cmd2[cmd2.index("--kv-cache-dtype") + 1] == "e8_k2v2_qjl"
        assert "--kv-cache-dtype-skip-layers" in cmd2 and cmd2[cmd2.index("--kv-cache-dtype-skip-layers") + 1] == "sliding_window"
        assert "--max-model-len" in cmd2 and cmd2[cmd2.index("--max-model-len") + 1] == "131072"
        assert "--gpu-memory-utilization" in cmd2 and cmd2[cmd2.index("--gpu-memory-utilization") + 1] == "0.90"
        assert env2["SUBFP4_E8_KV_ENABLE_APC"] == "1"

        # 3. Local SubFP4 Muse checkpoint + --no-cpu-embed override honored
        muse_dir = root / "muse_subfp4"
        muse_dir.mkdir()
        (muse_dir / "config.json").write_text(
            json.dumps({
                "model_type": "muse_glimmer",
                "quantization_config": {"quant_method": "subfp4_e8", "format": "muse_mixed_v2"},
                "text_config": {
                    "layer_types": ["sliding_attention", "full_attention"],
                    "sliding_window": 4096,
                    "head_dim": 128,
                },
            }),
            encoding="utf-8",
        )
        rc3, cmd3, env3 = _plan_from_argv([
            "serve",
            str(muse_dir),
            "--coding-agent",
            "--no-cpu-embed",
            "--dry-run",
        ])
        assert rc3 == 0
        assert "--quantization" in cmd3 and cmd3[cmd3.index("--quantization") + 1] == "subfp4_e8"
        assert env3["SUBFP4_CPU_EMBED"] == "0"

        # 4. Invalid --ctx <= 0 rejected cleanly
        rc_bad, _, _ = _plan_from_argv(["serve", str(muse_dir), "--ctx", "0", "--dry-run"])
        assert rc_bad == 2


# =============================================================================
# 4. Direct Formal Z3 Theorem Verification (`E8KV_HD_T1`)
# =============================================================================
def test_z3_multi_headdim_theorem_directly() -> None:
    """Directly verify Z3 SMT theorem `E8KV_HD_T1_multi_headdim_layout_and_rht` (UNSAT + bug catch)."""
    pytest.importorskip("z3")
    from subfp4.z3_proofs import verify_e8kv_hd_t1_multi_headdim_layout_and_rht

    res = verify_e8kv_hd_t1_multi_headdim_layout_and_rht()
    assert res.theorem_id == "E8KV_HD_T1_multi_headdim_layout_and_rht"
    assert res.status == "PROVED (UNSAT)", res
    assert res.bug_caught is True, res
