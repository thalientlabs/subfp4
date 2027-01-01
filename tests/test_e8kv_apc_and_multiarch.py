"""Zero-GPU CPU unit tests for Multi-Arch (sm_80..sm_121a), DGX Spark fix, and APC-native E8-KV."""
from __future__ import annotations

import re
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from subfp4 import ops, ops_e8, ops_e8_kv, ops_mixed, ops_muse_v5
from subfp4.ops_e8_kv import (
    DEFAULT_MAX_PREFIX_ROOTS,
    E8_KV_CU_PATH,
    FP4_COMPAT_CUH_PATH,
    MU_END_POS,
    MU_START_POS,
    PROOT_FLAGS,
    SINK_TOKENS,
    E8KVCacheSideState,
)
from subfp4.vllm_e8_kv_plugin import (
    E8_KV_DTYPE_SPEC,
    _apply_e8kv_apc_policy,
    get_e8_kv_min_capability,
    is_e8_kv_apc_enabled,
    resolve_e8_kv_max_prefix_roots,
)
from subfp4.vllm_plugin import SubFP4Config, SubFP4E8Config, SubFP4MuseV5Config


# =============================================================================
# 1. Multi-Arch Detection (`sm_80..sm_121a`) & DGX Spark GB10 (`sm_121a`) Fix
# =============================================================================
@pytest.mark.parametrize(
    "cap, expected_e8kv, expected_mixed, expected_ops",
    [
        ((8, 0), "80", "80", "80"),
        ((8, 6), "86", "86", "86"),
        ((8, 9), "89", "89", "89"),
        ((9, 0), "90", "90", "90"),
        ((10, 0), "100", "100a", "100a"),
        ((10, 3), "103", "103a", "103a"),
        ((12, 0), "120", "120a", "120a"),
        ((12, 1), "121", "121a", "121a"),  # DGX Spark GB10 — MUST NOT hardcode 120a!
    ],
)
def test_detect_sm_arch_all_generations_and_dgx_spark(
    cap: tuple[int, int],
    expected_e8kv: str,
    expected_mixed: str,
    expected_ops: str,
) -> None:
    assert ops_e8_kv._detect_sm_arch(capability=cap) == expected_e8kv
    assert ops_mixed._detect_sm_arch(capability=cap) == expected_mixed
    assert ops_muse_v5._detect_sm_arch(capability=cap) == expected_mixed
    assert ops._detect_sm_arch(capability=cap) == expected_ops

    if cap[0] >= 10:
        assert ops_e8._detect_e8_arch(capability=cap) == expected_mixed
        assert ops_e8._detect_sm_arch(capability=cap) == expected_mixed
    else:
        with pytest.raises(RuntimeError, match="Blackwell"):
            ops_e8._detect_e8_arch(capability=cap)


def test_detect_sm_arch_rejects_pre_ampere() -> None:
    for mod in (ops_e8_kv, ops_mixed, ops_muse_v5):
        with pytest.raises(RuntimeError, match="sm_80"):
            mod._detect_sm_arch(capability=(7, 5))


def test_min_capability_and_w2a8_arch_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """E8-KV and default W2A16 mixed-codec configs support Ampere sm_80+; BiFP4/TriFP4/W2A8 remain Blackwell-guarded."""
    assert get_e8_kv_min_capability() == 80
    assert SubFP4E8Config.get_min_capability() == 80
    assert SubFP4MuseV5Config.get_min_capability() == 80
    assert SubFP4Config.get_min_capability() == 100

    # Even with SUBFP4_E8_W2A8=1, GPUs < sm_120 (e.g., RTX 3090 sm_86, H200 sm_90, B200 sm_100) keep W2A8 disabled!
    monkeypatch.setenv("SUBFP4_E8_W2A8", "1")
    monkeypatch.delenv("SUBFP4_E8_W2A16", raising=False)
    monkeypatch.delenv("SUBFP4_MIXED_W2A16", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    for cap in ((8, 6), (8, 9), (9, 0), (10, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0, _c=cap: _c)
        cfg = SubFP4E8Config.from_config({"format": "muse_mixed_v2"})
        assert cfg.mixed_v2_w2a8 is False
        assert cfg.muse_v5_w2a8 is False

    # On SM12x Blackwell (RTX 5090 sm_120 & DGX Spark GB10 sm_121), opt-in W2A8 activates cleanly.
    for cap in ((12, 0), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0, _c=cap: _c)
        cfg = SubFP4E8Config.from_config({"format": "muse_mixed_v2"})
        assert cfg.mixed_v2_w2a8 is True
        assert cfg.muse_v5_w2a8 is True


# =============================================================================
# 2. Bit-Exact CPU Parity of `subfp4_fp4_compat.cuh` LUTs & Software Shims
# =============================================================================
def _float_to_e2m1_rn_ref(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    sign = (u >> 28) & 0x8
    ax = abs(x)
    mag = 0
    mag += 1 if ax > 0.25 else 0
    mag += 1 if ax >= 0.75 else 0
    mag += 1 if ax > 1.25 else 0
    mag += 1 if ax >= 1.75 else 0
    mag += 1 if ax > 2.50 else 0
    mag += 1 if ax >= 3.50 else 0
    mag += 1 if ax > 5.00 else 0
    return sign | mag


def _float_to_e4m3_satfinite_ref(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    sign = (u >> 24) & 0x80
    abs_u = u & 0x7FFFFFFF
    if abs_u > 0x7F800000:
        return sign | 0x7F
    if abs_u >= 0x43E00000:
        return sign | 0x7E
    if abs_u >= 0x3C800000:
        res = ((abs_u - (120 << 23)) + 0x7FFFF + ((abs_u >> 20) & 1)) >> 20
        return sign | res
    abs_f = struct.unpack("<f", struct.pack("<I", abs_u))[0]
    q = int(np.rint(np.float32(abs_f * 512.0)))
    return sign | q


def test_fp4_fp8_compat_header_luts_and_sw_shims_bit_exact() -> None:
    """Verify every entry of `subfp4_fp4_compat.cuh` LUTs & RN software shims vs OCP/PyTorch specs."""
    assert FP4_COMPAT_CUH_PATH.is_file()
    txt = FP4_COMPAT_CUH_PATH.read_text(encoding="utf-8")

    m_e2m1 = re.search(r"SUBFP4_E2M1X2_TO_H2_LUT\[256\]\s*=\s*\{([^}]+)\}", txt)
    m_ue4 = re.search(r"SUBFP4_UE4M3_TO_F16_LUT\[128\]\s*=\s*\{([^}]+)\}", txt)
    assert m_e2m1 is not None and m_ue4 is not None

    e2m1_lut = [int(x, 16) for x in re.findall(r"0x([0-9A-Fa-f]{8})u", m_e2m1.group(1))]
    ue4_lut = [int(x, 16) for x in re.findall(r"0x([0-9A-Fa-f]{4})u", m_ue4.group(1))]
    assert len(e2m1_lut) == 256
    assert len(ue4_lut) == 128

    # 1. Exhaustive 256-entry E2M1x2 -> FP16x2 verification
    ocp_e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    ocp_f16 = [int(np.float16(v).view(np.uint16)) for v in ocp_e2m1]
    for b in range(256):
        lo_f16 = e2m1_lut[b] & 0xFFFF
        hi_f16 = (e2m1_lut[b] >> 16) & 0xFFFF
        assert lo_f16 == ocp_f16[b & 0xF]
        assert hi_f16 == ocp_f16[(b >> 4) & 0xF]

    # 2. Exhaustive 256-byte signed E4M3FN -> FP16 verification vs torch.float8_e4m3fn
    u256 = torch.arange(256, dtype=torch.uint8)
    ref_f16 = u256.view(torch.float8_e4m3fn).to(torch.float16).view(torch.uint16).tolist()
    for b in range(256):
        got_f16 = ue4_lut[b & 0x7F] | ((b & 0x80) << 8)
        if (b & 0x7F) == 0x7F:
            assert (got_f16 & 0x7FFF) > 0x7C00  # canonical FP16 NaN
        else:
            assert got_f16 == ref_f16[b], f"E4M3 mismatch at {b}: {got_f16:#x} != {ref_f16[b]:#x}"

    # 3. Exhaustive E2M1 RN tie-to-even + round-trip verification
    for code, val in enumerate(ocp_e2m1):
        assert _float_to_e2m1_rn_ref(val) == code
    # All 7 ties-to-even midpoints (both + and -)
    ties = [(0.25, 0), (0.75, 2), (1.25, 2), (1.75, 4), (2.5, 4), (3.5, 6), (5.0, 6)]
    for mid, even_code in ties:
        assert _float_to_e2m1_rn_ref(mid) == even_code
        assert _float_to_e2m1_rn_ref(-mid) == (even_code | 0x8)
    assert _float_to_e2m1_rn_ref(99.0) == 7 and _float_to_e2m1_rn_ref(-99.0) == 15

    # 4. Exhaustive E4M3FN satfinite RN verification across integers [-512..512] + all 126 midpoints
    e4_vals = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float().tolist()
    samples = [float(i) for i in range(-512, 513)] + [0.0, -0.0]
    for a, b in zip(e4_vals[:-1], e4_vals[1:]):
        mid = 0.5 * (a + b)
        samples.extend([
            mid,
            -mid,
            float(np.nextafter(np.float32(mid), np.float32(0.0))),
            float(np.nextafter(np.float32(mid), np.float32(1000.0))),
        ])
    t_ref = torch.tensor(samples, dtype=torch.float32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).tolist()
    for val, exp_b in zip(samples, t_ref):
        assert _float_to_e4m3_satfinite_ref(val) == exp_b, f"E4M3 SW mismatch for {val}"
    assert _float_to_e4m3_satfinite_ref(float("inf")) == 0x7E
    assert _float_to_e4m3_satfinite_ref(float("-inf")) == 0xFE
    assert (_float_to_e4m3_satfinite_ref(float("nan")) & 0x7F) == 0x7F


def test_cuda_sources_static_compat_and_c_abi_parity() -> None:
    """Static audit: zero unshimmed FP4/FP8 intrinsics in the 4 multi-arch .cu files & exact C-ABI arg parity."""
    csrc = Path(E8_KV_CU_PATH).parent
    for fname in (
        "subfp4_e8_kv_sm120.cu",
        "subfp4_mixed_sm120.cu",
        "subfp4_q8_nvfp4_sm120.cu",
        "subfp4_e8_scale4_sm120.cu",
    ):
        src = (csrc / fname).read_text(encoding="utf-8")
        assert '#include "subfp4_fp4_compat.cuh"' in src, f"{fname} missing compat header include"
        # Strip C/C++ comments before checking for raw intrinsics/headers
        no_comments = re.sub(r"//.*?$|/\*.*?\*/", "", src, flags=re.MULTILINE | re.DOTALL)
        assert "__nv_cvt_" not in no_comments, f"{fname} still contains unshimmed __nv_cvt_ call"
        assert "<cuda_fp4.h>" not in no_comments, f"{fname} still directly includes <cuda_fp4.h>"
        assert "<cuda_fp8.h>" not in no_comments, f"{fname} still directly includes <cuda_fp8.h>"

    # Verify MU_END_POS == 128 matches across CUDA and Python
    kv_src = E8_KV_CU_PATH.read_text(encoding="utf-8")
    assert "static constexpr int MU_END_POS = 128;" in kv_src
    assert MU_END_POS == 128
    assert MU_START_POS == 4
    assert SINK_TOKENS == 4

    # Verify exact C ABI parameter counts for updated E8-KV launchers match ops_e8_kv._configure_cdll_argtypes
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

    for fn_name in (
        "e8_kv_build_tok_meta_launch",
        "e8_kv_update_ctrl_and_mu_launch",
        "e8_kv_store_launch",
        "e8_kv_flash_decode_launch",
        "e8_kv_dequant_range_launch",
        "e8_kv_dequant_rot_range_launch",
        "e8_kv_rht128_bf16_launch",
        "e8_kv_fork_req_slot_launch",
    ):
        m = re.search(rf"(?:void|int)\s+{fn_name}\s*\(([^)]+)\)", kv_src, flags=re.DOTALL)
        assert m is not None, f"Could not parse C ABI prototype for {fn_name}"
        c_params = [p.strip() for p in m.group(1).split(",") if p.strip()]
        py_args = getattr(dlib, fn_name).argtypes
        assert len(c_params) == len(py_args), f"C ABI arg count mismatch on {fn_name}: C={len(c_params)} vs Py={len(py_args)}"


# =============================================================================
# 3. APC-Native `E8-KV` Prefix-Root Table Allocation Math & Toggle Behavior
# =============================================================================
def test_e8kv_apc_alignment_and_prefix_root_allocation_math() -> None:
    """Verify MU_END_POS=128 alignment and exact 17.11 MB (13L) prefix-root table allocation math."""
    assert MU_END_POS == 128
    assert DEFAULT_MAX_PREFIX_ROOTS == 256

    # e8_k2v2_qjl (enable_mu_centering=True): 5,140 B/root/layer -> 17,105,920 B (~17.11 MB) across 13 layers
    st_qjl = E8KVCacheSideState(layer_idx=3, H_kv=2, mode="e8_k2v2_qjl", device="cpu", max_reqs=16)
    assert st_qjl.center_start_pos == 128
    assert st_qjl.max_prefix_roots == 256
    assert st_qjl.side_state_nbytes() == 16 * 70_784
    assert st_qjl.prefix_root_nbytes() == 256 * 5_140
    assert st_qjl.prefix_root_nbytes() * 13 == 17_105_920
    assert st_qjl.total_side_state_nbytes() == st_qjl.side_state_nbytes() + st_qjl.prefix_root_nbytes()
    assert st_qjl.prefix_root_tag is not None and torch.all(st_qjl.prefix_root_tag == -1)
    assert st_qjl.prefix_root_mu is not None and tuple(st_qjl.prefix_root_mu.shape) == (256, 2, 128)
    assert st_qjl.prefix_root_sink_k is not None and tuple(st_qjl.prefix_root_sink_k.shape) == (256, 4, 2, 128)
    assert st_qjl.prefix_root_ctrl is not None and tuple(st_qjl.prefix_root_ctrl.shape) == (256, 4)

    # Selective invalidation by physical block b0
    st_qjl.prefix_root_tag[42] = 42
    st_qjl.prefix_root_ctrl[42, PROOT_FLAGS] = 1
    st_qjl.invalidate_prefix_root(42 + 256)  # different b0 sharing slot 42 -> MUST NOT clobber b0=42!
    assert int(st_qjl.prefix_root_tag[42].item()) == 42
    st_qjl.invalidate_prefix_root(42)  # exact b0=42 -> invalidates cleanly!
    assert int(st_qjl.prefix_root_tag[42].item()) == -1
    assert int(st_qjl.prefix_root_ctrl[42, PROOT_FLAGS].item()) == 0

    st_qjl.prefix_root_tag[7] = 7
    st_qjl.reset_side_state()
    assert torch.all(st_qjl.prefix_root_tag == -1)

    # e8_k4v2 (enable_mu_centering=False): no prefix_root_mu -> 4,116 B/root/layer
    st_k4v2 = E8KVCacheSideState(layer_idx=3, H_kv=2, mode="e8_k4v2", device="cpu", max_reqs=16)
    assert st_k4v2.prefix_root_mu is None
    assert st_k4v2.prefix_root_nbytes() == 256 * 4_116

    # max_prefix_roots=0 (APC disabled): 0 bytes prefix-root overhead
    st_no_apc = E8KVCacheSideState(layer_idx=3, H_kv=2, mode="e8_k2v2_qjl", device="cpu", max_reqs=16, max_prefix_roots=0)
    assert st_no_apc.prefix_root_nbytes() == 0
    assert st_no_apc.prefix_root_tag is None
    assert st_no_apc.prefix_root_ctrl is None
    assert st_no_apc.prefix_root_sink_k is None


def test_e8kv_apc_env_toggle_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify certified default-ON APC (`SUBFP4_E8_KV_ENABLE_APC=1`) and explicit opt-out (`=0`)."""
    monkeypatch.delenv("SUBFP4_E8_KV_ENABLE_APC", raising=False)
    monkeypatch.delenv("SUBFP4_E8_KV_ALLOW_PREFIX_CACHE", raising=False)
    monkeypatch.delenv("SUBFP4_E8_KV_MAX_PREFIX_ROOTS", raising=False)

    # Default (unset): APC enabled with 256 prefix roots and enable_prefix_caching preserved
    assert is_e8_kv_apc_enabled() is True
    assert resolve_e8_kv_max_prefix_roots() == 256

    for dt in E8_KV_DTYPE_SPEC:
        cfg = SimpleNamespace(cache_dtype=dt, enable_prefix_caching=True)
        kept = _apply_e8kv_apc_policy(cfg, "unit_test")
        assert kept is True and cfg.enable_prefix_caching is True

    monkeypatch.setenv("SUBFP4_E8_KV_MAX_PREFIX_ROOTS", "512")
    assert resolve_e8_kv_max_prefix_roots() == 512
    monkeypatch.delenv("SUBFP4_E8_KV_MAX_PREFIX_ROOTS", raising=False)

    # Explicit opt-out via SUBFP4_E8_KV_ENABLE_APC=0/false/no/off disables APC and allocates 0 roots
    for opt_out in ("0", "false", "no", "off"):
        monkeypatch.setenv("SUBFP4_E8_KV_ENABLE_APC", opt_out)
        assert is_e8_kv_apc_enabled() is False
        assert resolve_e8_kv_max_prefix_roots() == 0
        for dt in E8_KV_DTYPE_SPEC:
            cfg = SimpleNamespace(cache_dtype=dt, enable_prefix_caching=True)
            kept = _apply_e8kv_apc_policy(cfg, "unit_test")
            assert kept is False and cfg.enable_prefix_caching is False

    # Unrelated cache_dtype must remain untouched even when E8-KV APC is opted out
    cfg_auto = SimpleNamespace(cache_dtype="auto", enable_prefix_caching=True)
    assert _apply_e8kv_apc_policy(cfg_auto, "unit_test") is True
    assert cfg_auto.enable_prefix_caching is True

    # Legacy env opt-out also honored when primary var is unset
    monkeypatch.delenv("SUBFP4_E8_KV_ENABLE_APC", raising=False)
    monkeypatch.setenv("SUBFP4_E8_KV_ALLOW_PREFIX_CACHE", "0")
    assert is_e8_kv_apc_enabled() is False
    assert resolve_e8_kv_max_prefix_roots() == 0

    # Explicit SUBFP4_E8_KV_ENABLE_APC=1 overrides legacy=0
    monkeypatch.setenv("SUBFP4_E8_KV_ENABLE_APC", "1")
    assert is_e8_kv_apc_enabled() is True
    assert resolve_e8_kv_max_prefix_roots() == 256


def test_new_z3_theorems_directly() -> None:
    """Directly verify both APC and multi-arch LUT Z3 SMT theorems (UNSAT + non-vacuous bug catches)."""
    pytest.importorskip("z3")
    from subfp4.z3_proofs import (
        verify_e8kv_apc_t1_atomic_b0_root_and_invalidation,
        verify_e8kv_apc_t2_lut_compat_exactness,
    )

    r1 = verify_e8kv_apc_t1_atomic_b0_root_and_invalidation()
    assert r1.status == "PROVED (UNSAT)" and r1.bug_caught is True, r1

    r2 = verify_e8kv_apc_t2_lut_compat_exactness()
    assert r2.status == "PROVED (UNSAT)" and r2.bug_caught is True, r2


def test_model_runner_v2_slot_alignment_lifo_partial_and_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Regression test for vLLM 0.36+ ModelRunner V2 (`prepare_inputs` + `finish_requests`):
      1. LIFO-reversed `req_states.req_id_to_index` MUST NOT reverse slot assignments vs `batch_req_state.req_ids`.
      2. Partial-batch scheduling (e.g. 2 of 8 live reqs) MUST NOT evict the other 6 live requests!
      3. Padded CUDA Graph tail slots `[n:cap]` MUST be `(-1, 0)`.
      4. Step-1 deferred binding (before `_SLOT_MGR` is created) MUST bind immediately when `_SLOT_MGR` initializes.
      5. `finish_requests` MUST release finished slots and zero GPU slot arrays once idle.
    """
    import subfp4.vllm_e8_kv_plugin as plug

    monkeypatch.setattr(plug, "_SLOT_MGR", None)
    monkeypatch.setattr(plug, "_PENDING_REQ_IDS", None)
    monkeypatch.setattr(plug, "_PENDING_LIVE_IDS", None)
    monkeypatch.setattr(plug, "_LAYER_STATES", [])

    class _MockRunnerV2:
        def __init__(self) -> None:
            # LIFO-reversed index allocation matching vLLM 0.36 RequestState!
            self.req_states = SimpleNamespace(req_id_to_index={})

        def finish_requests(self, scheduler_output: SimpleNamespace) -> None:
            for rid in getattr(scheduler_output, "finished_req_ids", []) or []:
                self.req_states.req_id_to_index.pop(rid, None)

        def prepare_inputs(
            self,
            scheduler_output: SimpleNamespace,
            batch_req_state: SimpleNamespace,
            batch_desc: Any = None,
            num_active_loras: int = 0,
        ) -> SimpleNamespace:
            return SimpleNamespace(req_ids=list(batch_req_state.req_ids))

    assert plug._patch_runner_class(_MockRunnerV2) is True
    runner = _MockRunnerV2()

    # Step 1 (prefill of 8 concurrent reqs BEFORE _SLOT_MGR exists; LIFO req_id_to_index reversed!)
    all_8 = [f"req_{i}" for i in range(8)]
    runner.req_states.req_id_to_index = {rid: 7 - i for i, rid in enumerate(all_8)}
    runner.prepare_inputs(
        SimpleNamespace(finished_req_ids=[], num_scheduled_tokens={r: 256 for r in all_8}),
        SimpleNamespace(req_ids=list(all_8)),
    )
    mgr = plug._get_or_create_slot_mgr(max_reqs=8, device=torch.device("cpu"))
    step1_se = {rid: mgr.get_seq_slot_epoch(i) for i, rid in enumerate(all_8)}
    assert len({s for s, _ in step1_se.values()}) == 8
    # Padded tail slot 8 must be (-1, 0)
    sl10, ep10 = mgr.get_batch_tensors(10)
    assert sl10[8:].tolist() == [-1, -1]
    assert ep10[8:].tolist() == [0, 0]

    # Step 2 (partial batch: only req_0 and req_5 scheduled while all 8 remain live!)
    # Even though free_slots == 0 < n == 2, NONE of the other 6 live reqs may be evicted!
    runner.prepare_inputs(
        SimpleNamespace(finished_req_ids=[], num_scheduled_tokens={"req_0": 1, "req_5": 1}),
        SimpleNamespace(req_ids=["req_0", "req_5"]),
    )
    assert mgr.get_seq_slot_epoch(0) == step1_se["req_0"]
    assert mgr.get_seq_slot_epoch(1) == step1_se["req_5"]
    sl8, ep8 = mgr.get_batch_tensors(8)
    assert sl8[2:8].tolist() == [-1] * 6
    assert ep8[2:8].tolist() == [0] * 6
    assert len(mgr._req_map) == 8  # All 6 unscheduled live requests preserved!

    # Step 3 (all 8 decode together again, reordered): every request MUST keep its exact Step-1 (slot, epoch)!
    rev_8 = list(reversed(all_8))
    runner.prepare_inputs(
        SimpleNamespace(finished_req_ids=[], num_scheduled_tokens={r: 1 for r in rev_8}),
        SimpleNamespace(req_ids=rev_8),
    )
    for i, rid in enumerate(rev_8):
        assert mgr.get_seq_slot_epoch(i) == step1_se[rid]

    # Step 4 (finish req_2 & req_6, add req_8 & req_9): freed slots reused with strictly newer epochs!
    fin_out = SimpleNamespace(finished_req_ids=["req_2", "req_6"], num_scheduled_tokens={})
    runner.finish_requests(fin_out)
    assert "req_2" not in mgr._req_map and "req_6" not in mgr._req_map
    runner.req_states.req_id_to_index["req_8"] = 5
    runner.req_states.req_id_to_index["req_9"] = 1
    next_batch = ["req_8", "req_0", "req_9"]
    runner.prepare_inputs(
        SimpleNamespace(finished_req_ids=[], num_scheduled_tokens={r: 1 for r in next_batch}),
        SimpleNamespace(req_ids=next_batch),
    )
    assert mgr.get_seq_slot_epoch(1) == step1_se["req_0"]
    assert mgr.get_seq_slot_epoch(0)[0] in (step1_se["req_2"][0], step1_se["req_6"][0])
    assert mgr.get_seq_slot_epoch(0)[1] > max(e for _, e in step1_se.values())

    # Step 5 (finish all remaining requests): GPU slot/epoch arrays cleanly cleared to (-1, 0)!
    runner.finish_requests(SimpleNamespace(finished_req_ids=list(mgr._req_map.keys())))
    assert len(mgr._req_map) == 0
    sl_fin, ep_fin = mgr.get_batch_tensors(8)
    assert sl_fin.tolist() == [-1] * 8
    assert ep_fin.tolist() == [0] * 8
