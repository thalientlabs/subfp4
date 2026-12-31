"""Zero-GPU CPU smoke tests for subfp4 packaging, codebook math, CLI hygiene & Hub resolver."""
from __future__ import annotations

import json
import os
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import subfp4
from subfp4.checkpoint import is_hf_repo_id
from subfp4.cli import _extract_tp_size, _redact_cmd_for_log
from subfp4.e8_codebook import (
    E2M1_TABLE_F32,
    decode_all_65536_rm13,
    decode_unified_2kb_u32_scalar,
    make_unified_tbl_528,
)


def test_version_and_public_exports() -> None:
    assert subfp4.__version__ == "0.7.0"
    for attr in (
        "pack_e8", "e8_gemm", "e8_gemm_w2a8", "e8_gemm_w2a16",
        "e8_moe_gemm", "e8_moe_gemm_w2a8", "e8_dequant", "bifp4_gemm", "trifp4_gemm",
        "E8KVCacheSideState", "compile_e8_kv_lib", "e8_kv_flash_decode",
        "HetMoEBucket", "pack_e8_12b_u8", "e8_12b_dense_gemm", "e8_het_moe_forward",
        "NVMePreadLRUEngramTable",
        "PACKED_MUSE_MIXED_V2_FORMAT", "SubFP4MixedRuntime",
        "e8_table16_gemm", "trellis_l14_gemm", "e8_res24_gemm", "e8_hot_nvfp4_r64_lm_head",
    ):
        assert hasattr(subfp4, attr), f"Missing export: {attr}"


def test_e8_codebook_cardinality_and_e2m1_exactness() -> None:
    u32_all, f32_all = decode_all_65536_rm13()
    assert u32_all.shape == (65536,)
    assert f32_all.shape == (65536, 8)

    # Mode-0 is an exact bijection onto all 32,768 even-parity half-integer vectors in {+-0.5, +-1.5}^8
    m0_unique = np.unique(f32_all[:32768], axis=0)
    assert len(m0_unique) == 32768

    # Full 16-bit codebook selects exactly 63,073 unique E8 ∩ E2M1^8 vectors
    all_unique = np.unique(f32_all, axis=0)
    assert len(all_unique) == 63073

    # Every coordinate lies strictly on NVIDIA OCP E2M1 grid with 0.0 rounding error
    legal = set(float(v) for v in E2M1_TABLE_F32)
    found = set(float(v) for v in np.unique(f32_all))
    assert found.issubset(legal), f"Illegal E2M1 coords: {found - legal}"

    # Unified 2.06 KB SMEM decoder matches vectorized analytical decode bit-for-bit
    tbl_528 = make_unified_tbl_528()
    assert tbl_528.shape == (528,)
    for code in (0, 1, 12345, 32767, 32768, 45000, 65535):
        assert decode_unified_2kb_u32_scalar(code, tbl_528) == int(u32_all[code])


def test_hf_repo_id_classifier() -> None:
    assert is_hf_repo_id("ThalientLabs/DeepSeek-V4.1-Flash-552B-E8-SubFP4")
    assert is_hf_repo_id("meta-models/Muse-Glimmer-1.5-30B-assistant")
    assert not is_hf_repo_id("./local_model")
    assert not is_hf_repo_id("/cache/release_fleet/DeepSeek-V4.1-Flash-552B-E8-SubFP4")
    assert not is_hf_repo_id(r"C:\models\foo")
    assert is_hf_repo_id("gpt2")
    assert not is_hf_repo_id("too/many/slashes")


def test_cli_secret_redaction() -> None:
    cmd = [
        "vllm",
        "serve",
        "ThalientLabs/Muse-Glimmer-1.5-30B-E8-SubFP4",
        "--api-key",
        "sk-super-secret-value",
        "--hf-token=hf_another_secret",
        "--port",
        "8000",
    ]
    redacted = _redact_cmd_for_log(cmd)
    assert isinstance(redacted, str)
    assert "sk-super-secret-value" not in redacted
    assert "hf_another_secret" not in redacted
    assert "<REDACTED>" in redacted


def test_cli_extract_tp_size() -> None:
    assert _extract_tp_size([]) == 1
    assert _extract_tp_size(["--port", "8000"]) == 1
    assert _extract_tp_size(["--tensor-parallel-size", "2"]) == 2
    assert _extract_tp_size(["--tensor-parallel-size=4"]) == 4
    assert _extract_tp_size(["-tp", "2"]) == 2
    assert _extract_tp_size(["-tp=8"]) == 8


def test_tp2_moe_sharding_and_rht128_invariants() -> None:
    """
    Verify exact TP=2 sharding for DeepSeek-V4.1 dimensions (`D=5120`, `I=2304 -> I_part=1152`),
    confirming `RHT_128` slice alignment (`1152 % 128 == 0`), 3D packed & per-expert loading,
    zero-error `w2` K256 padding (`1152 -> 1280`), and bit-exact rank0+rank1 reconstruction.
    """
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from subfp4.vllm_plugin import (
        SubFP4Config,
        SubFP4E8MoEMethod,
        _append_zero_k128_block,
        _resolve_tp_rank_and_size,
    )

    E, D, I_full = 2, 512, 2304  # exact DeepSeek-V4.1 I_e=2304 -> I_part=1152 (9*128, %256!=0)
    tp_size = 2
    I_part = I_full // tp_size
    assert I_part == 1152 and (I_part % 128 == 0)

    qcfg = SubFP4Config(mode="e8", format="packed_e8_v1", group_size=128, apply_rht128=True)
    g = torch.Generator().manual_seed(42)

    w13_codes_full = torch.randint(0, 65535, (E, 2 * I_full, D // 8), generator=g, dtype=torch.int32).to(torch.uint16)
    w13_scales_full = torch.randint(1, 127, (E, 2 * I_full, D // 128), generator=g, dtype=torch.int32).to(torch.uint8)
    w13_alpha_full = torch.rand((E, 2 * I_full), generator=g, dtype=torch.float32) + 0.1
    w13_rht_full = (torch.randint(0, 2, (D,), generator=g, dtype=torch.int8) * 2 - 1)

    w2_codes_full = torch.randint(0, 65535, (E, D, I_full // 8), generator=g, dtype=torch.int32).to(torch.uint16)
    w2_scales_full = torch.randint(1, 127, (E, D, I_full // 128), generator=g, dtype=torch.int32).to(torch.uint8)
    w2_alpha_full = torch.rand((E, D), generator=g, dtype=torch.float32) + 0.1
    w2_rht_full = (torch.randint(0, 2, (I_full,), generator=g, dtype=torch.int8) * 2 - 1)

    ranks: list[nn.Module] = []
    for r in range(tp_size):
        layer = nn.Module()
        layer.moe_config = SimpleNamespace(
            is_act_and_mul=True,
            moe_parallel_config=SimpleNamespace(tp_rank=r, tp_size=tp_size),
        )
        assert _resolve_tp_rank_and_size(layer) == (r, tp_size)
        meth = SubFP4E8MoEMethod(qcfg, moe=layer.moe_config)
        meth.create_weights(layer, num_experts=E, hidden_size=D, intermediate_size_per_partition=I_part, params_dtype=torch.bfloat16)

        layer.w13_e8_codes.weight_loader(layer.w13_e8_codes, w13_codes_full)
        layer.w13_e8_scales.weight_loader(layer.w13_e8_scales, w13_scales_full)
        layer.w13_e8_alpha_row.weight_loader(layer.w13_e8_alpha_row, w13_alpha_full)
        layer.w13_e8_rht_signs.weight_loader(layer.w13_e8_rht_signs, w13_rht_full)

        layer.w2_e8_codes.weight_loader(layer.w2_e8_codes, w2_codes_full)
        layer.w2_e8_scales.weight_loader(layer.w2_e8_scales, w2_scales_full)
        layer.w2_e8_alpha_row.weight_loader(layer.w2_e8_alpha_row, w2_alpha_full)
        layer.w2_e8_rht_signs.weight_loader(layer.w2_e8_rht_signs, w2_rht_full)
        ranks.append(layer)

    # Reconstruct full tensors from rank 0 + rank 1 and verify bit-exact equality!
    g0, u0 = ranks[0].w13_e8_codes.chunk(2, dim=1)
    g1, u1 = ranks[1].w13_e8_codes.chunk(2, dim=1)
    assert torch.equal(torch.cat([g0, g1, u0, u1], dim=1), w13_codes_full)

    sg0, su0 = ranks[0].w13_e8_scales.chunk(2, dim=1)
    sg1, su1 = ranks[1].w13_e8_scales.chunk(2, dim=1)
    assert torch.equal(torch.cat([sg0, sg1, su0, su1], dim=1), w13_scales_full)

    ag0, au0 = ranks[0].w13_e8_alpha_row.chunk(2, dim=1)
    ag1, au1 = ranks[1].w13_e8_alpha_row.chunk(2, dim=1)
    assert torch.equal(torch.cat([ag0, ag1, au0, au1], dim=1), w13_alpha_full)

    assert torch.equal(ranks[0].w13_e8_rht_signs, w13_rht_full)
    assert torch.equal(ranks[1].w13_e8_rht_signs, w13_rht_full)

    assert torch.equal(torch.cat([ranks[0].w2_e8_codes, ranks[1].w2_e8_codes], dim=2), w2_codes_full)
    assert torch.equal(torch.cat([ranks[0].w2_e8_scales, ranks[1].w2_e8_scales], dim=2), w2_scales_full)
    assert torch.equal(ranks[0].w2_e8_alpha_row, w2_alpha_full)
    assert torch.equal(ranks[1].w2_e8_alpha_row, w2_alpha_full)
    assert torch.equal(torch.cat([ranks[0].w2_e8_rht_signs, ranks[1].w2_e8_rht_signs], dim=0), w2_rht_full)

    # Verify zero-K128 block pad (1152 -> 1280) preserves exact K%256==0 and appends pure zeros
    c2_pad, s2_pad, r2_pad = _append_zero_k128_block(
        ranks[0].w2_e8_codes.data, ranks[0].w2_e8_scales.data, ranks[0].w2_e8_rht_signs.data
    )
    assert c2_pad.shape == (E, D, 1280 // 8)
    assert s2_pad.shape == (E, D, 1280 // 128)
    assert r2_pad is not None and r2_pad.shape == (1280,)
    assert torch.all(c2_pad[:, :, 1152 // 8 :] == 0x8000)
    assert torch.all(s2_pad[:, :, 1152 // 128 :] == 0)
    assert torch.equal(c2_pad[:, :, : 1152 // 8], ranks[0].w2_e8_codes.data)

    # Also verify per-expert TP=2 loader matches 3D packed loader bit-for-bit
    layer_pe = nn.Module()
    layer_pe.moe_config = SimpleNamespace(
        is_act_and_mul=True,
        moe_parallel_config=SimpleNamespace(tp_rank=1, tp_size=tp_size),
    )
    SubFP4E8MoEMethod(qcfg, moe=layer_pe.moe_config).create_weights(
        layer_pe, num_experts=E, hidden_size=D, intermediate_size_per_partition=I_part, params_dtype=torch.bfloat16
    )
    for eid in range(E):
        layer_pe.w13_e8_codes.weight_loader(layer_pe.w13_e8_codes, w13_codes_full[eid, :I_full], shard_id="w1", expert_id=eid)
        layer_pe.w13_e8_codes.weight_loader(layer_pe.w13_e8_codes, w13_codes_full[eid, I_full:], shard_id="w3", expert_id=eid)
        layer_pe.w2_e8_codes.weight_loader(layer_pe.w2_e8_codes, w2_codes_full[eid], shard_id="w2", expert_id=eid)
    assert torch.equal(layer_pe.w13_e8_codes, ranks[1].w13_e8_codes)
    assert torch.equal(layer_pe.w2_e8_codes, ranks[1].w2_e8_codes)


def test_tp2_linear_rht_signs_loader() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from subfp4.vllm_plugin import _make_linear_rht_signs_loader

    full_signs = (torch.arange(512, dtype=torch.int8) % 2) * 2 - 1
    out_parts = []
    for r in range(2):
        layer = nn.Module()
        layer.tp_rank = r
        layer.tp_size = 2
        p = nn.Parameter(torch.empty((256,), dtype=torch.int8), requires_grad=False)
        loader = _make_linear_rht_signs_loader(layer)
        loader(p, full_signs)
        out_parts.append(p.data.clone())
    assert torch.equal(torch.cat(out_parts, dim=0), full_signs)


def test_tp2_sharded_engram_safetensor_streaming() -> None:
    """Verify `_stream_safetensor_into_tensor_inplace(..., row_start=...)` streams exact TP=2 slices."""
    if not hasattr(os, "pread"):
        pytest.skip("os.pread unavailable on this OS")
    torch = pytest.importorskip("torch")
    from subfp4.vllm_plugin import _stream_safetensor_into_tensor_inplace

    full = torch.arange(100 * 16, dtype=torch.uint8).reshape(100, 16)
    raw_bytes = full.numpy().tobytes()
    hdr = json.dumps({"engram.embed.weight": {"dtype": "U8", "shape": [100, 16], "data_offsets": [0, len(raw_bytes)]}}).encode("utf-8")
    with tempfile.TemporaryDirectory() as td:
        sf = Path(td) / "engram_test.safetensors"
        sf.write_bytes(struct.pack("<Q", len(hdr)) + hdr + raw_bytes)

        dst0 = torch.empty((40, 16), dtype=torch.uint8)
        dst1 = torch.empty((60, 16), dtype=torch.uint8)
        nb0, _ = _stream_safetensor_into_tensor_inplace(sf, "engram.embed.weight", dst0, num_workers=2, chunk_bytes=128, row_start=0)
        nb1, _ = _stream_safetensor_into_tensor_inplace(sf, "engram.embed.weight", dst1, num_workers=2, chunk_bytes=128, row_start=40)
        assert nb0 == 40 * 16 and nb1 == 60 * 16
        assert torch.equal(torch.cat([dst0, dst1], dim=0), full)


def test_mixed_precision_config_gs16_and_verify() -> None:
    """
    Verify additive mixed-precision config (`spine_mxfp8`, `mxfp4_layers`, `e8_gs16_layers`,
    `e8_w2_gs16_layers`), `gs=16` `_append_zero_k128_block` TP=2 padding, and `verify_e8_checkpoint`.
    """
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from safetensors.torch import save_file
    from subfp4.checkpoint import verify_e8_checkpoint
    from subfp4.vllm_plugin import (
        SubFP4Config,
        SubFP4E8MoEMethod,
        _append_zero_k128_block,
        _extract_layer_idx_from_prefix,
    )

    # Backward compatibility: default config keeps weight_block_size=None and empty layer sets
    cfg_v1 = SubFP4Config.from_config({"mode": "e8", "format": "packed_e8_v1", "group_size": 128})
    assert cfg_v1.spine_mxfp8 is False
    assert cfg_v1.weight_block_size is None
    assert len(cfg_v1.mxfp4_layers) == 0 and len(cfg_v1.e8_gs16_layers) == 0

    # Mixed-precision v2 config
    cfg_v2 = SubFP4Config.from_config({
        "mode": "e8",
        "format": "packed_e8_v1",
        "group_size": 128,
        "spine_mxfp8": True,
        "mxfp4_layers": [0, 39],
        "e8_gs16_layers": [1, 2],
        "e8_w2_gs16_layers": [3],
        "quantize_linear": False,
        "quantize_moe": True,
    })
    assert cfg_v2.spine_mxfp8 is True
    assert cfg_v2.weight_block_size == [32, 32]
    assert cfg_v2.mxfp4_layers == frozenset({0, 39})
    assert cfg_v2.e8_gs16_layers == frozenset({1, 2})
    assert cfg_v2.e8_w2_gs16_layers == frozenset({3})
    assert _extract_layer_idx_from_prefix("model.layers.17.ffn.experts") == 17
    assert _extract_layer_idx_from_prefix("layers.0.ffn.experts") == 0

    # Per-projection gs=16 / gs=128 create_weights + gs=16 TP=2 K256 pad (`1152 -> 1280`)
    E, D, I_part = 2, 512, 1152
    layer = nn.Module()
    layer.moe_config = SimpleNamespace(
        is_act_and_mul=True,
        moe_parallel_config=SimpleNamespace(tp_rank=0, tp_size=2),
    )
    meth = SubFP4E8MoEMethod(cfg_v2, moe=layer.moe_config, w13_group_size=128, w2_group_size=16)
    meth.create_weights(layer, num_experts=E, hidden_size=D, intermediate_size_per_partition=I_part, params_dtype=torch.bfloat16)
    assert tuple(layer.w13_e8_scales.shape) == (E, 2 * I_part, D // 128)
    assert tuple(layer.w2_e8_scales.shape) == (E, D, I_part // 16)

    c2_pad, s2_pad, r2_pad = _append_zero_k128_block(
        layer.w2_e8_codes.data, layer.w2_e8_scales.data, layer.w2_e8_rht_signs.data, group_size=16
    )
    assert c2_pad.shape == (E, D, 1280 // 8)
    assert s2_pad.shape == (E, D, 1280 // 16)
    assert r2_pad is not None and r2_pad.shape == (1280,)
    assert torch.all(s2_pad[:, :, I_part // 16 :] == 0)

    # Mixed checkpoint verification (L0 MXFP4, L1 E8-gs16, L2 E8-w2-gs16, L3 E8-gs128)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        qcfg = {
            "quant_method": "subfp4",
            "mode": "e8",
            "format": "packed_e8_v1",
            "codebook": "E8-E2M1-1KB-RM13",
            "group_size": 128,
            "scale_dtype": "ue4m3",
            "apply_rht128": True,
            "spine_mxfp8": True,
            "mxfp4_layers": [0],
            "e8_gs16_layers": [1],
            "e8_w2_gs16_layers": [2],
        }
        (tp / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "quantization_config": qcfg}), encoding="utf-8")
        (tp / "subfp4_config.json").write_text(json.dumps(qcfg), encoding="utf-8")
        tensors = {
            "layers.0.ffn.experts.0.w1.weight": torch.zeros((64, 64), dtype=torch.uint8),
            "layers.0.ffn.experts.0.w1.scale": torch.zeros((64, 4), dtype=torch.uint8),
            "layers.1.ffn.experts.w13_e8_codes": torch.zeros((2, 128, 16), dtype=torch.uint16),
            "layers.1.ffn.experts.w13_e8_scales": torch.zeros((2, 128, 8), dtype=torch.uint8),
            "layers.1.ffn.experts.w13_e8_alpha_row": torch.ones((2, 128), dtype=torch.float32),
            "layers.1.ffn.experts.w13_e8_rht_signs": torch.ones((128,), dtype=torch.int8),
            "layers.1.ffn.experts.w2_e8_codes": torch.zeros((2, 128, 16), dtype=torch.uint16),
            "layers.1.ffn.experts.w2_e8_scales": torch.zeros((2, 128, 8), dtype=torch.uint8),
            "layers.1.ffn.experts.w2_e8_alpha_row": torch.ones((2, 128), dtype=torch.float32),
            "layers.1.ffn.experts.w2_e8_rht_signs": torch.ones((128,), dtype=torch.int8),
            "layers.2.ffn.experts.w13_e8_codes": torch.zeros((2, 128, 16), dtype=torch.uint16),
            "layers.2.ffn.experts.w13_e8_scales": torch.zeros((2, 128, 1), dtype=torch.uint8),
            "layers.2.ffn.experts.w13_e8_alpha_row": torch.ones((2, 128), dtype=torch.float32),
            "layers.2.ffn.experts.w13_e8_rht_signs": torch.ones((128,), dtype=torch.int8),
            "layers.2.ffn.experts.w2_e8_codes": torch.zeros((2, 128, 16), dtype=torch.uint16),
            "layers.2.ffn.experts.w2_e8_scales": torch.zeros((2, 128, 8), dtype=torch.uint8),
            "layers.2.ffn.experts.w2_e8_alpha_row": torch.ones((2, 128), dtype=torch.float32),
            "layers.2.ffn.experts.w2_e8_rht_signs": torch.ones((128,), dtype=torch.int8),
        }
        save_file(tensors, str(tp / "model.safetensors"))
        res = verify_e8_checkpoint(tp, deep_check=True)
        assert res["ok"] is True, res["errors"]
        assert res["errors"] == []
        assert res["warnings"] == []
        assert res["e8_moe_layers"] == 2
        assert res["mxfp4_moe_layers"] == 1
        assert res["spine_mxfp8"] is True


def test_w2a8_cli_compile_tag_and_e8_dspark_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--e8-w2a8` CLI flag, AOT compile-hash tag isolation, and `e8_dspark` checkpoint verification."""
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from subfp4.checkpoint import verify_e8_checkpoint
    from subfp4.cli import main as cli_main
    from subfp4.vllm_plugin import SubFP4Config, _subfp4_runtime_compile_tag

    # CLI conflict guard: --e8-w2a8 + --e8-w2a16 must be rejected cleanly (rc=2)
    rc_bad = cli_main(["serve", "/tmp/nonexistent", "--e8-w2a8", "--e8-w2a16", "--dry-run"])
    assert rc_bad == 2

    # Compile-hash tag distinguishes w2a8 vs w2a16 vs default w2a4
    monkeypatch.delenv("SUBFP4_E8_W2A16", raising=False)
    monkeypatch.delenv("SUBFP4_E8_W2A8", raising=False)
    assert "w2a8" not in _subfp4_runtime_compile_tag()
    monkeypatch.setenv("SUBFP4_E8_W2A8", "1")
    assert "w2a8" in _subfp4_runtime_compile_tag()
    cfg_a8 = SubFP4Config.from_config({"mode": "e8", "format": "packed_e8_v1", "e8_dspark": True, "dspark_group_size": 128})
    assert cfg_a8.e8_w2a8 is True and cfg_a8.e8_w2a16 is False
    assert cfg_a8.e8_dspark is True and cfg_a8.dspark_group_size == 128

    # Default backward compatibility: e8_dspark defaults to False
    cfg_def = SubFP4Config.from_config({"mode": "e8", "format": "packed_e8_v1"})
    assert cfg_def.e8_dspark is False

    # Verify checkpoint with E8-quantized mtp.0..2 DSpark experts passes verify_e8_checkpoint cleanly
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        qcfg = {
            "quant_method": "subfp4",
            "mode": "e8",
            "format": "packed_e8_v1",
            "codebook": "E8-E2M1-1KB-RM13",
            "group_size": 128,
            "scale_dtype": "ue4m3",
            "apply_rht128": True,
            "e8_dspark": True,
            "dspark_group_size": 128,
        }
        (tp / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "quantization_config": qcfg}), encoding="utf-8")
        (tp / "subfp4_config.json").write_text(json.dumps(qcfg), encoding="utf-8")
        tensors = {
            "layers.0.ffn.experts.w13_e8_codes": torch.zeros((2, 128, 16), dtype=torch.uint16),
            "layers.0.ffn.experts.w13_e8_scales": torch.zeros((2, 128, 1), dtype=torch.uint8),
            "layers.0.ffn.experts.w13_e8_alpha_row": torch.ones((2, 128), dtype=torch.float32),
            "layers.0.ffn.experts.w13_e8_rht_signs": torch.ones((128,), dtype=torch.int8),
            "layers.0.ffn.experts.w2_e8_codes": torch.zeros((2, 128, 16), dtype=torch.uint16),
            "layers.0.ffn.experts.w2_e8_scales": torch.zeros((2, 128, 1), dtype=torch.uint8),
            "layers.0.ffn.experts.w2_e8_alpha_row": torch.ones((2, 128), dtype=torch.float32),
            "layers.0.ffn.experts.w2_e8_rht_signs": torch.ones((128,), dtype=torch.int8),
            "mtp.0.ffn.experts.w13_e8_codes": torch.zeros((2, 128, 16), dtype=torch.uint16),
            "mtp.0.ffn.experts.w13_e8_scales": torch.zeros((2, 128, 1), dtype=torch.uint8),
            "mtp.0.ffn.experts.w13_e8_alpha_row": torch.ones((2, 128), dtype=torch.float32),
            "mtp.0.ffn.experts.w13_e8_rht_signs": torch.ones((128,), dtype=torch.int8),
            "mtp.0.ffn.experts.w2_e8_codes": torch.zeros((2, 128, 16), dtype=torch.uint16),
            "mtp.0.ffn.experts.w2_e8_scales": torch.zeros((2, 128, 1), dtype=torch.uint8),
            "mtp.0.ffn.experts.w2_e8_alpha_row": torch.ones((2, 128), dtype=torch.float32),
            "mtp.0.ffn.experts.w2_e8_rht_signs": torch.ones((128,), dtype=torch.int8),
        }
        save_file(tensors, str(tp / "model.safetensors"))
        res = verify_e8_checkpoint(tp, deep_check=True)
        assert res["ok"] is True, res["errors"]
        assert res["e8_dspark"] is True
        assert res["e8_dspark_layers"] == 1
        assert res["e8_moe_layers"] == 2


def test_v060_e8_kv_het12b_cli_and_s16_dedup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify v0.6.0 E8-KV / Het12b API imports, CLI `--e8-kv` forwarding, NVMe LRU parity, & S16_ue 0.500 bpw."""
    torch = pytest.importorskip("torch")
    from subfp4 import nvme_engram_lru, ops_e8, ops_e8_het12b, ops_e8_kv, vllm_e8_kv_plugin, vllm_het12b_plugin
    from subfp4.cli import main as cli_main

    # 1. Verify E8-KV constants & vLLM dtype specs
    assert ops_e8_kv.MU_SLOTS == 512
    assert ops_e8_kv.PAGE_BYTES_K4V2 == 1696
    assert ops_e8_kv.PAGE_BYTES_K2V2 == 1344
    assert vllm_e8_kv_plugin.E8_KV_DTYPE_SPEC["e8_k2v2_qjl"]["state_content_bytes"] == 84
    assert vllm_e8_kv_plugin.E8_KV_DTYPE_SPEC["e8_k4v2"]["state_content_bytes"] == 106
    assert ops_e8_kv.choose_num_splits(1, 262144, H_kv=2, sm_count=188) % 4 == 0

    # 2. Verify packaged CUDA sources & headers exist inside wheel tree
    for fname in (
        "subfp4_e8_dense.cu",
        "subfp4_e8_moe.cu",
        "subfp4_e8_w2a8.cu",
        "subfp4_e8_kv_sm120.cu",
        "subfp4_e8_het12b_sm120.cu",
        "subfp4_mixed_sm120.cu",
        "e8_lut_const.cuh",
        "e8_12b_lut_const.cuh",
        "e8_8b_lut_const.cuh",
    ):
        assert (ops_e8.CSRC_DIR / fname).is_file(), f"Missing packaged csrc file: {fname}"
    assert ops_e8_het12b.CU_PATH.is_file()
    assert ops_e8_het12b.LUT12_PATH.is_file()
    assert hasattr(vllm_het12b_plugin, "register_het12b_vllm_plugin")

    # 3. Verify deduplicated sm_120a S16_ue shape (0.500 bpw = N * K / 16 bytes, NOT 1.000 bpw!)
    ops_src = Path(ops_e8.__file__).read_text(encoding="utf-8")
    assert "(N // 64, num_g, 4, 16, 2)" in ops_src
    assert "(E, N // 64, num_g, 4, 16, 2)" in ops_src
    assert "(N // 64, num_g, 4, 32, 2)" not in ops_src
    assert "(E, N // 64, num_g, 4, 32, 2)" not in ops_src
    N_t, K_t = 19968, 6656
    s16_dedup_bytes = (N_t // 64) * (K_t // 128) * 4 * 16 * 2 * 4
    assert s16_dedup_bytes == (N_t * K_t) // 16

    # 4. Verify CLI `--e8-kv` forwarding & `SUBFP4_E8_KV` env var + hybrid 12b/16b auto-quantization
    monkeypatch.delenv("SUBFP4_E8_KV", raising=False)
    rc_kv = cli_main(["serve", "/tmp/nonexistent", "--e8-kv", "e8_k2v2_qjl", "--dry-run"])
    assert rc_kv == 0
    out_kv = capsys.readouterr().out
    assert "--kv-cache-dtype e8_k2v2_qjl" in out_kv
    assert "--kv-cache-dtype-skip-layers sliding_window" in out_kv
    assert "--block-size 128" in out_kv
    assert "--attention-backend TRITON_ATTN" in out_kv

    monkeypatch.setenv("SUBFP4_E8_KV", "e8_k4v2")
    rc_env = cli_main(["serve", "/tmp/nonexistent", "--dry-run"])
    assert rc_env == 0
    out_env = capsys.readouterr().out
    assert "--kv-cache-dtype e8_k4v2" in out_env

    monkeypatch.setenv("SUBFP4_E8_KV", "invalid_kv_mode")
    assert cli_main(["serve", "/tmp/nonexistent", "--dry-run"]) == 2
    monkeypatch.delenv("SUBFP4_E8_KV", raising=False)

    # Auto-detect `subfp4_experimental_12b` for hybrid 12b/16b dense checkpoints
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        (tp / "config.json").write_text(
            json.dumps({
                "model_type": "muse_glimmer",
                "quantization_config": {
                    "quant_method": "subfp4_experimental_12b",
                    "format": "packed_e8_het12_16_v1",
                    "layer_bits": [16, 12, 12, 16],
                },
            }),
            encoding="utf-8",
        )
        rc_12b = cli_main(["serve", str(tp), "--e8-kv", "e8_k2v2_qjl", "--dry-run"])
        assert rc_12b == 0
        out_12b = capsys.readouterr().out
        assert "--quantization subfp4_experimental_12b" in out_12b

        # 5. NVMePreadLRUEngramTable CPU bit-exact smoke test
        wf, sf = tp / "w.bin", tp / "s.bin"
        n_rows, wb, sb = 64, 16, 4
        w_arr = np.arange(n_rows * wb, dtype=np.uint8).reshape(n_rows, wb)
        s_arr = (np.arange(n_rows * sb, dtype=np.uint8) + 7).reshape(n_rows, sb)
        wf.write_bytes(w_arr.tobytes())
        sf.write_bytes(s_arr.tobytes())
        tbl = nvme_engram_lru.NVMePreadLRUEngramTable(wf, 0, sf, 0, n_rows, wb, sb, lru_max_rows=16, io_threads=2)
        try:
            wt, st = tbl.lookup([0, 17, 63, 17])
            assert torch.equal(wt, torch.from_numpy(w_arr[[0, 17, 63, 17]]))
            assert torch.equal(st, torch.from_numpy(s_arr[[0, 17, 63, 17]]))
            assert tbl.hits == 0 and tbl.misses == 4
            wt2, st2 = tbl.lookup([17, 63])
            assert torch.equal(wt2, torch.from_numpy(w_arr[[17, 63]]))
            assert tbl.hits == 2
        finally:
            tbl.close()
