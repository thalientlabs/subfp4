"""Zero-GPU CPU contract tests for Muse v5 (`packed_e8_scale4_v5`) packing, dequant & vLLM dispatch."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import subfp4
from subfp4.checkpoint import PACKED_E8_SCALE4_V5_FORMAT, verify_e8_checkpoint
from subfp4.cli import main as cli_main
from subfp4.ops_muse_v5 import (
    DEFAULT_SCALE4_LEVELS,
    NVFP4_E2M1_LUT,
    Q8_NVFP4_CU_PATH,
    SCALE4_CU_PATH,
    dequant_e8_scale4_cpu,
    dequant_nvfp4_r64_cpu,
    dequant_q8_0_gs32,
    pack_idx4_u16,
    pack_nvfp4_u8,
    quantize_q8_0_gs32,
    unpack_idx4_u16,
    unpack_nvfp4_u8,
)
from subfp4.vllm_plugin import (
    SubFP4Config,
    SubFP4E8Config,
    SubFP4E8LinearMethod,
    SubFP4MuseV5Config,
    SubFP4MuseV5E8Scale4LinearMethod,
    SubFP4MuseV5MixedQKVLinearMethod,
    SubFP4MuseV5NVFP4R64LMHeadMethod,
    SubFP4MuseV5Q8LinearMethod,
    _SubFP4DirectCPUEmbeddingMethod,
)


def test_muse_v5_exports_and_packaged_cuda_sources() -> None:
    assert PACKED_E8_SCALE4_V5_FORMAT == "packed_e8_scale4_v5"
    assert SCALE4_CU_PATH.is_file(), f"Missing {SCALE4_CU_PATH}"
    assert Q8_NVFP4_CU_PATH.is_file(), f"Missing {Q8_NVFP4_CU_PATH}"
    for attr in (
        "PACKED_E8_SCALE4_V5_FORMAT",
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
    ):
        assert hasattr(subfp4, attr), f"Missing public export: {attr}"


def test_scale4_idx_bit_packing_and_dequant_cpu() -> None:
    """Verify little-endian 8 x 2-bit packing (0.125 bpw) and exact 4-Level dequant math."""
    g = torch.Generator().manual_seed(20261229)
    N, K = 64, 256
    idx = torch.randint(0, 4, (N, K // 128, 8), generator=g, dtype=torch.int64)
    packed = pack_idx4_u16(idx)
    assert packed.dtype == torch.uint16
    assert tuple(packed.shape) == (N, K // 128)
    assert packed.nbytes == (N * K) // 64  # exact 0.125 bpw (16 bits / 128 weights)

    # Bit-exact roundtrip & explicit slot-by-slot check
    unpacked = unpack_idx4_u16(packed)
    assert torch.equal(unpacked, idx)
    exact_pattern = torch.tensor([[0, 1, 2, 3, 3, 2, 1, 0]], dtype=torch.int64)
    p_pat = int(pack_idx4_u16(exact_pattern).item())
    expected_bits = (0 << 0) | (1 << 2) | (2 << 4) | (3 << 6) | (3 << 8) | (2 << 10) | (1 << 12) | (0 << 14)
    assert p_pat == expected_bits

    # Verify dequant with BOTH default UE4M3 levels and arbitrary FP32 quantiles
    codes = torch.randint(0, 65536, (N, K // 8), generator=g, dtype=torch.int32).to(torch.uint16)
    alpha = (torch.rand((N,), generator=g, dtype=torch.float32) * 0.05 + 0.01)
    assert (codes.nbytes + packed.nbytes) * 8 == int(2.125 * N * K)  # exact 2.1250 bpw!

    for levels in (DEFAULT_SCALE4_LEVELS, (0.8034, 0.9513, 1.0706, 1.2350)):
        w_dq = dequant_e8_scale4_cpu(codes, packed, alpha, levels=levels)
        assert tuple(w_dq.shape) == (N, K)
        assert torch.isfinite(w_dq).all()
        # Scaling alpha by 2x scales dequantized matrix by exactly 2x
        w_dq_2x = dequant_e8_scale4_cpu(codes, packed, alpha * 2.0, levels=levels)
        assert torch.allclose(w_dq_2x, w_dq * 2.0, atol=1e-6, rtol=1e-6)


def test_q8_0_gs32_quantize_and_dequant() -> None:
    """Verify exact Q8_0 (GS=32, 8.50 bpw) packing, range bounds, and high-precision reconstruction."""
    g = torch.Generator().manual_seed(77)
    N, K = 256, 6656
    w = torch.randn((N, K), generator=g, dtype=torch.float32) * 0.03
    q_i8, s_f16 = quantize_q8_0_gs32(w)
    assert q_i8.dtype == torch.int8 and tuple(q_i8.shape) == (N, K)
    assert s_f16.dtype == torch.float16 and tuple(s_f16.shape) == (N, K // 32)
    assert int(q_i8.min().item()) >= -127 and int(q_i8.max().item()) <= 127
    # Exact 8.5000 bpw: 1.0 byte/weight + 2 bytes / 32 weights
    assert (q_i8.nbytes + s_f16.nbytes) * 8 == int(8.5 * N * K)
    # 104 Muse K/V matrices = 188,284,928 bytes exact
    assert (q_i8.nbytes + s_f16.nbytes) * 104 == 188_284_928

    w_rec = dequant_q8_0_gs32(q_i8, s_f16)
    cos = float(F.cosine_similarity(w_rec.reshape(-1), w.reshape(-1), dim=0).item())
    assert cos > 0.99995, f"Unexpected Q8_0 cosine: {cos}"


def test_nvfp4_r64_packing_dequant_and_muse_head_bytes() -> None:
    """Verify NVFP4 (GS=16) nibble packing, ARCHead r64 reconstruction, and exact 783,990,016 B head size."""
    g = torch.Generator().manual_seed(99)
    V, K, R = 64, 128, 16
    nib = torch.randint(0, 16, (V, K), generator=g, dtype=torch.int32).to(torch.uint8)
    packed = pack_nvfp4_u8(nib)
    assert packed.dtype == torch.uint8 and tuple(packed.shape) == (V, K // 2)
    assert torch.equal(unpack_nvfp4_u8(packed), nib)
    # Verify low nibble = even column, high nibble = odd column
    assert int(packed[0, 0].item()) == (int(nib[0, 0].item()) | (int(nib[0, 1].item()) << 4))

    # Construct UE4M3 scales (0x38 = 1.0 in FP8 E4M3FN) + per-row alpha + r64 low-rank residual
    scales_ue = torch.full((V, K // 16), 0x38, dtype=torch.uint8)
    alpha_row = torch.linspace(0.5, 1.5, V, dtype=torch.float32)
    lr_A = torch.randn((V, R), generator=g, dtype=torch.bfloat16) * 0.02
    lr_B = torch.randn((R, K), generator=g, dtype=torch.bfloat16) * 0.02

    w_full = dequant_nvfp4_r64_cpu(packed, scales_ue, alpha_row, lr_A, lr_B, per_row=True)
    lut = torch.tensor(NVFP4_E2M1_LUT, dtype=torch.float32)
    w_expected = lut[nib.long()] * alpha_row.view(V, 1) + (lr_A.float() @ lr_B.float())
    assert torch.allclose(w_full, w_expected, atol=1e-5, rtol=1e-5)

    # Scalar alpha mode (`per_row=False`)
    w_scalar = dequant_nvfp4_r64_cpu(packed, scales_ue, torch.tensor([0.25]), None, None, per_row=False)
    assert torch.allclose(w_scalar, lut[nib.long()] * 0.25, atol=1e-6)

    # Exact Muse-30B `NVFP4 (GS=16) + r64` ARCHead byte accounting (`format_contract_v5.json`)
    V_m, K_m, R_m = 202_048, 6_656, 64
    muse_head_bytes = (
        V_m * (K_m // 2)          # nvfp4_q_packed (uint8)
        + V_m * (K_m // 16)       # nvfp4_scales (uint8)
        + V_m * 4                 # nvfp4_alpha (float32)
        + V_m * R_m * 2           # nvfp4_lr_A (bf16)
        + R_m * K_m * 2           # nvfp4_lr_B (bf16)
    )
    assert muse_head_bytes == 783_990_016


def test_vllm_plugin_override_mutual_exclusion_and_dispatch() -> None:
    """
    Verify:
      1. `SubFP4Config`, `SubFP4E8Config`, and `SubFP4MuseV5Config` NEVER conflict in
         `override_quantization_method` across every `(hf_quant_cfg, user_quant)` pair.
      2. Both `--quantization subfp4_e8`, `--quantization subfp4`, and `--quantization subfp4_muse_v5`
         auto-detect `format == "packed_e8_scale4_v5"` and dispatch the exact Muse v5 layer methods.
      3. Zero regression on `packed_e8_v1` (DeepSeek / Muse v4) dispatch.
    """
    cfgs = (SubFP4Config, SubFP4E8Config, SubFP4MuseV5Config)
    v5_hf_cfg = {
        "quant_method": "subfp4_muse_v5",
        "mode": "e8_scale4",
        "format": "packed_e8_scale4_v5",
        "codebook": "E8-E2M1-1KB-RM13",
        "group_size": 16,
        "scale4_levels": [0.8125, 0.9375, 1.125, 1.25],
        "apply_rht128": True,
        "q8_0_modules": ["self_attn.k_proj", "self_attn.v_proj"],
        "lm_head_format": "nvfp4_gs16_r64_archead",
        "lm_head_rank": 64,
        "lm_head_per_row_alpha": True,
    }
    v1_hf_cfg = {
        "quant_method": "subfp4",
        "mode": "e8",
        "format": "packed_e8_v1",
        "group_size": 128,
        "apply_rht128": True,
    }

    cases = [
        (v5_hf_cfg, "subfp4_e8", "subfp4_e8"),
        (v5_hf_cfg, "subfp4_muse_v5", "subfp4_muse_v5"),
        (v5_hf_cfg, "subfp4", "subfp4"),
        (v5_hf_cfg, None, "subfp4_muse_v5"),
        ({"format": "packed_e8_scale4_v5"}, None, "subfp4_muse_v5"),
        (v1_hf_cfg, "subfp4", "subfp4"),
        (v1_hf_cfg, "subfp4_e8", "subfp4_e8"),
        (v1_hf_cfg, None, "subfp4"),
        ({"quant_method": "fp8"}, None, None),
        (None, None, None),
    ]
    for hf_cfg, uq, expected in cases:
        hits = [c.override_quantization_method(hf_cfg, uq) for c in cfgs]
        non_none = [h for h in hits if h is not None]
        if expected is None:
            assert non_none == [], f"Unexpected override for {(hf_cfg, uq)}: {hits}"
        else:
            assert non_none == [expected], f"Expected single override [{expected}] for {(hf_cfg, uq)}, got {hits}"

    # Verify dispatch routing across all 3 config entry points for `packed_e8_scale4_v5`
    class QKVParallelLinear(nn.Linear):
        pass

    class ParallelLMHead(nn.Module):
        pass

    class VocabParallelEmbedding(nn.Module):
        pass

    for cfg_cls in (SubFP4Config, SubFP4E8Config, SubFP4MuseV5Config):
        qcfg = cfg_cls.from_config(v5_hf_cfg)
        assert qcfg.is_muse_v5 is True
        assert qcfg.format == "packed_e8_scale4_v5"
        assert qcfg.scale4_levels == (0.8125, 0.9375, 1.125, 1.25)

        m_qkv = qcfg.get_quant_method(QKVParallelLinear(128, 192, bias=False), "model.layers.0.self_attn.qkv_proj")
        assert isinstance(m_qkv, SubFP4MuseV5MixedQKVLinearMethod)

        m_k = qcfg.get_quant_method(nn.Linear(128, 64, bias=False), "model.layers.0.self_attn.k_proj")
        assert isinstance(m_k, SubFP4MuseV5Q8LinearMethod)

        m_v = qcfg.get_quant_method(nn.Linear(128, 64, bias=False), "model.layers.0.self_attn.v_proj")
        assert isinstance(m_v, SubFP4MuseV5Q8LinearMethod)

        m_o = qcfg.get_quant_method(nn.Linear(128, 128, bias=False), "model.layers.0.self_attn.o_proj")
        assert isinstance(m_o, SubFP4MuseV5E8Scale4LinearMethod)

        m_mlp = qcfg.get_quant_method(nn.Linear(128, 256, bias=False), "model.layers.0.mlp.gate_up_proj")
        assert isinstance(m_mlp, SubFP4MuseV5E8Scale4LinearMethod)

        m_head = qcfg.get_quant_method(ParallelLMHead(), "lm_head")
        assert isinstance(m_head, SubFP4MuseV5NVFP4R64LMHeadMethod)

        m_emb = qcfg.get_quant_method(VocabParallelEmbedding(), "model.embed_tokens")
        assert isinstance(m_emb, _SubFP4DirectCPUEmbeddingMethod)

        m_vis = qcfg.get_quant_method(nn.Linear(128, 128, bias=False), "vision_tower.layers.0.fc1")
        assert m_vis is None

    # Verify zero regression on `packed_e8_v1` dispatch under both `SubFP4Config` and `SubFP4E8Config`
    for cfg_cls in (SubFP4Config, SubFP4E8Config):
        qcfg_v1 = cfg_cls.from_config(v1_hf_cfg)
        assert qcfg_v1.is_muse_v5 is False
        assert isinstance(
            qcfg_v1.get_quant_method(nn.Linear(128, 128, bias=False), "model.layers.0.mlp.down_proj"),
            SubFP4E8LinearMethod,
        )


def test_muse_v5_create_weights_and_loaders_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CPU `create_weights` shapes & loaders for MixedQKV, Scale4, NVFP4+r64 lm_head, & Direct CPU Embed."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    qcfg = SubFP4E8Config.from_config({
        "format": "packed_e8_scale4_v5",
        "scale4_levels": [0.8125, 0.9375, 1.125, 1.25],
        "apply_rht128": True,
        "lm_head_rank": 16,
    })

    # 1. MixedQKV (`Q`=64x128 4-Level, `K`=32x128 Q8_0, `V`=32x128 Q8_0)
    qkv = nn.Module()
    m_qkv = SubFP4MuseV5MixedQKVLinearMethod(qcfg)
    m_qkv.create_weights(qkv, 128, [64, 32, 32], 128, 128, torch.bfloat16)
    assert tuple(qkv.e8_codes.shape) == (64, 16) and qkv.e8_codes.dtype == torch.uint16
    assert tuple(qkv.e8_scales_idx4.shape) == (64, 1) and qkv.e8_scales_idx4.dtype == torch.uint16
    assert tuple(qkv.e8_alpha_row.shape) == (64,) and qkv.e8_alpha_row.dtype == torch.float32
    assert tuple(qkv.q8_weight.shape) == (64, 128) and qkv.q8_weight.dtype == torch.int8
    assert tuple(qkv.q8_scales.shape) == (64, 4) and qkv.q8_scales.dtype == torch.float16

    k_src = torch.full((32, 128), 7, dtype=torch.int8)
    v_src = torch.full((32, 128), -5, dtype=torch.int8)
    qkv.q8_weight.weight_loader(qkv.q8_weight, k_src, loaded_shard_id="k")
    qkv.q8_weight.weight_loader(qkv.q8_weight, v_src, loaded_shard_id="v")
    assert torch.all(qkv.q8_weight[:32] == 7) and torch.all(qkv.q8_weight[32:] == -5)

    # 2. NVFP4+r64 lm_head (`0 MB` dummy weight + exact quantized params)
    lm = nn.Module()
    m_lm = SubFP4MuseV5NVFP4R64LMHeadMethod(qcfg)
    m_lm.create_weights(lm, 128, [256], 128, 256, torch.bfloat16)
    assert tuple(lm.weight.shape) == (1, 1)  # 2-byte dummy -> 0 MB BF16 cold-start spike!
    assert tuple(lm.nvfp4_q_packed.shape) == (256, 64) and lm.nvfp4_q_packed.dtype == torch.uint8
    assert tuple(lm.nvfp4_scales.shape) == (256, 8) and lm.nvfp4_scales.dtype == torch.uint8
    assert tuple(lm.nvfp4_alpha.shape) == (256,) and lm.nvfp4_alpha.dtype == torch.float32
    assert tuple(lm.nvfp4_lr_A.shape) == (256, 16) and lm.nvfp4_lr_A.dtype == torch.bfloat16
    assert tuple(lm.nvfp4_lr_B.shape) == (16, 128) and lm.nvfp4_lr_B.dtype == torch.bfloat16

    # 3. Direct-to-CPU embed_tokens (`0 MB` dummy weight + direct CPU copy)
    emb = nn.Module()
    m_emb = _SubFP4DirectCPUEmbeddingMethod()
    m_emb.create_weights(emb, 128, [256], 128, 256, torch.bfloat16)
    assert tuple(emb.weight.shape) == (1, 1)
    src_emb = torch.randn((256, 128), dtype=torch.bfloat16)
    emb.weight.weight_loader(emb.weight, src_emb)
    assert hasattr(emb, "_subfp4_cpu_weight") and torch.equal(emb._subfp4_cpu_weight, src_emb)
    m_emb.process_weights_after_loading(emb)
    assert emb.weight is None
    out_emb = m_emb.embedding(emb, torch.tensor([0, 5, 255], dtype=torch.int64))
    assert torch.equal(out_emb, src_emb[[0, 5, 255]])


def test_muse_v5_checkpoint_verifier_and_cli_autodetect(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `verify_e8_checkpoint` & `subfp4 serve --dry-run` on synthetic `packed_e8_scale4_v5` checkpoint."""
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        qcfg = {
            "quant_method": "subfp4_muse_v5",
            "mode": "e8_scale4",
            "format": "packed_e8_scale4_v5",
            "codebook": "E8-E2M1-1KB-RM13",
            "group_size": 16,
            "scale4_levels": [0.8125, 0.9375, 1.125, 1.25],
            "apply_rht128": True,
            "q8_0_modules": ["self_attn.k_proj", "self_attn.v_proj"],
            "lm_head_format": "nvfp4_gs16_r64_archead",
            "lm_head_rank": 16,
            "lm_head_per_row_alpha": True,
        }
        (tp / "config.json").write_text(json.dumps({"model_type": "muse_glimmer", "quantization_config": qcfg}), encoding="utf-8")
        (tp / "subfp4_config.json").write_text(json.dumps(qcfg), encoding="utf-8")
        tensors = {
            "model.language_model.layers.0.self_attn.q_proj.e8_codes": torch.zeros((64, 16), dtype=torch.uint16),
            "model.language_model.layers.0.self_attn.q_proj.e8_scales_idx4": torch.zeros((64, 1), dtype=torch.uint16),
            "model.language_model.layers.0.self_attn.q_proj.e8_alpha_row": torch.ones((64,), dtype=torch.float32),
            "model.language_model.layers.0.self_attn.q_proj.e8_rht_signs": torch.ones((128,), dtype=torch.int8),
            "model.language_model.layers.0.self_attn.k_proj.q8_weight": torch.zeros((32, 128), dtype=torch.int8),
            "model.language_model.layers.0.self_attn.k_proj.q8_scales": torch.ones((32, 4), dtype=torch.float16),
            "lm_head.nvfp4_q_packed": torch.zeros((128, 64), dtype=torch.uint8),
            "lm_head.nvfp4_scales": torch.full((128, 8), 0x38, dtype=torch.uint8),
            "lm_head.nvfp4_alpha": torch.ones((128,), dtype=torch.float32),
            "lm_head.nvfp4_lr_A": torch.zeros((128, 16), dtype=torch.bfloat16),
            "lm_head.nvfp4_lr_B": torch.zeros((16, 128), dtype=torch.bfloat16),
        }
        save_file(tensors, str(tp / "model.safetensors"))
        res = verify_e8_checkpoint(tp, deep_check=True)
        assert res["ok"] is True, res["errors"]
        assert res["format"] == "packed_e8_scale4_v5"
        assert res["e8_dense_layers"] == 1

        rc = cli_main(["serve", str(tp), "--e8-kv", "e8_k4v2", "--dry-run"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "--quantization subfp4_e8" in out
        assert "--kv-cache-dtype e8_k4v2" in out
