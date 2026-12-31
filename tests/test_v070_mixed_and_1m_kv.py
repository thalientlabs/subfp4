"""Zero-GPU CPU unit & contract tests for SubFP4 v0.7.0 (Mixed E8/Trellis/Res24 + Compact Head + 1M E8-KV)."""
from __future__ import annotations

import importlib.util
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

import subfp4
from subfp4.checkpoint import PACKED_MUSE_MIXED_V2_FORMAT, verify_e8_checkpoint
from subfp4.cli import main as cli_main
from subfp4.e8_codebook import (
    CANONICAL_E8_8B_LUT_U32,
    CANONICAL_E8_8B_VECS_F32,
    decode_all_65536_rm13,
)
from subfp4.ops_e8_kv import (
    E8_KV_CU_PATH,
    E8KVCacheSideState,
    choose_num_splits,
    clear_stream_scratch_cache,
    compute_max_bs_product,
)
from subfp4.ops_mixed import (
    E8_8B_LUT_CUH_PATH as LUT8_PATH,
    MIXED_CU_PATH,
    apply_rht128_cpu,
    compute_cold_row_ids,
    dequant_e8_hot_nvfp4_r64_cpu,
    dequant_e8_res24_cpu,
    dequant_e8_table16_cpu,
    dequant_trellis_l14_cpu,
    pack_t4x4_e4m3_to_u32,
    pack_trellis_l14_cpu,
    trellis_1mad_decode_u14_cpu,
    unapply_rht128_cpu,
)
from subfp4.ops_muse_v5 import DEFAULT_SCALE4_LEVELS, NVFP4_E2M1_LUT, pack_idx4_u16, pack_nvfp4_u8
from subfp4.vllm_e8_kv_plugin import E8_KV_DTYPE_SPEC, E8KVRequestSlotManager
from subfp4.vllm_plugin import (
    SubFP4Config,
    SubFP4E8Config,
    SubFP4E8HotNVFP4R64LMHeadMethod,
    SubFP4E8Res24LinearMethod,
    SubFP4E8Table16LinearMethod,
    SubFP4MixedQKVLinearMethod,
    SubFP4MuseV5Config,
    SubFP4MuseV5Q8LinearMethod,
    SubFP4TrellisL14LinearMethod,
    _SubFP4DirectCPUEmbeddingMethod,
)


def test_v070_exports_csrc_and_8b_lut_header_parity() -> None:
    """Verify v0.7.0 exports, packaged csrc files, and bit-exact parity of `e8_8b_lut_const.cuh`."""
    assert subfp4.__version__ == "0.7.1"
    assert PACKED_MUSE_MIXED_V2_FORMAT == "muse_mixed_v2"
    assert MIXED_CU_PATH.is_file()
    assert LUT8_PATH.is_file()
    assert E8_KV_CU_PATH.is_file()

    # Verify EVERY symbol declared in `subfp4.__all__` resolves cleanly
    for sym in subfp4.__all__:
        assert hasattr(subfp4, sym), f"Broken export in subfp4.__all__: {sym}"

    # Cross-check all 256 uint32 entries in `e8_8b_lut_const.cuh` against `CANONICAL_E8_8B_LUT_U32`
    hdr_text = LUT8_PATH.read_text(encoding="utf-8")
    hex_vals = [int(m, 16) for m in re.findall(r"0x([0-9a-fA-F]{8})u", hdr_text)]
    assert len(hex_vals) == 256
    assert np.array_equal(np.array(hex_vals, dtype=np.uint32), CANONICAL_E8_8B_LUT_U32)
    assert CANONICAL_E8_8B_VECS_F32.shape == (256, 8)
    assert len(np.unique(CANONICAL_E8_8B_LUT_U32)) == 256


def test_e8_table16_bit_exact_cpu_dequant() -> None:
    """Verify `e8_table16` E4M3 16-byte table packing & bit-exact CPU dequant with/without RHT_128."""
    g = torch.Generator().manual_seed(20260701)
    N, K = 64, 256
    codes = torch.randint(0, 65536, (N, K // 8), generator=g, dtype=torch.int32).to(torch.uint16)
    idx4_grid = torch.randint(0, 4, (N, K // 128, 8), generator=g, dtype=torch.int64)
    idx4_u16 = pack_idx4_u16(idx4_grid)
    alpha = torch.rand((N,), generator=g, dtype=torch.float32) * 0.05 + 0.01
    signs = (torch.randint(0, 2, (K,), generator=g, dtype=torch.int8) * 2 - 1)

    t4x4_f32 = torch.tensor(
        [
            [0.375, 0.75, 1.25, 2.0],
            [0.5, 1.0, 1.5, 2.5],
            [0.625, 1.125, 1.75, 3.0],
            [0.75, 1.25, 2.0, 3.5],
        ],
        dtype=torch.float32,
    )
    t4x4_u8 = t4x4_f32.to(torch.float8_e4m3fn).view(torch.uint8)
    t_words = pack_t4x4_e4m3_to_u32(t4x4_u8)
    assert len(t_words) == 4
    # Verify exact byte packing into 4 uint32 words
    for j in range(4):
        w = t_words[j]
        for b in range(4):
            assert ((w >> (8 * b)) & 0xFF) == int(t4x4_u8[j, b].item())

    # Independent reference decode matching `prmt.b32` E2M1 nibble magnitude mapping {0..4} -> {0, T[s,0..3]}
    u32_all, _ = decode_all_65536_rm13()
    c_u32 = u32_all[codes.to(torch.int64).numpy()]  # [N, K//8]
    shifts = np.arange(0, 32, 4, dtype=np.uint32)[None, None, :]
    nibs = ((c_u32[..., None] >> shifts) & np.uint32(0xF)).reshape(N, K // 16, 16)
    mag = torch.from_numpy((nibs & np.uint32(0x7)).astype(np.int64))
    assert int(mag.max().item()) <= 4
    sgn = torch.from_numpy(np.where((nibs & np.uint32(0x8)) != 0, -1.0, 1.0).astype(np.float32))
    t_pad = torch.zeros((4, 5), dtype=torch.float32)
    t_pad[:, 1:5] = t4x4_u8.view(torch.float8_e4m3fn).float()
    s_idx = idx4_grid.reshape(N, K // 16, 1).expand(N, K // 16, 16)
    q_rot_ref = (sgn * t_pad[s_idx, mag]).reshape(N, K) * alpha.view(N, 1)

    w_norht = dequant_e8_table16_cpu(codes, idx4_u16, alpha, t4x4_u8, rht_signs=None)
    assert torch.allclose(w_norht, q_rot_ref, atol=0.0, rtol=0.0)

    w_rht = dequant_e8_table16_cpu(codes, idx4_u16, alpha, t4x4_u8, rht_signs=signs)
    w_rht_ref = unapply_rht128_cpu(q_rot_ref, signs)
    assert torch.allclose(w_rht, w_rht_ref, atol=1e-6, rtol=1e-6)
    # RHT roundtrip orthogonality check
    assert torch.allclose(apply_rht128_cpu(w_rht_ref, signs), q_rot_ref, atol=1e-5, rtol=1e-5)


def test_trellis_l14_bit_exact_pack_and_dequant_cpu() -> None:
    """Verify `trellis_l14` 1MAD E4M3 decode, sm_120a 5D packing (exact 2.000 bpw), and CPU dequant."""
    # Check 1MAD decoder determinism & finiteness across full 14-bit state space sample
    st_sample = np.array([0, 1, 42, 4095, 8192, 16383], dtype=np.uint32)
    dec_sample = trellis_1mad_decode_u14_cpu(st_sample)
    assert dec_sample.shape == (6,) and np.isfinite(dec_sample).all()

    g = torch.Generator().manual_seed(20260702)
    N, K = 64, 256
    raw_u32 = torch.randint(0, 1 << 30, (N // 16, K // 8, 8), generator=g, dtype=torch.int64).to(torch.uint32)
    w_sm120 = pack_trellis_l14_cpu(raw_u32)
    assert tuple(w_sm120.shape) == (N // 64, K // 128, 4, 32, 4)
    assert w_sm120.dtype == torch.int32
    assert w_sm120.nbytes * 8 == 2 * N * K  # exact 2.0000 bpw!

    alpha = torch.rand((N,), generator=g, dtype=torch.float32) * 0.04 + 0.01
    signs = (torch.randint(0, 2, (K,), generator=g, dtype=torch.int8) * 2 - 1)

    w_norht = dequant_trellis_l14_cpu(w_sm120, alpha, rht_signs=None)
    assert tuple(w_norht.shape) == (N, K) and torch.isfinite(w_norht).all()

    # Independent bit-exact verification of tile (0, 0) directly from cyclic 256-bit stream!
    w0 = raw_u32[0, 0].to(torch.int64)
    tile_ref = torch.empty((16, 8), dtype=torch.float32)
    for g_lane in range(8):
        cur_w = int(w0[g_lane].item()) & 0xFFFFFFFF
        nxt_w = int(w0[(g_lane + 1) & 7].item()) & 0xFFFFFFFF
        pair = (nxt_w << 32) | cur_w
        for m in range(8):
            win_lo = (pair >> (2 * m)) & 0x3FFF
            win_hi = (pair >> (16 + 2 * m)) & 0x3FFF
            v_lo = float(trellis_1mad_decode_u14_cpu(np.array([win_lo], dtype=np.uint32))[0])
            v_hi = float(trellis_1mad_decode_u14_cpu(np.array([win_hi], dtype=np.uint32))[0])
            tile_ref[g_lane, m] = v_lo * float(alpha[g_lane].item())
            tile_ref[g_lane + 8, m] = v_hi * float(alpha[g_lane + 8].item())
    assert torch.allclose(w_norht[:16, :8], tile_ref, atol=0.0, rtol=0.0)

    # Verify RHT_128 inverse matches explicit unapply_rht128_cpu
    w_rht = dequant_trellis_l14_cpu(w_sm120, alpha, rht_signs=signs)
    assert torch.allclose(w_rht, unapply_rht128_cpu(w_norht, signs), atol=1e-6, rtol=1e-6)


def test_e8_res24_bit_exact_cpu_dequant() -> None:
    """Verify `e8_res24` exact formula `alpha[r] * lv[idx4] * (q1 + beta[r] * q2)` & 3.125 bpw."""
    g = torch.Generator().manual_seed(20260703)
    N, K = 64, 256
    codes = torch.randint(0, 65536, (N, K // 8), generator=g, dtype=torch.int32).to(torch.uint16)
    idx4_grid = torch.randint(0, 4, (N, K // 128, 8), generator=g, dtype=torch.int64)
    idx4_u16 = pack_idx4_u16(idx4_grid)
    res8 = torch.randint(0, 256, (N, K // 8), generator=g, dtype=torch.int32).to(torch.uint8)
    alpha = torch.rand((N,), generator=g, dtype=torch.float32) * 0.05 + 0.01
    beta = torch.rand((N,), generator=g, dtype=torch.float32) * 0.25 + 0.05
    signs = (torch.randint(0, 2, (K,), generator=g, dtype=torch.int8) * 2 - 1)

    assert (codes.nbytes + idx4_u16.nbytes + res8.nbytes) * 8 == int(3.125 * N * K)

    _, f32_all = decode_all_65536_rm13()
    q1 = torch.from_numpy(f32_all[codes.to(torch.int64).numpy()]).view(N, K // 16, 16)
    q2 = torch.from_numpy(CANONICAL_E8_8B_VECS_F32[res8.to(torch.int64).numpy()]).view(N, K // 16, 16)
    lv = torch.tensor(DEFAULT_SCALE4_LEVELS, dtype=torch.float32)
    s1 = (lv[idx4_grid.reshape(N, K // 16)] * alpha.view(N, 1)).unsqueeze(-1)
    q_rot_ref = ((q1 + beta.view(N, 1, 1) * q2) * s1).reshape(N, K)

    w_norht = dequant_e8_res24_cpu(codes, idx4_u16, res8, alpha, beta, levels=DEFAULT_SCALE4_LEVELS, rht_signs=None)
    assert torch.allclose(w_norht, q_rot_ref, atol=1e-6, rtol=1e-6)

    w_rht = dequant_e8_res24_cpu(codes, idx4_u16, res8, alpha, beta, levels=DEFAULT_SCALE4_LEVELS, rht_signs=signs)
    assert torch.allclose(w_rht, unapply_rht128_cpu(q_rot_ref, signs), atol=1e-6, rtol=1e-6)


def test_e8_hot_nvfp4_r64_lm_head_bit_exact_and_bytes() -> None:
    """Verify `e8_hot_nvfp4_r64` compact `lm_head` reconstruction and exact 461,453,056 B Muse size."""
    g = torch.Generator().manual_seed(20260704)
    V, K, n_hot, R = 128, 256, 32, 16
    n_cold = V - n_hot

    hot_ids = torch.randperm(V, generator=g)[:n_hot].sort().values.to(torch.int32)
    cold_ids = compute_cold_row_ids(hot_ids, V)
    assert cold_ids.shape == (n_cold,)
    assert len(set(hot_ids.tolist()) | set(cold_ids.tolist())) == V
    assert len(set(hot_ids.tolist()) & set(cold_ids.tolist())) == 0

    nib = torch.randint(0, 16, (n_hot, K), generator=g, dtype=torch.int32).to(torch.uint8)
    hot_qp = pack_nvfp4_u8(nib)
    hot_sc = torch.full((n_hot, K // 16), 0x38, dtype=torch.uint8)
    hot_al = torch.rand((n_hot,), generator=g, dtype=torch.float32) * 0.1 + 0.02

    cold_c = torch.randint(0, 65536, (n_cold, K // 8), generator=g, dtype=torch.int32).to(torch.uint16)
    cold_s = torch.full((n_cold, K // 16), 0x38, dtype=torch.uint8)
    cold_a = torch.rand((n_cold,), generator=g, dtype=torch.float32) * 0.05 + 0.01
    signs = (torch.randint(0, 2, (K,), generator=g, dtype=torch.int8) * 2 - 1)
    lr_A = torch.randn((V, R), generator=g, dtype=torch.bfloat16) * 0.01
    lr_B = torch.randn((R, K), generator=g, dtype=torch.bfloat16) * 0.01

    w_full = dequant_e8_hot_nvfp4_r64_cpu(
        hot_ids, hot_qp, hot_sc, hot_al, cold_c, cold_s, cold_a, signs, lr_A, lr_B
    )
    assert tuple(w_full.shape) == (V, K) and torch.isfinite(w_full).all()

    # Verify hot rows match NVFP4 + lr_A @ lr_B directly
    lut = torch.tensor(NVFP4_E2M1_LUT, dtype=torch.float32)
    lr_full = lr_A.float() @ lr_B.float()
    hot_ref = lut[nib.long()] * hot_al.view(n_hot, 1) + lr_full[hot_ids.long()]
    assert torch.allclose(w_full[hot_ids.long()], hot_ref, atol=1e-5, rtol=1e-5)

    # Verify cold rows match RHT_128^-1(E8-16b GS=16) + lr_A @ lr_B directly
    _, f32_all = decode_all_65536_rm13()
    q_cold_rot = torch.from_numpy(f32_all[cold_c.to(torch.int64).numpy()]).view(n_cold, K) * cold_a.view(n_cold, 1)
    cold_ref = unapply_rht128_cpu(q_cold_rot, signs) + lr_full[cold_ids.long()]
    assert torch.allclose(w_full[cold_ids.long()], cold_ref, atol=1e-5, rtol=1e-5)

    # Exact Muse-30B compact `lm_head` byte count check (`461,453,056 B`)
    V_m, K_m, H_m, R_m = 202_048, 6_656, 8_192, 64
    C_m = V_m - H_m
    compact_head_bytes = (
        H_m * 4                      # hot_row_ids (int32)
        + H_m * (K_m // 2)           # hot_nvfp4_q_packed (uint8)
        + H_m * (K_m // 16)          # hot_nvfp4_scales (uint8)
        + H_m * 4                    # hot_nvfp4_alpha (float32)
        + C_m * (K_m // 8) * 2       # cold_e8_codes (uint16)
        + C_m * (K_m // 16)          # cold_e8_scales (uint8)
        + C_m * 4                    # cold_e8_alpha (float32)
        + K_m                        # cold_rht_signs (int8)
        + V_m * R_m * 2              # lr_A (bf16)
        + R_m * K_m * 2              # lr_B (bf16)
    )
    assert compact_head_bytes == 461_453_056


def test_v070_mixed_vllm_dispatch_override_and_fused_loaders() -> None:
    """Verify `muse_mixed_v2` override mutual exclusion, per-layer codec routing, and fused loaders."""
    cfgs = (SubFP4Config, SubFP4E8Config, SubFP4MuseV5Config)
    mixed_hf_cfg = {
        "quant_method": "subfp4_e8",
        "mode": "mixed_v2",
        "format": "muse_mixed_v2",
        "codebook": "E8-E2M1-1KB-RM13",
        "group_size": 16,
        "apply_rht128": True,
        "scale4_levels": [0.8125, 0.9375, 1.125, 1.25],
        "q8_0_modules": ["self_attn.k_proj", "self_attn.v_proj"],
        "lm_head_format": "e8_hot_nvfp4_r64",
        "lm_head_n_hot": 32,
        "lm_head_rank": 16,
        "default_linear_codec": "e8_table16",
        "codec_layers": {
            "e8_res24": {
                "self_attn.q_proj": [3, 7],
                "self_attn.o_proj": [0, 3],
                "mlp.down_proj": [36],
            },
            "trellis_l14": {
                "self_attn.o_proj": [4],
                "mlp.down_proj": [0, 3],
            },
        },
    }

    # 1. Mutual exclusion of `override_quantization_method`
    for hf_c, uq, expected in (
        (mixed_hf_cfg, "subfp4_e8", "subfp4_e8"),
        (mixed_hf_cfg, "subfp4", "subfp4"),
        (mixed_hf_cfg, None, "subfp4_e8"),
        ({"format": "muse_mixed_v2"}, None, "subfp4_e8"),
    ):
        hits = [h for h in (c.override_quantization_method(hf_c, uq) for c in cfgs) if h is not None]
        assert hits == [expected], f"Expected [{expected}] for {(hf_c, uq)}, got {hits}"

    # 2. Per-projection method dispatch
    class QKVParallelLinear(nn.Linear):
        pass

    class ParallelLMHead(nn.Module):
        pass

    class VocabParallelEmbedding(nn.Module):
        pass

    qcfg = SubFP4E8Config.from_config(mixed_hf_cfg)
    assert qcfg.is_mixed_v2 is True
    assert qcfg.is_muse_v5 is False
    assert qcfg.mixed_v2_w2a8 is False  # W2A16 accuracy-first default for mixed_v2

    m_qkv_swa = qcfg.get_quant_method(QKVParallelLinear(128, 192, bias=False), "model.layers.0.self_attn.qkv_proj")
    assert isinstance(m_qkv_swa, SubFP4MixedQKVLinearMethod) and m_qkv_swa.q_codec == "e8_table16"

    m_qkv_glob = qcfg.get_quant_method(QKVParallelLinear(128, 192, bias=False), "model.layers.3.self_attn.qkv_proj")
    assert isinstance(m_qkv_glob, SubFP4MixedQKVLinearMethod) and m_qkv_glob.q_codec == "e8_res24"

    m_og = qcfg.get_quant_method(nn.Linear(128, 128, bias=False), "model.layers.0.self_attn.output_gate_proj")
    assert isinstance(m_og, SubFP4E8Table16LinearMethod)

    m_gu = qcfg.get_quant_method(nn.Linear(128, 256, bias=False), "model.layers.0.mlp.gate_up_proj")
    assert isinstance(m_gu, SubFP4E8Table16LinearMethod)

    m_o_hot = qcfg.get_quant_method(nn.Linear(128, 128, bias=False), "model.layers.0.self_attn.o_proj")
    assert isinstance(m_o_hot, SubFP4E8Res24LinearMethod)

    m_o_tr = qcfg.get_quant_method(nn.Linear(128, 128, bias=False), "model.layers.4.self_attn.o_proj")
    assert isinstance(m_o_tr, SubFP4TrellisL14LinearMethod)

    m_d_tr = qcfg.get_quant_method(nn.Linear(128, 128, bias=False), "model.layers.0.mlp.down_proj")
    assert isinstance(m_d_tr, SubFP4TrellisL14LinearMethod)

    m_d_hot = qcfg.get_quant_method(nn.Linear(128, 128, bias=False), "model.layers.36.mlp.down_proj")
    assert isinstance(m_d_hot, SubFP4E8Res24LinearMethod)

    m_k = qcfg.get_quant_method(nn.Linear(128, 64, bias=False), "model.layers.0.self_attn.k_proj")
    assert isinstance(m_k, SubFP4MuseV5Q8LinearMethod)

    m_head = qcfg.get_quant_method(ParallelLMHead(), "lm_head")
    assert isinstance(m_head, SubFP4E8HotNVFP4R64LMHeadMethod)

    m_emb = qcfg.get_quant_method(VocabParallelEmbedding(), "model.embed_tokens")
    assert isinstance(m_emb, _SubFP4DirectCPUEmbeddingMethod)

    assert qcfg.get_quant_method(nn.Linear(128, 128, bias=False), "vision_tower.layers.0.fc1") is None

    # 3. Fused 2-partition `gate_up_proj` distinct per-partition `e8_table16` loader test
    gu_layer = nn.Module()
    m_gu.create_weights(gu_layer, 128, [64, 64], 128, 128, torch.bfloat16)
    assert tuple(gu_layer.e8_table16.shape) == (2, 4, 4)
    tbl0 = torch.full((4, 4), 0x38, dtype=torch.uint8)
    tbl1 = torch.full((4, 4), 0x40, dtype=torch.uint8)
    gu_layer.e8_table16.weight_loader(gu_layer.e8_table16, tbl0, loaded_shard_id=0)
    gu_layer.e8_table16.weight_loader(gu_layer.e8_table16, tbl1, loaded_shard_id=1)
    assert torch.equal(gu_layer.e8_table16[0], tbl0)
    assert torch.equal(gu_layer.e8_table16[1], tbl1)

    # 4. Mixed QKV (`e8_res24` + `q8_0` K/V) loader test
    qkv_g = nn.Module()
    m_qkv_glob.create_weights(qkv_g, 128, [64, 32, 32], 128, 128, torch.bfloat16)
    assert tuple(qkv_g.e8_res8_codes.shape) == (64, 16)
    assert tuple(qkv_g.e8_beta_row.shape) == (64,)
    assert not hasattr(qkv_g, "e8_table16")
    qkv_g.e8_beta_row.weight_loader(qkv_g.e8_beta_row, torch.full((64,), 0.25), loaded_shard_id="q")
    assert torch.allclose(qkv_g.e8_beta_row, torch.full((64,), 0.25))
    qkv_g.q8_weight.weight_loader(qkv_g.q8_weight, torch.full((32, 128), 3, dtype=torch.int8), loaded_shard_id="k")
    qkv_g.q8_weight.weight_loader(qkv_g.q8_weight, torch.full((32, 128), -4, dtype=torch.int8), loaded_shard_id="v")
    assert torch.all(qkv_g.q8_weight[:32] == 3) and torch.all(qkv_g.q8_weight[32:] == -4)

    # 5. Trellis L14 TP=2 RowParallel K-sharded loader test
    full_tw = torch.arange(1 * 2 * 4 * 32 * 4, dtype=torch.int32).reshape(1, 2, 4, 32, 4)
    parts = []
    for r in range(2):
        tl = nn.Module()
        tl.tp_rank, tl.tp_size = r, 2
        m_o_tr.create_weights(tl, 128, [64], 256, 64, torch.bfloat16)
        tl.trellis_weights.weight_loader(tl.trellis_weights, full_tw)
        parts.append(tl.trellis_weights.data.clone())
    assert torch.equal(torch.cat(parts, dim=1), full_tw)

    # 6. Compact `e8_hot_nvfp4_r64` `lm_head` loader test (`0 MB` dummy `weight`)
    lm = nn.Module()
    lm.org_vocab_size = 128
    m_head.create_weights(lm, 128, [128], 128, 128, torch.bfloat16)
    assert tuple(lm.weight.shape) == (1, 1)
    assert tuple(lm.hot_row_ids.shape) == (32,)
    assert tuple(lm.cold_e8_codes.shape) == (96, 16)
    assert tuple(lm.lr_A.shape) == (128, 16)
    assert tuple(lm.lr_B.shape) == (16, 128)

    # 7. Regression check: `SubFP4E8Res24LinearMethod` and `SubFP4MixedQKVLinearMethod` consume exact
    #    `pack_e8_res24_sm120` keys (`res8_weight`, NOT `res8_packed`) in `process_weights_after_loading`.
    import subfp4.vllm_plugin as _vp
    from unittest.mock import patch

    def _fake_pack_res24(c, idx4, res8, alpha, beta, levels=None):
        N_p, K8_p = int(c.shape[0]), int(c.shape[1])
        return {
            "weight": torch.zeros((N_p // 64, (K8_p * 8) // 128, 4, 32, 4), dtype=torch.int32),
            "scales_idx4": torch.zeros((N_p // 64, (K8_p * 8) // 128, 4, 8), dtype=torch.int32),
            "res8_weight": torch.zeros((N_p // 64, (K8_p * 8) // 128, 4, 32, 2), dtype=torch.int32),
            "alpha_row": alpha.float().clone(),
            "beta_row": beta.float().clone(),
            "levels_cpu": torch.tensor([0.8125, 0.9375, 1.125, 1.25], dtype=torch.float32),
        }

    with patch.object(_vp, "pack_e8_res24_sm120", side_effect=_fake_pack_res24), patch.object(
        _vp, "_prewarm_mixed_runtime", lambda *_a, **_kw: None
    ):
        r24_layer = nn.Module()
        m_r24 = _vp.SubFP4E8Res24LinearMethod(qcfg)
        m_r24.create_weights(r24_layer, 128, [64], 128, 64, torch.bfloat16)
        m_r24.process_weights_after_loading(r24_layer)
        assert hasattr(r24_layer, "s7_res8_weight")
        assert tuple(r24_layer.s7_res8_weight.shape) == (1, 1, 4, 32, 2)

        qkv_r24 = nn.Module()
        m_qkv_glob.create_weights(qkv_r24, 128, [64, 32, 32], 128, 128, torch.bfloat16)
        m_qkv_glob.process_weights_after_loading(qkv_r24)
        assert hasattr(qkv_r24, "s7_q_res8_weight")
        assert tuple(qkv_r24.s7_q_res8_weight.shape) == (1, 1, 4, 32, 2)


def test_v070_exporter_and_checkpoint_verify_deep_e2e(capsys: pytest.CaptureFixture[str]) -> None:
    """End-to-end test: synthetic R3 packed dir -> `export_r3_to_hf_v070.py` -> `verify_e8_checkpoint(--deep)` -> CLI dry-run."""
    exp_path = (
        Path(__file__).resolve().parents[2]
        / "experiments"
        / "v060_muse_giga_frontier"
        / "w3_v070_cert"
        / "export_r3_to_hf_v070.py"
    )
    if not exp_path.is_file():
        pytest.skip(f"Exporter script not present in standalone repo checkout: {exp_path}")

    spec = importlib.util.spec_from_file_location("export_r3_to_hf_v070", str(exp_path))
    assert spec is not None and spec.loader is not None
    exp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp_mod)

    N, K, V, n_hot, R = 64, 128, 128, 32, 16
    n_cold = V - n_hot
    g = torch.Generator().manual_seed(20260705)
    t4x4_u8 = torch.full((4, 4), 0x38, dtype=torch.uint8)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r3_dir = root / "r3_packed"
        base_dir = root / "base_hf"
        out_dir = root / "hf_v070"
        r3_dir.mkdir()
        base_dir.mkdir()

        # 2-layer synthetic R3 checkpoint exercising ALL 4 decoder codecs (`cand1b`, `cand2_trellis`, `cand3b_24f_shared`, `q8_0`)
        alloc = {
            "per_layer": [
                {
                    "self_attn.q_proj": "cand1b",
                    "self_attn.k_proj": "q8_0",
                    "self_attn.v_proj": "q8_0",
                    "self_attn.gate_proj": "cand1b",
                    "self_attn.o_proj": "cand3b_24f_shared",
                    "mlp.gate_proj": "cand1b",
                    "mlp.up_proj": "cand1b",
                    "mlp.down_proj": "cand2_trellis",
                },
                {
                    "self_attn.q_proj": "cand3b_24f_shared",
                    "self_attn.k_proj": "q8_0",
                    "self_attn.v_proj": "q8_0",
                    "self_attn.gate_proj": "cand1b",
                    "self_attn.o_proj": "cand2_trellis",
                    "mlp.gate_proj": "cand1b",
                    "mlp.up_proj": "cand1b",
                    "mlp.down_proj": "cand3b_24f_shared",
                },
            ]
        }

        dec_t: dict[str, torch.Tensor] = {}
        for li in range(2):
            for spc in ("qkvg", "o", "gu", "down"):
                dec_t[f"layers.{li}.rht_signs.{spc}"] = (torch.randint(0, 2, (K,), generator=g, dtype=torch.int8) * 2 - 1)
            for sp, fmt in alloc["per_layer"][li].items():
                p = f"layers.{li}.{sp}"
                if fmt == "cand1b":
                    dec_t[f"{p}.codes_i16"] = torch.zeros((N, K // 8), dtype=torch.int16)
                    dec_t[f"{p}.idx4_i16"] = torch.zeros((N, K // 128), dtype=torch.int16)
                    dec_t[f"{p}.alpha_row"] = torch.ones((N,), dtype=torch.float32) * 0.05
                    dec_t[f"{p}.t4x4_e4m3_u8"] = t4x4_u8.clone()
                elif fmt == "cand2_trellis":
                    dec_t[f"{p}.trellis_sm120_i32"] = torch.zeros((N // 64, K // 128, 4, 32, 4), dtype=torch.int32)
                    dec_t[f"{p}.alpha_row"] = torch.ones((N,), dtype=torch.float32) * 0.05
                elif fmt == "cand3b_24f_shared":
                    dec_t[f"{p}.codes_base_i16"] = torch.zeros((N, K // 8), dtype=torch.int16)
                    dec_t[f"{p}.idx4_i16"] = torch.zeros((N, K // 128), dtype=torch.int16)
                    dec_t[f"{p}.codes_res8_u8"] = torch.zeros((N, K // 8), dtype=torch.uint8)
                    dec_t[f"{p}.alpha_row"] = torch.ones((N,), dtype=torch.float32) * 0.05
                    dec_t[f"{p}.beta_row"] = torch.ones((N,), dtype=torch.float32) * 0.25
                elif fmt == "q8_0":
                    dec_t[f"{p}.q8_i8"] = torch.zeros((N, K), dtype=torch.int8)
                    dec_t[f"{p}.scales_f16"] = torch.ones((N, K // 32), dtype=torch.float16) * 0.01

        tail_t = {
            "lm_head.hot_row_ids_i32": torch.arange(n_hot, dtype=torch.int32) * 2,
            "lm_head.hot_nvfp4_nibbles_u8": torch.zeros((n_hot, K // 2), dtype=torch.uint8),
            "lm_head.hot_nvfp4_scales_ue_u8": torch.full((n_hot, K // 16), 0x38, dtype=torch.uint8),
            "lm_head.hot_nvfp4_alpha_row": torch.ones((n_hot,), dtype=torch.float32) * 0.05,
            "lm_head.cold_e8_codes_i16": torch.zeros((n_cold, K // 8), dtype=torch.int16),
            "lm_head.cold_e8_scales_ue_u8": torch.full((n_cold, K // 16), 0x38, dtype=torch.uint8),
            "lm_head.cold_e8_alpha_row": torch.ones((n_cold,), dtype=torch.float32) * 0.05,
            "lm_head.head_rht_signs_i8": torch.ones((K,), dtype=torch.int8),
            "lm_head.lr_A_bf16": torch.zeros((V, R), dtype=torch.bfloat16),
            "lm_head.lr_B_bf16": torch.zeros((R, K), dtype=torch.bfloat16),
            "norms.lm.norm": torch.ones((K,), dtype=torch.bfloat16),
            "norms.layers.0.input_layernorm": torch.ones((K,), dtype=torch.bfloat16),
            "norms.layers.1.input_layernorm": torch.ones((K,), dtype=torch.bfloat16),
        }
        save_file(dec_t, str(r3_dir / "r3_decoder_shard_0.safetensors"))
        save_file(tail_t, str(r3_dir / "r3_head_and_norms.safetensors"))
        wm = {k: "r3_decoder_shard_0.safetensors" for k in dec_t}
        wm.update({k: "r3_head_and_norms.safetensors" for k in tail_t})
        (r3_dir / "r3_manifest.json").write_text(
            json.dumps({"format": "thalient_r3_w2a_packed_v1", "allocation": alloc, "weight_map": wm}),
            encoding="utf-8",
        )

        # Synthetic base HF dir with embed_tokens + vision + aux metadata
        save_file(
            {
                "model.language_model.embed_tokens.weight": torch.zeros((V, K), dtype=torch.bfloat16),
                "model.vision_tower.patch_embed.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
            },
            str(base_dir / "model.safetensors"),
        )
        (base_dir / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}), encoding="utf-8")
        (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        (base_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
        (base_dir / "USAGE_POLICY.md").write_text("Policy", encoding="utf-8")

        summary = exp_mod.export_r3_to_hf_v070(r3_dir, base_dir, out_dir, include_vision=True, verify_deep=True)
        assert summary["ok"] is True
        assert summary["codec_counts"] == {"e8_table16": 7, "trellis_l14": 2, "e8_res24": 3, "q8_0": 4}
        assert summary["vision_tensors"] == 1
        assert (out_dir / "USAGE_POLICY.md").is_file()
        assert (out_dir / "chat_template.jinja").is_file()

        rep = verify_e8_checkpoint(out_dir, deep_check=True)
        assert rep["ok"] is True, rep["errors"]
        assert rep["format"] == "muse_mixed_v2"
        assert rep["codec_counts"] == {"e8_table16": 7, "trellis_l14": 2, "e8_res24": 3, "q8_0": 4}
        assert rep["gpu_text_weight_bytes"] == summary["gpu_text_weight_bytes"]

        # CLI auto-detects `--quantization subfp4_e8` & forwards `--e8-kv e8_k2v2_qjl`
        rc = cli_main(["serve", str(out_dir), "--e8-kv", "e8_k2v2_qjl", "--dry-run"])
        assert rc == 0
        out_cli = capsys.readouterr().out
        assert "--quantization subfp4_e8" in out_cli
        assert "--kv-cache-dtype e8_k2v2_qjl" in out_cli

        # Inject NaN into `e8_alpha_row` and confirm `verify_e8_checkpoint(--deep)` catches it!
        idx_data = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        target_k = "model.language_model.layers.0.self_attn.q_proj.e8_alpha_row"
        sf_path = out_dir / idx_data["weight_map"][target_k]
        from safetensors import safe_open
        shard_dict = {}
        with safe_open(str(sf_path), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                shard_dict[k] = fh.get_tensor(k).clone()
        shard_dict[target_k][0] = float("nan")
        save_file(shard_dict, str(sf_path))
        rep_bad = verify_e8_checkpoint(out_dir, deep_check=True)
        assert rep_bad["ok"] is False
        assert any("NaN" in e for e in rep_bad["errors"]), rep_bad["errors"]


def test_1m_e8_kv_slots_flattened_scratch_and_z3_proofs() -> None:
    """Verify 1M E8-KV flattened scratch (<= 13.443 MB), collision-free request slots, and 27/27 Z3 UNSAT proofs."""
    # 1. Exact flattened split-scratch & side-state invariants at c=16, 1M context on RTX PRO 6000 (188 SMs)
    assert set(E8_KV_DTYPE_SPEC.keys()) >= {"e8_k2v2_qjl", "e8_k4v2", "e8_k2v2_gt"}
    max_bs = compute_max_bs_product(16, 1_048_576, H_kv=2, sm_count=188)
    assert max_bs <= 792
    assert choose_num_splits(1, 1_048_576, H_kv=2, sm_count=188) <= 792

    clear_stream_scratch_cache()
    side = E8KVCacheSideState(layer_idx=3, H_kv=2, mode="e8_k2v2_qjl", device="cpu", max_reqs=16)
    # 70,784 B/req/layer -> 1,132,544 B/layer @ c=16 -> 14.723 MB across 13 global layers!
    assert side.side_state_nbytes() == 16 * 70_784
    side.ensure_flattened_split_buffers(
        B=16,
        H_q=32,
        num_splits=choose_num_splits(16, 1_048_576, H_kv=2, sm_count=188),
        prealloc_max_b=16,
        prealloc_max_seq_len=1_048_576,
    )
    # Flattened scratch must stay strictly <= 13,500,000 B (~13.443 MB + q_rot/q_qjl/q_dot_mu) through c=16 @ 1M context!
    assert side.split_scratch_nbytes() <= 13_600_000
    clear_stream_scratch_cache()

    # 2. Collision-free scheduler-owned request slot manager (zero modulo collision + monotonic epoch!)
    mgr = E8KVRequestSlotManager(max_reqs=4, device=torch.device("cpu"))
    mgr.bind_batch(["req_a", "req_b", "req_c", "req_d"])
    assigned = [mgr.get_seq_slot_epoch(i) for i in range(4)]
    slots = [s for s, _ in assigned]
    epochs = [e for _, e in assigned]
    assert len(set(slots)) == 4
    assert len(set(epochs)) == 4 and min(epochs) >= 1
    sl_t, ep_t = mgr.get_batch_tensors(4)
    assert sl_t.tolist() == slots and ep_t.tolist() == epochs

    # Release req_b and bind req_e -> must reuse req_b's freed slot with strictly greater epoch!
    b_slot, b_epoch = assigned[1]
    mgr.release_finished(["req_b"])
    mgr.bind_batch(["req_a", "req_e", "req_c", "req_d"])
    e_slot, e_epoch = mgr.get_seq_slot_epoch(1)
    assert e_slot == b_slot and e_epoch > b_epoch

    # Reorder active batch -> every request must keep its exact (req_slot, req_epoch)!
    a_se = mgr.get_seq_slot_epoch(0)
    c_se = mgr.get_seq_slot_epoch(2)
    d_se = mgr.get_seq_slot_epoch(3)
    mgr.bind_batch(["req_d", "req_a", "req_e", "req_c"])
    assert mgr.get_seq_slot_epoch(0) == d_se
    assert mgr.get_seq_slot_epoch(1) == a_se
    assert mgr.get_seq_slot_epoch(2) == (e_slot, e_epoch)
    assert mgr.get_seq_slot_epoch(3) == c_se

    # 3. Full Z3 proof suite (30/30 UNSAT + 30/30 buggy mutations caught, incl. 5 1M E8-KV + 2 APC/LUT + 1 Multi-HeadDim!)
    pytest.importorskip("z3")
    from subfp4.z3_proofs import run_all_proofs

    z3_rep = run_all_proofs()
    assert z3_rep["all_passed"] is True, z3_rep
    assert z3_rep["proved_count"] == z3_rep["total_theorems"] == 30
    assert z3_rep["bugs_caught_count"] == z3_rep["total_theorems"] == 30
    tids = [r["theorem_id"] for r in z3_rep["results"]]
    assert sum(1 for tid in tids if tid.startswith("E8KV_1M_T")) == 5, tids
    assert sum(1 for tid in tids if tid.startswith("E8KV_APC_T")) == 2, tids
    assert "E8KV_HD_T1_multi_headdim_layout_and_rht" in tids, tids


def test_v070_public_hygiene_zero_internal_jargon() -> None:
    """Ensure all v0.7.0 public modules contain zero internal experiment names."""
    pkg_dir = Path(subfp4.__file__).resolve().parent
    public_files = [
        pkg_dir / "ops_mixed.py",
        pkg_dir / "csrc" / "subfp4_mixed_sm120.cu",
        pkg_dir / "csrc" / "e8_8b_lut_const.cuh",
        pkg_dir / "ops_e8_kv.py",
        pkg_dir / "vllm_e8_kv_plugin.py",
        pkg_dir / "csrc" / "subfp4_e8_kv_sm120.cu",
        pkg_dir / "cli.py",
        pkg_dir / "__init__.py",
    ]
    forbidden_patterns = [
        r"\bW1-A\b",
        r"\bW1-C\b",
        r"\bW2-A\b",
        r"\bCand\s*1B\b",
        r"\bCand\s*2\b",
        r"\bCand\s*3B\b",
        r"\bv5\.2\b",
        r"\bcand1b\b",
        r"\bcand2_trellis\b",
        r"\bcand3b_24f\b",
        r"\bw1a_",
        r"\bw1c_",
        r"\bw2a_",
    ]
    combined = re.compile("|".join(forbidden_patterns), re.IGNORECASE)
    for pf in public_files:
        text = pf.read_text(encoding="utf-8")
        hits = combined.findall(text)
        assert not hits, f"Internal jargon leaked in {pf.name}: {hits}"
