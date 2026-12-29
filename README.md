# SubFP4

SubFP4 is an Apache-2.0 vLLM plugin and PyTorch CUDA kernel library for running 2-bit E8 models on NVIDIA Blackwell.

Muse-Glimmer-1.5-30B v5 decoded at **77.75 tokens/s** after a 250K-token prompt, peaking at **10.13 GiB** of GPU memory on one RTX PRO 6000 (9.997 GiB at 66.87 tokens/s with `e8_k2v2_qjl`). DeepSeek-V4.1-Flash ran on two 96 GB RTX PRO 6000 GPUs.

Both deployments were tested with **vLLM 0.36.0** in text-only mode (`--language-model-only`). Deployment on a physical 12 GB card remains untested.

Version 0.6.0 · Apache-2.0

[Quickstart](#quickstart) · [Models](#models) · [Benchmarks](#benchmarks) · [Verification](#verification)

## Models

| Model | Tested deployment | Download |
|---|---|---:|
| [Muse-Glimmer-1.5-30B](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4) | 1× RTX PRO 6000, text-only. 9.91 GiB cold / 10.13 GiB active peak at 250K with `e8_k4v2` (77.75 tok/s). 7.63 GB stored GPU text weights (7.3 GiB loaded). | 14.16 GB (4 shards) |
| [DeepSeek-V4.1-Flash](https://huggingface.co/ThalientLabs/DeepSeek-V4.1-Flash-SubFP4) | 2× RTX PRO 6000, TP=2, text-only. 192 GB host RAM recommended. | 274.38 GB (44 shards) |

The single-GPU DeepSeek-V4.1 preview uses a separate checkpoint planned for a later release.

## Quickstart

### Install

Tested with **vLLM 0.36.0** (`vllm/vllm-openai:v0.36.0`, CUDA 13.2, PyTorch 2.14.0+cu132). Pin `vLLM 0.36.0`; newer upstream builds (including floating `:latest`) may change DeepSeek-V4.1 `sm_120a` KV block-size defaults.

```bash
# Inside vllm/vllm-openai:v0.36.0 (tested environment)
pip install --no-deps "subfp4==0.6.0"

# Or install from source
git clone https://github.com/ThalientLabs/subfp4.git
pip install --no-deps --no-build-isolation -e ./subfp4
```

Installing `subfp4` registers the CLI (`subfp4 info`, `subfp4 verify`, `subfp4 serve`) and the `vllm.general_plugins` entry point. `--quantization subfp4_e8` auto-detects both `packed_e8_scale4_v5` (Muse v5) and `packed_e8_v1` (DeepSeek-V4.1-Flash). `subfp4 serve` never enables `--trust-remote-code` automatically and redacts `--api-key` and `--hf-token` in startup logs. For CPU-only verification without a GPU, jump to [Verification](#verification).

### Serve Muse-Glimmer-1.5-30B (v5)

```bash
subfp4 verify --deep ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4

# 1x RTX PRO 6000 (96 GB), text-only, vLLM 0.36.0.
# Cold peak 9.91 GiB / active 250K peak 10.13 GiB (77.75 tok/s); physical 12 GB cards are untested.
VLLM_KV_CACHE_LAYOUT=HND SUBFP4_CPU_EMBED=1 \
vllm serve ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 \
  --quantization subfp4_e8 --dtype bfloat16 --language-model-only \
  --kv-cache-dtype e8_k4v2 --kv-cache-dtype-skip-layers sliding_window \
  --block-size 128 --attention-backend TRITON_ATTN \
  --kv-cache-memory-bytes 1000000000 \
  --max-model-len 262144 --max-num-seqs 1 --max-num-batched-tokens 512 \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2]}' \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser muse --reasoning-parser muse \
  --port 8000
```

Direct pinned-CPU `embed_tokens` loading (`SUBFP4_CPU_EMBED=1`, 0 MB GPU load spike) and init-time RoPE cache clamping run automatically for Muse v5, and no `--fp8-lm-head` flag is needed because the `NVFP4+r64` output head is baked into the checkpoint. Swap `--kv-cache-dtype e8_k4v2 --kv-cache-memory-bytes 1000000000` for `--kv-cache-dtype e8_k2v2_qjl --kv-cache-memory-bytes 840000000` to hold 299,764 KV tokens (1.14× 262K) at 9.78 GiB cold / 9.997 GiB active peak and 66.87 tok/s.

### Serve DeepSeek-V4.1-Flash

```bash
subfp4 verify --deep ThalientLabs/DeepSeek-V4.1-Flash-SubFP4

# W2A8 + quantized DSpark on 2x RTX PRO 6000 (TP=2, vLLM 0.36.0, 192 GB host RAM recommended)
subfp4 serve ThalientLabs/DeepSeek-V4.1-Flash-SubFP4 \
  --quantization subfp4_e8 --tensor-parallel-size 2 --e8-w2a8 --dspark 4 \
  --cpu-embed --fp8-lm-head --kv-cache-memory-bytes 4500000000 \
  --disable-custom-all-reduce --language-model-only \
  --max-model-len 262144 --max-num-seqs 4 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --port 8001
```

Omit `--dspark 4` for the lower-memory `W2A8` configuration (79.98 GiB/GPU loaded weights, 4.99× 262K KV slots).

### What changed in v0.6.0

- **Muse v5 and `E8-KV`:** Added native 4-level 2.125 bpw decoder kernels, `Q8_0` K/V projections, baked `NVFP4+r64` output heads, direct pinned-CPU embedding streaming, init-time RoPE clamping, and two compressed KV-cache formats (`e8_k4v2` and `e8_k2v2_qjl`) for global attention layers.
- **Heterogeneous MoE and memory efficiency:** Added 46 zero-spill `sm_120a` kernels for 12-bit/16-bit mixed-precision MoE, multi-threaded `os.pread` Engram streaming, GS=16 scale deduplication, and lazy scratch allocation.
- **Verification:** All 196 production `sm_120a` kernels compiled with zero register spills and zero stack allocation (`nvcc 13.2`), alongside 22 CPU Z3/NumPy checks and 18 Linux `pytest` tests. See [CHANGELOG.md](CHANGELOG.md) for full technical details.

## Hardware and dependencies

| GPU | Arch | Min CUDA | Status | Notes |
|---|---|---|---|---|
| RTX PRO 6000 (96 GB, 1× and TP=2) | `sm_120a` | 12.8 | Supported | Tested with CUDA 13.2, PyTorch 2.14.0+cu132, vLLM 0.36.0 (pin 0.36.0), drivers 580.196.11 and 595.91.07 |
| RTX 5090 (32 GB) | `sm_120a` | 12.8 | Supported | Tested with vLLM 0.35.0, driver 580.76.05 (driver >= 595.45.04 required for CUDA 13.2 `DFlash-2` paths) |
| NVIDIA B300 (288 GB) | `sm_103a` | 12.9 | Supported | `--e8-w2a8` falls back to `W2A16`; 192 GB host RAM required for DeepSeek Engram |
| NVIDIA B200 | `sm_100a` | 12.8 | Experimental | Dispatch present; not yet qualified |
| Physical 12–16 GB Blackwell GPUs | `sm_120a` | 12.8 | Untested | Muse v5 peak memory (9.91 / 10.13 GiB with `e8_k4v2`, 9.78 / 9.997 GiB with `e8_k2v2_qjl`) was measured on a 96 GB RTX PRO 6000; physical 12 GB and 16 GB cards remain untested |

JIT compilation requires `nvcc`, a compatible C++ compiler (`g++ 13.3` tested), CUDA headers/libraries (`libcuda`, `cuBLASLt`), and CUTLASS/CuTe headers for `sm_103a` (auto-discovered from `flashinfer/data/cutlass/include` or `CUTLASS_PATH`). Compiled `.so` binaries are cached in `~/.cache/subfp4/so_cache` (`0o700`).

## Benchmarks

![SubFP4 compression and quality](assets/e8/chart_01_e8_blackwell_fleet_vram_and_quality.png)

### Deployment and memory

| Configuration | Status | Hardware | Disk size | Loaded GPU weights | Observed peak / post-boot | Proposed OE estimate* |
|---|---|---|---:|---:|---:|---:|
| DeepSeek-V4.1-Flash, W2A8 | Released | 2× RTX PRO 6000, TP=2 | 274.38 GB | 79.98 GiB/GPU | 88.09 GiB/GPU post-boot | 165.39 GB (271.17 GB unified) |
| DeepSeek-V4.1-Flash, W2A8 + DSpark | Released | 2× RTX PRO 6000, TP=2 | 274.38 GB | 82.42 GiB/GPU | 90.92 GiB/GPU post-boot (113.24 GiB RSS) | 170.19 GB (275.96 GB unified) |
| Muse v5, `e8_k4v2` | Released | 1× RTX PRO 6000 (1.00 GB KV) | 14.16 GB (4 shards) | 7.3 GiB (7.63 GB / 7.10 GiB stored) | 9.91 GiB cold / 10.13 GiB active peak at 250K | 9.96 GB (12.65 GB unified) |
| Muse v5, `e8_k2v2_qjl` | Released | 1× RTX PRO 6000 (0.84 GB KV) | 14.16 GB (4 shards) | 7.3 GiB (7.63 GB / 7.10 GiB stored) | 9.78 GiB cold / 9.997 GiB active peak at 250K | 9.83 GB (12.52 GB unified) |
| DeepSeek 552B Het MoE, W2A8 + E8-DSpark | Preview | 1× RTX PRO 6000 (96 GB) | Separate checkpoint | 88.96 GiB (84.41 non-MTP) | 94.91 GiB peak at 250K | 92.06 GB (non-MTP) |

*Estimates use Thalient Labs' proposed `gguf_memory.py` extension (decimal GB). Official uncapped OpenEvals results are pending.

### Serving throughput

Head-to-head and standalone DeepSeek runs are reported separately (recorded on `vLLM 0.36.0` with the prior pre-0.6.0 release candidate sharing the same `W2A8`/`E8-DSpark` kernels; Muse v5 rows reflect the installed `subfp4==0.6.0` wheel). See the [Muse model card](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4) and [DeepSeek model card](https://huggingface.co/ThalientLabs/DeepSeek-V4.1-Flash-SubFP4) for full tables.

| Model and run | Hardware | Single request | Four requests (total / per req) | Functional and retrieval checks |
|---|---|---:|---:|---|
| Muse v5, `e8_k4v2` (`subfp4 0.6.0` wheel) | 1× RTX PRO 6000 | 77.75 tok/s after 249,669-tok prompt (116.7 s TTFT) | — | 7/7 API; 12/12 tools; 3/3 retrieval through 250K; 1.08× 262K KV |
| Muse v5, `e8_k2v2_qjl` (`subfp4 0.6.0` wheel) | 1× RTX PRO 6000 | 66.87 tok/s after 249,669-tok prompt (133.6 s TTFT) | — | 7/7 API; 12/12 tools; 3/3 retrieval through 250K; 1.14× 262K KV |
| DeepSeek W2A8 (head-to-head, pre-0.6.0 run)* | 2× RTX PRO 6000 | 75.25 prose / 76.20 coding tok/s | 249.56 (62.4) prose / 242.70 (60.7) coding | 7/7 greedy API baseline; 4.99× 262K KV |
| DeepSeek W2A8 + DSpark (head-to-head, pre-0.6.0 run)* | 2× RTX PRO 6000 | 138.57 prose / 199.86 coding (2.62×) | 310.80 (77.7) prose / 312.49 (78.1) coding | 5/5 TB 2.1 in 158.7 s vs 465.6 s (2.93×); 3/3 retrieval through 250K; 11/12 tools |
| DeepSeek W2A8 + DSpark (standalone repro, pre-0.6.0 run) | 2× RTX PRO 6000 | 140.75 prose / 205.09 coding (AL=4.339) | 324.63 (81.2) prose / 368.60 (92.2) coding | 7/7 API; 12/12 tools; 2/2 retrieval (32K/250K); 4.67× 262K KV |
| DeepSeek 552B Het MoE + E8-DSpark (preview) | 1× RTX PRO 6000 | 132.5 coding (AL=4.08; 54.4 non-MTP coding) | 323.7 (80.9) coding (180.5 non-MTP coding; 1,094 mJ/tok) | 7/7 API; 12/12 tools; 3/3 retrieval through 250K; 7/10 TB 2.1 |

*An earlier non-speculative `v2` (`W2A16/W2A4`) diagnostic run scored 13/19 on Terminal-Bench 2.1; the 465.6 s to 158.7 s (2.93×) comparison measures a matched 5-task subset against that earlier non-MTP baseline.

![SubFP4 serving throughput](assets/e8/chart_02_live_vllm_throughput_and_cost.png)

### Quality summary

- **Muse-Glimmer-1.5-30B v5 (`7.63 GB` stored GPU text weights):** We evaluated the deployed quantized weights and `NVFP4+r64` output head using BF16 dequantization across the 796-task Clean-6 suite (greedy, `reasoning_effort="low"`, 0/796 loops); live vLLM serving, `E8-KV` cache compression, and native OpenAI `tools=[]` (12/12 in both cache modes) were tested separately. Muse v5 finished one HumanEval+ task behind dense BF16 (91.46% vs 92.07%). Its largest accuracy gap was on MMLU-Pro, at 75.0% vs 83.0%. Across all six benchmarks, Mean-6 was 86.42% vs 89.26% (Core-5 86.83% vs 89.61%, pooled 685/796 = 86.06%; WT2 PPL 7.8239, KL 0.2439). See the Muse model card for local Docker OpenEvals comparisons against dense BF16, `Ora 2.5bpw`, `ISTA IQ2_XS`, and `Qwen3.5-9B`.
- **DeepSeek-V4.1-Flash (49,128 frozen tokens vs upstream MXFP4):** `W2A8` measured 0.09893 mean KL, close to `W2A16` (0.09890) and below `W2A4` (0.10806) with `--fp8-lm-head`. `UD-IQ2_XXS` scored 0.09667 KL (Macro NLL 0.56508 vs 0.57023), with the 3-domain bootstrap interval crossing zero.
- **DeepSeek 1× 96 GB preview (separate upcoming checkpoint):** 3-domain Macro NLL measured 0.6402 (`W2A16`) and 0.6416 (`W2A8`), lower across all three domains than 124.2 GB `UD-IQ1_S` (0.690).

### Kernel benchmarks (historical `subfp4 0.4.0`–`0.5.4`, 256 MB L2-cold, 50 Hz NVML)

| Architecture and workload | SubFP4 measured | vs measured baseline | vs NVFP4 (labeled measured vs modeled) | Power / energy (paired NVML) |
|---|---|---|---|---|
| RTX 5090 Fused MoE GateUp (`E=288, k=8, 4096²`) | 43.0–1,632 µs (1.45 TB/s, 81% GDDR7) | 4.05×–6.60× vs Triton BF16; 1.29×–4.96× vs RegFused E8→FP16 | 1.31×–2.33× vs modeled 75%-BW NVFP4 roofline (analytical) | 4.19×–8.65× lower mJ/tok vs BF16 |
| RTX 5090 Muse v3 52L E2E (`KV=512`, standalone) | 126.0 (B=1) to 2,303.8 tok/s (B=32) | BF16 (59.6 GB) OOMs | 2.00× (B=1) to 1.26× (B=32) vs measured `cuBLASLt NVFP4`; `NVFP4` leads `pp2048` 16,950 vs 8,207 | 1.68× lower mJ/tok vs NVFP4 at B=1 |
| NVIDIA B300 Fused MoE L3 (`E=288, k=8`, B=1..2048, `subfp4 0.4.0`) | 0.125–2.054 ms (~2.0 TB/s ALU cap) | 1.95×–2.66× vs fused BF16 `_grouped_mm`; 0.98× (B=1) and 1.62× (B=8) vs measured TriNest NVFP4 full layer | 0.20×–0.76× GateUp vs modeled 75%-BW `tcgen05` NVFP4 roofline | 517–740 W vs 586–1,049 W paired BF16 (701 vs 1,049 W = -348 W at B=128; 165.1M vs 43.0M layer-tok/s/MW; 2.68×–4.37× lower energy) |

![SubFP4 kernel performance and energy](assets/e8/chart_03_steelman_silicon_and_energy.png)

## Limitations

- **Bandwidth vs ALU balance.** On RTX 5090 and RTX PRO 6000, register unpacking hides behind GDDR7 fetches (1.45 TB/s on 5090). On NVIDIA B300 (8.0 TB/s HBM3e), unpacking hits an ALU ceiling near 2.0 TB/s, beating fused BF16 while trailing a modeled 75%-BW `tcgen05` NVFP4 roofline when a model fits in 4-bit.
- **Compute-bound prefill.** Native `cuBLASLt NVFP4` remains faster on dense `pp2048` prefill (1.56×–2.07×).
- **Concurrent speculative verification.** On DeepSeek-V4.1 across 2× RTX PRO 6000 with `--dspark 4`, concurrency-4 coding reached 78.1–92.2 tok/s/req because `B=20` verification reads roughly 4.4× more unique experts per step.
- **Hardware and modality gaps.** Both released checkpoints were tested in text-only mode (`--language-model-only`). Physical 12 GB GPU deployment, 16 GB speculative configs, Muse v5 with `DFlash-2`, and B200 (`sm_100a`) remain untested.
- **vLLM version sensitivity.** Serving was tested with `vLLM 0.36.0`; newer upstream builds may change DeepSeek-V4.1 `sm_120a` KV block-size defaults.
- **OpenEvals status.** Estimates use Thalient Labs' proposed `gguf_memory.py` extension. Official uncapped OpenEvals results are pending.

## How it works

SubFP4 uses the structured 16-bit codebook `E8-E2M1-1KB-RM13`, which selects 63,073 distinct E8 lattice vectors whose coordinates (`{0, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0}`) are exact in NVIDIA's `OCP E2M1` (`NVFP4`) format (Mode-0 is an exact bijection onto all 32,768 even-parity half-integer vectors). Core weights plus group scales occupy 2.0625 bpw (`GS=128`), 2.125 bpw (`packed_e8_scale4_v5` 4-level 2-bit/16-wt scale table, paired with `Q8_0` K/V projections and a prepacked `NVFP4+r64` `ARCHead` output head on Muse v5), or 2.500 bpw (`GS=16` with deduplicated 0.500 bpw `S16_ue` scales). Kernels unpack eight weights per 16-bit code in registers through a 2.06 KB shared-memory table with online `RHT_128`, feeding Blackwell `mma.sync` (`kind::mxf8f6f4` W2A8 and `kind::mxf4` W2A4) or `tcgen05` Tensor Cores directly. `E8-KV` compresses global attention layers while leaving sliding-window layers in BF16, and the 12-bit/16-bit heterogeneous MoE kernels pack selected layers using a 16 KiB 4,096-entry lookup table.

## Verification

With CUDA 13.2, all 196 production `sm_120a` kernels (168 core and 28 Muse v5) compiled with zero register spills and zero stack allocation. The CPU verification suite checks 22 encoding, packing and indexing invariants using Z3 and exhaustive NumPy checks, alongside 18 Linux `pytest` tests. Its scope excludes full CUDA execution, memory safety, vLLM integration and downstream model quality.

```bash
pip install -e ".[proofs,dev]"
pytest tests/ -v
python -m subfp4.z3_proofs --no-save
```

## Python API

```python
import torch
import subfp4
from subfp4.e8_codebook import quantize_e8_e2m1
from subfp4.checkpoint import make_rht_signs_i8

N, K, B = 4096, 4096, 32
W_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.02
x_bf16 = torch.randn(B, K, dtype=torch.bfloat16, device="cuda")
rht_signs = make_rht_signs_i8(K, seed=42).cuda()

q = quantize_e8_e2m1(W_bf16, group_size=16, apply_rht128=True, rht_signs=rht_signs, scale_dtype="ue4m3")
packed = subfp4.pack_e8(q["codes"], scales_f16=q["scales_f16"], group_size=16)
y = subfp4.e8_gemm_w2a8(
    x_bf16, packed["weight"], packed["scales"], packed["alpha_row"],
    group_size=16, scales_f16=packed.get("scales_f16"), apply_rht128=True, rht_signs=q["rht_signs"],
)
```

## License, prior work and citation

`subfp4` is licensed under the **Apache-2.0 License** (Thalient Labs). Released model checkpoints carry their own upstream licenses (MIT for DeepSeek-V4.1-Flash; Apache-2.0 plus Meta's `USAGE_POLICY.md` for Muse-Glimmer-1.5-30B).

This work builds on QuIP#, QTIP, NestQuant, and E8-QAT.

```bibtex
@misc{thalient2026subfp4,
  title  = {SubFP4: 2-Bit E8 Lattice Quantization Directly Inside NVIDIA Blackwell NVFP4 Tensor Cores},
  author = {Thalient Labs},
  year   = {2026},
  url    = {https://thalientlabs.ai/research/subfp4}
}
```
