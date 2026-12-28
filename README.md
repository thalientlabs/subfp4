# SubFP4

2-bit E8 inference for NVIDIA Blackwell, with a vLLM plugin and PyTorch CUDA operators.

SubFP4 stores eight quantized weights in a 16-bit code. The CUDA kernels unpack them directly into FP4 operands in registers.

Version 0.6.0 · Apache-2.0

[Quickstart](#quickstart) · [Models](#models) · [Benchmarks](#benchmarks) · [Verification](#verification)

## Models

| Model | Tested deployment | Download |
|---|---|---:|
| [Muse-Glimmer-1.5-30B](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4) | 1× RTX PRO 6000, text-only. 11.79 GiB peak at 250K with `e8_k4v2` under an 11.45 GiB vLLM budget. | 17.13 GB |
| [DeepSeek-V4.1-Flash](https://huggingface.co/ThalientLabs/DeepSeek-V4.1-Flash-SubFP4) | 2× RTX PRO 6000, TP=2. 192 GB host RAM recommended. | 274.38 GB |

The single-GPU DeepSeek-V4.1 preview uses a separate checkpoint planned for a later release.

### What changed in v0.6.0

- Added compressed `E8-KV` cache formats (`e8_k4v2` at 106 B/head/tok and `e8_k2v2_qjl` at 84 B/head/tok) via `--e8-kv` for supported global attention layers.
- Deduplicated `sm_120a` GS=16 group scales to 0.500 bpw and made dense/MoE scratch allocation lazy, reducing loaded weights by 1.92 GiB on Muse v4-GS16 and 1.12 GiB on E8-DSpark.
- Added 46 zero-spill `sm_120a` kernels for 12-bit/16-bit heterogeneous MoE and hybrid dense execution, plus `NVMePreadLRUEngramTable`.
- Expanded the CPU verification suite to 22 invariant checks and 11 smoke tests. See [CHANGELOG.md](CHANGELOG.md) for full release notes.

## Quickstart

### Install

```bash
pip install "subfp4[serve]==0.6.0"

# Or install from source inside vllm/vllm-openai:latest
git clone https://github.com/ThalientLabs/subfp4.git
cd subfp4
pip install --no-deps --no-build-isolation -e .
```

Installing `subfp4` registers the CLI (`subfp4 info`, `subfp4 verify`, `subfp4 serve`) and the `vllm.general_plugins` entry point. `subfp4 serve` never enables `--trust-remote-code` automatically and redacts `--api-key` and `--hf-token` in startup logs. For CPU-only verification without a GPU, jump to [Verification](#verification).

### Serve Muse-Glimmer-1.5-30B

```bash
subfp4 verify --deep ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4

# RTX PRO 6000 (96 GB) reproduction: sets an 11.45 GiB vLLM memory budget (peak at 250K: 11.79 GiB).
# Adjust --gpu-memory-utilization for other GPUs; physical 12 GB cards have not been tested.
subfp4 serve ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 \
  --language-model-only --cpu-embed --fp8-lm-head --e8-w2a16 \
  --e8-kv e8_k4v2 \
  --gpu-memory-utilization 0.1198 \
  --max-model-len 262144 --max-num-seqs 4 --max-num-batched-tokens 1024 \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser muse --reasoning-parser muse \
  --port 8000
```

Swap `--e8-kv e8_k4v2` for `--e8-kv e8_k2v2_qjl` to fit more tokens in the same KV allocation (335,514 vs 265,863 tokens in 2.21 GiB) at lower decode speed (45.03 vs 49.57 tok/s).

### Serve DeepSeek-V4.1-Flash

```bash
subfp4 verify --deep ThalientLabs/DeepSeek-V4.1-Flash-SubFP4

# W2A8 + quantized DSpark on 2x RTX PRO 6000 (TP=2, 192 GB host RAM recommended)
subfp4 serve ThalientLabs/DeepSeek-V4.1-Flash-SubFP4 \
  --tensor-parallel-size 2 --e8-w2a8 --dspark 4 --cpu-embed --fp8-lm-head \
  --kv-cache-memory-bytes 4500000000 --disable-custom-all-reduce --language-model-only \
  --max-model-len 262144 --max-num-seqs 4 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --port 8000
```

Omit `--dspark 4` for the lower-memory `W2A8` configuration (79.98 GiB/GPU loaded weights, 4.99× 262K KV slots).

## Hardware and dependencies

| GPU | Arch | Min CUDA | Status | Notes |
|---|---|---|---|---|
| RTX PRO 6000 (96 GB, 1× and TP=2) | `sm_120a` | 12.8 | Supported | Tested with CUDA 13.2, PyTorch 2.14.0+cu132, vLLM 0.35.0–0.36.0, drivers 580.196.11 and 595.91.07 |
| RTX 5090 (32 GB) | `sm_120a` | 12.8 | Supported | Tested with vLLM 0.35.0, driver 580.76.05 (driver >= 595.45.04 required for CUDA 13.2 `DFlash-2` paths) |
| NVIDIA B300 (288 GB) | `sm_103a` | 12.9 | Supported | `--e8-w2a8` falls back to `W2A16`; 192 GB host RAM required for DeepSeek Engram |
| NVIDIA B200 | `sm_100a` | 12.8 | Experimental | Dispatch present; not yet qualified |
| Physical 12–16 GB Blackwell GPUs | `sm_120a` | 12.8 | Unverified | Muse peak memory was measured on a 96 GB RTX PRO 6000 under an 11.45 GiB vLLM budget; physical 12 GB and 16 GB speculative configs are untested |

JIT compilation requires `nvcc`, a compatible C++ compiler (`g++ 13.3` tested), CUDA headers/libraries (`libcuda`, `cuBLASLt`), and CUTLASS/CuTe headers for `sm_103a` (auto-discovered from `flashinfer/data/cutlass/include` or `CUTLASS_PATH`). Compiled `.so` binaries are cached in `~/.cache/subfp4/so_cache` (`0o700`).

## Benchmarks

![SubFP4 compression and quality](assets/e8/chart_01_e8_blackwell_fleet_vram_and_quality.png)

### Deployment and memory

| Configuration | Status | Hardware | Disk size | Loaded weights | Observed peak / post-boot | Proposed OE estimate* |
|---|---|---|---:|---:|---:|---:|
| DeepSeek-V4.1-Flash, W2A8 | Released | 2× RTX PRO 6000, TP=2 | 274.38 GB | 79.98 GiB/GPU | 88.09 GiB/GPU post-boot | 165.39 GB (271.17 GB unified) |
| DeepSeek-V4.1-Flash, W2A8 + DSpark | Released | 2× RTX PRO 6000, TP=2 | 274.38 GB | 82.42 GiB/GPU | 90.92 GiB/GPU post-boot (113.24 GiB RSS) | 170.19 GB (275.96 GB unified) |
| Muse v4-GS16, `e8_k4v2` | Released | 1× RTX PRO 6000 (11.45 GiB budget) | 17.13 GB | 8.91 GiB | 10.92 idle / 11.79 GiB peak at 250K | 11.54 GB |
| Muse v4-GS16, `e8_k2v2_qjl` | Released | 1× RTX PRO 6000 (11.45 GiB budget) | 17.13 GB | 8.91 GiB | 10.93 idle / 11.80 GiB peak at 250K | 11.39 GB |
| DeepSeek 552B Het MoE, W2A8 + E8-DSpark | Preview | 1× RTX PRO 6000 (96 GB) | Separate checkpoint | 88.96 GiB (84.41 non-MTP) | 94.91 GiB peak at 250K | 92.06 GB (non-MTP) |

*Proposed OpenEvals estimates are computed via our proposed `gguf_memory.py` safetensors and E8-KV patch, which has not yet been submitted to OpenEvals.

### Serving throughput

Head-to-head and standalone DeepSeek runs are reported separately. See the [DeepSeek model card](https://huggingface.co/ThalientLabs/DeepSeek-V4.1-Flash-SubFP4) and [Muse model card](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4) for full tables.

| Model and run | Hardware | Single request | Four requests (total / per req) | Functional and retrieval checks |
|---|---|---:|---:|---|
| DeepSeek W2A8 (head-to-head) | 2× RTX PRO 6000 | 75.25 prose / 76.20 coding tok/s | 249.56 (62.4) prose / 242.70 (60.7) coding | 13/19 TB 2.1; 4.99× 262K KV |
| DeepSeek W2A8 + DSpark (head-to-head) | 2× RTX PRO 6000 | 138.57 prose / 199.86 coding (2.62×) | 310.80 (77.7) prose / 312.49 (78.1) coding | 5/5 TB 2.1 in 158.7 s vs 465.6 s (2.93×); 3/3 retrieval through 250K; 11/12 tools |
| DeepSeek W2A8 + DSpark (standalone repro) | 2× RTX PRO 6000 | 140.75 prose / 205.09 coding (AL=4.339) | 324.63 (81.2) prose / 368.60 (92.2) coding | 7/7 API; 12/12 tools; 2/2 retrieval (32K/250K); 4.67× 262K KV |
| Muse v4-GS16, `e8_k4v2` | 1× RTX PRO 6000 | 49.57 tok/s after 249,649-tok prompt | — | 7/7 API; 12/12 tools; 3/3 retrieval through 250K (31.5K/130.8K/249.8K) |
| Muse v4-GS16, `e8_k2v2_qjl` | 1× RTX PRO 6000 | 45.03 tok/s after 249,649-tok prompt | — | 7/7 API; 12/12 tools; 3/3 retrieval through 250K; 1.28× 262K KV |
| DeepSeek 552B Het MoE + E8-DSpark (preview) | 1× RTX PRO 6000 | 132.5 coding (AL=4.08) | 323.7 (80.9) coding (1,094 mJ/tok) | 7/7 API; 12/12 tools; 3/3 retrieval through 250K; 7/10 TB 2.1 |

![SubFP4 serving throughput](assets/e8/chart_02_live_vllm_throughput_and_cost.png)

### Quality summary

- **DeepSeek-V4.1-Flash (49,128 frozen tokens vs upstream MXFP4):** `W2A8` measured 0.09893 mean KL, close to `W2A16` (0.09890) and below `W2A4` (0.10806) with `--fp8-lm-head`. `UD-IQ2_XXS` scored 0.09667 KL (Macro NLL 0.56508 vs 0.57023), with the 3-domain bootstrap interval crossing zero.
- **DeepSeek 1× 96 GB preview (separate upcoming checkpoint):** 3-domain Macro NLL measured 0.6402 (`W2A16`) and 0.6416 (`W2A8`), lower across all three domains than 124.2 GB `UD-IQ1_S` (0.690).
- **Muse-Glimmer-1.5-30B v4-GS16:** Five-benchmark Core-5 mean rose from 85.03% (`v3`) to 86.89% (660/764 vs 644/764), and WT2 KL against dense BF16 dropped from 0.2934 to 0.2266. Prompt-JSON `Tool-Call (32)` fell from 32/32 to 22/32, lowering Macro-6 from 87.52% to 83.87%, while both `E8-KV` modes passed 12/12 native OpenAI `tools=[]` tests. On a 50-task local Docker OpenEvals slice (100-turn cap, concurrency 4; not an official uncapped leaderboard score), Muse v4-GS16 with `e8_k4v2` solved 15/25 Terminal-Bench 2.1 and 8/25 DeepSWE tasks (slice index 46.00 ± 6.77 SE).

### Kernel benchmarks (256 MB L2-cold, 50 Hz NVML)

| Architecture and workload | SubFP4 measured | vs measured baseline | vs NVFP4 (labeled measured vs modeled) | Power / energy |
|---|---|---|---|---|
| RTX 5090 Fused MoE GateUp (`E=288, k=8, 4096²`) | 43.0–1,632 µs (1.45 TB/s, 81% GDDR7) | 4.05×–6.60× vs Triton BF16; 1.29×–4.96× vs RegFused E8→FP16 | 1.31×–2.33× vs modeled 75%-BW NVFP4 roofline (analytical) | 4.19×–8.65× lower mJ/tok vs BF16 |
| RTX 5090 Muse-30B 52L E2E (`KV=512`, standalone) | 126.0 (B=1) to 2,303.8 tok/s (B=32) | BF16 (59.6 GB) OOMs | 2.00× (B=1) to 1.26× (B=32) vs measured `cuBLASLt NVFP4`; `NVFP4` leads `pp2048` 16,950 vs 8,207 | 1.68× lower mJ/tok vs NVFP4 at B=1 |
| NVIDIA B300 Fused MoE L3 (`E=288, k=8`, B=1..2048) | 0.125–2.054 ms (~2.0 TB/s ALU cap) | 1.95×–2.66× vs fused BF16 `_grouped_mm`; 0.98× (B=1) and 1.62× (B=8) vs measured TriNest NVFP4 full layer | 0.20×–0.76× vs modeled 75%-BW `tcgen05` NVFP4 roofline | 517–740 W (360–583 W below 1,100 W TDP); 2.68×–4.37× lower energy vs BF16; 701 W vs 1,085 W at B=128 (165.1M vs 43.0M layer-tok/s/MW) |

![SubFP4 kernel performance and energy](assets/e8/chart_03_steelman_silicon_and_energy.png)

## Limitations

- **Bandwidth vs ALU balance.** On RTX 5090 and RTX PRO 6000, register unpacking hides behind GDDR7 fetches (1.45 TB/s on 5090). On NVIDIA B300 (8.0 TB/s HBM3e), unpacking hits an ALU ceiling near 2.0 TB/s, beating fused BF16 while trailing a modeled 75%-BW `tcgen05` NVFP4 roofline when a model fits in 4-bit.
- **Compute-bound prefill.** Native `cuBLASLt NVFP4` remains faster on dense `pp2048` prefill (1.56×–2.07×).
- **Concurrent speculative verification.** On DeepSeek-V4.1 across 2× RTX PRO 6000 with `--dspark 4`, concurrency-4 coding reached 78.1–92.2 tok/s/req because `B=20` verification reads roughly 4.4× more unique experts per step.
- **Hardware and modality gaps.** Both released checkpoints were tested in text-only mode (`--language-model-only`). Physical 12 GB GPU deployment, 16 GB speculative configs, Muse `v4-GS16 + DFlash-2` (requires driver >= 595.45.04), and B200 (`sm_100a`) remain unverified.
- **Tool-calling split on Muse v4.** Prompt-JSON `Tool-Call (32)` dropped to 22/32 while live native OpenAI `tools=[]` passed 12/12 on both `E8-KV` modes.
- **OpenEvals status.** Local Muse OpenEvals runs used a 100-turn cap on subsets and are not official uncapped leaderboard scores. Proposed `gguf_memory.py` safetensors estimates have not yet been submitted upstream.

## How it works

SubFP4 uses the structured 16-bit codebook `E8-E2M1-1KB-RM13`, which selects 63,073 distinct E8 lattice vectors whose coordinates (`{0, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0}`) are exact in NVIDIA's `OCP E2M1` (`NVFP4`) format (Mode-0 is an exact bijection onto all 32,768 even-parity half-integer vectors). Core weights plus group scales occupy 2.0625 bpw (`GS=128`) or 2.500 bpw (`GS=16` with deduplicated 0.500 bpw `S16_ue` scales), unpack eight weights per 16-bit code in registers through a 2.06 KB shared-memory table with online `RHT_128`, and feed Blackwell `mma.sync` (`kind::mxf8f6f4` W2A8 and `kind::mxf4` W2A4) or `tcgen05` Tensor Cores directly. `E8-KV` compresses global attention layers while leaving sliding-window layers in BF16, and the 12-bit/16-bit heterogeneous MoE kernels pack selected layers using a 16 KiB 4,096-entry lookup table.

## Verification

With CUDA 13.2, all 168 core `sm_120a` kernels compiled with zero register spills and zero stack allocation. The CPU verification suite checks 22 encoding, packing and indexing invariants using Z3 and exhaustive NumPy checks. Its scope excludes full CUDA execution, memory safety, vLLM integration and downstream model quality.

```bash
pip install -e ".[proofs,dev]"
pytest tests/test_cpu_smoke.py -v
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

q = quantize_e8_e2m1(
    W_bf16,
    group_size=16,
    apply_rht128=True,
    rht_signs=rht_signs,
    scale_dtype="ue4m3",
)
packed = subfp4.pack_e8(
    q["codes"],
    scales_f16=q["scales_f16"],
    group_size=16,
)
y = subfp4.e8_gemm_w2a8(
    x_bf16,
    packed["weight"],
    packed["scales"],
    packed["alpha_row"],
    group_size=16,
    scales_f16=packed.get("scales_f16"),
    apply_rht128=True,
    rht_signs=q["rht_signs"],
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
