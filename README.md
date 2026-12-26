# `subfp4` (`v0.5.5`) — `E8-SubFP4` (`2.0625 bpw` core, `W2A8 mxf8f6f4` + `E8-DSpark`), `TriFP4` (`1.58-Bit`) & `BiFP4` (`1-Bit`) Blackwell Inference Engine & `vLLM` Plugin

> **Release:** `v0.5.5` · **Supported Hardware (Verified):** NVIDIA Blackwell Consumer (`RTX 5090`, `sm_120a`), Workstation (`RTX PRO 6000 96 GB`, `sm_120a`, `1×` & `TP=2`), & Datacenter (`NVIDIA B300`, `sm_103a`); `B200` (`sm_100a`) remains **Experimental** (unqualified)  
> **PTXAS Zero-Spill Audit (`v0.5.5`, `nvcc 13.2.86`):** **`171/171`** E8 CUDA kernels (`74` `sm_120a` = `54` existing + `20` native `W2A8 kind::mxf8f6f4`, plus `97` `sm_103a`) compiled with **`0` register spills, `0` spill loads/stores, and `0 B` stack frame**  
> **CPU Correctness & Test Suites:** **`16/16`** Z3 SMT & exhaustive NumPy reference checks `PROVED (UNSAT)` (`16/16` injected bugs caught) · **`10/10`** `pytest` CPU smoke tests passing · **Serving:** Self-contained `vllm.general_plugins` quantization plugin (`vLLM 0.35.0–0.36.0`, no external `PYTHONPATH` or `sitecustomize.py` shims), with shared local / Hugging Face Hub snapshot resolution (`--revision`), native `TP >= 2` + mixed `MXFP4`/`E8-gs16`/`MXFP8`, zero-duplication TP Engram streaming, native Blackwell `--e8-w2a8`, and 1-flag `--mtp`, `--dspark` (including `4.80 GB` `E8-DSpark`), `--dflash`, `--cpu-embed`, and `--fp8-lm-head`.

`subfp4` is an Apache-2.0 Blackwell inference engine and `vLLM` quantization plugin from **[Thalient Labs](https://thalientlabs.ai)** built around the structured 16-bit codebook **`E8-E2M1-1KB-RM13`**: it selects **`63,073` distinct $E_8$ lattice vectors** (`32,768` Mode-0 half-integer points forming an exact bijection on half-integer coordinates + `30,305` Mode-1 integer points) whose coordinates — $\{0, \pm 0.5, \pm 1.0, \pm 1.5, \pm 2.0, \pm 3.0, \pm 4.0, \pm 6.0\}$ — are **exactly representable in NVIDIA's `OCP E2M1` (`NVFP4`) format** with no additional coordinate-rounding step at decode time.

Instead of dequantizing 2-bit lattice weights into `BF16` in HBM, `subfp4` keeps the core encoded weight + group-scale payload packed at **`2.0625 bpw`** (`16/8` codebook bits + `8/128` `UE4M3` group-scale bits; excluding per-row scales, `RHT_128` signs, padding, unquantized/`MXFP8` spines, vision encoders, PLE/Engram tables, and draft heads), unpacks `8` weights in registers directly into native `E2M1` nibbles via a `2.06 KB` zero-SFU SMEM table (`s_tbl[528]`), and feeds Blackwell `mma.sync` (`sm_120a`, both `kind::mxf4` `W2A4` and `v0.5.5` native **`kind::mxf8f6f4` `W2A8`**) and `tcgen05` (`sm_103a`) Tensor Cores directly.

![E8-SubFP4 Blackwell Fleet Compression & Quality](assets/e8/chart_01_e8_blackwell_fleet_vram_and_quality.png)

---

## Hardware, CUDA & Driver Support Matrix

| GPU | Arch | Minimum CUDA Toolkit | Status | Tested Stack (`v0.5.3–v0.5.5` Live Serving) |
|---|---|---|---|---|
| **RTX PRO 6000 Blackwell (`96 GB`, `1×` & `TP=2`)** | `sm_120a` | **CUDA ≥ 12.8** | **Supported** | `vllm/vllm-openai:latest`, Python `3.14.10`, PyTorch `2.14.0+cu132`, CUDA `13.2` (`nvcc 13.2.86`), `vLLM 0.35.0–0.36.0`, Linux driver `595.91.07` (`DeepSeek-V4.1 552B v2` `TP=2` `W2A8` + `E8-DSpark` `262K` & `Muse v3` `1×` `262K`; single-card `GLM-5.3` remains **unverified**) |
| **RTX 5090 (`32 GB`)** | `sm_120a` | **CUDA ≥ 12.8** | **Supported** | `vllm/vllm-openai:latest`, Python `3.14.10`, PyTorch `2.14.0+cu132`, CUDA `13.2` (`nvcc 13.2.86`), `vLLM 0.35.0`, `huggingface_hub 2.6.0`, Linux driver `580.76.05` *(driver `595.45.04+` required for CUDA 13.2 PTX paths such as Meta's NVFP4 DFlash-2 assistant)* |
| **NVIDIA B300 (`288 GB` / `268.6 GiB`)** | `sm_103a` | **CUDA ≥ 12.9** *(NVIDIA added `sm_103a` in 12.9)* | **Supported** | `vllm/vllm-openai:latest`, Python `3.14.10`, PyTorch `2.14.0+cu132`, CUDA `13.2` (`nvcc 13.2.86`), `vLLM 0.35.0`, Linux driver `580.178.04`, `192 GB` host RAM for DeepSeek Engram (`--e8-w2a8` cleanly falls back to exact `W2A16` on `sm_103a`) |
| **NVIDIA B200** | `sm_100a` | CUDA ≥ 12.8 | **Experimental** | Architecture dispatch present; **not yet qualified** with cold-JIT, parity, or serving tests |
| **16 GB GPUs (`RTX 5080 / 5070 Ti`)** | `sm_120a` | CUDA ≥ 12.8 | **Unverified for fleet** | No demonstrated 16 GB serving configuration for the 5 flagship checkpoints |

**JIT Build Prerequisites:** `nvcc` on `PATH`, a compatible host C++ compiler (`g++ 13.3` tested), CUDA development headers/libraries (`libcuda`, `cuBLASLt`), and CUTLASS/CuTe headers containing `cute/arch/mma_sm100_umma.hpp` for datacenter (`sm_103a`) kernels. In stock `vllm/vllm-openai:latest`, `subfp4` auto-discovers CUTLASS headers natively from `flashinfer/data/cutlass/include` (or honors `CUTLASS_PATH`). Compiled `.so` binaries are cached exclusively in user-private `~/.cache/subfp4/so_cache` (`0o700`), keyed by exact SHA-256 of `(source, arch, nvcc+cuda, torch, compile_flags)`.

---

## Quickstart

### 1. Install from Source

```bash
git clone https://github.com/ThalientLabs/subfp4.git
cd subfp4

# Inside the tested vLLM container (`vllm/vllm-openai:latest`):
pip install --no-deps --no-build-isolation -e .

# Or install with pinned serving & proof extras:
pip install -e ".[serve,proofs]"
```

Installing `subfp4` registers the `subfp4` CLI (`subfp4 info`, `subfp4 verify`, `subfp4 serve`) and the `subfp4` plugin under `vllm.general_plugins`. `subfp4 serve` **never** enables `--trust-remote-code` automatically — pass `--trust-remote-code` explicitly (and optionally `--revision <commit-sha>`) if a model requires custom Python code. Sensitive flags (`--api-key`, `--hf-token`) are redacted in startup logs.

### 2. Run CPU Correctness & Smoke Suites (Zero GPU Required)

```bash
pip install -e ".[proofs,dev]"
pytest tests/test_cpu_smoke.py -v
# -> 10 passed

python -m subfp4.z3_proofs --no-save
# -> SUMMARY: 16/16 PROVED (UNSAT) | 16/16 Bugs Caught
```

This CPU-only suite verifies 9 BiFP4/TriFP4 theorems and 7 E8 codebook/packing/scale invariants (combining Z3 SMT proofs and exhaustive NumPy codebook verification). It verifies mathematical encoding/packing invariants and does **not** formally verify the entire CUDA runtime, vLLM integration, memory safety, or downstream model accuracy.

### 3. Verify & Serve `packed_e8_v1` Checkpoints (`v0.5.5`)

Both `subfp4 verify` and `subfp4 serve` share a unified local / Hugging Face Hub snapshot resolver (supporting `--revision <sha>` while preserving `--served-model-name`). All 5 flagship models run directly from unmodified standalone `packed_e8_v1` checkpoints (zero symlinks, zero external staging scripts):

```bash
# Inspect hardware, CUDA, vLLM & private .so cache
subfp4 info

# Deep-verify E8 codes, UE4M3 scales, E8-DSpark layers, expert biases & shared RHT_128 parity
subfp4 verify --deep ThalientLabs/DeepSeek-V4.1-Flash-552B-E8-SubFP4

# 1A. DeepSeek-V4.1-Flash-552B (v2 + E8-DSpark, 44 shards, 274.38 GB) — Memory Pareto Profile (`--e8-w2a8`, non-MTP)
#     2x RTX PRO 6000 (96 GB, TP=2, 262K ctx): 165.39 GB min VRAM / 271.17 GB unified (-1.61 GB VRAM vs UD-IQ2_XXS)
#     79.98 GiB/GPU weights | 4.99x 262K KV (1.31M tok) | 249.6 tok/s c=4 | True KL 0.09893 (99.64% of W2A4 tax gone!)
subfp4 serve ThalientLabs/DeepSeek-V4.1-Flash-552B-E8-SubFP4 \
  --tensor-parallel-size 2 --e8-w2a8 --cpu-embed --fp8-lm-head \
  --kv-cache-memory-bytes 4500000000 --disable-custom-all-reduce --language-model-only \
  --max-model-len 262144 --max-num-seqs 4 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --port 8000

# 1B. DeepSeek-V4.1-Flash-552B — Accelerated Serving Profile (`--e8-w2a8 --dspark 4`, 4.80 GB E8-DSpark)
#     2x RTX PRO 6000 (96 GB, TP=2, 262K ctx): 170.19 GB min VRAM / 275.96 GB unified | 82.42 GiB/GPU weights
#     4.67x 262K KV (1.23M tok) | 113.24 GiB host RSS | 199.9-205.1 tok/s c=1 coding | 312.5-368.6 c=4 | 2.93x TB 2.1
subfp4 serve ThalientLabs/DeepSeek-V4.1-Flash-552B-E8-SubFP4 \
  --tensor-parallel-size 2 --e8-w2a8 --dspark 4 --cpu-embed --fp8-lm-head \
  --kv-cache-memory-bytes 4500000000 --disable-custom-all-reduce --language-model-only \
  --max-model-len 262144 --max-num-seqs 4 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --port 8000

# 2. GLM-5.3-Flash-320B on 1x NVIDIA B300 ONLY (93.09-107.20 GiB VRAM; 111.58 GB payload; PRO 6000 unverified)
#    High-throughput (--mtp 1: 2,942 tok/s c=128) or interactive coding (--dflash incoai/GLM-5.3-Flash-DFlash2 --spec-tokens 7):
subfp4 serve ThalientLabs/GLM-5.3-Flash-320B-E8-SubFP4 \
  --mtp 1 --max-model-len 8192 --gpu-memory-utilization 0.90 --port 8000

# 3. openai/gpt-oss-120b (117B) LIVE on 1x dedicated, idle Linux RTX 5090 (32 GB)
#    Tight fit: 29.86 GiB weights (32,068 MiB used / 44 MiB free, 7,649 pooled KV, eager + pinned CPU embeddings):
subfp4 serve ThalientLabs/gpt-oss-120b-E8-SubFP4 --cpu-embed --port 8000

# 4. Muse-Glimmer-1.5-30B v3 + DFlash-2 (spec=15, interactive coding: 376.21 tok/s c=1, AL=7.068, 7/7 live API)
#    Text-only (--language-model-only); 17.07 GiB model+draft on 1x RTX 5090 (16 GB GPUs unproven):
subfp4 serve ThalientLabs/Muse-Glimmer-1.5-30B-E8-SubFP4 \
  --dflash meta-models/Muse-Glimmer-1.5-30B-assistant --spec-tokens 15 \
  --language-model-only --attention-backend TRITON_ATTN --draft-attention-backend FLASHINFER \
  --max-model-len 8192 --gpu-memory-utilization 0.90 --port 8000

# 5. Qwen4-35B-A3B + Native MTP-2 on 1x RTX 5090 (15.61 GiB VRAM + 40.96 GB PLE disk offload; 56.76 GB payload)
#    Note: use ChatML via /v1/completions or supply a --chat-template for /v1/chat/completions
subfp4 serve ThalientLabs/Qwen4-35B-A3B-E8-SubFP4 \
  --mtp 2 --max-model-len 8192 --gpu-memory-utilization 0.90 --port 8000
```

---

## Verified 5-Model Flagship Fleet (Configuration-Separated Ledger — `493.39 GB` Total)

Every row below identifies the **exact checkpoint version, runtime version, hardware, memory allocation, disk/host requirements, and evaluation backend**. Never combine numbers across different configurations. Cost figures use Daytona Spot GPU-only rates (`RTX 5090 @$0.936/hr`, `NVIDIA B300 @$2.502/hr`) or HF Jobs `2× PRO 6000 @$5.50/hr` (explicitly labeled) and exclude host infrastructure, idle capacity, networking, storage, and operational margin. Power averages use `50 Hz NVML` hardware counters over each benchmark window.

| Model (`packed_e8_v1`) | Disk Payload & Host / Offload Req. | Verified GPU & Allocation | KV Cache (Allocated / Aggregate Tokens) | Live `vLLM` Throughput (Matched Configurations) | Verified Quality & Key Qualifications |
|---|---|---|---|---|---|
| **`DeepSeek-V4.1-Flash-552B-E8` v2 + `E8-DSpark`** *(`552B` core + `~196.6B` Engram, MIT, **zero QAT**)* | **`274.38 GB`** *(44 contiguous shards, `0` symlinks; includes `4.80 GB` `E8-DSpark` & `104.45 GB` host MXFP4 Engram; **`192 GB` host RAM rec.**)* | **`2× RTX PRO 6000 (TP=2)`:** **`79.98 GiB/GPU`** (`--e8-w2a8`, **`165.39 GB`** OE min VRAM) · **`82.42 GiB/GPU`** (`--e8-w2a8 --dspark 4`, **`170.19 GB`** OE min VRAM) · Host RSS `113.24 GiB` | Non-MTP: **`4.99×` `262K`** (`1.31M` tok) · `--dspark 4`: **`4.67×` `262K`** (`1.23M` tok) | **`v0.5.5` LIVE `2× PRO 6000`:** Non-MTP `W2A8` `76.2` `c=1` / **`249.6` `c=4` prose** (`242.7` cod) · **`--e8-w2a8 --dspark 4`:** **`138.6–140.8` prose / `199.9–205.1` coding `c=1`** (`AL=4.339`, `2.62×`, `2.28×` less `mJ`), **`310.8–324.6` prose / `312.5–368.6` coding `c=4`** (`78.1–92.2/req`), **`2.93×` faster live `TB 2.1`** (`465.6s→158.7s`, `5/5`) · *(Historical `v1` `1× B300` ref kept separate: `149.3/175.8 GiB`, `256.5` cod, `2,516 c=128`)* | **`W2A8` True `KL(MXFP4\|\|M) = 0.09893`** (eliminating **`99.64%`** of `W2A4` activation tax; matching `W2A16` `0.09890`; `WT2 1.01352 < UD-IQ2_XXS 1.01390`; matched `v1→v2`: `W2A16 -39.66%`/`-39.44%` FP8-hd, `W2A4 -39.07%`/`-38.90%`). Live standalone: **`7/7` API**, **`12/12` tools** (`0` leaks/`0` bad JSON; `11/12` in prior `temp=1.0` run), **`2/2` (`32K/250K`) NIAH** (`3/3` in `docs/88`), `13/19 (68.4%)` SSE `TB 2.1` (`0` DeepSWE) |
| **`GLM-5.3-Flash-320B-E8`** *(320B MoE, MIT, **zero QAT**)* | **`111.58 GB`** *(`96.72 GB` backbone + `14.87 GB` BF16 MTP shard; `2.94×` vs `328.3 GB` FP8, `3.39×` no-MTP)* | **`1× NVIDIA B300` ONLY:** **`93.09 GiB`** no-spec / **`95.60 GiB`** DFlash-2 / **`107.20 GiB`** MTP *(PRO 6000 unverified)* | No-spec: `1.55M` · `--mtp 1`: `1.245M` · `DFlash-2`: `338K` | **`v0.5.0`/`v0.5.1`:** No-spec `103.6` prose `c=1` · `--mtp 1`: `135.8` prose `c=1`, `533.6` `c=8`, **`2,942.3` `c=128`** (`282.5 mJ`, `$0.236/1M`) · `--mtp 2`: `140.6` prose / `178.7` coding `c=1`, `550.7` `c=8` · `DFlash-2 (spec=7)`: `138.3` prose / **`284.6` short coding `c=1`** (`AL=5.59`), `438.0` `c=8` | Live strict `E8-A4` (`gemv=0`): `49/50` HE-50 (`98%`), `94/100` GSM8K, `135/200` MMLU-Pro (`67.5%`; matched 160-Q `71.25%` vs `75.00%` W2A16). WT2 32K: `4.69` W2A16 (`+1.67` vs TriNest `3.02`), `4.86` W2A4 (`+1.84`). Native `328 GB` FP8 downstream unmeasured. Live `DFlash-2` & `MTP-3` smoke: `7/7` each |
| **`gpt-oss-120b-E8`** *(117B MoE, Apache-2.0 + Usage Policy, **zero QAT**)* | **`34.94 GB`** *(live 5090 mode uses pinned CPU embeddings)* | **`1× RTX 5090` (dedicated idle Linux):** **`29.86 GiB`** live vLLM (`32,068 MiB` used / **`44 MiB` free**); `30.36 GiB` standalone all-GPU *(OOM @ B=32)* · **`1× B300`:** **`33.78 GiB`** *(vs `66.02` MXFP4)* | `5090` live vLLM: `7,649` pooled (`4K` max req, `16` max seqs, eager) · `B300`: `2.83M` tok | **`v0.5.1`/`v0.5.2`:** `5090` live vLLM CPU-embed `20.4` `c=1` / `281.5` `c=16` (`$0.924/1M`); standalone CPU-embed `682.0` `B=32`; standalone all-GPU `22.3` `B=1` / `176.8` `B=8` · `B300` TC-A4: `172.6` `c=1` / `5,837.5` `c=128` (`107.1 mJ`, `$0.119/1M`) *(vs native MXFP4 `8,984.9` `c=128`, `$0.077/1M`; E8 saves `32.2 GiB` VRAM & `-17.4%` prefill mJ)* | **`77.81%` Core-4 `W2A16`** / **`76.22%` `TC-A4`** vs `85.70%` native MXFP4 (`-7.89 pp` / `-9.48 pp`): `88.41%` HE+164 `W2A16` (`83.54%` TC-A4 vs `87.80%` MXFP4), `87.33%` GSM8K, `71.0%` MATH-100, `64.5%` MMLU-Pro. Live 5090: `20/20` HE+20, `32/32` Tool. Harness WT2 (`251–260` vs `127` native) unresolved |
| **`Muse-Glimmer-1.5-30B-E8` v3** *(Dense 52L + 50L ViT, Apache-2.0 + Usage Policy, FP32-Latent QAT)* | **`15.73 GB`** *(text + `809` preserved ViT tensors; **text-only serving verified** via `--language-model-only`)* | `1× RTX 5090`: **`11.78 GiB`** text / **`17.07 GiB`** w/ BF16 DFlash-2 · `1× PRO 6000`: **`8.08 GiB`** low-VRAM wts *(est. `13.0 GB` cap untested)* | `5090`: `266.7K` no-spec / `54.0K` `spec=15` · `PRO 6000`: `77.88 GiB` (`19.65×` @ `262K`) | **`v0.5.4` LIVE:** `5090` `DFlash-2 spec=15`: **`376.21 tok/s` coding `c=1`** (`AL=7.068`, `639 mJ`, `7/7` PASS), `169.4` prose (`v2` matched ref: `353.4` cod / `221.0` prose / `711.6` `c=8`) · `PRO 6000` `262K`: **`221.75 tok/s c=4`** (`3/3` NIAH, `12/12` tools) | **`87.52% ± 1.06%` Clean-6** (`98.05%` of `89.26%` Dense, within `1.46 pp` of Meta `QAD-NVFP4`, **BF16-dequant eval**): `MMLU-Pro 74.0% (+4.5 pp)`, `MATH-500 86.0% (+3.0 pp)`, `HE+ 87.8%`, `GSM8K 97.3%`, `IFEval 80.0%`, `Tool 100%`, `0/796` loops. TB 2.1 `7/19` (`+14.9%` agg slower on `regex-log`, `0` DeepSWE, no OE Index) |
| **`Qwen4-35B-A3B-E8`** *(MoE 40L, Apache-2.0, `24.3m` QAT)* | **`56.76 GB`** *(includes **`40.96 GB` PLE table offloaded to disk** + `1.72 GB` MTP shard)* | `1× RTX 5090`: **`13.98 GiB`** no-spec / **`15.61 GiB`** (`+1.40` gr) w/ `--mtp 2` | No-spec: `220.4K` tok · `--mtp 2`: `109.9K` tok (`10.9 GiB`) | **`v0.5.0`/`v0.5.1`:** No-spec `138.1` agg (`164.4` p50) `c=1`, `2,586.9` `c=64` (`76.7 mJ`, `$0.101/1M`) · `--mtp 2`: `199.4` prose `c=1` (`AL=2.25`), `256.5` short coding `c=1` (`AL=2.73`), `648.5` `c=8` | **`86.15% ± 1.11 pp` Core-6** (`85.47%` Dense) / `89.61% ± 0.83 pp` All-8 (`89.11%` Dense) — **BF16-dequant eval** (statistical tie vs Dense). Live 5090: `W2A16` WT2 `7.0533` (`95.42%` top-1), `W2A4` `7.1179` (`91.65%` top-1). Live `MTP-3`: `7/7`. Use ChatML `/v1/completions` |

### `v0.5.5` Live `2× RTX PRO 6000` (`sm_120a`) `W2A8` + Standalone `E8-DSpark` Proof (`DeepSeek-V4.1 552B`)

| Configuration (`2× RTX PRO 6000 96 GB`, `TP=2`, `262,144` Ctx) | Loaded / Post-Boot VRAM/GPU | `262K` KV Slots (Host RSS) | `c=1` Prose / Coding (`AL`) | `c=4` Prose / Coding (`agg`, `/req`) | Functional & Live Agentic Gates |
|---|---|---:|---|---|---|
| **Non-MTP `W2A4`** *(head-to-head baseline)* | `81.97` / `90.88 GiB` | `4.99×` (`111.7 GiB`) | `76.5` / `76.2 tok/s` | `242.9` (`60.7`) / `240.8` (`60.2`) | True KL `0.10806` (`-38.90%` vs `v1`) |
| **Non-MTP `W2A8` (`--e8-w2a8`, Memory Pareto `165.39 GB`)** | **`79.98` / `88.09 GiB`** (`-1.99 GiB`!) | **`4.99×`** (`112.2 GiB`) | `75.3` / `76.2 tok/s` | **`249.6` (`62.4`) / `242.7` (`60.7`)** | **True KL `0.09893`** (`99.64%` of `W2A4` tax eliminated; `WT2 1.01352 < UD-IQ2_XXS 1.01390`) |
| **`W2A8 + E8-DSpark` (`--e8-w2a8 --dspark 4`, head-to-head `docs/88`)** | **`82.42` / `90.81 GiB`** (`-0.07 GiB` vs A!) | **`4.67×`** (`113.9 GiB`) | **`138.6` / `199.9 tok/s`** (`AL=2.61 / 4.34`, `2.62×`, `2.28×` less `mJ`) | **`310.8` (`77.7`) / `312.5` (`78.1`)** (`+28.8%` vs `W2A8`) | **`2.93×` faster `TB 2.1`** (`465.6s→158.7s`, `5/5`, `AL=2.99`), `6/7` bit-exact greedy (`7/7` API), `3/3` NIAH, `11/12` tools (`0` leaks/`0` bad JSON) |
| **`W2A8 + E8-DSpark` Standalone Repro (`0` symlinks, `44` shards, `170.19 GB` OE)** | **`82.42` / `90.92 GiB`** (`4.06 GiB` free) | **`4.67×`** (`113.24 GiB`) | **`140.8` / `205.1 tok/s`** (`AL=2.612 / 4.339`, `2,917 mJ`) | **`324.6` (`81.2`) / `368.6` (`92.2`)** (`2,005 mJ`) | **`7/7` API**, **`12/12` tools** (`0` leaks/`0` bad JSON), **`2/2` (`32K/250K`) NIAH** (`15,437` / `14,923 tok/s`) |

![Live Production vLLM Throughput & Cost](assets/e8/chart_02_live_vllm_throughput_and_cost.png)

---

## Kernel & Silicon Benchmarks (`256 MB` L2-Cold + `50 Hz NVML`)

Distinguishing **measured fused kernels** from **modeled bandwidth rooflines**:

### 1. Consumer & Workstation Blackwell (`sm_120a`: `RTX 5090` & `RTX PRO 6000`)

| Workload (`256 MB` L2-Cold) | `E8-SubFP4` Measured | vs Measured Fused `BF16` (`Triton` / `cuBLAS`) | vs Measured `RegFused E8→FP16` | vs `NVFP4` (Measured `cuBLASLt` / Modeled `75%`-BW Roofline) | Energy Win (`50 Hz NVML`) |
|---|---|---|---|---|---|
| **`v0.5.5` `W2A8 kind::mxf8f6f4` Dense & MoE (`RTX PRO 6000`)** | `20/20` `0`-spill (`369.6 TFLOPS` Dense; `1.42–4.02 ms` MoE `B=128..2048`) | `1.09×–4.06×` vs `W2A16` Dense; `1.55×–8.40×` vs `W2A16` MoE `B≥128` | **`12.5×` lower activation MSE** vs `W2A4` (`min cos 0.99963`) | Within `5.4–6.7%` of `W2A4` at `B=128..512`; auto-routes `B≤32, M≤E/2` to exact `W2A16` GEMV | Reclaims `1.99 GiB/GPU` (`K_STAGE=128` unpadded `w2`) |
| **GLM-5.3 MoE GateUp (`RTX 5090`, `E=288, k=8, 4096²`)** | `43.0–1,632 µs` (`1.45 TB/s` = `81%` GDDR7) | **`4.05×–6.60×`** *(measured fused Triton `BF16`)* | **`1.29×–4.96×`** *(measured 0-spill `E8→FP16`)* | `1.31×–2.33×` *(vs **modeled** `75%`-BW fused `NVFP4` roofline)* | `4.19×–8.65×` lower `mJ/tok` vs `BF16` |
| **Llama-70B Dense GateUp (`RTX 5090`, `28672×8192`, `B=1..32`)** | `53.3–81.9 µs` | **`4.00×–6.15×`** | **`2.12×–3.69×`** | `1.47×–2.31×` *(measured `cuBLASLt`; crossover `0.78×` @ `B=128`, `0.47×` @ `B=2048`)* | `4.91×–7.42×` vs `BF16`; `1.60×–2.81×` vs `NVFP4` |
| **Muse-30B Full 52L Standalone E2E (`RTX 5090`, `KV=512`)** | `126.0 → 2,303.8 tok/s` (`+FP8lm`) | *(BF16 `59.6 GB` OOMs)* | — | **`2.00×` (`B=1`) → `1.26×` (`B=32`)** *(measured `cuBLASLt NVFP4+FP8lm`)* | `1.68×` less `mJ/tok` vs `NVFP4` @ `B=1` |
| **Qwen3-4B Full 36L Standalone E2E (`RTX 5090`, `KV=512`)** | `423.9 → 5,881.3 tok/s` (`pp2048: 45,380`) | **`1.56×–2.49×`** decode · `1.84×` `pp2048` | — | **`1.81×` (`B=1`) → `1.10×` (`B=32`)** *(measured `NVFP4+FP8lm`)* | `1.50×` less `mJ/tok` vs `NVFP4` @ `B=1` (`NVFP4` `0.95×` @ `B=32`) |

### 2. Datacenter Blackwell (`NVIDIA B300 sm_103a`, `8.0 TB/s` HBM3e, `1,100 W` TDP)

| Workload (`GLM-5.3` MoE `E=288, k=8`, `256 MB` L2-Cold) | `E8-SubFP4` Full Layer (`W` / `mJ/tok` / `tok/s/MW`) | vs Measured Fused `BF16 _grouped_mm` | vs Measured Fused `TriNest NVFP4` (`4.5 bpw`) | vs Modeled `75%`-BW `tcgen05` NVFP4 Roofline |
|---|---|---|---|---|
| **`B=1`** (`actE=8`) | `0.125 ms` · `517 W` · `61.1 mJ` · `16.4M` | **`2.40×`** / **`2.96×` less E** | `0.98×` full layer *(GateUp `0.65×`, `2.18×` less VRAM)* | `0.20×` *(decode ALU ceiling)* |
| **`B=8`** (`actE=55`) | `0.311 ms` · `556 W` · `22.4 mJ` · `44.6M` | **`2.32×`** / **`4.37×` less E** | **`1.62×`** full layer *(GateUp `2.52×`)* | `0.68×` |
| **`B=32`** (`actE=172`) | `0.674 ms` · `718 W` · `14.8 mJ` · `67.8M` | **`2.66×`** / **`4.12×` less E** | **`2.21×`** *(GateUp)* | `0.76×` |
| **`B=128`** (`actE=280`) | `1.042 ms` · `701 W` · `6.06 mJ` · `165.1M` | **`2.64×`** / **`3.84×` less E** | **`3.07×`** *(GateUp)* | `0.73×` |
| **`B=2048`** (`actE=288`) | `2.054 ms` · `740 W` · `0.79 mJ` · `1,260M` | **`1.95×`** / **`2.68×` less E** | *(use roofline)* | `0.57×` |

![Steelman Blackwell Silicon Roofline & Energy/MW](assets/e8/chart_03_steelman_silicon_and_energy.png)

---

## Honest Architectural Limits & Tradeoffs

1. **Where `E8-SubFP4` Wins vs Where Native `NVFP4` / `llama.cpp` Wins:**
   - On **`RTX 5090` / `RTX PRO 6000` (`sm_120a`)**, E8 LUT unpacking hides behind GDDR7 fetches (`1.45 TB/s` = `81%` GDDR7 on `5090`), fitting `30B–552B` models onto fewer, cheaper GPUs (`2× PRO 6000` vs `2× H200`). For single-stream local decode of smaller quants, tuned `llama.cpp` CPU/GPU offload can be faster (e.g., `gpt-oss-120b` `~30 tok/s` in `llama.cpp` vs `20.4 tok/s` GPU-resident vLLM `c=1`; `subfp4` wins on GPU-resident concurrent batching).
   - On **`NVIDIA B300` (`sm_103a`)**, E8 hits an unpack ALU/LDS ceiling around `~2.0 TB/s` — beating fused `BF16` (`1.95×–2.66×`) while trailing native `NVFP4` when a model already fits comfortably in `NVFP4` (e.g., `gpt-oss-120b` `c=128`: native MXFP4 `8,985 tok/s` / `$0.077/1M` vs E8 TC-A4 `5,837 tok/s` / `$0.119/1M`).
2. **Concurrent Speculative Verify Roofline (`c=4` `--dspark 4`):** On `DeepSeek-V4.1` (`E=384, top_k=6`) across `2× PRO 6000`, `c=1` `--dspark 4` hits `199.9–205.1 tok/s` coding (`2.62×`) and `2.93×` faster live `TB 2.1`, while **`c=4` caps at `78.1–92.2 tok/s/req` (`312.5–368.6 agg`)** because `B=20` MoE verify reads `~4.4×` more unique experts per step from HBM (honestly below `115 tok/s/req`).
3. **Activation Precision (`W2A8` vs `W2A4` vs `W2A16`):** `v0.5.5` introduces native `sm_120a` `--e8-w2a8` (`kind::mxf8f6f4`), eliminating **`99.64%`** of `W2A4`'s True-MXFP4 KL activation tax (`0.10806 -> 0.09893`) at Tensor Core prefill speeds (`11.2–15.4K tok/s`) while reclaiming `1.99 GiB/GPU` on `DeepSeek-V4.1` `TP=2`. On `sm_103a` (`B300`), `--e8-w2a8` cleanly falls back to exact `W2A16`.
4. **Compute-Bound Long Prefill & Hardware Scope:** Native `cuBLASLt NVFP4` remains faster on dense `pp2048` prefill (`1.56×–2.07×`). `GLM-5.3` on `1× 96 GB PRO 6000`, `16 GB` GPU speculative configs, and `B200` remain unverified. `Muse v3` is text-only verified (`--language-model-only`; ViT untested) and its `13.0 GB` low-VRAM formula estimate has not been tested under an enforced `13 GB` runtime cap.

---

## Python & PyTorch / CUDA-Graph API (`torch.ops.subfp4`)

```python
import torch
import subfp4
from subfp4.e8_codebook import quantize_e8_e2m1
from subfp4.checkpoint import make_rht_signs_i8

# 1. Dense E8-SubFP4 (2.0625 bpw core payload, GS=128 UE4M3 + online fused RHT_128)
N, K, B = 4096, 4096, 32
W_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.02
x_bf16 = torch.randn(B, K, dtype=torch.bfloat16, device="cuda")
rht_signs = make_rht_signs_i8(K, seed=42).cuda()

q = quantize_e8_e2m1(
    W_bf16,
    group_size=128,
    apply_rht128=True,
    rht_signs=rht_signs,
    scale_dtype="ue4m3",
)
packed = subfp4.pack_e8(
    q["codes"],
    scales_f16=q["scales_f16"],
    group_size=128,
)
# CUDA-Graph safe auto-dispatch: e8_gemm (W2A4 TC) or e8_gemm_w2a8 (v0.5.5 sm_120a kind::mxf8f6f4!)
y = subfp4.e8_gemm_w2a8(
    x_bf16,
    packed["weight"],
    packed["scales"],
    packed["alpha_row"],
    group_size=128,
    scales_f16=packed.get("scales_f16"),
    apply_rht128=True,
    rht_signs=q["rht_signs"],
)

# 2. Single-launch Fused E8-SubFP4 MoE (`sm_120a` & `sm_103a`): `subfp4.e8_moe_gemm_w2a8(...)` / `subfp4.e8_moe_gemm(...)`
# 3. 1-Bit BiFP4 & 1.58-Bit TriFP4 remain supported: `subfp4.bifp4_gemm(...)`
```

---

## Repository Layout

```text
subfp4/
├── LICENSE                          # Apache-2.0 License (Thalient Labs)
├── pyproject.toml                   # pip package (v0.5.5) + [serve] / [proofs] extras + CLI + vLLM plugin
├── CHANGELOG.md                     # Release history through v0.5.5
├── assets/e8/                       # Launch charts referenced by this README
├── tests/
│   └── test_cpu_smoke.py            # 10/10 CPU unit & schema smoke tests
├── subfp4/
│   ├── __init__.py                  # Unified E8 (W2A8/W2A4/W2A16), BiFP4 & TriFP4 exports (v0.5.5)
│   ├── cli.py                       # `subfp4 serve [--e8-w2a8 | --dspark | --mtp | --dflash | --cpu-embed | --fp8-lm-head]`, `verify`, `info`
│   ├── checkpoint.py                # Shared local/HF-ID resolver, `packed_e8_v1` + `e8_dspark` verifier
│   ├── e8_codebook.py               # Canonical `E8-E2M1-1KB-RM13` codebook (63,073 vectors) + RHT_128 reference
│   ├── ops_e8.py                    # Dual-arch sm_120a / sm_103a runtime + W2A8 dispatch + private 0o700 .so cache
│   ├── vllm_plugin.py               # Self-contained vLLM plugin (TP>=2, mixed MXFP4/MXFP8, E8-DSpark, Engram pread)
│   ├── z3_proofs.py                 # 16/16 CPU correctness suite (Z3 SMT + exhaustive NumPy checks)
│   └── csrc/
│       ├── e8_lut_const.cuh         # Canonical 2.06 KB `s_tbl[528]` & 1.0 KB E8 LUT constants
│       ├── subfp4_e8_w2a8.cu        # 20 zero-spill sm_120a W2A8 (`kind::mxf8f6f4`) Dense + MoE kernels (NEW v0.5.5)
│       ├── subfp4_e8_dense.cu       # 66 zero-spill E8 Dense kernels (29 sm_120a + 37 sm_103a)
│       ├── subfp4_e8_moe.cu         # 85 zero-spill E8 MoE kernels (25 sm_120a + 60 sm_103a)
│       ├── subfp4_sm120.cu          # BiFP4 & TriFP4 sm_120a kernels
│       ├── subfp4_sm103.cu          # BiFP4 & TriFP4 sm_103a tcgen05 kernels
│       └── subfp4_e2e_ops.cu        # Fused QK-Norm/RoPE, Split-KV GQA, FP8/Q4 lm_head
└── results/
    └── z3_subfp4_proofs.json        # Formal proof & reference check certificate
```

---

## Citation

```bibtex
@misc{thalient2026e8subfp4,
  title  = {E8-SubFP4: 2-Bit Gosset Lattice Quantization Directly Inside NVIDIA Blackwell NVFP4 Tensor Cores},
  author = {Thalient Labs},
  year   = {2026},
  url    = {https://thalientlabs.ai/research/e8-subfp4}
}
```
