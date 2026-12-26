# `subfp4` (`v0.5.5`) — SubFP4 2-Bit $E_8$ Lattice (`2.0625 bpw` core, `W2A8 mxf8f6f4`), `TriFP4` (`1.58-Bit`) & `BiFP4` (`1-Bit`) Blackwell Inference Engine & `vLLM` Plugin

> **Release:** `v0.5.5` · **Flagship Models (2-Model Launch — `290.11 GB` Disk / `290.14 GB` HF):** **`ThalientLabs/DeepSeek-V4.1-Flash-SubFP4`** (`274.38 GB`, `44` shards, `0` symlinks, MIT) & **`ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4`** (`15.73 GB` / `15.76 GB` HF, `v3` FP32-latent `E8-QAT`, Apache-2.0)  
> **Supported Hardware (Verified):** NVIDIA Blackwell Consumer (`RTX 5090`, `sm_120a`), Workstation (`RTX PRO 6000 96 GB`, `sm_120a`, `1×` & `TP=2`), & Datacenter (`NVIDIA B300`, `sm_103a`); `B200` (`sm_100a`) remains **Experimental** (unqualified)  
> **PTXAS Zero-Spill Audit (`v0.5.5`, `nvcc 13.2.86`):** **`171/171`** E8 CUDA kernels (`74` `sm_120a` = `54` existing + `20` native `W2A8 kind::mxf8f6f4`, plus `97` `sm_103a`) compiled with **`0` register spills, `0` spill loads/stores, and `0 B` stack frame**  
> **CPU Correctness & Test Suites:** **`16/16`** Z3 SMT & exhaustive NumPy reference checks `PROVED (UNSAT)` (`16/16` injected bugs caught) · **`10/10`** `pytest` CPU smoke tests passing · **Serving:** Self-contained `vllm.general_plugins` quantization plugin (`vLLM 0.35.0–0.36.0`, no external `PYTHONPATH` or `sitecustomize.py` shims), with shared local / Hugging Face Hub snapshot resolution (`--revision`), native `TP >= 2` + mixed `MXFP4`/`E8-gs16`/`MXFP8`, zero-duplication TP Engram streaming, native Blackwell `--e8-w2a8`, and 1-flag `--mtp`, `--dspark` (including `4.80 GB` 2-bit `E8` quantized DSpark draft weights), `--dflash`, `--cpu-embed`, and `--fp8-lm-head`.

`subfp4` is an Apache-2.0 Blackwell inference engine and `vLLM` quantization plugin from **[Thalient Labs](https://thalientlabs.ai)** built around 2-bit $E_8$ lattice quantization and the structured 16-bit codebook **`E8-E2M1-1KB-RM13`**: it selects **`63,073` distinct $E_8$ lattice vectors** (`32,768` Mode-0 half-integer points forming an exact bijection on half-integer coordinates + `30,305` Mode-1 integer points) whose coordinates — $\{0, \pm 0.5, \pm 1.0, \pm 1.5, \pm 2.0, \pm 3.0, \pm 4.0, \pm 6.0\}$ — are **exactly representable in NVIDIA's `OCP E2M1` (`NVFP4`) format** with no additional coordinate-rounding step at decode time.

Instead of dequantizing 2-bit lattice weights into `BF16` in HBM, `subfp4` keeps the core encoded weight + group-scale payload packed at **`2.0625 bpw`** (`16/8` codebook bits + `8/128` `UE4M3` group-scale bits; excluding per-row scales, `RHT_128` signs, padding, unquantized/`MXFP8` spines, vision encoders, Engram tables, and draft heads), unpacks `8` weights in registers directly into native `E2M1` nibbles via a `2.06 KB` zero-SFU SMEM table (`s_tbl[528]`), and feeds Blackwell `mma.sync` (`sm_120a`, both `kind::mxf4` `W2A4` and `v0.5.5` native **`kind::mxf8f6f4` `W2A8`**) and `tcgen05` (`sm_103a`) Tensor Cores directly.

![SubFP4 2-Model Flagship Launch Compression & Quality](assets/e8/chart_01_e8_blackwell_fleet_vram_and_quality.png)

---

## Hardware, CUDA & Driver Support Matrix

| GPU | Arch | Minimum CUDA Toolkit | Status | Tested Stack (`v0.5.3–v0.5.5` Live Serving) |
|---|---|---|---|---|
| **RTX PRO 6000 Blackwell (`96 GB`, `1×` & `TP=2`)** | `sm_120a` | **CUDA ≥ 12.8** | **Supported** | `vllm/vllm-openai:latest`, Python `3.14.10`, PyTorch `2.14.0+cu132`, CUDA `13.2` (`nvcc 13.2.86`), `vLLM 0.35.0–0.36.0`, Linux driver `595.91.07` (`DeepSeek-V4.1 552B v2` `TP=2` `W2A8` + quantized DSpark `262K` & `Muse v3` `1×` `262K`) |
| **RTX 5090 (`32 GB`)** | `sm_120a` | **CUDA ≥ 12.8** | **Supported** | `vllm/vllm-openai:latest`, Python `3.14.10`, PyTorch `2.14.0+cu132`, CUDA `13.2` (`nvcc 13.2.86`), `vLLM 0.35.0`, `huggingface_hub 2.6.0`, Linux driver `580.76.05` *(driver `595.45.04+` required for CUDA 13.2 PTX paths such as Meta's NVFP4 DFlash-2 assistant)* |
| **NVIDIA B300 (`288 GB` / `268.6 GiB`)** | `sm_103a` | **CUDA ≥ 12.9** *(NVIDIA added `sm_103a` in 12.9)* | **Supported** | `vllm/vllm-openai:latest`, Python `3.14.10`, PyTorch `2.14.0+cu132`, CUDA `13.2` (`nvcc 13.2.86`), `vLLM 0.35.0`, Linux driver `580.178.04`, `192 GB` host RAM for DeepSeek Engram (`--e8-w2a8` cleanly falls back to exact `W2A16` on `sm_103a`) |
| **NVIDIA B200** | `sm_100a` | CUDA ≥ 12.8 | **Experimental** | Architecture dispatch present; **not yet qualified** with cold-JIT, parity, or serving tests |
| **16 GB GPUs (`RTX 5080 / 5070 Ti`)** | `sm_120a` | CUDA ≥ 12.8 | **Unverified** | No demonstrated 16 GB serving configuration for the 2 flagship launch checkpoints (`Muse v3` `DFlash-2` loads `17.07 GiB`; enforced `13 GB` low-VRAM cap untested) |

**JIT Build Prerequisites:** `nvcc` on `PATH`, a compatible host C++ compiler (`g++ 13.3` tested), CUDA development headers/libraries (`libcuda`, `cuBLASLt`), and CUTLASS/CuTe headers containing `cute/arch/mma_sm100_umma.hpp` for datacenter (`sm_103a`) kernels. In stock `vllm/vllm-openai:latest`, `subfp4` auto-discovers CUTLASS headers natively from `flashinfer/data/cutlass/include` (or honors `CUTLASS_PATH`). Compiled `.so` binaries are cached exclusively in user-private `~/.cache/subfp4/so_cache` (`0o700`), keyed by exact SHA-256 of `(source, arch, nvcc+cuda, torch, compile_flags)`.

---

## Quickstart

### 1. Install

```bash
# Install from PyPI (v0.5.5) with serving dependencies:
pip install "subfp4[serve]"

# Or install from source inside stock `vllm/vllm-openai:latest`:
git clone https://github.com/ThalientLabs/subfp4.git
cd subfp4
pip install --no-deps --no-build-isolation -e .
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

### 3. Verify & Serve Flagship `SubFP4` Checkpoints (`v0.5.5`)

Both `subfp4 verify` and `subfp4 serve` share a unified local / Hugging Face Hub snapshot resolver (supporting `--revision <sha>` while preserving `--served-model-name`). Both flagship launch checkpoints run directly from unmodified standalone `packed_e8_v1` repositories (zero symlinks, zero external staging scripts):

```bash
# Inspect hardware, CUDA, vLLM & private .so cache
subfp4 info

# Deep-verify E8 codes, UE4M3 scales, quantized DSpark layers, expert biases & shared RHT_128 parity
subfp4 verify --deep ThalientLabs/DeepSeek-V4.1-Flash-SubFP4
subfp4 verify --deep ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4

# 1A. Enterprise Flagship: DeepSeek-V4.1-Flash-SubFP4 (44 shards, 274.38 GB)
#     Profile 1 — Memory Pareto (`--e8-w2a8`, non-MTP) on 2x RTX PRO 6000 (96 GB, TP=2, 262K ctx):
#     165.39 GB OE min VRAM / 271.17 GB unified (-1.61 GB VRAM vs UD-IQ2_XXS) | 79.98 / 88.09 GiB/GPU
#     4.99x 262K KV (1.31M tok) | 75-76 c=1 / 249.6 c=4 | True KL 0.09893 (99.64% of W2A4 tax gone!) | 13/19 TB 2.1
subfp4 serve ThalientLabs/DeepSeek-V4.1-Flash-SubFP4 \
  --tensor-parallel-size 2 --e8-w2a8 --cpu-embed --fp8-lm-head \
  --kv-cache-memory-bytes 4500000000 --disable-custom-all-reduce --language-model-only \
  --max-model-len 262144 --max-num-seqs 4 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --port 8000

# 1B. Enterprise Flagship: DeepSeek-V4.1-Flash-SubFP4 — Accelerated Serving (`--e8-w2a8 --dspark 4`, 4.80 GB quantized DSpark)
#     170.19 GB OE min VRAM / 275.96 GB unified | 82.42 / 90.92 GiB/GPU | 4.67x 262K KV (1.23M tok) | 113.24 GiB RSS
#     140.8 c=1 prose / 199.9-205.1 c=1 coding (AL=4.339) | 324.6 c=4 prose / 312.5-368.6 c=4 coding (78-92/req)
#     2.93x faster live TB 2.1 (5/5) | 12/12 tools | 2/2 NIAH
subfp4 serve ThalientLabs/DeepSeek-V4.1-Flash-SubFP4 \
  --tensor-parallel-size 2 --e8-w2a8 --dspark 4 --cpu-embed --fp8-lm-head \
  --kv-cache-memory-bytes 4500000000 --disable-custom-all-reduce --language-model-only \
  --max-model-len 262144 --max-num-seqs 4 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --port 8000

# 2A. Consumer Flagship: Muse-Glimmer-1.5-30B-SubFP4 (v3) + DFlash-2 (1x RTX 5090, spec=15)
#     376.21 tok/s coding c=1 (AL=7.068, 7/7 live API) | Text-only (--language-model-only) | 17.07 GiB (16 GB unproven)
subfp4 serve ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 \
  --dflash meta-models/Muse-Glimmer-1.5-30B-assistant --spec-tokens 15 \
  --language-model-only --attention-backend TRITON_ATTN --draft-attention-backend FLASHINFER \
  --max-model-len 8192 --gpu-memory-utilization 0.90 --port 8000

# 2B. Consumer Flagship: Muse-Glimmer-1.5-30B-SubFP4 (v3) Low-VRAM 262K Tool-Calling (verified on 1x RTX PRO 6000 96 GB)
#     8.08 GiB text GPU weights (formula-est. 13.0 GB cap untested) | 221.75 tok/s c=4 | 3/3 NIAH | 12/12 tools
subfp4 serve ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 \
  --fp8-lm-head --cpu-embed --e8-w2a16 --language-model-only --attention-backend TRITON_ATTN \
  --max-model-len 262144 --max-num-seqs 4 --gpu-memory-utilization 0.92 \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser muse --reasoning-parser muse \
  --port 8000
```

---

## Verified 2-Model Flagship Release (Configuration-Separated Ledger — `290.11 GB` Disk / `290.14 GB` HF)

Every row below identifies the **exact checkpoint version, runtime version, hardware, memory allocation, disk/host requirements, and evaluation backend**. Never combine numbers across different configurations. Cost figures use Daytona Spot GPU-only rates (`RTX 5090 @$0.936/hr`, `NVIDIA B300 @$2.502/hr`) or HF Jobs `2× PRO 6000 @$5.50/hr` (explicitly labeled) and exclude host infrastructure, idle capacity, networking, storage, and operational margin. Power averages use `50 Hz NVML` hardware counters over each benchmark window.

| Flagship Model (`packed_e8_v1`) | Disk Payload & Host Req. | Verified GPU & Allocation | KV Cache (Allocated / Aggregate Tokens) | Live `vLLM` Throughput (Matched Configurations) | Verified Quality & Key Qualifications |
|---|---|---|---|---|---|
| **Enterprise Flagship:**<br>[`ThalientLabs/DeepSeek-V4.1-Flash-SubFP4`](https://huggingface.co/ThalientLabs/DeepSeek-V4.1-Flash-SubFP4)<br>*(`552B` core + `~196.6B` Engram, `v2 + W2A8` + quantized DSpark, MIT, **zero QAT**)* | **`274.38 GB`** *(44 contiguous shards, `0` symlinks; includes `4.80 GB` 2-bit `E8` quantized DSpark & `104.45 GB` host MXFP4 Engram; **`192 GB` host RAM rec.**)* | **`2× RTX PRO 6000 (TP=2)`:**<br>• **Memory Pareto (`--e8-w2a8`, non-MTP):** **`79.98 / 88.09 GiB/GPU`** (**`165.39 GB`** OE min VRAM / `271.17 GB` unified)<br>• **Accelerated (`--e8-w2a8 --dspark 4`):** **`82.42 / 90.92 GiB/GPU`** (**`170.19 GB`** OE min VRAM / `275.96 GB` unified) · Host RSS **`113.24 GiB`** | • Non-MTP: **`4.99×` `262K`** (`1.31M` tok)<br>• `--dspark 4`: **`4.67×` `262K`** (`1.23M` tok) | **`v0.5.5` LIVE `2× PRO 6000`:**<br>• **Memory Pareto (`165.39 GB`):** `75.3–76.2` `c=1`, **`249.6` `c=4` prose** (`242.7` cod)<br>• **Accelerated (`170.19 GB`):** **`138.6–140.8` prose / `199.9–205.1` coding `c=1`** (`AL=4.339`, `2.62×`, `2.28×` less `mJ`), **`310.8–324.6` prose / `312.5–368.6` coding `c=4`** (`78.1–92.2/req`, honestly `<115/req`), **`2.93×` faster live `TB 2.1`** (`465.6s→158.7s`, `5/5`)<br>*(Separate `v1` `1× B300` ref: `149.3/175.8 GiB`, `256.5` cod, `2,516 c=128`)* | **`W2A8` True `KL(MXFP4\|\|M) = 0.09893`** (eliminating **`99.64%`** of `W2A4` activation tax; matching `W2A16` `0.09890`; `WT2 1.01352 < UD-IQ2_XXS 1.01390`; matched `v1→v2`: `W2A16 -39.66%`/`-39.44%` FP8-hd, `W2A4 -39.07%`/`-38.90%`). Live standalone: **`7/7` API**, **`12/12` tools** (`0` leaks/`0` bad JSON; `11/12` in prior `temp=1.0` run), **`2/2` (`32K/250K`) NIAH** (`3/3` head-to-head), **`13/19 (68.4%)` SSE `TB 2.1`** (`0` DeepSWE) |
| **Consumer Flagship:**<br>[`ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4`](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4)<br>*(Dense 52L + 50L ViT on disk, `v3` FP32-Latent `E8-QAT`, Apache-2.0 + Usage Policy)* | **`15.73 GB`** disk / `15.76 GB` HF *(text + `809/809` intact BF16 ViT tensors; **text-only serving verified** via `--language-model-only`)* | • `1× RTX 5090`: **`11.78 GiB`** text / **`17.07 GiB`** w/ BF16 `DFlash-2` *(`16 GB` unproven)*<br>• `1× PRO 6000`: **`8.08 GiB`** low-VRAM wts *(formula-est. `13.0 GB` cap untested)* | • `5090`: `266.7K` no-spec / `54.0K` `spec=15`<br>• `PRO 6000`: `77.88 GiB` (`19.65×` @ `262K`) | **`v0.5.4` LIVE:**<br>• `5090` `DFlash-2 spec=15`: **`376.21 tok/s` coding `c=1`** (`AL=7.068`, `639 mJ`, `7/7` PASS), `169.4` prose (`v2` matched ref: `353.4` cod / `221.0` prose / `711.6` `c=8`)<br>• `PRO 6000` `262K`: **`221.75 tok/s c=4`** (`3/3` NIAH, `12/12` tools) | **`87.52% ± 1.06%` Clean-6** (`98.05%` of `89.26%` Dense BF16; within `1.46 pp` of Meta `QAD-NVFP4`; **BF16-dequant eval**): **`MMLU-Pro 74.0% (+4.5 pp)`**, **`MATH-500 86.0% (+3.0 pp)`**, `HE+ 87.8%`, `GSM8K 97.3%`, `IFEval 80.0%`, `Tool 100%`, `0/796` loops. Local TB 2.1 **`7/19`** (`+14.9%` agg slower on 6 shared passes due to `regex-log`, `0` DeepSWE, held from OpenEvals leaderboard submission) |

### `v0.5.5` Live `2× RTX PRO 6000` (`sm_120a`) `W2A8` + Quantized DSpark Proof (`DeepSeek-V4.1 552B`)

| Configuration (`2× RTX PRO 6000 96 GB`, `TP=2`, `262,144` Ctx) | Loaded / Post-Boot VRAM/GPU | `262K` KV Slots (Host RSS) | `c=1` Prose / Coding (`AL`) | `c=4` Prose / Coding (`agg`, `/req`) | Functional & Live Agentic Gates |
|---|---|---:|---|---|---|
| **Non-MTP `W2A4`** *(head-to-head baseline)* | `81.97` / `90.88 GiB` | `4.99×` (`111.7 GiB`) | `76.5` / `76.2 tok/s` | `242.9` (`60.7`) / `240.8` (`60.2`) | True KL `0.10806` (`-38.90%` vs `v1`) |
| **Non-MTP `W2A8` (`--e8-w2a8`, Memory Pareto `165.39 GB`)** | **`79.98` / `88.09 GiB`** (`-1.99 GiB`!) | **`4.99×`** (`112.2 GiB`) | `75.3` / `76.2 tok/s` | **`249.6` (`62.4`) / `242.7` (`60.7`)** | **True KL `0.09893`** (`99.64%` of `W2A4` tax eliminated; `WT2 1.01352 < UD-IQ2_XXS 1.01390`; `13/19` TB 2.1) |
| **`W2A8` + Quantized DSpark (`--e8-w2a8 --dspark 4`, head-to-head)** | **`82.42` / `90.81 GiB`** (`-0.07 GiB` vs A!) | **`4.67×`** (`113.9 GiB`) | **`138.6` / `199.9 tok/s`** (`AL=2.61 / 4.34`, `2.62×`, `2.28×` less `mJ`) | **`310.8` (`77.7`) / `312.5` (`78.1`)** (`+28.8%` vs `W2A8`) | **`2.93×` faster `TB 2.1`** (`465.6s→158.7s`, `5/5`, `AL=2.99`), `6/7` bit-exact greedy (`7/7` API), `3/3` NIAH, `11/12` tools (`0` leaks/`0` bad JSON) |
| **`W2A8` + Quantized DSpark Standalone Repro (`0` symlinks, `44` shards, `170.19 GB` OE)** | **`82.42` / `90.92 GiB`** (`4.06 GiB` free) | **`4.67×`** (`113.24 GiB`) | **`140.8` / `205.1 tok/s`** (`AL=2.612 / 4.339`, `2,917 mJ`) | **`324.6` (`81.2`) / `368.6` (`92.2`)** (`2,005 mJ`) | **`7/7` API**, **`12/12` tools** (`0` leaks/`0` bad JSON), **`2/2` (`32K/250K`) NIAH** (`15,437` / `14,923 tok/s`) |

![SubFP4 Live Production vLLM Throughput & Cost](assets/e8/chart_02_live_vllm_throughput_and_cost.png)

---

## Kernel & Silicon Benchmarks (`256 MB` L2-Cold + `50 Hz NVML`)

Distinguishing **measured fused kernels** from **modeled bandwidth rooflines**:

### 1. Consumer & Workstation Blackwell (`sm_120a`: `RTX 5090` & `RTX PRO 6000`)

| Workload (`256 MB` L2-Cold) | `SubFP4` Measured | vs Measured Fused `BF16` (`Triton` / `cuBLAS`) | vs Measured `RegFused E8→FP16` | vs `NVFP4` (Measured `cuBLASLt` / Modeled `75%`-BW Roofline) | Energy Win (`50 Hz NVML`) |
|---|---|---|---|---|---|
| **`v0.5.5` `W2A8 kind::mxf8f6f4` Dense & MoE (`RTX PRO 6000`)** | `20/20` `0`-spill (`369.6 TFLOPS` Dense; `1.42–4.02 ms` MoE `B=128..2048`) | `1.09×–4.06×` vs `W2A16` Dense; `1.55×–8.40×` vs `W2A16` MoE `B≥128` | **`12.5×` lower activation MSE** vs `W2A4` (`min cos 0.99963`) | Within `5.4–6.7%` of `W2A4` at `B=128..512`; auto-routes `B≤32, M≤E/2` to exact `W2A16` GEMV | Reclaims `1.99 GiB/GPU` (`K_STAGE=128` unpadded `w2`) |
| **Fused MoE GateUp (`RTX 5090`, `E=288, k=8, 4096²`)** | `43.0–1,632 µs` (`1.45 TB/s` = `81%` GDDR7) | **`4.05×–6.60×`** *(measured fused Triton `BF16`)* | **`1.29×–4.96×`** *(measured 0-spill `E8→FP16`)* | `1.31×–2.33×` *(vs **modeled** `75%`-BW fused `NVFP4` roofline)* | `4.19×–8.65×` lower `mJ/tok` vs `BF16` |
| **Llama-70B Dense GateUp (`RTX 5090`, `28672×8192`, `B=1..32`)** | `53.3–81.9 µs` | **`4.00×–6.15×`** | **`2.12×–3.69×`** | `1.47×–2.31×` *(measured `cuBLASLt`; crossover `0.78×` @ `B=128`, `0.47×` @ `B=2048`)* | `4.91×–7.42×` vs `BF16`; `1.60×–2.81×` vs `NVFP4` |
| **Muse-30B Full 52L Standalone E2E (`RTX 5090`, `KV=512`)** | `126.0 → 2,303.8 tok/s` (`+FP8lm`) | *(BF16 `59.6 GB` OOMs)* | — | **`2.00×` (`B=1`) → `1.26×` (`B=32`)** *(measured `cuBLASLt NVFP4+FP8lm`)* | `1.68×` less `mJ/tok` vs `NVFP4` @ `B=1` |
| **Qwen3-4B Full 36L Standalone E2E (`RTX 5090`, `KV=512`)** | `423.9 → 5,881.3 tok/s` (`pp2048: 45,380`) | **`1.56×–2.49×`** decode · `1.84×` `pp2048` | — | **`1.81×` (`B=1`) → `1.10×` (`B=32`)** *(measured `NVFP4+FP8lm`)* | `1.50×` less `mJ/tok` vs `NVFP4` @ `B=1` (`NVFP4` `0.95×` @ `B=32`) |

### 2. Datacenter Blackwell (`NVIDIA B300 sm_103a`, `8.0 TB/s` HBM3e, `1,100 W` TDP)

| Workload (`E=288, k=8` Fused MoE L3, `256 MB` L2-Cold) | `SubFP4` Full Layer (`W` / `mJ/tok` / `tok/s/MW`) | vs Measured Fused `BF16 _grouped_mm` | vs Measured Fused `TriNest NVFP4` (`4.5 bpw`) | vs Modeled `75%`-BW `tcgen05` NVFP4 Roofline |
|---|---|---|---|---|
| **`B=1`** (`actE=8`) | `0.125 ms` · `517 W` · `61.1 mJ` · `16.4M` | **`2.40×`** / **`2.96×` less E** | `0.98×` full layer *(GateUp `0.65×`, `2.18×` less VRAM)* | `0.20×` *(decode ALU ceiling)* |
| **`B=8`** (`actE=55`) | `0.311 ms` · `556 W` · `22.4 mJ` · `44.6M` | **`2.32×`** / **`4.37×` less E** | **`1.62×`** full layer *(GateUp `2.52×`)* | `0.68×` |
| **`B=32`** (`actE=172`) | `0.674 ms` · `718 W` · `14.8 mJ` · `67.8M` | **`2.66×`** / **`4.12×` less E** | **`2.21×`** *(GateUp)* | `0.76×` |
| **`B=128`** (`actE=280`) | `1.042 ms` · `701 W` · `6.06 mJ` · `165.1M` | **`2.64×`** / **`3.84×` less E** | **`3.07×`** *(GateUp)* | `0.73×` |
| **`B=2048`** (`actE=288`) | `2.054 ms` · `740 W` · `0.79 mJ` · `1,260M` | **`1.95×`** / **`2.68×` less E** | *(use roofline)* | `0.57×` |

![SubFP4 Steelman Blackwell Silicon Roofline & Energy/MW](assets/e8/chart_03_steelman_silicon_and_energy.png)

---

## Honest Architectural Limits & Tradeoffs

1. **Where `SubFP4` Wins vs Where Native `NVFP4` Wins:**
   - On **`RTX 5090` / `RTX PRO 6000` (`sm_120a`)**, E8 LUT unpacking hides behind GDDR7 fetches (`1.45 TB/s` = `81%` GDDR7 on `5090`), stepping `DeepSeek-V4.1 552B` down from `2× H200` to `2× RTX PRO 6000` with `4.67×–4.99× 262K` KV concurrency and accelerating `Muse-30B` standalone `5090` decode `1.26×–2.00×` over matched `cuBLASLt NVFP4`.
   - On **`NVIDIA B300` (`sm_103a`)**, E8 hits an unpack ALU/LDS ceiling around `~2.0 TB/s` — beating fused `BF16` (`1.95×–2.66×` speed, `2.68×–4.37×` lower energy) while trailing a modeled `75%`-BW `tcgen05` NVFP4 roofline (`0.20×–0.76×`) when a model already fits comfortably in 4-bit. On `B300`, the primary win is **frontier MoE capacity** (`DeepSeek-V4.1 552B` single-GPU vs OOM in `MXFP4`).
2. **Concurrent Speculative Verify Roofline (`c=4` `--dspark 4`):** On `DeepSeek-V4.1` (`E=384, top_k=6`) across `2× PRO 6000`, `c=1` `--dspark 4` hits `199.9–205.1 tok/s` coding (`2.62×`) and `2.93×` faster live `TB 2.1`, while **`c=4` caps at `78.1–92.2 tok/s/req` (`312.5–368.6 agg`)** because `B=20` MoE verify reads `~4.4×` more unique experts per step from HBM (honestly below `115 tok/s/req`).
3. **Activation Precision (`W2A8` vs `W2A4` vs `W2A16`):** `v0.5.5` introduces native `sm_120a` `--e8-w2a8` (`kind::mxf8f6f4`), eliminating **`99.64%`** of `W2A4`'s True-MXFP4 KL activation tax (`0.10806 -> 0.09893`) at Tensor Core prefill speeds (`11.2–15.4K tok/s`) while reclaiming `1.99 GiB/GPU` on `DeepSeek-V4.1` `TP=2`. On `sm_103a` (`B300`), `--e8-w2a8` cleanly falls back to exact `W2A16`.
4. **Compute-Bound Long Prefill, `Muse v3` & Hardware Scope:** Native `cuBLASLt NVFP4` remains faster on dense `pp2048` prefill (`1.56×–2.07×`). `16 GB` GPU speculative configs and `B200` remain unverified. `Muse v3` is text-only verified (`--language-model-only`; ViT untested), its `13.0 GB` low-VRAM formula estimate has not been tested under an enforced `13 GB` runtime cap (verified on `96 GB` PRO 6000), and its local `19`-task `TB 2.1` subset (`7/19`, `+14.9%` aggregate slower on 6 shared passes due to `regex-log`, `0` DeepSWE) is held from OpenEvals leaderboard submission.

---

## Python & PyTorch / CUDA-Graph API (`torch.ops.subfp4`)

```python
import torch
import subfp4
from subfp4.e8_codebook import quantize_e8_e2m1
from subfp4.checkpoint import make_rht_signs_i8

# 1. Dense SubFP4 (2-bit E8 lattice, 2.0625 bpw core payload, GS=128 UE4M3 + online fused RHT_128)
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

# 2. Single-launch Fused SubFP4 MoE (`sm_120a` & `sm_103a`): `subfp4.e8_moe_gemm_w2a8(...)` / `subfp4.e8_moe_gemm(...)`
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
│   ├── vllm_plugin.py               # Self-contained vLLM plugin (TP>=2, mixed MXFP4/MXFP8, quantized DSpark, Engram pread)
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
@misc{thalient2026subfp4,
  title  = {SubFP4: 2-Bit E8 Lattice Quantization Directly Inside NVIDIA Blackwell NVFP4 Tensor Cores},
  author = {Thalient Labs},
  year   = {2026},
  url    = {https://thalientlabs.ai/research/subfp4}
}
```
