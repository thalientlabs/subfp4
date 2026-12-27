# `subfp4` (`v0.6.0`) — SubFP4 2-Bit $E_8$ Lattice (`W2A8 mxf8f6f4`, `E8-KV`, `12b/16b` Het MoE), `TriFP4` (`1.58-Bit`) & `BiFP4` (`1-Bit`) Blackwell Inference Engine & `vLLM` Plugin

> **Release:** `v0.6.0` · **Flagship Models (2-Model Launch — `291.51 GB` Disk / `291.54 GB` HF):** **`ThalientLabs/DeepSeek-V4.1-Flash-SubFP4`** (`274.38 GB`, `44` shards, `0` symlinks, MIT, zero QAT — `2× 96 GB` flagship + live `1× 96 GB` `552B` preview) & **`ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4`** (`17.13 GB` disk / `17.16 GB` HF, `v4-GS16` `2.500 bpw` + `E8-KV`, **live `< 12 GiB` @ `262,144` context**, Apache-2.0)  
> **Supported Hardware (Verified):** NVIDIA Blackwell Consumer (`RTX 5090`, `sm_120a`), Workstation (`RTX PRO 6000 96 GB`, `sm_120a`, `1×` & `TP=2`), & Datacenter (`NVIDIA B300`, `sm_103a`); `B200` (`sm_100a`) remains **Experimental** (unqualified)  
> **PTXAS Zero-Spill Audit (`v0.6.0`, `nvcc 13.2.86`):** **`168/168`** core `sm_120a` CUDA kernels (**`131/131`** E8+v0.6.0: `29` Dense + `25` MoE + `20` `W2A8 kind::mxf8f6f4` + **`11` `E8-KV`** + **`46` `12b/16b` Het MoE**, plus `37` core Stream-K/E2E ops; alongside `97` `sm_103a` E8 kernels) compiled with **`0` register spills, `0` spill loads/stores, and `0 B` stack frame**  
> **CPU Correctness & Test Suites:** **`22/22`** Z3 SMT & exhaustive NumPy reference checks `PROVED (UNSAT)` (`22/22` injected bugs caught) · **`11/11`** `pytest` CPU smoke tests passing on Linux CI (`10` passed + `1` POSIX-only `os.pread` skip on Windows; Python `3.11` & `3.12`) · **Serving:** Self-contained `vllm.general_plugins` quantization plugin (`vLLM 0.35.0–0.36.0`, no external `PYTHONPATH` or `sitecustomize.py` shims) featuring 1-flag **`--e8-kv {e8_k4v2,e8_k2v2_qjl}`**, **`0.500 bpw` `S16_ue` scale dedup** + lazy dense scratch (`-1.92 GiB` on `Muse v4-GS16`), right-sized MoE/DSpark scratch (`-1.12 GiB` on `E8-DSpark`), **`12b/16b` heterogeneous MoE & Dense** + `NVMePreadLRUEngramTable`, shared local / HF Hub snapshot resolution (`--revision`), native `TP >= 2` + mixed `MXFP4`/`E8-gs16`/`MXFP8`, zero-duplication TP Engram streaming, native Blackwell `--e8-w2a8`, and 1-flag `--mtp`, `--dspark` (including `4.80 GB` 2-bit `E8` quantized DSpark draft weights), `--dflash`, `--cpu-embed`, and `--fp8-lm-head`.

`subfp4` is an Apache-2.0 Blackwell inference engine and `vLLM` quantization plugin from **[Thalient Labs](https://thalientlabs.ai)** built around 2-bit $E_8$ lattice quantization and the structured 16-bit codebook **`E8-E2M1-1KB-RM13`**: it selects **`63,073` distinct $E_8$ lattice vectors** (`32,768` Mode-0 half-integer points forming an exact bijection on even-parity half-integer coordinates + `30,305` Mode-1 integer points) whose coordinates — $\{0, \pm 0.5, \pm 1.0, \pm 1.5, \pm 2.0, \pm 3.0, \pm 4.0, \pm 6.0\}$ — are **exactly representable in NVIDIA's `OCP E2M1` (`NVFP4`) format** with no additional coordinate-rounding step at decode time.

Instead of dequantizing 2-bit lattice weights into `BF16` in HBM, `subfp4` keeps the core encoded weight + group-scale payload packed at **`2.0625 bpw`** (`GS=128`) or **`2.500 bpw`** (`GS=16` with `v0.6.0` deduplicated `0.500 bpw` `S16_ue` scales; excluding per-row scales, `RHT_128` signs, padding, unquantized/`MXFP8` spines, vision encoders, Engram tables, and draft heads), unpacks `8` weights in registers directly into native `E2M1` nibbles via a `2.06 KB` zero-SFU SMEM table (`s_tbl[528]`), and feeds Blackwell `mma.sync` (`sm_120a`, both `kind::mxf4` `W2A4` and native **`kind::mxf8f6f4` `W2A8`**) and `tcgen05` (`sm_103a`) Tensor Cores directly — paired with **`v0.6.0` zero-spill `E8-KV` (`e8_k4v2` `106 B/h/t` & `e8_k2v2_qjl` `84 B/h/t`)** and **`12b/16b` heterogeneous MoE/Dense** (`1.5625 bpw` / `2.0625 bpw`).

![SubFP4 2-Model Flagship Launch Compression & Quality](assets/e8/chart_01_e8_blackwell_fleet_vram_and_quality.png)

---

## What's New in `v0.6.0`

- **Zero-Spill 2-Bit `E8-KV` Cache & Split-K GQA FlashDecoding (`subfp4_e8_kv_sm120.cu`, `--e8-kv {e8_k4v2,e8_k2v2_qjl}`):** `11/11` `sm_120a` CUDA kernels at `0` spills / `0 B` stack, auto-configuring `VLLM_KV_CACHE_LAYOUT=HND`, `--block-size 128`, `--attention-backend TRITON_ATTN`, and `--kv-cache-dtype-skip-layers sliding_window` (with `512`-slot non-aliasing running-mean tracking and recycled-block tag invalidation). Shrinks `Muse-Glimmer-1.5-30B` `262K` global KV to `106 B/head/tok` (`e8_k4v2`) or `84 B/head/tok` (`e8_k2v2_qjl`).
- **`0.500 bpw` `S16_ue` Deduplication + Lazy Dense & Right-Sized DSpark Scratch:** Halves `sm_120a` `GS=16` scale-tensor VRAM (`(N//64, num_g, 4, 16, 2)` = exact `0.500 bpw`) and allocates dense/MoE scratch lazily for the active precision mode — reclaiming **`-1.92 GiB`** on `Muse v4-GS16` (`8.91 GiB` loaded GPU text weights, certifying live **`< 12 GiB`** `262K` serving under an enforced `11.45 GiB` cap!) and **`-1.12 GiB`** on `E8-DSpark` (`1× 96 GB` `552B` preview fits at `88.96 GiB` with `3.02×` `262K` KV!).
- **Zero-Spill `12b/16b` Heterogeneous MoE & Dense Engine + NVMe Engram LRU (`subfp4_e8_het12b_sm120.cu`, `nvme_engram_lru.py`):** `46/46` zero-spill `sm_120a` kernels (`16.0 KiB` `4,096`-entry `12b` SMEM LUT, coalesced `3 × uint32` planar layout, zero-host-sync 4-bucket MoE dispatch + `W2A8` Stream-K) plus multi-threaded `os.pread` LRU Engram streaming — enabling our live `1× 96 GB` single-GPU `552B` DeepSeek-V4.1 preview (`92.06 GB` OE VRAM, Macro NLL `0.640` beating `124.2 GB UD-IQ1_S` `0.690`, `132.5 c=1` / `323.7 c=4` at `-45.4%` energy vs `2×` GPUs, `7/10` `TB 2.1`).
- **Expanded Verification (`168/168` Core Zero-Spill, `22/22` Z3 SMT UNSAT, `11/11` CPU Smoke):** Added `E8KV_T1..T3` and `E8_HET_T1..T3` Z3 SMT theorems (`22/22` PROVED UNSAT, `22/22` injected bugs caught) and full `v0.6.0` CPU smoke coverage (`test_v060_e8_kv_het12b_cli_and_s16_dedup`).

---

## Hardware, CUDA & Driver Support Matrix

| GPU | Arch | Minimum CUDA Toolkit | Status | Tested Stack (`v0.5.3–v0.6.0` Live Serving) |
|---|---|---|---|---|
| **RTX PRO 6000 Blackwell (`96 GB`, `1×` & `TP=2`)** | `sm_120a` | **CUDA ≥ 12.8** | **Supported** | `vllm/vllm-openai:latest`, Python `3.14.10`, PyTorch `2.14.0+cu132`, CUDA `13.2` (`nvcc 13.2.86`), `vLLM 0.35.0–0.36.0`, Linux drivers `580.196.11` & `595.91.07` (`Muse v4-GS16` `< 12 GiB` `262K` live cap, `DeepSeek-V4.1 552B` `TP=2` `W2A8` + quantized DSpark `262K`, & `1× 96 GB` `552B` preview) |
| **RTX 5090 (`32 GB`)** | `sm_120a` | **CUDA ≥ 12.8** | **Supported** | `vllm/vllm-openai:latest`, Python `3.14.10`, PyTorch `2.14.0+cu132`, CUDA `13.2` (`nvcc 13.2.86`), `vLLM 0.35.0`, `huggingface_hub 2.6.0`, Linux driver `580.76.05` *(driver `595.45.04+` required for CUDA 13.2 PTX paths such as Meta's NVFP4 DFlash-2 assistant)* |
| **NVIDIA B300 (`288 GB` / `268.6 GiB`)** | `sm_103a` | **CUDA ≥ 12.9** *(NVIDIA added `sm_103a` in 12.9)* | **Supported** | `vllm/vllm-openai:latest`, Python `3.14.10`, PyTorch `2.14.0+cu132`, CUDA `13.2` (`nvcc 13.2.86`), `vLLM 0.35.0`, Linux driver `580.178.04`, `192 GB` host RAM for DeepSeek Engram (`--e8-w2a8` cleanly falls back to exact `W2A16` on `sm_103a`) |
| **NVIDIA B200** | `sm_100a` | CUDA ≥ 12.8 | **Experimental** | Architecture dispatch present; **not yet qualified** with cold-JIT, parity, or serving tests |
| **12–16 GB Consumer GPUs (`RTX 5070 / 5080`)** | `sm_120a` | CUDA ≥ 12.8 | **Cap-Verified (`E8-KV`) / Speculative Unproven** | `Muse v4-GS16 + E8-KV` is live-verified under an enforced `11.45 GiB` cap (`8.91 GiB` wts, `10.92/11.79 GiB` @ `250K`) on RTX PRO 6000; standalone `16 GB` `DFlash-2` speculative serving (`17.07 GiB` on `v3`) remains unproven |

**JIT Build Prerequisites:** `nvcc` on `PATH`, a compatible host C++ compiler (`g++ 13.3` tested), CUDA development headers/libraries (`libcuda`, `cuBLASLt`), and CUTLASS/CuTe headers containing `cute/arch/mma_sm100_umma.hpp` for datacenter (`sm_103a`) kernels. In stock `vllm/vllm-openai:latest`, `subfp4` auto-discovers CUTLASS headers natively from `flashinfer/data/cutlass/include` (or honors `CUTLASS_PATH`). Compiled `.so` binaries are cached exclusively in user-private `~/.cache/subfp4/so_cache` (`0o700`), keyed by exact SHA-256 of `(source, arch, nvcc+cuda, torch, compile_flags)`.

---

## Quickstart

### 1. Install

```bash
# Install from PyPI (v0.6.0) with serving dependencies:
pip install "subfp4[serve]>=0.6.0"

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
# -> 11 passed (Linux; 10 passed + 1 POSIX-only os.pread skip on Windows)

python -m subfp4.z3_proofs --no-save
# -> SUMMARY: 22/22 PROVED (UNSAT) | 22/22 Bugs Caught
```

This CPU-only suite verifies 9 BiFP4/TriFP4 theorems, 7 E8 codebook/packing/scale invariants, 3 `E8-KV` paged wire/Split-K/rotation theorems, and 3 `12b/16b` heterogeneous MoE theorems (combining Z3 SMT proofs and exhaustive NumPy codebook verification). It verifies mathematical encoding/packing/indexing invariants and does **not** formally verify the entire CUDA runtime, vLLM integration, memory safety, or downstream model accuracy.

### 3. Verify & Serve Flagship `SubFP4` Checkpoints (`v0.6.0`)

Both `subfp4 verify` and `subfp4 serve` share a unified local / Hugging Face Hub snapshot resolver (supporting `--revision <sha>` while preserving `--served-model-name`). Both flagship launch checkpoints run directly from unmodified standalone `packed_e8_v1` repositories (zero symlinks, zero external staging scripts):

```bash
# Inspect hardware, CUDA, vLLM & private .so cache
subfp4 info

# Deep-verify E8 codes, UE4M3 scales, quantized DSpark layers, expert biases & shared RHT_128 parity
subfp4 verify --deep ThalientLabs/DeepSeek-V4.1-Flash-SubFP4
subfp4 verify --deep ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4

# 1A. Enterprise Flagship: DeepSeek-V4.1-Flash-SubFP4 (44 shards, 274.38 GB)
#     Profile 1 — Memory Pareto (`--e8-w2a8`, non-MTP) on 2x RTX PRO 6000 (96 GB, TP=2, 262K ctx):
#     165.39 GB OE min VRAM* / 271.17 GB unified (-1.61 GB VRAM vs UD-IQ2_XXS) | 79.98 / 88.09 GiB/GPU
#     4.99x 262K KV (1.31M tok) | 75-76 c=1 / 249.6 c=4 | True KL 0.09893 (99.64% of W2A4 tax gone!) | 13/19 TB 2.1
subfp4 serve ThalientLabs/DeepSeek-V4.1-Flash-SubFP4 \
  --tensor-parallel-size 2 --e8-w2a8 --cpu-embed --fp8-lm-head \
  --kv-cache-memory-bytes 4500000000 --disable-custom-all-reduce --language-model-only \
  --max-model-len 262144 --max-num-seqs 4 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --port 8000

# 1B. Enterprise Flagship: DeepSeek-V4.1-Flash-SubFP4 — Accelerated Serving (`--e8-w2a8 --dspark 4`, 4.80 GB quantized DSpark)
#     170.19 GB OE min VRAM* / 275.96 GB unified | 82.42 / 90.92 GiB/GPU | 4.67x 262K KV (1.23M tok) | 113.24 GiB RSS
#     140.8 c=1 prose / 199.9-205.1 c=1 coding (AL=4.339) | 324.6 c=4 prose / 312.5-368.6 c=4 coding (78-92/req)
#     2.93x faster live TB 2.1 (5/5) | 12/12 tools | 2/2 NIAH
subfp4 serve ThalientLabs/DeepSeek-V4.1-Flash-SubFP4 \
  --tensor-parallel-size 2 --e8-w2a8 --dspark 4 --cpu-embed --fp8-lm-head \
  --kv-cache-memory-bytes 4500000000 --disable-custom-all-reduce --language-model-only \
  --max-model-len 262144 --max-num-seqs 4 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --port 8000

# 2A. Consumer Flagship: Muse-Glimmer-1.5-30B-SubFP4 (v4-GS16) + E8-KV (`e8_k4v2`) — Live < 12 GiB @ 262,144 Context!
#     8.91 GiB loaded wts | 11.54 GB OE VRAM* | Live 10.92 GiB idle / 11.79 GiB peak @ 250K under 11.45 GiB cap
#     49.57 tok/s 250K SSE | 1.01x 262K KV | 7/7 API | 12/12 OpenAI tools | 3/3 250K NIAH | Text-only verified
subfp4 serve ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 \
  --language-model-only --cpu-embed --fp8-lm-head --e8-w2a16 --e8-kv e8_k4v2 \
  --max-model-len 262144 --max-num-seqs 4 --max-num-batched-tokens 1024 \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser muse --reasoning-parser muse \
  --port 8000

# 2B. Consumer Flagship: Maximum-KV < 12 GiB (`--e8-kv e8_k2v2_qjl`, 84 B/h/t):
#     8.91 GiB loaded wts | 11.39 GB OE VRAM* | Live 10.93 GiB idle / 11.80 GiB peak @ 250K | 1.28x 262K KV | 45.03 tok/s
subfp4 serve ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 \
  --language-model-only --cpu-embed --fp8-lm-head --e8-w2a16 --e8-kv e8_k2v2_qjl \
  --max-model-len 262144 --max-num-seqs 4 --max-num-batched-tokens 1024 \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser muse --reasoning-parser muse \
  --port 8000
```

*\*OpenEvals `min_vram_gb` figures (`165.39 / 170.19 GB` on DeepSeek; `11.54 / 11.39 GB` on Muse `v4-GS16 + E8-KV`) are computed via our proposed `gguf_memory.py` safetensors + `E8-KV` patch (pending upstream OpenEvals PR review).*

---

## Verified 2-Model Flagship Release (Configuration-Separated Ledger — `291.51 GB` Disk / `291.54 GB` HF)

Every row below identifies the **exact checkpoint version, runtime version, hardware, memory allocation, disk/host requirements, and evaluation backend**. Never combine numbers across different configurations. Cost figures use Daytona Spot GPU-only rates (`RTX 5090 @$0.936/hr`, `NVIDIA B300 @$2.502/hr`) or HF Jobs `2× PRO 6000 @$5.50/hr` (explicitly labeled) and exclude host infrastructure, idle capacity, networking, storage, and operational margin. Power averages use `50 Hz NVML` hardware counters over each benchmark window.

| Flagship Model (`packed_e8_v1`) | Disk Payload & Host Req. | Verified GPU & Allocation | KV Cache (Allocated / Aggregate Tokens) | Live `vLLM` Throughput (Matched Configurations) | Verified Quality & Key Qualifications |
|---|---|---|---|---|---|
| **Enterprise Flagship:**<br>[`ThalientLabs/DeepSeek-V4.1-Flash-SubFP4`](https://huggingface.co/ThalientLabs/DeepSeek-V4.1-Flash-SubFP4)<br>*(`552B` core + `~196.6B` Engram, `v2 + W2A8` + quantized DSpark, MIT, **zero QAT**)* | **`274.38 GB`** *(44 contiguous shards, `0` symlinks; includes `4.80 GB` 2-bit `E8` quantized DSpark & `104.45 GB` host MXFP4 Engram; **`192 GB` host RAM rec.**)* | **`2× RTX PRO 6000 (TP=2)`:**<br>• **Memory Pareto (`--e8-w2a8`, non-MTP):** **`79.98 / 88.09 GiB/GPU`** (**`165.39 GB`** OE VRAM* / `271.17 GB` unified)<br>• **Accelerated (`--e8-w2a8 --dspark 4`):** **`82.42 / 90.92 GiB/GPU`** (**`170.19 GB`** OE VRAM* / `275.96 GB` unified) · Host RSS **`113.24 GiB`** | • Non-MTP: **`4.99×` `262K`** (`1.31M` tok)<br>• `--dspark 4`: **`4.67×` `262K`** (`1.23M` tok) | **LIVE `2× PRO 6000` (`v0.6.0`-compatible standalone):**<br>• **Memory Pareto (`165.39 GB`):** `75.3–76.2` `c=1`, **`249.6` `c=4` prose** (`242.7` cod)<br>• **Accelerated (`170.19 GB`):** **`138.6–140.8` prose / `199.9–205.1` coding `c=1`** (`AL=4.339`, `2.62×`, `2.28×` less `mJ`), **`310.8–324.6` prose / `312.5–368.6` coding `c=4`** (`78.1–92.2/req`, honestly `<115/req`), **`2.93×` faster live `TB 2.1`** (`465.6s→158.7s`, `5/5`)<br>*(Separate `v1` `1× B300` ref: `149.3/175.8 GiB`, `256.5` cod, `2,516 c=128`)* | **`W2A8` True `KL(MXFP4\|\|M) = 0.09893`** (eliminating **`99.64%`** of `W2A4` activation tax; matching `W2A16` `0.09890`; `WT2 1.01352 < UD-IQ2_XXS 1.01390`; matched `v1→v2`: `W2A16 -39.66%`/`-39.44%` FP8-hd, `W2A4 -39.07%`/`-38.90%`). Live standalone: **`7/7` API**, **`12/12` tools** (`0` leaks/`0` bad JSON; `11/12` in prior `temp=1.0` run), **`2/2` (`32K/250K`) NIAH** (`3/3` head-to-head), **`13/19 (68.4%)` SSE `TB 2.1`** (`0` DeepSWE; official OpenEvals PR pending) |
| **Single-GPU `552B` Preview:**<br>`DeepSeek-V4.1` `1× 96 GB` Het MoE<br>*(separate upcoming `v0.6.0` `12b/16b` preview checkpoint)* | Host `MXFP4` Engram (`192 GB` RAM rec.) | **`1× RTX PRO 6000 (96 GB)`:**<br>• Non-MTP: **`84.41 GiB`** (`92.06 GB` OE VRAM*)<br>• `+E8-DSpark`: **`88.96 GiB`** (`-1.12 GiB` scratch trim) | • Non-MTP: **`9.87×` `262K`** (`2.59M` tok)<br>• `+DSpark`: **`3.02×` `262K`** (`791K` tok) | **`v0.6.0` LIVE `1× PRO 6000`:**<br>• Non-MTP: `54.5 c=1` / `181.9 c=4`<br>• `+E8-DSpark`: **`132.5 c=1` coding** (`AL=4.08`), **`323.7 c=4` coding** (`80.9/req`, `1,094 mJ` = **`-45.4%` energy vs `2×` GPUs!**) | **`Macro NLL 0.640`** beats **`124.2 GB` `UD-IQ1_S`** (`0.690`, `p=1.0` across all 3 domains), **`7/10 (70.0%)` live `TB 2.1`** (`5/5` smoke slice, `0` leaks in `251` calls), **`3/3` `250K` NIAH**, **`12/12` tools** (`0` DeepSWE; separate preview checkpoint) |
| **Consumer Flagship:**<br>[`ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4`](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4)<br>*(Dense 52L + 50L ViT on disk, **`v4-GS16`** `2.500 bpw` + `E8-KV`, `80.02M` FP32 `E8-QAT`, Apache-2.0 + Usage Policy)* | **`17.13 GB`** disk / `17.16 GB` HF *(`5` shards, `809/809` intact BF16 ViT tensors; **text-only verified** via `--language-model-only`)* | **`1× PRO 6000` Enforced `11.45 GiB` Cap (`0.0 MiB` base):**<br>• **`8.91 GiB`** loaded GPU wts (`9.23 GB` pure text; `-1.92 GiB` vs prior)<br>• **`11.54 GB`** (`e8_k4v2`) / **`11.39 GB`** (`e8_k2v2_qjl`) OE VRAM*<br>• Live `nvidia-smi`: **`10.92/11.79 GiB`** (`k4v2`) & **`10.93/11.80 GiB`** (`k2v2`) @ `250K` | • `e8_k4v2`: `2.21 GiB` (**`1.01×` `262K`** = `265.9K` tok)<br>• `e8_k2v2_qjl`: `2.21 GiB` (**`1.28×` `262K`** = `335.5K` tok) | **`v0.6.0` LIVE `< 12 GiB` Cap (`250K` SSE):**<br>• `e8_k4v2`: **`49.57 tok/s`** (`356.3 W`)<br>• `e8_k2v2_qjl`: **`45.03 tok/s`** (`336.2 W`)<br>• Both: **`7/7` API**, **`12/12` OpenAI tools**, **`3/3` `250K` NIAH**<br>*(Separate `v3` `5090` `DFlash-2` ref: `376.21` cod, `17.07 GiB`)* | **`WT2 7.659 / KL 0.2266` (`-22.8%` vs `v3`)**, **`86.89%` Core-5 (`+1.86 pp` vs `v3`, `0%` loops)** (`HE+ 89.6%`, `GSM8K 98.7%`, `MATH 85.0%`, `MMLU-Pro 76.5%`, `IFEval 84.7%`; prompt-JSON `Tool-Call` `22/32` vs `12/12` native tools). **Self-run `100`-turn capped local Docker OpenEvals (NOT official uncapped; PR pending):** `50`-task **`46.00 ± 6.77`** (`TB 2.1 60.0%`, `DeepSWE 32.0%` / `71.5%` mean F2P); `10`-task paired patched-`e8_k4v2` **`6/10` vs `v3` `5/10`** & **tying `59.6 GB` `Meta BF16` `6/10` (`p=1.000`)**, `0` leaks in `3,800` calls |

### Live `2× RTX PRO 6000` (`sm_120a`) `W2A8` + Quantized DSpark Proof (`DeepSeek-V4.1 552B`)

| Configuration (`2× RTX PRO 6000 96 GB`, `TP=2`, `262,144` Ctx) | Loaded / Post-Boot VRAM/GPU | `262K` KV Slots (Host RSS) | `c=1` Prose / Coding (`AL`) | `c=4` Prose / Coding (`agg`, `/req`) | Functional & Live Agentic Gates |
|---|---|---:|---|---|---|
| **Non-MTP `W2A4`** *(head-to-head baseline)* | `81.97` / `90.88 GiB` | `4.99×` (`111.7 GiB`) | `76.5` / `76.2 tok/s` | `242.9` (`60.7`) / `240.8` (`60.2`) | True KL `0.10806` (`-38.90%` vs `v1`) |
| **Non-MTP `W2A8` (`--e8-w2a8`, Memory Pareto `165.39 GB`*)** | **`79.98` / `88.09 GiB`** (`-1.99 GiB`!) | **`4.99×`** (`112.2 GiB`) | `75.3` / `76.2 tok/s` | **`249.6` (`62.4`) / `242.7` (`60.7`)** | **True KL `0.09893`** (`99.64%` of `W2A4` tax eliminated; `WT2 1.01352 < UD-IQ2_XXS 1.01390`; `13/19` TB 2.1) |
| **`W2A8` + Quantized DSpark (`--e8-w2a8 --dspark 4`, head-to-head)** | **`82.42` / `90.81 GiB`** (`-0.07 GiB` vs A!) | **`4.67×`** (`113.9 GiB`) | **`138.6` / `199.9 tok/s`** (`AL=2.61 / 4.34`, `2.62×`, `2.28×` less `mJ`) | **`310.8` (`77.7`) / `312.5` (`78.1`)** (`+28.8%` vs `W2A8`) | **`2.93×` faster `TB 2.1`** (`465.6s→158.7s`, `5/5`, `AL=2.99`), `6/7` bit-exact greedy (`7/7` API), `3/3` NIAH, `11/12` tools (`0` leaks/`0` bad JSON) |
| **`W2A8` + Quantized DSpark Standalone Repro (`0` symlinks, `44` shards, `170.19 GB`* OE)** | **`82.42` / `90.92 GiB`** (`4.06 GiB` free) | **`4.67×`** (`113.24 GiB`) | **`140.8` / `205.1 tok/s`** (`AL=2.612 / 4.339`, `2,917 mJ`) | **`324.6` (`81.2`) / `368.6` (`92.2`)** (`2,005 mJ`) | **`7/7` API**, **`12/12` tools** (`0` leaks/`0` bad JSON), **`2/2` (`32K/250K`) NIAH** (`15,437` / `14,923 tok/s`) |

![SubFP4 Live Production vLLM Throughput & Cost](assets/e8/chart_02_live_vllm_throughput_and_cost.png)

---

## Kernel & Silicon Benchmarks (`256 MB` L2-Cold + `50 Hz NVML`)

Distinguishing **measured fused kernels** from **modeled bandwidth rooflines**:

### 1. Consumer & Workstation Blackwell (`sm_120a`: `RTX 5090` & `RTX PRO 6000`)

| Workload (`256 MB` L2-Cold / Live) | `SubFP4` Measured | vs Measured Fused `BF16` (`Triton` / `cuBLAS`) | vs Measured `RegFused E8→FP16` | vs `NVFP4` (Measured `cuBLASLt` / Modeled `75%`-BW Roofline) | Energy / Memory Win (`50 Hz NVML`) |
|---|---|---|---|---|---|
| **`v0.6.0` `E8-KV` + `12b/16b` Het MoE + `S16_ue` Dedup (`RTX PRO 6000`)** | `168/168` core `0`-spill (`131/131` E8+v0.6.0: `11` `E8-KV`, `46` Het, `20` `W2A8`, `29` Dense, `25` MoE) | `Muse v4-GS16`: `8.91 GiB` wts (`-1.92 GiB`), `10.92/11.79 GiB` @ `250K` | `E8-KV`: `84` (`e8_k2v2_qjl`) & `106 B/h/t` (`e8_k4v2`); `0` leaks | `DSpark` scratch trim (`-1.12 GiB`) unlocks `1× 96 GB` `552B` + `3.02×` `262K` KV | `-45.4%` `mJ/tok` on `1× 96 GB` `552B` preview vs `2×` GPUs (`1,094` vs `2,005 mJ`) |
| **`W2A8 kind::mxf8f6f4` Dense & MoE (`RTX PRO 6000`)** | `20/20` `0`-spill (`369.6 TFLOPS` Dense; `1.42–4.02 ms` MoE `B=128..2048`) | `1.09×–4.06×` vs `W2A16` Dense; `1.55×–8.40×` vs `W2A16` MoE `B≥128` | **`12.5×` lower activation MSE** vs `W2A4` (`min cos 0.99963`) | Within `5.4–6.7%` of `W2A4` at `B=128..512`; auto-routes `B≤32, M≤E/2` to exact `W2A16` GEMV | Reclaims `1.99 GiB/GPU` (`K_STAGE=128` unpadded `w2`) |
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
   - On **`RTX 5090` / `RTX PRO 6000` (`sm_120a`)**, E8 LUT unpacking hides behind GDDR7 fetches (`1.45 TB/s` = `81%` GDDR7 on `5090`), stepping `DeepSeek-V4.1 552B` down from `2× H200` to `2× RTX PRO 6000` (and `1× 96 GB` in our `v0.6.0` Het MoE preview), fitting `Muse v4-GS16 + E8-KV` live under an enforced `11.45 GiB` cap at `262K` context, and accelerating `Muse-30B` standalone `5090` decode `1.26×–2.00×` over matched `cuBLASLt NVFP4`.
   - On **`NVIDIA B300` (`sm_103a`)**, E8 hits an unpack ALU/LDS ceiling around `~2.0 TB/s` — beating fused `BF16` (`1.95×–2.66×` speed, `2.68×–4.37×` lower energy) while trailing a modeled `75%`-BW `tcgen05` NVFP4 roofline (`0.20×–0.76×`) when a model already fits comfortably in 4-bit. On `B300`, the primary win is **frontier MoE capacity** (`DeepSeek-V4.1 552B` single-GPU vs OOM in `MXFP4`).
2. **Concurrent Speculative Verify Roofline (`c=4` `--dspark 4`):** On `DeepSeek-V4.1` (`E=384, top_k=6`) across `2× PRO 6000`, `c=1` `--dspark 4` hits `199.9–205.1 tok/s` coding (`2.62×`) and `2.93×` faster live `TB 2.1`, while **`c=4` caps at `78.1–92.2 tok/s/req` (`312.5–368.6 agg`)** because `B=20` MoE verify reads `~4.4×` more unique experts per step from HBM (honestly below `115 tok/s/req`).
3. **Activation Precision (`W2A8` vs `W2A4` vs `W2A16`):** Native `sm_120a` `--e8-w2a8` (`kind::mxf8f6f4`) eliminates **`99.64%`** of `W2A4`'s True-MXFP4 KL activation tax (`0.10806 -> 0.09893`) at Tensor Core prefill speeds (`11.2–15.4K tok/s`) while reclaiming `1.99 GiB/GPU` on `DeepSeek-V4.1` `TP=2`. On `sm_103a` (`B300`), `--e8-w2a8` cleanly falls back to exact `W2A16`.
4. **Compute-Bound Long Prefill, `Muse v4-GS16` & OpenEvals Scope:** Native `cuBLASLt NVFP4` remains faster on dense `pp2048` prefill (`1.56×–2.07×`). `16 GB` GPU `DFlash-2` speculative configs and `B200` remain unverified (`v4-GS16 + DFlash-2` requires Linux driver `>= 595.45.04`). `Muse v4-GS16` is text-only verified (`--language-model-only`; ViT untested), its plain-text prompt-JSON `Tool-Call (32)` scored `22/32` due to native ATEM channel emission while live native OpenAI `tools=[]` passed `12/12` on both `E8-KV` modes, and its `50`-task (`46.00 ± 6.77`) / `10`-task (`6/10` tying `59.6 GB Meta BF16`, `p=1.000`) OpenEvals numbers are **self-run `100`-turn capped local Docker slices** (NOT official uncapped leaderboard scores; official OpenEvals PR pending). OpenEvals `min_vram_gb` figures (`11.54 / 11.39 GB` and `165.39 / 170.19 GB`) are computed via our proposed `gguf_memory.py` safetensors + `E8-KV` patch (pending PR review).

---

## Python & PyTorch / CUDA-Graph API (`torch.ops.subfp4`)

```python
import torch
import subfp4
from subfp4.e8_codebook import quantize_e8_e2m1
from subfp4.checkpoint import make_rht_signs_i8

# 1. Dense SubFP4 (2-bit E8 lattice: GS=128 2.0625 bpw or GS=16 2.500 bpw w/ v0.6.0 deduped 0.500 bpw S16_ue)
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
# CUDA-Graph safe auto-dispatch: e8_gemm_w2a8 (sm_120a kind::mxf8f6f4), e8_gemm_w2a16, or e8_gemm (W2A4 TC)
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

# 2. Single-launch Fused SubFP4 MoE (`sm_120a` & `sm_103a`): `subfp4.e8_moe_gemm_w2a8(...)` / `subfp4.e8_moe_gemm(...)`
# 3. 12b/16b Heterogeneous MoE & Dense (`v0.6.0`): `subfp4.e8_het_moe_forward(...)` / `subfp4.e8_12b_dense_gemm(...)`
# 4. 2-Bit E8-KV (`v0.6.0`): `subfp4.e8_kv_store(...)` / `subfp4.e8_kv_flash_decode(...)` / `NVMePreadLRUEngramTable`
# 5. 1-Bit BiFP4 & 1.58-Bit TriFP4 remain supported: `subfp4.bifp4_gemm(...)` / `subfp4.trifp4_gemm(...)`
```

---

## Repository Layout

```text
subfp4/
├── LICENSE                          # Apache-2.0 License (Thalient Labs)
├── pyproject.toml                   # pip package (v0.6.0) + [serve] / [proofs] extras + CLI + vLLM plugin
├── CHANGELOG.md                     # Release history through v0.6.0
├── assets/e8/                       # Launch charts referenced by this README (3-way SHA-256 synced)
├── tests/
│   └── test_cpu_smoke.py            # 11/11 CPU unit & schema smoke tests (Linux CI; 10 + 1 POSIX skip on Win)
├── subfp4/
│   ├── __init__.py                  # Unified E8 (W2A8/W2A4/W2A16), E8-KV, 12b/16b Het, BiFP4 & TriFP4 exports (v0.6.0)
│   ├── cli.py                       # `subfp4 serve [--e8-kv | --e8-w2a8 | --dspark | --mtp | --dflash | --cpu-embed | --fp8-lm-head]`
│   ├── checkpoint.py                # Shared local/HF-ID resolver, `packed_e8_v1` + `e8_dspark` verifier
│   ├── e8_codebook.py               # Canonical `E8-E2M1-1KB-RM13` codebook (63,073 vectors) + RHT_128 reference
│   ├── ops_e8.py                    # Dual-arch sm_120a/sm_103a runtime + 0.500 bpw S16_ue dedup + lazy scratch
│   ├── ops_e8_kv.py                 # 2-bit E8-KV runtime (`e8_k4v2`, `e8_k2v2_qjl`, 512-slot mu tracking) (NEW v0.6.0)
│   ├── ops_e8_het12b.py             # 12b/16b Heterogeneous MoE & Dense runtime (NEW v0.6.0)
│   ├── nvme_engram_lru.py           # Multi-threaded `os.pread` LRU NVMe Engram cache (NEW v0.6.0)
│   ├── vllm_plugin.py               # Self-contained vLLM plugin (TP>=2, mixed MXFP4/MXFP8, quantized DSpark, Engram pread)
│   ├── vllm_e8_kv_plugin.py         # vLLM paged E8-KV attention backend & HND layout plugin (NEW v0.6.0)
│   ├── vllm_het12b_plugin.py        # vLLM 12b/16b heterogeneous MoE & hybrid Dense plugin (NEW v0.6.0)
│   ├── z3_proofs.py                 # 22/22 CPU correctness suite (Z3 SMT UNSAT + exhaustive NumPy checks)
│   └── csrc/
│       ├── e8_lut_const.cuh         # Canonical 2.06 KB `s_tbl[528]` & 1.0 KB E8 LUT constants
│       ├── e8_12b_lut_const.cuh     # 16.0 KiB 4,096-entry 12-bit E8 LUT (`shell4_plus_int6`) (NEW v0.6.0)
│       ├── subfp4_e8_kv_sm120.cu    # 11 zero-spill sm_120a 2-bit E8-KV store/dequant/Split-K FlashDecode kernels (NEW v0.6.0)
│       ├── subfp4_e8_het12b_sm120.cu# 46 zero-spill sm_120a 12b/16b Het MoE + Dense kernels (NEW v0.6.0)
│       ├── subfp4_e8_w2a8.cu        # 20 zero-spill sm_120a W2A8 (`kind::mxf8f6f4`) Dense + MoE kernels
│       ├── subfp4_e8_dense.cu       # 29 sm_120a + 37 sm_103a zero-spill E8 Dense kernels
│       ├── subfp4_e8_moe.cu         # 25 sm_120a + 60 sm_103a zero-spill E8 MoE kernels
│       ├── subfp4_sm120.cu          # BiFP4 & TriFP4 sm_120a kernels
│       ├── subfp4_sm103.cu          # BiFP4 & TriFP4 sm_103a tcgen05 kernels
│       └── subfp4_e2e_ops.cu        # 18 zero-spill fused QK-Norm/RoPE, Split-KV GQA, FP8/Q4 lm_head ops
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
