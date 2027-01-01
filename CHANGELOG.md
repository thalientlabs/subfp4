# Changelog

All notable changes to `subfp4` are documented in this file.

## [0.8.0] — 2027-01-01

### Added
- **Multi-architecture support (`sm_80`–`sm_121a`, `subfp4_fp4_compat.cuh`, `ops_e8_kv.py`, `ops_mixed.py`, `ops_muse_v5.py`):**
  - Extends `E8-KV` and mixed-codec `W2A16` weight kernels across NVIDIA Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100a`/`sm_103a`/`sm_120a`/`sm_121a`, including `DGX Spark` `sm_121a` auto-detection).
  - Bit-exact `0`-ULP FP4/FP8 LUT and software conversion shims verified exhaustively against Blackwell hardware intrinsics (`0` mismatches across `256` E2M1, `256` UE4M3, `131,072` E4M3x2, `65,572` float2->FP4x2, and `147,490` float2->FP8x2 vectors).
- **Default-ON APC-native `E8-KV` (`subfp4_e8_kv_sm120.cu`, `vllm_e8_kv_plugin.py`):**
  - Atomic physical-block-0 (`b0`) prefix-root metadata publication (`MU_END_POS = 128` aligned with `--block-size 128`, `DEFAULT_MAX_PREFIX_ROOTS = 256`), `vLLM 0.36.0` ModelRunner V2 authoritative `batch_req_state.req_ids` slot binding with Step-1 deferred binding, `n_new`-only eviction guard, and padded CUDA-Graph tail zeroing.
  - Enabled by default (`SUBFP4_E8_KV_ENABLE_APC=1`; opt out with `=0`).
- **Universal `HEAD_DIM ∈ {64, 128, 256}` & standalone model-agnostic `E8-KV` (`subfp4_e8_kv_sm120.cu`, `ops_e8_kv.py`, `vllm_e8_kv_plugin.py`):**
  - Expands `E8-KV` to `54` zero-spill CUDA kernels covering `D=64` (`H_64`), `D=128` (`H_128`), and `D=256` (`2×H_128`) across all 3 wire modes (`e8_k4v2`, `e8_k2v2_qjl`, `e8_k2v2_gt`) with dynamic `mu`-centering enabled on `e8_k4v2` (`center_start_pos = 4`).
  - Auto-detects pure full-attention vs hybrid sliding-window architectures (including `vLLM 0.36.0` `(left, right)` tuple sliding windows) and serves unmodified Hugging Face checkpoints (`NO --quantization` required).
- **1-command serving CLI (`subfp4 serve <model> --coding-agent [--ctx N]`):**
  - Automatically injects `--quantization` only for SubFP4 checkpoints (omitting it for stock models), configures `E8-KV` (`e8_k4v2`), `VLLM_KV_CACHE_LAYOUT=HND`, `--block-size 128`, `TRITON_ATTN`, `--language-model-only` for multimodal VLMs, pinned CPU embedding offload (`SUBFP4_CPU_EMBED=1`), default-ON APC, and model-appropriate tool/reasoning parsers.
- **Expanded formal verification & CPU test suite:**
  - `30/30` Z3 SMT formal theorems PROVED UNSAT (`30/30` injected bugs caught), adding `E8KV_APC_T1` (atomic `b0` root alignment & invalidation), `E8KV_APC_T2` (IEEE-754 RN tie-to-even LUT exactness), and `E8KV_HD_T1` (multi-head-dim `D ∈ {64, 128, 256}` stride & RHT safety).
  - `83` CPU `pytest` tests (`tests/test_e8kv_apc_and_multiarch.py`, `tests/test_e8kv_universal_headdim_and_cli.py`, and existing suites) passing in GitHub Actions CI on Python 3.11 and 3.12.

### Verified (live `v0.8.0` wheel on `1× RTX 4090`, `1× H200`, & `1× RTX PRO 6000`, `vLLM 0.36.0`)
- **Zero-spill compiler certification (`nvcc 13.2`):** All `133/133` kernels (`54` `E8-KV` + `51` mixed-codec + `28` legacy scale4/Q8/NVFP4) compiled with `0` register spills and `0 B` stack across `34/34` cross-arch `sm_80`–`sm_121a` builds, and re-verified natively on `RTX 4090` (`sm_89`, `max_regs=215`) and `NVIDIA H200` (`sm_90`, `max_regs=223`) from the certified `0.8.0` wheel.
- **Live `1× RTX 4090` (`24 GB`, Ada `sm_89`, `Muse-Glimmer-1.5-30B-SubFP4`):**
  - **`1M` (`1,048,576`, zero truncation) `e8_k2v2_qjl` (default APC ON, zero env vars):** `11.45 GiB` idle / `12.56 GiB` active peak (`12.09 GiB` `nvidia-smi`, `> 11.4 GiB` free); Turn 1 Cold (`1,048,291` in): `1,240.42 s` (`20.67 m`), `26.95 tok/s`, Passkey A @ 50% PASS; Turn 2 Warm block-aligned APC (`1,048,302` in): **`4.039 s` (`307.11×` speedup)**, **`99.99%` `/metrics` hit** (`1,048,192 / 1,048,302`), `27.00 tok/s`, Passkey B @ 85% PASS; `err_flag = 0` across all `13/13` layers. *(Under `vLLM 0.36.0` default hybrid `SlidingWindowManager` Marconi retention, immediate Turn-2 hit requires standard multi-turn append or a `<= 127`-token Turn-1 suffix past the shared prefix; branching a standalone second question after a `> 127`-token Turn-1 prompt re-prefills cold on Turn 2.)*
  - **1-Command CLI (`subfp4 serve <model> --coding-agent --ctx 262144`):** `1,480,053` KV tokens (`5.65×` @ `262K`), `18.63 GiB` active peak (`18.16 GiB` `nvidia-smi`), **`3/3` NIAH** (`32K`/`128K`/`250K`), **`368.47×` `180K` 3-turn APC speedup** (`97.09 s -> 0.264 s`, `99.96%` hit, `3/3` passkeys), `err_flag = 0`.
- **Live `1× NVIDIA H200` (`141 GB`, Hopper `sm_90`, unmodified `NousResearch/Meta-Llama-3.1-8B-Instruct`, `102.75 GiB` identical KV budget, `NO --quantization`, default APC ON):**
  - **KV capacity:** Standalone `e8_k4v2` (`4,048,384` tok, `30.89×` @ `128K`, **`4.82×` vs `BF16`**) and `e8_k2v2_qjl` (`5,108,608` tok, `38.98×` @ `128K`, **`6.08×` vs `BF16`**) compress all `32/32` layers vs `BF16` (`840,704`, `6.41×`), `FP8` (`1,680,384`, `12.82×`), `turboquant_4bit_nc` (`2,363,200`, `18.03×`, `28/32` layers), and `turboquant_3bit_nc` (`2,795,008`, `21.32×`, `28/32` layers).
  - **Throughput & accuracy:** At `c=1 @ 128K`, `e8_k4v2` (`25.92 tok/s`) is **`1.49×` / `2.05×` faster** than `turboquant_4bit_nc` (`17.34`) / `turboquant_3bit_nc` (`12.65`), and `e8_k2v2_qjl` (`25.25 tok/s`) is **`1.46×` / `2.00×` faster**; at `c=8 × 64K` (`512K` active KV), `BF16` (`133.25` agg / `40.31` wall / `14.96 s` mean TTFT) and `FP8` (`182.75` / `47.44` / `13.01 s`) lead on `FLASH_ATTN`, while `turboquant_4bit_nc` (`42.04` / `21.38` / `22.32 s`) and `turboquant_3bit_nc` (`37.92` / `20.24` / `22.52 s`) run ahead of `e8_k4v2` (`35.13` / `17.82` / `27.41 s`) and `e8_k2v2_qjl` (`36.37` / `16.69` / `31.53 s`). Both `E8-KV` modes achieved **`10/10` NIAH** (`64K`, `128K`, `8/8` `c=8`), **`78.36×` / `73.27×` `64K` APC speedup** (`3/3` passkeys, `131,072` hits), and **`err_flag = 0`** across all `32/32` layers.
- **Live `1× RTX PRO 6000` (`sm_120a`, universal `HEAD_DIM` & APC quality gates):**
  - Non-128 standalone stock models via 1-command CLI: `unsloth/Llama-3.2-1B-Instruct` (`D=64`, `54 B/head/tok`, `5.18×` APC, `3/3` NIAH, `err_flag = 0`) and `unsloth/gemma-3-1b-it` (`D=256`, `212 B/head/tok`, `2.65×` APC, `3/3` NIAH, `err_flag = 0`).
  - `Muse-Glimmer-1.5-30B-SubFP4` APC quality & stress: `289.83×` `180K` APC (`5/5`), `34/34` (`100%`) tight-KV eviction stress (`11.3×–14.3×` turnover), full `AIME 24/25` (`N=60`, `c=16`, APC ON) `52/60` (`86.67%`, zero regression), and selected 24-problem AIME-24 regression subset `22/24` (`91.67%`, distinct from full `AIME 24/25` `52/60`), `err_flag = 0`.

## [0.7.1] — 2026-12-31

### Changed
- **PyPI README & documentation refresh:** Permanently updates the published PyPI package description with exact paired macro differences and 95% confidence intervals (`−2.24 ± 2.33 pp`, 95% CI `[-6.80, +2.32] pp`, `p = 0.134`, equivalence unresolved vs `Ora 2.5bpw`; `+0.94 ± 2.15 pp`, 95% CI `[-3.27, +5.16] pp`, `p = 1.0` vs `ISTA IQ2_XS`; `14/18` vs dense BF16 `15/18`, `p = 1.0`, `N = 18` unresolved on `RULER-18`), and updates quickstart pins to `subfp4==0.7.1`.
- **Zero kernel, runtime, or dependency changes vs `0.7.0`:** Controlled same-GPU A/B benchmarks on `1× NVIDIA RTX PRO 6000` (`vLLM 0.36.0`, live `ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4`) confirmed that keeping `v0.7.0`'s zero-spill `E8-KV` decode kernels and `100%` accuracy-first `Tiled W2A16` prefill default remains optimal (a reduced-register 4-CTA/SM `E8-KV` decode candidate delivered only `+0.32%` e2e at `1M` `e8_k2v2_qjl` and `-0.36%` to `-0.51%` at `250K` with higher power/token, while selective `mlp.gate_up_proj` `W2A8` prefill reduced `250K` TTFT by only `8.17%` and `B=4096` single-layer latency by `3.8%`).

## [0.7.0] — 2026-12-31

### Added
- **Mixed-codec Blackwell `sm_120a` kernel suite (`subfp4_mixed_sm120.cu`, `e8_8b_lut_const.cuh`, `ops_mixed.py`, `vllm_plugin.py`):**
  - 51 `sm_120a` CUDA kernels compiled with 0 register spills, 0 spill loads/stores, and 0 B stack frame (`nvcc 13.2`).
  - Supports `E8 + 16-byte E4M3 table` (`e8_table16`, including fused dual-table `gate_proj`/`up_proj`), `2-bit L=14 16×8 cyclic trellis` (`trellis_l14`), `24-bit scaled residual E8` (`e8_res24`), `Q8_0 K/V` (`GS=32`), and compact `461 MB E8+NVFP4+r64 head` (`e8_hot_nvfp4_r64`: `0.346 ms` `B=1` full-vocab latency, `1.21 MB` `B=1` alloc delta, 0 full-vocab BF16 staging).
  - Accuracy-first `Tiled W2A16` default (`<= 0.32%` max rel RMS vs CPU across all codecs; opt-in `W2A8` via `SUBFP4_E8_W2A8=1`), with full backward compatibility for `v0.6.2` checkpoints.
- **Collision-free `1M` (`1,048,576`) `E8-KV` cache (`subfp4_e8_kv_sm120.cu`, `ops_e8_kv.py`, `vllm_e8_kv_plugin.py`):**
  - 20 `sm_120a` CUDA kernels compiled with 0 register spills and 0 B stack (`nvcc 13.2`).
  - Scheduler-owned collision-free `(req_slot, req_epoch)` tracking (`E8KVRequestSlotManager`) with post-reorder hook and automatic prefix-caching disable for `E8-KV` dtypes, flattened Split-K scratch (`<= 13.44 MB` through `c=16`), and GQA-native fused prefill verified up to `1,048,576` tokens (`1M`, zero truncation).
- **Expanded formal verification & CPU tests:**
  - `27/27` Z3 SMT theorems PROVED UNSAT (`27/27` injected bugs caught), adding 5 `1M E8-KV` theorems (`E8KV_1M_T1..T5`) covering 3 wire modes, `size_t` 1M indexing through `1,024` splits, radial-gain overflow safety, collision-free slots, and flattened split scratch.
  - Added `tests/test_v070_mixed_and_1m_kv.py` covering bit-exact CPU dequantization, mixed-codec dispatch, checkpoint export/deep verify, 1M E8-KV invariants, and public-hygiene verification.

### Verified (live `1× RTX PRO 6000`, `vLLM 0.36.0`, text-only)
- **Live `250K` (`262,144`):** `9.85 GiB` (`9.22 GiB` smi) active peak @ `74.34 tok/s` (`97.8 s` TTFT, `4,867 mJ/tok`) with `e8_k4v2`; `9.70 GiB` (`9.08 GiB` smi) @ `64.22 tok/s` (`100.1 s` TTFT) with `e8_k2v2_qjl`; `7/7` API, `12/12` native OpenAI tools, `3/3` NIAH on both.
- **Live `1M` (`1,048,576`, zero truncation):** `13.55 GiB` (`12.93 GiB` smi) active peak @ `67.36 tok/s` (`627.6 s` TTFT) with `e8_k4v2`; `12.90 GiB` (`12.28 GiB` smi) @ `56.71 tok/s` (`626.0 s` TTFT) with `e8_k2v2_qjl`; `1M` Passkey NIAH PASS on both.
- **Live fused quality (`e8_k4v2`, `T=0.0`, `reasoning_effort="medium"`):** `80.44% ± 2.11%` (`323/408`: GPQA Diamond `81.31%`, AIME 24/25 `86.67%`, LiveCodeBench v6 `73.33%`) — `+10.85 pp` (`p = 1.25e-5`) over `v0.6.2` (`69.58%`); `14/18` (`77.8%`) on `64K/128K/250K` `RULER-18` (1 task below dense BF16 `15/18`, `p = 1.0`, `N = 18` unresolved; trailing `Ora`/`ISTA` `17/18` and `NVFP4`/`UD-IQ2_XXS` `18/18`).

## [0.6.2] — 2026-12-29

### Changed
- PyPI package README and metadata refresh: leads with verified physical consumer 16 GB RTX 5070 Ti serving results (`9.94 GiB` / `57.55 tok/s` at 250K with `5.68 GiB` free), adds `--gpu-memory-utilization 0.80` to the desktop quickstart, and adds 1-bit/sub-12 GB peer benchmark comparisons. Zero CUDA kernel, runtime, or dependency changes vs `0.6.1` and `0.6.0`.

## [0.6.1] — 2026-12-29

### Changed
- Documentation and PyPI package metadata refresh (`README.md` and `pyproject.toml`): engine-first summary, Muse-Glimmer-1.5-30B-SubFP4 quickstart, and removal of references to withdrawn checkpoints and internal labels. Zero kernel, runtime, or dependency changes vs `0.6.0`.

## [0.6.0] — 2026-12-29

### Added
- **Native `Muse v5` (`packed_e8_scale4_v5`) runtime and zero-spill `sm_120a` kernels (`subfp4_e8_scale4_sm120.cu`, `subfp4_q8_nvfp4_sm120.cu`, `ops_muse_v5.py`, `vllm_plugin.py`, `checkpoint.py`, `cli.py`):**
  - 28 `sm_120a` kernels compiled with 0 register spills, 0 spill loads/stores, and 0 B stack frame: 17 kernels for 4-level 2.125 bpw (`scale4_levels = [0.8125, 0.9375, 1.125, 1.25]`) `W2A16` and `W2A8` (`mxf8f6f4.m16n8k32`) GEMV/GEMM, plus 11 kernels for `Q8_0` (`GS=32`) K/V projections and prepacked `NVFP4 (GS=16) + r64` `ARCHead` CUDA `lm_head` (783.99 MB, -561.25 MB vs FP8).
  - Direct pinned-CPU `embed_tokens` loader (`_SubFP4DirectCPUEmbeddingMethod`, `SUBFP4_CPU_EMBED=1`, enabled by default for `packed_e8_scale4_v5`) streaming embeddings straight from safetensors CPU mmap into pinned host RAM, eliminating the 2.69 GB GPU cold-start load spike with zero-sync UVA PCIe gather.
  - Init-time `rotary_emb.cos_sin_cache` clamping (`1,048,576 -> max_model_len`, saving 201.33 MB GPU peak and idle memory) and EngineCore periodic allocator hygiene scoped to SubFP4 models.
  - Mutually exclusive quantization registration (`subfp4`, `subfp4_e8`, `subfp4_muse_v5`, `subfp4_experimental_12b`), unified `--quantization subfp4_e8` auto-detection for both `packed_e8_scale4_v5` and `packed_e8_v1`, and zero-mmap header-only safetensors inspection in `verify_e8_checkpoint`.
- **2-bit `E8-KV` paged KV cache and Split-K GQA FlashDecoding (`subfp4_e8_kv_sm120.cu`, `ops_e8_kv.py`, `vllm_e8_kv_plugin.py`, `--e8-kv {e8_k4v2,e8_k2v2_qjl}`):**
  - 11 `sm_120a` kernels compiled with 0 register spills, 0 spill loads/stores, and 0 B stack frame.
  - Supports `e8_k4v2` (106 B/head/tok, 3.3125 bpw, 1,696 B/page) and `e8_k2v2_qjl` (84 B/head/tok, 2.625 bpw, 1,344 B/page), with 512-slot non-aliasing running-mean tracking (`MU_SLOTS=512`), recycled-block sink/recent tag invalidation, and automatic setup of `VLLM_KV_CACHE_LAYOUT=HND`, `--block-size 128`, `--attention-backend TRITON_ATTN`, and `--kv-cache-dtype-skip-layers sliding_window`.
- **12-bit/16-bit heterogeneous MoE and hybrid dense engine plus NVMe Engram LRU (`subfp4_e8_het12b_sm120.cu`, `e8_12b_lut_const.cuh`, `ops_e8_het12b.py`, `vllm_het12b_plugin.py`, `nvme_engram_lru.py`):**
  - 46 `sm_120a` kernels compiled with 0 spills and 0 B stack, using a 16.0 KiB 4,096-entry 12-bit SMEM lookup table (`shell4_plus_int6`), coalesced `3 × uint32` planar layout (12 B/lane), zero-host-sync 4-bucket MoE dispatch with `W2A8` Stream-K, hybrid dense (`packed_e8_12b_v1` / `packed_e8_het12_16_v1`) auto-detection in `subfp4 serve`, and multi-threaded `os.pread` LRU Engram streaming (`NVMePreadLRUEngramTable`).
- **`0.500 bpw` `S16_ue` scale deduplication, lazy dense scratch, and right-sized MoE/DSpark scratch (`ops_e8.py`, `vllm_plugin.py`):**
  - Deduplicated `sm_120a` GS=16 scale layout from 1.000 bpw `(..., 32, 2)` to 0.500 bpw `(..., 16, 2)` (0.0 dequant max error across all 7 Muse shapes and MoE GS=16; 0.0 CUDA-graph diff).
  - Mode-specific lazy dense scratch and right-sized MoE/DSpark scratch reduced loaded GPU memory by 1.92 GiB on Muse v4-GS16 and 1.12 GiB on E8-DSpark.
- **Expanded CPU verification suite (22 invariant checks and 18 Linux `pytest` tests):**
  - Added `E8KV_T1..T3` (wire pack/unpack bijection, zero-OOB paged Split-K indexing and tag safety, `H_128` involution and softmax shift invariance) and `E8_HET_T1..T3` (12-bit planar/byte bijection, 4-bucket zero-OOB sizing, 4,096/4,096 `E8 ∩ E2M1^8` exactness and `mxf8f6f4` unpack), giving 22/22 Z3+NumPy checks passing (22/22 injected bugs caught).
  - Added 7 Muse v5 contract tests (`tests/test_muse_v5_contract.py`) covering 4-level bit-packing, `Q8_0 GS=32`, exact `NVFP4+r64` byte accounting, plugin override mutual exclusion, and checkpoint/CLI verification, running full `pytest tests/ -v` in CI.

### Verified (v0.6.0 Blackwell wheel testing)
- **Compiler and CPU checks (`nvcc 13.2.86`):** All 196 production `sm_120a` CUDA kernels (168 core: 11 E8-KV, 46 heterogeneous 12b/16b, 20 W2A8, 29 Dense, 25 MoE, 19 Stream-K, 18 E2E ops; plus 28 Muse v5: 17 `e8_scale4` and 11 `q8_nvfp4`) compiled with 0 register spills and 0 B stack; 22/22 CPU invariant checks passed; 18/18 Linux `pytest` tests passing in GitHub Actions CI on Python 3.11 and 3.12.
- **Muse-Glimmer-1.5-30B-SubFP4 (`v5` `packed_e8_scale4_v5` + `E8-KV`, vLLM 0.36.0, installed `subfp4` 0.6.0 wheel, 1× RTX PRO 6000 96 GB, text-only):**
  - Tested via stock `vllm serve --quantization subfp4_e8` from a 0.0 MiB GPU baseline at a 262,144-token configured context limit (physical 12 GB GPUs have not been tested).
  - Loaded GPU weights: 7.3 GiB (7.63 GB / 7.10 GiB stored GPU text safetensors; 14.16 GB across 4 shards / 14.19 GB uploaded repo; 2.69 GB `embed_tokens` streamed directly to pinned CPU RAM with 0 MB GPU spike; init RoPE cache clamp -201.33 MB). Estimates using Thalient Labs' proposed `gguf_memory.py` extension (decimal GB): 9.96 GB GPU / 12.65 GB unified (`e8_k4v2`, 0.835 GB KV) and 9.83 GB GPU / 12.52 GB unified (`e8_k2v2_qjl`, 0.699 GB KV).
  - `e8_k4v2` (`--kv-cache-memory-bytes 1000000000`): 9.29 GiB idle / 9.91 GiB cold-start peak (10.64 GB decimal) / 10.13 GiB active 250K peak (10.88 GB decimal), 282,800 KV tokens (1.08× 262K), 77.75 tok/s after a 249,669-token prompt (4,753.6 mJ/tok), 7/7 API, 12/12 native OpenAI tools, 3/3 retrieval tests through 250K (31.7K, 127.7K, 249.7K tokens).
  - `e8_k2v2_qjl` (`--kv-cache-memory-bytes 840000000`): 9.15 GiB idle / 9.78 GiB cold-start peak (10.50 GB decimal) / 9.997 GiB active 250K peak (10.74 GB decimal), 299,764 KV tokens (1.14× 262K), 66.87 tok/s after a 249,669-token prompt (5,043.8 mJ/tok), 7/7 API, 12/12 native OpenAI tools, 3/3 retrieval tests through 250K.
  - Clean-6 quality (796 tasks, deployed quantized weights and `NVFP4+r64` head evaluated via BF16 dequantization, greedy, `reasoning_effort="low"`, 0/796 loops): Official Mean-6 86.42% ± 1.47%, Core-5 86.83%, pooled 685/796 (86.06%) — HumanEval+ 91.46% (150/164), GSM8K 98.0% (147/150), MATH-500 87.0% (87/100), MMLU-Pro 75.0% (150/200), IFEval 82.67% (124/150), Tool-Call 84.38% (27/32); WT2 PPL 7.8239 / KL 0.2439 vs dense BF16.
- **Single-GPU 552B DeepSeek-V4.1 preview (1× RTX PRO 6000 96 GB, separate upcoming checkpoint):**
  - 3-domain Macro NLL 0.6402 (`W2A16`) and 0.6416 (`W2A8`), lower across all three domains than 124.2 GB `UD-IQ1_S` (0.690). Proposed OpenEvals GPU memory estimate: 92.06 GB (non-MTP).
  - Non-MTP: 84.41 GiB loaded, 9.87× 262K KV, 54.4 c=1 / 180.5 c=4 coding tok/s (54.6 c=1 / 181.9 c=4 prose). With `E8-DSpark`: 88.96 GiB loaded, 3.02× 262K KV, 132.5 c=1 coding (2.44×, AL=4.08), 323.7 c=4 coding (1.79×, 1,094 mJ/tok, 45.4% less energy/tok than 2× GPU standalone), 3/3 retrieval tests through 250K (94.91 GiB peak), 12/12 tools, 7/10 live TB 2.1.
- **Backward compatibility:** Verified on Muse v3 (10.4 GiB budget, 7.63 GiB loaded weights, 1.66× 262K KV), Muse v4-GS16, hybrid 12-bit dense (9.4 GiB budget, 6.54 GiB loaded weights, 1.83× 262K KV), and two-GPU `DeepSeek-V4.1-Flash-SubFP4`.

## [0.5.5] — 2026-12-25

### Added
- **Native Blackwell `W2A8` (`kind::mxf8f6f4`) kernel suite (`subfp4_e8_w2a8.cu`, `--e8-w2a8` / `SUBFP4_E8_W2A8=1`):**
  - Additive CUDA translation unit (20 `sm_120a` kernels at 0 register spills, 0 B stack frame, `max_regs=128`; 151 prior E8 kernels untouched, totaling 171 zero-spill E8 CUDA kernels across `sm_120a` and `sm_103a`).
  - Uses `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0` on `sm_120a` with online fused `RHT_128` plus FP8 E4M3 activations and exact post-`K=128` / `GS=16` `UE4M3` weight scaling without checkpoint rewrites.
  - Across 49,128 frozen tokens with `--fp8-lm-head`, `W2A8` measured 0.09893 mean KL vs upstream MXFP4, compared with 0.09890 for `W2A16` and 0.10806 for `W2A4` (reducing the `W2A4` to `W2A16` KL gap by 99.67%).
  - Eliminated DeepSeek-V4.1 TP=2 `w2` `1152 -> 1280` padding (`K_STAGE=128`), reclaiming 1.99 GiB/GPU (81.97 -> 79.98 GiB/GPU), improving non-MTP c=4 prose decode (249.56 vs 242.92 total tok/s), auto-routing sparse `B <= 32, M <= E // 2` to `W2A16` GEMV, and falling back to `W2A16` on `sm_103a`.
- **2-bit E8 quantized DSpark (`mtp.0..2`, 4.80 GB, 5.93× smaller than BF16):**
  - Opt-in `_patch_deepseek_v4_dspark_e8_loader` in `vllm_plugin.py` plus `e8_dspark` schema validation in `subfp4 verify --deep` (`checkpoint.py`).
  - Quantized all 3 × 128 = 384 routed draft experts (`mtp.0..2`) with 2-bit E8 (`GS=128`, 3.52 GB) while keeping the 1.28 GB MLA/shared/Markov draft spine in BF16 (28.46 GB -> 4.80 GB, 2.23 GiB/GPU under TP=2), reducing `DeepSeek-V4.1-Flash-SubFP4` from 298.04 GB to 274.38 GB across 44 shards.

### Verified (v0.5.5 Blackwell testing)
- **Kernel and CPU checks:** 171 zero-spill E8 CUDA kernels (74 `sm_120a` + 97 `sm_103a`, 0 spills, 0 B stack), 10/10 `pytest` CPU smoke tests, and 16/16 CPU Z3+NumPy checks.
- **DeepSeek-V4.1-Flash-SubFP4 (2× RTX PRO 6000 96 GB, TP=2, vLLM 0.36.0, `--e8-w2a8 --dspark 4 --cpu-embed --fp8-lm-head`):**
  - Proposed OpenEvals estimates (`gguf_memory.py` patch): 165.39 GB GPU / 271.17 GB unified (non-MTP `W2A8`) and 170.19 GB GPU / 275.96 GB unified (`W2A8 + DSpark`).
  - Standalone 44-shard run: 82.42 GiB/GPU loaded (90.92 GiB/GPU post-boot, 4.06 GiB free), `FULL_AND_PIECEWISE` CUDA graphs (7 s, 0.58 GiB), 4.67× 262K KV slots (1,225,387 tokens), 113.24 GiB host RSS; 140.75 tok/s c=1 prose (AL=2.612), 205.09 tok/s c=1 coding (AL=4.339, 83.47% accept, 2,917 mJ/tok), 324.63 total (81.16/req) c=4 prose, 368.60 total (92.15/req) c=4 coding (2,005 mJ/tok), 7/7 API, 12/12 native OpenAI tools, 2/2 retrieval tests (32K at 15,437 tok/s, 250K at 14,923 tok/s).
  - Head-to-head comparison (same hardware): 2.62× faster c=1 coding (76.20 -> 199.86 tok/s, 2.28× lower mJ/tok), 312.49 total (78.12/req) c=4 coding (+28.8% vs non-MTP `W2A8`), 2.93× faster 5-task Terminal-Bench 2.1 (465.6 s -> 158.7 s, 5/5, AL=2.986), 6/7 bit-exact greedy parity vs non-MTP `W2A8` (7/7 API), 3/3 retrieval tests through 250K, and 11/12 tools.

## [0.5.4] — 2026-12-25

### Added
- **Low-VRAM runtime quantization and exact `W2A16` mode:**
  - `--fp8-lm-head` (`_SubFP4FP8LMHeadMethod`) and `--fp8-embed` (`_SubFP4FP8EmbeddingMethod`): chunked on-load per-row FP8 E4M3 quantization without checkpoint rewrites, compatible with `torch.compile` and CUDA graphs.
  - CUDA-graph-safe UVA zero-copy `--cpu-embed` (`_SubFP4CPUEmbeddingMethod`, `subfp4::uva_cpu_embedding`): Triton zero-copy PCIe gather from pinned host RAM reading the live host address through a 1-element GPU `int64` buffer (`subfp4_cpu_host_ptr`).
  - Exact `--e8-w2a16` (`SUBFP4_E8_W2A16=1`, `torch.ops.subfp4.e8_gemm_w2a16`): routes `B <= 4` through zero-spill `E8_GEMV` and `B > 4` through <=64 MiB N-tiled `e8_dequant -> torch.mm`.
- **General multi-GPU tensor parallelism (`TP >= 2`):**
  - Multi-device runtime isolation (`SubFP4E8Runtime._insts` and `SubFP4E8MoERuntime._insts` keyed by `torch.cuda.current_device()`) and `fcntl.flock` concurrent cold-JIT `.so` build locking (`_so_compile_lock`).
  - On-the-fly TP sharding across `SubFP4E8MoEMethod` and `SubFP4E8LinearMethod` preserving `RHT_128` alignment without checkpoint rewrites.
  - Automatic zero-error `w2` `K256` padding (`SUBFP4_MOE_PAD_K256=1`, default on) appending a zero `K=128` block when `K_part % 256 == 128` (0.000000 math error, 6.73× faster `B=2048` prefill).
  - Zero-duplication TP-sharded Engram streaming (`_stream_safetensor_into_tensor_inplace(..., row_start=engram_vocab_start)`) plus rolling 2-shard `POSIX_FADV_DONTNEED` eviction (112.60 GiB total host RSS across TP=2 workers).
  - Safe `M > 32768` chunking inside `_e8_moe_gemm_op` GEMV fallback to stay within CUDA `gridDim.z <= 65535`.
- **Native mixed-precision `MXFP4` + `E8-gs16` + `MXFP8` spine support:**
  - Extended `SubFP4Config` (`spine_mxfp8`, `mxfp4_layers`, `e8_gs16_layers`, `e8_w2_gs16_layers`) to route `32×32` `MXFP8` MLA/shared-expert spines to `FlashInferCutlassMxfp8LinearKernel` / `DeepGemmMxfp8BmmLinearKernel`, lossless `MXFP4` MoE layers to `DeepGemmFP4Experts` (`sm_120a`) / `TrtLlmMxfp4Mxfp8ExpertsModular` (`sm_103a`), and per-layer `gs=16` E8 experts inside `FULL_AND_PIECEWISE` CUDA graphs.
- **GitHub Actions CPU CI (`.github/workflows/ci.yml`):** Automated `pytest tests/test_cpu_smoke.py` and `python -m subfp4.z3_proofs --no-save` on push and pull requests.

### Fixed
- **AOT compile-cache hash isolation (vLLM 0.35.0):** Patched `vllm.compilation.caching.aot_compile_hash_factors` and `vllm.compilation.backends.compute_env_and_config_hashes` to include active `subfp4` runtime flags in compile hashes and replaced baked UVA host pointers with GPU tensor indirection.

### Verified (v0.5.4 Blackwell testing — 0 `.cu`/`.cuh` edits)
- **Zero kernel regressions:** All 151 zero-spill E8 CUDA kernels (54 `sm_120a` + 97 `sm_103a`) and 16/16 CPU Z3+NumPy checks preserved; 9/9 `pytest` unit tests passing.
- **DeepSeek-V4.1-Flash-SubFP4 v2 (2× RTX PRO 6000 96 GB, TP=2, 262,144 ctx):** 33 `E8-gs128` + 4 `E8-gs16` + 3 lossless `MXFP4` + native `MXFP8` spine (165.39 GB proposed OpenEvals min VRAM / 271.17 GB unified with `--cpu-embed --fp8-lm-head`), 4.99× 262K KV slots (1.31M tokens), 112.60 GiB host RSS, 73.06 c=1 / 240.04 total tok/s c=4 (60.01/req, 582.9 W, 2,428 mJ/tok), 250K prefill in 15.96 s (15,664 tok/s), 3/3 retrieval tests through 250K, 12/12 tools, matched KL vs 40/40 MXFP4 reduced -39.66% (`W2A16`) / -39.07% (`W2A4`) vs v1, and 13/19 (68.4%) live SSE Terminal-Bench 2.1 (510 calls).
- **Muse-Glimmer-1.5-30B-SubFP4 v3:** 87.52% ± 1.06% 796-task Macro-6 (0/796 loops), 376.21 tok/s coding c=1 with `DFlash-2` (AL=7.068, 7/7 API) on 1× RTX 5090, and 221.75 tok/s c=4 + 3/3 retrieval tests through 250K + 12/12 tools at 262K ctx on 1× RTX PRO 6000 (8.08 GiB loaded text GPU weights; 13 GB cap untested).

## [0.5.3] — 2026-12-23

### Added
- **Unified Hugging Face Hub and local resolver (`subfp4.checkpoint.resolve_model_dir`):** `subfp4 verify` and `subfp4 serve` accept Hugging Face repository IDs directly (with `--revision <sha>` pinning) while preserving `--served-model-name`.
- **Direct public-layout DeepSeek-V4.1-Flash serving and `--dspark [N]` CLI:** Boots unmodified 49-shard `packed_e8_v1` checkpoints directly without local staging or `--engram-stream-dir`, using bounded 3-shard parallel `os.pread` prefetch (-28% direct S3-FUSE load time), `POSIX_FADV_DONTNEED` hints, and dynamic Engram streaming.
- **Native CUTLASS auto-discovery (`sm_103a`):** Auto-discovers `flashinfer/data/cutlass/include` in `vllm/vllm-openai:latest` containers (while still honoring `CUTLASS_PATH`).
- **Pinned optional extras:** `[serve]` (`vllm==0.35.0`, `huggingface_hub>=2.0,<3.0`) and `[proofs]` (`z3-solver>=4.12.0`).

### Security and hygiene
- Removed automatic `--trust-remote-code` injection in `subfp4 serve` (explicit opt-in only).
- Added CLI secret redaction (`--api-key`, `--hf-token`) in startup logs.
- Moved JIT `.so` cache to user-private `~/.cache/subfp4/so_cache` (`0o700`) keyed by 20-char SHA-256 `(source, arch, nvcc+cuda, torch, compile_flags)`.
- Defaulted `python -m subfp4.z3_proofs` output to `~/.cache/subfp4/z3_subfp4_proofs.json` (`--out` / `--no-save`).
- Updated `copy_tokenizer_files()` to preserve upstream `LICENSE*`, `NOTICE*`, `USAGE_POLICY*`, and nested `encoding/*` directories.

### Verified (v0.5.3 Blackwell testing)
- **Cold-JIT PTXAS check:** 151 E8 CUDA kernels (54 `sm_120a` + 97 `sm_103a`) compiled with 0 register spills and 0 B stack (`nvcc 13.2.86`).
- **Muse-Glimmer-1.5-30B-E8 v2 (1× RTX 5090):** Matched `DFlash-2 spec=15` reached 353.43 tok/s coding (3.42×), 220.97 tok/s prose (2.13×), and 7/7 API checks (AL=7.033).
- **DeepSeek-V4.1-Flash-552B-E8 v1 (1× B300, 49 shards):** Matched `--dspark 4` reached 256.54 tok/s coding (2.32×, -58.5% energy), 170.74 tok/s prose (1.53×), 648.90 tok/s c=8 (1.45×), and 7/7 API checks (AL=4.581).

## [0.5.2] — 2026-12-23
- Added `--cpu-embed` tight-fit RTX 5090 serving support for large MoE checkpoints (29.86 GiB model allocation) and self-contained `vllm.general_plugins` entry-point registration.

## [0.5.1] — 2026-12-22
- Added 1-flag `--mtp` and `--dflash` speculative decoding presets and `append_mtp_shard` checkpoint utility.

## [0.5.0] — 2026-12-22
- Added architecture-portable `packed_e8_v1` safetensors format, zero-BF16-OOM streaming loader, `subfp4` CLI (`serve` / `verify` / `info`), and vLLM 0.35.0 quantization plugin.

## [0.4.0] — 2026-12-22
- Introduced SubFP4 2-bit E8 lattice quantization (`E8-E2M1-1KB-RM13` structured 16-bit codebook, 2.0625 bpw core payload plus group scales, 2.06 KB zero-SFU SMEM decoder, online zero-SMEM `RHT_128`, unified Dense and single-launch Fused MoE kernels across `sm_120a` and `sm_103a`, and 16/16 Z3+NumPy CPU verification suite).
