# SubFP4

SubFP4 is an Apache-2.0 `vLLM` plugin and PyTorch CUDA kernel library for NVIDIA GPUs from **Ampere through Blackwell (`sm_80`–`sm_121a`)** — spanning `RTX 3090`, `RTX 4090`, `RTX 5090`, `RTX PRO 6000`, `A100`, `H100`, `H200`, `B200`, `B300`, and `DGX Spark` (`sm_121a`). It pairs ~2-bit mixed-codec lattice/trellis weight quantization with **APC-native, universal `HEAD_DIM ∈ {64, 128, 256}` `E8-KV` cache compression** up to `1,048,576` (`1M`) tokens — serving dense 30B-class models at `1M` context inside a single consumer `24 GB RTX 4090` (`12.56 GiB` active peak) and compressing KV cache `4.82×–6.08×` on unmodified stock Hugging Face models with zero `--quantization` required.

[Quickstart](#quickstart) · [How it works](#how-it-works) · [Consumer `RTX 4090` `1M` & `250K`](#rtx-4090-1m-and-250k) · [Standalone `E8-KV` (`H200` & `D ∈ {64, 128, 256}`)](#standalone-e8-kv) · [Reference checkpoint (`Muse-30B`)](#reference-checkpoint) · [When to use](#when-to-use-subfp4) · [Verification](#verification) · [Technical report](https://thalientlabs.ai/research/subfp4)

## What's new in `v0.8.0`

- **Multi-architecture zero-spill support (`sm_80`–`sm_121a`):** Shared FP4/FP8 software compatibility shims (`subfp4_fp4_compat.cuh`, bit-exact `0` ULP vs Blackwell hardware intrinsics) and `DGX Spark` (`sm_121a`) dispatch extend both mixed-codec `W2A16` weights and `E8-KV` across Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100a`/`sm_103a`/`sm_120a`/`sm_121a`). All **`133/133` kernels** compile with **0 register spills and `0 B` stack** across `34/34` cross-architecture `nvcc 13.2` builds (and natively verified `133/133` on `RTX 4090` `sm_89` and `H200` `sm_90`).
- **Default-ON APC-native `E8-KV`:** Atomic physical-block-0 (`b0`) prefix-root metadata publication, ModelRunner V2 authoritative request-slot binding, and `MU_END_POS = 128` block alignment enable vLLM Automatic Prefix Caching (APC) by default (`SUBFP4_E8_KV_ENABLE_APC=1`; opt out with `=0`), delivering **`307.11×` warm-prefix TTFT speedup at `1M` (`1,240.42 s -> 4.039 s`, `99.99%` hit)** and **`368.47×` at `180K` (`97.09 s -> 0.264 s`, `99.96%` hit)** on `1× RTX 4090` with `err_flag = 0`.
- **Universal `HEAD_DIM ∈ {64, 128, 256}` & standalone model-agnostic serving:** `E8-KV` auto-resolves per-layer `head_dim` (`D=64` via `H_64`, `D=128` via `H_128`, `D=256` via `2×H_128`), auto-detects pure full-attention vs hybrid sliding-window architectures, and plugs straight into unmodified BF16/FP8 Hugging Face models (`Llama-3.2-1B` `D=64`, `Meta-Llama-3.1-8B-Instruct` `D=128`, `Gemma-3-1B` `D=256`) with **zero `--quantization` flag**.
- **1-command serving CLI:** `subfp4 serve <model> --coding-agent --ctx 262144` automatically configures `--quantization` (only for SubFP4 checkpoints; omitted for unmodified stock models), `E8-KV`, `HND` KV layout, `--block-size 128`, `TRITON_ATTN`, `--language-model-only` for multimodal VLMs, `SUBFP4_CPU_EMBED=1`, APC, and native tool/reasoning parsers.

## Quickstart

### Install inside Docker (`vllm/vllm-openai:v0.36.0`)

Pin `vLLM` to `0.36.0` (CUDA 13.2, PyTorch 2.14.0+cu132). `nvcc`, `g++`, and `ninja` are pre-installed in this image. First startup takes ~2–3 minutes for one-time native JIT kernel compilation and CUDA graph capture (cached in `~/.cache/subfp4/so_cache` on subsequent boots).

#### 1. One-command `250K` coding-agent serving (`Muse-Glimmer-1.5-30B-SubFP4`, `sm_80`–`sm_121a`)

```bash
docker run --rm --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:v0.36.0 \
  bash -lc 'pip install --no-deps "subfp4==0.8.0" && \
    subfp4 serve ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 \
      --coding-agent --ctx 262144 --port 8000'
```

On `1× RTX 4090` (`24 GB`), this boots in one command with `1,480,053` KV cache tokens (`5.65×` concurrency at `262K`), `18.64 GiB` active peak VRAM (`> 5.3 GiB` free), default-ON APC (`368.47×` `180K` TTFT speedup), and `3/3` NIAH pass (`32K` / `128K` / `250K`). For tight-VRAM `12 GB`–`16 GB` GPUs, pass `--kv-cache-memory-bytes 1000000000 --max-num-seqs 1 --max-num-batched-tokens 512 --compilation-config '{"cudagraph_capture_sizes": [1, 2]}'` (`9.85 GiB` active peak on `RTX PRO 6000`; `9.48 GiB` on `RTX 4090`).

#### 2. Standalone `E8-KV` on ANY unmodified Hugging Face model (`NO --quantization`)

Compress KV cache **`4.82×–6.08×`** vs `BF16` across `HEAD_DIM ∈ {64, 128, 256}` with default-ON APC on stock models:

```bash
# Via 1-command SubFP4 CLI (auto-omits --quantization on unmodified stock models):
subfp4 serve NousResearch/Meta-Llama-3.1-8B-Instruct --e8-kv e8_k4v2 --coding-agent --port 8000

# Or directly via stock `vllm serve` (works identically for D=64, D=128, and D=256):
vllm serve NousResearch/Meta-Llama-3.1-8B-Instruct \
  --dtype bfloat16 --max-model-len 131072 \
  --kv-cache-dtype e8_k4v2 --attention-backend TRITON_ATTN --block-size 128
```

#### 3. Live `1M` (`1,048,576`) context with default-ON APC (`12.56 GiB` active peak on `1× RTX 4090`)

```bash
VLLM_KV_CACHE_LAYOUT=HND SUBFP4_CPU_EMBED=1 SUBFP4_E8_KV_PREFILL_TILE_TOKENS=16384 \
vllm serve ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 \
  --quantization subfp4_e8 --dtype bfloat16 --language-model-only \
  --kv-cache-dtype e8_k2v2_qjl --kv-cache-dtype-skip-layers sliding_window \
  --block-size 128 --attention-backend TRITON_ATTN \
  --kv-cache-memory-bytes 3150000000 --max-model-len 1048576 \
  --max-num-seqs 1 --max-num-batched-tokens 4096 \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2]}' \
  --reasoning-parser muse --tool-call-parser muse --port 8000
```

> **Note on `vLLM 0.36.0` hybrid SWA Marconi prefix reuse (`Muse-Glimmer`):** Hybrid sliding-window + full-attention models (`39` `sliding_window=2048` layers + `13` full-attention `E8-KV` layers) use `vLLM 0.36.0`'s default `SlidingWindowManager` Marconi sparse retention, which pins the SWA tail on Turn 1 at block-128 `replay_boundaries` (`round_down(prompt_len_T1, 128)`). Standard multi-turn append (Turn 2 extends Turn 1) or a block-aligned Turn-1 suffix (`<= 127` tokens past the shared prefix) hits `99.99%` immediately on Turn 2; branching a standalone second question after a `> 127`-token Turn-1 prompt re-prefills cold on Turn 2 under `vLLM 0.36.0` default `SlidingWindowManager` before pinning the divergence boundary for Turns 3+. Pure full-attention models (e.g., `Llama-3.1`, `Llama-3.2`) cache every full 128-token block unconditionally.

Verify a checkpoint before serving:

```bash
pip install --no-deps "subfp4==0.8.0"
subfp4 verify --deep ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4
```

## How it works

1. **Mixed-codec ~2-bit decoder weights:** Across the 416 decoder linear projections of `Muse-Glimmer-1.5-30B-SubFP4`, each matrix uses the codec matching its sensitivity budget:
   - **`E8 + 16-byte E4M3 table`** (`195` matrices): 16-bit E8 lattice codes (`E8-E2M1-1KB-RM13`) decoded in registers via a 2 KB shared-memory lookup table and a 16-byte `4×4` E4M3 scale table with fused online `RHT_128`.
   - **`2-bit L=14 16×8 cyclic trellis`** (`74` matrices): zero-table 2-bit shift-register trellis decoding in registers with `RHT_128`.
   - **`24-bit scaled residual E8`** (`43` sensitive matrices): 16-bit base E8 code plus an 8-bit scaled E8 residual vector (`e8_res24`).
   - **`Q8_0 K/V`** (`104` `k_proj`/`v_proj` matrices): 8-bit `GS=32` K/V projections (`188.3 MB`).
2. **Compact `461 MB E8+NVFP4+r64 head`:** Splits the `202,048 × 6,656` output head into `8,192` hot NVFP4 rows, `193,856` cold E8 rows, and a rank-64 BF16 residual (`0.346 ms` `B=1` latency on `sm_120a`, `1.21 MB` `B=1` alloc delta, zero full-vocab BF16 staging).
3. **Accuracy-first `Tiled W2A16` default across `sm_80`–`sm_121a`:** Uses `W2A16` GEMV for small decode batches (`B <= 16`) and accuracy-first `Tiled W2A16` for prefill/large batches (`<= 0.29%` max rel RMS vs CPU reference; opt-in `W2A8` on `sm_120a`/`sm_121a` via `SUBFP4_E8_W2A8=1`). On pre-Blackwell architectures (`sm_80`–`sm_90`), `subfp4_fp4_compat.cuh` decodes FP4/FP8 via bit-exact `0`-ULP lookup/software shims with zero register spills.
4. **APC-native universal `E8-KV` (`HEAD_DIM ∈ {64, 128, 256}`):** Compresses full-attention KV caches (`e8_k4v2`: `54/106/212 B/head/tok`, `e8_k2v2_qjl`: `44/84/168 B/head/tok`, `e8_k2v2_gt`: `34/68/136 B/head/tok`) while auto-skipping sliding-window layers on hybrid models, with dynamic `mu`-centering across all modes, atomic `b0` prefix-root publication for APC, collision-free ModelRunner V2 request-slot tracking, flattened Split-K scratch (`<= 13.44 MB` through `c=16`), and GQA-native fused prefill up to `1,048,576` tokens.

## Consumer `RTX 4090` `1M` & `250K` (`v0.8.0` live certification) {#rtx-4090-1m-and-250k}

Measured live with the certified `subfp4==0.8.0` wheel inside `vllm/vllm-openai:v0.36.0` on **`1× NVIDIA GeForce RTX 4090` (`24 GB`, Ada `sm_89`)** with `ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4` (`20 Hz` `pynvml` / `nvidia-smi`, default APC ON, `err_flag = 0` across all 13 global layers):

| Workload (`1× RTX 4090`, `24 GB`, `sm_89`) | Launch Mode & KV Cache | Idle / Active Peak (`pynvml` / `smi`) | Input + Output Tokens | Cold `TTFT` | Warm APC `TTFT` (Speedup) | `/metrics` APC Hit Rate | Decode (`tok/s`) | Live Checks & Integrity |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`1M` Turn 1 Cold** (`e8_k2v2_qjl`) | `vllm serve` (default APC, no env/flag) · `3.15 GB` KV (`1,168,102` tok) | `11.45` / **`12.56 GiB`** (`12.09` smi) | `1,048,291` + `128` (`0`-trunc) | `1,240.42 s` (`20.67 m`) | — | `0.00%` (cold) | **`26.95`** | Passkey A @ 50% **PASS** · `err_flag = 0` |
| **`1M` Turn 2 Warm APC** (`e8_k2v2_qjl`) | Same server (block-aligned `1,048,192`-tok prefix reuse) | `11.45` / **`12.56 GiB`** (`12.09` smi) | `1,048,302` + `128` (`0`-trunc) | — | **`4.039 s` (`307.11×`)** | **`99.99%`** (`1,048,192 / 1,048,302`) | **`27.00`** | Passkey B @ 85% **PASS** · `err_flag = 0` |
| **`250K` 1-Command CLI** (`e8_k4v2`) | `subfp4 serve <model> --coding-agent --ctx 262144` (`1,480,053` tok, `5.65×`) | `18.15` / **`18.63 GiB`** (`18.16` smi) | `32K` / `128K` / `250K` NIAH + `180K` 3-turn APC | `97.09 s` (`180K` T1) | **`0.264 s` (`368.47×`)** (`180K` T2–3) | **`99.96%`** (`360,448 / 360,594`) | **`38.69`** (`180K` mean) | **`3/3` NIAH** (`32K`/`128K`/`250K`) · **`3/3` APC** · `err_flag = 0` |

## Standalone `E8-KV` (`H200` head-to-head & universal `HEAD_DIM`) {#standalone-e8-kv}

### `1× NVIDIA H200` (`141 GB`, Hopper `sm_90`) — Unmodified `NousResearch/Meta-Llama-3.1-8B-Instruct` (`NO --quantization`, `v0.8.0`)

Measured live on the exact `subfp4==0.8.0` wheel inside `vllm/vllm-openai:v0.36.0` on **unmodified `BF16` weights** (`14.96 GiB`, `32` layers, `head_dim=128`, native `131,072` context, `--gpu-memory-utilization 0.85`, identical **`102.75 GiB` available KV cache** across all 6 arms, default APC ON with zero `SUBFP4_E8_KV*` env vars):

| KV Cache Arm (`102.75 GiB` KV Pool) | Layers Compressed | KV Pool Tokens | Max Conc `@128K` | Capacity vs `BF16` | `c=1 @64K` (`tok/s` / `TTFT`) | `c=1 @128K` (`tok/s` / `TTFT`) | `c=8 × 64K` (`512K` KV) Agg / Wall (`tok/s`) / Mean `TTFT` | NIAH (`64K`/`128K`/`c=8`) | `64K` Standalone APC (`3/3`, `err_flag`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Stock `vLLM` `BF16` (`auto`) | `0/32` | `840,704` | `6.41×` | `1.00×` | `143.67` / `3.31 s` | `113.35` / `9.79 s` | `133.25` / `40.31` / `14.96 s` | `1/1`, `1/1`, `8/8` | — |
| Stock `vLLM` `FP8` (`fp8`) | `32/32` | `1,680,384` | `12.82×` | `2.00×` | `168.52` / `2.86 s` | `146.88` / `8.08 s` | `182.75` / `47.44` / `13.01 s` | `1/1`, `1/1`, `8/8` | — |
| Stock `vLLM` `turboquant_4bit_nc` | `28/32` | `2,363,200` | `18.03×` | `2.81×` | `30.17` / `4.71 s` | `17.34` / `14.94 s` | `42.04` / `21.38` / `22.32 s` | `1/1`, `1/1`, `8/8` | — |
| Stock `vLLM` `turboquant_3bit_nc` | `28/32` | `2,795,008` | `21.32×` | `3.32×` | `22.64` / `4.75 s` | `12.65` / `14.92 s` | `37.92` / `20.24` / `22.52 s` | `1/1`, `1/1`, `8/8` | — |
| **Standalone `E8-KV` `e8_k4v2`** | **`32/32`** | **`4,048,384`** | **`30.89×`** | **`4.82×`** | **`39.25`** / `8.21 s` | **`25.92`** / `16.35 s` | `35.13` / `17.82` / `27.41 s` | **`1/1`, `1/1`, `8/8`** | **`78.36×`** (`8.97s -> 0.115s`, `3/3`, `err_flag=0`) |
| **Standalone `E8-KV` `e8_k2v2_qjl`** | **`32/32`** | **`5,108,608`** | **`38.98×`** | **`6.08×`** | **`34.47`** / `9.13 s` | **`25.25`** / `18.21 s` | `36.37` / `16.69` / `31.53 s` | **`1/1`, `1/1`, `8/8`** | **`73.27×`** (`8.50s -> 0.116s`, `3/3`, `err_flag=0`) |

- **Capacity vs stock `vLLM`:** Standalone `E8-KV` compresses all `32/32` layers (whereas stock `vLLM 0.36.0` `TurboQuant` leaves `4/32` boundary layers in BF16), delivering **`4.82×–6.08×`** the KV pool of `BF16`, **`2.41×–3.04×`** of `FP8`, and **`1.45×–2.16×`** of `TurboQuant` (`4.05M`–`5.11M` tokens, `30.89×`–`38.98×` concurrent `128K` requests on one `H200`).
- **Decode speed scope:** At **`c=1 @ 128K`**, `e8_k4v2` (`25.92 tok/s`) is **`1.49×` faster than `turboquant_4bit_nc` (`17.34`)** and **`2.05×` faster than `turboquant_3bit_nc` (`12.65`)**; `e8_k2v2_qjl` (`25.25 tok/s`) is **`1.46×` / `2.00×` faster**. At **`c=8 × 64K`** (`512K` active KV, where all 6 arms fit inside `141 GB` HBM3e), native `FLASH_ATTN` (`BF16`/`FP8`) leads (`133–183` agg tok/s, `13.0–15.0 s` mean TTFT), and `turboquant_4bit_nc` (`42.04` agg / `21.38` wall / `22.32 s` mean TTFT) and `turboquant_3bit_nc` (`37.92` / `20.24` / `22.52 s`) edge out standalone `e8_k4v2` (`35.13` / `17.82` / `27.41 s`) and `e8_k2v2_qjl` (`36.37` / `16.69` / `31.53 s`).

### Universal `HEAD_DIM ∈ {64, 128, 256}` standalone stock models (`1× RTX PRO 6000`, `subfp4 serve --e8-kv e8_k4v2 --coding-agent`)

| Unmodified Stock Model | Attention Architecture | Routed `HEAD_DIM` & Layers | `B/head/tok` | KV Pool Tokens | APC Cold -> Warm `TTFT` (Hit Rate) | Passkey NIAH | `err_flag` |
|---|---|---|---:|---:|---|---:|---:|
| `unsloth/Llama-3.2-1B-Instruct` | Pure Full-Attention | **`D=64`** (`16/16` layers) | `54 B` | `4,694,272` | `0.113 s -> 0.022 s` (`5.18×`, `99.55%` @ `8K`) | **`3/3`** | **0** |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | Pure Full-Attention (`1× H200`) | **`D=128`** (`32/32` layers) | `106 B` | `4,048,384` | `8.972 s -> 0.115 s` (`78.36×`, `100%` @ `64K`) | **`10/10`** + `3/3` APC | **0** |
| `unsloth/gemma-3-1b-it` | Hybrid SWA + Global | **`D=256`** (`4/4` global + 22 SWA auto-skipped) | `212 B` | `1,122,025` | `0.037 s -> 0.014 s` (`2.65×`, `99.08%` @ `4K`) | **`3/3`** | **0** |

## Reference checkpoint (`Muse-Glimmer-1.5-30B-SubFP4`) {#reference-checkpoint}

**[ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4)** (`7.48 GB` GPU text weights across 7 safetensors shards, `~14.01 GB` full HF repository including pinned-CPU `2.69 GB` `embed_tokens` and `3.84 GB` preserved BF16 vision tensors).

### Live `250K` & `1M` telemetry (`1× RTX PRO 6000`, `sm_120a`, `vLLM 0.36.0`)

Measured from a `0.0 MiB` GPU baseline with `20 Hz` `pynvml` and `nvidia-smi` polling (text-only `--language-model-only`):

| Context | KV mode | Cold peak (`pynvml`) | Active peak (`pynvml` / `smi`) | Short `B=1` decode | Long decode | TTFT | Decode energy | Live checks |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `262,144` (`250K`) | `e8_k4v2` (`1.00 GB` KV) | `9.82 GiB` | **`9.85 GiB`** / `9.22 GiB` | `80.58 tok/s` | **`74.34 tok/s`** | `97.8 s` | **`4,867 mJ/tok`** | 7/7 API · 12/12 tools · 3/3 NIAH |
| `262,144` (`250K`) | `e8_k2v2_qjl` (`0.84 GB` KV) | `9.68 GiB` | **`9.70 GiB`** / `9.08 GiB` | `69.80 tok/s` | **`64.22 tok/s`** | `100.1 s` | `5,248 mJ/tok` | 7/7 API · 12/12 tools · 3/3 NIAH |
| `1,048,576` (`1M`) | `e8_k4v2` (`3.70 GB` KV) | `12.42 GiB` | **`13.55 GiB`** / `12.93 GiB` | — | **`67.36 tok/s`** | `627.6 s` | `6,090 mJ/tok` | 0-trunc (`1,048,448`) · 1M NIAH PASS |
| `1,048,576` (`1M`) | `e8_k2v2_qjl` (`3.00 GB` KV) | `11.77 GiB` | **`12.90 GiB`** / `12.28 GiB` | — | **`56.71 tok/s`** | `626.0 s` | `6,912 mJ/tok` | 0-trunc (`1,048,448`) · 1M NIAH PASS |

With `v0.8.0` default-ON APC on `1× RTX PRO 6000` (`subfp4 serve --coding-agent --ctx 262144`, `9,517,107` KV tokens / `36.3×` concurrency at `262K`), `5`-turn `180K` APC measured **`289.83×` TTFT speedup** (`48.64 s -> 0.168 s`, `99.98%` hit, `5/5` passkeys, `74.1 tok/s`, `err_flag = 0`), tight-KV eviction stress (`11.3×–14.3×` KV turnover) passed **`34/34` (`100%`)** on both `e8_k4v2` and `e8_k2v2_qjl`, full `AIME 24/25` (`N=60`, `c=16`, APC ON) matched **`52/60` (`86.67%`)** with `0` regression vs APC OFF, and the selected 24-problem AIME-24 regression subset scored **`22/24` (`91.67%`)** under the final `v0.8.0` dynamic-`mu` `e8_k4v2` kernel.

### Live fused `408`-task unsaturated suite & `RULER-18` (`1× RTX PRO 6000`)

Evaluated live through the serving engine (`T=0.0`, `reasoning_effort="medium"`, exact same-prompt paired comparisons across `N=408` tasks and `18` long-context RULER tasks at `64K/128K/250K`):

| Model (KV mode) | 250K peak (PRO 6000) | GPQA Diamond (`198`) | AIME 24/25 (`60`) | LiveCodeBench v6 (`150`) | 3-Bench Macro ± SE (`408`) | Paired `p` vs SubFP4 (`e8_k4v2`) | `RULER-18` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Dense BF16 (`BF16 KV`) | `57.82 GiB` | `88.38%` | `91.67%` | `81.33%` | `87.13% ± 1.77%` (`352`) | `2.04e-4` | `15/18` (`83.3%`) |
| Muse Meta NVFP4 (`BF16 KV`) | `20.60 GiB` | `83.84%` | `88.33%` | `81.33%` | `84.50% ± 1.95%` (`341`) | `0.022` | `18/18` (`100%`) |
| Muse `UD-IQ2_XXS` (`Q8_0 KV`) | `13.06 GiB` | `86.87%` | `88.33%` | `77.33%` | `84.18% ± 1.96%` (`341`) | `0.020` | `18/18` (`100%`) |
| Muse `Ora 2.5bpw` (`Q8_0 KV`) | `11.68 GiB` | `85.35%` | `86.67%` | `76.00%` | `82.67% ± 2.05%` (`335`) | `−2.24 ± 2.33 pp` (`[-6.80,+2.32]`, `p=0.134`) | `17/18` (`94.4%`) |
| **Muse SubFP4 (`e8_k4v2`)** | **`9.85 GiB`** | **`81.31%`** (`161`) | **`86.67%`** (`52`) | **`73.33%`** (`110`) | **`80.44% ± 2.11%`** (`323`) | — | **`14/18`** (`77.8%`) |
| Muse `ISTA IQ2_XS` (`Q8_0 KV`) | `11.62 GiB` | `81.82%` | `83.33%` | `73.33%` | `79.49% ± 2.20%` (`322`) | `+0.94 ± 2.15 pp` (`[-3.27,+5.16]`, `p=1.000`) | `17/18` (`94.4%`) |
| Muse SubFP4 `v0.6.2` (`e8_k4v2`) | `10.13 GiB` | `74.75%` | `70.00%` | `64.00%` | `69.58% ± 2.58%` (`286`) | `1.25e-5` | `12/18` (`66.7%`) |
| `Ternary-Bonsai-2.5 27B PTQ1_0` | `16.51 GiB` (`Q4_0 KV`) | `63.64%` | `63.33%` | `46.00%` | `57.66% ± 2.73%` (`233`) | `6.01e-19` | `18/18` (`100%`) |
| `Bonsai-27B Q1_0` | `9.68 GiB` (`Q4_0 KV`) | `32.83%` | `6.67%` | `23.33%` | `20.94% ± 1.93%` (`104`) | `1.02e-60` | `8/18` (`44.4%`) |

*(Note: vs `Ora 2.5bpw`, the paired 3-bench macro difference is `−2.24 ± 2.33 pp`, 95% CI `[-6.80, +2.32] pp`, `p = 0.134` — equivalence is unresolved; on `RULER-18`, SubFP4 scores `14/18` vs dense BF16 `15/18` (`p = 1.0`, `N = 18` unresolved) and trails `Ora`/`ISTA` (`17/18`) and `NVFP4`/`UD-IQ2_XXS` (`18/18`). Full breakdowns are in the [Muse-Glimmer-1.5-30B-SubFP4 model card](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4) and [technical report](https://thalientlabs.ai/research/subfp4).)*

## Decode vs prefill (standalone RTX 5090 NVFP4 comparison)

A standalone CUDA-graph benchmark compared a 52-layer SubFP4 30B model against measured `cuBLASLt NVFP4` on one RTX 5090 (`KV=512`, matching FP8 output heads):

| Workload | SubFP4 (tok/s) | NVFP4 (tok/s) | Faster engine |
|---|---:|---:|---|
| Decode, batch 1 | 126.0 | 63.0 | SubFP4 by 2.00× |
| Decode, batch 8 | 815.3 | 500.8 | SubFP4 by 1.63× |
| Decode, batch 32 | 2,303.8 | 1,826.6 | SubFP4 by 1.26× |
| Prefill, 2,048 tokens | 8,207 | 16,950 | NVFP4 by 2.07× |

## When to use SubFP4

- **Ultra-long contexts (`262K`–`1M`) and multi-turn coding agents on consumer & datacenter GPUs (`sm_80`–`sm_121a`).** Serve 30B-class models up to `1M` tokens inside a single `24 GB RTX 4090` (`12.56 GiB` active peak) or accelerate repetitive agent prefixes `300×`–`368×` with default-ON APC.
- **Standalone KV-cache capacity multiplication on unmodified models.** Drop `e8_k4v2` or `e8_k2v2_qjl` onto stock BF16/FP8 Hugging Face models (`HEAD_DIM ∈ {64, 128, 256}`) when KV pool capacity limits concurrency (`4.82×–6.08×` vs `BF16`, `2.41×–3.04×` vs `FP8`).
- **Memory-bandwidth-bound decode on Blackwell (`sm_120a` / `sm_103a` / `sm_121a`).** Single-stream and small-batch inference (`B=1..32`) where ~2-bit weights beat 4-bit NVFP4 on both VRAM and decode speed.

### When not to use it

- **Pre-Ampere GPUs (`< sm_80`).** Requires NVIDIA Ampere (`sm_80`) or newer; Turing/Volta are unsupported. Opt-in `W2A8` / `BiFP4` / `TriFP4` kernels remain Blackwell-only (`sm_103a`/`sm_120a`/`sm_121a`).
- **Unconstrained datacenter HBM where `BF16`/`FP8` KV already fits.** On `141 GB H200` at `c=8 × 64K` (`512K` active KV), hardware-native `FLASH_ATTN` (`BF16`/`FP8`) runs `3.7×`–`5.2×` faster (`133–183` agg tok/s) than sub-4-bit KV codecs.
- **Compute-bound prefill.** Native `cuBLASLt NVFP4` is 2.07× faster on dense `pp2048` prefill (`16,950` vs `8,207 tok/s` on RTX 5090).

### Tested limits

- **Live silicon certified in `v0.8.0`:** `RTX 4090` (`sm_89`), `NVIDIA H200` (`sm_90`), and `RTX PRO 6000` (`sm_120a`). `sm_80`, `sm_86`, `sm_100a`, `sm_103a`, and `sm_121a` (`DGX Spark`) are verified `0`-spill across `34/34` `nvcc 13.2` cross-arch builds and CPU contract tests; direct physical `12 GB`/`16 GB` consumer card runs on `v0.8.0` are pending.
- **Text-only serving.** Only `--language-model-only` was verified for multimodal checkpoints; vision tower inference remains untested.
- **vLLM version pin.** Serving was verified with `vLLM 0.36.0` (`vllm/vllm-openai:v0.36.0`).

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

## Verification

All **`133/133`** `v0.8.0` multi-arch CUDA kernels (`54` universal `HEAD_DIM ∈ {64, 128, 256}` `E8-KV` kernels in `subfp4_e8_kv_sm120.cu` + `51` mixed-codec kernels in `subfp4_mixed_sm120.cu` + `28` legacy scale4/Q8/NVFP4 kernels) compile with **0 register spills and `0 B` stack** across `sm_80`–`sm_121a` (`34/34` `nvcc 13.2` cross-arch matrix + native `133/133` verification on `RTX 4090` `sm_89` and `H200` `sm_90`). Run the **`30/30` Z3 SMT formal proofs** (`30/30` injected bugs caught) and CPU `pytest` suite (`83/83` on Linux CI) from the repository root:

```bash
pip install -e ".[proofs,dev]"
python -m subfp4.z3_proofs --no-save
pytest tests/ -v
```

## Custom deployments & contact

For teams deploying long-context inference across NVIDIA `Ampere`, `Ada`, `Hopper`, and `Blackwell` (`RTX 4090` / `H100` / `H200` / `RTX PRO 6000` / `B200` / `B300` / `DGX Spark`) or looking for custom model compression and `E8-KV` integration, reach out at [thalientlabs.ai/#contact](https://thalientlabs.ai/#contact) (`hi@thalientlabs.ai`).

## License, prior work and citation

`subfp4` is licensed under the [Apache-2.0 License](LICENSE) (Thalient Labs). `Muse-Glimmer-1.5-30B-SubFP4` retains its upstream Apache-2.0 license and Meta's `USAGE_POLICY.md`.

SubFP4 builds on QuIP#, QTIP, NestQuant, and E8-QAT.

```bibtex
@misc{thalient2026subfp4,
  title  = {SubFP4: 2-Bit E8 Lattice Quantization Directly Inside NVIDIA Blackwell NVFP4 Tensor Cores},
  author = {Thalient Labs},
  year   = {2026},
  url    = {https://thalientlabs.ai/research/subfp4}
}
```
