# SubFP4

SubFP4 is an Apache-2.0 vLLM plugin and PyTorch CUDA kernel library for NVIDIA Blackwell. It compresses weights to ~2 bits and KV caches to ~3 bits so the GPU reads less data for each generated token.

[Quickstart](#quickstart) · [How it works](#how-it-works) · [When to use](#when-to-use-subfp4) · [Reference checkpoint](#reference-checkpoint) · [Technical report](https://thalientlabs.ai/research/subfp4)

## Why SubFP4

| Metric | Results |
|---|---|
| **Weights and peak VRAM** | **2.0625–2.125 bits/weight** including scales: **2.12×–2.18× smaller** than 4-bit NVFP4 (`4.50 bpw`) and **7.53×–7.76× smaller** than BF16.<br>Live vLLM serving of Muse 30B SubFP4 at 250K reduced total peak VRAM **5.7× (82.5%)** vs dense BF16 (`10.13 GiB` vs `57.82 GiB`). |
| **Decode on GDDR7** (`sm_120a`) | **Live vLLM serving** · **3.20× faster** decode at 250K vs dense BF16 (`77.75` vs `24.32 tok/s`).<br>**Standalone RTX 5090 benchmark** · Up to **2.00× faster** 30B decode vs measured `cuBLASLt NVFP4` at `B=1`, `1.63×` at `B=8`, and `1.26×` at `B=32`.<br>**Dense GEMV/GEMM kernel benchmark** · **1.47×–2.31× faster** than measured `cuBLASLt NVFP4` on `28672×8192` GEMV/GEMM at `B=1..32`.<br>These gains apply to memory-bandwidth-bound decode; `cuBLASLt NVFP4` leads on compute-bound `pp2048` prefill. |
| **KV cache (`E8-KV`)** | **4.3×–5.1× smaller** total Muse KV cache at 262K (`0.835 GB` with `e8_k4v2` or `0.699 GB` with `e8_k2v2_qjl` vs `3.57 GB` BF16). Global layers alone shrink `4.8×–6.1×`.<br>Isolated `sm_120a` FlashDecoding with `e8_k4v2` ran **3.36×–4.40× faster** than PyTorch BF16 SDPA. |
| **Energy and power** | **Live vLLM serving** · **70.7% lower** decode energy at 250K vs dense BF16 (`4,754` vs `16,239 mJ/tok`).<br>**Standalone RTX 5090 benchmark** · **1.68× lower** decode energy at `B=1` vs `cuBLASLt NVFP4` (`3,718` vs `6,250 mJ/tok`).<br>**NVIDIA B300 MoE kernel benchmark** · Up to **348 W lower** board draw vs fused BF16 at `B=128`. |
| **Hardware and verification** | NVIDIA Blackwell (`sm_120a`, `sm_103a`). `196/196` production `sm_120a` CUDA kernels compiled with zero register spills (`nvcc 13.2`), `22` CPU Z3/NumPy checks, `18` Linux `pytest` tests. [Apache-2.0](LICENSE). |

## How it works

1. Each 16-bit E8 lattice code (`E8-E2M1-1KB-RM13`) encodes eight quantized weights whose coordinates land directly on Blackwell's native `E2M1` FP4 grid.
2. Kernels unpack codes in registers through a 2 KB shared-memory lookup table, fuse the online `RHT_128` rotation, and feed Blackwell FP4 Tensor Cores directly (`mma.sync` / `tcgen05`).
3. Dequantized weights are never materialized in VRAM, roughly halving GDDR7 weight reads compared with 4-bit NVFP4.
4. `E8-KV` applies the same E8 lattice compression to global attention layers while keeping sliding-window layers in BF16.

## Quickstart

### Install

Run inside `vllm/vllm-openai:v0.36.0` with GPU access (CUDA 13.2, PyTorch 2.14.0+cu132). Pin vLLM to `0.36.0` because newer builds may change `sm_120a` KV cache defaults.

```bash
pip install --no-deps "subfp4==0.6.1"
subfp4 verify --deep ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4
```

### Serve Muse 30B SubFP4

This text-only configuration serves one request at a time through 250K context on Blackwell (verified on both a 16 GB RTX 5070 Ti desktop and a 96 GB RTX PRO 6000):

```bash
VLLM_KV_CACHE_LAYOUT=HND SUBFP4_CPU_EMBED=1 \
vllm serve ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 \
  --quantization subfp4_e8 --dtype bfloat16 --language-model-only \
  --kv-cache-dtype e8_k4v2 --kv-cache-dtype-skip-layers sliding_window \
  --block-size 128 --attention-backend TRITON_ATTN \
  --gpu-memory-utilization 0.80 --kv-cache-memory-bytes 1000000000 \
  --max-model-len 262144 --max-num-seqs 1 --max-num-batched-tokens 512 \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2]}' \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser muse --reasoning-parser muse \
  --port 8000
```

Pass `--gpu-memory-utilization 0.80` on 16 GB desktop cards so vLLM's default `0.92` startup check does not trip over desktop compositor VRAM (`--kv-cache-memory-bytes` still sizes the KV pool directly to `282,800` tokens). For a smaller cache (`9.997 GiB` active peak on RTX PRO 6000, `9.79 GiB` active decode peak on RTX 5070 Ti), change `--kv-cache-dtype` to `e8_k2v2_qjl` and `--kv-cache-memory-bytes` to `840000000`.

## Reference checkpoint

**[ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4)**

Measured in text-only mode on one RTX PRO 6000 (`vLLM 0.36.0`, verified `subfp4==0.6.0` wheel; `0.6.1` is a metadata/README-only patch with identical kernels) after a 249,669-token prompt:

| Configuration | Decode (tok/s) | Active peak | Decode energy (mJ/tok) |
|---|---:|---:|---:|
| Dense BF16 | 24.32 | 57.82 GiB | 16,239 |
| SubFP4 + `e8_k4v2` | 77.75 | 10.13 GiB | 4,754 |
| SubFP4 + `e8_k2v2_qjl` | 66.87 | 9.997 GiB | 5,044 |

Time to first token on RTX PRO 6000 was `116.7 s` with `e8_k4v2` (`9.91 GiB` cold peak) and `133.6 s` with `e8_k2v2_qjl` (`9.78 GiB` cold peak). Both passed 7/7 API checks, 12/12 native OpenAI tool calls, and 3/3 retrieval checks through 250K.

On a physical consumer **16 GB RTX 5070 Ti** (Windows 11 + Docker Desktop WSL2, public PyPI `subfp4==0.6.1`, `--gpu-memory-utilization 0.80`), `e8_k4v2` decoded at **63.22 tok/s** short / **57.55 tok/s** at 250K (`9.67 GiB` cold peak, **9.94 GiB** active 250K decode peak with `5.68 GiB` free, `3,770 mJ/tok`), and `e8_k2v2_qjl` decoded at **56.94 tok/s** short / **50.98 tok/s** at 250K (**9.79 GiB** active 250K decode peak with `5.83 GiB` free, `4,150 mJ/tok`); both passed 7/7 API, 12/12 tools, and 3/3 retrieval checks through 250K.

Across 6 standard benchmarks (HumanEval+, GSM8K, MATH-500, MMLU-Pro, IFEval, and prompt-JSON tool calling; 796 tasks evaluated by dequantizing the deployed weights and output head to BF16 separately from live serving), Muse 30B SubFP4 averaged 86.42% vs 89.26% for dense BF16 (`HumanEval+` 91.46% vs 92.07%; largest gap on `MMLU-Pro`, 75.0% vs 83.0%). See the [Muse model card](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4) and [technical report](https://thalientlabs.ai/research/subfp4) for full architecture details, per-layer formats, and competitor tables.

## Decode vs prefill (standalone RTX 5090 NVFP4 comparison)

A standalone CUDA-graph benchmark compared a 52-layer SubFP4 30B model against measured `cuBLASLt NVFP4` on one RTX 5090 (`KV=512`, matching FP8 output heads):

| Workload | SubFP4 (tok/s) | NVFP4 (tok/s) | Faster engine |
|---|---:|---:|---|
| Decode, batch 1 | 126.0 | 63.0 | SubFP4 by 2.00× |
| Decode, batch 8 | 815.3 | 500.8 | SubFP4 by 1.63× |
| Decode, batch 32 | 2,303.8 | 1,826.6 | SubFP4 by 1.26× |
| Prefill, 2,048 tokens | 8,207 | 16,950 | NVFP4 by 2.07× |

The dense (`28672×8192`) and NVIDIA B300 MoE kernel numbers in the summary table measure individual kernels or layers separately from live vLLM serving; see the [technical report](https://thalientlabs.ai/research/subfp4) for complete curves.

## When to use SubFP4

- **Small-batch decode on Blackwell GDDR7.** Memory-bandwidth-bound inference (`B=1..32`) on RTX 5090 or RTX PRO 6000 (`sm_120a`), where halving weight bytes beats 4-bit NVFP4.
- **Long contexts under tight VRAM.** Use `E8-KV` when global KV cache size limits how much context fits on GPU.
- **Single-GPU capacity.** Use SubFP4 when 4-bit weights exceed one GPU's VRAM, including on NVIDIA B300 (`sm_103a`).

### When not to use it

- **Non-Blackwell GPUs.** Requires Blackwell `sm_120a` or `sm_103a`. B200 (`sm_100a`) dispatch is experimental and unqualified; Hopper, Ada, and Ampere are unsupported.
- **Compute-bound prefill.** Native `cuBLASLt NVFP4` is 2.07× faster on dense `pp2048` prefill (`16,950` vs `8,207 tok/s` on RTX 5090).
- **B300 workloads that already fit in 4-bit.** On NVIDIA B300 (`8.0 TB/s` HBM3e), register unpacking hits an ALU ceiling near `2.0 TB/s` in MoE kernel benchmarks, trailing an analytical 75%-BW `tcgen05` NVFP4 roofline when 4-bit fits.
- **16 GB+ GPUs where 2.5 bpw GGUFs fit with FP16 KV.** At 250K on RTX PRO 6000, higher-bitrate 2.5 bpw GGUFs with `FP16 KV` (`~13.0 GiB` peak) decoded faster (`88–91 tok/s`, though prefill was slower at `~185 s`) and scored higher on multi-file DeepSWE tasks.

### Tested limits

- **Physical 12 GB cards remain untested.** Verified on a physical 16 GB consumer desktop card (RTX 5070 Ti) and a 96 GB RTX PRO 6000; physical 12 GB cards (e.g. RTX 5070) have not been tested directly.
- **Text-only serving.** Only `--language-model-only` was verified; multimodal vision inference remains untested.
- **vLLM version pin.** Serving was verified with `vLLM 0.36.0`; newer upstream builds may change `sm_120a` KV cache defaults.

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

All 196 production `sm_120a` CUDA kernels compiled with zero register spills and 0 B stack allocation under `nvcc 13.2`. Run the 22 CPU Z3/NumPy invariant checks and 18 Linux `pytest` tests from the repository root:

```bash
pip install -e ".[proofs,dev]"
python -m subfp4.z3_proofs --no-save
pytest tests/ -v
```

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
