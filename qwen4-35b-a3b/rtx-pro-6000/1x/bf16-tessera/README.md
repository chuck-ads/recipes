# Qwen4-35B-A3B on 1× RTX PRO 6000 Blackwell (Tessera · MXFP8 + MTP)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed in host RAM / NVMe), native BF16 vision tower (3D M-RoPE), native MTP speculative drafter, and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** from official BF16 weights with load-time **MXFP8 repacking of both dense linears and all 256 routed 3D MoE experts**, **4M pooled FP8 KV** (`8` slots), stateful prefix reuse, and optional native **MTP-5 adaptive speculative decoding** using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured 2026-12-04 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120a`, 128 GB host RAM, local NVMe) using `bench.py --effort off` on `kindlingai/tessera` `main` (`c834e68b`):

### Default (`4M` FP8 KV + Prefix Reuse, `RESULT: PASS`)
- **Decode (`C=1`, warm PLE page cache):** **`161.3 tok/s`** code, **`156.4 tok/s`** prose, **`163.1 tok/s`** structured, **`162.1 tok/s`** counting (`55–56 ms` TTFT, `0–1%` spread).
- **Continuous-Batched Concurrency (`0` failed):** **`160.5 tok/s`** (`C=1`), **`135.3 tok/s`** (`C=2`), **`422.4 tok/s`** (`C=4`), **`651.6 tok/s`** (`C=8`, `221 ms` p50 / `246 ms` p90 TTFT, `83.5 tok/s` per stream).
- **Cold & Cached Prefill:** **`6,418 tok/s`** at 8K (`1.28 s` cold / **`0.06 s`** cached), **`7,653 tok/s`** at 32K (`4.28 s` cold / **`0.08 s`** cached), **`7,571 tok/s`** at 128K (`17.30 s` cold / **`0.18 s`** cached); post-prefill decode **`122.8 / 93.4 / 48.5 tok/s`**.
- **Memory & Headroom:** **`83.3 / 95.04 GiB`** live VRAM (**`14.0 GiB`** free headroom) with **`4M` (`4,194,304`) FP8 KV** (`8` slots) + vision-bf16 loaded.
- **Quality & Correctness:** **GSM8K `97.6%` (`244/250`)**, **HumanEval `92.1%` (`151/164` — identical to BF16)**, **128K Needle PASS (`131,277` tok)**, **Count-200 PASS (3/3)**, **Stateful Prefix Cache PASS (`448/449`)**, **`0` suspect**.

### Optional Native MTP-5 Adaptive (`--mtp 5 --spec-adaptive`, `3M` FP8 KV)
- **Decode (`C=1`):** **`274.1 tok/s`** code (`3.6 ms/tok`), **`162.1 tok/s`** prose, **`249.4 tok/s`** structured, **`274.4 tok/s`** counting (`50–51 ms` TTFT).
- **Concurrency:** **`209.4 tok/s`** (`C=1`), **`353.5 tok/s`** (`C=2`), **`464.2 tok/s`** (`C=4`), **`591.7 tok/s`** (`C=8`, `99.3 tok/s` per stream).
- **Prefill & Long-Context Decode:** `32K: 7,500 tok/s` (`90.1 tok/s` decode after), `128K: 7,245 tok/s` (`58.0 tok/s` decode after); **`77.8–78.7 GiB`** VRAM (**`18.5–19.5 GiB`** free); **128K Needle PASS (`130,946` tok)**, **Count-200 PASS (3/3)**. *(Prefix reuse is currently disabled when `--mtp` is active.)*

## Quickstart

1. Install **Tessera** (`kindlingai/tessera` `main` `c834e68b+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Download the pinned BF16 weights ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)):

```bash
hf download Qwen/Qwen4-35B-A3B \
  --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb \
  --local-dir ./Qwen4-35B-A3B
```

3. Start the OpenAI-compatible server (or pass `--recipe . --model ./Qwen4-35B-A3B`):

```bash
tesserax --model ./Qwen4-35B-A3B serve \
  --host 0.0.0.0 --port 8100 \
  --weight-dtype mxfp8 \
  --dtype :operand=bf16 \
  --kv-dtype fp8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 4194304 \
  --slots 8 \
  --max-batch-rows 1024 \
  --reuse-prefix \
  --served-model-name qwen4-35b-a3b
```

For maximum single-stream / low-batch speed (`274 tok/s` code), add `--mtp 5 --spec-adaptive` (with `--kv-cache-tokens 3145728`).

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120a`)
- **~64–128 GB** host RAM + local NVMe (the 38.2 GiB sharded PLE n-gram table is mmap-backed from disk into host page cache; warm host RAM eliminates NVMe page-fault variance during decode)
- **~115 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`)
- **Tessera** (`kindlingai/tessera` `main` `c834e68b+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears, LM head, AND all 256 routed 3D MoE experts (`-31 GiB` VRAM vs BF16 MoE) |
| `--dtype` | `:operand=bf16` | BF16 Blackwell Tensor Core activations (TC MXFP8 grouped MoE prefill + BF16 TC QSA block scoring) |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`~10 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `4194304` | `4M` (`4× 1M`) pooled FP8 KV capacity leaving `~14.0 GiB` free VRAM headroom (`3145728` with `--mtp 5`) |
| `--slots` | `8` | 8 concurrent continuous-batched slots |
| `--max-batch-rows` | `1024` | Prefill chunk size matching optimal grouped MXFP8 MoE throughput |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`0.18 s` cached 128K TTFT) |
| `--mtp 5 --spec-adaptive` | optional | Native Qwen4 MTP speculative decoding (`274.1 tok/s` code, `274.4` counting, `249.4` structured) |

## Other sizes

- Running on a DGX Spark (128 GB unified memory)? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/bf16-tessera/README.md) (`2× 1M` FP8 KV, `51.1–53.4 tok/s` non-MTP, `74.3–75.9 tok/s` with MTP-5, `67–72 GiB` RAM).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`c834e68b89f79d3994cf5d6356d128ab3beb1d4b`, includes PRs [#1858](https://github.com/kindlingai/tessera/pull/1858), [#1869](https://github.com/kindlingai/tessera/pull/1869), [#1870](https://github.com/kindlingai/tessera/pull/1870), [#1871](https://github.com/kindlingai/tessera/pull/1871))
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
