# Qwen4-35B-A3B on 1× DGX Spark (Tessera · MXFP8 + MTP)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed from NVMe / unified RAM page cache), native BF16 vision tower (3D M-RoPE), native MTP speculative drafter, and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** from official BF16 weights with load-time **MXFP8 repacking of both dense linears and all 256 routed 3D MoE experts**, **2M (`2× 1M`) pooled FP8 KV** (`8` slots), stateful prefix reuse, and optional native **MTP-5 adaptive speculative decoding** using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured 2026-12-04 on 1× NVIDIA DGX Spark (GB10, 128 GB unified / 123 GiB usable, `sm_121a`, local NVMe) using `bench.py --effort off --prefill-sizes 8192,32768` on `kindlingai/tessera` `main` (`c834e68b`):

### Default (`2M` FP8 KV + Prefix Reuse, `RESULT: PASS`)
- **Decode (`C=1`):** **`51.1 tok/s`** code, **`49.2 tok/s`** prose, **`52.4 tok/s`** structured, **`53.4 tok/s`** counting (`194–206 ms` TTFT).
- **Continuous-Batched Concurrency (`0` failed):** **`50.9 tok/s`** (`C=1`), **`55.5 tok/s`** (`C=2`), **`98.6 tok/s`** (`C=4`), **`130.2 tok/s`** (`C=8`, `650 ms` p50 / `720 ms` p90 TTFT, `16.8 tok/s` per stream).
- **Cold & Cached Prefill:** **`1,748 tok/s`** at 8K (`4.69 s` cold / **`0.19 s`** cached, `39.3 tok/s` decode after), **`1,983 tok/s`** at 32K (`16.54 s` cold / **`0.23 s`** cached, `27.9 tok/s` decode after).
- **Memory & Verification:** **`67 / 123 GiB`** unified RAM (**`56 GiB` available** — `31 GiB` lighter than BF16 MoE, leaving generous page cache headroom for the 38.2 GiB mmap PLE table) with full **`2M` (`2,097,152`) FP8 KV** (`8` slots) + vision-bf16 loaded; **128K Needle PASS (`131,198` tok)**, **Count-200 PASS (3/3)**, **Stateful Prefix Cache PASS (`446/447`)**, **`0` suspect**. *(The identical `c834e68b` 3D MXFP8 weight path scores **97.6% GSM8K (`244/250`)** and **92.1% HumanEval (`151/164`)** — matching BF16.)*

### Optional Native MTP-5 Adaptive (`--mtp 5 --spec-adaptive`, `2M` FP8 KV)
- **Decode (`C=1`):** **`74.3 tok/s`** code (`+45%` vs non-MTP, `+74%` vs BF16 MoE), **`56.8 tok/s`** prose, **`75.9 tok/s`** structured, **`75.3 tok/s`** counting (`170–190 ms` TTFT).
- **Concurrency:** **`60.5 tok/s`** (`C=1`), **`94.3 tok/s`** (`C=2`), **`109.9 tok/s`** (`C=4`), **`131.0 tok/s`** (`C=8`, `20.7 tok/s` per stream).
- **Prefill & Memory:** `8K: 1,728 tok/s` (`44.1 tok/s` decode after), `32K: 1,927 tok/s` (`33.7 tok/s` decode after); **`72 / 123 GiB`** unified RAM (**`51 GiB` free**); **128K Needle PASS (`131,008` tok)**, **Count-200 PASS (3/3)**. *(Prefix reuse is currently disabled when `--mtp` is active.)*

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
  --kv-cache-tokens 2097152 \
  --slots 8 \
  --max-batch-rows 1024 \
  --reuse-prefix \
  --served-model-name qwen4-35b-a3b
```

For maximum single-stream and low-concurrency speed (`74–76 tok/s` code/structured/counting), add `--mtp 5 --spec-adaptive`.

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** (`sm_121a`)
- **~115 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`, including the 38.2 GiB mmap-backed sharded PLE table)
- **Tessera** (`kindlingai/tessera` `main` `c834e68b+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears, LM head, AND all 256 routed 3D MoE experts (`-31 GiB` RAM vs BF16 MoE) |
| `--dtype` | `:operand=bf16` | BF16 Blackwell Tensor Core activations (TC MXFP8 grouped MoE prefill + BF16 TC QSA block scoring) |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`~10 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `2097152` | `2× 1M` pooled FP8 KV capacity leaving `~56 GiB` unified RAM free (`~51 GiB` with `--mtp 5`) for OS + PLE page cache |
| `--slots` | `8` | 8 concurrent continuous-batched slots |
| `--max-batch-rows` | `1024` | Prefill chunk size matching optimal grouped MXFP8 MoE throughput |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`0.23 s` cached 32K TTFT) |
| `--mtp 5 --spec-adaptive` | optional | Native Qwen4 MTP speculative decoding (`74.3 tok/s` code, `75.9` structured, `75.3` counting) |

## Other sizes

- Running on a 96 GB workstation GPU? See the [1× RTX PRO 6000 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md) (`4M` FP8 KV, `161.3–163.1 tok/s` non-MTP, `651.6 tok/s` at `C=8`, `274.1 tok/s` with MTP-5).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`c834e68b89f79d3994cf5d6356d128ab3beb1d4b`, includes PRs [#1858](https://github.com/kindlingai/tessera/pull/1858), [#1869](https://github.com/kindlingai/tessera/pull/1869), [#1870](https://github.com/kindlingai/tessera/pull/1870), [#1871](https://github.com/kindlingai/tessera/pull/1871))
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
