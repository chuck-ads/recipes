# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe (requires `kindlingai/tessera` `main` `c834e68b+`, including PRs #1858 MTP, #1869 MXFP8 TC grouped prefill, #1870 MXFP8 warp-cooperative picked decode + fused down/mix, and #1871 3D MXFP8 MoE repacking).
- Zero environment variables required: load-time MXFP8 repacking of 2D dense linears and 3D routed MoE experts, fused SwiGLU and down+mix MXFP8 decode, TC grouped MXFP8 prefill, stateful DeltaNet prefix reuse, native Qwen4 MTP, and sharded PLE mmap loading are all built in.
- Keep `Qwen/Qwen4-35B-A3B` BF16 + `--weight-dtype mxfp8` + `--dtype :operand=bf16` + `2M` FP8 KV (`--kv-cache-tokens 2097152 --slots 8 --max-batch-rows 1024 --reuse-prefix`) synchronized with `kindling.json` and `recipe.toml`.
- Uses only `67 GiB` (`72 GiB` with `--mtp 5`) of `123 GiB` usable unified RAM on DGX Spark, leaving `51–56 GiB` free for OS + mmap PLE n-gram page cache.
