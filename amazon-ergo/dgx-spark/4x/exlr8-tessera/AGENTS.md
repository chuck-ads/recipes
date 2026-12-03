# Agent Notes

- Native Tessera (`tesserax`) TP=4 recipe for four NVIDIA DGX Sparks over RoCEv2. Use Tessera `origin/main` at `f70689a9548c8182112e49dd3a032c2f03015a3c`.
- The pinned Hugging Face revision includes the drafter. Use `--draft auto`; do not add a separate drafter repository or path.
- The published stock configuration is `--moe ep --sums arx --draft auto --kv-dtype fp8 --context-length 65536 --slots 32` with no custom environment variables.
- Keep the README, kindling.json and generated docs/card.png synchronized; regenerate with `python3 tools/card.py amazon-ergo/dgx-spark/4x/exlr8-tessera`.
