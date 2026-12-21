#!/usr/bin/env bash
# Stock vLLM 0.35 on node B (DGX Spark) only: the single-node comparison for the PP results.
# Run ON NODE B from the repo root, e.g. from node A:  on_b "nohup scripts/vllm_single_serve.sh > /tmp/vllm_b_only.log 2>&1 &"
# PREFIX_CACHE=1 turns on automatic prefix caching (as in scripts/vllm_pp_serve.sh). Flags match
# results/vllm035_spark_only.csv except GPU_UTIL: 0.5 (61 GB) left only 0.09 GiB of KV after the 57 GB of weights in a
# later session, below the 0.77 GiB one 8448-token request needs; 0.6 (73 GB) still leaves ~48 GB to the OS. At batch 1
# this changes KV capacity only. --attention-backend FLASHINFER for the same reason as in vllm_pp_serve.sh.
set -euo pipefail
source "$(dirname "$0")/cluster.sh"
if [ "${PREFIX_CACHE:-0}" = 1 ]; then CACHE_ARGS=(--enable-prefix-caching --enable-prompt-tokens-details)
else CACHE_ARGS=(--no-enable-prefix-caching); fi
export MAX_JOBS=${MAX_JOBS:-6}
exec "$(expand_home "$NODE_B_VLLM035_BIN")/vllm" serve "$(expand_home "$VLLM_MODEL_PATH")" --served-model-name qwen3moe \
  --dtype bfloat16 --max-model-len 8448 "${CACHE_ARGS[@]}" --max-num-seqs 4 --seed 42 --max-num-batched-tokens 8448 \
  --gpu-memory-utilization "${GPU_UTIL:-0.6}" --attention-backend FLASHINFER --host "$NODE_B_IP" --port 8000 ${EXTRA:-}
