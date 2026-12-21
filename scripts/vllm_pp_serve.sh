#!/usr/bin/env bash
# Stock vLLM 0.35.0 (no custom code) serving Qwen3-30B-A3B BF16 with pipeline parallelism across the two nodes,
# launched through a Ray cluster: PP rank 0 = RTX 3090 Ti (layers 0..L-1, API server on :8000),
# PP rank 1 = DGX Spark (layers L..47 + lm_head).
#
#   3090$  scripts/vllm_pp_serve.sh head      # start the Ray head
#   spark$ scripts/vllm_pp_serve.sh worker    # join the Spark
#   3090$  scripts/vllm_pp_serve.sh serve     # one vllm serve for both nodes (Ctrl-C / kill to stop)
#   both:  scripts/vllm_pp_serve.sh stop      # ray stop
#
# All machine-specific values (IPs, NIC and RDMA device names, env paths, model path) come from config/cluster.env.
# Ray needs the same token on both nodes: `ray get-auth-token --generate` on the head, then copy
# ~/.ray/auth_token to node B (mode 600). Not stored in this repo. See docs/SETUP_FROM_SCRATCH.md.
#
# Network: Ray copies every NCCL_* / VLLM_* variable from the head to all workers, so NIC settings must be valid on
# both nodes. Each list below names both nodes' devices; every node matches only its own.
#
# L defaults to 16: vLLM keeps a 1 GiB safety margin plus the activation peak free on each GPU. With 18 or 17
# layers (21.5 / 20.4 GiB of weights) the 3090 Ti has no room left for an 8448-token KV cache.
#
# Remaining non-default flags, each forced by a root cause outside this repo:
#   --attention-backend FLASHINFER  PyPI vLLM 0.35 is built with CUDA 13.2. Its FA2 has only sm_80 SASS. Driver
#                                   580 (CUDA 13.0) on the Spark cannot JIT 13.2 PTX for sm_121.
#                                   Root fix: a driver that supports CUDA 13.2 on the Spark.
#   --moe-backend triton --disable-flashinfer-autotune
#                                   vLLM decides per GPU whether to run a FlashInfer autotune made of dummy forward
#                                   passes (sm_121 yes, sm_86 no). With PP the ranks then deadlock.
#                                   Root fix: an upstream vLLM change so the decision is the same on all ranks.
# GPUDirect RDMA is explicitly off (spec: the Spark has no GPUDirect), so NCCL stages through host memory.
set -euo pipefail
source "$(dirname "$0")/cluster.sh"
ROLE=${1:?head|worker|serve|stop}
L=${L:-16}
# PREFIX_CACHE=1 turns on vLLM's automatic prefix caching and reports cached prompt tokens in the API usage
# (docs/performance_report.md §4.6). Default 0 = the configuration of all other benchmarks.
if [ "${PREFIX_CACHE:-0}" = 1 ]; then CACHE_ARGS=(--enable-prefix-caching --enable-prompt-tokens-details)
else CACHE_ARGS=(--no-enable-prefix-caching); fi
MODEL=$(expand_home "$VLLM_MODEL_PATH")
case "$(hostname -I)" in
  *"$NODE_A_IP"*) NODE_IP=$NODE_A_IP; export GLOO_SOCKET_IFNAME=$NODE_A_IF; BIN=$(expand_home "$NODE_A_VLLM035_BIN") ;;
  *"$NODE_B_IP"*) NODE_IP=$NODE_B_IP; export GLOO_SOCKET_IFNAME=$NODE_B_IF; BIN=$(expand_home "$NODE_B_VLLM035_BIN") ;;
  *) echo "this host has neither $NODE_A_IP nor $NODE_B_IP (config/cluster.env)" >&2; exit 1 ;;
esac

export NCCL_IB_HCA="=$NODE_A_RDMA_DEV:1,$NODE_B_RDMA_DEV:1"   # port 1 of each node's NIC
export NCCL_SOCKET_IFNAME="$NODE_A_IF,$NODE_B_IF"
export NCCL_IB_GID_INDEX=$RDMA_GID
export NCCL_NET_GDR_LEVEL=LOC NCCL_DMABUF_ENABLE=0
export NCCL_DEBUG=${NCCL_DEBUG:-INFO} NCCL_DEBUG_SUBSYS=INIT,NET
export MAX_JOBS=${MAX_JOBS:-6}   # FlashInfer JIT builds on node B: uncapped, they exhausted its unified 121 GB once
# 4 GB object store: Ray's default (30 % of RAM) would come out of the Spark's unified GPU memory.
RAY_ARGS=(--node-ip-address="$NODE_IP" --num-gpus=1 --object-store-memory=4000000000 --disable-usage-stats)

case "$ROLE" in
  head)   exec "$BIN/ray" start --head --port=6379 "${RAY_ARGS[@]}" ;;
  worker) exec "$BIN/ray" start --address="$NODE_A_IP:6379" "${RAY_ARGS[@]}" ;;
  stop)   exec "$BIN/ray" stop ;;
  serve)
    export VLLM_PP_LAYER_PARTITION="$L,$((48 - L))"
    exec "$BIN/vllm" serve "$MODEL" --served-model-name qwen3moe --dtype bfloat16 --max-model-len 8448 \
      --pipeline-parallel-size 2 --distributed-executor-backend ray \
      "${CACHE_ARGS[@]}" --max-num-seqs 4 --seed 42 \
      --attention-backend FLASHINFER --moe-backend triton --disable-flashinfer-autotune ${EXTRA:-} ;;
  *) echo "unknown role $ROLE" >&2; exit 2 ;;
esac
