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
# Ray needs the same token on both nodes: `ray get-auth-token --generate` on the head, then copy
# ~/.ray/auth_token to the Spark (mode 600). Not stored in this repo.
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
ROLE=${1:?head|worker|serve|stop}
L=${L:-16}
MODEL=${MODEL:-$HOME/models/Qwen3-30B-A3B-Instruct-2507}
if [ -x "$HOME/anaconda3/envs/vllm035/bin/vllm" ]; then BIN=$HOME/anaconda3/envs/vllm035/bin; else BIN=$HOME/miniconda3/envs/vllm035/bin; fi
BIN=${VLLM_ENV_BIN:-$BIN}
HEAD_IP=10.10.10.1

export NCCL_IB_HCA="=mlx5_0:1,rocep1s0f0:1"                 # 3090 Ti CX-5 port 1, Spark CX-7 port 1
export NCCL_SOCKET_IFNAME=enp12s0f0np0,enp1s0f0np0
export NCCL_NET_GDR_LEVEL=LOC NCCL_DMABUF_ENABLE=0
export NCCL_DEBUG=${NCCL_DEBUG:-INFO} NCCL_DEBUG_SUBSYS=INIT,NET
export MAX_JOBS=${MAX_JOBS:-6}   # FlashInfer JIT builds on the Spark: uncapped, they exhausted its unified 121 GB once
# GLOO_SOCKET_IFNAME is not copied by Ray: set per node in the raylet environment.
case "$(hostname -I)" in *10.10.10.1*) export GLOO_SOCKET_IFNAME=enp12s0f0np0 NODE_IP=10.10.10.1 ;;
                         *10.10.10.2*) export GLOO_SOCKET_IFNAME=enp1s0f0np0 NODE_IP=10.10.10.2 ;; esac
# 4 GB object store: Ray's default (30 % of RAM) would come out of the Spark's unified GPU memory.
RAY_ARGS=(--node-ip-address="$NODE_IP" --num-gpus=1 --object-store-memory=4000000000 --disable-usage-stats)

case "$ROLE" in
  head)   exec "$BIN/ray" start --head --port=6379 "${RAY_ARGS[@]}" ;;
  worker) exec "$BIN/ray" start --address=$HEAD_IP:6379 "${RAY_ARGS[@]}" ;;
  stop)   exec "$BIN/ray" stop ;;
  serve)
    export VLLM_PP_LAYER_PARTITION="$L,$((48 - L))"
    exec "$BIN/vllm" serve "$MODEL" --served-model-name qwen3moe --dtype bfloat16 --max-model-len 8448 \
      --pipeline-parallel-size 2 --distributed-executor-backend ray \
      --no-enable-prefix-caching --max-num-seqs 4 --seed 42 \
      --attention-backend FLASHINFER --moe-backend triton --disable-flashinfer-autotune ${EXTRA:-} ;;
  *) echo "unknown role $ROLE" >&2; exit 2 ;;
esac
