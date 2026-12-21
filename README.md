# BF16 Qwen3-30B-A3B: Split Prefill on an RTX 3090 Ti, Decode on a DGX Spark, KV over RoCEv2 RDMA

**Status:**
- All phases (0–5) are implemented, validated and benchmarked.
- Follow-up: the same layer split runs on **stock vLLM 0.35.0** (pipeline parallel over Ray), measured against our runtime.

The model is `Qwen/Qwen3-30B-A3B-Instruct-2507` @ `0d7cf239…`. Weights and KV cache are BF16 end to end, with no quantization anywhere.

## Architecture in one paragraph

The BF16 model (56.9 GiB) doesn't fit on the 3090 Ti host (24 GiB VRAM + 32 GB RAM), so true PD disaggregation is impossible there.
Instead, the RTX 3090 Ti prefills **layers 0–17** chunk by chunk. For each chunk it packs that chunk's **BF16 KV for layers 0–17 plus the layer-18 input hidden state**, then streams it GPU → pinned host → **RDMA WRITE** (100 GbE RoCEv2, no GPUDirect) → pinned host → GB10, overlapped with computing the next chunk.
The DGX Spark finishes layers 18–47 of the prefill and then **decodes by itself**. This is a layer-split prefill with KV hand-off, explicitly *not* conventional PD; see [docs/architecture.md](docs/architecture.md).

Two implementations of the split are compared:
- **Our runtime** ([inference/integration/](inference/integration/)): a PyTorch runtime over vLLM's kernels, with our own RDMA transport ([rdma/](rdma/), [cuda/](cuda/)). It has two modes:
  - split: the 3090 Ti does prefill only.
  - pp: the 3090 Ti also runs layers 0–17 for every decode step.
- **Stock vLLM 0.35.0, pipeline parallel** ([scripts/vllm_pp_serve.sh](scripts/vllm_pp_serve.sh)): vLLM's own PP across both nodes, launched with Ray, with NCCL over the same RoCE link. There is no custom code; 16 layers sit on the 3090 Ti.

## Headline results (batch 1, 128 output tokens, greedy, identical prompts)

| | TTFT 1K | TTFT 4K | TTFT 8K | TPOT 1K / 4K / 8K |
|---|---|---|---|---|
| vLLM 0.19.0, Spark only | 292 ms | 706 ms | 1380 ms | 31.5 / 32.9 / 34.8 ms |
| our runtime, Spark only | 289 ms | 702 ms | 1348 ms | 32.5 / 34.7 / 37.0 ms |
| **split 3090 Ti → Spark** (L=18; C=2048 for 1K/4K, C=4096 for 8K) | **252 ms** | **670 ms** | **1193 ms** | 32.3 / 34.5 / 37.2 ms |
| **pipelined decode ("pp")**: layers 0–17 stay on the 3090 Ti for decode too (L=18; C=2048, C=4096 for 8K) | **251 ms** | **662 ms** | **1171 ms** | **25.8 / 28.0 / 30.3 ms** |
| **stock vLLM 0.35.0, pipeline parallel across both nodes via Ray** (L=16, vLLM defaults; [scripts/vllm_pp_serve.sh](scripts/vllm_pp_serve.sh)) | 250 ms | 682 ms | 1354 ms | **24.6 / 25.7 / 27.1 ms** |
| vLLM 0.35.0, Spark only | 308 ms | 730 ms | 1410 ms | 30.8 / 32.2 / 34.0 ms |
| RTX 3090 Ti single-node | infeasible in BF16 | | | |

Total time for 128 tokens (1K / 4K / 8K):

| | total | vs vLLM on the Spark only |
|---|---|---|
| vLLM 0.19.0, Spark only | 4.29 / 4.89 / 5.80 s | 1.00x |
| our pp (L=18) | 3.52 / 4.22 / 5.03 s | 1.15–1.22x |
| **stock vLLM 0.35.0 PP via Ray (L=16)** | **3.37 / 3.94 / 4.79 s** | **1.21–1.27x** |

Tokens per second (batch 1; 1K / 4K / 8K prompt):

| | decode tok/s (1000 / TPOT) | prefill tok/s (prompt / TTFT) | end-to-end tok/s (128 / total) |
|---|---|---|---|
| vLLM 0.35.0, Spark only | 32.4 / 31.1 / 29.4 | 3,324 / 5,608 / 5,812 | 30.3 / 26.6 / 22.3 |
| our pp (L=18; C=2048, C=4096 for 8K) | 38.8 / 35.7 / 33.0 | 4,073 / 6,189 / 6,996 | 36.3 / 30.4 / 25.5 |
| **stock vLLM 0.35.0 PP via Ray (L=16)** | **40.7 / 39.0 / 36.9** | 4,099 / 6,003 / 6,050 | **37.9 / 32.5 / 26.7** |

**The two-node gain is mostly in decode, not TTFT.** Against vLLM 0.35 on the Spark only, vLLM PP decodes **1.25x
faster** at every prompt length, while TTFT improves 1.23x at 1K but only 1.07x / 1.04x at 4K / 8K.
- Decode reads every layer's weights once per token, so its speed follows memory bandwidth: about 1 TB/s on the
  3090 Ti vs 273 GB/s on the GB10.
- Moving 16 layers to the 3090 Ti costs one 4 KB hidden-state hop per token.
- The original split mode only moved prefill, so it sped up TTFT, and its decode (our kernels, all on the Spark) was
  3–7 % *slower* than vLLM 0.19's.
- All figures are single-request. Throughput with concurrent requests has not been measured for vLLM PP.

## Reusing KV: prefix caching (no extra machine needed)

With vLLM's automatic prefix caching on (`PREFIX_CACHE=1`), a request whose beginning was seen before reuses that KV
and computes only the new tokens. Results for vLLM 0.35 PP (L=16); TTFT medians, batch 1
([docs/performance_report.md](docs/performance_report.md) §4.6):

| scenario | cache off | **cache on** | speed-up |
|---|---|---|---|
| same 8K prompt sent again | 1440 ms | **91 ms** | 15.8x |
| new question on a shared 8K context (coding agent) | 1352–1359 ms | **156–166 ms** | 8–9x |
| multi-turn chat, turns 2–6 (4.3K–5.1K context) | 839–912 ms | **122–137 ms** | 6–7x |
| first request (cache miss) | 762–1442 ms | same, within 1.2 % | — |

- Cache hits on PP are 16–23 % faster than Spark-only.
- PP's cache holds 50,176 tokens, limited by the 3090 Ti (about six 8K contexts). Spark-only holds 130,048.
- Spilling KV into node B's free memory (e.g. NVIDIA Dynamo's KVBM) would raise PP's capacity. That is not tested yet.

## Conclusion: which to use

- **For serving, use stock vLLM 0.35 with pipeline parallelism.**
  - It is the fastest overall: 4–7 % below our pp for 128 tokens, with decode 5–11 % faster.
  - Its KV cache holds 4.7+ concurrent 8K requests; our pp holds one.
  - There is no custom code to maintain.
- **Our runtime still wins on long-prompt prefill:** 8K TTFT is 1171 vs 1354 ms. It also remains the working reference
  for the RDMA KV transport, which is the original goal of this project.
- **The gain comes from splitting layers, not from a newer vLLM.** On the Spark only, vLLM 0.35 and 0.19 are within 2 %.
- Ray vs vLLM's built-in multi-node launcher (mp): within 0.5 % at the same configuration. Ray is used because one
  command line configures both nodes.

## Details


- **RDMA:** RDMA WRITE runs at 12.25 GB/s (98.0 Gb/s, line rate). The double-buffered GPU→GPU pipeline moves 768 MiB in 71.5 ms (11.3 GB/s), and only 4–14 ms of transfer is exposed after the last chunk.
- **Correctness:** split-mode tokens equal the HF transformers single-node reference for 128/128 tokens on the 1K and 4K prompts. The other divergences sit at BF16 near-ties, documented in [docs/performance_report.md](docs/performance_report.md) §6. Every transferred chunk can be checksum-verified end to end.
- **Trade-off (split):** TTFT is 5–14 % better than vLLM single-node, while TPOT is 2–6 % worse, so total 128-token latency is about 1–3 % worse. Under 4 concurrent 4K requests, mean TTFT is 10–35 % lower than Spark single-node.
- **Pipelined decode (pp):** the 3090 Ti decodes a layer 2.5–3x faster than the GB10, because it has more memory bandwidth.
  - Keeping layers 0–17 there for decode too cuts TPOT 13–18 % below vLLM on the Spark.
  - Only the 4 KB hidden state crosses the network per token.
  - pp is batch-1 only on the 3090 Ti (one KV slot). See [docs/performance_report.md](docs/performance_report.md) §4.4.
- **Stock vLLM PP:** details are in [docs/performance_report.md](docs/performance_report.md) §4.5.
  - Why the 3090 Ti fits 16 layers: vLLM keeps a 1 GiB safety margin plus the activation peak free on every GPU.
  - It needs separate `vllm035` conda envs and a shared Ray auth token.
  - Two launch flags remain, each forced by a root cause outside this repo:
    - `--attention-backend FLASHINFER`: the vLLM 0.35 wheel is built for CUDA 13.2, but the Spark driver 580 supports
      CUDA 13.0. A driver upgrade would remove this flag, but it is not needed and was not applied.
    - `--moe-backend triton --disable-flashinfer-autotune`: vLLM decides on a FlashInfer autotune per GPU architecture,
      and with PP across mixed architectures that deadlocks. This needs an upstream vLLM fix.

## Documents

| | |
|---|---|
| [docs/hardware_inventory.md](docs/hardware_inventory.md) | both nodes, PCIe and network topology, RDMA capability (Phase 0) |
| [docs/architecture.md](docs/architecture.md) | as-built design, protocol, synchronization, measured design choices |
| [docs/rdma_setup.md](docs/rdma_setup.md) | RoCEv2 configuration, building without root, Phase 1/2 tools, sync rules, error handling |
| [docs/model_deployment.md](docs/model_deployment.md) | pinned versions, feasibility of options A–D, framework decision, unsupported configurations |
| [docs/performance_report.md](docs/performance_report.md) | all measurements, optimization log, correctness, limitations, reproduction commands |
| [docs/operations_log.md](docs/operations_log.md) | every change made on both machines, and how to undo it |
| [docs/SETUP_FROM_SCRATCH.md](docs/SETUP_FROM_SCRATCH.md) | **start here**: build the two-node setup from nothing, step by step with checks and diagrams |
| [REPRODUCE.md](REPRODUCE.md) | hardware/network/software prerequisites, setup, and the command behind every result file |
| [config/cluster.env](config/cluster.env) | the only file with machine-specific values (IPs, NIC names, ssh alias, paths) |
| [requirements/](requirements/) | `pip install -r` files for the vLLM 0.35 env on each node |
| [env/](env/) | full `pip freeze` of each Python environment on each node (runtime/baseline envs and the `vllm035` envs) |

## Layout

```
rdma/        common.hpp endpoint.hpp sender.cpp receiver.cpp           Phase 1 (host-memory RDMA WRITE)
             gpu_rdma_sender.cpp gpu_rdma_receiver.cpp                 Phase 2 (GPU->GPU pipeline + fault tests)
cuda/        pdx.hpp staging.cu synchronization.cu pdx_capi.cu         transport library -> build/<arch>/libpdx.so
inference/integration/
             qwen3moe_rt.py      BF16 Qwen3-MoE runtime over any layer range
             protocol.py         wire layout pdx-kv-v1, tags, control messages
             prefill_worker.py   3090 Ti prefill node + client API
             decode_server.py    Spark decode node (scheduler, slots, timeouts, cancel)
             pdx.py              ctypes binding
             cluster.py          reads config/cluster.env
             hf_reference.py validate_single.py validate_split.py test_protocol.py prompts.py
benchmarks/  rdma_benchmark.py gpu_transfer_benchmark.py inference_benchmark.py concurrency_benchmark.py
             vllm_baseline.py vllm_server_bench.py prefix_cache_bench.py decode_profile.py decode_slice_profile.py prefill_profile.py
             phase0_copy_bw.py probes/
results/     benchmark_results.csv gpu_transfer.csv inference_results*.csv concurrency_results*.csv
             vllm_baseline.csv vllm035_*.csv prefix_cache_*.csv protocol_tests.json validation_*.json reference/ prompts/ phase0/
             performance_report.md
config/      cluster.env         the only machine-specific file (IPs, NICs, ssh alias, paths)
requirements/ node_a_vllm035.txt node_b_vllm035.txt              pip install -r, one per node
scripts/     cluster.sh          loads config/cluster.env; on_b runs a command on node B
             vllm_pp_serve.sh    stock vLLM 0.35 PP over Ray: head | worker | serve | stop (PREFIX_CACHE=1 option)
             vllm_single_serve.sh  stock vLLM 0.35 on node B only (comparison)
             prepare_vllm_model.py fetch_model.py sync_spark.sh spark_bg.sh setup_third_party.sh phase0_discovery.sh
env/         3090ti_pip_freeze.txt spark_pip_freeze.txt 3090ti_vllm035_pip_freeze.txt spark_vllm035_pip_freeze.txt
third_party/ (not in git) sysroot/ RDMA headers + perftest, data/ WikiText-2 — scripts/setup_third_party.sh
weights/     (not in git) checkpoint shards for the 3090 Ti — scripts/fetch_model.py --node prefill
```

## Quick start

**New here? Follow [docs/SETUP_FROM_SCRATCH.md](docs/SETUP_FROM_SCRATCH.md).** It covers parts list, cabling, IP
addresses, OS/driver versions, Python envs from `requirements/`, the model, and the first request, with a check
after every step.

Every machine-specific value lives in [config/cluster.env](config/cluster.env): IPs, NIC names, ssh alias, paths.
Edit that file only, then `source scripts/cluster.sh` in each shell.

**Stock vLLM 0.35, pipeline parallel across both nodes (recommended):**

```bash
source scripts/cluster.sh
scripts/vllm_pp_serve.sh head                     # node A: Ray head
on_b "scripts/vllm_pp_serve.sh worker"            # node B joins
scripts/vllm_pp_serve.sh serve                    # OpenAI API on http://$NODE_A_IP:8000/v1, model "qwen3moe"
                                                  # PREFIX_CACHE=1 scripts/vllm_pp_serve.sh serve: reuse KV across requests
```

**Our runtime (split / pp, with the custom RDMA KV transport):**

```bash
source scripts/cluster.sh
make && ./scripts/sync_spark.sh && on_b make
./scripts/spark_bg.sh decode_server 28800 $NODE_B_PY -u \
    inference/integration/decode_server.py --model $NODE_B_WEIGHTS --max-seqs 4 --pp-L 18   # wait for "ready" (~6 min)
$NODE_A_PY inference/integration/prefill_worker.py --prompt p4k --C 2048 --verify
$NODE_A_PY inference/integration/prefill_worker.py --prompt p4k --C 2048 --mode pp         # pipelined decode
```

The command behind every result file is in [REPRODUCE.md](REPRODUCE.md).
