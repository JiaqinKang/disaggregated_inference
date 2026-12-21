# BF16 Qwen3-30B-A3B: Split Prefill on an RTX 3090 Ti, Decode on a DGX Spark, KV over RoCEv2 RDMA

**Status: all phases (0–5) are implemented, validated and benchmarked.**

The model is `Qwen/Qwen3-30B-A3B-Instruct-2507` @ `0d7cf239…`. Weights and KV cache are BF16 end to end, with no quantization anywhere.

## Architecture in one paragraph

The BF16 model (56.9 GiB) doesn't fit on the 3090 Ti host (24 GiB VRAM + 31 GiB RAM), so true PD disaggregation is impossible there.
Instead, the RTX 3090 Ti prefills **layers 0–17** chunk by chunk. For each chunk it packs that chunk's **BF16 KV for layers 0–17 plus the layer-18 input hidden state**, then streams it GPU → pinned host → **RDMA WRITE** (100 GbE RoCEv2, no GPUDirect) → pinned host → GB10, overlapped with computing the next chunk.
The DGX Spark finishes layers 18–47 of the prefill and then **decodes by itself**. This is a layer-split prefill with KV hand-off, explicitly *not* conventional PD; see [docs/architecture.md](docs/architecture.md).

## Headline results (batch 1, 128 output tokens, greedy, identical prompts)

| | TTFT 1K | TTFT 4K | TTFT 8K | TPOT 1K / 4K / 8K |
|---|---|---|---|---|
| vLLM 0.19.0, Spark only | 292 ms | 706 ms | 1380 ms | 31.5 / 32.9 / 34.8 ms |
| our runtime, Spark only | 289 ms | 702 ms | 1348 ms | 32.5 / 34.7 / 37.0 ms |
| **split 3090 Ti → Spark** (L=18; C=2048 for 1K/4K, C=4096 for 8K) | **252 ms** | **670 ms** | **1193 ms** | 32.3 / 34.5 / 37.2 ms |
| **pipelined decode ("pp")**: layers 0–17 stay on the 3090 Ti for decode too (L=18; C=2048, C=4096 for 8K) | **251 ms** | **662 ms** | **1171 ms** | **25.8 / 28.0 / 30.3 ms** |
| RTX 3090 Ti single-node | infeasible in BF16 | | | |

Total for 128 tokens, pp vs vLLM: 3.52 vs 4.29 s (1K), 4.22 vs 4.89 s (4K), 5.03 vs 5.80 s (8K) — **1.15–1.22x faster**. pp is batch-1 only on the 3090 Ti (one KV slot); see [docs/performance_report.md](docs/performance_report.md) §4.4.

- **RDMA:** RDMA WRITE runs at 12.25 GB/s (98.0 Gb/s, line rate). The double-buffered GPU→GPU pipeline moves 768 MiB in 71.5 ms (11.3 GB/s), and only 4–14 ms of transfer is exposed after the last chunk.
- **Correctness:** split-mode tokens equal the HF transformers single-node reference for 128/128 tokens on the 1K and 4K prompts. The other divergences sit at BF16 near-ties, documented in [docs/performance_report.md](docs/performance_report.md) §6. Every transferred chunk can be checksum-verified end to end.
- **Trade-off (split):** TTFT is 5–14 % better than vLLM single-node, while TPOT is 2–6 % worse, so total 128-token latency is about 1–3 % worse. Under 4 concurrent 4K requests, mean TTFT is 10–35 % lower than Spark single-node.
- **Pipelined decode (pp):** the 3090 Ti decodes a layer 2.5–3x faster than the GB10 (memory bandwidth), so keeping layers 0–17 there for decode too cuts TPOT 13–18 % below vLLM and only the 4 KB hidden state crosses the network per token.

## Documents

| | |
|---|---|
| [docs/hardware_inventory.md](docs/hardware_inventory.md) | both nodes, PCIe and network topology, RDMA capability (Phase 0) |
| [docs/architecture.md](docs/architecture.md) | as-built design, protocol, synchronization, measured design choices |
| [docs/rdma_setup.md](docs/rdma_setup.md) | RoCEv2 configuration, building without root, Phase 1/2 tools, sync rules, error handling |
| [docs/model_deployment.md](docs/model_deployment.md) | pinned versions, feasibility of options A–D, framework decision, unsupported configurations |
| [docs/performance_report.md](docs/performance_report.md) | all measurements, optimization log, correctness, limitations, reproduction commands |
| [docs/operations_log.md](docs/operations_log.md) | every change made on both machines, and how to undo it |
| [REPRODUCE.md](REPRODUCE.md) | hardware/network/software prerequisites, setup, and the command behind every result file |
| [env/](env/) | full `pip freeze` of the Python environment on each node |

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
             hf_reference.py validate_single.py validate_split.py test_protocol.py prompts.py
benchmarks/  rdma_benchmark.py gpu_transfer_benchmark.py inference_benchmark.py concurrency_benchmark.py
             vllm_baseline.py decode_profile.py decode_slice_profile.py prefill_profile.py phase0_copy_bw.py probes/
results/     benchmark_results.csv gpu_transfer.csv inference_results*.csv concurrency_results*.csv
             vllm_baseline.csv protocol_tests.json validation_*.json reference/ prompts/ phase0/ performance_report.md
scripts/     phase0_discovery.sh sync_spark.sh spark_bg.sh setup_third_party.sh fetch_model.py
env/         3090ti_pip_freeze.txt spark_pip_freeze.txt
third_party/ (not in git) sysroot/ RDMA headers + perftest, data/ WikiText-2 — scripts/setup_third_party.sh
weights/     (not in git) checkpoint shards for the 3090 Ti — scripts/fetch_model.py --node prefill
```

## Quick start

First-time setup (dependencies, pinned model download, build on both nodes) is in [REPRODUCE.md](REPRODUCE.md) §1.

```bash
export SPARK=spark SPARK_PY='~/miniconda3/envs/vllm/bin/python'
make && ./scripts/sync_spark.sh && ssh $SPARK 'cd ~/disaggregated_Inf && make'
./scripts/spark_bg.sh decode_server 28800 $SPARK_PY -u \
    inference/integration/decode_server.py --model model --max-seqs 4 --pp-L 18   # wait for "ready" (~6 min load)
python3 inference/integration/prefill_worker.py --prompt p4k --C 2048 --verify
python3 inference/integration/prefill_worker.py --prompt p4k --C 2048 --mode pp   # pipelined decode
```

The full reproduction list is in [REPRODUCE.md](REPRODUCE.md).
