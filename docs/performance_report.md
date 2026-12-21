# Performance Report — BF16 Qwen3-30B-A3B, RTX 3090 Ti → DGX Spark over RoCEv2

Measured 2026-12-20/21 on the hardware in `hardware_inventory.md`.
Model: `Qwen/Qwen3-30B-A3B-Instruct-2507` @ `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`. BF16 weights and BF16 KV cache everywhere, no quantization anywhere.
Raw data is in `results/`. Every number below can be regenerated with the commands in §8.

## 1. Summary

| Question | Answer |
|---|---|
| Do both nodes talk RoCEv2 RDMA? | Yes. RDMA WRITE runs at **98.0 Gb/s (12.25 GB/s)**, which is line rate from 4 KiB messages up. |
| Are RDMA WRITEs verified? | Yes. Every size is checksummed. Host-memory runs: 7/7 OK. GPU pipeline runs: 255/255 OK. |
| Does GPU→pinned→RDMA→pinned→GPU work? | Yes. 768 MiB lands in 71.5 ms end to end, an effective **11.3 GB/s** (92 % of wire). |
| Is synchronization correct? | Yes. The negative test (an H2D copy issued before RDMA completion) produces a checksum mismatch. The synchronized path always matches. |
| Is BF16 deployment feasible? | Only as a **layer split**. The 3090 Ti host can't hold the BF16 model (24 GiB VRAM + 32 GB RAM < 56.9 GiB). |
| Do prefill and decode run on their designated nodes? | Prefill of layers 0–17 runs on the 3090 Ti. Layers 18–47 of prefill and **all** decode run on the Spark. |
| Do tokens match a single-node reference? | Split vs HF transformers: **128/128 exact** on 1K and 4K. 8K and 256 diverge at BF16 near-ties (§6). |
| Does it beat the best single node? | TTFT is lower by **5–14 %** than vLLM 0.19.0 on the Spark only. TPOT is 2–6 % higher (our decode kernels), so total latency for 128 tokens is 1–3 % **higher** than vLLM's. |
| Does reusing KV help? | Yes, by a lot. With vLLM's prefix caching on, a repeated 8K context is served in **91 ms instead of 1432 ms**, and multi-turn turns in 122–137 ms instead of 839–912 ms (§4.6). |
| Can stock vLLM do the split? | Yes. vLLM 0.35.0 pipeline parallel over Ray puts 16 layers on the 3090 Ti and 32 on the Spark. It is the fastest configuration measured: **1.21–1.27x** vLLM on the Spark only for 128 tokens, and 4–7 % faster than our pp (§4.5). |

## 2. Network baseline (Phase 1) — host memory, RDMA WRITE, 1 RC QP, qd 16

`results/benchmark_results.csv` (tool=`pdx_verbs` is ours, tool=`perftest` is `ib_write_bw` / `ib_write_lat`)

| Size | Our BW (GB/s) | perftest BW | Our lat p50 / p95 / p99 (µs) | perftest lat typ / p99 | Link util | Checksum |
|---|---|---|---|---|---|---|
| 64 KiB | 12.25 | 12.25 | 9.2 / 9.6 / 9.9 | 8.7 / 9.2 | 99.4 % | OK |
| 256 KiB | 12.25 | 12.25 | 25.2 / 25.4 / 26.8 | 24.7 / 25.2 | 99.4 % | OK |
| 1 MiB | 12.26 | 12.26 | 89.4 / 89.5 / 89.9 | 89.1 / 89.6 | 99.4 % | OK |
| 4 MiB | 12.26 | 12.26 | 346.2 / 346.3 / 346.5 | 346.0 / 347.1 | 99.4 % | OK |
| 16 MiB | 12.26 | 12.25 | 1372.9 / 1373.2 / 1375.4 | 1372.7 / 1373.1 | 99.4 % | OK |
| 64 MiB | 12.26 | 12.25 | 5480.5 / 5480.9 / 5481.0 | 5480.4 / 5481.2 | 99.4 % | OK |
| 256 MiB | 12.26 | 12.23 | 21908.8 / 21909.7 / 21912.7 | 21912.0 / 21978.4 | 99.4 % | OK |

- **CPU:** the sender busy-polls **one core** of the 32 (100 % of that core). The receiver uses about 0.1 % of a core, because the WRITEs are one-sided and the payload is never touched by its CPU.
- **Network utilization:** the `port_xmit_data` counter shows 12.43 GB/s on the wire including headers, i.e. 99.4 % of 100 Gb/s.

## 3. GPU → host → RDMA → GPU (Phase 2)

`results/gpu_transfer.csv`. Every row is verified by GPU checksums at both ends.

Stage bandwidths:
- 3090 Ti D2H (pinned): **13.2 GB/s**, the PCIe Gen4 x8 limit
- RDMA: **12.25 GB/s**
- GB10 H2D (pinned): **59.1 GB/s**

Medians of 5:

| Transfer (≈ BF16 KV of 48 layers) | Serial (1 slot = whole) | 4 MiB × 1 slot | 4 MiB × 2 (double) | 4 MiB × 3 (triple) | 1 MiB × 3 | 16 MiB × 3 | wire minimum |
|---|---|---|---|---|---|---|---|
| 96 MiB (1K tok) | 20.1 ms | 18.9 | 11.9 | 12.1 | **10.7** | 12.4 | 8.2 |
| 384 MiB (4K tok) | 74.0 ms | 69.0 | 37.2 | 37.2 | **36.8** | 38.6 | 32.9 |
| 768 MiB (8K tok) | 146.5 ms | 135.7 | 71.7 | 72.0 | **71.5** | 73.2 | 65.7 |

- **Double buffering halves latency.** Both D2H and RDMA run at about 12–13 GB/s, so overlapping them removes one full stage.
- **Triple buffering adds nothing measurable.** The pipeline is bound by the wire (12.25 GB/s), and D2H keeps up with two slots.
- **2 or 4 QPs make no difference** (768 MiB: 71.9 / 71.9 ms vs 72.0 ms with 1 QP). One QP already saturates the link.
- **Small chunks win for small transfers** (less pipeline fill/drain). 64 MiB chunks are clearly worse.
- **Fault handling, all PASS** (stderr of `gpu_rdma_sender --fault-tests`):
  - F1: issuing H2D before the RDMA completion gives a checksum mismatch, which proves the wait is required.
  - F2: a sender crash after 48/96 chunks makes the receiver report a timeout with 201 MiB of 384 MiB landed. The sender then reconnects and the transfer succeeds.
  - F3: an out-of-bounds WRITE surfaces as `remote access error` on the sender. The QPs are recreated and the transfer succeeds.

## 4. End-to-end inference (Phases 3–5), batch 1

Setup:
- 128 output tokens, greedy, `ignore_eos`, identical token-id prompts of exactly 1024 / 4096 / 8192 tokens (`results/prompts/prompts.json`).
- 1 warm-up run plus 3 measured runs; medians reported.
- TTFT is measured on the client (3090 Ti host): from request submission to arrival of the first token.
- TPOT is the mean gap between token arrivals.

### 4.1 Latency

| Configuration | TTFT 1K | TTFT 4K | TTFT 8K | TPOT 1K | TPOT 4K | TPOT 8K | Total 1K | Total 4K | Total 8K |
|---|---|---|---|---|---|---|---|---|---|
| **vLLM 0.19.0, Spark only** (`results/vllm_baseline.csv`) | 292 | 706 | 1380 | 31.5 | 32.9 | 34.8 | 4291 | 4887 | 5799 |
| our runtime, Spark only, unchunked (`spark_local_C8192`) | 289 | 702 | 1348 | 32.5 | 34.7 | 37.0 | 4410 | 5102 | 6052 |
| our runtime, Spark only, 2K chunks | 290 | 1122 | 1863 | 33.7 | 34.8 | 37.2 | 4568 | 5534 | 6590 |
| **split L=18, C=2048** | **252** | **670** | 1288 | 32.3 | 34.5 | 37.0 | 4348 | 5052 | 5991 |
| split L=18, C=4096 | 254 | 671 | **1193** | 32.7 | 34.8 | 37.2 | 4405 | 5103 | 5913 |
| split L=18, C=1024 | 254 | 833 | 1649 | 32.6 | 34.9 | 37.2 | 4397 | 5265 | 6368 |
| RTX 3090 Ti single-node | infeasible in BF16 (§7) | | | | | | | | |

All values are in ms.
- TTFT, split vs vLLM: −14 % (1K), −5 % (4K), −14 % (8K).
- TTFT, split vs our Spark-only runtime: −13 %, −5 %, −11 %.
- TPOT is set by the Spark decode and is identical in split and local modes.

### 4.2 Throughput, transfer and resources (`results/inference_results.csv`, tag `final`)

| Configuration | Prompt | Prefill tok/s (T/TTFT) | Decode tok/s | KV+hidden bytes | Exposed KV tail | 3090 Ti prefill compute | Spark GPU util | Spark CPU | Spark mem used | 3090 Ti VRAM |
|---|---|---|---|---|---|---|---|---|---|---|
| split C=2048 | 1K | 4072 | 31.0 | 40 MiB | 3.8 ms | 69 ms | 96 % | 12 % | 72.3 GB | 23.4 GB |
| split C=2048 | 4K | 6114 | 29.0 | 160 MiB | 7.5 ms | 251 ms | 96 % | 12 % | 72.5 GB | 23.6 GB |
| split C=2048 | 8K | 6360 | 27.0 | 320 MiB | 7.2 ms | 556 ms | 96 % | 12 % | 73.4 GB | 23.8 GB |
| split C=4096 | 8K | 6867 | 26.9 | 320 MiB | 14.2 ms | 500 ms | 96 % | 13 % | 73.0 GB | 24.0 GB |
| Spark local | 8K | 6077 | 27.0 | — | — | — | 96 % | 12 % | 73.5 GB | — |
| vLLM | 8K | 5937 | 28.8 | — | — | — | n/m | n/m | n/m | — |

- **KV+hidden bytes** is per request: T × (2048 + 18·1024) × 2 B. That's the 18 layers' K/V plus the boundary hidden state.
- **Exposed KV tail** is the time from the end of the last chunk's compute on the 3090 Ti to that chunk's RDMA completion. It's the only transfer time on the critical path; every earlier chunk's transfer overlaps compute.
- **3090 Ti GPU utilization** averaged over the whole request window is low (4–20 %), because the 3090 Ti is idle during the ~4–5 s of decode. It also drives the desktop, which shows about 27 % "utilization" at idle, so I don't report it as a meaningful number.
- **CPU:** the 3090 Ti host uses about 1 % of 32 threads. The Spark uses about 12 % of 20 cores: the Python scheduler, plus the busy-polling RDMA progress thread at about 1 core.
- **Spark memory used** is unified memory: 56.9 GiB of weights + 3.3 GiB of KV cache + 1.7 GiB pinned arena + runtime and OS.

### 4.3 Concurrency (`results/concurrency_results.csv`): N simultaneous 4K-token requests, 128 tokens each

| Config | N | TTFT mean | TTFT max | TPOT mean | Output tok/s |
|---|---|---|---|---|---|
| Spark local | 1 | 701 | 701 | 34.9 | 25.0 |
| split C=2048 | 1 | 672 | 672 | 34.7 | 25.2 |
| Spark local | 2 | 1058 | 1407 | 54.0 | 32.3 |
| split C=2048 | 2 | 965 | 1258 | 53.9 | 32.7 |
| Spark local | 4 | 1781–2467 | 2888–3788 | 95 | 35–37 |
| split C=2048 | 4 | **1600** | **2570** | 94 | 37–38 |

Under load, moving 18 layers of every prefill off the Spark lowers mean TTFT by 9–35 % and max TTFT by 11–32 %. Decode throughput barely scales with batch size in either mode. Every extra sequence touches up to 8 more experts (128-expert MoE), so a batch-4 step reads almost 4× the expert weights. Our decode also runs attention per sequence.

### 4.4 Pipelined decode ("pp" mode, added 2026-12-21) — `results/inference_results_pp.csv`, tag `pp`

Layers 0–17 stay on the 3090 Ti for decode as well as prefill. Prefill sends only the hidden state (4 KB/token, no KV); each decode step runs layers 0–17 on the 3090 Ti, WRITEs the 4 KB hidden state to the Spark (same staging/RDMA path, tag chunk index = n_chunks + step), the Spark runs layers 18–47 + lm_head and returns the token over the control channel. Motivation, measured per layer (batch-1 decode, CUDA graphs): 3090 Ti 0.22–0.31 ms, GB10 0.66–0.77 ms (`docs/operations_log.md`, follow-up 2026-12-21).

Median of 3 runs, 128 tokens, same session:

| config | TTFT 1K / 4K / 8K (ms) | TPOT 1K / 4K / 8K (ms) | total 1K / 4K / 8K (s) |
|---|---|---|---|
| vLLM 0.19.0, Spark only (`results/vllm_baseline.csv`) | 292 / 706 / 1381 | 31.5 / 32.9 / 34.8 | 4.29 / 4.89 / 5.80 |
| split L18 C2048 | 254 / 672 / 1292 | 32.6 / 34.7 / 37.2 | 4.39 / 5.08 / 6.02 |
| **pp L18 C2048** | 251 / 662 / 1274 | **25.8 / 28.0 / 30.3** | **3.52 / 4.22 / 5.12** |
| **pp L18 C4096** | 251 / 660 / **1171** | 25.8 / 28.0 / 30.3 | 3.53 / 4.22 / **5.03** |

- **TPOT breakdown (8K):** Spark layers 18–47 + head 24.2 ms + gap 6.1 ms (3090 Ti layers 0–17 ≈ 5.7 ms + both network hops + Python ≈ 0.4 ms).
- **vs vLLM:** total 1.22x (1K), 1.16x (4K), 1.15x (8K) faster; TPOT 13–18 % lower.
- **Spark-only runs in this session were noisy at 8K** (TTFT 1330–2222 ms), so comparisons use the vLLM baseline and the earlier stable runtime numbers (§4.1).
- **Correctness** (`results/validation_pp_vs_reference.json`): p4k 128/128 vs HF; p256 80 (margin 0.5), p1k 76 (margin 0.125), p8k 56 (margin 0.125) — all at near-ties, the same pattern as the single-node runtime.
- **Limits:** batch 1 on the 3090 Ti (one KV slot; pp requests are serialized there). VRAM peaks at 23.8 of 24.0 GiB with the decode graphs captured. Cancel/timeout paths for pp share the split code but were not separately fault-tested.

### 4.5 Stock vLLM 0.35.0 with pipeline parallelism across both nodes (added 2026-12-21)

The same layer split, done with unmodified vLLM 0.35.0 (the latest release) through a Ray cluster
(`scripts/vllm_pp_serve.sh`). PP rank 0 is the 3090 Ti: layers 0..L-1 plus the API server. PP rank 1 is the Spark:
the remaining layers plus lm_head. NCCL runs over the same RoCE link with GDR 0
(`NCCL_NET_GDR_LEVEL=LOC`, `NCCL_DMABUF_ENABLE=0`), so traffic is staged through host memory.
The client is `benchmarks/vllm_server_bench.py`: same prompts and method as the vLLM baseline, over HTTP, non-streamed,
with TTFT measured as max_tokens 1. Each figure is the median of 3:

| config | TTFT 1K / 4K / 8K (ms) | TPOT 1K / 4K / 8K (ms) | total 1K / 4K / 8K (s) |
|---|---|---|---|
| vLLM 0.19.0, Spark only (offline API) | 292 / 706 / 1381 | 31.5 / 32.9 / 34.8 | 4.29 / 4.89 / 5.80 |
| vLLM 0.35.0, Spark only (server, `results/vllm035_spark_only.csv`) | 308 / 730 / 1410 | 30.8 / 32.2 / 34.0 | 4.23 / 4.81 / 5.73 |
| our pp L18 C2048 / C4096 (§4.4) | 251 / 662 / 1171 | 25.8 / 28.0 / 30.3 | 3.52 / 4.22 / 5.03 |
| **vLLM 0.35.0 PP L16, Ray, defaults** (`results/vllm035_ray_pp_L16.csv`) | 250 / 682 / 1354 | 24.6 / 25.7 / 27.1 | **3.37 / 3.94 / 4.79** |
| vLLM 0.35.0 PP L16, mp launcher, same flags (`results/vllm035_mp_pp_L16.csv`) | 251 / 686 / 1359 | 24.7 / 25.6 / 27.2 | 3.39 / 3.94 / 4.81 |
| vLLM 0.35.0 PP L18, mp, forced memory settings* (`results/vllm035_pp_L18.csv`) | 245 / 850 / 1719 | 23.9 / 25.0 / 26.4 | 3.29 / 4.02 / 5.05 |

\* `--kv-cache-memory 360000000 --gpu-memory-utilization 0.955 --max-num-batched-tokens 1024`. This squeezes
18 layers in by removing vLLM's safety margin. It leaves 9,728 KV tokens (1.15 concurrent 8K requests), and it is
superseded by L16.

- **Ray vs mp:** within 0.5 % at the same configuration, and the tokens are identical. Ray only places processes;
  the data path is NCCL in both cases.
- **vLLM PP (Ray, L16) vs our pp (L18):**
  - Decode is 5–11 % faster per token, even with 2 more layers on the slower GB10.
  - 4K/8K prefill is 3–16 % slower.
  - For 128 tokens, total time is 4–7 % lower.
  - The KV cache holds 39,936–53,248 tokens (4.7–6.3 concurrent 8K requests) vs 1 slot in our runtime.
- **The gain comes from the layer split, not the newer vLLM.** On the Spark only, 0.35 and 0.19 are within 2 %.
  Our per-layer decode is the slower part (see §7).
- **Why L16:** vLLM keeps a 1 GiB safety margin plus the activation peak (0.47 GiB) free on every GPU.
  - With 18 or 17 layers (21.5 / 20.4 GiB of weights) on the 3090 Ti, there is no room for one 8448-token KV cache.
    The desktop also holds about 0.4 GiB of that GPU.
  - Removing the margin (the * row) made the first request run out of memory until the chunk size was cut to 1024.
- **Correctness vs the vLLM 0.19 baseline tokens:**
  - L16: 125/128 (1K), 128/128 (4K), 80/128 (8K).
  - L18: 128/128, 128/128, 53/128.
  - The divergences are near-tie flips. Our pp gets 56 at 8K vs HF.
- **Launch problems and their root causes:**
  1. *Network names differ per node, and Ray copies `NCCL_*` and `VLLM_*` from the head.*
     Fixed at the root: device lists valid on both nodes, and node IPs from `ray start --node-ip-address`.
  2. *Ray 2.61 needs token auth.* Fixed by generating a token and sharing it, kept outside the repo.
  3. *Uncapped FlashInfer JIT builds exhausted the Spark's unified memory and hung it once.* Fixed with `MAX_JOBS=6`.
  4. *The 3090 Ti holds only 7 of 16 shards, and vLLM refuses an index that lists missing shards.*
     Fixed with symlinks and a trimmed index.
  5. *The wheel's FA2 cannot run on GB10 under driver 580 (CUDA 13.0 vs a CUDA 13.2 build).*
     Worked around with `--attention-backend FLASHINFER`. The root fix is a newer Spark driver, not applied (spec).
  6. *vLLM runs a FlashInfer autotune on sm_121 but not on sm_86, so the PP ranks deadlock at startup.*
     Worked around with `--moe-backend triton --disable-flashinfer-autotune`. The root fix is upstream in vLLM.
  7. *Setting `--kv-cache-memory` on one mp node only deadlocked the ranks.*
     Gone with Ray: a single command line configures both ranks.
- **Limits:**
  - The setup (x86 + aarch64, SM 8.6 + SM 12.1, mixed memory sizes) is not one vLLM tests.
  - The PP split is fixed at launch.

### 4.6 Prefix caching: reusing KV across requests (added 2026-12-21)

Question: how much does reusing KV help, before any extra "KV machine"? vLLM's automatic prefix caching keeps
the KV of earlier prompts in free GPU KV blocks and reuses the longest matching prefix
(`PREFIX_CACHE=1 scripts/vllm_pp_serve.sh serve`, or `scripts/vllm_single_serve.sh` for the Spark only). All other
benchmarks in this report run with it **off**.

Client: `benchmarks/prefix_cache_bench.py`, batch 1, greedy. TTFT is the wall time of a non-streamed `max_tokens=1`
completion. Each (scenario, rep) starts with its own 16 random tokens (seed 42 + 10·rep + scenario), so its first request
is guaranteed to miss the cache. Three scenarios:
- **repeat:** the same prompt twice.
- **shared:** a fixed 8000-token context followed by four different 128-token questions, like a coding agent
  re-sending the same files.
- **multi-turn:** a 4K opening context, then 6 turns. Each turn adds the previous 128-token answer and a new
  64-token user message.

`cached` is what the server reported in `usage.prompt_tokens_details.cached_tokens`. Values are medians of 3 reps,
TTFT in ms:

| request | prompt tokens | cached (cache on) | PP cache off | **PP cache on** | Spark only, cache off | Spark only, cache on |
|---|---|---|---|---|---|---|
| repeat 1K, 1st send (cold) | 1040 | 0 | 264 | **266** | 327 | 323 |
| repeat 1K, 2nd send | 1040 | 1024 | 267 | **84** | 327 | 109 |
| repeat 4K, 1st send (cold) | 4112 | 0 | 768 | **765** | 737 | 737 |
| repeat 4K, 2nd send | 4112 | 4096 | 767 | **89** | 738 | 113 |
| repeat 8K, 1st send (cold) | 8208 | 0 | 1442 | **1432** | 1418 | 1402 |
| repeat 8K, 2nd send | 8208 | 8192 | 1440 | **91** | 1411 | 117 |
| shared 8K context, question 1 (cold) | 8144 | 0 | 1355 | **1358** | 1423 | 1403 |
| shared 8K context, question 2 | 8144 | 8000 | 1357 | **166** | 1414 | 207 |
| shared 8K context, question 3 | 8144 | 8000 | 1359 | **156** | 1424 | 196 |
| shared 8K context, question 4 | 8144 | 8000 | 1352 | **164** | 1414 | 205 |
| multi-turn, turn 1 (cold) | 4112 | 0 | 759 | **762** | 734 | 732 |
| multi-turn, turn 2 | 4304 | 4224 | 839 | **137** | 758 | 175 |
| multi-turn, turn 3 | 4496 | 4416 | 859 | **128** | 796 | 165 |
| multi-turn, turn 4 | 4688 | 4608 | 873 | **122** | 819 | 154 |
| multi-turn, turn 5 | 4880 | 4800 | 897 | **135** | 841 | 160 |
| multi-turn, turn 6 | 5072 | 4992 | 912 | **133** | 880 | 172 |

Files: `results/prefix_cache_{pp_off,pp_on,b_only_off,b_only_on}.csv` and `*_summary.json`.

- **Cache hits cut TTFT 3–16x.** On PP, the second send of an 8K prompt drops from 1432 to 91 ms (15.7x). A new
  question on a shared 8K context drops from 1355 to 156–166 ms (8–9x). Multi-turn turns 2–6 drop from 839–912 to
  122–137 ms (6–7x).
- **Hits are served at about 84–91 ms whatever the context length.** The server only computes the new tokens
  (16–128 here) plus one forward pass, so what remains is one PP step across both nodes plus HTTP.
- **On cache hits, PP's TTFT is 16–23 % lower than Spark-only** (84–166 vs 109–207 ms). A hit is almost all decode-like
  work, where the 3090 Ti's bandwidth helps (§4.5).
- **On a cold miss, Spark-only is up to 4 % faster at 4K/8K** (737 vs 765 ms, 1402 vs 1432 ms). The single-node
  server processes the whole prompt in one step (8448 batched tokens). PP uses vLLM's default 2048-token chunks.
- **Capacity is the limit for PP.** The KV cache holds 50,176 tokens on PP (bounded by the 3090 Ti, about 6 cached 8K
  contexts) vs 130,048 for Spark-only. Cached prefixes beyond that are evicted (LRU) and become misses again.
  That is where a KV tier such as KVBM, offloading to node B's free memory, would add value. It is not tested.
- **Correctness.** With the cache off, p4k matches the reference tokens 128/128 on both servers. With the cache on, the
  first divergence is at step 103 (PP) and step 48 (Spark only). At both points the top-1/top-2 logprob margin is
  **0.0**, an exact tie, so either token is a valid greedy choice. The cached and recomputed paths round
  differently, as in §6.
- **The cache costs nothing on cold requests.** Cold TTFT with the cache on is within 1.2 % of cache off.

## 5. Optimization log (Phase 5): each change measured before and after

| Change | Where | Before → after | Evidence |
|---|---|---|---|
| Double buffering of staging slots | transport | 768 MiB: 135.7 → 71.7 ms | `results/gpu_transfer.csv` |
| Triple buffering, multiple QPs (1/2/4), 64 MiB chunks | transport | no gain (wire-bound) / worse | same |
| Persistent MR registration (arena and ring registered once) | transport | per-transfer registration cost removed by design (not separately timed) | — |
| Completion batching (poll 32/64 CQEs per call; one IMM per piece, no cross-QP fences) | transport | receiver CPU ~0.1 % of a core (Phase 1) | `benchmark_results.csv` |
| FlashAttention-2 varlen for chunked prefill (bottom-right causal + GQA) | runtime | 3090 Ti 8K/18 layers: 920 → 713 ms (1K chunks) | Phase 3 sizing runs |
| Fused decode path (vLLM RMSNorm / add+RMSNorm / RoPE / top-k softmax, M=8-padded lm_head, 1K KV buckets) | runtime | TPOT 36.0/40.5/40.9 → 32.5/34.9/37.3 ms | `results/inference_results_pre_fastprefill.csv` (tags `baseline` vs `optimized`) |
| Fused prefill path (same kernels; first chunk attends to its own K/V) | runtime | GB10 41.1 → 27.9 ms/layer; 3090 Ti 28.6 → 24.6 ms/layer @ 8K | `benchmarks/prefill_profile.py` |
| Chunk size of the split pipeline | scheduling | 8K TTFT: C=512 2730, 1024 1649, 2048 1288, 4096 **1193** ms | `inference_results*.csv` |
| Interleave one prefill chunk with one decode step | scheduling | concurrent decodes keep progressing while new KV arrives (T5–T7) | `results/protocol_tests.json` |
| Backpressure (4 KV slots/regions, "busy" + retry) | scheduling | 6 concurrent requests → 2 waited, all completed correctly | T6 |

## 6. Correctness

The **single-node reference** is HF transformers 5.5.0 `Qwen3MoeForCausalLM`, BF16, eager/SDPA, greedy, on the Spark (`results/reference/hf_*.pt`, generated by `inference/integration/hf_reference.py`).

| Run | p256 | p1k | p4k | p8k |
|---|---|---|---|---|
| our runtime, Spark-only, fast kernels (`results/validation_single_node_fast.json`) | 80/128 (HF margin 0.5) | 76/128 (near-tie, margin 0.125) | **128/128** | **128/128** |
| **split pipeline vs HF** (`results/validation_split_vs_reference.json`) | 80/128 (margin 0.5) | **128/128** | **128/128** | 53/128 (near-tie, margin 0.25) |
| split vs vLLM 0.19.0 tokens | — | **128/128** | **128/128** | 99/128 |
| first-token logits vs HF: cosine / top-1 / top-5 overlap | 0.9994 / ✓ / 5 | 0.9998 / ✓ / 5 | 0.9985 / ✓ / 4 | 0.9998 / ✓ / 5 |

- **Tolerance used:** greedy tokens must agree until the first step where HF's own top-1/top-2 logit margin is small. At logit magnitude around 20, one BF16 ulp is 0.125, and GEMM/attention kernels on SM 8.6 and SM 12.1 accumulate in different orders, so exact equality past a near-tie isn't expected. Every divergence above sits at a margin ≤ 0.5 (≤ 4 ulps), and once a token differs the continuations differ by construction.
- **p8k** has an exact HF tie (margin 0.0) at step 5. Different kernels in different runs pick either token there, which is why p8k shows 128/128 in one run and 53/128 in another.
- **The KV data itself is verified bit-exactly:** a GPU checksum is computed on the 3090 Ti before staging and again on the Spark after H2D, for every chunk of every verify-mode request (test T1).
- **Protocol tests T1–T7** (`results/protocol_tests.json`; the file now holds the 2026-12-21 rerun, in which T5 failed on the exact p8k tie described above — 4-way batched decode picked the other tied token at step 5; the split-path math is unchanged, and every other test passed): cancel during prefill or decode, partial transfer → timeout after 15 s → clean abort → slot reuse, 4-way concurrency, 6 requests on 4 slots (backpressure), and mixed split/local traffic. Concurrent outputs agree with sequential outputs for 73–128 tokens. Batched decode changes the M dimension of the GEMMs, which moves near-tie decisions; isolation failures would instead corrupt tokens immediately.

## 7. Limitations (honest list)

1. **This isn't conventional PD disaggregation.** The 3090 Ti runs only 18 of 48 layers of prefill. The Spark finishes prefill (layers 18–47) and then decodes. It's forced by memory: 24 GiB VRAM + 32 GB RAM < 56.9 GiB of BF16 weights.
2. **The TTFT benefit is bounded** by the Spark's 30/48 share of the prefill work. Moving more layers needs more VRAM on the prefill node, and CPU offload doesn't fit in RAM.
3. **Decode runs only on the Spark.** TPOT is 2–6 % worse than vLLM's (fused kernels but plain-PyTorch attention, separate q/k/v GEMMs). Total request latency for 128 tokens is therefore slightly worse than vLLM's (+1 % at 1K, +3 % at 4K/8K for C=2048; +2 % at 8K for C=4096). The split pays off when TTFT matters or when prefill load competes with decode.
4. **Batched decode scales poorly** (MoE expert fan-out plus per-sequence attention). Requests are capped at 4 concurrent sequences and 8448 tokens.
5. **Node A's 3090 Ti runs at PCIe Gen4 x8** (13.2 GB/s), because the slot is shared with the ConnectX-5. It also drives the desktop (~0.5 GiB VRAM, background utilization). L=18 leaves about 0.6 GiB of VRAM free.
6. **Mixed vLLM versions:** 0.18.0 on the 3090 Ti host vs 0.19.0 on the Spark. Only the stateless `fused_experts`, FA2 varlen and `_custom_ops` kernels are used, so this works, but it's a pinned, not identical, stack.
7. **Clock offset** between nodes is estimated NTP-style over the control channel. Only B-side timestamps (`b_stats`) use it. The reported TTFT/TPOT/total are single-clock (3090 Ti host) measurements.
8. **GPU utilization from nvidia-smi** on the 3090 Ti is polluted by the desktop. On the GB10 it reads 96 % whenever any kernel is resident, so it isn't a precise occupancy measure.
9. **Model load time on the Spark is about 6 minutes** (disk-bound safetensors reads). Copying 27 GB of shards to Node A stalled intermittently on its QLC NVMe.
10. **A tail exists only after the last chunk** (3.8–14 ms). Every other chunk's transfer is hidden behind compute.

## 8. Reproduce

Step-by-step commands, with the result file each one writes and the numbers to expect, are in
[`REPRODUCE.md`](../REPRODUCE.md). Exact software versions of both nodes are in `env/`.
