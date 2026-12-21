# Architecture (as built)

## 1. What it is, and what it isn't

**Layer-split BF16 prefill with an RDMA KV hand-off to a single-node BF16 decoder.**

| | Conventional PD disaggregation | This system |
|---|---|---|
| Prefill node holds the whole model | yes | **no**: the RTX 3090 Ti holds embeddings + layers 0–17 (21.5 GiB) |
| Prefill finished on the prefill node | yes | **no**: the Spark computes layers 18–47 of the prompt from the transferred boundary hidden state |
| KV produced remotely | all layers | layers 0–17 (37.5 % of the KV), plus the layer-18 input hidden state |
| Decode on one node, no per-token network hop | yes | **yes**: the Spark decodes all 48 layers |

Why: the BF16 weights are 56.9 GiB, while the 3090 Ti host has 24 GiB VRAM + 31 GiB RAM in total (see `model_deployment.md`). Precision was never changed.

## 2. Data path

```
RTX 3090 Ti host (A)                                                   DGX Spark (B)
prompt ids ─► embed ─► layers 0..17 (chunk c, BF16)                     full model resident (56.9 GiB unified)
                │  pack on GPU: [h_18 | K0 V0 | … | K17 V17]  (torch.cat on the compute stream)
                │  S1: cudaEventRecord(compute) → D2H stream waits
                ▼  cudaMemcpyAsync D2H ─► pinned ring slot (3 × 4 MiB, cudaHostAlloc + ibv_reg_mr once)
                   S2: post only when the slot's D2H event completed
                   RDMA WRITE_WITH_IMM(tag = slot<<24 | gen<<16 | chunk) ──100 GbE RoCEv2──►  pinned arena (4 × 430 MiB regions,
                   S3: slot reused only after the send CQE (remote ACK)                         registered once)
GPU proceeds with chunk c+1 meanwhile                                    R1: RECV CQE per piece ⇒ landed[tag] += byte_len
                                                                         wait(tag, bytes)==0 ⇒ whole chunk in host memory
                                                                         R2: H2D on the compute stream (after wait)
                                                                         ├─ K/V[0..17] → KV cache slot [kv_head, token, dim]
                                                                         └─ h_18 → layers 18..47 (chunk c) → KV[18..47]
                                                                         last chunk ⇒ final norm + lm_head ⇒ token 0
                                                                         decode loop (CUDA graphs, batched over active slots)
tokens ◄──────────────────────────────── TCP JSON control channel ───── {"t":"tok", …}
```

No GPUDirect RDMA is used on either side. The CPU only posts descriptors and polls completions; the payload moves by the GPU copy engines (D2H/H2D) and the NIC DMA.

## 3. Components

| Layer | Files | Role |
|---|---|---|
| Verbs primitives | `rdma/common.hpp`, `rdma/endpoint.hpp` | RC QP setup (GID index 5, MTU 4096), TCP bootstrap of QPN/PSN/GID/addr/rkey, WRITE/WRITE_WITH_IMM, CQ polling, checksum |
| Phase 1 benchmark | `rdma/sender.cpp`, `rdma/receiver.cpp` | host-memory WRITE bandwidth, latency, CPU, link utilization, verification |
| Staging transport | `cuda/staging.cu` (StagedSender) | pinned ring, D2H stream, progress thread, ordering S1–S3, error state |
| Receive + visibility | `cuda/synchronization.cu` (ArenaReceiver, GPU checksum/fill) | arena MR kept across reconnects, per-tag byte accounting R1, H2D helper R2 |
| C API / Python | `cuda/pdx_capi.cu`, `inference/integration/pdx.py` | ctypes binding (`build/<arch>/libpdx.so`) |
| Phase 2 benchmark | `rdma/gpu_rdma_sender.cpp`, `rdma/gpu_rdma_receiver.cpp` | GPU→GPU pipeline sweep + fault tests F1–F3 |
| Model runtime | `inference/integration/qwen3moe_rt.py` | BF16 Qwen3-MoE over any layer range; vLLM `fused_experts`, FA2 varlen, vLLM fused norm/RoPE/top-k kernels; CUDA-graph decode |
| Protocol | `inference/integration/protocol.py` | wire layout `pdx-kv-v1`, tags, JSON messages |
| Decode node | `inference/integration/decode_server.py` | slot/region allocation, timeouts, cancel/release, interleaved scheduler, batched decode |
| Prefill node + client | `inference/integration/prefill_worker.py` | chunked prefill of layers [0,L), packing, transfer, request API, timing |

## 4. Protocol (summary; full spec in `protocol.py`)

1. **open** `{T, L, C, layout}` → B validates the layout (`bf16`, 4 KV heads, head_dim 128, hidden 2048, 0 < L ≤ 24, T + max_new ≤ 8448) and allocates KV slot *s* with region generation *g*. It answers **opened** `{slot, gen, region_off}`, or **busy** (backpressure: A retries every 20 ms).
2. A streams chunk *c* to `region_off + c·C·bytes_per_token` with IMM tag `(s, g, c)`. In verify mode it first sends **chunk_sum** (a GPU checksum of the packed chunk).
3. B processes chunks strictly in order, each only after `wait(tag, n·bpt) == 0`. Then: H2D → (verify) → KV scatter → layers L..47. Decode starts only after the last chunk.
4. Once all its WRITEs have completed, A sends **release**. B reuses a slot/region only when the request is DONE/ABORTED **and** released, so a late WRITE can never land in a region owned by another request. The generation number in the tag also keeps stale completions from matching a new owner.
5. **tok** / **done** / **error** flow back. **cancel** works in either phase. A per-chunk timeout (15 s for the first chunk, 10 s after) aborts partial transfers.

## 5. Scheduling on the decode node

One GPU thread runs a loop:
- drain control messages
- process **at most one** ready prefill chunk
- run **one** batched decode step for all requests in DECODE state

Interleaving prefill chunks with decode steps stops a long prefill from stalling the decodes in flight.

Decode graphs are captured per (slot set, KV bucket), with buckets every 1024 tokens up to 8448. Batch-1 graphs for all 4 slots are pre-captured at start-up. Multi-slot sets are captured on first use, and the benchmarks warm them up.

## 6. KV-cache layout agreement

Both nodes run the same runtime code, so the cache layout is identical by construction: per layer `K, V: bf16 [max_seqs, 4, max_len, 128]`, RoPE already applied to K, matching HF's neox rotation with rope_theta 1e7.

The wire block per chunk is `[h (n×2048) | K_0 (4×n×128) | V_0 | … | K_{L-1} | V_{L-1}]`, which is 40,960 B/token for L=18. The decode node copies K_l/V_l views straight into `cache[l][slot, :, c0:c1]`, with no transposes or format conversion.

## 7. Choices that were measured

| Choice | Value | Why (measurement) |
|---|---|---|
| Split layer L | 18 | Most layers that fit the 3090 Ti with an 8K prefill (21.96 GiB peak of 22.8 GiB free). L=12 was slower (8K TTFT 1899 vs 1647 ms, earlier build). |
| Prompt chunk C | 2048 (≤ 4K prompts), 4096 (8K) | 8K TTFT: 512 → 2730, 1024 → 1649, 2048 → 1288, 4096 → 1193 ms |
| Staging | 4 MiB × 3 slots, 1 QP | double buffering is the knee; triple buffering and more QPs bring nothing at 100 GbE |
| Decode KV slots | 4 | 4 × 430 MiB arena + 3.3 GiB of KV cache; backpressure beyond that |

## 8. Known limitations

See `performance_report.md` §7. The main ones:
- the TTFT gain is capped by the Spark's 30/48 share of prefill
- decode is single-node by design, and its TPOT is about 2–6 % behind vLLM's
- batched MoE decode scales poorly
- the stacks are pinned but not identical (vLLM 0.18.0 on the 3090 Ti host vs 0.19.0 on the Spark)
