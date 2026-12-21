# Operations Log — every change made to either machine

No drivers, firmware, kernel modules, NIC settings (MTU, PFC, GIDs, IPs), system packages or existing
Python environments were modified on either node. sudo was never used.

## 3090 Ti host (node A, x86_64)

| What | Where | Size | Undo |
|---|---|---|---|
| Project tree (code, docs, results) | `~/Desktop/disaggregated_Inf/` | — | delete folder |
| RDMA headers + perftest unpacked from .deb (no install) | `third_party/sysroot/` | ~6 MB | delete |
| WikiText-2 test parquet (prompt source) | `third_party/data/wikitext2_test.parquet` | 0.7 MB | delete |
| Model shards 1–7 + tokenizer/config (rev 0d7cf239…), copied from the Spark with rsync | `weights/Qwen3-30B-A3B-Instruct-2507/` | 27 GB | delete |
| Build outputs | `build/x86_64/` | <1 MB | `make clean` |
| Temporary `ubuntu:24.04` containers for Phase 0 perftest (`--rm`, nothing left behind) | docker | — | — |

## DGX Spark (node B, aarch64)

| What | Where | Size | Undo |
|---|---|---|---|
| HF download of `Qwen/Qwen3-30B-A3B-Instruct-2507` @ 0d7cf239… | `~/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507` | 57 GB | delete dir |
| Code mirror (`scripts/sync_spark.sh`) + symlink `model` → snapshot | `~/disaggregated_Inf/` | — | delete folder |
| `accelerate 1.13.0` installed with `pip --target` (the env itself is unchanged) | `~/disaggregated_Inf/third_party/pylib` | 2 MB | delete |
| HF reference outputs, validation JSON, vLLM baseline CSV | `~/disaggregated_Inf/results/` (also copied to the 3090 Ti host) | 3 MB | delete |
| Logs of background runs | `/tmp/pd_*.log`, `~/disaggregated_Inf/logs/` | small | delete |
| Long-running process `decode_server.py`: stopped at the end of the session; restart with the Quick start in README | GPU | 74 GB unified while running | — |

## Network usage

All benchmark traffic used the dedicated 10.10.10.0/24 100 GbE link. Ports: 18515 (Phase 1), 18600 (pdx data bootstrap), 18601 (Phase 2 control), 18700 (inference control).

## Proposed (not done, need your sudo)

- 3090 Ti host: `sudo apt install libibverbs-dev librdmacm-dev ibverbs-utils perftest` (would replace `third_party/sysroot`).
- 3090 Ti host: run headless, or move the display to another GPU, for cleaner GPU-utilization numbers and ~0.5 GiB more VRAM (would allow L=18 with more headroom).
- Optional: put the GPU back at x16 (that would take the NIC's x8 lanes on this board, so probably not desirable).

## Follow-up 2026-12-21: decode-slice timing (role-swap question)

Script: `benchmarks/decode_slice_profile.py` (written as a scratch `decode_slice.py` at the time and copied to the Spark as `/tmp/pd_decode_slice.py`; moved into the repo unchanged apart from its import path) — batch-1 CUDA-graph decode step over a layer slice, 100 reps after an 8K random prefix.

```
# 3090 Ti host (lm_head replaced by an 8-row dummy; shards 1–7 only)
python benchmarks/decode_slice_profile.py weights/Qwen3-30B-A3B-Instruct-2507 0 18 0
# Spark
PYTHONPATH=~/disaggregated_Inf/third_party/pylib ~/miniconda3/envs/vllm/bin/python benchmarks/decode_slice_profile.py model 18 48 1
PYTHONPATH=~/disaggregated_Inf/third_party/pylib ~/miniconda3/envs/vllm/bin/python benchmarks/decode_slice_profile.py model 0 48 1
```

| slice | node | pos 1000 | pos 4200 | pos 8300 (ms/step) |
|---|---|---|---|---|
| layers 0–17 | 3090 Ti | 3.92 | 4.89 | 5.65 |
| layers 18–47 + head | Spark | 20.56 | 22.41 | 23.77 |
| layers 0–47 + head | Spark | 31.49 | 34.21 | 36.89 |

Compute-only sum for a layer-split decode is 24.5 / 27.3 / 29.4 ms, about 20 % below the Spark only. The per-token network hop was not measured. No system change was made; both runs exited.

## Follow-up 2026-12-21: pipelined decode ("pp") implemented and measured

Code: `qwen3moe_rt.py` (decode from layer l_from with an input hidden state; hidden-state output without lm_head; graph key now includes l_from), `decode_server.py` (`pp` requests, `--pp-L`), `prefill_worker.py` (`mode="pp"`, `pp_decode=True`), `protocol.py` (doc), `inference_benchmark.py` (`pp:L:C` configs), `validate_split.py` (`--mode pp`). Pre-change copies kept in the session scratchpad only.

```
./scripts/sync_spark.sh
./scripts/spark_bg.sh decode_server 28800 ~/miniconda3/envs/vllm/bin/python -u \
    inference/integration/decode_server.py --model model --max-seqs 4 --pp-L 18
python inference/integration/validate_split.py --mode pp --L 18 --C 2048
python benchmarks/inference_benchmark.py --reps 3 --prompts p1k p4k p8k \
    --configs local:8192 split:18:2048 pp:18:2048 pp:18:4096 --out results/inference_results_pp.csv --tag pp
python inference/integration/test_protocol.py      # overwrote results/protocol_tests.json (T5 tie, see report §6)
```

Decode server on the Spark stopped at the end of this follow-up.

## Follow-up 2026-12-21: stock vLLM 0.35.0 with pipeline parallelism across both nodes

Goal: run the same layer split with unmodified vLLM (latest release, 0.35.0, published 2026-12-08) and compare.
Existing environments untouched; new conda envs `vllm035` on both nodes (Python 3.12).

```bash
conda create -y -n vllm035 python=3.12; ~/anaconda3/envs/vllm035/bin/pip install vllm==0.35.0           # 3090 Ti
ssh spark '~/miniconda3/bin/conda create -y -n vllm035 python=3.12; ~/miniconda3/envs/vllm035/bin/pip install vllm==0.35.0'
# both: vllm 0.35.0, torch 2.14.0+cu130, NCCL 2.30.7 (verified with a bf16 matmul on each GPU)
# model path ~/models/Qwen3-30B-A3B-Instruct-2507 on both (Spark: symlink; 3090 Ti: symlinks + trimmed index, REPRODUCE.md)
~/anaconda3/envs/vllm035/bin/pip install py-spy   # unusable without ptrace rights; stacks taken via faulthandler instead
```

Problems hit, in order (all resolved with launch flags; no vLLM code changed):
1. Uncapped FlashInfer JIT build of `fused_moe_120` (dozens of nvcc/cicc) + `gpu_memory_utilization 0.75`
   exhausted the Spark's unified 121 GB; sshd stopped answering for ~3 min. Killed my processes by PID once
   reachable. Fix: `MAX_JOBS=6`, Spark util 0.5; a watchdog killed vLLM if Spark available RAM < 10 GB.
2. vLLM's index check: "Weight files referenced in index but missing" on the 3090 Ti (7 of 16 shards).
   Fix: trimmed index listing only local shards (rank 0 needs 7,075 tensors, all present).
3. `cudaErrorUnsupportedPtxVersion` in `_vllm_fa2_C.varlen_fwd` on GB10: the wheel is built with CUDA 13.2 and
   FA2 carries only sm_80 SASS; driver 580.196.07 (CUDA 13.0) cannot JIT 13.2 PTX. Driver not changed (spec).
   Fix: `--attention-backend FLASHINFER` (JIT with the Spark's own nvcc 13.0).
4. Startup deadlock: sm121 ran a FlashInfer autotune (dummy forward runs) that sm86 skipped.
   Fix: `--moe-backend triton --disable-flashinfer-autotune` on both ranks.
5. 3090 Ti memory: util 0.97 -> CUDA OOM committing KV; 0.95 -> 0.20 GiB KV < 0.29 GiB needed for 8448 tokens;
   1.0 (extensible KV) -> "0 blocks fit". Fix: `--kv-cache-memory 360000000` (9,728 tokens).
6. Startup deadlock: with `--kv-cache-memory` on rank 0 only, rank 1 kept the extensible KV cache and waited in
   `_min_across_ranks` all_reduce (gpu_worker.py:1021, found via a faulthandler SIGUSR1 dump).
   Fix: `--kv-cache-memory` on both ranks (Spark 2 GB).
7. First request OOM on the 3090 Ti with 2048-token chunks (activations not profiled when KV size is fixed).
   Fix: `--max-num-batched-tokens 1024`.

NCCL confirmed `NET/IB` on mlx5_0 / rocep1s0f0, GID 5, `GDR 0`.

```bash
scripts/vllm_pp_serve.sh 1   # Spark (headless), then on the 3090 Ti:
scripts/vllm_pp_serve.sh 0
python benchmarks/vllm_server_bench.py http://10.10.10.1:8000 results/prompts/prompts.json results/vllm035_pp_L18.csv vllm0.35_pp_L18_C1024
# Spark-only 0.35 server (flags in REPRODUCE.md), then:
python benchmarks/vllm_server_bench.py http://10.10.10.2:8000 results/prompts/prompts.json results/vllm035_spark_only.csv vllm0.35_spark_only
```

Results in docs/performance_report.md §4.5. All vLLM 0.35 processes on both nodes stopped at the end.

### Follow-up: same experiment launched through Ray, with root-cause fixes (2026-12-21)

```bash
pip install "ray[default]==2.61.0"        # into both vllm035 envs; torch/vLLM unchanged
ray get-auth-token --generate             # Ray 2.61 requires token auth; token copied to the Spark's ~/.ray (600)
scripts/vllm_pp_serve.sh head | worker | serve | stop     # rewritten for Ray
```

- vLLM copies `NCCL_*`/`VLLM_*` from the Ray head to all workers (vllm/ray/ray_env.py), so per-node NIC values
  would be wrong on the Spark. Root fix: device lists valid on both nodes (`NCCL_IB_HCA==mlx5_0:1,rocep1s0f0:1`,
  `NCCL_SOCKET_IFNAME=enp12s0f0np0,enp1s0f0np0`); node IPs come from `ray start --node-ip-address`; GLOO_SOCKET_IFNAME
  (not copied) set per raylet. NCCL log confirmed each node picked its own device (mlx5_0 / rocep1s0f0, RoCE).
- With one command line for both ranks, the mp-only deadlock from a one-sided `--kv-cache-memory` cannot occur;
  all memory flags were dropped (vLLM defaults, extensible KV cache on both ranks).
- L18 and L17 then fail cleanly: vLLM keeps KV_CACHE_MARGIN_FLOOR_BYTES = 1 GiB plus the activation peak
  (0.47 GiB) free (vllm/v1/worker/extensible_kv_cache.py: measure_kv_cache_bytes). L17: 1.52 GiB free after warmup
  -> 32 blocks (0.07 GiB) < 0.27 GiB needed. L16: 2.68 GiB free -> 39,936 KV tokens. L16 adopted.
- Ray L16 vs mp L16 (same flags): within 0.5 %, identical tokens.
- Remaining workaround flags and their root fixes (not applied): FLASHINFER attention <- Spark driver supporting
  CUDA 13.2 (driver change, spec requires a proposal first); triton MoE + no FlashInfer autotune <- upstream vLLM fix
  for per-arch autotune decisions under PP.

Results: results/vllm035_ray_pp_L16.csv, results/vllm035_mp_pp_L16.csv (report §4.5). Ray stopped and all vLLM
processes ended on both nodes.

## Follow-up 2026-12-21: single config file, from-scratch guide, privacy cleanup

- `config/cluster.env` now holds every machine-specific value. Scripts read it through `scripts/cluster.sh`, and
  Python reads it through `inference/integration/cluster.py`. Node B is reached through the ssh alias `spark`: a
  `Host spark` block was appended to `~/.ssh/config` on node A (remove that block to undo).
- `scripts/prepare_vllm_model.py` replaces the manual symlink/index steps. It removes an old symlink at
  VLLM_MODEL_PATH without touching its target, and refuses a real directory or the weights directory itself.
  An earlier draft would have followed node B's existing symlink and overwritten the real shards; it was never run
  on node B.
- `scripts/cluster.sh`: an already-set variable no longer makes `set -e` scripts exit when the config is sourced twice.
- `requirements/node_{a,b}_vllm035.txt`: exact freezes of the vLLM 0.35 envs (py-spy dropped). Both resolve with
  `pip install --dry-run`.
- Removed the user name, hostnames, LAN/Tailscale addresses and a private project path from all files.
- Verified end to end with the config-driven scripts: Ray head + worker, `vllm serve`, a chat request answered,
  then everything stopped on both nodes.

## Follow-up 2026-12-21: prefix caching (KV reuse) measured, report §4.6

Plan: measure KV reuse with vLLM's own prefix cache before adding any KV tier/machine. 4 configs × 3 scenarios
(repeat, shared 8K context, multi-turn).

Changes:
- `scripts/vllm_pp_serve.sh`: `PREFIX_CACHE=1` → `--enable-prefix-caching --enable-prompt-tokens-details`
  (default unchanged: `--no-enable-prefix-caching`).
- `scripts/vllm_single_serve.sh` (new): node-B-only vLLM 0.35 with the same switch. `GPU_UTIL` default 0.6: at 0.5,
  startup failed in this session ("0.77 GiB KV cache is needed … available 0.09 GiB").
- `benchmarks/prefix_cache_bench.py` (new).

Runs: PP cache off → `results/prefix_cache_pp_off.csv`, PP cache on → `_pp_on`, node B only cache off → `_b_only_off`,
node B only cache on → `_b_only_on`. Commands are in REPRODUCE.md, "Prefix caching".

Issues found and fixed during the work:
1. The first draft of the benchmark reused one random salt across scenarios, so the "cold" first requests of the
   shared and multi-turn scenarios were already cached (q0 = 167 ms instead of ~1.36 s). Fixed with one salt per
   (scenario, rep). A and B were rerun, and the first results were discarded.
2. Node-B-only, cache-off run 1 was launched with a plain `ssh … setsid nohup … &`. That ssh session hung, and the
   server instance it started measured 1K TTFT at ~1045 ms (p4k/p8k ~5 % slow too). Replaying the same request on a
   server started with `scripts/spark_bg.sh` gave 326 ms, and a length sweep (512–4112 tokens) was normal. The run was
   discarded and redone on the clean server, and node B servers are now always started with `spark_bg.sh`. Root cause
   of the slow instance: not determined.
3. Divergences with the cache on (PP step 103, node B only step 48) have top-1/top-2 logprob margin 0.0 (exact ties).
   The benchmark now reports this margin.

All servers on both nodes and the Ray cluster were stopped at the end.
