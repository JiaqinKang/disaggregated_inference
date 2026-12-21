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
