# Reproducing every result in this repo

Every number in `README.md` and `docs/performance_report.md` comes from a file in `results/`, and every file in
`results/` comes from one command below.

**Building the two-node setup from nothing (hardware, cabling, IP addresses, drivers, Python environments) and
running stock vLLM 0.35 across it is in [docs/SETUP_FROM_SCRATCH.md](docs/SETUP_FROM_SCRATCH.md). Start there.**
This file lists the command behind each result file.

All commands below are run on node A from the repo root, after `source scripts/cluster.sh`. That loads
[config/cluster.env](config/cluster.env), the only file with machine-specific values: IPs, NIC names, ssh alias and paths.

## 0. What you need

### Hardware (as used; full inventory in `docs/hardware_inventory.md`, raw dumps in `results/phase0/`)

| | Node A — prefill | Node B — decode |
|---|---|---|
| Machine | Ryzen 9 3950X, ASUS ROG Crosshair VIII Hero (X570), 32 GB RAM (31.2 GiB usable) | NVIDIA DGX Spark (GB10, 121 GiB unified memory) |
| GPU | RTX 3090 Ti 24 GiB, **PCIe Gen4 x8** (x8/x8 split with the NIC) | GB10, SM 12.1 |
| NIC | ConnectX-5 Ex EN `MCX516A-CDAT`, fw 16.29.1016, Gen4 x8 | ConnectX-7 (integrated), fw 28.45.4028 |
| Link | 100 GbE QSFP28 passive DAC, 1 m (Mellanox, PN `01FT719`), direct, no switch | |

### Network (nothing in this repo changes it; see `docs/rdma_setup.md` §1)

| | Node A | Node B |
|---|---|---|
| RDMA device / netdev | `mlx5_0` / `enp12s0f0np0` | `rocep1s0f0` / `enp1s0f0np0` |
| IP / MTU | 10.10.10.1/24, 9000 | 10.10.10.2/24, 9000 |
| RoCEv2 GID index | 5 (`::ffff:10.10.10.1`) | 5 (`::ffff:10.10.10.2`) |
| Flow control | 802.3x global pause on, no PFC/ECN | same |
| memlock | ≥ 1 GiB (`ulimit -l`) | unlimited |

Check with `ibv_devinfo -d <dev>` (port ACTIVE, active_mtu 4096) and `show_gids` (index 5 = RoCE v2, IPv4).
Different device names, IPs or GID index: change them in `config/cluster.env`. Every script and benchmark reads that file.
Ports used: 18515 (Phase 1), 18600 (data), 18601 (Phase 2 control), 18700 (inference control).

### Software (exact versions; full `pip freeze` of every environment in `env/`)

| | Node A | Node B |
|---|---|---|
| OS / kernel | Ubuntu 24.04.4, 6.17.0-23-generic | DGX OS 7.2.3 (Ubuntu 24.04.5), 7.0.0-1027-nvidia |
| Driver / CUDA toolkit | 580.159.03 / 12.8 (`/usr/local/cuda-12.8`) | 580.196.07 / 13.0 |
| Python env | anaconda base: Python 3.13.5, torch 2.10.0+cu128, vLLM 0.18.0, transformers 4.57.6 | conda env `vllm`: Python 3.12.13, torch 2.10.0+cu130, vLLM 0.19.0, transformers 5.5.0, flashinfer 0.6.6 |
| RDMA | rdma-core 50.0 runtime; headers/perftest from `scripts/setup_third_party.sh` | rdma-core 50.0 + `libibverbs-dev`, `perftest` 24.01 (system) |
| Extra | — | `accelerate 1.13.0` in `third_party/pylib` (HF reference only) |
| Stock-vLLM env (§5) | conda env `vllm035`: Python 3.12.16, vLLM 0.35.0, torch 2.14.0+cu130, NCCL 2.30.7, Ray 2.61.0 (`requirements/node_a_vllm035.txt`) | same (`requirements/node_b_vllm035.txt`) |

Only stateless vLLM kernels are used (`fused_experts`, FA2 varlen, `_custom_ops`), which is why the two vLLM
versions interoperate. The model is `Qwen/Qwen3-30B-A3B-Instruct-2507` @ `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`, BF16.

## 1. Set up (once)

```bash
source scripts/cluster.sh                                # loads config/cluster.env

# Node A
./scripts/setup_third_party.sh                           # RDMA headers + perftest (no root) + WikiText-2 (sha256-checked)
$NODE_A_PY scripts/fetch_model.py --node prefill --L 18  # shards with layers 0-17 + embeddings (~27 GB)
make                                                     # build/x86_64/{sender,receiver,gpu_rdma_*,libpdx.so}

# Node B (code is mirrored from A; weights, build and results stay per node)
./scripts/sync_spark.sh
on_b "make && $NODE_B_PY scripts/fetch_model.py --node decode --out $NODE_B_WEIGHTS"
on_b "$NODE_B_PY -m pip install --target third_party/pylib accelerate==1.13.0"
```

`results/prompts/prompts.json` (token ids of p256/p1k/p4k/p8k) is committed. To regenerate it:
`$NODE_A_PY inference/integration/prompts.py $NODE_A_WEIGHTS third_party/data/wikitext2_test.parquet results/prompts/prompts.json`.

## 2. Phase 0 — inventory

```bash
bash scripts/phase0_discovery.sh                      > results/phase0/inventory_3090ti.txt   # read-only
ssh $NODE_B_SSH 'bash -s' < scripts/phase0_discovery.sh > results/phase0/inventory_spark.txt
$NODE_A_PY benchmarks/phase0_copy_bw.py                                 # prints D2H/H2D GB/s (recorded in results/phase0/copy_bw.csv)
```
Expected: pinned H2D/D2H ≈ 13.5 GB/s on node A (Gen4 x8); `ib_write_bw` ≈ 98 Gb/s.

## 3. Phase 1 — host-memory RDMA

```bash
$NODE_A_PY benchmarks/rdma_benchmark.py            # -> results/benchmark_results.csv (our tool + perftest, one schema)
```
Expected: 12.25 GB/s for 64 KiB–256 MiB, all checksums OK, same as perftest.

## 4. Phase 2 — GPU → pinned staging → RDMA → GPU

```bash
$NODE_A_PY benchmarks/gpu_transfer_benchmark.py --iters 5             # -> results/gpu_transfer.csv
./scripts/spark_bg.sh gpu_rdma_receiver 600 build/aarch64/gpu_rdma_receiver --arena 1G --dev $NODE_B_RDMA_DEV --gid $RDMA_GID
build/x86_64/gpu_rdma_sender --host $NODE_B_IP --dev $NODE_A_RDMA_DEV --gid $RDMA_GID --sizes 384M --iters 1 --fault-tests   # F1-F3 PASS
```
Expected: 768 MiB in ≈ 71.5 ms with double buffering (vs ≈ 136–147 ms serial); F1 (unsynchronized H2D must
mismatch), F2 (crash → timeout → reconnect), F3 (out-of-bounds WRITE → error → recover) all PASS.

## 5. Phases 3–5 — inference

Reference outputs and baselines (node B, decode server **not** running):
```bash
on_b "PYTHONPATH=third_party/pylib $NODE_B_PY inference/integration/hf_reference.py $NODE_B_WEIGHTS results/prompts/prompts.json results/reference"
on_b "$NODE_B_PY benchmarks/vllm_baseline.py $NODE_B_WEIGHTS results/prompts/prompts.json results/vllm_baseline.csv"
on_b "$NODE_B_PY inference/integration/validate_single.py $NODE_B_WEIGHTS results/prompts/prompts.json results/reference"
scp "$NODE_B_SSH:$NODE_B_REPO/results/{vllm_baseline.csv,vllm_baseline_tokens.json,validation_single_node*.json}" results/
scp -r "$NODE_B_SSH:$NODE_B_REPO/results/reference" results/
```

Start the decode node (≈ 6 min to load 57 GiB), then run everything else from node A:
```bash
./scripts/spark_bg.sh decode_server 28800 $NODE_B_PY -u inference/integration/decode_server.py \
    --model $NODE_B_WEIGHTS --max-seqs 4 --pp-L 18          # wait for "[B] ready" in /tmp/pd_decode_server.log on node B

$NODE_A_PY inference/integration/test_protocol.py                             # T1-T7 (C=1024) -> results/protocol_tests.json
$NODE_A_PY inference/integration/validate_split.py                        # -> results/validation_split_vs_reference.json
$NODE_A_PY inference/integration/validate_split.py --mode pp              # -> results/validation_pp_vs_reference.json
$NODE_A_PY benchmarks/inference_benchmark.py --reps 3 --configs split:18:2048 split:18:4096 local:8192 --tag final
                                                                           # -> results/inference_results.csv
$NODE_A_PY benchmarks/concurrency_benchmark.py --n 1 2 4 --prompt p4k --configs local:8192 split:18:2048
                                                                           # -> results/concurrency_results.csv
$NODE_A_PY benchmarks/inference_benchmark.py --reps 3 --prompts p1k p4k p8k \
    --configs local:8192 split:18:2048 pp:18:2048 pp:18:4096 --out results/inference_results_pp.csv --tag pp
ssh $NODE_B_SSH "pkill -f decode_server.py"                               # stop node B when done
```

Per-layer decode timing that motivated pipelined decode (decode server stopped, so B has its memory back):
```bash
$NODE_A_PY benchmarks/decode_slice_profile.py $NODE_A_WEIGHTS 0 18 0          # node A
on_b "$NODE_B_PY benchmarks/decode_slice_profile.py $NODE_B_WEIGHTS 18 48 1"
on_b "$NODE_B_PY benchmarks/decode_slice_profile.py $NODE_B_WEIGHTS 0 48 1"
```

### Expected (batch 1, 128 tokens, medians)

| config | TTFT 1K / 4K / 8K (ms) | TPOT 1K / 4K / 8K (ms) |
|---|---|---|
| vLLM 0.19.0 on node B | 292 / 706 / 1381 | 31.5 / 32.9 / 34.8 |
| split L18 (C2048; C4096 at 8K) | 252 / 670 / 1193 | 32.3 / 34.5 / 37.2 |
| pp L18 (C2048; C4096 at 8K) | 251 / 660 / 1171 | 25.8 / 28.0 / 30.3 |

### Stock vLLM 0.35.0, pipeline parallel across both nodes via Ray (report §4.5)

Set up as in [docs/SETUP_FROM_SCRATCH.md](docs/SETUP_FROM_SCRATCH.md), steps 8–12: envs from `requirements/`, model
directory, Ray token. Then:

```bash
source scripts/cluster.sh
scripts/vllm_pp_serve.sh head                                       # node A
on_b "scripts/vllm_pp_serve.sh worker"                              # node B joins
nohup scripts/vllm_pp_serve.sh serve > logs/vllm_ray_pp.log 2>&1 &   # ready after ~1 min (first start: ~7 min of JIT on node B)
$NODE_A_PY benchmarks/vllm_server_bench.py http://$NODE_A_IP:8000 results/prompts/prompts.json results/vllm035_ray_pp_L16.csv vllm0.35_ray_pp_L16
kill %1; scripts/vllm_pp_serve.sh stop; on_b "scripts/vllm_pp_serve.sh stop"
```

The Spark-only vLLM 0.35 server used for comparison:
```bash
on_b "MAX_JOBS=6 nohup $NODE_B_VLLM035_BIN/vllm serve $VLLM_MODEL_PATH --served-model-name qwen3moe --dtype bfloat16 \
  --max-model-len 8448 --no-enable-prefix-caching --max-num-seqs 4 --seed 42 --max-num-batched-tokens 8448 \
  --gpu-memory-utilization 0.5 --attention-backend FLASHINFER --host $NODE_B_IP > /tmp/vllm_b_only.log 2>&1 &"
$NODE_A_PY benchmarks/vllm_server_bench.py http://$NODE_B_IP:8000 results/prompts/prompts.json results/vllm035_spark_only.csv vllm0.35_spark_only
```

Expected medians:
- PP L16: TTFT 250 / 682 / 1354 ms, TPOT 24.6 / 25.7 / 27.1 ms.
- Spark only: TTFT 308 / 730 / 1410 ms, TPOT 30.8 / 32.2 / 34.0 ms.

### Prefix caching (report §4.6)

Four server configurations, each measured with the same client. Start the PP pair as above (`head` / `worker`), then:

```bash
source scripts/cluster.sh
PREFIX_CACHE=0 nohup scripts/vllm_pp_serve.sh serve > logs/pc_pp_off.log 2>&1 &     # wait for "Application startup complete"
$A_VLLM_PY benchmarks/prefix_cache_bench.py http://$NODE_A_IP:8000 results/prompts/prompts.json results/prefix_cache_pp_off.csv pp_L16_cache_off
kill %1; sleep 15
PREFIX_CACHE=1 nohup scripts/vllm_pp_serve.sh serve > logs/pc_pp_on.log 2>&1 &
$A_VLLM_PY benchmarks/prefix_cache_bench.py http://$NODE_A_IP:8000 results/prompts/prompts.json results/prefix_cache_pp_on.csv pp_L16_cache_on
kill %1; scripts/vllm_pp_serve.sh stop; on_b "scripts/vllm_pp_serve.sh stop"

# node B only. spark_bg.sh restarts the server under the same name; wait for "Application startup complete"
# in /tmp/pd_vllm_single.log on node B
./scripts/spark_bg.sh vllm_single 7200 env PREFIX_CACHE=0 scripts/vllm_single_serve.sh
$A_VLLM_PY benchmarks/prefix_cache_bench.py http://$NODE_B_IP:8000 results/prompts/prompts.json results/prefix_cache_b_only_off.csv b_only_cache_off --ref results/vllm035_spark_only_tokens.json
./scripts/spark_bg.sh vllm_single 7200 env PREFIX_CACHE=1 scripts/vllm_single_serve.sh
$A_VLLM_PY benchmarks/prefix_cache_bench.py http://$NODE_B_IP:8000 results/prompts/prompts.json results/prefix_cache_b_only_on.csv b_only_cache_on --ref results/vllm035_spark_only_tokens.json
on_b "pkill -f -- 'vllm_single_serv[e]'"                                              # stop
```

Expected (PP, cache on): 2nd send of 8K ≈ 91 ms, shared-8K questions ≈ 160 ms, multi-turn ≈ 130 ms. Cold requests are
the same as with the cache off. Start the node B server with `spark_bg.sh`, not a plain `ssh ... &`: a plain
backgrounded ssh launch hung the ssh session, and that server instance ran slow (see `docs/operations_log.md`).

## 6. What will and will not match exactly

- **Timings** reproduced within a few % across sessions; first runs after a server start include JIT/graph
  warm-up and are excluded (every benchmark does one unrecorded warm-up per prompt). Node B's Spark-only 8K
  TTFT was noisy in one session (1330–2222 ms); compare medians.
- **Tokens:** greedy decoding is deterministic per build, but BF16 kernels on SM 8.6 and SM 12.1 round differently.
  Divergences from the HF reference occur only at near-ties (HF top-1/top-2 margin ≤ 0.5; p8k step 5 is an exact
  tie, 0.0). Batched decode (T5–T7) can flip such ties too; see `docs/performance_report.md` §6.
- **Random inputs** (synthetic prefixes in the profilers) use seed 42.
- The KV/hidden data itself is verified bit-exactly with GPU checksums in verify mode (T1).
