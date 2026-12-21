# Reproducing every result in this repo

Every number in `README.md` and `docs/performance_report.md` comes from a file in `results/`, and every file in
`results/` comes from one command below. Run them in order on the same two machines (or equivalent ones).

## 0. What you need

### Hardware (as used; full inventory in `docs/hardware_inventory.md`, raw dumps in `results/phase0/`)

| | Node A — prefill | Node B — decode |
|---|---|---|
| Machine | Ryzen 9 3950X, ASUS ROG Crosshair VIII Hero (X570), 31 GiB RAM | NVIDIA DGX Spark (GB10, 121 GiB unified memory) |
| GPU | RTX 3090 Ti 24 GiB, **PCIe Gen4 x8** (x8/x8 split with the NIC) | GB10, SM 12.1 |
| NIC | ConnectX-5 Ex, fw 16.29.1016, Gen4 x8 | ConnectX-7 (integrated), fw 28.45.4028 |
| Link | 100 GbE DAC, direct, no switch | |

### Network (nothing in this repo changes it; see `docs/rdma_setup.md` §1)

| | Node A | Node B |
|---|---|---|
| RDMA device / netdev | `mlx5_0` / `enp12s0f0np0` | `rocep1s0f0` / `enp1s0f0np0` |
| IP / MTU | 10.10.10.1/24, 9000 | 10.10.10.2/24, 9000 |
| RoCEv2 GID index | 5 (`::ffff:10.10.10.1`) | 5 (`::ffff:10.10.10.2`) |
| Flow control | 802.3x global pause on, no PFC/ECN | same |
| memlock | ≥ 1 GiB (`ulimit -l`) | unlimited |

Check with `ibv_devinfo -d <dev>` (port ACTIVE, active_mtu 4096) and `show_gids` (index 5 = RoCE v2, IPv4).
Different device names, IPs or GID index: pass `--dev/--gid/--host` to the binaries and `SPARK=user@host` to the scripts.
Ports used: 18515 (Phase 1), 18600 (data), 18601 (Phase 2 control), 18700 (inference control).

### Software (exact versions; full `pip freeze` of both environments in `env/`)

| | Node A | Node B |
|---|---|---|
| OS / kernel | Ubuntu 24.04.4, 6.17.0-23-generic | DGX OS 7.2.3 (Ubuntu 24.04.5), 7.0.0-1027-nvidia |
| Driver / CUDA toolkit | 580.159.03 / 12.8 (`/usr/local/cuda-12.8`) | 580.196.07 / 13.0 |
| Python env | anaconda base: Python 3.13.5, torch 2.10.0+cu128, vLLM 0.18.0, transformers 4.57.6 | conda env `vllm`: Python 3.12.13, torch 2.10.0+cu130, vLLM 0.19.0, transformers 5.5.0, flashinfer 0.6.6 |
| RDMA | rdma-core 50.0 runtime; headers/perftest from `scripts/setup_third_party.sh` | rdma-core 50.0 + `libibverbs-dev`, `perftest` 24.01 (system) |
| Extra | — | `accelerate 1.13.0` in `third_party/pylib` (HF reference only) |

Only stateless vLLM kernels are used (`fused_experts`, FA2 varlen, `_custom_ops`), which is why the two vLLM
versions interoperate. The model is `Qwen/Qwen3-30B-A3B-Instruct-2507` @ `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`, BF16.

## 1. Set up (once)

```bash
export SPARK=spark                       # ssh target of node B (scripts default to this)
export SPARK_PY='~/miniconda3/envs/vllm/bin/python'  # Python of the vllm env on node B

# Node A
git clone <this repo> disaggregated_Inf && cd disaggregated_Inf
./scripts/setup_third_party.sh                      # RDMA headers + perftest (no root) + WikiText-2 (sha256-checked)
python scripts/fetch_model.py --node prefill --L 18 # shards 1-6: layers 0-17 + embeddings (~23 GB)
make                                                # build/x86_64/{sender,receiver,gpu_rdma_*,libpdx.so}

# Node B (code is mirrored from A; weights, build and results stay per node)
./scripts/sync_spark.sh
ssh $SPARK "cd ~/disaggregated_Inf && make && $SPARK_PY scripts/fetch_model.py --node decode --out model"
ssh $SPARK "cd ~/disaggregated_Inf && $SPARK_PY -m pip install --target third_party/pylib accelerate==1.13.0"
```

`results/prompts/prompts.json` (token ids of p256/p1k/p4k/p8k) is committed. To regenerate it:
`python inference/integration/prompts.py weights/Qwen3-30B-A3B-Instruct-2507 third_party/data/wikitext2_test.parquet results/prompts/prompts.json`.

## 2. Phase 0 — inventory

```bash
bash scripts/phase0_discovery.sh                > results/phase0/inventory_3090ti.txt   # read-only
ssh $SPARK 'bash -s' < scripts/phase0_discovery.sh > results/phase0/inventory_spark.txt
python benchmarks/phase0_copy_bw.py                                 # prints D2H/H2D GB/s (recorded in results/phase0/copy_bw.csv)
```
Expected: pinned H2D/D2H ≈ 13.5 GB/s on node A (Gen4 x8); `ib_write_bw` ≈ 98 Gb/s.

## 3. Phase 1 — host-memory RDMA

```bash
python benchmarks/rdma_benchmark.py            # -> results/benchmark_results.csv (our tool + perftest, one schema)
```
Expected: 12.25 GB/s for 64 KiB–256 MiB, all checksums OK, same as perftest.

## 4. Phase 2 — GPU → pinned staging → RDMA → GPU

```bash
python benchmarks/gpu_transfer_benchmark.py --iters 5                  # -> results/gpu_transfer.csv
./scripts/spark_bg.sh gpu_rdma_receiver 600 build/aarch64/gpu_rdma_receiver --arena 1G
build/x86_64/gpu_rdma_sender --host 10.10.10.2 --sizes 384M --iters 1 --fault-tests   # F1-F3 PASS
```
Expected: 768 MiB in ≈ 71.5 ms with double buffering (vs ≈ 136–147 ms serial); F1 (unsynchronized H2D must
mismatch), F2 (crash → timeout → reconnect), F3 (out-of-bounds WRITE → error → recover) all PASS.

## 5. Phases 3–5 — inference

Reference outputs and baselines (node B, decode server **not** running):
```bash
ssh $SPARK "cd ~/disaggregated_Inf && PYTHONPATH=third_party/pylib $SPARK_PY inference/integration/hf_reference.py model results/prompts/prompts.json results/reference"
ssh $SPARK "cd ~/disaggregated_Inf && $SPARK_PY benchmarks/vllm_baseline.py model results/prompts/prompts.json results/vllm_baseline.csv"
ssh $SPARK "cd ~/disaggregated_Inf && $SPARK_PY inference/integration/validate_single.py model results/prompts/prompts.json results/reference"
scp $SPARK:disaggregated_Inf/results/{vllm_baseline.csv,vllm_baseline_tokens.json,validation_single_node*.json} results/
scp -r $SPARK:disaggregated_Inf/results/reference results/
```

Start the decode node (≈ 6 min to load 57 GiB), then run everything else from node A:
```bash
./scripts/spark_bg.sh decode_server 28800 $SPARK_PY -u inference/integration/decode_server.py \
    --model model --max-seqs 4 --pp-L 18          # wait for "[B] ready" in /tmp/pd_decode_server.log on node B

python inference/integration/test_protocol.py                             # T1-T7 (C=1024) -> results/protocol_tests.json
python inference/integration/validate_split.py                             # -> results/validation_split_vs_reference.json
python inference/integration/validate_split.py --mode pp                   # -> results/validation_pp_vs_reference.json
python benchmarks/inference_benchmark.py --reps 3 --configs split:18:2048 split:18:4096 local:8192 --tag final
                                                                           # -> results/inference_results.csv
python benchmarks/concurrency_benchmark.py --n 1 2 4 --prompt p4k --configs local:8192 split:18:2048
                                                                           # -> results/concurrency_results.csv
python benchmarks/inference_benchmark.py --reps 3 --prompts p1k p4k p8k \
    --configs local:8192 split:18:2048 pp:18:2048 pp:18:4096 --out results/inference_results_pp.csv --tag pp
ssh $SPARK "pkill -f decode_server.py"                                     # stop node B when done
```

Per-layer decode timing that motivated pipelined decode (decode server stopped, so B has its memory back):
```bash
python benchmarks/decode_slice_profile.py weights/Qwen3-30B-A3B-Instruct-2507 0 18 0            # node A
ssh $SPARK "cd ~/disaggregated_Inf && $SPARK_PY benchmarks/decode_slice_profile.py model 18 48 1"
ssh $SPARK "cd ~/disaggregated_Inf && $SPARK_PY benchmarks/decode_slice_profile.py model 0 48 1"
```

### Expected (batch 1, 128 tokens, medians)

| config | TTFT 1K / 4K / 8K (ms) | TPOT 1K / 4K / 8K (ms) |
|---|---|---|
| vLLM 0.19.0 on node B | 292 / 706 / 1381 | 31.5 / 32.9 / 34.8 |
| split L18 (C2048; C4096 at 8K) | 252 / 670 / 1193 | 32.3 / 34.5 / 37.2 |
| pp L18 (C2048; C4096 at 8K) | 251 / 660 / 1171 | 25.8 / 28.0 / 30.3 |

## 6. What will and will not match exactly

- **Timings** reproduced within a few % across sessions; first runs after a server start include JIT/graph
  warm-up and are excluded (every benchmark does one unrecorded warm-up per prompt). Node B's Spark-only 8K
  TTFT was noisy in one session (1330–2222 ms); compare medians.
- **Tokens:** greedy decoding is deterministic per build, but BF16 kernels on SM 8.6 and SM 12.1 round differently.
  Divergences from the HF reference occur only at near-ties (HF top-1/top-2 margin ≤ 0.5; p8k step 5 is an exact
  tie, 0.0). Batched decode (T5–T7) can flip such ties too; see `docs/performance_report.md` §6.
- **Random inputs** (synthetic prefixes in the profilers) use seed 42.
- The KV/hidden data itself is verified bit-exactly with GPU checksums in verify mode (T1).
