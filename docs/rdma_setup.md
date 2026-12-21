# RDMA Setup (RoCEv2, ConnectX-5 Ex ↔ ConnectX-7)

## 1. Configuration in use (unchanged from what was found; nothing was modified)

| | 3090 Ti host (A) | DGX Spark (B) |
|---|---|---|
| RDMA device / port | `mlx5_0` / 1 | `rocep1s0f0` / 1 |
| netdev / IP | `enp12s0f0np0` 10.10.10.1/24 | `enp1s0f0np0` 10.10.10.2/24 |
| Link | 100 GbE QSFP28 passive DAC, 1 m (Mellanox, PN `01FT719`), direct, no switch | same |
| MTU (Ethernet / RoCE path) | 9000 / 4096 | 9000 / 4096 |
| GID index (RoCEv2, IPv4-mapped) | **5** = `::ffff:10.10.10.1` | **5** = `::ffff:10.10.10.2` |
| Flow control | 802.3x global pause RX/TX on, no PFC/ECN | same |
| NIC firmware | 16.29.1016 | 28.45.4028 |
| Driver stack | inbox mlx5 (kernel 6.17), rdma-core 50.0 | inbox mlx5 (kernel 7.0 nvidia), rdma-core 50.0 |
| GPUDirect RDMA | not used | not supported on DGX Spark, not used |
| memlock limit | 4 GiB (enough: ring 12 MiB + benchmark buffers ≤ 768 MiB) | unlimited |

QP parameters (`rdma/common.hpp`):
- RC; path MTU 4096; GRH with `sgid_index` = 5 and `hop_limit` = 64
- timeout 14 (about 67 ms), retry_cnt 7, rnr_retry 7 (infinite)
- max_rd_atomic and max_dest_rd_atomic 16
- QPN, PSN (random 24-bit), GID, remote address, rkey and size are exchanged over TCP (ports 18515 / 18600)

## 2. Building without root on the 3090 Ti host

The host has the runtime libraries (`libibverbs1`, `ibverbs-providers`) but no development headers or perftest, and there's no passwordless sudo. The packages were *downloaded, not installed*, and unpacked into the project:

```bash
apt-get download libibverbs-dev librdmacm-dev perftest ibverbs-utils librdmacm1t64
for d in *.deb; do dpkg -x $d third_party/sysroot; done
```

- `Makefile` compiles against `third_party/sysroot/usr/include` and links the system `/usr/lib/x86_64-linux-gnu/libibverbs.so.1`.
- perftest runs as `LD_LIBRARY_PATH=third_party/sysroot/usr/lib/x86_64-linux-gnu third_party/sysroot/usr/bin/ib_write_bw …`.
- The Spark already had `libibverbs-dev` and `perftest`, so it builds natively (`make` picks `sm_121` and `/usr/local/cuda` 13.0).

Proposed, but **not done** (needs your sudo): `sudo apt install libibverbs-dev librdmacm-dev ibverbs-utils perftest` on the 3090 Ti host. With that, `third_party/sysroot` could go away.

## 3. Connectivity checks

```bash
ping 10.10.10.2                                   # 0.145 ms RTT
ssh spark 'ib_write_bw -d rocep1s0f0 -x 5 -F --report_gbits -a' &      # spark = NODE_B_SSH (config/cluster.env)
LD_LIBRARY_PATH=third_party/sysroot/usr/lib/x86_64-linux-gnu \
  third_party/sysroot/usr/bin/ib_write_bw -d mlx5_0 -x 5 -F --report_gbits -a 10.10.10.2   # 98.04 Gb/s
```

## 4. Phase 1: host-memory RDMA benchmark

- **Receiver (Spark):** `build/aarch64/receiver --dev rocep1s0f0 --gid 5 --port 18515 --bytes 256M`
- **Sender (3090 Ti):** `build/x86_64/sender --host 10.10.10.2 --qps 1 --qd 16 --csv out.csv`
- **Orchestrated, with the perftest baseline:** `python3 benchmarks/rdma_benchmark.py`, which writes `results/benchmark_results.csv`

Both buffers come from `cudaHostAlloc` and are registered once with `ibv_reg_mr`.

**Verification:** per size, the sender writes a fresh position-dependent pattern with WRITE_WITH_IMM. The receiver waits for the IMM completion and checksums the landed bytes. RC semantics put every byte of that WRITE in memory before the CQE. Results are in `performance_report.md` §2: 12.25 GB/s from 64 KiB up, p99 latency within 0.5 % of perftest, receiver CPU about 0.1 %.

## 5. Phase 2: GPU → pinned → RDMA → pinned → GPU

- **Receiver (Spark):** `scripts/spark_bg.sh gpu_rdma_receiver 900 build/aarch64/gpu_rdma_receiver --arena 1G`
- **Sender (3090 Ti):** `build/x86_64/gpu_rdma_sender --host 10.10.10.2 --sizes 96M,384M,768M --chunk 4M --slots 3 --iters 5 [--fault-tests]`
- **Sweep:** `python3 benchmarks/gpu_transfer_benchmark.py`, which writes `results/gpu_transfer.csv`

### Synchronization rules (implemented in `cuda/staging.cu` and `cuda/synchronization.cu`)

| Rule | Guarantee | Mechanism |
|---|---|---|
| S1 | D2H reads final data | event recorded on the producer stream; the D2H stream waits on it |
| S2 | the NIC reads final data from the slot | WRITE posted only after `cudaEventQuery(slot_event) == cudaSuccess` |
| S3 | a slot isn't overwritten while the NIC reads it | slot freed only on the WRITE's send completion (RC ACK) |
| R1 | the receiver knows a chunk is fully in host memory | every piece is a WRITE_WITH_IMM; RECV CQEs add `byte_len` per tag; complete when the sum reaches the expected bytes. Doesn't depend on ordering across QPs. |
| R2 | the GPU sees received bytes | H2D enqueued only after R1 (with an acquire fence), on the consumer's stream; consumers are ordered after it on that stream |

The negative test F1 shows that skipping R1/R2 corrupts data: the GPU checksum doesn't match.

### Error handling

| Failure | Behaviour |
|---|---|
| CQE error on the sender (e.g. remote access error) | the sender enters an error state, `wait()` returns −1 with the reason, and the owner recreates the sender (new QPs). The receiver keeps its arena MR and accepts the new connection. Test F3. |
| Sender vanishes mid-transfer | the receiver's `wait()` times out and reports the landed bytes (partial transfer). The receiver drops the dead connection when its TCP control socket closes. Test F2. |
| Handshake peer stuck | 10 s receive timeout on the bootstrap socket |
| Late WRITE of an aborted request | can't hit a reused region: regions are reused only after "release", and tags carry a generation |

## 6. Operational notes

- The arena accepts **one sender connection at a time**, which is all this topology needs. A new connection replaces a dropped one.
- Each side uses one busy-polling progress thread (about one core while transfers are active). The sender idles on a condition variable when it has nothing in flight.
- Running remote background processes: `scripts/spark_bg.sh NAME TIMEOUT CMD…`. It kills by name in a *separate* ssh session; a combined `pkill -f` matched its own shell during development.
