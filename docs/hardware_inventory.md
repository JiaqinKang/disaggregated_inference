# Phase 0 — Hardware Inventory, Network Topology, RDMA Capability

> Status: collected in Phase 0. Later phases confirmed it (no hardware/driver changes were made). The 3090 Ti host's missing RDMA dev packages were handled without root by unpacking them into `third_party/sysroot` (see `rdma_setup.md`).

Collected 2026-12-20. Raw output: `results/phase0/inventory_3090ti.txt`, `results/phase0/inventory_spark.txt`
(regenerate with `scripts/phase0_discovery.sh`; it only reads system state).

## 1. Node inventory

| | Node A — Prefill | Node B — Decode |
|---|---|---|
| CPU | AMD Ryzen 9 3950X, 16C/32T, x86_64, 1 NUMA node | GB10 Grace, 10× Cortex-X925 + 10× Cortex-A725, aarch64 |
| OS / kernel | Ubuntu 24.04.4, 6.17.0-23-generic | Ubuntu 24.04.5 (DGX OS 7.2.3), 7.0.0-1027-nvidia |
| GPU | RTX 3090 Ti, GA102, SM 8.6, 24 GiB GDDR6X | GB10 Blackwell, SM 12.1, unified memory |
| GPU driver | 580.159.03 (CUDA 13.0 driver API) | 580.196.07 (CUDA 13.0 driver API) |
| CUDA toolkit | 12.8 (`/usr/local/cuda-12.8`, `nvcc` not on PATH) | 13.0 (V13.0.88) |
| Host RAM | **32 GB** installed, 31.2 GiB usable (25 GiB available), 8 GiB swap | 121 GiB unified (114 GiB available), 15 GiB swap |
| GPU memory free | ~24 GiB, of which ~0.5 GiB is used by Xorg/GNOME (the GPU drives the display) | shared with the CPU, no separate VRAM |
| Disk free | 84 GiB of 444 GiB (`/`, Intel 660p NVMe) | 311 GiB of 3.7 TiB |
| NIC | ConnectX-5 Ex EN `MCX516A-CDAT` (MT28800, PSID MT_0000000013), dual-port 100 GbE QSFP28 | ConnectX-7 (MT2910, PSID NVD0000000087), integrated |
| NIC firmware | 16.29.1016 | 28.45.4028 |
| RDMA driver | in-kernel mlx5_core/mlx5_ib (no MLNX_OFED), rdma-core 50.0 libs | in-kernel mlx5_core/mlx5_ib, rdma-core 50.0 |
| RDMA userspace | `libibverbs1` and `ibverbs-providers` only: **no `libibverbs-dev`, `perftest` or `ibverbs-utils`** | full: `libibverbs-dev`, `librdmacm-dev`, `perftest` 24.01, `ibverbs-utils` |
| Memlock limit | 4 GiB (`ulimit -l` = 4094956 KiB) | unlimited |
| nvidia-peermem | not loaded | not loaded (GPUDirect RDMA isn't supported on Spark anyway, so it won't be used) |
| sudo | needs a password (I didn't use it) | needs a password (I didn't use it) |
| Python / ML stack | anaconda base: Py 3.13, torch 2.10.0+cu128, vLLM 0.18.0; env `final`: torch 2.8, vLLM 0.10.2; Docker images `vllm/vllm-openai:v0.19.0`, `v0.16.0` | conda env `vllm`: Py 3.12, torch 2.10.0+cu130, vLLM 0.19.0, flashinfer 0.6.6; Docker `nvcr.io/nvidia/vllm:26.03.post1-py3` (vLLM 0.17.1) |
| Model cache | no Qwen3-30B weights | `Qwen/Qwen3-30B-A3B` @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` (BF16, 16 shards, 57 GiB), `nvidia/Qwen3-30B-A3B-NVFP4` (won't be used) |

Note: torch 2.10+cu130 on the Spark prints a warning that SM 12.1 is above its tested maximum of 12.0. CUDA works anyway (the copy benchmark ran). Phase 3 needs to recheck kernel coverage.

## 2. PCIe topology

**Node A.** The CPU's x16 PEG lanes are **bifurcated x8/x8** between the GPU and the NIC:

```
Root complex 00:03.1 ── 0b:00.0 RTX 3090 Ti   cap Gen4 x16 → running Gen4 x8
Root complex 00:03.2 ── 0c:00.0/.1 ConnectX-5 Ex  cap Gen4 x16 → running Gen4 x8
```
The GPU and the NIC hang off different CPU root ports, with no PCIe switch between them, so every GPU↔NIC byte crosses host DRAM. That's fine, because GPUDirect isn't used.
Measured pinned-copy bandwidth is **13.5 GB/s in both directions**, which is the Gen4 x8 ceiling. The x16 slot would give about 25 GB/s.

**Node B.** The CX-7 shows up as **two PCIe functions**, `0000:01:00.0` and `0002:01:00.0`, each at Gen5 x4. They are both halves of the one physical port (the DGX Spark multi-host layout). `rocep1s0f0`/`enp1s0f0np0` carries the IP 10.10.10.2 and is the device we use. A Gen5 x4 link (~15.7 GB/s) is more than the 100 GbE line rate (12.5 GB/s), so one function is enough at 100 G.
The GB10 GPU (`000f:01:00.0`) uses unified memory, and pinned copies run at **~58 GB/s**.

## 3. Network topology

```
Node A (x86_64)                                             Node B (aarch64)
RTX 3090 Ti ─PCIe4 x8─ DRAM ─PCIe4 x8─ CX-5 Ex port0                CX-7 port0 ─PCIe5 x4─ LPDDR5x ─ GB10
                                  enp12s0f0np0 / mlx5_0  ══ 100GbE DAC (direct, no switch) ══  enp1s0f0np0 / rocep1s0f0
                                  10.10.10.1/24, MTU 9000                                      10.10.10.2/24, MTU 9000
Management: onboard Ethernet on both nodes ── home LAN (internet only; ssh and all cluster traffic use 10.10.10.x)
```

| Item | Node A | Node B |
|---|---|---|
| RDMA device / netdev | `mlx5_0` / `enp12s0f0np0` | `rocep1s0f0` / `enp1s0f0np0` |
| Link | ACTIVE, 100 Gb/s (reported as "4X EDR") | ACTIVE, 100 Gb/s |
| Ethernet MTU / RoCE active MTU | 9000 / 4096 | 9000 / 4096 |
| Global pause (802.3x) | RX on, TX on | RX on, TX on |
| PFC / ECN | not configured (and not needed on a dedicated point-to-point link with global pause) | same |
| RoCEv2 GID to use | **index 5** = `::ffff:10.10.10.1` | **index 5** = `::ffff:10.10.10.2` |
| Other GIDs | 0/1: link-local from MAC (v1/v2), 2/3: IPv6 link-local (v1/v2), 4: IPv4 RoCEv1 | same pattern |
| Unused | port 1 (`mlx5_1`) disabled | port 1 and the second PCIe function's port carry no IP |

Ping 10.10.10.1 → 10.10.10.2: 0.145 ms average RTT, 0 % loss.

## 4. RDMA capability report

**Two-node RDMA is verified.** `ib_write_bw` (RC QP, RDMA WRITE, RoCEv2 GID 5, MTU 4096), 3090 Ti → Spark:

| Message size | Average BW |
|---|---|
| 1 KiB | 27.5 Gb/s |
| 2 KiB | 54.2 Gb/s |
| 4 KiB | 96.9 Gb/s |
| ≥ 64 KiB | **98.0 Gb/s = 12.25 GB/s** (line rate) |

Full sweep: `results/phase0/ib_write_bw_3090ti_to_spark.txt`. Node A has no perftest installed, so its side ran in a
throwaway `ubuntu:24.04` container (`--net=host --device=/dev/infiniband/uverbs0 --device=/dev/infiniband/rdma_cm --cap-add=IPC_LOCK --ulimit memlock=-1`, with `apt install perftest` inside the container).
Nothing was installed on the host.

**Pinned staging copies** (`benchmarks/phase0_copy_bw.py`, `results/phase0/copy_bw.csv`):

| Path | Bandwidth |
|---|---|
| 3090 Ti D2H (pinned) | 13.5 GB/s |
| RDMA WRITE, CX-5 → CX-7 | 12.25 GB/s |
| GB10 H2D (pinned) | 58.5 GB/s |

So the GPU→GPU staging pipeline (D2H → RDMA → H2D) is **network-bound at about 12 GB/s** if the three stages overlap. If they run one after another, the expected rate is about 1/(1/13.5 + 1/12.25 + 1/58.5) ≈ 5.8 GB/s. These are measured stage rates; the end-to-end pipeline itself is measured in Phase 2.

**Capabilities and gaps**

- RC QPs, RDMA WRITE/READ, RoCEv2 and MTU 4096 work on both ends.
- GPUDirect RDMA isn't available on the Spark. Per the spec, the design uses pinned host staging on **both** ends. The 3090 Ti could do GPUDirect in principle, but there is no peermem or dma-buf setup, so it's not used either.
- Building the verbs C++ code on Node A needs `libibverbs-dev` and `librdmacm-dev`, which require sudo. The Phase 1 alternative is to build and run inside a container like the one used above.
- Memlock is 4 GiB on Node A. That covers the planned staging buffers (hundreds of MiB). It would only matter if we pinned several GiB of host weights.
- CX-5 firmware 16.29.1016 is from 2020. It works at line rate, and **no update is proposed**.
