# Setup from scratch: two nodes, one 100 GbE cable, stock vLLM 0.35 pipeline parallel

This guide builds the exact setup behind the results in this repo:
- An RTX 3090 Ti PC (**node A**) and an NVIDIA DGX Spark (**node B**).
- The two are linked by one direct 100 GbE cable using RoCE v2 RDMA.
- Qwen3-30B-A3B-Instruct-2507 runs in BF16, split by layers across both GPUs with stock vLLM 0.35 + Ray.

Follow the steps in order. Each step ends with a **check**: do not go on until it passes.

**One rule:** every machine-specific value (IP addresses, NIC names, ssh alias, paths) lives in
[config/cluster.env](../config/cluster.env). If your names differ from ours, change them there and nowhere else.
Every command below reads that file through `source scripts/cluster.sh`.

---

## The setup at a glance

```mermaid
flowchart LR
  subgraph A["Node A: prefill PC (x86_64, Ubuntu 24.04)"]
    GPU_A["RTX 3090 Ti 24 GB<br/>layers 0-15 + API server :8000"]
    CPU_A["Ryzen 9 3950X<br/>32 GB RAM"]
    NIC_A["ConnectX-5 Ex<br/>100GbE dual-port QSFP28<br/>port 1: enp12s0f0np0 / mlx5_0<br/>10.10.10.1/24, MTU 9000"]
    GPU_A ---|"PCIe 4.0 x8"| CPU_A
    CPU_A ---|"PCIe 4.0 x8"| NIC_A
  end
  subgraph B["Node B: NVIDIA DGX Spark (aarch64, DGX OS 7.2.3)"]
    NIC_B["ConnectX-7 (built in)<br/>QSFP port: enp1s0f0np0 / rocep1s0f0<br/>10.10.10.2/24, MTU 9000"]
    GPU_B["GB10, 128 GB unified memory<br/>layers 16-47 + lm_head"]
    NIC_B --- GPU_B
  end
  NIC_A ===|"100 GbE QSFP28 passive DAC<br/>direct, no switch<br/>RoCE v2 (GID 5), no GPUDirect"| NIC_B
  LAN(("home LAN<br/>internet only"))
  A -.- LAN
  B -.- LAN
```

How a request flows: the client calls `http://10.10.10.1:8000` on node A. Node A runs layers 0–15 and sends the hidden
state over the cable with NCCL over RDMA. Node B runs layers 16–47, picks the token, and sends it back.

```mermaid
flowchart TD
  S1["1. Parts list"] --> S2["2. Install the NIC in node A<br/>(CPU slot, x8/x8)"]
  S2 --> S3["3. Plug in the DAC cable"]
  S3 --> S4["4. OS, driver, RDMA packages"]
  S4 --> S5["5. Give the link an IP<br/>(NetworkManager, MTU 9000)"]
  S5 --> C5{"ping with 9000-byte frames OK?"}
  C5 -- no --> S5
  C5 -- yes --> S6["6. Check RDMA: GID index,<br/>ib_write_bw = 98 Gb/s"]
  S6 --> S7["7. ssh alias 'spark' from A to B"]
  S7 --> S8["8. Clone repo, edit config/cluster.env,<br/>copy to node B"]
  S8 --> S9["9. Python envs from requirements/"]
  S9 --> S10["10. Download model, make vLLM model dir"]
  S10 --> S11["11. Ray token on both nodes"]
  S11 --> S12["12. Start Ray head + worker, vllm serve"]
  S12 --> C12{"curl answers?"}
  C12 -- no --> T["Troubleshooting table"]
  C12 -- yes --> S13["13. Benchmark"]
```

---

## 1. Parts list

| | Node A (prefill PC) | Node B |
|---|---|---|
| Machine | AMD Ryzen 9 3950X, ASUS ROG Crosshair VIII Hero (X570), 32 GB DDR4 | NVIDIA DGX Spark |
| GPU | NVIDIA GeForce RTX 3090 Ti, 24 GB | GB10 (Blackwell, SM 12.1), 128 GB unified memory |
| NIC | NVIDIA (Mellanox) **ConnectX-5 Ex EN, part number `MCX516A-CDAT`**: 100 GbE, dual-port QSFP28, PCIe 4.0 x16 card (PSID `MT_0000000013`) | **ConnectX-7**, built in (QSFP ports on the back) |
| Disk | ≥ 40 GB free for 7 of 16 checkpoint shards + envs | ≥ 80 GB free for the full checkpoint (57 GB) + envs |

| Link | |
|---|---|
| Cable | **100 GbE QSFP28 passive copper DAC, 1 m**: Mellanox, vendor part number `01FT719` (a Lenovo FRU number for a Mellanox QSFP28 DAC). One cable, no switch |
| Verified as | `ethtool`: `Speed: 100000Mb/s`, `Port: Direct Attach Copper`, both ends |
| Internet / ssh | each node also on the normal home LAN; **all cluster traffic uses the 100 GbE link** |

Read them on your own machine with `sudo ethtool -m <NODE_A_IF> | grep -E "Vendor (name|PN)|Length"` (cable) and
`sudo lspci -vv -s <NIC PCI address> | grep -E "Product Name|\[PN\]"` (NIC). Any 100 GbE QSFP28 DAC should work; the
one above is what was used.

Why the ConnectX-5 works with the Spark: both are NVIDIA/Mellanox NICs, both use the in-kernel `mlx5` driver, and the
ConnectX-7 accepts a 100 G QSFP28 cable in its port. The link comes up at 100 Gb/s with no configuration.

## 2. Install the NIC in node A

```mermaid
flowchart LR
  CPU["Ryzen CPU<br/>16 PCIe 4.0 lanes"] -->|"x8"| SLOT1["PCIEX16_1: RTX 3090 Ti"]
  CPU -->|"x8"| SLOT2["PCIEX16_2: ConnectX-5 Ex"]
  CHIP["X570 chipset"] -->|"x4"| SLOT3["PCIEX16_3: leave empty"]
```

- Put the GPU in the first CPU slot and the NIC in the second CPU slot. With both slots filled, the board splits the
  CPU's 16 lanes **x8/x8**, which gives each card PCIe 4.0 x8 (about 13.5 GB/s).
- That is more than 100 GbE needs (12.5 GB/s). The chipset slot is x4 and slower; don't use it for the NIC.
- Check without root (the PCI addresses come from `lspci | grep -iE "nvidia|mellanox"`):
  ```bash
  for d in 0b:00.0 0c:00.0; do echo "$d $(cat /sys/bus/pci/devices/0000:$d/current_link_speed) x$(cat /sys/bus/pci/devices/0000:$d/current_link_width)"; done
  # expected: "16.0 GT/s PCIe x8" for both
  ```

## 3. Plug in the cable

- Connect **port 1** of the ConnectX-5 (the port whose netdev ends in `f0np0`) to one QSFP port of the Spark.
- Then see which interfaces have a link on each node:
  ```bash
  ip -br link | grep -E "np[01]"      # the cabled port shows LOWER_UP
  ```
- Our result:
  - Node A: `enp12s0f0np0` is UP.
  - Node B: `enp1s0f0np0` is UP. Its twin `enP2p1s0f0np0` is also UP; that is the same physical port, as the Spark
    exposes each port as two PCIe functions.
- If yours differ, write your names into `NODE_A_IF` / `NODE_B_IF` in `config/cluster.env` (step 8).
- Find the matching RDMA devices with `rdma link` (or `ibv_devices`) and put them in `NODE_A_RDMA_DEV` /
  `NODE_B_RDMA_DEV`. Our RDMA devices are `mlx5_0` and `rocep1s0f0`.

## 4. Operating system, driver, RDMA packages

The versions every result was produced with:

| | Node A | Node B |
|---|---|---|
| OS | Ubuntu 24.04.4 LTS | DGX OS 7.2.3 (Ubuntu 24.04.5), as shipped |
| Kernel | 6.17.0-23-generic | 7.0.0-1027-nvidia |
| NVIDIA driver | 580.159.03 | 580.196.07 |
| CUDA toolkit (system) | 12.8 (only to build this repo's own RDMA code) | 13.0 (ships with DGX OS) |
| NIC driver | in-kernel `mlx5_core` / `mlx5_ib` (no MLNX_OFED) | in-kernel `mlx5_core` / `mlx5_ib` |
| NIC firmware | 16.29.1016 | 28.45.4028 |
| rdma-core | 50.0 | 50.0 |

- **Node A:** install Ubuntu 24.04 and the NVIDIA driver (`sudo ubuntu-drivers install`, or the 580 series), then the RDMA user-space tools:
  ```bash
  sudo apt install rdma-core ibverbs-utils ibverbs-providers perftest infiniband-diags
  ```
- **Node B:** DGX OS already has all of this. Don't change its driver; this setup does not need a newer one.
- **Don't install** `nvidia-peermem`, GDRCopy, or anything for GPUDirect RDMA. The Spark doesn't support it, and
  this setup stages through host memory on purpose.

Check (both nodes): `nvidia-smi` shows the GPU and `ibv_devices` lists the RDMA device.

## 5. Give the link an IP address (NetworkManager)

The link needs:
- a static IP on each side, in a private subnet the LAN doesn't use;
- MTU 9000 (jumbo frames);
- **no gateway**, so the LAN stays the default route.

Use the interface names from step 3.

```bash
# node A
sudo nmcli con add type ethernet ifname enp12s0f0np0 con-name cx5-spark \
  ipv4.method manual ipv4.addresses 10.10.10.1/24 ipv6.method link-local 802-3-ethernet.mtu 9000 connection.autoconnect yes
sudo nmcli con up cx5-spark

# node B
sudo nmcli con add type ethernet ifname enp1s0f0np0 con-name cx-link \
  ipv4.method manual ipv4.addresses 10.10.10.2/24 ipv6.method auto 802-3-ethernet.mtu 9000 connection.autoconnect yes
sudo nmcli con up cx-link
```

These are exactly the profiles on our machines (`nmcli con show cx5-spark` / `cx-link`). They survive reboots.

Check:
```bash
ip -br addr show enp12s0f0np0                 # node A: UP 10.10.10.1/24 (node B: its interface, 10.10.10.2/24)
ethtool enp12s0f0np0 | grep -E "Speed|Port"   # Speed: 100000Mb/s, Port: Direct Attach Copper
ping -c 3 -M do -s 8972 10.10.10.2            # from node A; 8972 + 28 = 9000 bytes, no fragmentation allowed
```
- If the large ping fails but `ping 10.10.10.2` works, the MTU is not 9000 on both ends.
- Flow control: leave the default (802.3x global pause on). `ethtool -a enp12s0f0np0` should show RX/TX on.
  No PFC or ECN is needed on a direct point-to-point cable.

## 6. Check RDMA (RoCE v2)

Each port has a table of GIDs. RoCE v2 over IPv4 uses the entry whose address is `::ffff:<your IP>` and whose type
is `RoCE v2`. On both of our nodes it is **index 5**.

```bash
d=mlx5_0                                                # node A; on node B: d=rocep1s0f0
for i in $(ls /sys/class/infiniband/$d/ports/1/gids); do
  g=$(cat /sys/class/infiniband/$d/ports/1/gids/$i); t=$(cat /sys/class/infiniband/$d/ports/1/gid_attrs/types/$i 2>/dev/null)
  [ "$g" != "0000:0000:0000:0000:0000:0000:0000:0000" ] && echo "$i $g $t"
done
# expect a line like: 5 0000:0000:0000:0000:0000:ffff:0a0a:0a01 RoCE v2   -> RDMA_GID=5
ibv_devinfo -d $d | grep -E "state|active_mtu"         # PORT_ACTIVE, active_mtu 4096
```

Bandwidth test. Run the server on node B, then the client on node A:
```bash
ib_write_bw -d rocep1s0f0 -x 5 -F --report_gbits                 # node B (server)
ib_write_bw -d mlx5_0     -x 5 -F --report_gbits 10.10.10.2      # node A (client)
# expected: ~98 Gb/s average for the default 64 KiB messages (line rate of 100 GbE)
```

## 7. ssh from node A to node B

Every script reaches node B as `ssh spark` (`NODE_B_SSH` in the config), so no user name is written anywhere.

```bash
# node A
ssh-keygen -t ed25519                     # skip if ~/.ssh/id_ed25519 exists
ssh-copy-id <your-user-on-B>@10.10.10.2
cat >> ~/.ssh/config <<'EOF'
Host spark
    HostName 10.10.10.2
    User <your-user-on-B>
    IdentityFile ~/.ssh/id_ed25519
EOF
ssh spark hostname                        # check: prints node B's hostname, no password prompt
```

## 8. Get the repo and set the config

```bash
# node A
git clone <this repo's URL> disaggregated_Inf
cd disaggregated_Inf
nano config/cluster.env                   # change any value that differs on your machines (steps 3, 5, 6, 7, 9)
source scripts/cluster.sh                 # loads it; run this in every new shell before the commands below
./scripts/sync_spark.sh                   # copies the code to node B at NODE_B_REPO
```

Check: `on_b ls config/cluster.env` prints the file name.

## 9. Python environments (vLLM 0.35.0 + Ray 2.61.0)

Each node gets one conda env, `vllm035`, with Python 3.12 and the exact package versions used. Install Miniconda (or
any conda) on both nodes first. Then run these in a terminal **on each node**, in the repo directory. For node B, use
`ssh spark`, then `cd` into `NODE_B_REPO`:

```bash
conda create -y -n vllm035 python=3.12
conda run -n vllm035 pip install -r requirements/node_a_vllm035.txt     # on node B: requirements/node_b_vllm035.txt
conda run -n vllm035 python -c "import sys; print(sys.prefix + '/bin')"  # -> the value for NODE_*_VLLM035_BIN
```

- Both files pin vLLM 0.35.0, torch 2.14.0 (CUDA 13.0 build), NCCL 2.30.7, FlashInfer 0.7.6.post1 and Ray 2.61.0.
- Put the printed `bin` directory of each node into `NODE_A_VLLM035_BIN` / `NODE_B_VLLM035_BIN` in the config, then
  `source scripts/cluster.sh` again and rerun `./scripts/sync_spark.sh`.
- The scripts then call these as `$A_VLLM_PY` (node A) and `$B_VLLM_PY` (node B).

Check (both nodes; print the same versions):
```bash
$A_VLLM_PY -c "import vllm, torch, ray; print(vllm.__version__, torch.__version__, ray.__version__, torch.cuda.get_device_name())"
on_b "$B_VLLM_PY -c 'import vllm, torch, ray; print(vllm.__version__, torch.__version__, ray.__version__, torch.cuda.get_device_name())'"
# 0.35.0 2.14.0+cu130 2.61.0 NVIDIA GeForce RTX 3090 Ti   /   ... NVIDIA GB10
```

## 10. Download the model and make the vLLM model directory

The checkpoint is pinned to revision `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`. Node A downloads only the shards
holding its layers. Node B downloads all 16.

```bash
$A_VLLM_PY scripts/fetch_model.py --node prefill --L 16                       # node A: 7 shards, ~27 GB
on_b "$B_VLLM_PY scripts/fetch_model.py --node decode --out $NODE_B_WEIGHTS"  # node B: all 16, 57 GB
$A_VLLM_PY scripts/prepare_vllm_model.py $NODE_A_WEIGHTS
on_b "$B_VLLM_PY scripts/prepare_vllm_model.py $NODE_B_WEIGHTS"
```

`prepare_vllm_model.py` creates `VLLM_MODEL_PATH` with the same path on both nodes, as Ray requires. The directory
holds symlinks plus an index listing only the shards that are present. Node A needs the trimmed index because vLLM
refuses an index that names missing files.

Check: node A prints `7 shards`, node B prints `16 shards`.

## 11. Ray token

Ray 2.61 requires token authentication. Generate the token on node A and copy it to node B. It is a secret: it stays in
`~/.ray/` and never goes into git.

```bash
$(dirname $A_VLLM_PY)/ray get-auth-token --generate
ssh $NODE_B_SSH 'mkdir -p ~/.ray && chmod 700 ~/.ray'
scp -p ~/.ray/auth_token $NODE_B_SSH:.ray/auth_token && ssh $NODE_B_SSH 'chmod 600 ~/.ray/auth_token'
```

## 12. Start it

```bash
scripts/vllm_pp_serve.sh head                                    # node A: Ray head
on_b "scripts/vllm_pp_serve.sh worker"                           # node B joins
nohup scripts/vllm_pp_serve.sh serve > logs/vllm_ray_pp.log 2>&1 &   # one vllm serve for both GPUs
```

- The first start takes about 7 minutes, because node B JIT-compiles FlashInfer kernels. They are cached, so later
  starts take about 1 minute.
- Wait for `Application startup complete` in `logs/vllm_ray_pp.log`.
- The log also shows each node's NIC: `NET/IB : Using [0]mlx5_0:1/RoCE` on node A and `[0]rocep1s0f0:1/RoCE` on
  node B.

Check:
```bash
curl -s http://$NODE_A_IP:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3moe","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":20,"temperature":0}'
# ... "content":"The capital of France is Paris." ...
```

Any OpenAI-compatible client works against `http://<NODE_A_IP>:8000/v1` with model name `qwen3moe`.

Stop:
```bash
kill %1; scripts/vllm_pp_serve.sh stop; on_b "scripts/vllm_pp_serve.sh stop"
```

## 13. Benchmark (optional)

```bash
$A_VLLM_PY benchmarks/vllm_server_bench.py http://$NODE_A_IP:8000 \
  results/prompts/prompts.json results/my_run.csv my_run
```

Expected medians, at batch 1 with 128 output tokens:

| prompt | TTFT | TPOT | total |
|---|---|---|---|
| 1K | 250 ms | 24.6 ms | 3.37 s |
| 4K | 682 ms | 25.7 ms | 3.94 s |
| 8K | 1354 ms | 27.1 ms | 4.79 s |

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Interface stays DOWN / no `LOWER_UP` | cable in the other port, or not seated | re-seat it; use the port that shows `LOWER_UP` and put its names in the config |
| `ping -M do -s 8972` fails | MTU is not 9000 on both ends | `nmcli con mod <name> 802-3-ethernet.mtu 9000 && nmcli con up <name>` on both |
| `ib_write_bw` hangs or is slow | wrong GID index (RoCE v1 or IPv6) | redo step 6 and use the `::ffff:<IP>` / `RoCE v2` index |
| NCCL log shows a different NIC, or `NET/Socket` | `NODE_*_RDMA_DEV` / `NODE_*_IF` wrong in the config | fix the config. Ray copies these settings to both nodes, so each list holds both nodes' names |
| `ray start` fails with "Token authentication is enabled" | token missing on one node | step 11 |
| `Weight files referenced in index but missing` | vLLM pointed at the raw weights dir | serve from `VLLM_MODEL_PATH` (step 10) |
| `cudaErrorUnsupportedPtxVersion` on node B | vLLM's FlashAttention wheel is CUDA 13.2; the Spark driver is CUDA 13.0 | already handled: the serve script uses `--attention-backend FLASHINFER` |
| Startup hangs forever, no error | a rank runs a warm-up step the other skips (FlashInfer autotune, sm_121 vs sm_86) | already handled: `--moe-backend triton --disable-flashinfer-autotune` |
| "No available memory for the cache blocks" on node A | too many layers on the 24 GB GPU; vLLM keeps 1 GiB free on purpose | keep `L=16` (the default); 17 or 18 do not fit |
| Node B stops answering ssh during the first start | FlashInfer JIT compile used all memory | the script caps it with `MAX_JOBS=6`; lower it if it still happens |
| `scripts/vllm_pp_serve.sh`: "this host has neither …" | the node's IP is not the one in the config | fix `NODE_A_IP` / `NODE_B_IP`, or step 5 |
