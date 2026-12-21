#!/usr/bin/env bash
# Phase 0 discovery: read-only inventory of the local node.
# Usage:  ./scripts/phase0_discovery.sh > results/phase0/inventory_$(hostname).txt
# Run on node B with:  ssh spark 'bash -s' < scripts/phase0_discovery.sh   (spark = NODE_B_SSH in config/cluster.env)
# Changes nothing on the system.
set -u
sec() { echo; echo "===== $* ====="; }

sec host;      uname -a; grep PRETTY_NAME /etc/os-release; cat /etc/dgx-release 2>/dev/null
sec cpu;       lscpu | grep -E 'Model name|Vendor ID|Socket|NUMA node\(s\)'; nproc
sec memory;    free -h
sec disk;      df -h ~ | tail -1
sec gpu;       nvidia-smi; nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max --format=csv
sec cuda;      for n in nvcc /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do [ -x "$(command -v $n)" ] && { $n --version | tail -2; break; }; done; ls /usr/local | grep -i cuda
sec pci;       lspci | grep -iE 'nvidia|mellanox'
for d in /sys/bus/pci/devices/*; do
  v=$(cat $d/vendor); case $v in 0x10de|0x15b3) ;; *) continue;; esac
  echo "$(basename $d) cur=$(cat $d/current_link_speed 2>/dev/null) x$(cat $d/current_link_width 2>/dev/null) max=$(cat $d/max_link_speed 2>/dev/null) x$(cat $d/max_link_width 2>/dev/null)"
done
sec rdma_link; rdma link show
sec ib_devices
for dev in /sys/class/infiniband/*; do
  n=$(basename $dev); p=$dev/ports/1
  echo "$n fw=$(cat $dev/fw_ver) board=$(cat $dev/board_id) state=$(cat $p/state) rate=$(cat $p/rate) link=$(cat $p/link_layer)"
  for g in $(ls $p/gids); do
    gid=$(cat $p/gids/$g 2>/dev/null) || continue
    [ "$gid" = "0000:0000:0000:0000:0000:0000:0000:0000" ] && continue
    echo "  gid[$g]=$gid $(cat $p/gid_attrs/types/$g 2>/dev/null) $(cat $p/gid_attrs/ndevs/$g 2>/dev/null)"
  done
done
sec netdevs
for i in $(ls /sys/class/net); do
  drv=$(basename "$(readlink /sys/class/net/$i/device/driver 2>/dev/null)" 2>/dev/null)
  [ "$drv" = mlx5_core ] || continue
  echo "$i mtu=$(cat /sys/class/net/$i/mtu) speed=$(cat /sys/class/net/$i/speed 2>/dev/null) oper=$(cat /sys/class/net/$i/operstate)"
  ethtool -i $i | grep -E 'firmware|bus-info'; ethtool -a $i 2>/dev/null | grep -E 'RX|TX'
done
ip -br addr
sec modules;   lsmod | grep -E 'mlx5|ib_core|ib_uverbs|rdma|peermem'
sec rdma_pkgs; dpkg -l | grep -E 'rdma-core|ibverbs|perftest|librdmacm' | awk '{print $2,$3}'
sec limits;    echo "memlock: $(ulimit -l)"
sec python
for py in python3 ~/miniconda3/envs/*/bin/python ~/anaconda3/envs/*/bin/python; do
  [ -x "$(command -v $py)" ] || continue
  echo "$py: $($py -c 'import torch,sys;print(sys.version.split()[0],"torch",torch.__version__,torch.version.cuda)' 2>/dev/null) $($py -c 'import vllm;print("vllm",vllm.__version__)' 2>/dev/null | tail -1)"
done
sec hf_cache;  ls ~/.cache/huggingface/hub 2>/dev/null | grep -i qwen3-30b
