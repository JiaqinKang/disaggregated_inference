#!/usr/bin/env python3
"""Phase 2/5 sweep: GPU(3090 Ti) -> pinned -> RDMA WRITE -> pinned -> GPU(GB10).

Configurations (each verified by GPU checksums at both ends):
  serial      : one slot as large as the transfer (D2H all -> WRITE all -> H2D all; no overlap)
  slots=1     : chunked, single staging slot (D2H and RDMA of consecutive chunks cannot overlap)
  slots=2/3   : double / triple buffering
  qps=1/2/4   : striping over several RC QPs (Phase 5)
Transfer sizes default to the BF16 KV footprint of Qwen3-30B-A3B for 1K/4K/8K prompts (96 KiB/token):
96 MiB, 384 MiB, 768 MiB (+16 MiB).
Writes results/gpu_transfer.csv.

usage: python benchmarks/gpu_transfer_benchmark.py [--iters 5] [--quick]
"""
import argparse, csv, io, os, subprocess, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "inference", "integration"))
from cluster import CFG  # noqa: E402  (config/cluster.env)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/gpu_transfer.csv")


def run(cmd, **kw):
    return subprocess.run(cmd, shell=True, text=True, capture_output=True, **kw)


def start_receiver():
    run(f"{ROOT}/scripts/spark_bg.sh gpu_rdma_receiver 1800 build/aarch64/gpu_rdma_receiver --arena 1G --dev {CFG['NODE_B_RDMA_DEV']} --gid {CFG['RDMA_GID']}")
    time.sleep(2.5)


def one(label, sizes, chunk, slots, qps, iters, extra=""):
    tmp = os.path.join(ROOT, "results/_gpu_tmp.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    p = run(f"timeout 600 {ROOT}/build/x86_64/gpu_rdma_sender --host {CFG['NODE_B_IP']} --dev {CFG['NODE_A_RDMA_DEV']} --gid {CFG['RDMA_GID']} --sizes {sizes} --chunk {chunk} "
            f"--slots {slots} --qps {qps} --iters {iters} --label {label} --csv {tmp} {extra}")
    sys.stderr.write(p.stderr)
    if p.returncode != 0:
        sys.stderr.write(f"!! {label} failed rc={p.returncode}; restarting receiver\n")
        start_receiver()
        return []
    with open(tmp) as f:
        rows = list(csv.DictReader(f))
    os.remove(tmp)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    start_receiver()
    rows = []
    sizes = "16M,96M,384M,768M"
    # fully serial baselines: slot == transfer size
    for s in ["96M", "384M", "768M"]:
        rows += one("serial", s, s, 1, 1, a.iters)
    grid = [("1M", 3), ("4M", 1), ("4M", 2), ("4M", 3), ("16M", 1), ("16M", 2), ("16M", 3), ("64M", 3)]
    if a.quick:
        grid = [("4M", 3)]
    for chunk, slots in grid:
        rows += one(f"chunk{chunk}_slots{slots}", sizes, chunk, slots, 1, a.iters)
    for q in ([2, 4] if not a.quick else []):
        rows += one(f"chunk4M_slots3_qps{q}", sizes, "4M", 3, q, a.iters)
        rows += one(f"chunk16M_slots3_qps{q}", sizes, "16M", 3, q, a.iters)
    if not rows:
        raise SystemExit("no results")
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, ["timestamp"] + list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({"timestamp": ts, **r})
    # summary: median e2e per (label, size)
    from statistics import median
    agg = {}
    for r in rows:
        agg.setdefault((r["label"], int(r["size_bytes"])), []).append(r)
    print(f"{'config':24s} {'size':>6s} {'e2e_ms(med)':>12s} {'eff_GB/s':>9s} {'ok':>4s}")
    for (lab, sz), rs in sorted(agg.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        e = median(float(x["e2e_ms"]) for x in rs)
        ok = all(x["checksum_ok"] == "1" for x in rs)
        print(f"{lab:24s} {sz >> 20:5d}M {e:12.2f} {sz / e / 1e6:9.2f} {str(ok):>4s}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
