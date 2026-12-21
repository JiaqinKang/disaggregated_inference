#!/usr/bin/env python3
"""Phase 1 orchestrator: host-memory RDMA WRITE benchmark 3090 Ti -> DGX Spark.

Runs, for each configuration:
  * our verbs benchmark (rdma/sender.cpp on this node, rdma/receiver.cpp on the Spark via ssh)
  * the perftest ib_write_bw baseline at the same message sizes (unpacked perftest in third_party/sysroot)
and appends rows to results/benchmark_results.csv (single schema, `tool` column distinguishes them).

usage: python benchmarks/rdma_benchmark.py [--qps 1 2 4] [--qd 16] [--skip-perftest]
"""
import argparse, csv, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "inference", "integration"))
from cluster import CFG  # noqa: E402  (config/cluster.env)
SPARK, SPARK_IP, REPO_B = CFG["NODE_B_SSH"], CFG["NODE_B_IP"], CFG["NODE_B_REPO"]
DEV_A, DEV_B, GID = CFG["NODE_A_RDMA_DEV"], CFG["NODE_B_RDMA_DEV"], CFG["RDMA_GID"]
SIZES = ["64K", "256K", "1M", "4M", "16M", "64M", "256M"]
SYSROOT = os.path.join(ROOT, "third_party/sysroot/usr")
OUT = os.path.join(ROOT, "results/benchmark_results.csv")
FIELDS = ["timestamp", "tool", "label", "size_bytes", "qps", "qd", "lat_avg_us", "lat_p50_us", "lat_p95_us",
          "lat_p99_us", "bw_GBps", "bw_Gbps", "sender_cpu_core_pct", "receiver_cpu_core_pct", "wire_tx_GBps",
          "link_util_pct", "checksum_ok"]


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, text=True, capture_output=True, **kw)


def spark(cmd):
    return sh(f"ssh {SPARK} '{cmd}'")


def to_bytes(s):
    m = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    return int(s[:-1]) * m[s[-1]] if s[-1] in m else int(s)


def append(rows):
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def run_ours(qps, qd):
    spark("pkill -f build/aarch64/receiver; true")
    spark(f"cd {REPO_B} && (timeout 600 build/aarch64/receiver --dev {DEV_B} --gid {GID} --port 18515 "
          "--bytes 256M --once > /tmp/pd_recv.log 2>&1 &)")
    time.sleep(1.0)
    tmp = os.path.join(ROOT, "results/phase1/_tmp.csv")
    if os.path.exists(tmp):
        os.remove(tmp)
    p = sh(f"{ROOT}/build/x86_64/sender --host {SPARK_IP} --qps {qps} --qd {qd} --sizes {','.join(SIZES)} "
           f"--csv {tmp} --label verbs_q{qps}_d{qd}")
    sys.stderr.write(p.stderr)
    if p.returncode != 0:
        raise SystemExit(f"sender failed rc={p.returncode}; receiver log:\n{spark('cat /tmp/pd_recv.log').stdout}")
    rows = []
    with open(tmp) as f:
        for r in csv.DictReader(f):
            r["tool"] = "pdx_verbs"
            r["sender_cpu_core_pct"] = r.pop("sender_cpu_util_pct")
            r["receiver_cpu_core_pct"] = r.pop("receiver_cpu_util_pct")
            rows.append(r)
    os.remove(tmp)
    return rows


def run_perftest(qps):
    """ib_write_bw (bandwidth) and ib_write_lat (latency) per size."""
    env = dict(os.environ, LD_LIBRARY_PATH=f"{SYSROOT}/lib/x86_64-linux-gnu")
    rows = []
    for s in SIZES:
        n = to_bytes(s)
        row = {"tool": "perftest", "label": f"ib_write_q{qps}", "size_bytes": n, "qps": qps, "qd": 128,
               "checksum_ok": ""}
        iters = max(50, min(5000, (8 << 30) // n))
        spark("pkill ib_write_bw; true")
        spark(f"(timeout 120 ib_write_bw -d {DEV_B} -x {GID} -F --report_gbits -s {n} -n {iters} -q {qps} "
              f"> /tmp/pd_ibw.log 2>&1 &)")
        time.sleep(1.0)
        p = sh(f"{SYSROOT}/bin/ib_write_bw -d {DEV_A} -x {GID} -F --report_gbits -s {n} -n {iters} -q {qps} "
               f"{SPARK_IP}", env=env)
        m = re.search(rf"^\s*{n}\s+\d+\s+([\d.]+)\s+([\d.]+)", p.stdout, re.M)
        if m:
            row["bw_Gbps"] = float(m.group(2))
            row["bw_GBps"] = round(float(m.group(2)) / 8, 3)
        time.sleep(0.5)
        lat_iters = max(20, min(1000, (2 << 30) // n))
        spark("pkill ib_write_lat; true")
        spark(f"(timeout 120 ib_write_lat -d {DEV_B} -x {GID} -F -s {n} -n {lat_iters} > /tmp/pd_ibl.log 2>&1 &)")
        time.sleep(1.0)
        p = sh(f"{SYSROOT}/bin/ib_write_lat -d {DEV_A} -x {GID} -F -s {n} -n {lat_iters} {SPARK_IP}", env=env)
        # columns: #bytes #iterations t_min t_max t_typical t_avg t_stdev 99% 99.9%  (one-way = RTT/2)
        m = re.search(rf"^\s*{n}\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
                      p.stdout, re.M)
        if m:
            row["lat_p50_us"], row["lat_avg_us"], row["lat_p99_us"] = m.group(3), m.group(4), m.group(6)
        rows.append(row)
        sys.stderr.write(f"[perftest] {s:>5}  {row.get('bw_Gbps', '?')} Gb/s  lat(typ) {row.get('lat_p50_us', '?')} us\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qps", type=int, nargs="+", default=[1])
    ap.add_argument("--qd", type=int, default=16)
    ap.add_argument("--skip-perftest", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results/phase1"), exist_ok=True)
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    for q in a.qps:
        rows = run_ours(q, a.qd)
        for r in rows:
            r["timestamp"] = ts
        append(rows)
        if not a.skip_perftest:
            rows = run_perftest(q)
            for r in rows:
                r["timestamp"] = ts
            append(rows)
    print(f"appended to {OUT}")


if __name__ == "__main__":
    main()
