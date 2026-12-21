#!/usr/bin/env python3
"""End-to-end inference benchmark (run on node A against a running decode_server on the Spark).

Configurations (batch 1, identical token-id prompts, greedy, 128 output tokens, ignore_eos, BF16 weights + KV):
  spark_local          : whole request on the DGX Spark with the same runtime (single-node baseline)
  split_L{L}_C{C}      : layers [0,L) prefill on the RTX 3090 Ti -> RDMA KV/hidden -> Spark layers [L,48) + decode
  pp_L{L}_C{C}         : pipelined decode: layers [0,L) stay on the 3090 Ti for prefill AND decode (4 KB hidden
                         state per token over RDMA each way via tok); Spark runs [L,48) + lm_head (config "pp:L:C")
(vLLM single-node on the Spark is measured separately by benchmarks/vllm_baseline.py; the RTX 3090 Ti single-node
 is infeasible in BF16 — see docs/model_deployment.md.)

Per request: TTFT, TPOT, total latency, prefill tok/s, decode tok/s, KV bytes, exposed KV transfer tail,
3090 Ti prefill compute time; per window: GPU util (both), CPU util (both), memory (3090 VRAM, Spark unified).
Token agreement vs the spark_local run of the same prompt is recorded for every split run.

usage: python benchmarks/inference_benchmark.py [--reps 3] [--prompts p1k p4k p8k] [--configs local split:18:1024]
"""
import argparse, csv, json, os, statistics, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "inference/integration"))
from cluster import CFG  # noqa: E402  (config/cluster.env)
SPARK = CFG["NODE_B_SSH"]


class Sampler:
    """Background samplers; returns per-window means."""

    def __init__(self):
        self.s = {"a_gpu": [], "a_mem": [], "b_gpu": [], "a_cpu": [], "b_cpu": [], "b_mem": []}
        self.lock = threading.Lock()
        self.procs = []
        self._spawn("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -lms 200", self._a_smi)
        self._spawn(f"ssh {SPARK} 'nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 200'", self._b_smi)
        self._spawn(f"ssh {SPARK} 'while true; do head -1 /proc/stat; grep -E \"MemTotal|MemAvailable\" /proc/meminfo; sleep 0.25; done'", self._b_proc)
        threading.Thread(target=self._a_cpu, daemon=True).start()

    def _spawn(self, cmd, fn):
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.procs.append(p)
        threading.Thread(target=fn, args=(p,), daemon=True).start()

    def _add(self, k, v):
        with self.lock:
            self.s[k].append((time.time_ns(), v))

    def _a_smi(self, p):
        for line in p.stdout:
            try:
                u, m = line.strip().split(",")
                self._add("a_gpu", float(u)); self._add("a_mem", float(m))
            except ValueError:
                pass

    def _b_smi(self, p):
        for line in p.stdout:
            try:
                self._add("b_gpu", float(line.strip()))
            except ValueError:
                pass

    @staticmethod
    def _cpu_pct(prev, cur):
        tot = sum(cur) - sum(prev)
        idle = (cur[3] + cur[4]) - (prev[3] + prev[4])
        return 100.0 * (1 - idle / tot) if tot > 0 else 0.0

    def _a_cpu(self):
        prev = None
        while True:
            cur = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
            if prev:
                self._add("a_cpu", self._cpu_pct(prev, cur))
            prev = cur
            time.sleep(0.25)

    def _b_proc(self, p):
        prev, tot = None, None
        for line in p.stdout:
            if line.startswith("cpu "):
                cur = [int(x) for x in line.split()[1:9]]
                if prev:
                    self._add("b_cpu", self._cpu_pct(prev, cur))
                prev = cur
            elif line.startswith("MemTotal"):
                tot = int(line.split()[1])
            elif line.startswith("MemAvailable") and tot:
                self._add("b_mem", (tot - int(line.split()[1])) / 1024)

    def window(self, t0, t1):
        out = {}
        with self.lock:
            for k, v in self.s.items():
                xs = [x for t, x in v if t0 <= t <= t1]
                out[k] = round(statistics.mean(xs), 1) if xs else None
                if k.endswith("mem"):
                    out[k + "_max"] = round(max(xs), 0) if xs else None
        return out

    def stop(self):
        for p in self.procs:
            p.kill()


def agree(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--prompts", nargs="+", default=["p1k", "p4k", "p8k"])
    ap.add_argument("--configs", nargs="+", default=["local:2048", "split:18:2048"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results/inference_results.csv"))
    ap.add_argument("--tag", default="baseline")
    a = ap.parse_args()
    import torch
    from prefill_worker import PrefillClient
    torch.set_grad_enabled(False)
    P = json.load(open(os.path.join(ROOT, "results/prompts/prompts.json")))
    splits = [c for c in a.configs if c.startswith(("split", "pp"))]
    clients = {}
    model = os.path.join(ROOT, "weights/Qwen3-30B-A3B-Instruct-2507")
    # one client (one model copy on the 3090 Ti) per L; C can vary per client
    for c in splits:
        _, L, C = c.split(":")
        clients[c] = (int(L), int(C))
    base_cli = None
    smp = Sampler()
    time.sleep(1.5)
    rows = []
    ref_tokens = {}
    loaded = {}
    for cfg in a.configs:
        if cfg.startswith("local"):  # "local:C" — reuse a loaded client (one control connection) or a light one
            cli = next((v for k, v in loaded.items()), None)
            if cli is None:
                cli = base_cli = base_cli or PrefillClient(model, load_model=False)
            cli.C = int(cfg.split(":")[1]) if ":" in cfg else 1024
            name, mode = f"spark_local_C{cli.C}", "local"
        else:
            L, C = clients[cfg]
            pp = cfg.startswith("pp")
            key = (L, pp)
            if key not in loaded:
                import gc
                for k in list(loaded):
                    old = loaded.pop(k)
                    old.close()
                    old.rt = None
                cli = old = None
                gc.collect()
                torch.cuda.empty_cache()
                loaded[key] = PrefillClient(model, L=L, C=C, pp_decode=pp)
            cli = loaded[key]
            cli.C = C
            name, mode = (f"pp_L{L}_C{C}", "pp") if pp else (f"split_L{L}_C{C}", "split")
        for p in a.prompts:
            cli.generate(P[p], mode=mode)  # warm-up (graph/JIT/allocator), not recorded
            for rep in range(a.reps):
                r = cli.generate(P[p], mode=mode)
                t1 = time.time_ns()
                w = smp.window(r["t_submit"], t1)
                if mode == "local" and rep == 0:
                    ref_tokens[p] = r["tokens"]
                row = {"tag": a.tag, "config": name, "prompt": p, "T": r["T"], "rep": rep,
                       "ttft_ms": round(r["ttft_ms"], 2), "tpot_ms": round(r["tpot_ms"], 3),
                       "total_ms": round(r["total_ms"], 1), "prefill_tok_s": round(r["prefill_tok_s"], 1),
                       "decode_tok_s": round(r["decode_tok_s"], 2), "n_out": len(r["tokens"]),
                       "kv_bytes": r.get("kv_bytes"), "kv_tail_ms": round(r["kv_tail_ms"], 2) if "kv_tail_ms" in r else None,
                       "a_prefill_compute_ms": round(r["a_prefill_compute_ms"], 1) if "a_prefill_compute_ms" in r else None,
                       "agree_vs_local": agree(r["tokens"], ref_tokens[p]) if p in ref_tokens else None,
                       "b_decode_ms": round(r["b_stats"]["decode_ms_mean"], 3) if "b_stats" in r else None,
                       "pp_gap_ms": round(r["b_stats"]["pp_gap_ms_mean"], 3) if "pp_gap_ms_mean" in r.get("b_stats", {}) else None,
                       **w}
                rows.append(row)
                print(json.dumps(row), flush=True)
                new = not os.path.exists(a.out)  # append immediately: a crash never loses finished runs
                with open(a.out, "a", newline="") as f:
                    wr = csv.DictWriter(f, list(row.keys()))
                    if new:
                        wr.writeheader()
                    wr.writerow(row)
    smp.stop()
    print(f"\n{'config':22s} {'prompt':6s} {'TTFT ms':>9s} {'TPOT ms':>8s} {'total ms':>9s} {'prefill t/s':>11s} {'kv tail':>8s}")
    for cfg in dict.fromkeys(r["config"] for r in rows):
        for p in a.prompts:
            rs = [r for r in rows if r["config"] == cfg and r["prompt"] == p]
            med = lambda k: statistics.median(r[k] for r in rs) if rs and rs[0][k] is not None else float("nan")  # noqa
            print(f"{cfg:22s} {p:6s} {med('ttft_ms'):9.1f} {med('tpot_ms'):8.2f} {med('total_ms'):9.0f} "
                  f"{med('prefill_tok_s'):11.0f} {med('kv_tail_ms'):8.2f}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
