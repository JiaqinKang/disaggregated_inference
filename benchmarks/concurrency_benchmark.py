#!/usr/bin/env python3
"""Concurrent-request benchmark: N requests submitted at once (same prompt length, 128 output tokens).
Compares Spark single-node (local) against the split pipeline. Reports per-request TTFT/TPOT and aggregate
output tokens/s. Decode on the Spark batches the active requests (graphs per slot set, captured on warm-up).

usage: python benchmarks/concurrency_benchmark.py [--n 1 2 4] [--prompt p4k] [--configs local:8192 split:18:2048]
"""
import argparse, csv, json, os, statistics, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "inference/integration"))


def run(cli, ids, n, mode):
    out = [None] * n

    def w(i):
        out[i] = cli.generate(ids, mode=mode, timeout_s=600)
    th = [threading.Thread(target=w, args=(i,)) for i in range(n)]
    t0 = time.time()
    [t.start() for t in th]
    [t.join() for t in th]
    return out, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--prompt", default="p4k")
    ap.add_argument("--configs", nargs="+", default=["local:8192", "split:18:2048"])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/concurrency_results.csv"))
    a = ap.parse_args()
    import torch
    from prefill_worker import PrefillClient
    torch.set_grad_enabled(False)
    P = json.load(open(os.path.join(ROOT, "results/prompts/prompts.json")))
    ids = P[a.prompt]
    Ls = {int(c.split(":")[1]) for c in a.configs if c.startswith("split")}
    cli = PrefillClient(os.path.join(ROOT, "weights/Qwen3-30B-A3B-Instruct-2507"), L=max(Ls) if Ls else 18,
                        load_model=bool(Ls))
    rows = []
    for cfg in a.configs:
        kind, *rest = cfg.split(":")
        mode = "local" if kind == "local" else "split"
        cli.C = int(rest[-1])
        for n in a.n:
            run(cli, ids, n, mode)  # warm-up: captures batched decode graphs for this concurrency
            for rep in range(a.reps):
                out, wall = run(cli, ids, n, mode)
                toks = sum(len(o["tokens"]) for o in out)
                row = {"config": f"{mode}_C{cli.C}", "prompt": a.prompt, "n": n, "rep": rep,
                       "ttft_mean_ms": round(statistics.mean(o["ttft_ms"] for o in out), 1),
                       "ttft_max_ms": round(max(o["ttft_ms"] for o in out), 1),
                       "tpot_mean_ms": round(statistics.mean(o["tpot_ms"] for o in out), 2),
                       "wall_s": round(wall, 2), "out_tok_s": round(toks / wall, 2),
                       "req_per_min": round(60 * n / wall, 2)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
