#!/usr/bin/env python3
"""Batch-1 benchmark of a running vLLM OpenAI server (e.g. scripts/vllm_pp_serve.sh), same method as
benchmarks/vllm_baseline.py: same token-id prompts, greedy, ignore_eos, 128 new tokens, 3 reps after a warm-up.

  TTFT  := wall time of a non-streamed completion with max_tokens=1
  total := wall time of a non-streamed completion with max_tokens=128
  TPOT  := (total - TTFT) / 127
Also records streamed first-token latency and the mean inter-token gap of a streamed 128-token request,
and saves the greedy tokens (agreement vs results/vllm_baseline_tokens.json is printed).

usage: python3 benchmarks/vllm_server_bench.py http://$NODE_A_IP:8000 results/prompts/prompts.json out.csv [config_name]
       (after `source scripts/cluster.sh`, which loads config/cluster.env)
"""
import csv, json, os, sys, time, urllib.request


def post(url, body, stream=False):
    req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


def complete(url, ids, n):
    body = {"model": "qwen3moe", "prompt": ids, "max_tokens": n, "temperature": 0.0, "ignore_eos": True,
            "return_token_ids": True}
    t = time.perf_counter()
    r = json.load(post(url, body))
    return (time.perf_counter() - t) * 1e3, r["choices"][0]


def stream(url, ids, n):
    body = {"model": "qwen3moe", "prompt": ids, "max_tokens": n, "temperature": 0.0, "ignore_eos": True,
            "stream": True}
    t0 = time.perf_counter(); ts = []
    with post(url, body) as resp:
        for line in resp:
            if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                ts.append(time.perf_counter())
    first = (ts[0] - t0) * 1e3
    gap = (ts[-1] - ts[0]) * 1e3 / max(1, len(ts) - 1)
    return first, gap


def main(url, prompts, out, config="vllm_server"):
    P = json.load(open(prompts))
    ref_path = os.path.join(os.path.dirname(out) or ".", "vllm_baseline_tokens.json")
    ref = json.load(open(ref_path)) if os.path.exists(ref_path) else {}
    rows, toks = [], {}
    for name in ["p1k", "p4k", "p8k"]:
        ids = P[name]
        complete(url, ids, 128)  # warm-up
        for rep in range(3):
            ttft, _ = complete(url, ids, 1)
            tot, ch = complete(url, ids, 128)
            sfirst, sgap = stream(url, ids, 128)
            toks[name] = ch.get("token_ids")
            r = {"config": config, "prompt": name, "T": len(ids), "rep": rep, "ttft_ms": round(ttft, 1),
                 "total_ms": round(tot, 1), "tpot_ms": round((tot - ttft) / 127, 3),
                 "prefill_tok_s": round(len(ids) / ttft * 1e3, 1), "decode_tok_s": round(127 / (tot - ttft) * 1e3, 2),
                 "stream_first_ms": round(sfirst, 1), "stream_gap_ms": round(sgap, 3)}
            rows.append(r)
            print(json.dumps(r), flush=True)
        if toks[name] and name in ref:
            a, b = toks[name], ref[name]
            k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f"{name}: agree prefix with vllm_baseline_tokens = {k}/{len(b)}", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(toks, open(os.path.splitext(out)[0] + "_tokens.json", "w"))


if __name__ == "__main__":
    main(*sys.argv[1:5])
