#!/usr/bin/env python3
"""vLLM single-node baseline on the DGX Spark (BF16, same token-id prompts, greedy, 128 tokens, ignore_eos).

Offline LLM API, prefix caching OFF (otherwise repeated prompts would skip prefill), CUDA graphs on, one
scheduler step may hold a whole 8K prefill (max_num_batched_tokens >= 8448).
  TTFT  := wall time of generate(max_tokens=1)
  total := wall time of generate(max_tokens=128)
  TPOT  := (total - TTFT) / 127
Also saves the greedy tokens for agreement checks against HF / our runtime.

usage (Spark, conda env vllm): python benchmarks/vllm_baseline.py model results/prompts/prompts.json results/vllm_baseline.csv
"""
import csv, json, os, statistics, sys, time

from vllm import LLM, SamplingParams


def main(model, prompts, out, reps=3):
    P = json.load(open(prompts))
    llm = LLM(model=model, dtype="bfloat16", max_model_len=8448, gpu_memory_utilization=0.75,
              enable_prefix_caching=False, max_num_batched_tokens=8448, max_num_seqs=4, seed=42)
    import vllm
    s1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    s128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    rows, toks = [], {}
    for name in ["p1k", "p4k", "p8k"]:
        tp = {"prompt_token_ids": P[name]}
        llm.generate([tp], s128, use_tqdm=False)  # warm-up
        for rep in range(reps):
            t = time.perf_counter(); llm.generate([tp], s1, use_tqdm=False); ttft = (time.perf_counter() - t) * 1e3
            t = time.perf_counter(); o = llm.generate([tp], s128, use_tqdm=False); tot = (time.perf_counter() - t) * 1e3
            toks[name] = list(o[0].outputs[0].token_ids)
            r = {"config": f"vllm_{vllm.__version__}", "prompt": name, "T": len(P[name]), "rep": rep,
                 "ttft_ms": round(ttft, 1), "total_ms": round(tot, 1), "tpot_ms": round((tot - ttft) / 127, 3),
                 "prefill_tok_s": round(len(P[name]) / ttft * 1e3, 1), "decode_tok_s": round(127 / (tot - ttft) * 1e3, 2)}
            rows.append(r)
            print(json.dumps(r), flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(toks, open(os.path.splitext(out)[0] + "_tokens.json", "w"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
