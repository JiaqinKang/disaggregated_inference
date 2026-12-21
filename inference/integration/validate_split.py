"""Validate split-mode outputs (3090 Ti layers [0,L) -> RDMA -> Spark) against the HF single-node reference
and the vLLM baseline tokens. Greedy, natural EOS stop for the HF comparison (as the reference was generated).
usage: python inference/integration/validate_split.py [--L 18 --C 2048]"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prefill_worker import PrefillClient  # noqa: E402
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser(); ap.add_argument("--L", type=int, default=18); ap.add_argument("--C", type=int, default=2048)
ap.add_argument("--mode", default="split", choices=["split", "pp"])
a = ap.parse_args()
torch.set_grad_enabled(False)
P = json.load(open(os.path.join(ROOT, "results/prompts/prompts.json")))
vt = json.load(open(os.path.join(ROOT, "results/vllm_baseline_tokens.json")))
cli = PrefillClient(os.path.join(ROOT, "weights/Qwen3-30B-A3B-Instruct-2507"), L=a.L, C=a.C, pp_decode=a.mode == "pp")
out = []
for p in ["p256", "p1k", "p4k", "p8k"]:
    ref = torch.load(os.path.join(ROOT, f"results/reference/hf_{p}.pt"))
    r = cli.generate(P[p], mode=a.mode, verify=True, ignore_eos=False)
    t, h = r["tokens"], ref["tokens"]
    n = min(len(t), len(h)); ag = next((i for i in range(n) if t[i] != h[i]), n)
    row = {"prompt": p, "split_tokens": len(t), "hf_tokens": len(h), "agree_prefix_vs_hf": ag,
           "exact_vs_hf": ag == n and len(t) == len(h),
           "hf_margin_at_divergence": float(ref["margins"][ag]) if ag < n else None}
    if p in vt:
        r2 = cli.generate(P[p], mode=a.mode, ignore_eos=True)
        v = vt[p]; m = min(len(v), len(r2["tokens"]))
        row["agree_prefix_vs_vllm"] = next((i for i in range(m) if v[i] != r2["tokens"][i]), m)
    out.append(row); print(json.dumps(row), flush=True)
json.dump(out, open(os.path.join(ROOT, "results/validation_split_vs_reference.json" if a.mode == "split"
                     else "results/validation_pp_vs_reference.json"), "w"), indent=1)
cli.close()
