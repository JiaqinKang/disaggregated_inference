"""Validate the custom runtime (all 48 layers on the Spark) against the HF transformers reference.

For each prompt: chunked prefill (C tokens) -> first-token logits vs HF (max |diff|, cosine, top-1, top-5
overlap), then greedy decode (CUDA graphs) until EOS/128 -> token agreement with HF. A divergence is
classified as a near-tie when HF's own top1-top2 margin at that step is < tie_margin (BF16 noise can flip
such choices legitimately; after a flip the continuations differ by construction).

usage: python inference/integration/validate_single.py model results/prompts/prompts.json results/reference [--chunk 1024]
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen3moe_rt import Qwen3MoeRT  # noqa: E402

EOS = {151645, 151643}


def compare(name, logits0, toks, ref, tie_margin):
    rl = ref["first_logits"].to(logits0.device)
    d = (logits0 - rl).abs()
    cos = torch.nn.functional.cosine_similarity(logits0, rl, dim=0).item()
    top5 = len(set(logits0.topk(5).indices.tolist()) & set(rl.topk(5).indices.tolist()))
    rt = ref["tokens"]
    n = min(len(toks), len(rt))
    agree = next((i for i in range(n) if toks[i] != rt[i]), n)
    div = None
    if agree < n:
        div = {"step": agree, "hf_margin": float(ref["margins"][agree]), "near_tie": float(ref["margins"][agree]) < tie_margin}
    return {"prompt": name, "first_logit_max_abs_diff": d.max().item(), "first_logit_mean_abs_diff": d.mean().item(),
            "cosine": cos, "top1_match": int(logits0.argmax() == rl.argmax()), "top5_overlap": top5,
            "tokens_compared": n, "tokens_agree_prefix": agree, "exact_match": agree == n and len(toks) == len(rt),
            "divergence": div}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("prompts"); ap.add_argument("refdir")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--tie-margin", type=float, default=0.5)
    ap.add_argument("--out", default="results/validation_single_node.json")
    a = ap.parse_args()
    P = json.load(open(a.prompts))
    rt = Qwen3MoeRT(a.model, 0, None, max_seqs=1, max_len=8448)
    res = []
    for name in ["p256", "p1k", "p4k", "p8k"]:
        ref = torch.load(os.path.join(a.refdir, f"hf_{name}.pt"))
        ids = torch.tensor(P[name], device="cuda")
        T = len(P[name])
        logits = rt.prefill(0, ids, chunk=a.chunk)[0]
        toks = [int(logits.argmax())]
        pos = T
        while len(toks) < 128 and toks[-1] not in EOS:
            lg = rt.decode_step((0,), torch.tensor([toks[-1]], device="cuda"), torch.tensor([pos], device="cuda"))
            toks.append(int(lg[0].argmax()))
            pos += 1
        r = compare(name, logits, toks, ref, a.tie_margin)
        # graph vs eager decode equivalence on the first 16 steps
        rt.prefill(0, ids, chunk=a.chunk)
        eq = 0
        for i in range(16):
            t_in = torch.tensor([toks[i]], device="cuda"); p_in = torch.tensor([T + i], device="cuda")
            le = rt.decode_step((0,), t_in, p_in, use_graph=False)
            eq += int(int(le[0].argmax()) == toks[i + 1])
        r["graph_vs_eager_16_steps_agree"] = eq
        res.append(r)
        print(json.dumps(r), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
