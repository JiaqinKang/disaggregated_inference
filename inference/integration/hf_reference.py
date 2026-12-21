"""Single-node numerical reference: HF transformers Qwen3MoeForCausalLM, BF16, greedy, on the DGX Spark.

For each prompt (token ids from results/prompts/prompts.json) records:
  tokens         generated ids (greedy, stops at EOS or max_new)
  first_logits   fp32 logits of the first generated token (full vocab)
  margins        per step: top1 - top2 logit (how decisive each greedy choice was)
Saved as results/reference/hf_<prompt>.pt. Run with the Spark `vllm` conda env (transformers 5.5.0).

usage: python inference/integration/hf_reference.py <model_dir> <prompts.json> <outdir> [prompt names...]
"""
import json, os, sys, time
import torch
from transformers import AutoModelForCausalLM


def main(model_dir, prompts, outdir, names):
    os.makedirs(outdir, exist_ok=True)
    P = json.load(open(prompts))
    t = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa")
    model.eval()
    print(f"loaded in {time.time()-t:.0f}s", flush=True)
    for name in names or ["p256", "p1k", "p4k", "p8k"]:
        ids = torch.tensor([P[name]], device="cuda")
        t = time.time()
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=128, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 output_logits=True, return_dict_in_generate=True)
        gen = out.sequences[0, ids.shape[1]:].tolist()
        logits = torch.stack(out.logits, 0)[:, 0].float()  # [steps, V]
        top2 = logits.topk(2, dim=-1).values
        res = {"tokens": gen, "first_logits": logits[0].cpu(), "margins": (top2[:, 0] - top2[:, 1]).cpu(),
               "prompt_len": ids.shape[1]}
        torch.save(res, os.path.join(outdir, f"hf_{name}.pt"))
        print(f"{name}: {len(gen)} tokens in {time.time()-t:.1f}s  first={gen[:8]}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
