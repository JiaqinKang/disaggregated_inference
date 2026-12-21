"""Deterministic benchmark prompts with an exact token count (chat template applied, generation prompt added).

Document text = WikiText-2 raw test split (Salesforce/wikitext rev b08601e0), consecutive lines starting at a
fixed offset per prompt, truncated at the token level so len(prompt) == target exactly. The same token ids are
fed to every configuration (vLLM baseline, single-node runtime, split runtime), so results are comparable.

usage: python inference/integration/prompts.py <model_dir> <parquet> <out.json>
"""
import json, sys
import pandas as pd
from transformers import AutoTokenizer

TARGETS = {"p1k": 1024, "p4k": 4096, "p8k": 8192, "p256": 256}
INSTR = "\n\nSummarize the text above in a few sentences, then list three key facts it contains."


def build(model_dir, parquet, out):
    tok = AutoTokenizer.from_pretrained(model_dir)
    lines = [l for l in pd.read_parquet(parquet)["text"].tolist() if l.strip()]
    res = {}
    for i, (name, n) in enumerate(sorted(TARGETS.items(), key=lambda kv: kv[1])):
        start = 500 * i
        doc_ids = tok("".join(lines[start:start + 4000]), add_special_tokens=False)["input_ids"]
        # binary-search the number of document tokens that makes the templated prompt exactly n tokens
        lo, hi = 0, len(doc_ids)
        def plen(k):
            msg = [{"role": "user", "content": tok.decode(doc_ids[:k]) + INSTR}]
            return tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=False)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(plen(mid)) <= n:
                lo = mid
            else:
                hi = mid - 1
        ids = list(plen(lo))
        while len(ids) < n:  # pad the document end with spaces-free filler token-by-token if retokenisation lost a few
            lo += 1
            ids = list(plen(lo))[:n] if len(plen(lo)) >= n else list(plen(lo))
        assert len(ids) == n, (name, len(ids))
        res[name] = ids
        print(name, len(ids), repr(tok.decode(ids[-40:]))[:120])
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    build(*sys.argv[1:4])
