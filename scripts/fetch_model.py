#!/usr/bin/env python3
"""Download the exact checkpoint used for every result in this repo (BF16, pinned revision).

  decode node (DGX Spark): whole model                -> python scripts/fetch_model.py --node decode --out model
  prefill node (3090 Ti) : only shards holding layers [0,L) + embeddings
                                                      -> python scripts/fetch_model.py --node prefill --L 18

The prefill node computes the shard list from model.safetensors.index.json, so it fetches 7 of 16 shards
(~27 GB) for L=18 instead of the full 57 GB. Needs `huggingface_hub` (any recent version).
"""
import argparse, json, os, re

REPO = "Qwen/Qwen3-30B-A3B-Instruct-2507"
REVISION = "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"
META = ["config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json",
        "tokenizer_config.json", "vocab.json", "merges.txt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", choices=["prefill", "decode"], required=True)
    ap.add_argument("--L", type=int, default=18, help="prefill node: number of layers it runs")
    ap.add_argument("--out", default=None, help="default: weights/Qwen3-30B-A3B-Instruct-2507")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = a.out or os.path.join(root, "weights", "Qwen3-30B-A3B-Instruct-2507")
    os.makedirs(out, exist_ok=True)
    if a.node == "decode":
        snapshot_download(REPO, revision=REVISION, local_dir=out)
    else:
        for f in META:
            hf_hub_download(REPO, f, revision=REVISION, local_dir=out)
        wm = json.load(open(os.path.join(out, "model.safetensors.index.json")))["weight_map"]
        need = set()
        for k, f in wm.items():
            m = re.match(r"model\.layers\.(\d+)\.", k)
            if (m and int(m.group(1)) < a.L) or k.startswith("model.embed_tokens"):
                need.add(f)
        for f in sorted(need):
            print("fetch", f, flush=True)
            hf_hub_download(REPO, f, revision=REVISION, local_dir=out)
    with open(os.path.join(out, "REVISION"), "w") as fh:
        fh.write(REVISION + "\n")
    print(f"done: {out} @ {REVISION}")


if __name__ == "__main__":
    main()
