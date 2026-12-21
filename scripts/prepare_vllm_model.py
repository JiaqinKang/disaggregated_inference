#!/usr/bin/env python3
"""Make the model directory stock vLLM loads (VLLM_MODEL_PATH in config/cluster.env), on either node.

    python3 scripts/prepare_vllm_model.py WEIGHTS_DIR

The directory holds symlinks to the files in WEIGHTS_DIR (nothing is copied) plus a model.safetensors.index.json
that lists only the shards present. vLLM refuses an index that names absent shards, and node A only downloads the
shards its layers need (scripts/fetch_model.py --node prefill). On node B, with all 16 shards, the index is unchanged.
Both nodes must use the same path, because Ray starts every worker with the head's model argument.
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "inference", "integration"))
from cluster import CFG, local_path  # noqa: E402


def main(src):
    src = local_path(src)
    dst = os.path.expanduser(CFG["VLLM_MODEL_PATH"])
    if os.path.islink(dst):
        os.unlink(dst)  # an old symlink to some directory: remove the link only, never its target
    elif os.path.realpath(dst) == os.path.realpath(src):
        sys.exit(f"refusing: {dst} is the weights directory itself; set VLLM_MODEL_PATH to a different path")
    elif os.path.isdir(dst):
        real = [f for f in os.listdir(dst) if f != "model.safetensors.index.json" and not os.path.islink(os.path.join(dst, f))]
        if real:
            sys.exit(f"refusing: {dst} holds real files ({real[0]}, ...), not links made by this script")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f == "model.safetensors.index.json":
            continue
        link = os.path.join(dst, f)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.join(src, f), link)
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    full = idx["weight_map"]
    idx["weight_map"] = {k: v for k, v in full.items() if os.path.exists(os.path.join(src, v))}
    json.dump(idx, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=1)
    shards = sorted(set(idx["weight_map"].values()))
    print(f"{dst}: {len(shards)} shards, {len(idx['weight_map'])} of {len(full)} tensors indexed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else CFG["NODE_A_WEIGHTS"])
