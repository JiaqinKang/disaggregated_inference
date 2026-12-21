"""Read config/cluster.env, the single file holding every machine-specific value (IPs, NIC names, ssh alias, paths).

Environment variables with the same name override the file, e.g. `NODE_B_IP=10.0.0.2 python ...`.
    from cluster import CFG, local_path
    CFG["NODE_B_IP"]   -> "10.10.10.2"
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONFIG_FILE = os.path.join(ROOT, "config", "cluster.env")


def _load(path=CONFIG_FILE):
    cfg = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip().strip("'\"")
    for k in list(cfg):
        cfg[k] = os.environ.get(k, cfg[k])
    return cfg


CFG = _load()


def local_path(value):
    """Expand ~ for a path that lives on this node; relative paths are taken from the repo root."""
    p = os.path.expanduser(value)
    return p if os.path.isabs(p) else os.path.join(ROOT, p)
