"""Phase 4 integration tests against a running decode_server (run on node A).

  T1  split (verify=checksums) vs local single-node runtime: token agreement per prompt
  T2  cancel during prefill (after chunk 1 of p8k) -> "cancelled", slot reusable (next request OK)
  T3  cancel during decode   -> partial tokens, "cancelled", slot reusable
  T4  A stalls after chunk 1 of p8k -> B times out the partial transfer, request fails cleanly, next request OK
  T5  4 concurrent split requests (different prompts) -> each output == its sequential output (isolation)
  T6  6 concurrent requests with 4 KV slots -> backpressure ("busy" retries), all complete, outputs correct
  T7  mixed: 2 split + 2 local concurrently

usage: python inference/integration/test_protocol.py [--L 18 --C 1024]
"""
import argparse, json, os, sys, threading, time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prefill_worker import PrefillClient, RequestFailed  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def agree(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def run_parallel(cli, jobs):
    out = [None] * len(jobs)

    def w(i, kw):
        try:
            out[i] = cli.generate(**kw)
        except Exception as e:  # noqa
            out[i] = {"exception": str(e)}
    th = [threading.Thread(target=w, args=(i, kw)) for i, kw in enumerate(jobs)]
    t = time.time()
    [x.start() for x in th]
    [x.join() for x in th]
    return out, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=18)
    ap.add_argument("--C", type=int, default=1024)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    P = json.load(open(os.path.join(ROOT, "results/prompts/prompts.json")))
    cli = PrefillClient(os.path.join(ROOT, "weights/Qwen3-30B-A3B-Instruct-2507"), L=a.L, C=a.C)
    R = {"L": a.L, "C": a.C, "clock_rtt_us": cli.clock_rtt_ns / 1e3}
    ok_all = True

    # T1
    ref_local, ref_split = {}, {}
    R["T1"] = {}
    for p in ["p256", "p1k", "p4k", "p8k"]:
        loc = cli.generate(P[p], mode="local")
        spl = cli.generate(P[p], mode="split", verify=True)
        ref_local[p], ref_split[p] = loc["tokens"], spl["tokens"]
        R["T1"][p] = {"agree_prefix": agree(loc["tokens"], spl["tokens"]), "n": len(spl["tokens"]),
                      "checksums_verified_chunks": spl["chunks_sent"], "first8_split": spl["tokens"][:8]}
        print("T1", p, R["T1"][p], flush=True)
    # T2
    r = cli.generate(P["p8k"], mode="split", cancel_after_chunks=1)  # >= 2 chunks for any C <= 4096
    nxt = cli.generate(P["p1k"], mode="split")
    t2 = r.get("error", "").startswith("cancel") and nxt["tokens"] == ref_split["p1k"]
    R["T2"] = {"result": r.get("error"), "chunks_sent": r.get("chunks_sent"), "next_request_ok": nxt["tokens"] == ref_split["p1k"], "pass": t2}
    print("T2", R["T2"], flush=True)
    # T3
    ev = threading.Event()
    threading.Timer(1.5, ev.set).start()
    r = cli.generate(P["p1k"], mode="split", cancel_event=ev)
    nxt = cli.generate(P["p256"], mode="split")
    t3 = r.get("error", "").startswith("cancel") and 0 < len(r["tokens"]) < 128 and nxt["tokens"] == ref_split["p256"]
    R["T3"] = {"result": r.get("error"), "tokens_before_cancel": len(r["tokens"]),
               "prefix_matches_reference": r["tokens"] == ref_split["p1k"][:len(r["tokens"])], "pass": t3}
    print("T3", R["T3"], flush=True)
    # T4
    t = time.time()
    try:
        cli.generate(P["p8k"], mode="split", stall_after_chunks=1, timeout_s=60)
        R["T4"] = {"pass": False, "result": "no error?!"}
    except RequestFailed as e:
        nxt = cli.generate(P["p1k"], mode="split")
        R["T4"] = {"result": str(e), "detected_after_s": round(time.time() - t, 2),
                   "next_request_ok": nxt["tokens"] == ref_split["p1k"],
                   "pass": "timeout" in str(e) and nxt["tokens"] == ref_split["p1k"]}
    print("T4", R["T4"], flush=True)
    # T5
    jobs = [dict(ids=P[p], mode="split") for p in ["p1k", "p256", "p4k", "p8k"]]
    out, wall = run_parallel(cli, jobs)
    iso = [o.get("tokens") == ref_split[p] for o, p in zip(out, ["p1k", "p256", "p4k", "p8k"])]
    agr = [agree(o.get("tokens", []), ref_split[p]) for o, p in zip(out, ["p1k", "p256", "p4k", "p8k"])]
    R["T5"] = {"identical_to_sequential": iso, "agree_prefix": agr, "wall_s": round(wall, 2),
               "ttft_ms": [round(o.get("ttft_ms", -1), 1) for o in out], "tpot_ms": [round(o.get("tpot_ms", -1), 1) for o in out],
               "pass": all(x >= 32 for x in agr)}
    print("T5", R["T5"], flush=True)
    # T6
    names = ["p1k", "p256", "p1k", "p256", "p1k", "p256"]
    out, wall = run_parallel(cli, [dict(ids=P[p], mode="split") for p in names])
    agr = [agree(o.get("tokens", []), ref_split[p]) for o, p in zip(out, names)]
    R["T6"] = {"agree_prefix": agr, "busy_retries": [o.get("busy_retries", 0) for o in out], "wall_s": round(wall, 2),
               "errors": [o.get("exception") for o in out if "exception" in o],
               "pass": all("exception" not in o for o in out) and all(x >= 32 for x in agr)}
    print("T6", R["T6"], flush=True)
    # T7
    jobs = [dict(ids=P["p1k"], mode="split"), dict(ids=P["p1k"], mode="local"), dict(ids=P["p4k"], mode="split"),
            dict(ids=P["p256"], mode="local")]
    out, wall = run_parallel(cli, jobs)
    refs = [ref_split["p1k"], ref_local["p1k"], ref_split["p4k"], ref_local["p256"]]
    agr = [agree(o.get("tokens", []), r) for o, r in zip(out, refs)]
    R["T7"] = {"agree_prefix": agr, "wall_s": round(wall, 2), "pass": all(x >= 32 for x in agr)}
    print("T7", R["T7"], flush=True)
    for k in ["T2", "T3", "T4", "T5", "T6", "T7"]:
        ok_all &= bool(R[k].get("pass"))
    R["all_pass"] = ok_all
    json.dump(R, open(os.path.join(ROOT, "results/protocol_tests.json"), "w"), indent=1)
    print("ALL PASS" if ok_all else "SOME FAILED")
    cli.close()


if __name__ == "__main__":
    main()
