"""Prefill kernel breakdown on a layer slice (default 4 layers, one 8K chunk).
usage: python benchmarks/prefill_profile.py model [nlayers] [T] [chunk]"""
import os, sys, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../inference/integration"))
from qwen3moe_rt import Qwen3MoeRT
torch.set_grad_enabled(False)
nl = int(sys.argv[2]) if len(sys.argv) > 2 else 4
T = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
C = int(sys.argv[4]) if len(sys.argv) > 4 else T
rt = Qwen3MoeRT(sys.argv[1], 0, nl, max_seqs=1, max_len=8448, verbose=False, fast_prefill=False)
ids = torch.randint(0, 150000, (T,), device="cuda", generator=torch.Generator("cuda").manual_seed(42))
def run():
    for c0 in range(0, T, C):
        rt.forward_chunk(0, rt.embed_tokens(ids[c0:c0 + C]), c0)
for _ in range(2): run()
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(3): run()
torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 3 * 1e3
print(f"{torch.cuda.get_device_name()} T={T} C={C}: {dt:.1f} ms for {nl} layers = {dt/nl:.2f} ms/layer")
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    run(); torch.cuda.synchronize()
tot = sum(e.self_device_time_total for e in prof.key_averages())
for e in sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)[:14]:
    print(f"{e.self_device_time_total/1e3/nl:8.2f} ms/layer {100*e.self_device_time_total/tot:5.1f}%  {e.count//nl:4d}x  {e.key[:90]}")
# A/B: reference vs fast prefill outputs and speed
x0 = rt.embed_tokens(ids[:C])
rt.fast_prefill = False; a = rt.forward_chunk(0, x0, 0).float()
rt.fast_prefill = True;  b = rt.forward_chunk(0, x0, 0).float()
print(f"fast vs ref prefill hidden: max|d| {(a-b).abs().max().item():.4f}  rel {((a-b).norm()/a.norm()).item():.2e}")
for fp in (False, True):
    rt.fast_prefill = fp; run(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(3): run()
    torch.cuda.synchronize(); print(f"fast_prefill={fp}: {(time.perf_counter()-t)/3*1e3/nl:.2f} ms/layer")
