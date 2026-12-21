"""Time one batch-1 decode step over layers [a,b) with CUDA graphs, after an 8K random prefix (seed 42).
With head=0 the lm_head is a tiny dummy (final norm + 8-row GEMM), so the number is the layer slice only.
This is the measurement that motivated pipelined decode (docs/performance_report.md §4.4).
usage: python benchmarks/decode_slice_profile.py <model_dir> <a> <b> <head 0|1>
  3090 Ti: ... weights/Qwen3-30B-A3B-Instruct-2507 0 18 0      Spark: ... model 18 48 1   /   model 0 48 1"""
import os, sys, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inference/integration"))
from qwen3moe_rt import Qwen3MoeRT
torch.set_grad_enabled(False)
m, a, b, head = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rt = Qwen3MoeRT(m, a, b, load_embed=True, load_head=bool(head), max_seqs=1, max_len=8448, verbose=True)
if not head:
    rt.lm_head = torch.zeros(8, rt.H, dtype=torch.bfloat16, device="cuda")
    rt.final_norm = torch.ones(rt.H, dtype=torch.bfloat16, device="cuda")
g = torch.Generator("cuda").manual_seed(42)
ids_p = torch.randint(0, 150000, (8192,), device="cuda", generator=g)
for c0 in range(0, 8192, 2048):
    rt.forward_chunk(0, rt.embed_tokens(ids_p[c0:c0 + 2048]), c0)
ids = torch.tensor([100], device="cuda")
for pos in (1000, 4200, 8300):
    p = torch.tensor([pos], device="cuda")
    for _ in range(3): rt.decode_step((0,), ids, p)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(100): rt.decode_step((0,), ids, p)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 100 * 1e3
    print(f"layers [{a},{b}) head={head} pos {pos:5d}: {dt:.3f} ms/step  ({dt/(b-a):.3f} ms/layer)", flush=True)
