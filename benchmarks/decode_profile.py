"""Decode-step A/B on a layer slice: reference body (plain torch ops) vs fast body (vLLM fused ops, padded
lm_head). Reports graph-replay ms/step at several positions and the logit difference between the two bodies.
usage: python benchmarks/decode_profile.py model [nlayers]"""
import os, sys, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../inference/integration"))
from qwen3moe_rt import Qwen3MoeRT
torch.set_grad_enabled(False)
nl = int(sys.argv[2]) if len(sys.argv) > 2 else 4
rt = Qwen3MoeRT(sys.argv[1], 0, nl, load_head=True, max_seqs=1, max_len=8448, verbose=False)
# fill the KV cache with a real prefix so attention is meaningful
ids_p = torch.randint(0, 150000, (8192,), device="cuda", generator=torch.Generator("cuda").manual_seed(42))
for c0 in range(0, 8192, 2048):
    rt.forward_chunk(0, rt.embed_tokens(ids_p[c0:c0 + 2048]), c0)
ids = torch.tensor([100], device="cuda")
for fast in (False, True):
    rt.fast = fast
    rt.graphs = {}; rt.graph_pool = None; torch.cuda.synchronize()
    for pos in (1000, 4200, 8300):
        p = torch.tensor([pos], device="cuda")
        for _ in range(3): rt.decode_step((0,), ids, p)
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(50): rt.decode_step((0,), ids, p)
        torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 50 * 1e3
        print(f"fast={fast} pos {pos:5d} bucket {rt.bucket_for(pos+1):5d}: {dt:.3f} ms/step ({nl} layers + lm_head)")
for pos in (1000, 4200, 8300):
    p = torch.tensor([pos], device="cuda")
    rt.fast = False; a = rt.decode_step((0,), ids, p, use_graph=False).clone()
    rt.fast = True;  b = rt.decode_step((0,), ids, p, use_graph=False).clone()
    print(f"pos {pos}: max|dlogit| {(a-b).abs().max().item():.4f}  argmax equal {bool(a.argmax()==b.argmax())}")
