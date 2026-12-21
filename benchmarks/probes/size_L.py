# Probe: VRAM headroom + 8K prefill time of layers [0,L) on the 3090 Ti. usage: size_L.py L chunk
import os, sys, time, json, torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "inference/integration"))
from qwen3moe_rt import Qwen3MoeRT
L = int(sys.argv[1]); chunk = int(sys.argv[2])
free0 = torch.cuda.mem_get_info()[0] / 2**30
rt = Qwen3MoeRT(os.path.join(ROOT, "weights/Qwen3-30B-A3B-Instruct-2507"), 0, L, max_seqs=1, max_len=8448)
P = json.load(open(os.path.join(ROOT, "results/prompts/prompts.json")))
ids = torch.tensor(P["p8k"], device="cuda")
for rep in range(2):
    torch.cuda.synchronize(); t = time.perf_counter()
    for c0 in range(0, 8192, chunk):
        x = rt.forward_chunk(0, rt.embed_tokens(ids[c0:c0+chunk]), c0)
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    print(f"L={L} chunk={chunk} 8K prefill of {L} layers: {dt*1e3:.0f} ms ({dt*1e3/L:.1f} ms/layer)")
print(f"free before {free0:.2f} GiB, peak alloc {torch.cuda.max_memory_allocated()/2**30:.2f} GiB, "
      f"reserved {torch.cuda.memory_reserved()/2**30:.2f}, free now {torch.cuda.mem_get_info()[0]/2**30:.2f} GiB")
