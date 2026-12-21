# Probe: lm_head GEMV variants and vLLM fused rms_norm / topk_softmax vs HF formulas (GB10).
import torch, time, torch.nn.functional as F
import vllm._custom_ops as ops
def bench(f, n=50):
    for _ in range(5): f()
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/n*1e3
W = torch.randn(151936, 2048, dtype=torch.bfloat16, device="cuda")*0.02
x1 = torch.randn(1, 2048, dtype=torch.bfloat16, device="cuda")
x8 = torch.randn(8, 2048, dtype=torch.bfloat16, device="cuda")
print("lm_head M=1  F.linear   %.3f ms" % bench(lambda: F.linear(x1, W)))
print("lm_head M=8  F.linear   %.3f ms" % bench(lambda: F.linear(x8, W)))
print("lm_head M=1  matmul W@x %.3f ms" % bench(lambda: torch.matmul(W, x1[0])))
Wc = W.view(8, -1, 2048)
print("lm_head M=1  bmm split8 %.3f ms" % bench(lambda: torch.bmm(Wc, x1.T.expand(8, 2048, 1).contiguous())))
xs = torch.zeros(16, 2048, dtype=torch.bfloat16, device="cuda")
print("lm_head M=16 F.linear   %.3f ms" % bench(lambda: F.linear(xs, W)))
# rms norm
w = torch.ones(2048, dtype=torch.bfloat16, device="cuda")
def hf_rms(x):
    xf = x.float(); xf = xf*torch.rsqrt(xf.pow(2).mean(-1, keepdim=True)+1e-6); return w*xf.to(torch.bfloat16)
out = torch.empty_like(x1)
print("rms hf     %.4f ms" % bench(lambda: hf_rms(x1)))
print("rms vllm   %.4f ms" % bench(lambda: ops.rms_norm(out, x1, w, 1e-6)))
ops.rms_norm(out, x1, w, 1e-6); print("rms maxdiff", (out.float()-hf_rms(x1).float()).abs().max().item())
# topk softmax
g = torch.randn(1, 128, dtype=torch.bfloat16, device="cuda")
tw = torch.empty(1, 8, dtype=torch.float32, device="cuda"); ti = torch.empty(1, 8, dtype=torch.int32, device="cuda"); tk = torch.empty(1, 8, dtype=torch.int32, device="cuda")
def hf_topk():
    p = torch.softmax(g, -1, dtype=torch.float); a, b = torch.topk(p, 8); return a/a.sum(-1, keepdim=True), b
print("topk hf    %.4f ms" % bench(hf_topk))
print("topk vllm  %.4f ms" % bench(lambda: ops.topk_softmax(tw, ti, tk, g, True)))
ops.topk_softmax(tw, ti, tk, g, True); a, b = hf_topk()
print("topk ids equal", bool((b.int().sort().values == ti.sort().values).all()), "w maxdiff", (a.sort().values - tw.sort().values).abs().max().item())
