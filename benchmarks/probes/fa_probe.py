# Probe: FA2 varlen (vllm.vllm_flash_attn) bottom-right causal GQA vs masked SDPA: accuracy + timing.
import torch, time, torch.nn.functional as F
try:
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    print("vllm_flash_attn import OK")
except Exception as e:
    print("import fail", e); raise SystemExit
n, S = 1024, 8192
q = torch.randn(n, 32, 128, dtype=torch.bfloat16, device="cuda")
k = torch.randn(S, 4, 128, dtype=torch.bfloat16, device="cuda")
v = torch.randn(S, 4, 128, dtype=torch.bfloat16, device="cuda")
cq = torch.tensor([0, n], dtype=torch.int32, device="cuda"); ck = torch.tensor([0, S], dtype=torch.int32, device="cuda")
try:
    o = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck, max_seqlen_q=n, max_seqlen_k=S, causal=True, softmax_scale=128**-0.5)
except Exception as e:
    print("FA call failed:", str(e)[:300]); raise SystemExit
mask = torch.ones(n, S, dtype=torch.bool, device="cuda").tril(diagonal=S - n)
ref = F.scaled_dot_product_attention(q.transpose(0,1)[None], k.transpose(0,1)[None].repeat_interleave(8,1), v.transpose(0,1)[None].repeat_interleave(8,1), attn_mask=mask, scale=128**-0.5)[0].transpose(0,1)
print("maxdiff", (o.float()-ref.float()).abs().max().item())
for name, f in [("fa", lambda: flash_attn_varlen_func(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck, max_seqlen_q=n, max_seqlen_k=S, causal=True, softmax_scale=128**-0.5)),
                ("sdpa_mask", lambda: F.scaled_dot_product_attention(q.transpose(0,1)[None], k.transpose(0,1)[None].repeat_interleave(8,1), v.transpose(0,1)[None].repeat_interleave(8,1), attn_mask=mask, scale=128**-0.5))]:
    f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(10): f()
    torch.cuda.synchronize(); print(name, f"{(time.perf_counter()-t)/10*1e3:.2f} ms")
