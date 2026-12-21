# Probe: vLLM fused_experts (BF16) vs naive reference + timing (T=1, T=1024). Run with each node's python.
import torch, time, warnings; warnings.filterwarnings("ignore")
import vllm
from vllm.model_executor.layers.fused_moe import fused_experts
print("vllm", vllm.__version__, torch.cuda.get_device_name(0))
E,H,I=128,2048,768
w1=torch.randn(E,2*I,H,dtype=torch.bfloat16,device="cuda")*0.02
w2=torch.randn(E,H,I,dtype=torch.bfloat16,device="cuda")*0.02
for T in (1,1024):
    x=torch.randn(T,H,dtype=torch.bfloat16,device="cuda")
    logits=torch.randn(T,E,dtype=torch.float32,device="cuda")
    tw,ti=torch.topk(torch.softmax(logits,-1),8); tw=tw/tw.sum(-1,keepdim=True)
    try:
        out=fused_experts(x,w1,w2,tw.float(),ti.to(torch.int32))
    except Exception as e:
        print("ERR", type(e).__name__, str(e)[:400]); raise
    # reference
    ref=torch.zeros_like(x,dtype=torch.float32)
    for t in range(min(T,4)):
        for k in range(8):
            e=ti[t,k]; g,u=(x[t]@w1[e].T).float().chunk(2)
            ref[t]+=tw[t,k]*((torch.nn.functional.silu(g)*u).bfloat16()@w2[e].T).float()
    print(T,"maxdiff",(out[:4].float()-ref[:4]).abs().max().item(), "refmax",ref[:4].abs().max().item())
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(20): fused_experts(x,w1,w2,tw.float(),ti.to(torch.int32))
    torch.cuda.synchronize(); print(T,"ms",(time.perf_counter()-t0)/20*1e3)
