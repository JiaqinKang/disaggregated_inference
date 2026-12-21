# Phase 0: pinned host<->GPU copy bandwidth probe (torch). Usage: python benchmarks/phase0_copy_bw.py
import torch,time
d=torch.device('cuda'); print(torch.cuda.get_device_name(0))
for mb in (16,96,384,768):
    n=mb*2**20; g=torch.empty(n,dtype=torch.uint8,device=d); h=torch.empty(n,dtype=torch.uint8,pin_memory=True)
    for name,f in (('D2H',lambda: h.copy_(g,non_blocking=True)),('H2D',lambda: g.copy_(h,non_blocking=True))):
        f(); torch.cuda.synchronize(); t=time.perf_counter(); it=10
        for _ in range(it): f()
        torch.cuda.synchronize(); dt=(time.perf_counter()-t)/it
        print(f"{name} {mb:4d} MiB  {n/dt/1e9:6.2f} GB/s  {dt*1e3:7.2f} ms")
