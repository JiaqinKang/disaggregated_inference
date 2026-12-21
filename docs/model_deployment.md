# BF16 Qwen3-30B-A3B Deployment

## 1. Pinned versions

| Item | Value |
|---|---|
| Checkpoint | `Qwen/Qwen3-30B-A3B-Instruct-2507` @ **`0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`**. Spark: HF cache, symlinked as `~/disaggregated_Inf/model`. 3090 Ti host: shards 1–7 + tokenizer in `weights/Qwen3-30B-A3B-Instruct-2507/` (REVISION file) |
| Architecture | `Qwen3MoeForCausalLM`, 48 layers, hidden 2048, 32 Q / 4 KV heads × 128, 128 experts top-8 (norm_topk_prob), moe_intermediate 768, rope_theta 1e7, vocab 151936, untied lm_head |
| Weights | 18,867 tensors, all BF16, 61,064,245,248 B = 56.87 GiB; 1.161 GiB per layer; embeddings and lm_head 0.58 GiB each |
| Spark software | conda env `vllm`: Python 3.12.13, torch 2.10.0+cu130, **vLLM 0.19.0**, flashinfer 0.6.6, transformers 5.5.0; CUDA 13.0; driver 580.196.07. `accelerate 1.13.0` in project-local `third_party/pylib` (only for the HF reference) |
| 3090 Ti software | anaconda base: Python 3.13.5, torch 2.10.0+cu128, **vLLM 0.18.0** (kernels only), transformers 4.57.6; CUDA 12.8 toolkit; driver 580.159.03 |
| Transport | `libpdx.so` built from this repo (nvcc 12.8 sm_86 / nvcc 13.0 sm_121), rdma-core 50.0 |
| Earlier cached checkpoint | `Qwen/Qwen3-30B-A3B` @ `ad44e777…` (hybrid thinking model): same shapes, **not** used for any result |

## 2. Feasibility per node (Phase 0 analysis, confirmed in Phase 3)

| Option | Verdict | Evidence |
|---|---|---|
| A. Full BF16 model on the 3090 Ti host, with CPU offload | **Infeasible.** 24 GiB VRAM + 31 GiB RAM < 56.9 GiB of weights; offload would need about 37 GiB of pinned host RAM. NVMe paging would take > 20 s per prefill (estimate). | `hardware_inventory.md` |
| B. Heterogeneous placement: layers 0–17 BF16 on the 3090 Ti, full model on the Spark | **Implemented.** 21.47 GiB of weights on the 3090 Ti, peak 21.96 GiB during an 8K prefill | Phase 3 sizing run |
| C. vLLM pipeline parallelism across both nodes | Not used. Both nodes would join every decode step (not PD); it needs one identical vLLM/NCCL stack across x86 cu128 and aarch64 cu130, and the installed versions differ. | — |
| D. True PD with weights streamed from the Spark | Not implemented. The floor is about 3 s per prefill (37 GiB at 12 GB/s), worse than Spark single-node (1.35 s at 8K) | arithmetic from measured bandwidths |
| Spark decode, BF16 | **Works.** vLLM 0.19.0 single-node: TPOT 31.5–34.8 ms; our runtime: 32.3–37.0 ms | `performance_report.md` |
| RTX 3090 Ti single-node baseline | **Infeasible in BF16** (option A). Not measured; precision was not changed. | — |

## 3. Framework decision

| Requirement | Stock vLLM / SGLang | Chosen: own runtime (`qwen3moe_rt.py`) + vLLM kernels |
|---|---|---|
| Run layers [0,L) and export the boundary hidden state | not supported | `forward_chunk(l_from, l_to)` |
| Resume prefill at layer L from an injected hidden state | not supported (prompt_embeds only enter at layer 0) | supported |
| Inject externally produced KV for a subset of layers | stock PD connectors assume full-model workers and the same attention backend/layout | identical layout by construction |
| BF16 MoE kernels on SM 8.6 and SM 12.1 | — | vLLM `fused_experts` Triton kernel (both nodes) |
| Attention | — | FA2 varlen bundled with vLLM (`vllm.vllm_flash_attn`) for prefill (bottom-right causal + GQA); matmul+softmax decode over 1K-granular KV buckets |
| Norm / RoPE / router | — | vLLM `_custom_ops` rms_norm, fused_add_rms_norm, rotary_embedding (neox), topk_softmax |

Kernel probes are in `benchmarks/probes/`, and validation is in `performance_report.md` §6:
- `fused_experts` vs a naive reference: max diff 2e-3 on both GPUs
- FA varlen vs masked SDPA: 5e-4 on both
- vLLM RMSNorm vs the HF formula: bit-identical
- top-k softmax: identical expert ids

SGLang wasn't installed or evaluated. The custom runtime was needed for the layer split regardless of engine.

## 4. Unsupported configurations and workarounds

| Unsupported | Workaround |
|---|---|
| Full BF16 model on the prefill node | layer split, L=18 |
| GPUDirect RDMA on the DGX Spark | pinned-host staging on both nodes (cudaHostAlloc + ibv_reg_mr) |
| `libibverbs-dev` / perftest on the 3090 Ti host without root | `.deb` packages unpacked into `third_party/sysroot` |
| `accelerate` missing in the Spark env (HF `device_map`) | `pip install --target third_party/pylib`; the env is unchanged |
| PyTorch cu130 warns that SM 12.1 > 12.0 | works (all kernels validated); warning ignored |
| HF transformers 5.5 MoE as a fast reference | used only for correctness, never for timing |
| vLLM's own engine for the split | not possible, see §3; vLLM is still the single-node baseline |

## 5. Memory footprint

| Node | Item | Size |
|---|---|---|
| 3090 Ti | layers 0–17 + embeddings | 21.47 GiB |
| | KV cache (1 seq × 18 layers × 8448 tok) | 0.30 GiB |
| | peak during an 8K prefill | 21.96 GiB of 22.8 GiB free (the desktop uses ~0.5 GiB) |
| | staging ring | 12 MiB pinned host |
| Spark | full model | 56.87 GiB |
| | KV cache (4 seqs × 48 layers × 8448 tok) | 3.1 GiB |
| | pinned + registered arena | 1.68 GiB (4 × 430 MiB) |
| | process total (unified, incl. graphs/workspace) | about 72–74 GB system memory used |
