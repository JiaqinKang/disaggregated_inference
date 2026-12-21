"""Minimal BF16 Qwen3-MoE runtime that can run any contiguous layer range [layer_start, layer_end).

Used on both nodes so the KV-cache layout is identical by construction:
    K[l], V[l] : torch.bfloat16 [max_seqs, n_kv_heads=4, max_len, head_dim=128]   (one pair per local layer)
Numerics follow HF transformers' Qwen3Moe (RMSNorm in fp32, RoPE cos/sin cast to bf16, router softmax in
fp32 -> top-8 -> renormalise). Experts use vLLM's fused_experts Triton kernel (BF16) — the only vLLM piece
imported; vLLM's engine/scheduler are not used.

Prefill: `forward_chunk` (eager, variable length, chunked with a lower-right causal mask).
Decode : `decode_step` (all layers on this node), CUDA-graph captured per (slots, kv-bucket).
"""
import json, os, glob, math, time
import torch
import torch.nn.functional as F
from safetensors import safe_open

try:
    from vllm.model_executor.layers.fused_moe import fused_experts as _vllm_fused_experts
except Exception as e:  # pragma: no cover
    _vllm_fused_experts = None
    _vllm_import_error = e
try:  # vLLM fused CUDA ops (rms_norm, fused_add_rms_norm, rotary_embedding, topk_softmax) for the decode path
    import vllm._custom_ops as _ops
except Exception:  # pragma: no cover
    _ops = None
try:  # FlashAttention-2 varlen (bundled with vLLM): bottom-right causal + GQA, works on SM 8.6 and SM 12.1
    from vllm.vllm_flash_attn import flash_attn_varlen_func as _fa_varlen
except Exception:  # pragma: no cover
    _fa_varlen = None


def rms_norm(x, w, eps):
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(dt)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Qwen3MoeRT:
    def __init__(self, model_dir, layer_start=0, layer_end=None, device="cuda", max_seqs=1, max_len=8448,
                 load_embed=None, load_head=None, verbose=True, fast_decode=True, fast_prefill=True):
        self.dir = model_dir
        self.cfg = json.load(open(os.path.join(model_dir, "config.json")))
        c = self.cfg
        self.n_layers = c["num_hidden_layers"]
        self.a = layer_start
        self.b = self.n_layers if layer_end is None else layer_end
        self.dev = torch.device(device)
        self.H, self.nh, self.nkv, self.hd = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.E, self.topk, self.I = c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"]
        self.eps = c["rms_norm_eps"]
        self.norm_topk = c.get("norm_topk_prob", True)
        self.max_seqs, self.max_len = max_seqs, max_len
        self.has_embed = (self.a == 0) if load_embed is None else load_embed
        self.has_head = (self.b == self.n_layers) if load_head is None else load_head
        self.scale = self.hd ** -0.5
        if _vllm_fused_experts is None:
            raise RuntimeError(f"vLLM fused_experts unavailable: {_vllm_import_error}")
        t0 = time.time()
        self._load()
        if verbose:
            gib = torch.cuda.memory_allocated(self.dev) / 2**30
            print(f"[rt] layers [{self.a},{self.b}) embed={self.has_embed} head={self.has_head} loaded in "
                  f"{time.time()-t0:.1f}s, GPU alloc {gib:.2f} GiB", flush=True)
        # KV cache (our wire/storage layout)
        shape = (max_seqs, self.nkv, max_len, self.hd)
        self.K = [torch.zeros(shape, dtype=torch.bfloat16, device=self.dev) for _ in range(self.b - self.a)]
        self.V = [torch.zeros(shape, dtype=torch.bfloat16, device=self.dev) for _ in range(self.b - self.a)]
        # RoPE tables (fp32 like HF, cast to bf16 at use)
        inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, self.hd, 2, dtype=torch.int64).float().to(self.dev) / self.hd))
        pos = torch.arange(max_len, device=self.dev, dtype=torch.float32)
        fr = torch.outer(pos, inv)
        emb = torch.cat((fr, fr), dim=-1)
        self.cos = emb.cos().to(torch.bfloat16)
        self.sin = emb.sin().to(torch.bfloat16)
        # vLLM rotary cache layout [pos, cos(64) | sin(64)], bf16 like HF's cos/sin
        self.cos_sin = torch.cat((self.cos[:, : self.hd // 2], self.sin[:, : self.hd // 2]), dim=-1).contiguous()
        self.fast = bool(fast_decode and _ops is not None)
        self.fast_prefill = bool(fast_prefill and _ops is not None)
        self.graphs = {}
        self.graph_pool = None

    # ------------------------------------------------------------------ weights
    def _load(self):
        idx = json.load(open(os.path.join(self.dir, "model.safetensors.index.json")))["weight_map"]
        want = {}
        for k, f in idx.items():
            if ".layers." in k:
                l = int(k.split(".layers.")[1].split(".")[0])
                if self.a <= l < self.b:
                    want[k] = f
            elif (k.startswith("model.embed_tokens") and self.has_embed) or \
                 ((k.startswith("lm_head") or k.startswith("model.norm")) and self.has_head):
                want[k] = f
        bf = torch.bfloat16
        nl = self.b - self.a
        E, I, H = self.E, self.I, self.H
        self.w13 = [torch.empty(E, 2 * I, H, dtype=bf, device=self.dev) for _ in range(nl)]
        self.w2 = [torch.empty(E, H, I, dtype=bf, device=self.dev) for _ in range(nl)]
        self.lw = [dict() for _ in range(nl)]
        by_file = {}
        for k, f in want.items():
            by_file.setdefault(f, []).append(k)
        for f, keys in sorted(by_file.items()):
            with safe_open(os.path.join(self.dir, f), framework="pt", device=str(self.dev)) as h:
                for k in keys:
                    t = h.get_tensor(k).to(self.dev, non_blocking=False)
                    if ".layers." in k:
                        rest = k.split(".layers.")[1]
                        l = int(rest.split(".")[0]) - self.a
                        name = rest.split(".", 1)[1]
                        if ".experts." in name:
                            e = int(name.split(".experts.")[1].split(".")[0])
                            if name.endswith("gate_proj.weight"):
                                self.w13[l][e, :I].copy_(t)
                            elif name.endswith("up_proj.weight"):
                                self.w13[l][e, I:].copy_(t)
                            elif name.endswith("down_proj.weight"):
                                self.w2[l][e].copy_(t)
                            else:
                                raise KeyError(k)
                        else:
                            self.lw[l][name] = t
                    elif k == "model.embed_tokens.weight":
                        self.embed = t
                    elif k == "lm_head.weight":
                        self.lm_head = t
                    elif k == "model.norm.weight":
                        self.final_norm = t
                    del t
        for l in range(nl):
            for n in ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                      "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                      "input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate.weight"]:
                assert n in self.lw[l], f"missing layer {l + self.a} {n}"

    # ------------------------------------------------------------------ blocks
    def _qkv(self, l, x, pos):
        """x [n,H] -> q [n,nh,hd], k/v [n,nkv,hd] with q/k-norm and RoPE at positions pos [n]."""
        w = self.lw[l]
        n = x.shape[0]
        q = rms_norm(F.linear(x, w["self_attn.q_proj.weight"]).view(n, self.nh, self.hd), w["self_attn.q_norm.weight"], self.eps)
        k = rms_norm(F.linear(x, w["self_attn.k_proj.weight"]).view(n, self.nkv, self.hd), w["self_attn.k_norm.weight"], self.eps)
        v = F.linear(x, w["self_attn.v_proj.weight"]).view(n, self.nkv, self.hd)
        cos = self.cos[pos].unsqueeze(1)
        sin = self.sin[pos].unsqueeze(1)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        return q, k, v

    def _moe(self, l, x):
        w = self.lw[l]
        logits = F.linear(x, w["mlp.gate.weight"])
        p = torch.softmax(logits, dim=-1, dtype=torch.float)
        tw, ti = torch.topk(p, self.topk, dim=-1)
        if self.norm_topk:
            tw = tw / tw.sum(dim=-1, keepdim=True)
        return _vllm_fused_experts(x, self.w13[l], self.w2[l], tw, ti.to(torch.int32))

    # ------------------------------------------------------------------ prefill (eager)
    @torch.inference_mode()
    def embed_tokens(self, ids):
        return F.embedding(ids, self.embed)

    @torch.inference_mode()
    def forward_chunk(self, slot, x, pos0, l_from=0, l_to=None):
        """Run local layers [l_from, l_to) (local indices; default: all) over one prompt chunk of one sequence.
        x: [n,H] bf16 hidden states (input of layer l_from), positions pos0..pos0+n-1. Writes those layers' KV
        into cache slot `slot`. Returns the hidden state after the last layer run ([n,H])."""
        n = x.shape[0]
        S = pos0 + n
        assert S <= self.max_len, f"sequence {S} > max_len {self.max_len}"
        pos = torch.arange(pos0, S, device=self.dev)
        l_to = (self.b - self.a) if l_to is None else l_to
        if self.fast_prefill:
            return self._forward_chunk_fast(slot, x, pos0, pos, l_from, l_to)
        for l in range(l_from, l_to):
            w = self.lw[l]
            res = x
            h = rms_norm(x, w["input_layernorm.weight"], self.eps)
            q, k, v = self._qkv(l, h, pos)
            self.K[l][slot, :, pos0:S].copy_(k.transpose(0, 1))
            self.V[l][slot, :, pos0:S].copy_(v.transpose(0, 1))
            o = self._attn_prefill(l, slot, q, pos0, S)
            x = res + F.linear(o, w["self_attn.o_proj.weight"])
            res = x
            h = rms_norm(x, w["post_attention_layernorm.weight"], self.eps)
            x = res + self._moe(l, h)
        return x

    def _forward_chunk_fast(self, slot, x, pos0, pos, l_from, l_to):
        """forward_chunk with vLLM fused kernels (same bf16 rounding order as HF: RMSNorm, residual add+RMSNorm,
        neox RoPE, softmax->top-k->renormalise). For the first chunk (pos0 == 0) FlashAttention reads the chunk's
        own K/V instead of copying them back out of the head-major cache."""
        n = x.shape[0]
        S = pos0 + n
        res = x.clone()
        h = torch.empty_like(x)
        first = True
        for l in range(l_from, l_to):
            w = self.lw[l]
            if first:
                _ops.rms_norm(h, res, w["input_layernorm.weight"], self.eps)
                first = False
            else:
                _ops.fused_add_rms_norm(h, res, w["input_layernorm.weight"], self.eps)
            q = F.linear(h, w["self_attn.q_proj.weight"])
            k = F.linear(h, w["self_attn.k_proj.weight"])
            v = F.linear(h, w["self_attn.v_proj.weight"]).view(n, self.nkv, self.hd)
            qn = torch.empty_like(q)
            kn = torch.empty_like(k)
            _ops.rms_norm(qn.view(-1, self.hd), q.view(-1, self.hd), w["self_attn.q_norm.weight"], self.eps)
            _ops.rms_norm(kn.view(-1, self.hd), k.view(-1, self.hd), w["self_attn.k_norm.weight"], self.eps)
            _ops.rotary_embedding(pos, qn, kn, self.hd, self.cos_sin, True)
            kn = kn.view(n, self.nkv, self.hd)
            self.K[l][slot, :, pos0:S].copy_(kn.transpose(0, 1))
            self.V[l][slot, :, pos0:S].copy_(v.transpose(0, 1))
            qn = qn.view(n, self.nh, self.hd)
            if pos0 == 0 and _fa_varlen is not None:
                cu = torch.tensor([0, n], dtype=torch.int32, device=self.dev)
                o = _fa_varlen(qn, kn, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=n, max_seqlen_k=n,
                               causal=True, softmax_scale=self.scale).reshape(n, self.nh * self.hd)
            else:
                o = self._attn_prefill(l, slot, qn, pos0, S)
            h = F.linear(o, w["self_attn.o_proj.weight"])
            _ops.fused_add_rms_norm(h, res, w["post_attention_layernorm.weight"], self.eps)
            gl = F.linear(h, w["mlp.gate.weight"])
            tw = torch.empty(n, self.topk, dtype=torch.float32, device=self.dev)
            ti = torch.empty(n, self.topk, dtype=torch.int32, device=self.dev)
            tk = torch.empty(n, self.topk, dtype=torch.int32, device=self.dev)
            _ops.topk_softmax(tw, ti, tk, gl, self.norm_topk)
            h = _vllm_fused_experts(h, self.w13[l], self.w2[l], tw, ti)
        return res + h  # residual stream after the last layer (bf16 add, as in HF)

    def _attn_prefill(self, l, slot, q, pos0, S):
        n = q.shape[0]
        if _fa_varlen is not None:
            # FA2 causal with seqlen_q < seqlen_k is bottom-right aligned == chunk attends to the whole prefix.
            Kc = self.K[l][slot, :, :S].transpose(0, 1)          # [S,nkv,hd] view (last dim contiguous)
            Vc = self.V[l][slot, :, :S].transpose(0, 1)
            cq = torch.tensor([0, n], dtype=torch.int32, device=self.dev)
            ck = torch.tensor([0, S], dtype=torch.int32, device=self.dev)
            o = _fa_varlen(q.contiguous(), Kc.contiguous(), Vc.contiguous(), cu_seqlens_q=cq, cu_seqlens_k=ck,
                           max_seqlen_q=n, max_seqlen_k=S, causal=True, softmax_scale=self.scale)
            return o.reshape(n, self.nh * self.hd)
        qh = q.transpose(0, 1).unsqueeze(0)                      # [1,nh,n,hd]
        Kc = self.K[l][slot, :, :S].unsqueeze(0)                 # [1,nkv,S,hd]
        Vc = self.V[l][slot, :, :S].unsqueeze(0)
        if pos0 == 0:
            o = F.scaled_dot_product_attention(qh, Kc, Vc, is_causal=True, scale=self.scale, enable_gqa=True)
        else:  # chunk attends to the full prefix: lower-right aligned causal mask
            mask = torch.ones(n, S, dtype=torch.bool, device=self.dev).tril(diagonal=S - n)
            rep = self.nh // self.nkv
            o = F.scaled_dot_product_attention(qh, Kc.repeat_interleave(rep, 1), Vc.repeat_interleave(rep, 1),
                                               attn_mask=mask, scale=self.scale)
        return o[0].transpose(0, 1).reshape(n, self.nh * self.hd)

    @torch.inference_mode()
    def logits(self, x_last):
        """x_last [B,H] (output of layer 47) -> fp32 logits [B,V]."""
        return F.linear(rms_norm(x_last, self.final_norm, self.eps), self.lm_head).float()

    @torch.inference_mode()
    def prefill(self, slot, ids, chunk=None):
        """Whole-model prefill on this node (requires a==0, b==48). Returns last-token logits [1,V]."""
        assert self.a == 0 and self.b == self.n_layers
        T = ids.shape[0]
        chunk = chunk or T
        x = None
        for c0 in range(0, T, chunk):
            x = self.forward_chunk(slot, self.embed_tokens(ids[c0:c0 + chunk]), c0)
        return self.logits(x[-1:])

    # ------------------------------------------------------------------ decode (graphs)
    def _decode_body(self, slots, ids, pos, bucket):
        """slots: python tuple; ids/pos: [B] long tensors. All layers must be local."""
        B = len(slots)
        x = F.embedding(ids, self.embed)
        rep = self.nh // self.nkv
        ar = torch.arange(bucket, device=self.dev)
        valid = ar.unsqueeze(0) <= pos.unsqueeze(1)             # [B,bucket]
        neg = torch.zeros(B, bucket, device=self.dev, dtype=torch.float32).masked_fill_(~valid, float("-inf"))
        for l in range(self.b - self.a):
            w = self.lw[l]
            res = x
            h = rms_norm(x, w["input_layernorm.weight"], self.eps)
            q, k, v = self._qkv(l, h, pos)                    # q [B,nh,hd]
            outs = []
            for i, s in enumerate(slots):
                p = pos[i:i + 1]
                self.K[l][s].index_copy_(1, p, k[i].unsqueeze(1))
                self.V[l][s].index_copy_(1, p, v[i].unsqueeze(1))
                Kc = self.K[l][s, :, :bucket]                 # [nkv,bucket,hd] view
                Vc = self.V[l][s, :, :bucket]
                qi = q[i].view(self.nkv, rep, self.hd)        # q heads grouped by kv head (HF repeat_interleave)
                sc = torch.matmul(qi, Kc.transpose(1, 2)).float() * self.scale + neg[i]
                pr = torch.softmax(sc, dim=-1).to(torch.bfloat16)
                outs.append(torch.matmul(pr, Vc).reshape(1, self.nh * self.hd))
            o = torch.cat(outs, 0)
            x = res + F.linear(o, w["self_attn.o_proj.weight"])
            res = x
            h = rms_norm(x, w["post_attention_layernorm.weight"], self.eps)
            x = res + self._moe(l, h)
        return self.logits(x)

    def _decode_body_fast(self, slots, ids, pos, bucket, l_from=0, h_in=None):
        """Same math as _decode_body with vLLM fused kernels (RMSNorm / add+RMSNorm / RoPE / top-k softmax keep
        HF's bf16 rounding order) and an M=8-padded lm_head (tensor-core GEMM instead of a slow GEMV).
        Pipelined decode: l_from (local index) > 0 starts at that layer from h_in [B,H] (hidden state entering it);
        without an lm_head the body returns the residual stream after its last layer ([B,H] bf16)."""
        B = len(slots)
        rep = self.nh // self.nkv
        x = F.embedding(ids, self.embed) if h_in is None else h_in
        res = x if h_in is None else x.clone()  # never mutate a graph's static input buffer
        h = torch.empty_like(x)
        valid = torch.arange(bucket, device=self.dev).unsqueeze(0) <= pos.unsqueeze(1)
        neg = torch.zeros(B, bucket, device=self.dev, dtype=torch.float32).masked_fill_(~valid, float("-inf"))
        for l in range(l_from, self.b - self.a):
            w = self.lw[l]
            if l == l_from:
                _ops.rms_norm(h, res, w["input_layernorm.weight"], self.eps)
            else:  # res += h (bf16 add, like HF's residual), h = RMSNorm(res)
                _ops.fused_add_rms_norm(h, res, w["input_layernorm.weight"], self.eps)
            q = F.linear(h, w["self_attn.q_proj.weight"])
            k = F.linear(h, w["self_attn.k_proj.weight"])
            v = F.linear(h, w["self_attn.v_proj.weight"]).view(B, self.nkv, self.hd)
            qn = torch.empty_like(q)
            kn = torch.empty_like(k)
            _ops.rms_norm(qn.view(-1, self.hd), q.view(-1, self.hd), w["self_attn.q_norm.weight"], self.eps)
            _ops.rms_norm(kn.view(-1, self.hd), k.view(-1, self.hd), w["self_attn.k_norm.weight"], self.eps)
            _ops.rotary_embedding(pos, qn, kn, self.hd, self.cos_sin, True)
            qn = qn.view(B, self.nh, self.hd)
            kn = kn.view(B, self.nkv, self.hd)
            outs = []
            for i, s in enumerate(slots):
                p = pos[i:i + 1]
                self.K[l][s].index_copy_(1, p, kn[i].unsqueeze(1))
                self.V[l][s].index_copy_(1, p, v[i].unsqueeze(1))
                Kc = self.K[l][s, :, :bucket]
                Vc = self.V[l][s, :, :bucket]
                qi = qn[i].view(self.nkv, rep, self.hd)
                sc = torch.matmul(qi, Kc.transpose(1, 2)).float() * self.scale + neg[i]
                pr = torch.softmax(sc, dim=-1).to(torch.bfloat16)
                outs.append(torch.matmul(pr, Vc).reshape(1, self.nh * self.hd))
            h = F.linear(torch.cat(outs, 0), w["self_attn.o_proj.weight"])
            _ops.fused_add_rms_norm(h, res, w["post_attention_layernorm.weight"], self.eps)
            gl = F.linear(h, w["mlp.gate.weight"])
            tw = torch.empty(B, self.topk, dtype=torch.float32, device=self.dev)
            ti = torch.empty(B, self.topk, dtype=torch.int32, device=self.dev)
            tk = torch.empty(B, self.topk, dtype=torch.int32, device=self.dev)
            _ops.topk_softmax(tw, ti, tk, gl, self.norm_topk)
            h = _vllm_fused_experts(h, self.w13[l], self.w2[l], tw, ti)
        if not self.has_head:
            return res + h  # hidden state entering the next node's first layer (bf16 add, as in HF)
        _ops.fused_add_rms_norm(h, res, self.final_norm, self.eps)
        xp = torch.zeros(max(8, B), self.H, dtype=torch.bfloat16, device=self.dev)
        xp[:B].copy_(h)
        return F.linear(xp, self.lm_head)[:B].float()

    def bucket_for(self, n):
        """KV length the decode attention scans: next multiple of 1024 (capped at max_len)."""
        return min(((n + 1023) // 1024) * 1024, self.max_len)

    @torch.inference_mode()
    def decode_step(self, slots, ids, pos, use_graph=True, l_from=0, h_in=None):
        """One token for each sequence in `slots`. ids/pos: [B] long tensors (pos = position of the new token).
        Returns fp32 logits [B,V] (or the [B,H] hidden state on a node without lm_head).
        Pipelined decode: l_from > 0 (local layer index) starts from h_in [B,H] instead of the embedding."""
        slots = tuple(slots)
        bucket = self.bucket_for(int(pos.max().item()) + 1)
        assert (l_from > 0) == (h_in is not None), "h_in is required exactly when starting past layer 0"
        if not self.fast:
            assert l_from == 0 and self.has_head, "pipelined decode needs the fast body"
        body = self._decode_body_fast if self.fast else self._decode_body
        if not use_graph:
            return body(slots, ids, pos, bucket, l_from, h_in) if self.fast else body(slots, ids, pos, bucket)
        key = (slots, bucket, l_from)
        g = self.graphs.get(key)
        if g is None:
            g = self._capture(slots, bucket, l_from)
        g["ids"].copy_(ids)
        g["pos"].copy_(pos)
        if h_in is not None:
            g["h"].copy_(h_in)
        g["graph"].replay()
        return g["out"]

    def _capture(self, slots, bucket, l_from=0):
        B = len(slots)
        ids = torch.zeros(B, dtype=torch.long, device=self.dev)
        pos = torch.zeros(B, dtype=torch.long, device=self.dev)
        hs = torch.zeros(B, self.H, dtype=torch.bfloat16, device=self.dev) if l_from > 0 else None
        # warm-up on a side stream (Triton JIT/autotune, cuBLAS handles) — writes go to position 0..; the
        # garbage KV written at pos=0 is overwritten by real data because capture happens before use? No:
        # we must not clobber live KV. Use a position inside the bucket but beyond every live sequence.
        pos.fill_(bucket - 1)
        saveK = [self.K[l][list(slots), :, bucket - 1].clone() for l in range(self.b - self.a)]
        saveV = [self.V[l][list(slots), :, bucket - 1].clone() for l in range(self.b - self.a)]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._body(slots, ids, pos, bucket, l_from, hs)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        if self.graph_pool is None:
            self.graph_pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(graph, pool=self.graph_pool):
            out = self._body(slots, ids, pos, bucket, l_from, hs)
        for l in range(self.b - self.a):  # restore the cache cells touched by warm-up/capture
            self.K[l][list(slots), :, bucket - 1] = saveK[l]
            self.V[l][list(slots), :, bucket - 1] = saveV[l]
        g = {"graph": graph, "ids": ids, "pos": pos, "h": hs, "out": out}
        self.graphs[(slots, bucket, l_from)] = g
        return g

    def _body(self, slots, ids, pos, bucket, l_from, h_in):
        if self.fast:
            return self._decode_body_fast(slots, ids, pos, bucket, l_from, h_in)
        return self._decode_body(slots, ids, pos, bucket)

    def copy_slot(self, dst, src, length):
        """Move a sequence's KV between cache slots (used by the scheduler's slot compaction)."""
        for l in range(self.b - self.a):
            self.K[l][dst, :, :length].copy_(self.K[l][src, :, :length])
            self.V[l][dst, :, :length].copy_(self.V[l][src, :, :length])
