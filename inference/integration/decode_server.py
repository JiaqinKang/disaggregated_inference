"""Decode node (B, DGX Spark): receives BF16 KV + boundary hidden states over RDMA, finishes the prefill for
layers [L, 48), then decodes all 48 layers locally. Also serves whole requests locally ("local" = Spark
single-node baseline using the same runtime and decode path).

Correctness rules enforced here (see protocol.py for the wire format):
  * A chunk is used only after receiver.wait(tag, bytes) == 0  -> every RDMA piece of it is in host memory.
  * H2D is enqueued on the compute stream after that, and every consumer (KV copy, layers L..47) runs on the
    same stream -> data is visible to the GPU before use. Decode for a request starts only after its last chunk
    went through this path (state machine PREFILL -> DECODE).
  * Optional end-to-end check (verify=true): GPU checksum of the H2D'd chunk == checksum computed by A on its
    GPU before staging.
  * Request isolation: one KV-cache slot + one arena region per request; tags carry (slot, gen) so a stale or
    late WRITE of an aborted request can never satisfy a wait of the next user of that region. A region is
    reused only after A sent "release" (no WRITE of that request can still be in flight).
  * Timeouts: a chunk that does not fully land within chunk_timeout_s aborts the request (partial transfer).

usage (on the Spark):
  python inference/integration/decode_server.py --model model --max-seqs 4 [--ctrl-port 18700 --data-port 18600]
"""
import argparse, os, queue, socket, sys, threading, time, traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pdx  # noqa: E402
from cluster import CFG  # noqa: E402  (config/cluster.env)
from protocol import JsonConn, LAYOUT, bytes_per_token, tag, chunks  # noqa: E402
from qwen3moe_rt import Qwen3MoeRT  # noqa: E402

EOS = {151645, 151643}


class Req:
    def __init__(self, m, mode):
        self.id = m["req"]
        self.mode = mode
        self.max_new = m["max_new"]
        self.ignore_eos = m.get("ignore_eos", True)
        self.C = m["C"]
        self.state = "PREFILL"
        self.next_chunk = 0
        self.tokens = []
        self.slot = None
        self.gen = 0
        self.released = mode == "local"
        self.verify = m.get("verify", False)
        self.pp = bool(m.get("pp", False)) and mode == "split"  # pipelined decode: A keeps layers [0,L)
        self.sums = {}
        self.st = {"t_open": time.time_ns(), "chunk_ready": [], "chunk_done": [], "decode_ms": [], "pp_gap_ms": []}
        self.t_emit = None
        if mode == "local":
            self.ids = torch.tensor(m["ids"], dtype=torch.long)
            self.T = len(m["ids"])
            self.L = 0
        else:
            self.T, self.L = m["T"], m["L"]
        self.chunks = chunks(self.T, self.C)
        self.deadline = None


class DecodeServer:
    def __init__(self, a):
        self.a = a
        self.max_len = a.max_len
        self.rt = Qwen3MoeRT(a.model, 0, None, max_seqs=a.max_seqs, max_len=a.max_len)
        self.bpt_max = bytes_per_token(a.max_L)
        self.region = ((self.max_len * self.bpt_max + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
        self.rx = pdx.Receiver(port=a.data_port, dev=a.dev, gid=a.gid, arena_bytes=self.region * a.max_seqs)
        print(f"[B] arena {self.rx.arena_bytes / 2**30:.2f} GiB = {a.max_seqs} regions x {self.region / 2**20:.0f} MiB "
              f"(pinned + ibv_reg_mr), data :{a.data_port}", flush=True)
        self.free = list(range(a.max_seqs))
        self.gens = [0] * a.max_seqs
        self.reqs = {}
        self.q = queue.Queue()
        self.stream = torch.cuda.current_stream()
        self.hbuf = torch.empty(1, self.rt.H, dtype=torch.bfloat16, device="cuda")  # pp decode input (H2D target)
        self._warmup()

    def _warmup(self):
        """Trigger Triton/cuBLAS/FA JIT and capture the batch-1 decode graphs before serving."""
        t = time.time()
        ids = torch.randint(0, 1000, (300,), device="cuda")
        self.rt.prefill(0, ids, chunk=256)
        for slot in range(self.a.max_seqs):
            for b in sorted(set(list(range(1024, self.max_len + 1, 1024)) + [self.max_len])):
                self.rt.decode_step((slot,), ids[:1], torch.tensor([b - 2], device="cuda"))
                if self.a.pp_L:  # graphs for pipelined decode starting at layer pp_L
                    self.rt.decode_step((slot,), ids[:1], torch.tensor([b - 2], device="cuda"),
                                        l_from=self.a.pp_L, h_in=self.hbuf)
        torch.cuda.synchronize()
        print(f"[B] warm-up + graph capture {time.time() - t:.1f}s", flush=True)

    # ------------------------------------------------------------------ control plane
    def serve(self):
        ls = socket.socket()
        ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        ls.bind(("0.0.0.0", self.a.ctrl_port))
        ls.listen(4)
        threading.Thread(target=self._acceptor, args=(ls,), daemon=True).start()
        print(f"[B] ready: ctrl :{self.a.ctrl_port}", flush=True)
        self.loop()

    def _acceptor(self, ls):
        while True:
            s, addr = ls.accept()
            conn = JsonConn(s)
            self.q.put(("conn", conn, conn))
            threading.Thread(target=self._reader, args=(conn,), daemon=True).start()

    def _reader(self, conn):
        try:
            while True:
                m = conn.recv()
                if m["t"] == "hello":  # answered immediately for clock-offset estimation
                    conn.send({"t": "hello_ack", "now_ns": time.time_ns()})
                    continue
                self.q.put(("msg", m, conn))
        except Exception:
            self.q.put(("disc", conn, conn))

    def send(self, m, conn):
        # replies go to the connection that owns the request (several clients may be connected)
        if conn is not None:
            try:
                conn.send(m)
            except OSError:
                pass

    def handle(self, kind, m, conn):
        if kind == "conn":
            return
        if kind == "disc":  # client gone: abort everything it owned (no WRITE of its can still be in flight
            for r in list(self.reqs.values()):  # once its sender is gone too; RDMA QP errors abort anyway)
                if r.conn is conn:
                    r.released = True
                    self.abort(r, "client disconnected", notify=False)
            return
        t = m["t"]
        if t in ("open", "local"):
            if not self.free:
                self.send({"t": "busy", "req": m["req"]}, conn)
                return
            r = Req(m, "split" if t == "open" else "local")
            r.conn = conn
            r.id = (id(conn), m["req"])  # request ids are per client
            if t == "open":
                lay = m.get("layout", {})
                ok = all(lay.get(k) == v for k, v in LAYOUT.items() if k in ("name", "dtype", "n_kv_heads", "head_dim", "hidden"))
                if not ok or not (0 < r.L < self.rt.n_layers) or r.L > self.a.max_L or r.T + r.max_new > self.max_len:
                    self.send({"t": "error", "req": m["req"], "reason": f"layout/size not supported: {lay} L={r.L} T={r.T}"}, conn)
                    return
            elif r.T + r.max_new > self.max_len:
                self.send({"t": "error", "req": m["req"], "reason": "too long"}, conn)
                return
            r.slot = self.free.pop(0)
            self.gens[r.slot] = (self.gens[r.slot] + 1) & 0xFF
            r.gen = self.gens[r.slot]
            r.deadline = time.time() + self.a.first_chunk_timeout_s
            self.reqs[r.id] = r
            if t == "open":
                self.send({"t": "opened", "req": m["req"], "slot": r.slot, "gen": r.gen, "region_off": r.slot * self.region}, conn)
        elif t == "chunk_sum":
            r = self.reqs.get((id(conn), m["req"]))
            if r:
                r.sums[m["c"]] = m["sum"]
        elif t == "cancel":
            r = self.reqs.get((id(conn), m["req"]))
            if r:
                self.abort(r, "cancelled")
        elif t == "release":
            r = self.reqs.get((id(conn), m["req"]))
            if r:
                r.released = True
                self.maybe_free(r)

    def _consume_all(self, r):
        if r.mode == "split":
            n = len(r.chunks) + (r.max_new if r.pp else 0)
            for c in range(n):
                self.rx.consume(tag(r.slot, r.gen, c))

    def abort(self, r, reason, notify=True):
        if r.state in ("ABORTED", "DONE"):
            return
        self._consume_all(r)
        r.state = "ABORTED"
        if notify:
            self.send({"t": "error", "req": r.id[1], "reason": reason}, r.conn)
        self.maybe_free(r)

    def maybe_free(self, r):
        # The slot (KV cache + arena region) is reusable only when B is done with it AND A promised no more WRITEs.
        if r.state in ("DONE", "ABORTED") and r.released:
            self._consume_all(r)
            self.free.append(r.slot)
            self.free.sort()
            del self.reqs[r.id]

    # ------------------------------------------------------------------ data plane / compute
    def try_prefill_chunk(self, r, block_ms=0):
        """Process the next chunk of r if it is available. Returns True if work was done."""
        c, c0, c1 = r.chunks[r.next_chunk]
        n = c1 - c0
        if r.mode == "local":
            x = self.rt.forward_chunk(r.slot, self.rt.embed_tokens(r.ids[c0:c1].cuda()), c0)
        else:
            bpt = bytes_per_token(0 if r.pp else r.L)
            nb = n * bpt
            tg = tag(r.slot, r.gen, c)
            rc = self.rx.wait(tg, nb, block_ms)
            if rc == 1:
                if time.time() > r.deadline:
                    self.abort(r, f"timeout waiting for chunk {c} (landed {self.rx.landed(tg)}/{nb} B)")
                return False
            if rc < 0:
                self.abort(r, "RDMA transport error")
                return False
            if r.verify and c not in r.sums:
                return False  # checksum message not yet received
            r.st["chunk_ready"].append(time.time_ns())
            off = r.slot * self.region + c * r.C * bpt
            buf = torch.empty(nb // 2, dtype=torch.bfloat16, device="cuda")
            pdx.h2d(self.rx.arena + off, buf.data_ptr(), nb, self.stream.cuda_stream)  # after wait() (rule R2)
            if r.verify:
                got = pdx.checksum_gpu(buf.data_ptr(), nb, self.stream.cuda_stream)
                if got != r.sums[c]:
                    self.abort(r, f"checksum mismatch chunk {c}")
                    return True
            H = self.rt.H
            h = buf[: n * H].view(n, H)
            o = n * H
            per = 4 * n * 128
            for l in range(0 if r.pp else r.L):
                self.rt.K[l][r.slot, :, c0:c1].copy_(buf[o:o + per].view(4, n, 128))
                o += per
                self.rt.V[l][r.slot, :, c0:c1].copy_(buf[o:o + per].view(4, n, 128))
                o += per
            x = self.rt.forward_chunk(r.slot, h, c0, l_from=r.L)
            self.rx.consume(tg)
        r.next_chunk += 1
        r.deadline = time.time() + self.a.chunk_timeout_s
        if r.next_chunk == len(r.chunks):
            tok = int(self.rt.logits(x[-1:]).argmax(-1).item())  # .item() syncs: first token is final
            r.st["t_kv_done"] = r.st["t_first"] = time.time_ns()
            r.state = "DECODE"
            self.emit(r, tok)
        else:
            r.st["chunk_done"].append(time.time_ns())
        return True

    def pp_step(self, r, block_ms):
        """Pipelined decode step: wait for A's hidden state of the token being fed, run layers [L,48) + head."""
        i = len(r.tokens) - 1  # index of the token being fed (position T+i)
        HB = bytes_per_token(0)
        tg = tag(r.slot, r.gen, len(r.chunks) + i)
        rc = self.rx.wait(tg, HB, block_ms)
        if rc == 1:
            if time.time() > r.deadline:
                self.abort(r, f"timeout waiting for decode hidden state {i}")
            return False
        if rc < 0:
            self.abort(r, "RDMA transport error")
            return False
        t = time.perf_counter()
        r.st["pp_gap_ms"].append((time.time_ns() - r.t_emit) / 1e6)  # A's layers [0,L) + both network hops
        pdx.h2d(self.rx.arena + r.slot * self.region + (r.T + i) * HB, self.hbuf.data_ptr(), HB,
                self.stream.cuda_stream)  # after wait() (rule R2)
        self.rx.consume(tg)
        ids = torch.tensor([r.tokens[-1]], device="cuda")
        pos = torch.tensor([r.T + i], device="cuda")
        logits = self.rt.decode_step((r.slot,), ids, pos, use_graph=not self.a.eager, l_from=r.L, h_in=self.hbuf)
        tok = int(logits.argmax(-1).item())
        r.st["decode_ms"].append((time.perf_counter() - t) * 1e3)
        r.deadline = time.time() + self.a.chunk_timeout_s
        self.emit(r, tok)
        return True

    def emit(self, r, tok):
        r.tokens.append(tok)
        r.t_emit = time.time_ns()
        self.send({"t": "tok", "req": r.id[1], "i": len(r.tokens) - 1, "tok": tok, "ts": time.time_ns()}, r.conn)
        if len(r.tokens) >= r.max_new or (not r.ignore_eos and tok in EOS):
            r.state = "DONE"
            st = r.st
            st["n"] = len(r.tokens)
            st["decode_ms_mean"] = sum(st["decode_ms"]) / max(1, len(st["decode_ms"]))
            st.pop("decode_ms")
            gaps = st.pop("pp_gap_ms")
            if gaps:
                st["pp_gap_ms_mean"] = sum(gaps) / len(gaps)
            self.send({"t": "done", "req": r.id[1], "n": len(r.tokens), "stats": st}, r.conn)
            self.maybe_free(r)

    def decode_step(self, rs):
        t = time.perf_counter()
        slots = [r.slot for r in rs]
        ids = torch.tensor([r.tokens[-1] for r in rs], device="cuda")
        pos = torch.tensor([r.T + len(r.tokens) - 1 for r in rs], device="cuda")
        logits = self.rt.decode_step(slots, ids, pos, use_graph=not self.a.eager)
        toks = logits.argmax(-1).tolist()
        dt = (time.perf_counter() - t) * 1e3
        for r, tk in zip(rs, toks):
            r.st["decode_ms"].append(dt)
            self.emit(r, tk)

    def loop(self):
        while True:
            try:
                busy = False
                while True:  # drain control messages
                    try:
                        kind, m, conn = self.q.get_nowait()
                    except queue.Empty:
                        break
                    self.handle(kind, m, conn)
                pre = [r for r in self.reqs.values() if r.state == "PREFILL"]
                dec = sorted([r for r in self.reqs.values() if r.state == "DECODE" and not r.pp], key=lambda r: r.slot)
                ppd = [r for r in self.reqs.values() if r.state == "DECODE" and r.pp]
                for r in pre:  # at most one chunk per iteration, then a decode step (chunked-prefill interleave)
                    if self.try_prefill_chunk(r, block_ms=0 if dec else 1):
                        busy = True
                        break
                if dec:
                    self.decode_step(dec)
                    busy = True
                for r in ppd:  # block briefly on A's hidden state only when there is nothing else to do
                    if self.pp_step(r, block_ms=0 if (busy or pre or len(ppd) > 1) else 2):
                        busy = True
                if not busy and not pre and not ppd:
                    try:
                        kind, m, conn = self.q.get(timeout=0.005)
                        self.handle(kind, m, conn)
                    except queue.Empty:
                        pass
            except Exception:
                traceback.print_exc()
                for r in list(self.reqs.values()):
                    self.abort(r, "server exception")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model")
    ap.add_argument("--max-seqs", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=8448)
    ap.add_argument("--max-L", type=int, default=24)
    ap.add_argument("--ctrl-port", type=int, default=18700)
    ap.add_argument("--data-port", type=int, default=18600)
    ap.add_argument("--dev", default=CFG["NODE_B_RDMA_DEV"])
    ap.add_argument("--gid", type=int, default=5)
    ap.add_argument("--first-chunk-timeout-s", type=float, default=15.0)
    ap.add_argument("--chunk-timeout-s", type=float, default=10.0)
    ap.add_argument("--eager", action="store_true", help="disable CUDA graphs for decode")
    ap.add_argument("--pp-L", type=int, default=0, help="pre-capture pipelined-decode graphs starting at this layer")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    DecodeServer(a).serve()


if __name__ == "__main__":
    main()
