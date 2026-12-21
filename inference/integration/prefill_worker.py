"""Prefill node (A, RTX 3090 Ti) + request client.

For a request with prompt ids (T tokens), split layer L and chunk C:
  1. "open" -> decode node allocates a KV slot + arena region (or "busy" -> retry: backpressure).
  2. for each chunk: embed -> layers [0,L) on the 3090 Ti -> pack [h | K_0 V_0 ... K_{L-1} V_{L-1}] on GPU ->
     StagedSender.send() (D2H into the pinned ring after the pack kernel, RDMA WRITE_WITH_IMM as each slot is
     ready). The GPU continues with the next chunk while the previous one is on the wire.
  3. wait for every WRITE of the request to complete, then "release" (no further WRITE for this request).
  4. tokens stream back over the control connection.

`mode="local"` sends only the token ids and lets the Spark do everything (single-node baseline, same runtime).
`mode="pp"` (pipelined decode, needs pp_decode=True): prefill as above but only h goes on the wire; layers [0,L)
stay on the 3090 Ti for decode too. For every token B returns, A runs layers [0,L) for it and WRITEs the 4 KB
hidden state; B runs [L,48) + lm_head. One pp request at a time on A (one KV slot).

Library use:
    cli = PrefillClient(model_dir, L=18, C=1024)
    out = cli.generate(ids, max_new=128)          # dict with tokens, ttft_ms, tpot_ms, ...
"""
import argparse, itertools, json, os, queue, socket, sys, threading, time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pdx  # noqa: E402
from cluster import CFG  # noqa: E402  (config/cluster.env)
from protocol import JsonConn, LAYOUT, bytes_per_token, tag, chunks  # noqa: E402

_ids = itertools.count(1)
EOS = {151645, 151643}


class RequestFailed(RuntimeError):
    pass


class PrefillClient:
    def __init__(self, model_dir, L=18, C=1024, host=CFG["NODE_B_IP"], ctrl_port=18700, data_port=18600,
                 slot_bytes=4 << 20, nslots=3, nqps=1, load_model=True, max_len=8448, pp_decode=False):
        self.L, self.C, self.host = L, C, host
        self.pp_decode = pp_decode and load_model
        self.rt = None
        if load_model:
            from qwen3moe_rt import Qwen3MoeRT
            self.rt = Qwen3MoeRT(model_dir, 0, L, max_seqs=1, max_len=max_len)
            self._warmup()
        # RDMA sender only for a prefill-capable client (the arena accepts one sender connection at a time)
        self.sender = pdx.Sender(host, data_port, nqps=nqps, slot_bytes=slot_bytes, nslots=nslots) if load_model else None
        s = socket.create_connection((host, ctrl_port))
        self.conn = JsonConn(s)
        self.offset_ns = self._clock_offset()
        self.boxes = {}
        self.boxes_lock = threading.Lock()
        self.hello_q = queue.Queue()
        self.gpu_lock = threading.Lock()
        threading.Thread(target=self._reader, daemon=True).start()

    def _warmup(self):
        ids = torch.randint(0, 1000, (2 * self.C,), device="cuda")
        for c0 in (0, self.C):
            self.rt.forward_chunk(0, self.rt.embed_tokens(ids[c0:c0 + self.C]), c0)
        if self.pp_decode:  # capture the layers-[0,L) decode graphs for every KV bucket
            for b in sorted(set(list(range(1024, self.rt.max_len + 1, 1024)) + [self.rt.max_len])):
                self.rt.decode_step((0,), ids[:1], torch.tensor([b - 2], device="cuda"))
        torch.cuda.synchronize()

    def _clock_offset(self):
        """offset = B_clock - A_clock (ns), from the probe with the smallest RTT (NTP-style)."""
        best = None
        for _ in range(20):
            t0 = time.time_ns()
            self.conn.send({"t": "hello", "now_ns": t0})
            m = self.conn.recv()
            t1 = time.time_ns()
            assert m["t"] == "hello_ack"
            rtt = t1 - t0
            off = m["now_ns"] - (t0 + t1) // 2
            if best is None or rtt < best[0]:
                best = (rtt, off)
        self.clock_rtt_ns = best[0]
        return best[1]

    def _reader(self):
        try:
            while True:
                m = self.conn.recv()
                m["_rx"] = time.time_ns()
                with self.boxes_lock:
                    box = self.boxes.get(m.get("req"))
                if box is not None:
                    box.put(m)
        except Exception as e:
            with self.boxes_lock:
                for box in self.boxes.values():
                    box.put({"t": "error", "reason": f"control connection lost: {e}", "_rx": time.time_ns()})

    # ------------------------------------------------------------------ public API
    def generate(self, ids, max_new=128, ignore_eos=True, mode="split", verify=False, timeout_s=120,
                 cancel_event=None, cancel_after_chunks=None, stall_after_chunks=None):
        """cancel_after_chunks / stall_after_chunks are test hooks: send "cancel" (or silently stop sending, to
        exercise the decode node's partial-transfer timeout) after that many chunks."""
        assert mode != "pp" or self.pp_decode, "construct PrefillClient(pp_decode=True) for mode='pp'"
        rid = next(_ids)
        box = queue.Queue()
        with self.boxes_lock:
            self.boxes[rid] = box
        if mode == "pp":
            self.gpu_lock.acquire()  # A's single KV slot is held for the whole request
        try:
            return self._generate(rid, box, list(ids), max_new, ignore_eos, mode, verify, timeout_s, cancel_event,
                                  cancel_after_chunks, stall_after_chunks)
        finally:
            if mode == "pp":
                self.gpu_lock.release()
            with self.boxes_lock:
                self.boxes.pop(rid, None)

    def _generate(self, rid, box, ids, max_new, ignore_eos, mode, verify, timeout_s, cancel_event, cancel_after_chunks,
                  stall_after_chunks):
        T = len(ids)
        res = {"req": rid, "mode": mode, "T": T, "L": self.L if mode == "split" else 0, "C": self.C}
        t_submit = time.time_ns()
        deadline = time.time() + timeout_s
        pre = {}
        if mode == "local":
            self.conn.send({"t": "local", "req": rid, "ids": ids, "C": self.C, "max_new": max_new, "ignore_eos": ignore_eos})
        elif mode == "pp":  # gpu_lock already held by generate()
            pre = self._prefill_split(rid, box, ids, max_new, ignore_eos, verify, deadline, cancel_after_chunks,
                                      stall_after_chunks, pp=True)
        else:
            with self.gpu_lock:  # the 3090 Ti runs one prefill at a time; B decodes concurrently
                pre = self._prefill_split(rid, box, ids, max_new, ignore_eos, verify, deadline, cancel_after_chunks,
                                          stall_after_chunks)
        res.update({k: v for k, v in pre.items() if not k.startswith("_")})
        toks, tts = [], []
        pp_ticket = [0]
        a_step_ms = []

        def pp_release():
            if mode == "pp" and not pre.get("_released") and "_slot" in pre:
                if pp_ticket[0]:
                    self.sender.wait(pp_ticket[0], 30000)  # no decode WRITE of this request can still be in flight
                self.conn.send({"t": "release", "req": rid})
                pre["_released"] = True
        while True:
            if cancel_event is not None and cancel_event.is_set() and not res.get("cancel_sent"):
                self.conn.send({"t": "cancel", "req": rid})
                res["cancel_sent"] = True
            try:
                m = box.get(timeout=0.05)
            except queue.Empty:
                if time.time() > deadline:
                    self.conn.send({"t": "cancel", "req": rid})
                    raise RequestFailed(f"req {rid}: client timeout after {timeout_s}s")
                continue
            if m["t"] == "tok":
                toks.append(m["tok"])
                tts.append(m["_rx"])
                i = m["i"]
                if mode == "pp" and i < max_new - 1 and (ignore_eos or m["tok"] not in EOS):
                    t0 = time.perf_counter()
                    self._pp_step(pre, pp_ticket, m["tok"], i)
                    a_step_ms.append((time.perf_counter() - t0) * 1e3)
            elif m["t"] == "done":
                res["b_stats"] = self._to_a_clock(m["stats"])
                pp_release()
                break
            elif m["t"] == "error":
                res.update({"error": m["reason"], "tokens": toks})
                if mode == "split" and not pre.get("_released"):
                    self.conn.send({"t": "release", "req": rid})
                pp_release()
                if "cancel" in m["reason"]:
                    return res
                raise RequestFailed(f"req {rid}: {m['reason']}")
        t_done = time.time_ns()
        res["tokens"] = toks
        res["ttft_ms"] = (tts[0] - t_submit) / 1e6
        res["tpot_ms"] = (tts[-1] - tts[0]) / 1e6 / max(1, len(tts) - 1)
        res["total_ms"] = (t_done - t_submit) / 1e6
        res["decode_tok_s"] = 1e3 / res["tpot_ms"] if len(tts) > 1 else 0.0
        res["prefill_tok_s"] = T / (res["ttft_ms"] / 1e3)
        res["t_submit"] = t_submit
        if a_step_ms:
            res["a_pp_step_ms_mean"] = sum(a_step_ms) / len(a_step_ms)
        if "b_stats" in res and "t_first" in res["b_stats"]:
            res["b_first_token_ms"] = (res["b_stats"]["t_first"] - t_submit) / 1e6
        return res

    def _pp_step(self, pre, ticket, tok, i):
        """Layers [0,L) for token i (position T+i) on the 3090 Ti, then WRITE its hidden state to B."""
        if ticket[0]:  # the previous D2H must be done before the graph overwrites its output buffer (rule S3)
            if self.sender.wait(ticket[0], 30000) != 0:
                raise RequestFailed("RDMA completion timeout (pp decode)")
        T = pre["_T"]
        h = self.rt.decode_step((0,), torch.tensor([tok], device="cuda"), torch.tensor([T + i], device="cuda"))
        hb = bytes_per_token(0)
        assert h.numel() * 2 == hb
        ticket[0] = self.sender.send(h.data_ptr(), hb, pre["_base"] + (T + i) * hb,
                                     tag(pre["_slot"], pre["_gen"], pre["_nch"] + i),
                                     torch.cuda.current_stream().cuda_stream)

    def _to_a_clock(self, st):
        out = {}
        for k, v in st.items():
            if k.startswith("t_") and isinstance(v, int):
                out[k] = v - self.offset_ns
            elif k.startswith("chunk_") and isinstance(v, list):
                out[k] = [x - self.offset_ns for x in v]
            else:
                out[k] = v
        return out

    def _prefill_split(self, rid, box, ids, max_new, ignore_eos, verify, deadline, cancel_after_chunks,
                       stall_after_chunks=None, pp=False):
        T, L, C = len(ids), self.L, self.C
        bpt = bytes_per_token(0 if pp else L)
        st = {}
        # ---- open (with backpressure retry)
        while True:
            self.conn.send({"t": "open", "req": rid, "T": T, "L": L, "C": C, "max_new": max_new,
                            "ignore_eos": ignore_eos, "layout": LAYOUT, "verify": verify, "pp": pp})
            m = box.get(timeout=max(0.1, deadline - time.time()))
            if m["t"] == "opened":
                break
            if m["t"] == "busy":
                st["busy_retries"] = st.get("busy_retries", 0) + 1
                time.sleep(0.02)
                if time.time() > deadline:
                    raise RequestFailed(f"req {rid}: decode node busy until deadline")
                continue
            raise RequestFailed(f"req {rid}: open failed: {m}")
        slot, gen, base = m["slot"], m["gen"], m["region_off"]
        st["t_opened"] = time.time_ns()
        stream = torch.cuda.current_stream()
        dev_ids = torch.tensor(ids, device="cuda")
        packs, last_ticket = [], 0
        ev0 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        t_ev0 = time.time_ns()
        chunk_evs, sends = [], []
        aborted = None
        for c, c0, c1 in chunks(T, C):
            # B may have aborted (timeout/cancel/checksum): stop producing immediately
            try:
                m = box.get_nowait()
                if m["t"] == "error":
                    aborted = m
                    box.put(m)  # leave it for the caller loop
                    break
                box.put(m)
            except queue.Empty:
                pass
            if cancel_after_chunks is not None and c == cancel_after_chunks:
                self.conn.send({"t": "cancel", "req": rid})
                st["cancel_sent"] = True
                break
            if stall_after_chunks is not None and c == stall_after_chunks:
                st["stalled"] = True  # test hook: A goes silent; B must time out the partial transfer
                break
            n = c1 - c0
            x = self.rt.forward_chunk(0, self.rt.embed_tokens(dev_ids[c0:c1]), c0)
            parts = [x.reshape(-1)]
            for l in range(0 if pp else L):
                parts.append(self.rt.K[l][0, :, c0:c1].reshape(-1))
                parts.append(self.rt.V[l][0, :, c0:c1].reshape(-1))
            pack = torch.cat(parts) if len(parts) > 1 else parts[0].contiguous()
            assert pack.numel() * 2 == n * bpt
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            chunk_evs.append(e)
            if verify:
                self.conn.send({"t": "chunk_sum", "req": rid, "c": c,
                                "sum": pdx.checksum_gpu(pack.data_ptr(), n * bpt, stream.cuda_stream)})
            sends.append(time.time_ns())  # enqueue time of this chunk's transfer (send() may block on free slots)
            last_ticket = self.sender.send(pack.data_ptr(), n * bpt, base + c * C * bpt, tag(slot, gen, c),
                                           stream.cuda_stream)
            packs.append(pack)  # keep alive until its D2H + WRITE completed
        st["t_enqueued"] = time.time_ns()
        if last_ticket:
            if self.sender.wait(last_ticket, 30000) != 0:
                raise RequestFailed(f"req {rid}: RDMA completion timeout")
        st["t_xfer_done"] = time.time_ns()
        torch.cuda.synchronize()
        packs.clear()
        if pp:  # decode WRITEs follow: release after the last of them
            st.update({"_slot": slot, "_gen": gen, "_base": base, "_T": T, "_nch": len(chunks(T, C))})
        elif not st.get("stalled"):
            self.conn.send({"t": "release", "req": rid})
            st["_released"] = True
        # GPU timeline (CUDA events anchored at t_ev0)
        comp = [t_ev0 + int(ev0.elapsed_time(e) * 1e6) for e in chunk_evs]
        if comp:
            st["a_prefill_compute_ms"] = (comp[-1] - t_ev0) / 1e6
            st["kv_bytes"] = T * bpt if not aborted and not st.get("cancel_sent") else None
            st["kv_tail_ms"] = (st["t_xfer_done"] - comp[-1]) / 1e6  # exposed transfer after last chunk computed
            st["kv_window_ms"] = (st["t_xfer_done"] - (sends[0] if sends else comp[0])) / 1e6
            st["a_chunk_compute_done_ms"] = [(t - st["t_opened"]) / 1e6 for t in comp]
        st["chunks_sent"] = len(sends)
        return st

    def close(self):
        self.conn.close()
        if self.sender:
            self.sender.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "../../weights/Qwen3-30B-A3B-Instruct-2507"))
    ap.add_argument("--prompts", default=os.path.join(os.path.dirname(__file__), "../../results/prompts/prompts.json"))
    ap.add_argument("--prompt", default="p1k")
    ap.add_argument("--L", type=int, default=18)
    ap.add_argument("--C", type=int, default=1024)
    ap.add_argument("--mode", default="split")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cli = PrefillClient(a.model, L=a.L, C=a.C, load_model=a.mode in ("split", "pp"), pp_decode=a.mode == "pp")
    P = json.load(open(a.prompts))
    r = cli.generate(P[a.prompt], max_new=a.max_new, mode=a.mode, verify=a.verify)
    print(json.dumps({k: v for k, v in r.items() if k not in ("tokens", "b_stats")}, indent=1))
    print("tokens[:16]", r["tokens"][:16])


if __name__ == "__main__":
    main()
