"""Request-level protocol between the prefill node (A, RTX 3090 Ti) and the decode node (B, DGX Spark).

Control plane : one TCP connection, newline-delimited JSON messages (below).
Data plane    : RDMA WRITE_WITH_IMM (libpdx) from A's staging ring into B's pinned arena.

KV layout agreement ("pdx-kv-v1"), validated by B on OPEN:
  dtype bf16, n_kv_heads 4, head_dim 128, hidden 2048, split layer L (A computes layers [0,L)).
  The prompt is processed in chunks of C tokens. Chunk c covers tokens [c*C, min((c+1)*C, T)), n tokens.
  Wire block of chunk c (contiguous, element order):
      h      : [n, 2048]          hidden state entering layer L (output of layer L-1)
      K_0    : [4, n, 128]        layer 0 keys   (head-major, same as the KV cache [kv_head, token, dim])
      V_0    : [4, n, 128]
      ...      K_l, V_l for l = 0..L-1
  bytes(chunk) = n * bytes_per_token,  bytes_per_token = 2 * (2048 + L * 2 * 4 * 128)
  Chunk c lands at arena offset  region_off(slot) + c * C * bytes_per_token.
IMM tag of every RDMA piece of chunk c: (slot << 24) | (gen << 16) | c       (gen = 8-bit region generation)

Pipelined decode ("pp": true in OPEN). A keeps layers [0,L) for decode as well, so their KV never leaves A:
  * prefill wire block of chunk c is only h ([n, 2048], bytes_per_token(0) = 4096 B/token), same offsets/tags.
  * decode step i (feeding token i, position T+i): A runs layers [0,L) for that token and WRITEs the 4096-B
    hidden state to arena offset region_off(slot) + (T+i)*4096 with chunk index n_chunks+i in the tag. B runs
    layers [L,48) + lm_head on it and sends the token back in a "tok" message. A sends "release" only after
    the last decode WRITE completed (or after "done"/"error").

Messages A -> B:
  {"t":"hello", "now_ns":...}                                       clock-offset probe (B answers "hello_ack")
  {"t":"open", "req":id, "T":T, "L":L, "C":C, "max_new":N, "ignore_eos":bool, "layout":{...}, "verify":bool, "pp":bool}
  {"t":"chunk_sum", "req":id, "c":c, "sum":u64}                      only when verify=true
  {"t":"local", "req":id, "ids":[...], "C":C, "max_new":N, "ignore_eos":bool}   whole request on B (baseline)
  {"t":"cancel", "req":id}
  {"t":"release", "req":id}                                         A guarantees no further WRITEs for req
Messages B -> A:
  {"t":"opened", "req":id, "slot":s, "gen":g, "region_off":o}  |  {"t":"busy", "req":id}
  {"t":"tok", "req":id, "i":i, "tok":tok, "ts":ns}
  {"t":"done", "req":id, "n":n, "stats":{...}}
  {"t":"error", "req":id, "reason":str}                              request aborted on B (A must still release)
"""
import json
import socket
import threading

LAYOUT = {"name": "pdx-kv-v1", "dtype": "bf16", "n_kv_heads": 4, "head_dim": 128, "hidden": 2048,
          "order": "h,(K_l,V_l) for l<L", "cache": "[kv_head, token, dim]"}


def bytes_per_token(L, hidden=2048, nkv=4, hd=128):
    return 2 * (hidden + L * 2 * nkv * hd)


def tag(slot, gen, chunk):
    assert 0 <= slot < 256 and 0 <= gen < 256 and 0 <= chunk < 65536
    return (slot << 24) | (gen << 16) | chunk


def chunks(T, C):
    return [(c, c0, min(c0 + C, T)) for c, c0 in enumerate(range(0, T, C))]


class JsonConn:
    """Thread-safe newline-delimited JSON over a TCP socket."""

    def __init__(self, sock):
        self.s = sock
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = sock.makefile("r", buffering=1 << 16)
        self.lock = threading.Lock()

    def send(self, msg):
        data = (json.dumps(msg, separators=(",", ":")) + "\n").encode()
        with self.lock:
            self.s.sendall(data)

    def recv(self):
        line = self.f.readline()
        if not line:
            raise ConnectionError("peer closed")
        return json.loads(line)

    def close(self):
        try:
            self.s.close()
        except OSError:
            pass
