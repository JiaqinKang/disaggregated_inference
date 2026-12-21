"""ctypes binding for build/<arch>/libpdx.so (cuda/staging.cu, cuda/synchronization.cu, cuda/pdx_capi.cu)."""
import ctypes as C
import os
import platform
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cluster import CFG  # noqa: E402  (config/cluster.env)

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_lib = C.CDLL(os.path.join(_ROOT, "build", platform.machine(), "libpdx.so"))

_sig = {
    "pdx_last_error": (C.c_char_p, []),
    "pdx_sender_create": (C.c_void_p, [C.c_char_p, C.c_int, C.c_char_p, C.c_int, C.c_int, C.c_uint64, C.c_int, C.c_int, C.c_int]),
    "pdx_sender_destroy": (None, [C.c_void_p]),
    "pdx_sender_send": (C.c_uint64, [C.c_void_p, C.c_uint64, C.c_uint64, C.c_uint64, C.c_uint32, C.c_uint64]),
    "pdx_sender_send_host": (C.c_uint64, [C.c_void_p, C.c_uint64, C.c_uint64, C.c_uint64, C.c_uint32]),
    "pdx_sender_wait": (C.c_int, [C.c_void_p, C.c_uint64, C.c_int]),
    "pdx_sender_remote_size": (C.c_uint64, [C.c_void_p]),
    "pdx_sender_stats": (None, [C.c_void_p, C.POINTER(C.c_uint64)]),
    "pdx_receiver_create": (C.c_void_p, [C.c_char_p, C.c_int, C.c_int, C.c_uint64, C.c_int]),
    "pdx_receiver_destroy": (None, [C.c_void_p]),
    "pdx_receiver_connected": (C.c_int, [C.c_void_p]),
    "pdx_receiver_arena": (C.c_uint64, [C.c_void_p]),
    "pdx_receiver_arena_bytes": (C.c_uint64, [C.c_void_p]),
    "pdx_receiver_wait": (C.c_int, [C.c_void_p, C.c_uint32, C.c_uint64, C.c_int]),
    "pdx_receiver_landed": (C.c_uint64, [C.c_void_p, C.c_uint32]),
    "pdx_receiver_consume": (None, [C.c_void_p, C.c_uint32]),
    "pdx_receiver_stats": (None, [C.c_void_p, C.POINTER(C.c_uint64)]),
    "pdx_h2d": (C.c_int, [C.c_uint64, C.c_uint64, C.c_uint64, C.c_uint64]),
    "pdx_checksum_gpu": (C.c_uint64, [C.c_uint64, C.c_uint64, C.c_uint64]),
    "pdx_checksum_host": (C.c_uint64, [C.c_uint64, C.c_uint64]),
    "pdx_fill_gpu": (C.c_int, [C.c_uint64, C.c_uint64, C.c_uint64, C.c_uint64]),
}
for _n, (_r, _a) in _sig.items():
    f = getattr(_lib, _n)
    f.restype, f.argtypes = _r, _a


class PdxError(RuntimeError):
    pass


def _err():
    return _lib.pdx_last_error().decode(errors="replace")


class Sender:
    """GPU -> pinned staging ring -> RDMA WRITE_WITH_IMM into the receiver's arena."""

    def __init__(self, host, port=18600, dev=CFG["NODE_A_RDMA_DEV"], gid=int(CFG["RDMA_GID"]), nqps=1, slot_bytes=4 << 20, nslots=3, max_outstanding=64):
        self.h = _lib.pdx_sender_create(dev.encode(), gid, host.encode(), port, nqps, slot_bytes, nslots, max_outstanding, 0)
        if not self.h:
            raise PdxError(f"sender create: {_err()}")

    def send(self, gpu_ptr, nbytes, remote_off, imm, stream_handle):
        t = _lib.pdx_sender_send(self.h, gpu_ptr, nbytes, remote_off, imm, stream_handle)
        if t == 0:
            raise PdxError(f"send: {_err()}")
        return t

    def wait(self, ticket, timeout_ms=30000):
        """0 ok, 1 timeout; raises on transport error."""
        r = _lib.pdx_sender_wait(self.h, ticket, timeout_ms)
        if r < 0:
            raise PdxError(f"sender transport error: {_err()}")
        return r

    @property
    def remote_size(self):
        return _lib.pdx_sender_remote_size(self.h)

    def stats(self):
        a = (C.c_uint64 * 4)()
        _lib.pdx_sender_stats(self.h, a)
        return dict(pieces=a[0], bytes=a[1], d2h_wait_ns=a[2], slot_wait_ns=a[3])

    def close(self):
        if self.h:
            _lib.pdx_sender_destroy(self.h)
            self.h = None


class Receiver:
    """Pinned+registered arena; tracks bytes landed per 32-bit IMM tag."""

    def __init__(self, port=18600, dev=CFG["NODE_B_RDMA_DEV"], gid=int(CFG["RDMA_GID"]), arena_bytes=1 << 30, recv_per_qp=512):
        self.h = _lib.pdx_receiver_create(dev.encode(), gid, port, arena_bytes, recv_per_qp)
        if not self.h:
            raise PdxError(f"receiver create: {_err()}")
        self.arena = _lib.pdx_receiver_arena(self.h)
        self.arena_bytes = _lib.pdx_receiver_arena_bytes(self.h)

    @property
    def connected(self):
        return bool(_lib.pdx_receiver_connected(self.h))

    def wait(self, tag, nbytes, timeout_ms):
        """0 = all bytes landed, 1 = timeout, -1 = transport error (no exception: caller decides)."""
        return _lib.pdx_receiver_wait(self.h, tag, nbytes, timeout_ms)

    def landed(self, tag):
        return _lib.pdx_receiver_landed(self.h, tag)

    def consume(self, tag):
        _lib.pdx_receiver_consume(self.h, tag)

    def stats(self):
        a = (C.c_uint64 * 3)()
        _lib.pdx_receiver_stats(self.h, a)
        return dict(imms=a[0], bytes=a[1], connections=a[2])

    def close(self):
        if self.h:
            _lib.pdx_receiver_destroy(self.h)
            self.h = None


def h2d(host_ptr, gpu_ptr, nbytes, stream_handle):
    if _lib.pdx_h2d(host_ptr, gpu_ptr, nbytes, stream_handle) != 0:
        raise PdxError(f"h2d: {_err()}")


def checksum_gpu(ptr, nbytes, stream_handle):
    return _lib.pdx_checksum_gpu(ptr, nbytes, stream_handle)
