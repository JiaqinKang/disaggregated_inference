// pdx_capi.cu — flat C API over StagedSender / ArenaReceiver for Python (ctypes).
// All pointers/streams are passed as uint64 so torch tensors (data_ptr) and torch streams
// (cuda_stream) can be handed over directly. Functions never throw across the C boundary.
#include "pdx.hpp"

using namespace pdx;

namespace {
thread_local std::string g_err;
template <class F>
auto guard(F f, decltype(f()) bad) -> decltype(f()) {
  try {
    return f();
  } catch (const std::exception& e) {
    g_err = e.what();
    return bad;
  }
}
}  // namespace

extern "C" {

const char* pdx_last_error() { return g_err.c_str(); }

// ------------------------------------------------------------------ sender
void* pdx_sender_create(const char* dev, int gid, const char* host, int port, int nqps, uint64_t slot_bytes,
                        int nslots, int max_outstanding, int unchecked) {
  return guard([&]() -> void* {
    StagedSender::Config c;
    c.dev = dev;
    c.gid = gid;
    c.host = host;
    c.port = port;
    c.nqps = nqps;
    c.slot_bytes = slot_bytes;
    c.nslots = nslots;
    c.max_outstanding = max_outstanding;
    c.unchecked_for_fault_test = unchecked != 0;
    return new StagedSender(c);
  }, nullptr);
}
void pdx_sender_destroy(void* h) { delete static_cast<StagedSender*>(h); }
uint64_t pdx_sender_send(void* h, uint64_t gpu, uint64_t n, uint64_t roff, uint32_t imm, uint64_t stream) {
  return guard([&]() -> uint64_t {
    return static_cast<StagedSender*>(h)->send(reinterpret_cast<const void*>(gpu), n, roff, imm,
                                               reinterpret_cast<cudaStream_t>(stream));
  }, uint64_t(0));
}
uint64_t pdx_sender_send_host(void* h, uint64_t host, uint64_t n, uint64_t roff, uint32_t imm) {
  return guard([&]() -> uint64_t {
    return static_cast<StagedSender*>(h)->send_host(reinterpret_cast<const void*>(host), n, roff, imm);
  }, uint64_t(0));
}
int pdx_sender_wait(void* h, uint64_t ticket, int timeout_ms) {
  auto* s = static_cast<StagedSender*>(h);
  int r = s->wait(ticket, timeout_ms);
  if (r < 0) g_err = s->error();
  return r;
}
uint64_t pdx_sender_remote_size(void* h) { return static_cast<StagedSender*>(h)->remote_size(); }
// out[0..3] = pieces, bytes, d2h_wait_ns, slot_wait_ns
void pdx_sender_stats(void* h, uint64_t* out) {
  auto st = static_cast<StagedSender*>(h)->stats();
  out[0] = st.pieces;
  out[1] = st.bytes;
  out[2] = st.d2h_wait_ns;
  out[3] = st.slot_wait_ns;
}

// ------------------------------------------------------------------ receiver
void* pdx_receiver_create(const char* dev, int gid, int port, uint64_t arena_bytes, int recv_per_qp) {
  return guard([&]() -> void* {
    ArenaReceiver::Config c;
    c.dev = dev;
    c.gid = gid;
    c.port = port;
    c.arena_bytes = arena_bytes;
    c.recv_per_qp = recv_per_qp;
    return new ArenaReceiver(c);
  }, nullptr);
}
void pdx_receiver_destroy(void* h) { delete static_cast<ArenaReceiver*>(h); }
int pdx_receiver_connected(void* h) { return static_cast<ArenaReceiver*>(h)->connected() ? 1 : 0; }
uint64_t pdx_receiver_arena(void* h) { return reinterpret_cast<uint64_t>(static_cast<ArenaReceiver*>(h)->arena()); }
uint64_t pdx_receiver_arena_bytes(void* h) { return static_cast<ArenaReceiver*>(h)->arena_bytes(); }
int pdx_receiver_wait(void* h, uint32_t imm, uint64_t bytes, int timeout_ms) {
  auto* r = static_cast<ArenaReceiver*>(h);
  int rc = r->wait(imm, bytes, timeout_ms);
  if (rc < 0) g_err = r->error();
  return rc;
}
uint64_t pdx_receiver_landed(void* h, uint32_t imm) { return static_cast<ArenaReceiver*>(h)->landed(imm); }
void pdx_receiver_consume(void* h, uint32_t imm) { static_cast<ArenaReceiver*>(h)->consume(imm); }
// out[0..2] = imms, bytes, connections
void pdx_receiver_stats(void* h, uint64_t* out) {
  auto st = static_cast<ArenaReceiver*>(h)->stats();
  out[0] = st.imms;
  out[1] = st.bytes;
  out[2] = st.connections;
}

// ------------------------------------------------------------------ GPU helpers
int pdx_h2d(uint64_t host, uint64_t gpu, uint64_t n, uint64_t stream) {
  return guard([&]() -> int {
    h2d(reinterpret_cast<const void*>(host), reinterpret_cast<void*>(gpu), n, reinterpret_cast<cudaStream_t>(stream));
    return 0;
  }, -1);
}
uint64_t pdx_checksum_gpu(uint64_t p, uint64_t n, uint64_t stream) {
  return guard([&]() -> uint64_t {
    return checksum_gpu(reinterpret_cast<const void*>(p), n, reinterpret_cast<cudaStream_t>(stream));
  }, uint64_t(0));
}
uint64_t pdx_checksum_host(uint64_t p, uint64_t n) { return checksum_host(reinterpret_cast<const void*>(p), n); }
int pdx_fill_gpu(uint64_t p, uint64_t n, uint64_t seed, uint64_t stream) {
  return guard([&]() -> int {
    fill_pattern_gpu(reinterpret_cast<void*>(p), n, seed, reinterpret_cast<cudaStream_t>(stream));
    return 0;
  }, -1);
}

}  // extern "C"
