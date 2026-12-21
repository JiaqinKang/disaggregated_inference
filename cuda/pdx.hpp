// pdx.hpp — GPU -> pinned host -> RDMA WRITE -> pinned host -> GPU transport (no GPUDirect).
//
//   StagedSender  (cuda/staging.cu)          ArenaReceiver (cuda/synchronization.cu)
//   GPU buffer                               pinned arena (cudaHostAlloc + ibv_reg_mr, REMOTE_WRITE)
//     | cudaMemcpyAsync D2H (own stream)       ^ RDMA WRITE_WITH_IMM (payload + 32-bit tag)
//     v cudaEventRecord(slot)                  | progress thread: RECV CQE => bytes_landed[tag] += len
//   pinned ring slot  --(event done)--> post   | wait(tag, bytes) => all bytes of tag are in host memory
//     slot is reused only after its WRITE CQE  v h2d(): cudaMemcpyAsync on the *caller's* stream, so any
//                                                kernel later on that stream sees the data.
//
// Ordering / visibility rules implemented here:
//   S1  D2H of a piece starts only after the producer stream reached send() (event + StreamWaitEvent).
//   S2  A WRITE is posted only after cudaEventQuery(slot_event) == cudaSuccess (bytes are in the slot).
//   S3  A slot is reused only after the WRITE's send CQE (RC: remote has ACKed, NIC no longer reads it).
//   R1  Every piece is its own WRITE_WITH_IMM; its RECV CQE implies that piece's bytes are placed in host
//       memory. Completion of a tag = sum(byte_len) reaches the expected size (works across many QPs,
//       no cross-QP ordering assumption).
//   R2  H2D for a region is enqueued only after wait() returned true for its tag; consumers run on the
//       same stream (or wait on an event recorded after the H2D).
#pragma once
#include "endpoint.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace pdx {

struct SenderStats {
  uint64_t pieces = 0, bytes = 0;
  uint64_t d2h_wait_ns = 0;   // time pieces sat in the queue waiting for their D2H event
  uint64_t slot_wait_ns = 0;  // time send() blocked waiting for a free staging slot (backpressure)
};

class StagedSender {
 public:
  struct Config {
    std::string dev = "mlx5_0";
    int gid = 5;
    std::string host = "10.10.10.2";
    int port = 18600;
    int nqps = 1;
    size_t slot_bytes = 4 << 20;
    int nslots = 3;
    int max_outstanding = 64;
    bool unchecked_for_fault_test = false;  // lets tests post an out-of-bounds WRITE (remote access error)
  };
  explicit StagedSender(const Config& c);
  ~StagedSender();
  // Enqueue [gpu, gpu+n) -> remote arena offset `roff`. Every piece carries `imm`. The bytes must be
  // final when stream `after` reaches this call. Returns the ticket of the last piece (>=1).
  uint64_t send(const void* gpu, size_t n, uint64_t roff, uint32_t imm, cudaStream_t after);
  // Same, from a host buffer that is *not* staged by us (memcpy into a slot by the CPU) — used for
  // small metadata only.
  uint64_t send_host(const void* host, size_t n, uint64_t roff, uint32_t imm);
  // Wait until every piece with ticket <= t has its WRITE completed. 0 ok, 1 timeout, -1 error.
  int wait(uint64_t t, int timeout_ms);
  uint64_t remote_size() const { return ep_.remote.size; }
  std::string error() const {
    std::lock_guard<std::mutex> g(mu_);
    return err_;
  }
  SenderStats stats() const {
    std::lock_guard<std::mutex> g(mu_);
    return st_;
  }

 private:
  struct Task {
    uint64_t ticket;
    int slot;
    uint32_t len;
    uint64_t raddr;
    uint32_t imm;
    uint64_t t_enq;
  };
  int acquire_slot();
  void progress();
  void fail(const std::string& e);

  Config cfg_;
  Endpoint ep_;
  PinnedBuffer ring_;
  cudaStream_t d2h_ = nullptr;
  std::vector<cudaEvent_t> ev_;
  cudaEvent_t after_ev_ = nullptr;
  std::vector<bool> slot_free_;
  std::deque<Task> queue_;               // D2H issued, waiting to be posted
  std::unordered_map<uint64_t, int> inflight_;  // ticket -> slot (posted, waiting for CQE)
  std::vector<uint64_t> done_set_;      // completed tickets above done_upto_
  uint64_t next_ticket_ = 1, done_upto_ = 0;
  int rr_ = 0;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<bool> run_{true};
  std::string err_;
  SenderStats st_;
  std::thread th_;
};

struct ReceiverStats {
  uint64_t imms = 0, bytes = 0, connections = 0;
};

class ArenaReceiver {
 public:
  struct Config {
    std::string dev = "rocep1s0f0";
    int gid = 5;
    int port = 18600;
    size_t arena_bytes = 1ULL << 30;
    int recv_per_qp = 512;
  };
  explicit ArenaReceiver(const Config& c);
  ~ArenaReceiver();
  void* arena() const { return arena_.ptr; }
  size_t arena_bytes() const { return arena_.bytes; }
  bool connected() const { return connected_.load(); }
  // 0 ok (>= bytes landed for tag), 1 timeout, -1 transport error
  int wait(uint32_t imm, uint64_t bytes, int timeout_ms);
  uint64_t landed(uint32_t imm);
  void consume(uint32_t imm);  // forget a tag (request finished / cancelled)
  std::string error() const {
    std::lock_guard<std::mutex> g(mu_);
    return err_;
  }
  ReceiverStats stats() const {
    std::lock_guard<std::mutex> g(mu_);
    return st_;
  }

 private:
  void accept_loop();
  void progress(Endpoint* ep);
  Config cfg_;
  ibv_context* ctx_ = nullptr;
  ibv_pd* pd_ = nullptr;
  PinnedBuffer arena_;
  int lfd_ = -1;
  std::atomic<bool> run_{true}, connected_{false};
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::unordered_map<uint32_t, uint64_t> landed_;
  std::string err_;
  ReceiverStats st_;
  std::thread accept_th_;
};

// GPU helpers (cuda/synchronization.cu)
uint64_t checksum_gpu(const void* p, size_t bytes, cudaStream_t s);  // synchronous on s
void fill_pattern_gpu(void* p, size_t bytes, uint64_t seed, cudaStream_t s);
void h2d(const void* host, void* gpu, size_t n, cudaStream_t s);

}  // namespace pdx
