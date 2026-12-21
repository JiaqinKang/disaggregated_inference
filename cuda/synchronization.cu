// synchronization.cu — receiver-side completion tracking and GPU-visibility helpers.
//
// ArenaReceiver: a pinned, NIC-registered arena that the remote StagedSender writes into. A progress
// thread reaps RECV completions of WRITE_WITH_IMM; for each completion the bytes of that WRITE are already
// placed in host memory (RC responder semantics), so it adds wc.byte_len to landed[imm] and re-posts the
// RECV. wait(tag, bytes) returns once landed[tag] >= bytes (rule R1 in pdx.hpp).
//
// GPU visibility (R2): host-pinned memory written by the NIC is coherent with the CPU; we only issue the
// cudaMemcpyAsync H2D *after* wait() succeeded, and an acquire fence orders the CQE observation before the
// copy is enqueued. Kernels on the same stream after the copy therefore read the received bytes. The
// gpu checksum below is how the tests prove it (and the deliberately-unsynchronised negative test shows
// what happens without it).
#include "pdx.hpp"

namespace pdx {

// ------------------------------------------------------------------------------------------------ GPU
__device__ __forceinline__ uint64_t d_mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

__global__ void k_checksum(const uint64_t* __restrict__ w, size_t n, unsigned long long* out) {
  uint64_t s = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    s += d_mix64(w[i] ^ (i * 0x9e3779b97f4a7c15ULL));
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(out, (unsigned long long)s);
}

__global__ void k_fill(uint64_t* w, size_t n, uint64_t seed) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    w[i] = d_mix64(i ^ seed);
}

uint64_t checksum_gpu(const void* p, size_t bytes, cudaStream_t s) {
  PDX_CHECK(bytes % 8 == 0, "checksum_gpu needs a multiple of 8 bytes");
  unsigned long long* d = nullptr;
  PDX_CUDA(cudaMallocAsync(&d, sizeof(*d), s));
  PDX_CUDA(cudaMemsetAsync(d, 0, sizeof(*d), s));
  k_checksum<<<1024, 256, 0, s>>>(static_cast<const uint64_t*>(p), bytes / 8, d);
  unsigned long long h = 0;
  PDX_CUDA(cudaMemcpyAsync(&h, d, sizeof(h), cudaMemcpyDeviceToHost, s));
  PDX_CUDA(cudaFreeAsync(d, s));
  PDX_CUDA(cudaStreamSynchronize(s));
  return h;
}

void fill_pattern_gpu(void* p, size_t bytes, uint64_t seed, cudaStream_t s) {
  k_fill<<<1024, 256, 0, s>>>(static_cast<uint64_t*>(p), bytes / 8, seed);
  PDX_CUDA(cudaGetLastError());
}

void h2d(const void* host, void* gpu, size_t n, cudaStream_t s) {
  std::atomic_thread_fence(std::memory_order_acquire);  // CQE observed before the copy is issued
  PDX_CUDA(cudaMemcpyAsync(gpu, host, n, cudaMemcpyHostToDevice, s));
}

// ------------------------------------------------------------------------------------------------ RDMA
ArenaReceiver::ArenaReceiver(const Config& c) : cfg_(c) {
  ctx_ = open_device(c.dev);
  pd_ = ibv_alloc_pd(ctx_);
  PDX_CHECK(pd_, "ibv_alloc_pd");
  arena_.alloc(pd_, c.arena_bytes);  // registered once, reused by every connection
  lfd_ = tcp_listen(c.port);
  accept_th_ = std::thread([this] { accept_loop(); });
}

ArenaReceiver::~ArenaReceiver() {
  run_ = false;
  if (lfd_ >= 0) {
    ::shutdown(lfd_, SHUT_RDWR);
    ::close(lfd_);
  }
  cv_.notify_all();
  if (accept_th_.joinable()) accept_th_.join();
  arena_.free();
  if (pd_) ibv_dealloc_pd(pd_);
  if (ctx_) ibv_close_device(ctx_);
}

// One sender connection at a time. A new connection (e.g. the sender recreated its QPs after an error)
// replaces the previous one; tags already completed stay valid.
void ArenaReceiver::accept_loop() {
  while (run_) {
    Endpoint ep;
    try {
      ep.accept(lfd_, cfg_.dev, cfg_.gid, [&] {
        return MrWire{reinterpret_cast<uint64_t>(arena_.ptr), arena_.bytes, arena_.mr->rkey, 0};
      }, cfg_.recv_per_qp, ctx_, pd_);
    } catch (const std::exception& e) {
      if (!run_) return;
      std::lock_guard<std::mutex> g(mu_);
      err_ = std::string("accept: ") + e.what();
      continue;
    }
    {
      std::lock_guard<std::mutex> g(mu_);
      err_.clear();
      st_.connections++;
    }
    connected_ = true;
    std::fprintf(stderr, "[pdx-rx] connection %llu up (%zu QPs)\n", (unsigned long long)st_.connections, ep.qps.size());
    progress(&ep);  // returns when the peer disconnects or the QP errors
    connected_ = false;
    std::fprintf(stderr, "[pdx-rx] connection dropped%s%s\n", err_.empty() ? "" : ": ", err_.c_str());
    ep.close();
    cv_.notify_all();
  }
}

void ArenaReceiver::progress(Endpoint* ep) {
  ibv_wc wc[64];
  std::unordered_map<uint32_t, ibv_qp*> byqpn;
  for (auto* q : ep->qps) byqpn[q->qp_num] = q;
  uint64_t idle_since = now_ns();
  while (run_) {
    int got = ibv_poll_cq(ep->rcq, 64, wc);
    if (got < 0) {
      std::lock_guard<std::mutex> g(mu_);
      err_ = "ibv_poll_cq failed";
      return;
    }
    if (got > 0) {
      std::atomic_thread_fence(std::memory_order_acquire);
      std::lock_guard<std::mutex> g(mu_);
      for (int i = 0; i < got; ++i) {
        if (wc[i].status != IBV_WC_SUCCESS) {
          err_ = std::string("RECV CQE error: ") + wc_status_str(wc[i].status);
          cv_.notify_all();
          return;
        }
        if (wc[i].opcode != IBV_WC_RECV_RDMA_WITH_IMM) continue;
        uint32_t imm = ntohl(wc[i].imm_data);
        landed_[imm] += wc[i].byte_len;
        st_.imms++;
        st_.bytes += wc[i].byte_len;
        post_recv0(byqpn[wc[i].qp_num], 0);
      }
      cv_.notify_all();
      idle_since = now_ns();
      continue;
    }
    // Detect a closed control socket without blocking (peer gone -> drop this connection).
    if (now_ns() - idle_since > 2000000ULL) {
      char b;
      ssize_t r = ::recv(ep->tcp, &b, 1, MSG_DONTWAIT | MSG_PEEK);
      if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) return;
      idle_since = now_ns();
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    } else {
      std::this_thread::yield();
    }
  }
}

int ArenaReceiver::wait(uint32_t imm, uint64_t bytes, int timeout_ms) {
  std::unique_lock<std::mutex> lk(mu_);
  bool ok = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
    auto it = landed_.find(imm);
    return (it != landed_.end() && it->second >= bytes) || !err_.empty();
  });
  auto it = landed_.find(imm);
  if (it != landed_.end() && it->second >= bytes) return 0;
  if (!err_.empty()) return -1;
  return ok ? 0 : 1;
}

uint64_t ArenaReceiver::landed(uint32_t imm) {
  std::lock_guard<std::mutex> g(mu_);
  auto it = landed_.find(imm);
  return it == landed_.end() ? 0 : it->second;
}

void ArenaReceiver::consume(uint32_t imm) {
  std::lock_guard<std::mutex> g(mu_);
  landed_.erase(imm);
}

}  // namespace pdx
