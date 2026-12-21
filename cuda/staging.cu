// staging.cu — StagedSender: GPU memory -> pinned staging ring -> RDMA WRITE_WITH_IMM.
// See pdx.hpp for the ordering rules S1..S3 implemented here.
#include "pdx.hpp"

namespace pdx {

StagedSender::StagedSender(const Config& c) : cfg_(c) {
  PDX_CHECK(c.nslots >= 1 && c.slot_bytes >= 4096 && c.slot_bytes <= (1ULL << 31), "bad ring config");
  ep_.open(c.dev, c.gid, c.nqps, std::max(64, c.max_outstanding + 8), 4);
  ring_.alloc(ep_.pd, size_t(c.nslots) * c.slot_bytes);
  ep_.connect(c.host, c.port, MrWire{reinterpret_cast<uint64_t>(ring_.ptr), ring_.bytes, ring_.mr->rkey, 0});
  PDX_CUDA(cudaStreamCreateWithFlags(&d2h_, cudaStreamNonBlocking));
  PDX_CUDA(cudaEventCreateWithFlags(&after_ev_, cudaEventDisableTiming));
  ev_.resize(size_t(c.nslots));
  for (auto& e : ev_) PDX_CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  slot_free_.assign(size_t(c.nslots), true);
  th_ = std::thread([this] { progress(); });
}

StagedSender::~StagedSender() {
  run_ = false;
  cv_.notify_all();
  if (th_.joinable()) th_.join();
  if (d2h_) cudaStreamSynchronize(d2h_);
  for (auto e : ev_) cudaEventDestroy(e);
  if (after_ev_) cudaEventDestroy(after_ev_);
  if (d2h_) cudaStreamDestroy(d2h_);
  ring_.free();
  ep_.close();
}

void StagedSender::fail(const std::string& e) {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (err_.empty()) err_ = e;
  }
  cv_.notify_all();
}

int StagedSender::acquire_slot() {  // caller holds no lock
  uint64_t t0 = now_ns();
  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    if (!err_.empty()) throw Error("sender in error state: " + err_);
    for (size_t i = 0; i < slot_free_.size(); ++i)
      if (slot_free_[i]) {
        slot_free_[i] = false;
        st_.slot_wait_ns += now_ns() - t0;
        return int(i);
      }
    cv_.wait_for(lk, std::chrono::milliseconds(5));
    if (now_ns() - t0 > 30ULL * 1000000000ULL) throw Error("no staging slot freed within 30 s (stalled transport)");
  }
}

uint64_t StagedSender::send(const void* gpu, size_t n, uint64_t roff, uint32_t imm, cudaStream_t after) {
  PDX_CHECK(cfg_.unchecked_for_fault_test || roff + n <= ep_.remote.size,
            "remote range [%llu,+%zu) exceeds arena %llu", (unsigned long long)roff, n,
            (unsigned long long)ep_.remote.size);
  // S1: everything the producer enqueued on `after` before this call must finish before our D2H.
  PDX_CUDA(cudaEventRecord(after_ev_, after));
  PDX_CUDA(cudaStreamWaitEvent(d2h_, after_ev_, 0));
  uint64_t last = 0;
  for (size_t off = 0; off < n; off += cfg_.slot_bytes) {
    uint32_t len = uint32_t(std::min(cfg_.slot_bytes, n - off));
    int s = acquire_slot();
    char* dst = static_cast<char*>(ring_.ptr) + size_t(s) * cfg_.slot_bytes;
    PDX_CUDA(cudaMemcpyAsync(dst, static_cast<const char*>(gpu) + off, len, cudaMemcpyDeviceToHost, d2h_));
    PDX_CUDA(cudaEventRecord(ev_[size_t(s)], d2h_));
    {
      std::lock_guard<std::mutex> g(mu_);
      last = next_ticket_++;
      queue_.push_back(Task{last, s, len, ep_.remote.addr + roff + off, imm, now_ns()});
    }
    cv_.notify_all();
  }
  return last;
}

uint64_t StagedSender::send_host(const void* host, size_t n, uint64_t roff, uint32_t imm) {
  PDX_CHECK(n <= cfg_.slot_bytes, "send_host: %zu bytes > slot", n);
  PDX_CHECK(roff + n <= ep_.remote.size, "send_host: remote range exceeds arena");
  int s = acquire_slot();
  char* dst = static_cast<char*>(ring_.ptr) + size_t(s) * cfg_.slot_bytes;
  std::memcpy(dst, host, n);
  PDX_CUDA(cudaEventRecord(ev_[size_t(s)], d2h_));  // trivially complete once prior D2H are done (keeps FIFO)
  uint64_t t;
  {
    std::lock_guard<std::mutex> g(mu_);
    t = next_ticket_++;
    queue_.push_back(Task{t, s, uint32_t(n), ep_.remote.addr + roff, imm, now_ns()});
  }
  cv_.notify_all();
  return t;
}

void StagedSender::progress() {
  ibv_wc wc[32];
  try {
    while (run_) {
      bool did = false;
      // --- post every head task whose D2H has completed (S2); keep FIFO order
      for (;;) {
        Task t;
        {
          std::lock_guard<std::mutex> g(mu_);
          if (queue_.empty() || int(inflight_.size()) >= cfg_.max_outstanding) break;
          t = queue_.front();
        }
        cudaError_t q = cudaEventQuery(ev_[size_t(t.slot)]);
        if (q == cudaErrorNotReady) break;
        PDX_CHECK(q == cudaSuccess, "D2H failed: %s", cudaGetErrorString(q));
        ibv_qp* qp = ep_.qps[size_t(rr_++ % int(ep_.qps.size()))];
        char* src = static_cast<char*>(ring_.ptr) + size_t(t.slot) * cfg_.slot_bytes;
        post_write(qp, src, ring_.mr->lkey, t.len, t.raddr, ep_.remote.rkey, t.ticket, true, true, t.imm);
        {
          std::lock_guard<std::mutex> g(mu_);
          queue_.pop_front();
          inflight_[t.ticket] = t.slot;
          st_.d2h_wait_ns += now_ns() - t.t_enq;
          st_.pieces++;
          st_.bytes += t.len;
        }
        did = true;
      }
      // --- reap send completions (S3: free the slot)
      int got = ibv_poll_cq(ep_.scq, 32, wc);
      PDX_CHECK(got >= 0, "ibv_poll_cq failed");
      if (got > 0) {
        std::lock_guard<std::mutex> g(mu_);
        for (int i = 0; i < got; ++i) {
          if (wc[i].status != IBV_WC_SUCCESS) {
            if (err_.empty())
              err_ = std::string("WRITE CQE error: ") + wc_status_str(wc[i].status) + " ticket " +
                     std::to_string(wc[i].wr_id);
            continue;
          }
          auto it = inflight_.find(wc[i].wr_id);
          if (it == inflight_.end()) continue;
          slot_free_[size_t(it->second)] = true;
          inflight_.erase(it);
          done_set_.push_back(wc[i].wr_id);
        }
        // advance the contiguous completion watermark
        std::sort(done_set_.begin(), done_set_.end());
        size_t k = 0;
        while (k < done_set_.size() && done_set_[k] == done_upto_ + 1) {
          ++done_upto_;
          ++k;
        }
        done_set_.erase(done_set_.begin(), done_set_.begin() + long(k));
        did = true;
      }
      if (got > 0 || !err_.empty()) cv_.notify_all();
      if (!err_.empty()) break;  // QP is in error state; owner must recreate the sender
      if (!did) {
        std::unique_lock<std::mutex> lk(mu_);
        if (queue_.empty() && inflight_.empty())
          cv_.wait_for(lk, std::chrono::microseconds(200));
        else {
          lk.unlock();
          std::this_thread::yield();
        }
      }
    }
  } catch (const std::exception& e) {
    fail(e.what());
  }
}

int StagedSender::wait(uint64_t t, int timeout_ms) {
  std::unique_lock<std::mutex> lk(mu_);
  bool ok = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return done_upto_ >= t || !err_.empty(); });
  if (!err_.empty()) return -1;
  return ok ? 0 : 1;
}

}  // namespace pdx
