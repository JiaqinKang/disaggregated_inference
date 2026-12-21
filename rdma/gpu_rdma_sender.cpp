// gpu_rdma_sender.cpp — Phase 2 sender (RTX 3090 Ti): GPU -> pinned ring -> RDMA WRITE -> (Spark) -> GPU.
//
// Measures per transfer size:  D2H-only GB/s, H2D-only GB/s (asked from receiver), end-to-end GPU->GPU latency
// and effective throughput, and verifies every transfer with a GPU-side checksum at both ends.
// --fault-tests additionally runs:
//   F1 negative synchronisation test (receiver copies before RDMA completion -> must MISMATCH)
//   F2 sender crash mid-transfer -> receiver times out with a partial transfer -> reconnect -> transfer OK
//   F3 remote access error (out-of-bounds WRITE) -> CQE error surfaced -> recreate QPs -> transfer OK
//
// usage: gpu_rdma_sender --host 10.10.10.2 [--sizes 16M,96M,384M,768M --chunk 4M --slots 3 --qps 1
//                         --iters 5 --csv out.csv --label x --fault-tests]
#include "pdx.hpp"

#include <memory>

using namespace pdx;

enum : uint32_t { OP_TRANSFER = 1, OP_H2DBENCH = 2, OP_BYE = 3, OP_SHUTDOWN = 4 };
struct Cmd {
  uint32_t op, mode;
  uint64_t size, chunk, seed;
  uint32_t iter, timeout_ms;
};
struct Reply {
  int32_t status;
  uint32_t pad;
  uint64_t checksum, landed;
  double first_landed_to_done_ms, wait_total_ms, cpu_s, wall_s, gbps;
};

struct Ctx {
  StagedSender::Config cfg;
  std::unique_ptr<StagedSender> tx;
  int ctrl = -1;
  void* src = nullptr;
  cudaStream_t st{};
  uint32_t iter = 1;
};

// Send `size` bytes from GPU in `chunk`-sized messages (tag = iter<<20 | k). Returns reply.
static Reply transfer(Ctx& c, uint64_t size, uint64_t chunk, uint32_t mode, uint64_t* expect, double* e2e_ms,
                      double* wire_ms, uint64_t stop_after_chunks = ~0ULL, uint32_t timeout_ms = 10000) {
  uint64_t seed = 0xC0FFEEULL * c.iter + size;
  fill_pattern_gpu(c.src, size, seed, c.st);
  *expect = checksum_gpu(c.src, size, c.st);  // also syncs the stream
  Cmd cmd{OP_TRANSFER, mode, size, chunk, seed, c.iter, timeout_ms};
  tcp_send_all(c.ctrl, &cmd, sizeof(cmd));
  uint64_t t0 = now_ns();
  uint64_t nchunks = (size + chunk - 1) / chunk, last = 0;
  for (uint64_t k = 0; k < nchunks && k < stop_after_chunks; ++k) {
    uint64_t off = k * chunk, len = std::min(chunk, size - off);
    last = c.tx->send(static_cast<char*>(c.src) + off, len, off, (c.iter << 20) | uint32_t(k), c.st);
  }
  if (stop_after_chunks != ~0ULL) {  // F2: simulate a crash: wait for what was posted, then vanish
    c.tx->wait(last, 5000);
    c.tx.reset();
  } else {
    int w = c.tx->wait(last, 30000);
    PDX_CHECK(w == 0, "sender wait failed (%d): %s", w, c.tx->error().c_str());
  }
  uint64_t t_wire = now_ns();
  Reply r{};
  tcp_recv_all(c.ctrl, &r, sizeof(r));
  uint64_t t1 = now_ns();
  *e2e_ms = double(t1 - t0) * 1e-6;
  *wire_ms = double(t_wire - t0) * 1e-6;
  c.iter = (c.iter + 1) & 0xfff;
  if (c.iter == 0) c.iter = 1;
  return r;
}

int main(int argc, char** argv) try {
  Args a(argc, argv);
  Ctx c;
  c.cfg.dev = a.get("--dev", "mlx5_0");
  c.cfg.gid = int(a.geti("--gid", 5));
  c.cfg.host = a.get("--host", "10.10.10.2");
  c.cfg.port = int(a.geti("--port", 18600));
  c.cfg.nqps = int(a.geti("--qps", 1));
  c.cfg.slot_bytes = parse_sizes(a.get("--chunk", "4M"))[0];
  c.cfg.nslots = int(a.geti("--slots", 3));
  c.cfg.max_outstanding = int(a.geti("--outstanding", 64));
  uint64_t chunk = parse_sizes(a.get("--msg", a.get("--chunk", "4M")))[0];
  auto sizes = parse_sizes(a.get("--sizes", "16M,96M,384M,768M"));
  int iters = int(a.geti("--iters", 5));
  std::string label = a.get("--label", "gpu_pipeline");
  uint64_t maxsz = *std::max_element(sizes.begin(), sizes.end());

  c.tx = std::make_unique<StagedSender>(c.cfg);
  c.ctrl = tcp_connect(c.cfg.host, int(a.geti("--ctrl", 18601)));
  PDX_CUDA(cudaMalloc(&c.src, maxsz));
  PDX_CUDA(cudaStreamCreateWithFlags(&c.st, cudaStreamNonBlocking));
  std::fprintf(stderr, "[gpu_tx] connected; slot=%zu B x %d slots, msg=%llu B, %d QP(s)\n", c.cfg.slot_bytes,
               c.cfg.nslots, (unsigned long long)chunk, c.cfg.nqps);

  FILE* out = stdout;
  std::string csv = a.get("--csv", "");
  bool hdr = true;
  if (!csv.empty()) {
    hdr = access(csv.c_str(), F_OK) != 0;
    out = std::fopen(csv.c_str(), "a");
  }
  if (hdr)
    std::fprintf(out, "label,size_bytes,slot_bytes,nslots,msg_bytes,qps,iter,d2h_GBps,h2d_GBps,e2e_ms,wire_done_ms,"
                      "eff_GBps,rx_first_to_done_ms,sender_cpu_core_pct,receiver_cpu_core_pct,checksum_ok\n");

  // ---- stage bandwidths (pure copies)
  void* pinned = nullptr;
  PDX_CUDA(cudaHostAlloc(&pinned, maxsz, 0));
  bool all_ok = true;
  for (uint64_t sz : sizes) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    PDX_CUDA(cudaMemcpyAsync(pinned, c.src, sz, cudaMemcpyDeviceToHost, c.st));
    cudaEventRecord(e0, c.st);
    for (int i = 0; i < 5; ++i) PDX_CUDA(cudaMemcpyAsync(pinned, c.src, sz, cudaMemcpyDeviceToHost, c.st));
    cudaEventRecord(e1, c.st);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    double d2h = double(sz) * 5 / (ms * 1e-3) / 1e9;
    Cmd hb{OP_H2DBENCH, 0, sz, 0, 0, 0, 0};
    tcp_send_all(c.ctrl, &hb, sizeof(hb));
    Reply hr{};
    tcp_recv_all(c.ctrl, &hr, sizeof(hr));

    for (int it = 0; it < iters; ++it) {
      uint64_t expect;
      double e2e, wire;
      double cpu0 = cpu_seconds();
      uint64_t tw0 = now_ns();
      Reply r = transfer(c, sz, chunk, 0, &expect, &e2e, &wire);
      double scpu = (cpu_seconds() - cpu0) / (double(now_ns() - tw0) * 1e-9);
      bool ok = r.status == 0 && r.checksum == expect && r.landed == sz;
      all_ok &= ok;
      std::fprintf(out, "%s,%llu,%zu,%d,%llu,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.1f,%.1f,%d\n", label.c_str(),
                   (unsigned long long)sz, c.cfg.slot_bytes, c.cfg.nslots, (unsigned long long)chunk, c.cfg.nqps, it,
                   d2h, hr.gbps, e2e, wire, double(sz) / (e2e * 1e-3) / 1e9, r.first_landed_to_done_ms, 100 * scpu,
                   100 * r.cpu_s / r.wall_s, ok ? 1 : 0);
      std::fflush(out);
      if (it == iters - 1)
        std::fprintf(stderr, "[gpu_tx] %10llu B  d2h %.2f  h2d %.2f GB/s  e2e %.2f ms  eff %.2f GB/s  %s\n",
                     (unsigned long long)sz, d2h, hr.gbps, e2e, double(sz) / (e2e * 1e-3) / 1e9, ok ? "OK" : "FAIL");
    }
  }

  if (a.has("--fault-tests")) {
    uint64_t sz = std::min<uint64_t>(maxsz, 384ULL << 20), expect;
    double e2e, wire;
    // F1: negative synchronisation test
    Reply r = transfer(c, sz, chunk, 1, &expect, &e2e, &wire);
    bool f1 = r.checksum != expect;
    std::fprintf(stderr, "[fault] F1 unsynchronised H2D: checksum %s -> %s\n", f1 ? "MISMATCH" : "match",
                 f1 ? "PASS (sync is required and enforced)" : "INCONCLUSIVE (data won the race)");
    r = transfer(c, sz, chunk, 0, &expect, &e2e, &wire);
    std::fprintf(stderr, "[fault] F1 control (synchronised): %s\n", r.checksum == expect ? "OK" : "FAIL");
    // F2: crash mid-transfer -> receiver timeout with partial data -> reconnect -> OK
    uint64_t nchunks = (sz + chunk - 1) / chunk;
    r = transfer(c, sz, chunk, 0, &expect, &e2e, &wire, nchunks / 2, 2000);
    bool f2a = r.status == 1 && r.landed < sz && r.landed > 0;
    std::fprintf(stderr, "[fault] F2 crash after %llu/%llu chunks: receiver status=%d landed=%llu/%llu -> %s\n",
                 (unsigned long long)(nchunks / 2), (unsigned long long)nchunks, r.status,
                 (unsigned long long)r.landed, (unsigned long long)sz, f2a ? "timeout+partial detected" : "UNEXPECTED");
    c.tx = std::make_unique<StagedSender>(c.cfg);  // reconnect (new QPs, same receiver arena)
    r = transfer(c, sz, chunk, 0, &expect, &e2e, &wire);
    bool f2b = r.status == 0 && r.checksum == expect;
    std::fprintf(stderr, "[fault] F2 after reconnect: %s\n", f2b ? "OK" : "FAIL");
    // F3: remote access error -> surfaced -> recover
    auto bad_cfg = c.cfg;
    bad_cfg.unchecked_for_fault_test = true;
    c.tx.reset();
    {
      StagedSender bad(bad_cfg);
      uint64_t t = bad.send(c.src, 4096, bad.remote_size() + (1 << 20), 0xFFFFF, c.st);  // out of bounds
      int w = bad.wait(t, 5000);
      std::fprintf(stderr, "[fault] F3 OOB WRITE: wait=%d error='%s' -> %s\n", w, bad.error().c_str(),
                   w == -1 ? "error surfaced" : "UNEXPECTED");
      all_ok &= (w == -1);
    }
    usleep(200000);
    c.tx = std::make_unique<StagedSender>(c.cfg);
    r = transfer(c, sz, chunk, 0, &expect, &e2e, &wire);
    bool f3 = r.status == 0 && r.checksum == expect;
    std::fprintf(stderr, "[fault] F3 after recovery: %s\n", f3 ? "OK" : "FAIL");
    all_ok &= f1 && f2a && f2b && f3;
  }
  Cmd bye{OP_BYE, 0, 0, 0, 0, 0, 0};
  tcp_send_all(c.ctrl, &bye, sizeof(bye));
  if (out != stdout) std::fclose(out);
  c.tx.reset();
  return all_ok ? 0 : 2;
} catch (const std::exception& e) {
  std::fprintf(stderr, "[gpu_tx] FATAL: %s\n", e.what());
  return 1;
}
