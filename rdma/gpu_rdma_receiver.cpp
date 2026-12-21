// gpu_rdma_receiver.cpp — Phase 2 receiver (DGX Spark): RDMA -> pinned arena -> H2D -> GPU, verified on GPU.
//
// Data plane: pdx::ArenaReceiver (port --port). Control plane: TCP --ctrl, commands from gpu_rdma_sender:
//   TRANSFER {size, chunk, iter, mode, timeout}: for each chunk c (tag = iter<<20 | c):
//        mode 0 (correct): wait(tag, len) -> H2D(chunk) on the stream     (pipelined per chunk)
//        mode 1 (NEGATIVE TEST, deliberately wrong): H2D everything immediately, *then* drain the tags
//      then stream-sync, GPU checksum of the destination, reply {status, checksum, landed, timings, cpu}.
//   H2DBENCH {size}: pinned arena -> GPU copy bandwidth.
// usage: gpu_rdma_receiver [--dev rocep1s0f0 --gid 5 --port 18600 --ctrl 18601 --arena 1G]
#include "pdx.hpp"

using namespace pdx;

enum : uint32_t { OP_TRANSFER = 1, OP_H2DBENCH = 2, OP_BYE = 3, OP_SHUTDOWN = 4 };
struct Cmd {
  uint32_t op, mode;
  uint64_t size, chunk, seed;
  uint32_t iter, timeout_ms;
};
struct Reply {
  int32_t status;  // 0 ok, 1 timeout (partial), -1 transport error
  uint32_t pad;
  uint64_t checksum, landed;
  double first_landed_to_done_ms, wait_total_ms, cpu_s, wall_s, gbps;
};

int main(int argc, char** argv) try {
  Args a(argc, argv);
  ArenaReceiver::Config rc;
  rc.dev = a.get("--dev", "rocep1s0f0");
  rc.gid = int(a.geti("--gid", 5));
  rc.port = int(a.geti("--port", 18600));
  rc.arena_bytes = parse_sizes(a.get("--arena", "1G"))[0];
  ArenaReceiver rx(rc);
  char* arena = static_cast<char*>(rx.arena());
  void* gpu = nullptr;
  PDX_CUDA(cudaMalloc(&gpu, rc.arena_bytes));
  cudaStream_t st;
  PDX_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  int lfd = tcp_listen(int(a.geti("--ctrl", 18601)));
  std::fprintf(stderr, "[gpu_rx] arena %zu B pinned+registered, data :%d ctrl :%lld\n", rc.arena_bytes, rc.port,
               a.geti("--ctrl", 18601));
  bool shutdown = false;
  while (!shutdown) {
    int fd = tcp_accept(lfd);
    for (;;) {
      Cmd c{};
      try {
        tcp_recv_all(fd, &c, sizeof(c));
      } catch (...) {
        break;
      }
      if (c.op == OP_BYE) break;
      if (c.op == OP_SHUTDOWN) {
        shutdown = true;
        break;
      }
      Reply r{};
      if (c.op == OP_H2DBENCH) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        PDX_CUDA(cudaMemcpyAsync(gpu, arena, c.size, cudaMemcpyHostToDevice, st));
        cudaEventRecord(e0, st);
        for (int i = 0; i < 10; ++i) PDX_CUDA(cudaMemcpyAsync(gpu, arena, c.size, cudaMemcpyHostToDevice, st));
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        r.gbps = double(c.size) * 10 / (ms * 1e-3) / 1e9;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        tcp_send_all(fd, &r, sizeof(r));
        continue;
      }
      PDX_CHECK(c.op == OP_TRANSFER && c.size <= rc.arena_bytes, "bad command");
      double cpu0 = cpu_seconds();
      uint64_t t0 = now_ns(), t_first = 0;
      uint64_t nchunks = (c.size + c.chunk - 1) / c.chunk;
      double wait_ns = 0;
      if (c.mode == 1) {  // NEGATIVE TEST: copy before the data is known to have landed
        for (uint64_t k = 0; k < nchunks; ++k) {
          uint64_t off = k * c.chunk, len = std::min(c.chunk, c.size - off);
          h2d(arena + off, static_cast<char*>(gpu) + off, len, st);
        }
        PDX_CUDA(cudaStreamSynchronize(st));
      }
      for (uint64_t k = 0; k < nchunks && r.status == 0; ++k) {
        uint64_t off = k * c.chunk, len = std::min(c.chunk, c.size - off);
        uint32_t tag = (c.iter << 20) | uint32_t(k);
        uint64_t w0 = now_ns();
        int rc_ = rx.wait(tag, len, int(c.timeout_ms));
        wait_ns += double(now_ns() - w0);
        if (rc_ != 0) {
          r.status = rc_;
          std::fprintf(stderr, "[gpu_rx] iter %u chunk %llu: %s (landed %llu/%llu B) %s\n", c.iter,
                       (unsigned long long)k, rc_ == 1 ? "TIMEOUT" : "ERROR", (unsigned long long)rx.landed(tag),
                       (unsigned long long)len, rc_ < 0 ? rx.error().c_str() : "");
          break;
        }
        if (k == 0) t_first = now_ns();
        if (c.mode == 0) h2d(arena + off, static_cast<char*>(gpu) + off, len, st);
      }
      PDX_CUDA(cudaStreamSynchronize(st));
      uint64_t t_done = now_ns();
      for (uint64_t k = 0; k < nchunks; ++k) {
        uint32_t tag = (c.iter << 20) | uint32_t(k);
        r.landed += rx.landed(tag);
        rx.consume(tag);  // request isolation: a finished/aborted transfer leaves no state behind
      }
      r.checksum = (r.status == 0) ? checksum_gpu(gpu, c.size, st) : 0;
      r.first_landed_to_done_ms = t_first ? double(t_done - t_first) * 1e-6 : 0;
      r.wait_total_ms = wait_ns * 1e-6;
      r.cpu_s = cpu_seconds() - cpu0;
      r.wall_s = double(now_ns() - t0) * 1e-9;
      tcp_send_all(fd, &r, sizeof(r));
    }
    ::close(fd);
  }
  cudaFree(gpu);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "[gpu_rx] FATAL: %s\n", e.what());
  return 1;
}
