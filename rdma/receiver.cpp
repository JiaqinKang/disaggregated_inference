// receiver.cpp — Phase 1 host-memory RDMA WRITE target (runs on the DGX Spark).
//
// Passive side of a one-sided RDMA WRITE benchmark: exposes a pinned, registered buffer, then serves
// control commands from the sender over TCP:
//   VERIFY  : wait for the WRITE_WITH_IMM completion, checksum the written bytes, reply checksum.
//   BEGIN   : snapshot CPU time + port rx counter.       END : reply deltas (cpu s, rx bytes, wall s).
//   QUIT
// The receiver CPU never touches payload during bandwidth runs (it sleeps in recv() on the TCP socket).
//
// usage: receiver --dev rocep1s0f0 --gid 5 --port 18515 --bytes 256M [--once]
#include "endpoint.hpp"

using namespace pdx;

enum : uint32_t { CMD_VERIFY = 1, CMD_BEGIN = 2, CMD_END = 3, CMD_QUIT = 4 };
struct Cmd {
  uint32_t op, pad;
  uint64_t size, a, b;
};

int main(int argc, char** argv) try {
  Args args(argc, argv);
  std::string dev = args.get("--dev", "rocep1s0f0");
  int gid = int(args.geti("--gid", 5));
  int port = int(args.geti("--port", 18515));
  uint64_t bytes = parse_sizes(args.get("--bytes", "256M"))[0];
  int lfd = tcp_listen(port);
  std::fprintf(stderr, "[receiver] listening tcp:%d dev=%s gid=%d buffer=%llu\n", port, dev.c_str(), gid,
               (unsigned long long)bytes);
  do {
    Endpoint ep;
    PinnedBuffer buf;
    ep.accept(lfd, dev, gid, [&] {
      buf.alloc(ep.pd, bytes);
      return MrWire{reinterpret_cast<uint64_t>(buf.ptr), bytes, buf.mr->rkey, 0};
    }, 256);
    std::fprintf(stderr, "[receiver] connected, %zu QP(s)\n", ep.qps.size());
    double cpu0 = 0;
    uint64_t rx0 = 0, t0 = 0;
    for (;;) {
      Cmd c{};
      tcp_recv_all(ep.tcp, &c, sizeof(c));
      if (c.op == CMD_QUIT) break;
      if (c.op == CMD_VERIFY) {
        // Wait for the IMM completion: RC guarantees every byte of that WRITE (and of all earlier
        // WRITEs on the same QP) is placed in host memory before this CQE is generated.
        ibv_wc wc[8];
        uint64_t deadline = now_ns() + 10ULL * 1000000000ULL;
        int got = 0;
        while (got == 0) {
          got = poll_cq(ep.rcq, wc, 1);
          PDX_CHECK(now_ns() < deadline, "VERIFY: no WRITE_WITH_IMM completion within 10 s");
        }
        PDX_CHECK(wc[0].opcode == IBV_WC_RECV_RDMA_WITH_IMM, "unexpected opcode %d", wc[0].opcode);
        uint32_t imm = ntohl(wc[0].imm_data);
        post_recv0(ep.qps[0], 0);  // the IMM consumed one RECV on qp 0 (sender uses qp 0 for VERIFY)
        uint64_t sum = checksum_host(buf.ptr, c.size);
        uint64_t reply[2] = {sum, imm};
        tcp_send_all(ep.tcp, reply, sizeof(reply));
      } else if (c.op == CMD_BEGIN) {
        cpu0 = cpu_seconds();
        rx0 = port_counter_bytes(dev, 1, "port_rcv_data");
        t0 = now_ns();
      } else if (c.op == CMD_END) {
        double reply[3] = {cpu_seconds() - cpu0, double(port_counter_bytes(dev, 1, "port_rcv_data") - rx0),
                           double(now_ns() - t0) * 1e-9};
        tcp_send_all(ep.tcp, reply, sizeof(reply));
      } else {
        PDX_THROW("unknown command %u", c.op);
      }
    }
    buf.free();  // deregister MR before the PD goes away
    ep.close();
    std::fprintf(stderr, "[receiver] session done\n");
  } while (!args.has("--once"));
  ::close(lfd);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "[receiver] FATAL: %s\n", e.what());
  return 1;
}
