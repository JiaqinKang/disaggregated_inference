// sender.cpp — Phase 1 host-memory RDMA WRITE benchmark client (runs on the RTX 3090 Ti host).
//
// For every transfer size:
//   1. latency   : one signaled WRITE outstanding at a time; per-op post->CQE latency (avg/p50/p95/p99)
//   2. bandwidth : `qd` WRITEs outstanding (striped round-robin over `qps` RC QPs); payload GB/s,
//                  sender CPU utilisation (getrusage), receiver CPU utilisation, wire bytes from the
//                  port_xmit_data counter -> link utilisation vs 100 Gb/s
//   3. verify    : fresh pattern, WRITE_WITH_IMM, receiver checksums the landed bytes, compare.
// Output: one CSV row per size (stdout or --csv file).
//
// usage: sender --host 10.10.10.2 [--dev mlx5_0 --gid 5 --port 18515 --sizes 64K,256K,1M,4M,16M,64M,256M
//               --qps 1 --qd 16 --csv out.csv --label host_rdma]
#include "endpoint.hpp"

using namespace pdx;

enum : uint32_t { CMD_VERIFY = 1, CMD_BEGIN = 2, CMD_END = 3, CMD_QUIT = 4 };
struct Cmd {
  uint32_t op, pad;
  uint64_t size, a, b;
};

static void wait_one(ibv_cq* cq) {
  ibv_wc wc;
  while (poll_cq(cq, &wc, 1) == 0) {
  }
}

int main(int argc, char** argv) try {
  Args args(argc, argv);
  std::string dev = args.get("--dev", "mlx5_0");
  std::string host = args.get("--host", "10.10.10.2");
  int gid = int(args.geti("--gid", 5));
  int port = int(args.geti("--port", 18515));
  int nqps = int(args.geti("--qps", 1));
  int qd = int(args.geti("--qd", 16));
  double line_gbps = double(args.geti("--line-gbps", 100));
  std::string label = args.get("--label", "host_rdma");
  auto sizes = parse_sizes(args.get("--sizes", "64K,256K,1M,4M,16M,64M,256M"));
  uint64_t maxsz = *std::max_element(sizes.begin(), sizes.end());

  Endpoint ep;
  ep.open(dev, gid, nqps, 256, 16);
  PinnedBuffer buf;
  buf.alloc(ep.pd, maxsz);
  ep.connect(host, port, MrWire{reinterpret_cast<uint64_t>(buf.ptr), maxsz, buf.mr->rkey, 0});
  PDX_CHECK(ep.remote.size >= maxsz, "remote buffer %llu < %llu", (unsigned long long)ep.remote.size,
            (unsigned long long)maxsz);
  std::fprintf(stderr, "[sender] connected to %s, %d QP(s), qd=%d\n", host.c_str(), nqps, qd);

  FILE* out = stdout;
  std::string csv = args.get("--csv", "");
  if (!csv.empty()) {
    bool exists = access(csv.c_str(), F_OK) == 0;
    out = std::fopen(csv.c_str(), "a");
    PDX_CHECK(out, "open %s", csv.c_str());
    if (exists) goto header_done;
  }
  std::fprintf(out,
               "label,size_bytes,qps,qd,lat_iters,lat_avg_us,lat_p50_us,lat_p95_us,lat_p99_us,bw_iters,bw_GBps,"
               "bw_Gbps,sender_cpu_util_pct,receiver_cpu_util_pct,wire_tx_GBps,link_util_pct,checksum_ok\n");
header_done:

  fill_pattern_host(buf.ptr, maxsz, 0x1234);
  bool all_ok = true;
  for (uint64_t sz : sizes) {
    PDX_CHECK(sz <= 0xffffffffULL, "size too large for one WR");
    // ---------------- latency (qd = 1)
    int lat_iters = int(std::clamp<uint64_t>((2ULL << 30) / sz, 20, 1000));
    std::vector<double> lat;
    lat.reserve(size_t(lat_iters));
    for (int i = 0; i < 5; ++i) {  // warm-up
      post_write(ep.qps[0], buf.ptr, buf.mr->lkey, uint32_t(sz), ep.remote.addr, ep.remote.rkey, 0, true);
      wait_one(ep.scq);
    }
    for (int i = 0; i < lat_iters; ++i) {
      uint64_t t = now_ns();
      post_write(ep.qps[0], buf.ptr, buf.mr->lkey, uint32_t(sz), ep.remote.addr, ep.remote.rkey, 0, true);
      wait_one(ep.scq);
      lat.push_back(double(now_ns() - t) * 1e-3);
    }
    double lat_avg = 0;
    for (double v : lat) lat_avg += v;
    lat_avg /= double(lat.size());

    // ---------------- bandwidth (qd outstanding, round-robin over QPs)
    uint64_t bw_iters = std::clamp<uint64_t>((8ULL << 30) / sz, 64, 100000);
    Cmd begin{CMD_BEGIN, 0, 0, 0, 0};
    tcp_send_all(ep.tcp, &begin, sizeof(begin));
    double cpu0 = cpu_seconds();
    uint64_t tx0 = port_counter_bytes(dev, 1, "port_xmit_data");
    uint64_t t0 = now_ns();
    uint64_t posted = 0, done = 0;
    ibv_wc wc[64];
    while (done < bw_iters) {
      while (posted < bw_iters && posted - done < uint64_t(qd)) {
        ibv_qp* q = ep.qps[posted % ep.qps.size()];
        post_write(q, buf.ptr, buf.mr->lkey, uint32_t(sz), ep.remote.addr, ep.remote.rkey, posted, true);
        ++posted;
      }
      done += uint64_t(poll_cq(ep.scq, wc, 64));
    }
    double wall = double(now_ns() - t0) * 1e-9;
    double cpu = cpu_seconds() - cpu0;
    uint64_t txb = port_counter_bytes(dev, 1, "port_xmit_data") - tx0;
    Cmd end{CMD_END, 0, 0, 0, 0};
    tcp_send_all(ep.tcp, &end, sizeof(end));
    double rstat[3];
    tcp_recv_all(ep.tcp, rstat, sizeof(rstat));
    double gbs = double(sz) * double(bw_iters) / wall / 1e9;
    double wire = double(txb) / wall / 1e9;

    // ---------------- verify (fresh pattern + WRITE_WITH_IMM)
    uint64_t seed = sz * 31 + 7;
    fill_pattern_host(buf.ptr, sz, seed);
    uint64_t want = checksum_host(buf.ptr, sz);
    Cmd v{CMD_VERIFY, 0, sz, 0, 0};
    tcp_send_all(ep.tcp, &v, sizeof(v));
    post_write(ep.qps[0], buf.ptr, buf.mr->lkey, uint32_t(sz), ep.remote.addr, ep.remote.rkey, 0, true, true,
               uint32_t(sz >> 10));
    wait_one(ep.scq);
    uint64_t reply[2];
    tcp_recv_all(ep.tcp, reply, sizeof(reply));
    bool ok = reply[0] == want && reply[1] == uint32_t(sz >> 10);
    all_ok &= ok;
    fill_pattern_host(buf.ptr, sz, 0x1234);

    std::fprintf(out, "%s,%llu,%d,%d,%d,%.2f,%.2f,%.2f,%.2f,%llu,%.3f,%.2f,%.1f,%.1f,%.3f,%.1f,%d\n", label.c_str(),
                 (unsigned long long)sz, nqps, qd, lat_iters, lat_avg, percentile(lat, 50), percentile(lat, 95),
                 percentile(lat, 99), (unsigned long long)bw_iters, gbs, gbs * 8, 100.0 * cpu / wall,
                 100.0 * rstat[0] / rstat[2], wire, 100.0 * wire * 8 / line_gbps, ok ? 1 : 0);
    std::fflush(out);
    std::fprintf(stderr, "[sender] %10llu B  lat p50 %8.1f us  bw %6.2f GB/s  verify %s\n", (unsigned long long)sz,
                 percentile(lat, 50), gbs, ok ? "OK" : "FAIL");
  }
  Cmd q{CMD_QUIT, 0, 0, 0, 0};
  tcp_send_all(ep.tcp, &q, sizeof(q));
  if (out != stdout) std::fclose(out);
  buf.free();
  ep.close();
  return all_ok ? 0 : 2;
} catch (const std::exception& e) {
  std::fprintf(stderr, "[sender] FATAL: %s\n", e.what());
  return 1;
}
