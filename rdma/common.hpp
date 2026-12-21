// common.hpp — RoCEv2 RC verbs helpers shared by every binary and by libpdx.
//
// Header-only. Depends only on libibverbs + POSIX sockets.
//  * device/PD/CQ/QP creation, RC state machine (INIT -> RTR -> RTS) for RoCEv2 (GRH, GID index)
//  * TCP bootstrap used to exchange {qpn, psn, gid} and {addr, rkey, size} of the remote MR
//  * RDMA WRITE / WRITE_WITH_IMM posting, zero-length RECV posting, CQ polling with error text
//  * an order-sensitive 64-bit checksum identical on CPU and GPU (see cuda/synchronization.cu)
#pragma once

#include <infiniband/verbs.h>

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace pdx {

// ----------------------------------------------------------------------------- errors
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

#define PDX_THROW(...)                                                              \
  do {                                                                              \
    char _b[512];                                                                   \
    std::snprintf(_b, sizeof(_b), __VA_ARGS__);                                     \
    throw ::pdx::Error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + " " + _b); \
  } while (0)

#define PDX_CHECK(cond, ...) \
  do {                       \
    if (!(cond)) PDX_THROW(__VA_ARGS__); \
  } while (0)

inline uint64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// CPU time (user+sys) of this process in seconds.
inline double cpu_seconds() {
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  return ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6 + ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6;
}

// ----------------------------------------------------------------------------- checksum
// sum_i mix(word_i ^ (i * K)) over 64-bit words (tail bytes zero-padded). Order-independent
// to compute (parallel friendly) but position-sensitive, so misplaced chunks are detected.
inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
constexpr uint64_t kIdxMul = 0x9e3779b97f4a7c15ULL;

inline uint64_t checksum_host(const void* p, size_t bytes, uint64_t word_offset = 0) {
  const uint64_t* w = static_cast<const uint64_t*>(p);
  size_t n = bytes / 8;
  uint64_t s = 0;
  for (size_t i = 0; i < n; ++i) s += mix64(w[i] ^ ((i + word_offset) * kIdxMul));
  if (bytes % 8) {
    uint64_t t = 0;
    std::memcpy(&t, static_cast<const char*>(p) + n * 8, bytes % 8);
    s += mix64(t ^ ((n + word_offset) * kIdxMul));
  }
  return s;
}

inline void fill_pattern_host(void* p, size_t bytes, uint64_t seed) {
  uint64_t* w = static_cast<uint64_t*>(p);
  for (size_t i = 0; i < bytes / 8; ++i) w[i] = mix64(i ^ seed);
}

// ----------------------------------------------------------------------------- TCP bootstrap
inline void tcp_send_all(int fd, const void* buf, size_t n) {
  const char* p = static_cast<const char*>(buf);
  while (n) {
    ssize_t r = ::send(fd, p, n, MSG_NOSIGNAL);
    if (r < 0 && errno == EINTR) continue;
    PDX_CHECK(r > 0, "tcp send failed: %s", std::strerror(errno));
    p += r;
    n -= size_t(r);
  }
}
inline void tcp_recv_all(int fd, void* buf, size_t n) {
  char* p = static_cast<char*>(buf);
  while (n) {
    ssize_t r = ::recv(fd, p, n, 0);
    if (r < 0 && errno == EINTR) continue;
    PDX_CHECK(r > 0, "tcp recv failed/closed: %s", r == 0 ? "peer closed" : (errno == EAGAIN ? "timeout" : std::strerror(errno)));
    p += r;
    n -= size_t(r);
  }
}
inline void tcp_nodelay(int fd) {
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}
inline void tcp_recv_timeout(int fd, int ms) {  // 0 = blocking forever
  timeval tv{ms / 1000, (ms % 1000) * 1000};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}
inline int tcp_listen(int port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  PDX_CHECK(fd >= 0, "socket: %s", std::strerror(errno));
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = INADDR_ANY;
  a.sin_port = htons(uint16_t(port));
  PDX_CHECK(::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0, "bind :%d: %s", port, std::strerror(errno));
  PDX_CHECK(::listen(fd, 16) == 0, "listen: %s", std::strerror(errno));
  return fd;
}
inline int tcp_accept(int lfd) {
  int fd = ::accept(lfd, nullptr, nullptr);
  PDX_CHECK(fd >= 0, "accept: %s", std::strerror(errno));
  tcp_nodelay(fd);
  return fd;
}
inline int tcp_connect(const std::string& host, int port, int retry_ms = 10000) {
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  PDX_CHECK(getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) == 0, "getaddrinfo %s", host.c_str());
  uint64_t deadline = now_ns() + uint64_t(retry_ms) * 1000000ULL;
  for (;;) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (::connect(fd, res->ai_addr, res->ai_addrlen) == 0) {
      freeaddrinfo(res);
      tcp_nodelay(fd);
      return fd;
    }
    ::close(fd);
    if (now_ns() > deadline) {
      freeaddrinfo(res);
      PDX_THROW("connect %s:%d failed: %s", host.c_str(), port, std::strerror(errno));
    }
    usleep(100 * 1000);
  }
}

// ----------------------------------------------------------------------------- verbs
struct QpWire {           // what each side tells the other about one QP
  uint32_t qpn;
  uint32_t psn;
  uint8_t gid[16];
};
struct MrWire {           // remote memory region description
  uint64_t addr;
  uint64_t size;
  uint32_t rkey;
  uint32_t pad;
};

inline ibv_context* open_device(const std::string& name) {
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  PDX_CHECK(list && n > 0, "no RDMA devices");
  ibv_context* ctx = nullptr;
  for (int i = 0; i < n; ++i)
    if (name.empty() || name == ibv_get_device_name(list[i])) {
      ctx = ibv_open_device(list[i]);
      break;
    }
  ibv_free_device_list(list);
  PDX_CHECK(ctx, "RDMA device '%s' not found/openable", name.c_str());
  return ctx;
}

inline const char* wc_status_str(ibv_wc_status s) { return ibv_wc_status_str(s); }

struct RcQp {
  ibv_qp* qp = nullptr;
  uint32_t psn = 0;
};

inline ibv_qp* create_rc_qp(ibv_pd* pd, ibv_cq* scq, ibv_cq* rcq, int max_send_wr, int max_recv_wr) {
  ibv_qp_init_attr a{};
  a.send_cq = scq;
  a.recv_cq = rcq;
  a.qp_type = IBV_QPT_RC;
  a.sq_sig_all = 0;
  a.cap.max_send_wr = uint32_t(max_send_wr);
  a.cap.max_recv_wr = uint32_t(max_recv_wr);
  a.cap.max_send_sge = 1;
  a.cap.max_recv_sge = 1;
  ibv_qp* qp = ibv_create_qp(pd, &a);
  PDX_CHECK(qp, "ibv_create_qp: %s", std::strerror(errno));
  return qp;
}

inline void qp_to_init(ibv_qp* qp, int port) {
  ibv_qp_attr a{};
  a.qp_state = IBV_QPS_INIT;
  a.pkey_index = 0;
  a.port_num = uint8_t(port);
  a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  int rc = ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
  PDX_CHECK(rc == 0, "QP->INIT: %s", std::strerror(rc));
}

inline void qp_to_rtr(ibv_qp* qp, int port, int gid_index, const QpWire& remote, ibv_mtu mtu = IBV_MTU_4096) {
  ibv_qp_attr a{};
  a.qp_state = IBV_QPS_RTR;
  a.path_mtu = mtu;
  a.dest_qp_num = remote.qpn;
  a.rq_psn = remote.psn;
  a.max_dest_rd_atomic = 16;
  a.min_rnr_timer = 12;
  a.ah_attr.is_global = 1;
  a.ah_attr.port_num = uint8_t(port);
  a.ah_attr.sl = 0;
  std::memcpy(&a.ah_attr.grh.dgid, remote.gid, 16);
  a.ah_attr.grh.sgid_index = uint8_t(gid_index);
  a.ah_attr.grh.hop_limit = 64;
  a.ah_attr.grh.traffic_class = 0;
  int rc = ibv_modify_qp(qp, &a,
                         IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                             IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
  PDX_CHECK(rc == 0, "QP->RTR: %s", std::strerror(rc));
}

inline void qp_to_rts(ibv_qp* qp, uint32_t my_psn) {
  ibv_qp_attr a{};
  a.qp_state = IBV_QPS_RTS;
  a.timeout = 14;      // 4.096us * 2^14 ~ 67 ms per retry
  a.retry_cnt = 7;
  a.rnr_retry = 7;     // infinite RNR retry
  a.sq_psn = my_psn;
  a.max_rd_atomic = 16;
  int rc = ibv_modify_qp(qp, &a,
                         IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                             IBV_QP_MAX_QP_RD_ATOMIC);
  PDX_CHECK(rc == 0, "QP->RTS: %s", std::strerror(rc));
}

inline QpWire local_wire(ibv_context* ctx, ibv_qp* qp, int port, int gid_index, uint32_t psn) {
  QpWire w{};
  w.qpn = qp->qp_num;
  w.psn = psn;
  ibv_gid gid;
  PDX_CHECK(ibv_query_gid(ctx, uint8_t(port), gid_index, &gid) == 0, "ibv_query_gid idx %d", gid_index);
  std::memcpy(w.gid, gid.raw, 16);
  return w;
}

inline void post_write(ibv_qp* qp, const void* laddr, uint32_t lkey, uint32_t len, uint64_t raddr, uint32_t rkey,
                       uint64_t wr_id, bool signaled, bool with_imm = false, uint32_t imm = 0) {
  ibv_sge sge{};
  sge.addr = reinterpret_cast<uint64_t>(laddr);
  sge.length = len;
  sge.lkey = lkey;
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = wr_id;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = with_imm ? IBV_WR_RDMA_WRITE_WITH_IMM : IBV_WR_RDMA_WRITE;
  wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  if (with_imm) wr.imm_data = htonl(imm);
  wr.wr.rdma.remote_addr = raddr;
  wr.wr.rdma.rkey = rkey;
  int rc = ibv_post_send(qp, &wr, &bad);
  PDX_CHECK(rc == 0, "ibv_post_send: %s", std::strerror(rc));
}

inline void post_recv0(ibv_qp* qp, uint64_t wr_id) {  // zero-length RECV that absorbs a WRITE_WITH_IMM
  ibv_recv_wr wr{}, *bad = nullptr;
  wr.wr_id = wr_id;
  wr.sg_list = nullptr;
  wr.num_sge = 0;
  int rc = ibv_post_recv(qp, &wr, &bad);
  PDX_CHECK(rc == 0, "ibv_post_recv: %s", std::strerror(rc));
}

// Poll up to n completions; throws on any error status.
inline int poll_cq(ibv_cq* cq, ibv_wc* wc, int n) {
  int got = ibv_poll_cq(cq, n, wc);
  PDX_CHECK(got >= 0, "ibv_poll_cq failed");
  for (int i = 0; i < got; ++i)
    PDX_CHECK(wc[i].status == IBV_WC_SUCCESS, "CQE error: %s (wr_id=%llu vendor_err=0x%x)",
              wc_status_str(wc[i].status), (unsigned long long)wc[i].wr_id, wc[i].vendor_err);
  return got;
}

// Port data counters are in units of 4 bytes (IB spec). Returns bytes, or 0 if unavailable.
inline uint64_t port_counter_bytes(const std::string& dev, int port, const char* name) {
  std::string p = "/sys/class/infiniband/" + dev + "/ports/" + std::to_string(port) + "/counters/" + name;
  FILE* f = std::fopen(p.c_str(), "r");
  if (!f) return 0;
  unsigned long long v = 0;
  if (std::fscanf(f, "%llu", &v) != 1) v = 0;
  std::fclose(f);
  return uint64_t(v) * 4ULL;
}

// ----------------------------------------------------------------------------- tiny argv parser
struct Args {
  std::vector<std::string> v;
  Args(int argc, char** argv) : v(argv + 1, argv + argc) {}
  std::string get(const std::string& k, const std::string& def) const {
    for (size_t i = 0; i + 1 < v.size(); ++i)
      if (v[i] == k) return v[i + 1];
    return def;
  }
  long long geti(const std::string& k, long long def) const {
    std::string s = get(k, "");
    return s.empty() ? def : std::stoll(s);
  }
  bool has(const std::string& k) const { return std::find(v.begin(), v.end(), k) != v.end(); }
};

inline std::vector<uint64_t> parse_sizes(const std::string& s) {  // "64K,1M,256M"
  std::vector<uint64_t> out;
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    std::string t = s.substr(i, j - i);
    uint64_t mul = 1;
    char c = t.empty() ? 0 : char(toupper(t.back()));
    if (c == 'K') mul = 1ULL << 10;
    if (c == 'M') mul = 1ULL << 20;
    if (c == 'G') mul = 1ULL << 30;
    if (mul != 1) t.pop_back();
    out.push_back(std::stoull(t) * mul);
    i = j + 1;
  }
  return out;
}

inline double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  double idx = p / 100.0 * double(v.size() - 1);
  size_t lo = size_t(idx), hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (idx - double(lo));
}

}  // namespace pdx
