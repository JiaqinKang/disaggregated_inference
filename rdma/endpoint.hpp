// endpoint.hpp — one side of a multi-QP RC connection plus a registered pinned buffer.
//
// Handshake over TCP (client = data sender, server = data receiver):
//   client -> server : u32 nqps, QpWire[nqps], MrWire(client buffer)
//   server -> client : QpWire[nqps], MrWire(server buffer)
// Both then move their QPs INIT -> RTR -> RTS. The server pre-posts zero-length RECVs before RTR so
// WRITE_WITH_IMM never hits an empty receive queue. The TCP socket stays open as a control channel.
#pragma once
#include "common.hpp"

#include <cuda_runtime.h>

#include <functional>
#include <random>

namespace pdx {

#define PDX_CUDA(x)                                                                  \
  do {                                                                               \
    cudaError_t _e = (x);                                                            \
    PDX_CHECK(_e == cudaSuccess, "CUDA %s: %s", #x, cudaGetErrorString(_e));         \
  } while (0)

// Pinned host memory: cudaHostAlloc (page-locked, DMA-able by the GPU copy engines) then
// registered with the NIC. Same buffer is therefore reachable by both PCIe devices.
struct PinnedBuffer {
  void* ptr = nullptr;
  size_t bytes = 0;
  ibv_mr* mr = nullptr;
  void alloc(ibv_pd* pd, size_t n) {
    bytes = n;
    PDX_CUDA(cudaHostAlloc(&ptr, n, cudaHostAllocPortable));
    std::memset(ptr, 0, n);
    mr = ibv_reg_mr(pd, ptr, n, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    PDX_CHECK(mr, "ibv_reg_mr(%zu bytes): %s (check ulimit -l)", n, std::strerror(errno));
  }
  void free() {
    if (mr) ibv_dereg_mr(mr);
    if (ptr) cudaFreeHost(ptr);
    mr = nullptr;
    ptr = nullptr;
  }
};

struct Endpoint {
  std::string dev;
  int port = 1, gid_index = 5;
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* scq = nullptr;  // send completions
  ibv_cq* rcq = nullptr;  // recv completions (WRITE_WITH_IMM)
  std::vector<ibv_qp*> qps;
  int max_send_wr = 256, max_recv_wr = 1024;
  int tcp = -1;
  bool owns_pd = true;  // false when ctx/pd are shared (receiver keeps its arena MR across reconnects)
  MrWire remote{};  // peer's buffer

  void open(const std::string& device, int gid_idx, int nqps, int send_wr = 256, int recv_wr = 1024,
            ibv_context* ext_ctx = nullptr, ibv_pd* ext_pd = nullptr) {
    dev = device;
    gid_index = gid_idx;
    max_send_wr = send_wr;
    max_recv_wr = recv_wr;
    if (ext_pd) {
      ctx = ext_ctx;
      pd = ext_pd;
      owns_pd = false;
    } else {
      ctx = open_device(dev);
      pd = ibv_alloc_pd(ctx);
      PDX_CHECK(pd, "ibv_alloc_pd");
    }
    scq = ibv_create_cq(ctx, send_wr * nqps + 16, nullptr, nullptr, 0);
    rcq = ibv_create_cq(ctx, recv_wr * nqps + 16, nullptr, nullptr, 0);
    PDX_CHECK(scq && rcq, "ibv_create_cq: %s", std::strerror(errno));
    for (int i = 0; i < nqps; ++i) {
      ibv_qp* q = create_rc_qp(pd, scq, rcq, send_wr, recv_wr);
      qp_to_init(q, port);
      qps.push_back(q);
    }
  }

  std::vector<QpWire> my_wires(std::vector<uint32_t>& psns) {
    std::mt19937 rng{static_cast<uint32_t>(now_ns())};
    std::vector<QpWire> w;
    for (auto* q : qps) {
      uint32_t psn = rng() & 0xffffff;
      psns.push_back(psn);
      w.push_back(local_wire(ctx, q, port, gid_index, psn));
    }
    return w;
  }

  void finish(const std::vector<QpWire>& remote_w, const std::vector<uint32_t>& psns) {
    for (size_t i = 0; i < qps.size(); ++i) {
      qp_to_rtr(qps[i], port, gid_index, remote_w[i]);
      qp_to_rts(qps[i], psns[i]);
    }
  }

  // client side (sender of data)
  void connect(const std::string& host, int tcp_port, const MrWire& mine) {
    tcp = tcp_connect(host, tcp_port);
    tcp_recv_timeout(tcp, 10000);  // a stuck peer fails the handshake instead of hanging forever
    std::vector<uint32_t> psns;
    auto w = my_wires(psns);
    uint32_t n = uint32_t(qps.size());
    tcp_send_all(tcp, &n, 4);
    tcp_send_all(tcp, w.data(), sizeof(QpWire) * n);
    tcp_send_all(tcp, &mine, sizeof(mine));
    std::vector<QpWire> r(n);
    tcp_recv_all(tcp, r.data(), sizeof(QpWire) * n);
    tcp_recv_all(tcp, &remote, sizeof(remote));
    finish(r, psns);
    uint32_t ok = 0;
    tcp_recv_all(tcp, &ok, 4);  // server is RTR/RTS and has its RECVs posted
    PDX_CHECK(ok == 0x600DF00D, "bad handshake ack");
    tcp_recv_timeout(tcp, 0);
  }

  // server side (receiver of data). Opens QPs itself once it knows nqps from the client.
  void accept(int listen_fd, const std::string& device, int gid_idx, const std::function<MrWire()>& make_mr,
              int recv_per_qp, ibv_context* ext_ctx = nullptr, ibv_pd* ext_pd = nullptr) {
    tcp = tcp_accept(listen_fd);
    uint32_t n = 0;
    tcp_recv_all(tcp, &n, 4);
    PDX_CHECK(n >= 1 && n <= 64, "bad nqps %u", n);
    std::vector<QpWire> r(n);
    tcp_recv_all(tcp, r.data(), sizeof(QpWire) * n);
    tcp_recv_all(tcp, &remote, sizeof(remote));
    open(device, gid_idx, int(n), 64, recv_per_qp, ext_ctx, ext_pd);
    MrWire mine = make_mr();
    for (auto* q : qps)
      for (int i = 0; i < recv_per_qp; ++i) post_recv0(q, uint64_t(i));
    std::vector<uint32_t> psns;
    auto w = my_wires(psns);
    tcp_send_all(tcp, w.data(), sizeof(QpWire) * n);
    tcp_send_all(tcp, &mine, sizeof(mine));
    finish(r, psns);
    uint32_t ok = 0x600DF00D;
    tcp_send_all(tcp, &ok, 4);
  }

  void close() {
    for (auto* q : qps) ibv_destroy_qp(q);
    qps.clear();
    if (scq) ibv_destroy_cq(scq);
    if (rcq) ibv_destroy_cq(rcq);
    if (owns_pd && pd) ibv_dealloc_pd(pd);
    if (owns_pd && ctx) ibv_close_device(ctx);
    if (tcp >= 0) ::close(tcp);
    scq = rcq = nullptr;
    pd = nullptr;
    ctx = nullptr;
    tcp = -1;
  }
};

}  // namespace pdx
