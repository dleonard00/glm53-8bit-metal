#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RdmaContext RdmaContext;

// Dual-rail Apple Thunderbolt RDMA transport (2-node TP=2, rank 0 & rank 1).
// Uses native /usr/lib/librdma.dylib (libibverbs IBV_QPT_UC) matching Apple's JACCL protocol.
// Pre-registers 16 KiB page-aligned communication buffers (<= max_mr_size 15.6 MiB)
// that can also be zero-copy wrapped as MTLBuffers.

// Default slot 0 buffer size: 60 MiB (5 x 12 MiB sub-MRs within Apple's 15.625 MiB MR cap;
// covers B=4608 x 6144 BF16 = 54.00 MiB in 1 zero-copy Metal buffer -> 0 memcpy + 0 CPU NEON!).
// Ping-pong stream max (slots 0 & 1 simultaneously armed): 6 MiB (<= 3 MiB/rail posted RECV cap!).
#define RDMA_SLOT_BYTES       (60u * 1024u * 1024u)
#define RDMA_SLOT1_BYTES      (36u * 1024u * 1024u)
#define RDMA_STREAM_MAX_BYTES (6u * 1024u * 1024u)

// Maximum Thunderbolt RDMA rails (4x TB5 on dual M5 Ultra Mac Studios).
#define RDMA_MAX_RAILS 4

// Initialize 2-rank RDMA link over up to 2 Thunderbolt RDMA devices (e.g. "rdma_en13", "rdma_en4").
// dev1 may be NULL or "" for single-rail fallback.
// For rank 0: bind_or_peer_ip is bind IP (e.g. "192.168.0.1" or "0.0.0.0").
// For rank 1: bind_or_peer_ip is rank 0 IP (e.g. "192.168.0.1").
RdmaContext* rdma_init(int rank, int world_size,
                       const char* bind_or_peer_ip, uint16_t port,
                       const char* dev0, const char* dev1);

// Initialize 2-rank RDMA link over up to 4 Thunderbolt RDMA devices
// (e.g. "rdma_en13", "rdma_en4", "rdma_en3", "rdma_en2"). NULL/empty entries are skipped.
RdmaContext* rdma_init_rails(int rank, int world_size,
                             const char* bind_or_peer_ip, uint16_t port,
                             const char* dev0, const char* dev1,
                             const char* dev2, const char* dev3);

void rdma_destroy(RdmaContext* ctx);

int rdma_rank(const RdmaContext* ctx);
int rdma_num_rails(const RdmaContext* ctx);

// Direct pointers to 16 KiB page-aligned send/recv staging buffers (RDMA_SLOT_BYTES each)
// for zero-copy Metal wrapping via mm_buf_wrap_nocopy().
void* rdma_send_buf(RdmaContext* ctx);
void* rdma_recv_buf(RdmaContext* ctx);
void* rdma_send_buf_slot(RdmaContext* ctx, int slot);
void* rdma_recv_buf_slot(RdmaContext* ctx, int slot);
size_t rdma_slot_bytes(const RdmaContext* ctx);
size_t rdma_slot1_bytes(const RdmaContext* ctx);
size_t rdma_stream_max_bytes(const RdmaContext* ctx);

// Zero-copy waved exchange directly between send_slots[slot] <-> recv_slots[slot] (0 memcpy, 0 CPU NEON!)
int rdma_zc_exchange(RdmaContext* ctx, size_t nbytes);
int rdma_zc_exchange_slot(RdmaContext* ctx, int slot, size_t nbytes);

// Zero-Barrier Ping-Pong Streamed RDMA AllReduce (140 layers -> 1 initial barrier hidden behind GPU!)
int rdma_stream_begin(RdmaContext* ctx, size_t nbytes);
int rdma_stream_repost_recv(RdmaContext* ctx, int slot);
int rdma_stream_exchange_only(RdmaContext* ctx, int slot);
int rdma_stream_allreduce_sum_bf16(RdmaContext* ctx, int slot, uint16_t* out_ptr, size_t count);
int rdma_stream_allreduce_add_rmsnorm_bf16(RdmaContext* ctx, int slot,
                                           uint16_t* hidden_inout, const uint16_t* norm_w,
                                           uint16_t* norm_out, size_t B, size_t D, float eps,
                                           uint32_t out_row_start, uint32_t out_row_count);

// Synchronous barrier across both ranks (over RDMA).
int rdma_barrier(RdmaContext* ctx);

// Raw bidirectional exchange: sends `nbytes` from `send_ptr` to peer and receives
// `nbytes` from peer into `recv_ptr` simultaneously, striped across all active rails.
int rdma_exchange(RdmaContext* ctx, const void* send_ptr, void* recv_ptr, size_t nbytes);

// All-Reduce Sum (BF16: uint16_t IEEE bfloat16, FP32-accurate NEON accumulate).
// in_ptr and out_ptr may alias.
int rdma_allreduce_sum_bf16(RdmaContext* ctx, const uint16_t* in_ptr, uint16_t* out_ptr, size_t count);
// Fused zero-copy RDMA AllReduce + hidden += delta + RMSNorm in ARM64 NEON for small B (<= 8).
// Eliminates 140 GPU vec_add_rms_norm launches + 140 MTL4VisibilityOptionDevice barriers!
int rdma_allreduce_add_rmsnorm_bf16(RdmaContext* ctx, const uint16_t* partial_in,
                                    uint16_t* hidden_inout, const uint16_t* norm_w,
                                    uint16_t* norm_out, size_t B, size_t D, float eps,
                                    uint32_t out_row_start, uint32_t out_row_count);

// All-Reduce Sum (FP32, NEON vectorized). in_ptr and out_ptr may alias.
int rdma_allreduce_sum_f32(RdmaContext* ctx, const float* in_ptr, float* out_ptr, size_t count);

// All-Gather: each rank supplies `bytes_per_rank` at `in_ptr`; `out_ptr` receives
// [rank0_bytes, rank1_bytes] (2 * bytes_per_rank total).
int rdma_allgather(RdmaContext* ctx, const void* in_ptr, void* out_ptr, size_t bytes_per_rank);

// Row-interleaved BF16 All-Gather (P10-L2 POOLED_TP):
// Each rank supplies [num_rows, half_cols] BF16 at `in_ptr` (may alias ctx->send_buf for zero-copy!).
// `out_ptr` receives [num_rows, 2 * half_cols] BF16 with row b = [rank0_row_b, rank1_row_b].
int rdma_allgather_interleave_bf16(RdmaContext* ctx, const uint16_t* in_ptr, uint16_t* out_ptr,
                                   size_t num_rows, size_t half_cols);

// Broadcast `nbytes` from `root_rank` (0 or 1) to the other rank in `buf_ptr`.
int rdma_broadcast(RdmaContext* ctx, void* buf_ptr, size_t nbytes, int root_rank);

// Reliable blocking control broadcast from rank 0 to rank 1 over the TCP side-channel
// (0% idle CPU while rank 1 waits between HTTP requests).
int rdma_ctrl_broadcast(RdmaContext* ctx, void* buf_ptr, size_t nbytes);

#ifdef __cplusplus
}
#endif
