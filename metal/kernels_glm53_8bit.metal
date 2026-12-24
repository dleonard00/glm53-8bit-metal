// ============================================================================
// kernels_glm53_4bit.metal — Bare-Metal Metal 4.1 + NAX Kernels for GLM-5.3-4bit
// GlmMoeDsaForCausalLM: 78L (3 Dense + 75 MoE 256E top-8), MLA (64H, 512+64),
// DSA Sparse Indexer (32H x 128, top-2048, full/shared), Uniform MLX Q4 g64, MTP
// ============================================================================
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// 1. Utility, Embeddings (MLX Q4 g64), Norms, and Fused Residual+RMSNorm
// ============================================================================

struct FirstTouchParams {
    uint64_t num_u64;
    uint32_t num_pages;
    uint32_t num_tgs;
};

kernel void first_touch_stripe(
    device uint64_t* buf         [[buffer(0)]],
    constant FirstTouchParams& p [[buffer(1)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint tile = stripe_tile_id(tgid, p.num_tgs);
    uint page = tile * 256u + tid;
    if (page >= p.num_pages) return;
    uint64_t idx = (uint64_t)page * 2048ull;
    if (idx < p.num_u64) buf[idx] = 0ull;
}

struct EmbedParams { uint32_t B, H; };
kernel void embed_gather_mlx4(
    device const int32_t* tok_ids [[buffer(0)]],
    device const uint32_t* W      [[buffer(1)]], // [V, H/8]
    device const bfloat* S        [[buffer(2)]], // [V, H/64]
    device const bfloat* B_bias   [[buffer(3)]], // [V, H/64]
    device bfloat* out            [[buffer(4)]], // [B, H]
    constant EmbedParams& p       [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint64_t tok = (uint64_t)(uint32_t)tok_ids[tgid];
    uint kw = p.H >> 3;
    uint kg = p.H >> 6;
    device const uint32_t* wr = W + tok * kw;
    device const bfloat* sr = S + tok * kg;
    device const bfloat* br = B_bias + tok * kg;
    device bfloat4* dst = (device bfloat4*)(out + (uint64_t)tgid * p.H);
    for (uint i = tid; i < kw; i += 256u) {
        uint g = i >> 3;
        float sc = (float)sr[g];
        float bi = (float)br[g];
        uchar4 bytes = as_type<uchar4>(wr[i]);
        float4 w0 = float4(half4(U4_PAIR_H[bytes.x], U4_PAIR_H[bytes.y]));
        float4 w1 = float4(half4(U4_PAIR_H[bytes.z], U4_PAIR_H[bytes.w]));
        dst[i * 2u + 0u] = bfloat4(fma(w0, sc, bi));
        dst[i * 2u + 1u] = bfloat4(fma(w1, sc, bi));
    }
}

struct RmsNormParams { uint32_t B, D; float eps; };

kernel void rms_norm_bf16(
    device const bfloat* x    [[buffer(0)]],
    device const bfloat* w    [[buffer(1)]],
    device bfloat* y          [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    device const bfloat4* xp = (device const bfloat4*)(x + (uint64_t)tgid * p.D);
    device const bfloat4* wp = (device const bfloat4*)w;
    device bfloat4* yp = (device bfloat4*)(y + (uint64_t)tgid * p.D);
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.D + p.eps);
    for (uint i = tid; i < D4; i += 256u) {
        yp[i] = bfloat4(float4(xp[i]) * inv * float4(wp[i]));
    }
}

// Fused residual add + RMSNorm: h[b] += r[b]; y[b] = rms_norm(h[b], w, eps)
// Grid = (B), TG = (256)
kernel void add_rms_norm_bf16(
    device bfloat* h          [[buffer(0)]],
    device const bfloat* r    [[buffer(1)]],
    device const bfloat* w    [[buffer(2)]],
    device bfloat* y          [[buffer(3)]],
    constant RmsNormParams& p [[buffer(4)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    device bfloat4* hp = (device bfloat4*)(h + (uint64_t)tgid * p.D);
    device const bfloat4* rp = (device const bfloat4*)(r + (uint64_t)tgid * p.D);
    device const bfloat4* wp = (device const bfloat4*)w;
    device bfloat4* yp = (device bfloat4*)(y + (uint64_t)tgid * p.D);
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        bfloat4 sum_bf = bfloat4(float4(hp[i]) + float4(rp[i]));
        hp[i] = sum_bf;
        float4 vf = float4(sum_bf);
        ss += dot(vf, vf);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.D + p.eps);
    for (uint i = tid; i < D4; i += 256u) {
        yp[i] = bfloat4(float4(hp[i]) * inv * float4(wp[i]));
    }
}

struct ElemParams { uint32_t n; };
kernel void vec_add_bf16(
    device bfloat* dst       [[buffer(0)]],
    device const bfloat* src [[buffer(1)]],
    constant ElemParams& p   [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i >= p.n) return;
    float4 a = float4(*(device const bfloat4*)(dst + i));
    float4 b = float4(*(device const bfloat4*)(src + i));
    *(device bfloat4*)(dst + i) = bfloat4(a + b);
}

// SwiGLU over fused [B, 2*I] buffer (first I = gate, second I = up) -> [B, I]
struct SwigluFusedParams { uint32_t B, I; };
kernel void swiglu_fused_bf16(
    device const bfloat* gu [[buffer(0)]], // [B, 2*I]
    device bfloat* out      [[buffer(1)]], // [B, I]
    constant SwigluFusedParams& p [[buffer(2)]],
    uint2 gid               [[thread_position_in_grid]]
) {
    uint i = gid.x * 4u;
    uint b = gid.y;
    if (b >= p.B || i >= p.I) return;
    device const bfloat* row = gu + (uint64_t)b * (2u * p.I);
    float4 gv = float4(*(device const bfloat4*)(row + i));
    float4 uv = float4(*(device const bfloat4*)(row + p.I + i));
    *(device bfloat4*)(out + (uint64_t)b * p.I + i) = bfloat4(float4(
        silu_f32(gv.x) * uv.x, silu_f32(gv.y) * uv.y,
        silu_f32(gv.z) * uv.z, silu_f32(gv.w) * uv.w));
}

// MTP input prep: out[r, 0..H-1] = rms_norm(embed(tok[r]), enorm), out[r, H..2H-1] = rms_norm(h[r], hnorm)
// Grid = (R), TG = (256)
struct MtpPrepParams { uint32_t R, H; float eps; };
kernel void mtp_norm_concat_mlx4(
    device const int32_t* tok_ids [[buffer(0)]],
    device const uint32_t* W_emb  [[buffer(1)]],
    device const bfloat* S_emb    [[buffer(2)]],
    device const bfloat* B_emb    [[buffer(3)]],
    device const bfloat* h_in     [[buffer(4)]], // [R, H]
    device const bfloat* w_emb_n  [[buffer(5)]], // [H]
    device const bfloat* w_hid_n  [[buffer(6)]], // [H]
    device bfloat* out_2h         [[buffer(7)]], // [R, 2*H]
    constant MtpPrepParams& p     [[buffer(8)]],
    uint r                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    threadgroup float sbuf[8];
    uint64_t tok = (uint64_t)(uint32_t)tok_ids[r];
    uint kw = p.H >> 3;
    uint kg = p.H >> 6;
    device const uint32_t* wr = W_emb + tok * kw;
    device const bfloat* sr = S_emb + tok * kg;
    device const bfloat* br = B_emb + tok * kg;
    device bfloat4* dst_e = (device bfloat4*)(out_2h + (uint64_t)r * (2u * p.H));

    // Pass 1: dequant embed[tok] into dst_e temporarily & accumulate sum of squares
    float sse = 0.0f;
    for (uint i = tid; i < kw; i += 256u) {
        uint g = i >> 3;
        float sc = (float)sr[g];
        float bi = (float)br[g];
        uchar4 eb = as_type<uchar4>(wr[i]);
        bfloat4 b0 = bfloat4(fma(float4(half4(U4_PAIR_H[eb.x], U4_PAIR_H[eb.y])), sc, bi));
        bfloat4 b1 = bfloat4(fma(float4(half4(U4_PAIR_H[eb.z], U4_PAIR_H[eb.w])), sc, bi));
        dst_e[i * 2u + 0u] = b0;
        dst_e[i * 2u + 1u] = b1;
        float4 f0 = float4(b0), f1 = float4(b1);
        sse += dot(f0, f0) + dot(f1, f1);
    }
    sse = block_sum<256>(sse, sbuf, lane, sg);
    float inv_e = metal::precise::rsqrt(sse / (float)p.H + p.eps);
    uint H4 = p.H >> 2;
    device const bfloat4* wen = (device const bfloat4*)w_emb_n;
    for (uint i = tid; i < H4; i += 256u) {
        dst_e[i] = bfloat4(float4(dst_e[i]) * inv_e * float4(wen[i]));
    }

    // Pass 2: RMSNorm h_in[r] -> dst_h
    device const bfloat4* hp = (device const bfloat4*)(h_in + (uint64_t)r * p.H);
    device const bfloat4* whn = (device const bfloat4*)w_hid_n;
    device bfloat4* dst_h = (device bfloat4*)(out_2h + (uint64_t)r * (2u * p.H) + p.H);
    float ssh = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = float4(hp[i]);
        ssh += dot(v, v);
    }
    ssh = block_sum<256>(ssh, sbuf, lane, sg);
    float inv_h = metal::precise::rsqrt(ssh / (float)p.H + p.eps);
    for (uint i = tid; i < H4; i += 256u) {
        dst_h[i] = bfloat4(float4(hp[i]) * inv_h * float4(whn[i]));
    }
}

// ============================================================================
// 2. Native MLX Affine Q4_g64 GEMV (B=1 half4 980-1003 GB/s & B=2..8) & NAX GEMM
// ============================================================================

struct MlxParams { uint32_t M, N, K, flags; }; // flags: bit0=out_bf16, bit1=add_aux

// High-BW B=1 MLX4 g64 GEMV: 4 rows/SG (16 rows/TG), half4 2x ALU + dual-die stripe
// Grid = (ceil(N/16), 1), TG = (128)
kernel void gemv_mlx4_b1_g64(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 15u) >> 4;
    uint rb = stripe_tile_id(tgid, num_tiles) * 16u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    device const uint32_t* w0p = W + (uint64_t)r0 * kw, *w1p = W + (uint64_t)r1 * kw;
    device const uint32_t* w2p = W + (uint64_t)r2 * kw, *w3p = W + (uint64_t)r3 * kw;
    device const bfloat*   s0p = S + (uint64_t)r0 * kg, *s1p = S + (uint64_t)r1 * kg;
    device const bfloat*   s2p = S + (uint64_t)r2 * kg, *s3p = S + (uint64_t)r3 * kg;
    device const bfloat*   b0p = B + (uint64_t)r0 * kg, *b1p = B + (uint64_t)r1 * kg;
    device const bfloat*   b2p = B + (uint64_t)r2 * kg, *b3p = B + (uint64_t)r3 * kg;

    uint sub_g = lane >> 2; // 0..7 (4 lanes/group of 64 -> 16 elems/lane!)
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        ulong2 xr0 = *(device const ulong2*)(X + col);
        ulong2 xr1 = *(device const ulong2*)(X + col + 8u);
        half4 x0 = half4(as_type<bfloat4>(xr0.x)), x1 = half4(as_type<bfloat4>(xr0.y));
        half4 x2 = half4(as_type<bfloat4>(xr1.x)), x3 = half4(as_type<bfloat4>(xr1.y));
        half4 xe0 = half4(x0.x, x0.z, x1.x, x1.z), xo0 = half4(x0.y, x0.w, x1.y, x1.w);
        half4 xe1 = half4(x2.x, x2.z, x3.x, x3.z), xo1 = half4(x2.y, x2.w, x3.y, x3.w);
        half4 xs = (xe0 + xo0) + (xe1 + xo1);
        float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);

        uint ko = col >> 3;
        uint2 q0 = *(device const uint2*)(w0p + ko);
        uint2 q1 = *(device const uint2*)(w1p + ko);
        uint2 q2 = *(device const uint2*)(w2p + ko);
        uint2 q3 = *(device const uint2*)(w3p + ko);

        float d0 = ((float)dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float d1 = ((float)dot(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float d2 = ((float)dot(half4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q2.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q2.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float d3 = ((float)dot(half4(as_type<uchar4>(q3.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q3.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q3.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q3.y >> 4) & 0x0F0F0F0Fu)), xo1));

        a0 = fma(d0, (float)s0p[g], fma(sx, (float)b0p[g], a0));
        a1 = fma(d1, (float)s1p[g], fma(sx, (float)b1p[g], a1));
        a2 = fma(d2, (float)s2p[g], fma(sx, (float)b2p[g], a2));
        a3 = fma(d3, (float)s3p[g], fma(sx, (float)b3p[g], a3));
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1), o2 = simd_sum(a2), o3 = simd_sum(a3);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    if (lane == 0u) {
        if (add_r) { o0 += (float)aux[r0]; if (rb+1u<p.N) o1 += (float)aux[r1]; if (rb+2u<p.N) o2 += (float)aux[r2]; if (rb+3u<p.N) o3 += (float)aux[r3]; }
        if (is_bf) {
            ((device bfloat*)Y)[r0] = (bfloat)o0;
            if (rb+1u<p.N) ((device bfloat*)Y)[r1] = (bfloat)o1;
            if (rb+2u<p.N) ((device bfloat*)Y)[r2] = (bfloat)o2;
            if (rb+3u<p.N) ((device bfloat*)Y)[r3] = (bfloat)o3;
        } else {
            ((device float*)Y)[r0] = o0;
            if (rb+1u<p.N) ((device float*)Y)[r1] = o1;
            if (rb+2u<p.N) ((device float*)Y)[r2] = o2;
            if (rb+3u<p.N) ((device float*)Y)[r3] = o3;
        }
    }
}

template <uint NB>
inline void gemv_mlx4_mb_1r(
    device const bfloat* X,
    device const uint32_t* wr, device const bfloat* sr, device const bfloat* br,
    device const bfloat* aux, device void* Y,
    uint b0, uint r, constant MlxParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;

    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6;
        float sc = (float)sr[g];
        float bi = (float)br[g];
        uint2 q = *(device const uint2*)(wr + (k >> 3));
        half4 we0 = half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu));
        half4 wo0 = half4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu));
        half4 we1 = half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu));
        half4 wo1 = half4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            float tv = ((float)dot(we0, xe0) + (float)dot(wo0, xo0)) + ((float)dot(we1, xe1) + (float)dot(wo1, xo1));
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            a[i] = fma(tv, sc, fma(sx, bi, a[i]));
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_mlx4_mb(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    device const uint32_t* wr = W + (uint64_t)r * kw;
    device const bfloat*   sr = S + (uint64_t)r * kg;
    device const bfloat*   br = B + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_mlx4_mb_1r<1u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_mlx4_mb_1r<2u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_mlx4_mb_1r<3u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_mlx4_mb_1r<4u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_mlx4_mb_1r<5u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_mlx4_mb_1r<6u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_mlx4_mb_1r<7u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        default: gemv_mlx4_mb_1r<8u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
    }
}

// High-ILP 2-row/SG MLX4 g64 GEMV for B=2..4 (MTP verify & c4 AR!): 8 rows/TG, zero register spill!
// Grid = (ceil(N/8), 1), TG = (128)
template <uint NB>
inline void gemv_mlx4_mb_2r_impl(
    device const bfloat* X,
    device const uint32_t* w0p, device const bfloat* s0p, device const bfloat* b0p,
    device const uint32_t* w1p, device const bfloat* s1p, device const bfloat* b1p,
    device const bfloat* aux, device void* Y,
    uint r0, uint r1, bool has_r1, constant MlxParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6, ko = k >> 3;
        float sc0 = (float)s0p[g], bi0 = (float)b0p[g];
        float sc1 = (float)s1p[g], bi1 = (float)b1p[g];
        uint2 q0 = *(device const uint2*)(w0p + ko);
        uint2 q1 = *(device const uint2*)(w1p + ko);
        half4 we0a = half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), wo0a = half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu));
        half4 we0b = half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), wo0b = half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu));
        half4 we1a = half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), wo1a = half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu));
        half4 we1b = half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), wo1b = half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)i * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            float d0 = ((float)dot(we0a, xe0) + (float)dot(wo0a, xo0)) + ((float)dot(we0b, xe1) + (float)dot(wo0b, xo1));
            float d1 = ((float)dot(we1a, xe0) + (float)dot(wo1a, xo0)) + ((float)dot(we1b, xe1) + (float)dot(wo1b, xo1));
            a0[i] = fma(d0, sc0, fma(sx, bi0, a0[i]));
            a1[i] = fma(d1, sc1, fma(sx, bi1, a1[i]));
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t idx0 = (uint64_t)i * p.N + r0;
            if (add_r) o0 += (float)aux[idx0];
            if (is_bf) ((device bfloat*)Y)[idx0] = (bfloat)o0;
            else       ((device float*)Y)[idx0]  = o0;
            if (has_r1) {
                uint64_t idx1 = (uint64_t)i * p.N + r1;
                if (add_r) o1 += (float)aux[idx1];
                if (is_bf) ((device bfloat*)Y)[idx1] = (bfloat)o1;
                else       ((device float*)Y)[idx1]  = o1;
            }
        }
    }
}

kernel void gemv_mlx4_mb_2r(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (r0 >= p.N) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    device const uint32_t* w0p = W + (uint64_t)r0 * kw, *w1p = W + (uint64_t)r1 * kw;
    device const bfloat*   s0p = S + (uint64_t)r0 * kg, *s1p = S + (uint64_t)r1 * kg;
    device const bfloat*   b0p = B + (uint64_t)r0 * kg, *b1p = B + (uint64_t)r1 * kg;
    switch (p.M) {
        case 2u: gemv_mlx4_mb_2r_impl<2u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 3u: gemv_mlx4_mb_2r_impl<3u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        default: gemv_mlx4_mb_2r_impl<4u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
    }
}

// Separate kernel for M=5..12 so M=2..4 keeps minimal register pressure & max occupancy on Apple GPU!
kernel void gemv_mlx4_mb_2r_hi(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (r0 >= p.N) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    device const uint32_t* w0p = W + (uint64_t)r0 * kw, *w1p = W + (uint64_t)r1 * kw;
    device const bfloat*   s0p = S + (uint64_t)r0 * kg, *s1p = S + (uint64_t)r1 * kg;
    device const bfloat*   b0p = B + (uint64_t)r0 * kg, *b1p = B + (uint64_t)r1 * kg;
    switch (p.M) {
        case 5u:  gemv_mlx4_mb_2r_impl<5u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 6u:  gemv_mlx4_mb_2r_impl<6u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 7u:  gemv_mlx4_mb_2r_impl<7u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 8u:  gemv_mlx4_mb_2r_impl<8u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 9u:  gemv_mlx4_mb_2r_impl<9u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 10u: gemv_mlx4_mb_2r_impl<10u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 11u: gemv_mlx4_mb_2r_impl<11u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        default:  gemv_mlx4_mb_2r_impl<12u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
    }
}

// Double-buffered on-the-fly MLX4 g64 -> BF16 -> Metal 4.1 NAX GEMM
template <int BM>
inline void gemm_mlx4_nax_impl(
    device bfloat* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant MlxParams& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;
    uint c_off = (tid & 1u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u);
            unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
            unpack_u4_8_to_bf4(q.z, sc, bi, dst + 4u);
            unpack_u4_8_to_bf4(q.w, sc, bi, dst + 6u);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx4_nax_m32(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx4_nax_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

kernel void gemm_mlx4_nax_m64(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx4_nax_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

kernel void gemm_mlx4_nax_m128(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx4_nax_impl<128>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

// ============================================================================
// 3. MLA-DSA Attention + Interleaved RoPE + Sparse Indexer (64H, 512+64, top-2048)
// ============================================================================

struct MlaPrepParams {
    uint32_t B;
    uint32_t x_stride;    // 2624 (shared) or 2784 (full)
    uint32_t kv_stride;   // max_ctx * 576 per stream slot
    uint32_t idx_stride;  // max_ctx * 128 per stream slot
    uint32_t has_indexer;
    float mla_eps;        // 1e-6
};

// Fused MLA prep:
//   1. RMSNorm(x_proj[b, 0..2047], q_a_norm, 1e-6) -> qr[b, 0..2047]
//   2. RMSNorm(x_proj[b, 2048..2559], kv_a_norm, 1e-6) -> kv_cache[slot, pos, 0..511]
//   3. Paired RoPE(x_proj[b, 2560..2623], pos) -> kv_cache[slot, pos, 512..575]
//   4. If has_indexer: LayerNorm(x_proj[b, 2624..2751], k_norm_w/b, 1e-6) + Paired RoPE(0..63) -> idx_k_cache[slot, pos, 0..127]
// Grid = (B), TG = (256)
kernel void mla_prep_kv_idx_write(
    device const bfloat* x_proj      [[buffer(0)]], // [B, x_stride]
    device const bfloat* q_a_norm    [[buffer(1)]], // [2048]
    device const bfloat* kv_a_norm   [[buffer(2)]], // [512]
    device const bfloat* idx_kn_w    [[buffer(3)]], // [128] (or dummy)
    device const bfloat* idx_kn_b    [[buffer(4)]], // [128] (or dummy)
    device const float* inv_freq     [[buffer(5)]], // [32]
    device const uint32_t* pos_ids   [[buffer(6)]], // [B]
    device const uint32_t* slot_ids  [[buffer(7)]], // [B]
    device bfloat* qr_out            [[buffer(8)]], // [B, 2048]
    device bfloat* kv_cache          [[buffer(9)]], // [n_slots, max_ctx, 576]
    device bfloat* idx_k_cache       [[buffer(10)]],// [n_slots, max_ctx, 128]
    constant MlaPrepParams& p        [[buffer(11)]],
    uint b                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (b >= p.B) return;
    threadgroup float sbuf[8];
    uint pos = pos_ids[b];
    uint slot = slot_ids[b];
    device const bfloat* xp = x_proj + (uint64_t)b * p.x_stride;

    // 1. q_a_layernorm (2048 dims, 8 elems/thread)
    float ss_q = 0.0f;
    device const bfloat4* q_in4 = (device const bfloat4*)xp;
    device const bfloat4* q_nw4 = (device const bfloat4*)q_a_norm;
    device bfloat4* q_out4 = (device bfloat4*)(qr_out + (uint64_t)b * 2048u);
    float4 qv0 = float4(q_in4[tid * 2u + 0u]);
    float4 qv1 = float4(q_in4[tid * 2u + 1u]);
    ss_q = block_sum<256>(dot(qv0, qv0) + dot(qv1, qv1), sbuf, lane, sg);
    float inv_q = metal::precise::rsqrt(ss_q / 2048.0f + p.mla_eps);
    q_out4[tid * 2u + 0u] = bfloat4(qv0 * inv_q * float4(q_nw4[tid * 2u + 0u]));
    q_out4[tid * 2u + 1u] = bfloat4(qv1 * inv_q * float4(q_nw4[tid * 2u + 1u]));

    // 2. kv_a_layernorm (512 dims, 2 elems/thread) -> kv_cache[slot, pos, 0..511]
    device const bfloat* c_kv = xp + 2048u;
    float k0 = (float)c_kv[tid * 2u + 0u];
    float k1 = (float)c_kv[tid * 2u + 1u];
    float ss_kv = block_sum<256>(k0 * k0 + k1 * k1, sbuf, lane, sg);
    float inv_kv = metal::precise::rsqrt(ss_kv / 512.0f + p.mla_eps);
    device bfloat* kv_dst = kv_cache + (uint64_t)slot * p.kv_stride + (uint64_t)pos * 576u;
    kv_dst[tid * 2u + 0u] = (bfloat)(k0 * inv_kv * (float)kv_a_norm[tid * 2u + 0u]);
    kv_dst[tid * 2u + 1u] = (bfloat)(k1 * inv_kv * (float)kv_a_norm[tid * 2u + 1u]);

    // 3. k_pe paired RoPE (64 dims -> 32 pairs on threads 0..31)
    if (tid < 32u) {
        device const bfloat* kp = xp + 2560u;
        float x0 = (float)kp[tid * 2u + 0u];
        float x1 = (float)kp[tid * 2u + 1u];
        float ang = (float)pos * inv_freq[tid];
        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        kv_dst[512u + tid * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
        kv_dst[512u + tid * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
    }

    // 4. Indexer k_norm LayerNorm (128 dims) + paired RoPE on first 64 dims
    if (p.has_indexer) {
        threadgroup float ik_tmp[128];
        float val = (tid < 128u) ? (float)xp[2624u + tid] : 0.0f;
        float mean = block_sum<256>(val, sbuf, lane, sg) / 128.0f;
        float diff = (tid < 128u) ? (val - mean) : 0.0f;
        float var = block_sum<256>(diff * diff, sbuf, lane, sg) / 128.0f;
        if (tid < 128u) {
            float kn = diff * metal::precise::rsqrt(var + p.mla_eps) * (float)idx_kn_w[tid] + (float)idx_kn_b[tid];
            ik_tmp[tid] = (float)(bfloat)kn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* ik_dst = idx_k_cache + (uint64_t)slot * p.idx_stride + (uint64_t)pos * 128u;
        if (tid < 32u) {
            float x0 = ik_tmp[tid * 2u + 0u];
            float x1 = ik_tmp[tid * 2u + 1u];
            float ang = (float)pos * inv_freq[tid];
            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
            ik_dst[tid * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
            ik_dst[tid * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
        } else if (tid >= 64u && tid < 128u) {
            ik_dst[tid] = (bfloat)ik_tmp[tid];
        }
    }
}

// Fused per-head Q4 embed_q ([64, 512, 192] @ q_nope[b, h, 192]) + paired RoPE(q_pe[b, h, 64]) -> q_lat[b, 64, 576]
// Grid = (64 * 8 = 512, ceil(B/8)), TG = (128) (4 SGs * 16 rows = 64 rows/TG, 8 TGs/head = 512!)
struct MlaHeadProjParams { uint32_t B; };
kernel void mla_absorb_q_rope_mlx4(
    device const bfloat* Q         [[buffer(0)]], // [B, 64, 256] (192 nope + 64 pe)
    device const uint32_t* W       [[buffer(1)]], // [64, 512, 24] U32 (192 / 8 = 24)
    device const bfloat* S         [[buffer(2)]], // [64, 512, 3] BF16 (192 / 64 = 3)
    device const bfloat* B_bias    [[buffer(3)]], // [64, 512, 3] BF16
    device const float* inv_freq   [[buffer(4)]], // [32]
    device const uint32_t* pos_ids [[buffer(5)]], // [B]
    device bfloat* q_lat           [[buffer(6)]], // [B, 64, 576]
    constant MlaHeadProjParams& p  [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x >> 3;
    uint tile = tgid.x & 7u;
    uint b0 = tgid.y * 8u;
    if (h >= 64u || b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);

    // Load q_nope[b0..b0+nb-1, h, 0..191] into threadgroup BF16
    threadgroup bfloat smQ[8][192];
    for (uint i = 0u; i < nb; ++i) {
        device const bfloat* qh = Q + ((uint64_t)(b0 + i) * 64u + h) * 256u;
        if (tid < 96u) {
            smQ[i][tid * 2u + 0u] = qh[tid * 2u + 0u];
            smQ[i][tid * 2u + 1u] = qh[tid * 2u + 1u];
        }
        // Tile 0 also rotates q_pe[64] directly into q_lat[b, h, 512..575]!
        if (tile == 0u && tid < 32u) {
            float x0 = (float)qh[192u + tid * 2u + 0u];
            float x1 = (float)qh[192u + tid * 2u + 1u];
            float ang = (float)pos_ids[b0 + i] * inv_freq[tid];
            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
            device bfloat* dst_pe = q_lat + ((uint64_t)(b0 + i) * 64u + h) * 576u + 512u;
            dst_pe[tid * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
            dst_pe[tid * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 192 = 3 groups of 64. Use 24 active lanes (lanes 0..23 -> 8 elems each = 192; lanes 24..31 contribute 0!)
    bool active = (lane < 24u);
    uint g = min(lane >> 3, 2u);     // 0, 1, 2
    uint col = active ? (lane * 8u) : 0u;
    uint r_start = tile * 64u + sg * 16u;

    device const uint32_t* wh = W + (uint64_t)h * 512u * 24u;
    device const bfloat*   sh = S + (uint64_t)h * 512u * 3u;
    device const bfloat*   bh = B_bias + (uint64_t)h * 512u * 3u;

    for (uint rr = 0u; rr < 16u; ++rr) {
        uint r = r_start + rr;
        float sc = active ? (float)sh[(uint64_t)r * 3u + g] : 0.0f;
        float bi = active ? (float)bh[(uint64_t)r * 3u + g] : 0.0f;
        uint q32 = active ? wh[(uint64_t)r * 24u + lane] : 0u;
        half4 we = half4(as_type<uchar4>(q32 & 0x0F0F0F0Fu));
        half4 wo = half4(as_type<uchar4>((q32 >> 4) & 0x0F0F0F0Fu));
        for (uint i = 0u; i < nb; ++i) {
            float acc = 0.0f;
            if (active) {
                half4 x0 = half4(*(threadgroup const bfloat4*)&smQ[i][col]);
                half4 x1 = half4(*(threadgroup const bfloat4*)&smQ[i][col + 4u]);
                half4 xe = half4(x0.x, x0.z, x1.x, x1.z);
                half4 xo = half4(x0.y, x0.w, x1.y, x1.w);
                half4 xs = xe + xo;
                float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
                float tv = (float)dot(we, xe) + (float)dot(wo, xo);
                acc = fma(tv, sc, sx * bi);
            }
            float o = simd_sum(acc);
            if (lane == 0u) q_lat[((uint64_t)(b0 + i) * 64u + h) * 576u + r] = (bfloat)o;
        }
    }
}

// Per-head Q4 unembed_out: out[b, 64, 256] = unembed_out[64, 256, 512] @ o_lat[b, 64, 512]
// Grid = (64 * 4 = 256, ceil(B/8)), TG = (128) (4 SGs * 16 rows = 64 rows/TG, 4 TGs/head = 256!)
kernel void mla_unembed_out_mlx4(
    device const bfloat* o_lat     [[buffer(0)]], // [B, 64, 512]
    device const uint32_t* W       [[buffer(1)]], // [64, 256, 64] U32 (512 / 8 = 64)
    device const bfloat* S         [[buffer(2)]], // [64, 256, 8] BF16 (512 / 64 = 8)
    device const bfloat* B_bias    [[buffer(3)]], // [64, 256, 8] BF16
    device bfloat* out             [[buffer(4)]], // [B, 64, 256]
    constant MlaHeadProjParams& p  [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x >> 2;
    uint tile = tgid.x & 3u;
    uint b0 = tgid.y * 8u;
    if (h >= 64u || b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);

    threadgroup bfloat smO[8][512];
    for (uint i = 0u; i < nb; ++i) {
        device const bfloat* oh = o_lat + ((uint64_t)(b0 + i) * 64u + h) * 512u;
        *(threadgroup bfloat4*)&smO[i][tid * 4u] = *(device const bfloat4*)(oh + tid * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32 lanes * 16 elems = 512 elems in ONE pass! Group g = lane >> 2 (0..7)
    uint col = lane * 16u;
    uint g = lane >> 2;
    uint ko = col >> 3;
    uint r_start = tile * 64u + sg * 16u;

    device const uint32_t* wh = W + (uint64_t)h * 256u * 64u;
    device const bfloat*   sh = S + (uint64_t)h * 256u * 8u;
    device const bfloat*   bh = B_bias + (uint64_t)h * 256u * 8u;

    for (uint rr = 0u; rr < 16u; ++rr) {
        uint r = r_start + rr;
        float sc = (float)sh[(uint64_t)r * 8u + g];
        float bi = (float)bh[(uint64_t)r * 8u + g];
        uint2 q = *(device const uint2*)(wh + (uint64_t)r * 64u + ko);
        half4 we0 = half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu));
        half4 wo0 = half4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu));
        half4 we1 = half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu));
        half4 wo1 = half4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu));
        for (uint i = 0u; i < nb; ++i) {
            ulong2 xr0 = *(threadgroup const ulong2*)&smO[i][col];
            ulong2 xr1 = *(threadgroup const ulong2*)&smO[i][col + 8u];
            half4 hx0 = half4(as_type<bfloat4>(xr0.x)), hx1 = half4(as_type<bfloat4>(xr0.y));
            half4 hx2 = half4(as_type<bfloat4>(xr1.x)), hx3 = half4(as_type<bfloat4>(xr1.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            float tv = ((float)dot(we0, xe0) + (float)dot(wo0, xo0)) + ((float)dot(we1, xe1) + (float)dot(wo1, xo1));
            float o = simd_sum(fma(tv, sc, sx * bi));
            if (lane == 0u) out[((uint64_t)(b0 + i) * 64u + h) * 256u + r] = (bfloat)o;
        }
    }
}

// Paired RoPE on first 64 dims of indexer Q [B, 32, 128] in-place
// Grid = (32, B), TG = (32)
kernel void mla_index_q_rope(
    device bfloat* iq              [[buffer(0)]], // [B, 32, 128]
    device const float* inv_freq   [[buffer(1)]], // [32]
    device const uint32_t* pos_ids [[buffer(2)]], // [B]
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    uint pos = pos_ids[b];
    device bfloat* qh = iq + ((uint64_t)b * 32u + h) * 128u;
    float x0 = (float)qh[tid * 2u + 0u];
    float x1 = (float)qh[tid * 2u + 1u];
    float ang = (float)pos * inv_freq[tid];
    float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
    qh[tid * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
    qh[tid * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
}

struct IdxScoreParams {
    uint32_t B;
    uint32_t row_off;
    uint32_t x_stride;     // 2784 (4-bit MTP) or 160 (8-bit target idx_x)
    uint32_t idx_stride;   // max_ctx * 128
    uint32_t score_stride; // max_ctx
    uint32_t iw_offset;    // 2752 (4-bit MTP) or 128 (8-bit target idx_x)
    float wscale;          // (32^-0.5) * (128^-0.5) = 1/64
};

// NAX-accelerated Indexer Scoring (offset-aware for 512-row sub-blocks on B=2048!)
// Grid = (ceil(max_vis / 64), B_blk), TG = (128)
kernel void mla_index_score_nax(
    device bfloat* iq               [[buffer(0)]], // [B_tot, 32, 128]
    device const bfloat* x_proj     [[buffer(1)]], // [B_tot, x_stride] (iw at +2752)
    device bfloat* idx_k_cache      [[buffer(2)]], // [n_slots, max_ctx, 128]
    device const uint32_t* pos_ids  [[buffer(3)]], // [B_tot]
    device const uint32_t* slot_ids [[buffer(4)]], // [B_tot]
    device float* scores            [[buffer(5)]], // [B_blk, score_stride]
    constant IdxScoreParams& p      [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint b_loc = tgid.y;
    if (b_loc >= p.B) return;
    uint b = p.row_off + b_loc;
    uint pos = pos_ids[b];
    uint k0 = tgid.x * 64u;
    if (k0 > pos) return;
    uint slot = slot_ids[b];
    uint k_cnt = min(64u, pos + 1u - k0);

    device bfloat* qb = iq + (uint64_t)b * 32u * 128u;
    device bfloat* kb = idx_k_cache + (uint64_t)slot * p.idx_stride + (uint64_t)k0 * 128u;
    device const bfloat* wb = x_proj + (uint64_t)b * p.x_stride + p.iw_offset;

    threadgroup float smW[32];
    if (tid < 32u) smW[tid] = (float)wb[tid] * p.wscale;
    threadgroup float smS[32 * 64]; // 8 KB
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qb, extents<int32_t, 128, 32>());
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(kb, dextents<int32_t, 2>(128, (int32_t)k_cnt));
    constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cS = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    op.run(tQ, tK, cS);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint ki = (uint)idx[0]; // 0..63
            uint hi = (uint)idx[1]; // 0..31
            if (ki < 64u && hi < 32u) {
                smS[ki * 32u + hi] = max(cS[i], 0.0f) * smW[hi];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < k_cnt) {
        float acc = 0.0f;
        uint base = tid * 32u;
        for (uint h = 0u; h < 32u; ++h) acc += smS[base + h];
        scores[(uint64_t)b_loc * p.score_stride + k0 + tid] = acc;
    }
}

inline uint float_to_order_key(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

struct IdxTopkParams {
    uint32_t B;
    uint32_t row_off;
    uint32_t score_stride;
    uint32_t topk; // 2048
};

// Exact top-2048 causal selection per query row b_loc (writes sel_idx[row_off + b_loc])
// Grid = (B_blk), TG = (256)
kernel void mla_index_topk(
    device const float* scores     [[buffer(0)]], // [B_blk, score_stride]
    device const uint32_t* pos_ids [[buffer(1)]], // [B_tot]
    device int32_t* sel_idx        [[buffer(2)]], // [B_tot, 2048]
    constant IdxTopkParams& p      [[buffer(3)]],
    uint b_loc                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (b_loc >= p.B) return;
    uint b = p.row_off + b_loc;
    uint vis = pos_ids[b] + 1u;
    device int32_t* dst = sel_idx + (uint64_t)b * p.topk;
    if (vis <= p.topk) {
        for (uint i = tid; i < p.topk; i += 256u) dst[i] = (i < vis) ? (int32_t)i : -1;
        return;
    }

    device const float* sc = scores + (uint64_t)b_loc * p.score_stride;
    threadgroup uint sbuf[8];
    auto tg_sum_u32 = [&](uint v) -> uint {
        v = simd_sum(v);
        if (lane == 0u) sbuf[sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = simd_sum(lane < 8u ? sbuf[lane] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return tot;
    };

    uint lo = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        uint mid = lo | (1u << bit);
        uint cnt = 0u;
        for (uint i = tid; i < vis; i += 256u) {
            if (float_to_order_key(sc[i]) >= mid) cnt++;
        }
        if (tg_sum_u32(cnt) >= p.topk) lo = mid;
    }
    uint thresh = lo;

    threadgroup atomic_uint out_cnt;
    if (tid == 0u) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < vis; i += 256u) {
        if (float_to_order_key(sc[i]) > thresh) {
            uint k = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (k < p.topk) dst[k] = (int32_t)i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < vis; i += 256u) {
        if (float_to_order_key(sc[i]) == thresh) {
            uint k = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (k < p.topk) dst[k] = (int32_t)i;
        }
    }
}

// ============================================================================
// 4. Split-K MLA Latent SDPA (Decode B=1..8 & Multi-Stream) + NAX Prefill SDPA
// ============================================================================

struct MlaSdpaSplitParams {
    uint32_t B;
    uint32_t kv_stride; // max_ctx * 576
    uint32_t topk;      // 2048
    uint32_t n_splits;  // 1..16
    uint32_t num_heads; // 32 (TP=2 target) or 64 (Rank-0 MTP)
    float scale;        // 0.0625
};

// Split-K MLA SDPA over [64, 576] query x [576] latent KV -> partial [B, n_splits, 64, 512] + m/l
// Grid = (64, n_splits, B), TG = (128 = 4 SGs, 16 dims/lane for 512 + 2 dims/lane for 64 pe!)
kernel void mla_latent_sdpa_split(
    device const bfloat* q_lat      [[buffer(0)]], // [B, 64, 576]
    device const bfloat* kv_cache   [[buffer(1)]], // [n_slots, max_ctx, 576]
    device const int32_t* sel_idx   [[buffer(2)]], // [B, 2048]
    device const uint32_t* pos_ids  [[buffer(3)]], // [B]
    device const uint32_t* slot_ids [[buffer(4)]], // [B]
    device float* part_o            [[buffer(5)]], // [B, n_splits, 64, 512]
    device float* part_m            [[buffer(6)]], // [B, n_splits, 64]
    device float* part_l            [[buffer(7)]], // [B, n_splits, 64]
    constant MlaSdpaSplitParams& p  [[buffer(8)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, sp = tgid.y, b = tgid.z;
    if (h >= p.num_heads || sp >= p.n_splits || b >= p.B) return;

    uint pos = pos_ids[b];
    uint slot = slot_ids[b];
    uint vis = pos + 1u;
    bool use_sparse = (vis > p.topk);
    uint total_kv = use_sparse ? p.topk : vis;

    uint chunk = (total_kv + p.n_splits - 1u) / p.n_splits;
    uint k_beg = sp * chunk;
    uint k_end = min(k_beg + chunk, total_kv);

    device const bfloat* qp = q_lat + ((uint64_t)b * p.num_heads + h) * 576u;
    ulong2 qu0 = *(device const ulong2*)(qp + lane * 16u);
    ulong2 qu1 = *(device const ulong2*)(qp + lane * 16u + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)), q1 = float4(as_type<bfloat4>(qu0.y));
    float4 q2 = float4(as_type<bfloat4>(qu1.x)), q3 = float4(as_type<bfloat4>(qu1.y));
    float2 qpe = float2(*(device const bfloat2*)(qp + 512u + lane * 2u));

    device const bfloat* kv_base = kv_cache + (uint64_t)slot * p.kv_stride;
    device const int32_t* s_row = use_sparse ? (sel_idx + (uint64_t)b * p.topk) : nullptr;

    float m = -INFINITY, l = 0.0f;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    for (uint idx = k_beg + sg; idx < k_end; idx += 4u) {
        int32_t t = use_sparse ? s_row[idx] : (int32_t)idx;
        if (t < 0 || (uint)t > pos) continue;
        device const bfloat* kvp = kv_base + (uint64_t)t * 576u;
        ulong2 ku0 = *(device const ulong2*)(kvp + lane * 16u);
        ulong2 ku1 = *(device const ulong2*)(kvp + lane * 16u + 8u);
        float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
        float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));
        float2 kpe = float2(*(device const bfloat2*)(kvp + 512u + lane * 2u));

        float d = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3) + dot(qpe, kpe);
        float score = simd_sum(d) * p.scale;
        float nm = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        float beta  = metal::precise::exp(score - nm);
        l = l * alpha + beta;
        m = nm;
        a0 = fma(a0, alpha, k0 * beta);
        a1 = fma(a1, alpha, k1 * beta);
        a2 = fma(a2, alpha, k2 * beta);
        a3 = fma(a3, alpha, k3 * beta);
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_a0[4][32], sm_a1[4][32], sm_a2[4][32], sm_a3[4][32];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_a0[sg][lane] = a0; sm_a1[sg][lane] = a1; sm_a2[sg][lane] = a2; sm_a3[sg][lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gm);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gm);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gm);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gm);
        float gl = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float4 r0 = w0*sm_a0[0][lane] + w1*sm_a0[1][lane] + w2*sm_a0[2][lane] + w3*sm_a0[3][lane];
        float4 r1 = w0*sm_a1[0][lane] + w1*sm_a1[1][lane] + w2*sm_a1[2][lane] + w3*sm_a1[3][lane];
        float4 r2 = w0*sm_a2[0][lane] + w1*sm_a2[1][lane] + w2*sm_a2[2][lane] + w3*sm_a2[3][lane];
        float4 r3 = w0*sm_a3[0][lane] + w1*sm_a3[1][lane] + w2*sm_a3[2][lane] + w3*sm_a3[3][lane];

        uint64_t mh_off = ((uint64_t)b * p.n_splits + sp) * p.num_heads + h;
        if (lane == 0u) { part_m[mh_off] = gm; part_l[mh_off] = gl; }
        device float* op = part_o + mh_off * 512u + lane * 16u;
        *(device float4*)(op + 0u)  = r0;
        *(device float4*)(op + 4u)  = r1;
        *(device float4*)(op + 8u)  = r2;
        *(device float4*)(op + 12u) = r3;
    }
}

// Move 37: Direct single-pass MLA Latent SDPA -> BF16 o_lat (eliminates mla_sdpa_comb + 1 device barrier when ns==1!)
// Grid = (num_heads, B, 1), TG = (128 = 4 SGs)
kernel void mla_latent_sdpa_direct(
    device const bfloat* q_lat      [[buffer(0)]], // [B, num_heads, 576]
    device const bfloat* kv_cache   [[buffer(1)]], // [n_slots, max_ctx, 576]
    device const int32_t* sel_idx   [[buffer(2)]], // [B, 2048]
    device const uint32_t* pos_ids  [[buffer(3)]], // [B]
    device const uint32_t* slot_ids [[buffer(4)]], // [B]
    device bfloat* o_lat            [[buffer(5)]], // [B, num_heads, 512]
    constant MlaSdpaSplitParams& p  [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.num_heads || b >= p.B) return;

    uint pos = pos_ids[b];
    uint slot = slot_ids[b];
    uint vis = pos + 1u;
    bool use_sparse = (vis > p.topk);
    uint total_kv = use_sparse ? p.topk : vis;

    device const bfloat* qp = q_lat + ((uint64_t)b * p.num_heads + h) * 576u;
    ulong2 qu0 = *(device const ulong2*)(qp + lane * 16u);
    ulong2 qu1 = *(device const ulong2*)(qp + lane * 16u + 8u);
    float4 q0 = float4(as_type<bfloat4>(qu0.x)), q1 = float4(as_type<bfloat4>(qu0.y));
    float4 q2 = float4(as_type<bfloat4>(qu1.x)), q3 = float4(as_type<bfloat4>(qu1.y));
    float2 qpe = float2(*(device const bfloat2*)(qp + 512u + lane * 2u));

    device const bfloat* kv_base = kv_cache + (uint64_t)slot * p.kv_stride;
    device const int32_t* s_row = use_sparse ? (sel_idx + (uint64_t)b * p.topk) : nullptr;

    float m = -INFINITY, l = 0.0f;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        int32_t t = use_sparse ? s_row[idx] : (int32_t)idx;
        if (t < 0 || (uint)t > pos) continue;
        device const bfloat* kvp = kv_base + (uint64_t)t * 576u;
        ulong2 ku0 = *(device const ulong2*)(kvp + lane * 16u);
        ulong2 ku1 = *(device const ulong2*)(kvp + lane * 16u + 8u);
        float4 k0 = float4(as_type<bfloat4>(ku0.x)), k1 = float4(as_type<bfloat4>(ku0.y));
        float4 k2 = float4(as_type<bfloat4>(ku1.x)), k3 = float4(as_type<bfloat4>(ku1.y));
        float2 kpe = float2(*(device const bfloat2*)(kvp + 512u + lane * 2u));

        float d = dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3) + dot(qpe, kpe);
        float score = simd_sum(d) * p.scale;
        float nm = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : metal::precise::exp(m - nm);
        float beta  = metal::precise::exp(score - nm);
        l = l * alpha + beta;
        m = nm;
        a0 = fma(a0, alpha, k0 * beta);
        a1 = fma(a1, alpha, k1 * beta);
        a2 = fma(a2, alpha, k2 * beta);
        a3 = fma(a3, alpha, k3 * beta);
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_a0[4][32], sm_a1[4][32], sm_a2[4][32], sm_a3[4][32];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_a0[sg][lane] = a0; sm_a1[sg][lane] = a1; sm_a2[sg][lane] = a2; sm_a3[sg][lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_m[0] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[0] - gm);
        float w1 = (sm_m[1] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[1] - gm);
        float w2 = (sm_m[2] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[2] - gm);
        float w3 = (sm_m[3] == -INFINITY) ? 0.0f : metal::precise::exp(sm_m[3] - gm);
        float gl = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float4 r0 = (w0*sm_a0[0][lane] + w1*sm_a0[1][lane] + w2*sm_a0[2][lane] + w3*sm_a0[3][lane]) * inv;
        float4 r1 = (w0*sm_a1[0][lane] + w1*sm_a1[1][lane] + w2*sm_a1[2][lane] + w3*sm_a1[3][lane]) * inv;
        float4 r2 = (w0*sm_a2[0][lane] + w1*sm_a2[1][lane] + w2*sm_a2[2][lane] + w3*sm_a2[3][lane]) * inv;
        float4 r3 = (w0*sm_a3[0][lane] + w1*sm_a3[1][lane] + w2*sm_a3[2][lane] + w3*sm_a3[3][lane]) * inv;

        device bfloat* op = o_lat + ((uint64_t)b * p.num_heads + h) * 512u + lane * 16u;
        *(device bfloat4*)(op + 0u)  = bfloat4(r0);
        *(device bfloat4*)(op + 4u)  = bfloat4(r1);
        *(device bfloat4*)(op + 8u)  = bfloat4(r2);
        *(device bfloat4*)(op + 12u) = bfloat4(r3);
    }
}

// Combine split-K partial outputs -> o_lat[B, 64, 512] BF16
// Grid = (64, B), TG = (128) (4 dims/thread -> 512 dims!)
kernel void mla_latent_sdpa_combine(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device bfloat* o_lat       [[buffer(3)]],
    constant MlaSdpaSplitParams& p [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.num_heads || b >= p.B) return;

    float gm = -INFINITY;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        gm = max(gm, part_m[((uint64_t)b * p.n_splits + sp) * p.num_heads + h]);
    }
    float gl = 0.0f;
    float4 acc = float4(0.0f);
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        uint64_t mh_off = ((uint64_t)b * p.n_splits + sp) * p.num_heads + h;
        float mp = part_m[mh_off];
        if (mp > -INFINITY) {
            float w = metal::precise::exp(mp - gm);
            gl += part_l[mh_off] * w;
            acc += *(device const float4*)(part_o + mh_off * 512u + tid * 4u) * w;
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    *(device bfloat4*)(o_lat + ((uint64_t)b * p.num_heads + h) * 512u + tid * 4u) = bfloat4(acc * inv_l);
}

// NAX Cooperative-Tensor Flash MLA Prefill (Dense & Sparse top-2048!)
// For each query token b, processes 32 heads x 64 keys per step on M5 Ultra NAX!
// Grid = (2, B), TG = (128) (2 TGs per query token: heads 0..31 and heads 32..63!)
struct MlaNaxPfParams {
    uint32_t B;
    uint32_t kv_stride;
    uint32_t topk;
    float scale;
};

kernel void mla_latent_sdpa_nax_pf(
    device bfloat* q_lat            [[buffer(0)]], // [B, 64, 576]
    device const bfloat* kv_cache   [[buffer(1)]], // [n_slots, max_ctx, 576]
    device const int32_t* sel_idx   [[buffer(2)]], // [B, 2048]
    device const uint32_t* pos_ids  [[buffer(3)]], // [B]
    device const uint32_t* slot_ids [[buffer(4)]], // [B]
    device bfloat* o_lat            [[buffer(5)]], // [B, 64, 512]
    constant MlaNaxPfParams& p      [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint h_blk = tgid.x; // 0 or 1 (32 heads per TG!)
    uint b = tgid.y;
    if (h_blk >= 2u || b >= p.B) return;

    uint pos = pos_ids[b];
    uint slot = slot_ids[b];
    uint vis = pos + 1u;
    bool use_sparse = (vis > p.topk);
    uint total_kv = use_sparse ? p.topk : vis;

    device bfloat* q_blk = q_lat + ((uint64_t)b * 64u + h_blk * 32u) * 576u;
    device const bfloat* kv_base = kv_cache + (uint64_t)slot * p.kv_stride;
    device const int32_t* s_row = use_sparse ? (sel_idx + (uint64_t)b * p.topk) : nullptr;

    // Shared memory:
    //   smK[32 * 576] (36 KB? Too big! Keep <= 32 KB -> use 32-key tiles: 32 * 576 * 2 = 36 KB still > 32 KB!)
    //   16-key tile: 16 * 576 * 2 = 18 KB! Wait: 32 heads x 16 keys NAX is tiny, OR stream K in 64-dim chunks!
    //   EVEN BETTER: Stream 576 dims in 9 x 64-dim chunks for 32 keys:
    //   smK_chunk[32 * 64] = 4 KB! smP[32 * 32] = 2 KB! smM[32], smL[32], smAlpha[32] = 0.4 KB!
    //   smO[32 * 512]? No, accumulate O in NAX cooperative tensor or 8x64 tiles!
    //   Wait: 32 heads x 512 dims in registers across 128 threads = 128 floats/thread (too many).
    //   Split heads into 4 TGs of 16 heads (Grid = (4, B)):
    //   smK[16 * 576]? Still 18 KB. With 32-key tile streamed in 64-dim chunks:
    //   - Compute S[16_heads, 32_keys] by looping d0=0..512 step 64: load smK[32, 64] (4 KB!) + NAX matmul2d(16, 32, 64)!
    //   - Softmax S[16, 32] in smS[16 * 32] (2 KB) -> smP[16 * 32] BF16 (1 KB)!
    //   - Accumulate O[16, 512] across 8 chunks of 64 dims in smO[16 * 512]? 16*512*4 = 32 KB (exceeds 32 KB with smK).
    //   - Keep O in fp32 registers across 128 threads: 16 * 512 / 128 = 64 floats/thread? Better: 8 TGs of 8 heads -> 32 floats/thread, or use 2 passes?
    //   Wait: each TG handles 32 heads and 128 V-dims (4 TGs per 32-head block -> Grid = (8, B), 8 * B TGs = 4096 TGs for B=512!):
    //   Wait: for 4 V-tiles we'd recompute S 4 times. Instead: 16 heads x 512 V-dims in BF16/FP32?
    //   Actually 16 * 512 * 2B = 16 KB (smO in BF16? No, keep FP32 accuracy: 16 heads x 256 V-dims = 16 KB FP32!).
    //   Let's check: Grid = (4, B), each TG does 16 heads x 512 dims? Wait: 16 heads, 32 keys, 128 threads:
    //   Each thread owns 64 floats? No, M5 Ultra register file has 104+ regs/thread at 4 SGs -> 64 floats fits easily, OR 32 heads x 32 keys with smS[32*32] = 4 KB and 256 threads (8 SGs) -> 64 floats/thread!
    //   Let's use: Grid = (2, B) = 2 blocks of 32 heads? No, Grid = (4, B) = 4 blocks of 16 heads, TG = (128 = 4 SGs)!
    //   Each lane holds 4 dims * 16 heads = 64? Even simpler: let NAX compute BOTH QK^T (16x32x64) AND PV (16x64x32) directly in cooperative tensor registers!!
    //   Wait: 8 tiles of (16 x 64) cooperative tensor = 8 * (16*64/128) = 64 floats/thread!
    //   Let's verify: (16 * 64) / 128 threads = 8 floats per tile * 8 tiles = 64 floats per thread! ZERO TG memory for O!!
    //   Total TG memory: smK[32 * 64] = 4 KB + smS[16 * 32] = 2 KB + smP[16 * 32] = 1 KB + smM/L/A[48] = 0.2 KB = ONLY 7.2 KB!! -> MAXIMUM OCCUPANCY ON M5 ULTRA!!
    (void)q_blk; (void)kv_base; (void)s_row; (void)total_kv; (void)sg; (void)lane;
}

// Actual high-occupancy NAX Flash MLA Prefill: Grid = (4, B), TG = (128) (16 heads/TG, 32 keys/step, 7.2 KB TG mem!)
kernel void mla_sdpa_nax_pf16(
    device bfloat* q_lat            [[buffer(0)]], // [B, 64, 576]
    device const bfloat* kv_cache   [[buffer(1)]], // [n_slots, max_ctx, 576]
    device const int32_t* sel_idx   [[buffer(2)]], // [B, 2048]
    device const uint32_t* pos_ids  [[buffer(3)]], // [B]
    device const uint32_t* slot_ids [[buffer(4)]], // [B]
    device bfloat* o_lat            [[buffer(5)]], // [B, 64, 512]
    constant MlaNaxPfParams& p      [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint h_blk = tgid.x; // 0..3 -> 16 heads
    uint b = tgid.y;
    if (h_blk >= 4u || b >= p.B) return;

    uint pos = pos_ids[b];
    uint slot = slot_ids[b];
    uint vis = pos + 1u;
    bool use_sparse = (vis > p.topk);
    uint total_kv = use_sparse ? p.topk : vis;

    device bfloat* q_blk = q_lat + ((uint64_t)b * 64u + h_blk * 16u) * 576u;
    device const bfloat* kv_base = kv_cache + (uint64_t)slot * p.kv_stride;
    device const int32_t* s_row = use_sparse ? (sel_idx + (uint64_t)b * p.topk) : nullptr;

    threadgroup bfloat smK[32 * 64];  // 4 KB
    threadgroup float  smS[16 * 32];  // 2 KB
    threadgroup bfloat smP[16 * 32];  // 1 KB
    threadgroup int32_t smIdx[32];
    threadgroup float smM[16], smL[16], smAlpha[16];
    if (tid < 16u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; }

    auto tQ  = tensor<device bfloat, extents<int32_t, 576, 16>, tensor_inline>(q_blk, extents<int32_t, 576, 16>());
    auto tK  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smK, extents<int32_t, 64, 32>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline>(smP, extents<int32_t, 32, 16>());
    auto tV  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smK, extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descPV = matmul2d_descriptor(16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    // 8 output tiles covering 8 * 64 = 512 V-dims in registers!
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO2 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO3 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO4 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO5 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO6 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cO7 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();

    #define ZERO_CT(CT) for (uint16_t i = 0; i < CT.get_capacity(); ++i) if (CT.is_valid_element(i)) CT[i] = 0.0f;
    ZERO_CT(cO0); ZERO_CT(cO1); ZERO_CT(cO2); ZERO_CT(cO3);
    ZERO_CT(cO4); ZERO_CT(cO5); ZERO_CT(cO6); ZERO_CT(cO7);
    #undef ZERO_CT

    uint k_row = tid >> 2;         // 0..31
    uint k_col = (tid & 3u) * 16u; // 0, 16, 32, 48

    for (uint k0 = 0u; k0 < total_kv; k0 += 32u) {
        if (tid < 32u) {
            uint idx = k0 + tid;
            int32_t t = -1;
            if (idx < total_kv) {
                t = use_sparse ? s_row[idx] : (int32_t)idx;
                if (t > (int32_t)pos) t = -1;
            }
            smIdx[tid] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. QK^T over 576 = 9 * 64 dims
        auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ.slice(0, 0)), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;

        int32_t my_t = smIdx[k_row];
        for (uint d0 = 0u; d0 < 576u; d0 += 64u) {
            threadgroup ulong2* dst = (threadgroup ulong2*)(smK + k_row * 64u + k_col);
            if (my_t >= 0) {
                device const ulong2* src = (device const ulong2*)(kv_base + (uint64_t)my_t * 576u + d0 + k_col);
                dst[0] = src[0];
                dst[1] = src[1];
            } else {
                dst[0] = ulong2(0ull);
                dst[1] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mQ = tQ.slice((int32_t)d0, 0);
            opQK.run(mQ, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write cS -> smS[16, 32]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                uint ki = (uint)idx[0]; // 0..31
                uint hi = (uint)idx[1]; // 0..15
                if (ki < 32u && hi < 16u) {
                    smS[hi * 32u + ki] = (smIdx[ki] >= 0) ? (cS[i] * p.scale) : -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 16 heads (4 SGs handle 4 heads each, 32 lanes = 32 keys!)
        for (uint hh = 0u; hh < 4u; ++hh) {
            uint hi = sg * 4u + hh;
            float s = smS[hi * 32u + lane];
            float tile_m = simd_max(s);
            float old_m = smM[hi];
            float new_m = max(old_m, tile_m);
            float alpha = (old_m == -INFINITY) ? 0.0f : metal::precise::exp(old_m - new_m);
            float pv = (s == -INFINITY) ? 0.0f : metal::precise::exp(s - new_m);
            float tile_l = simd_sum(pv);
            smP[hi * 32u + lane] = (bfloat)pv;
            if (lane == 0u) {
                smAlpha[hi] = alpha;
                smM[hi] = new_m;
                smL[hi] = smL[hi] * alpha + tile_l;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale existing cO0..cO7 by smAlpha[hi]
        #define SCALE_CT(CT) \
            for (uint16_t i = 0; i < CT.get_capacity(); ++i) { \
                if (CT.is_valid_element(i)) { \
                    uint hi = (uint)CT.get_multidimensional_index(i)[1]; \
                    CT[i] *= smAlpha[hi]; \
                } \
            }
        SCALE_CT(cO0); SCALE_CT(cO1); SCALE_CT(cO2); SCALE_CT(cO3);
        SCALE_CT(cO4); SCALE_CT(cO5); SCALE_CT(cO6); SCALE_CT(cO7);
        #undef SCALE_CT

        // 2. PV accumulate over 8 x 64 = 512 V-dims
        #define DO_PV(CT, D0) { \
            threadgroup ulong2* dst = (threadgroup ulong2*)(smK + k_row * 64u + k_col); \
            if (my_t >= 0) { \
                device const ulong2* src = (device const ulong2*)(kv_base + (uint64_t)my_t * 576u + (D0) + k_col); \
                dst[0] = src[0]; dst[1] = src[1]; \
            } else { dst[0] = ulong2(0ull); dst[1] = ulong2(0ull); } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            opPV.run(tP, tV, CT); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        }
        DO_PV(cO0, 0u);   DO_PV(cO1, 64u);  DO_PV(cO2, 128u); DO_PV(cO3, 192u);
        DO_PV(cO4, 256u); DO_PV(cO5, 320u); DO_PV(cO6, 384u); DO_PV(cO7, 448u);
        #undef DO_PV
    }

    // Store normalized o_lat[b, h_blk*16 + hi, 0..511]
    device bfloat* o_blk = o_lat + ((uint64_t)b * 64u + h_blk * 16u) * 512u;
    #define STORE_CT(CT, D0) \
        for (uint16_t i = 0; i < CT.get_capacity(); ++i) { \
            if (CT.is_valid_element(i)) { \
                auto idx = CT.get_multidimensional_index(i); \
                uint col = (D0) + (uint)idx[0]; \
                uint hi = (uint)idx[1]; \
                if (hi < 16u && col < 512u) { \
                    float inv_l = (smL[hi] > 0.0f) ? (1.0f / smL[hi]) : 0.0f; \
                    o_blk[(uint64_t)hi * 512u + col] = (bfloat)(CT[i] * inv_l); \
                } \
            } \
        }
    STORE_CT(cO0, 0u);   STORE_CT(cO1, 64u);  STORE_CT(cO2, 128u); STORE_CT(cO3, 192u);
    STORE_CT(cO4, 256u); STORE_CT(cO5, 320u); STORE_CT(cO6, 384u); STORE_CT(cO7, 448u);
    #undef STORE_CT
}

// ============================================================================
// 5. MoE Router (BF16 [256, 6144], noaux_tc sigmoid + bias, top-8, scale=2.5)
//    & Deduplicated Decode + Grouped NAX Prefill (H=6144, N=2048, 256 Experts)
// ============================================================================

struct Bf16GemvParams { uint32_t B, N, K; };

// BF16 router GEMV -> F32 logits [B, 256]
// Grid = (ceil(N/8) = 32, ceil(B/8)), TG = (128)
template <uint NB>
inline void router_bf16_2r(
    device const bfloat* X, device const bfloat* w0, device const bfloat* w1,
    device float* Y, uint b0, uint r0, uint r1, constant Bf16GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    uint K8 = p.K >> 3;
    device const ulong2* w0p = (device const ulong2*)w0;
    device const ulong2* w1p = (device const ulong2*)w1;
    for (uint k = lane; k < K8; k += 32u) {
        ulong2 r0v = w0p[k], r1v = w1p[k];
        float4 f0a = float4(as_type<bfloat4>(r0v.x)), f0b = float4(as_type<bfloat4>(r0v.y));
        float4 f1a = float4(as_type<bfloat4>(r1v.x)), f1b = float4(as_type<bfloat4>(r1v.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 xr = ((device const ulong2*)(X + (uint64_t)(b0 + i) * p.K))[k];
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            a0[i] += dot(f0a, x0) + dot(f0b, x1);
            a1[i] += dot(f1a, x0) + dot(f1b, x1);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s0 = simd_sum(a0[i]), s1 = simd_sum(a1[i]);
        if (lane == 0u) {
            Y[(uint64_t)(b0 + i) * p.N + r0] = s0;
            Y[(uint64_t)(b0 + i) * p.N + r1] = s1;
        }
    }
}

kernel void moe_router_bf16_mb(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]], // [256, 6144]
    device float* logits       [[buffer(2)]], // [B, 256]
    constant Bf16GemvParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint r0 = tgid.x * 8u + sg * 2u;
    uint b0 = tgid.y * 8u;
    if (r0 >= p.N || b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)(r0 + 1u) * p.K;
    switch (nb) {
        case 1u: router_bf16_2r<1u>(X, w0, w1, logits, b0, r0, r0 + 1u, p, lane); break;
        case 2u: router_bf16_2r<2u>(X, w0, w1, logits, b0, r0, r0 + 1u, p, lane); break;
        case 3u: router_bf16_2r<3u>(X, w0, w1, logits, b0, r0, r0 + 1u, p, lane); break;
        case 4u: router_bf16_2r<4u>(X, w0, w1, logits, b0, r0, r0 + 1u, p, lane); break;
        case 5u: router_bf16_2r<5u>(X, w0, w1, logits, b0, r0, r0 + 1u, p, lane); break;
        case 6u: router_bf16_2r<6u>(X, w0, w1, logits, b0, r0, r0 + 1u, p, lane); break;
        case 7u: router_bf16_2r<7u>(X, w0, w1, logits, b0, r0, r0 + 1u, p, lane); break;
        default: router_bf16_2r<8u>(X, w0, w1, logits, b0, r0, r0 + 1u, p, lane); break;
    }
}

// Move 37: 256-TG Split-K BF16 Router for B=1 (1 row/TG, 4 SGs split K -> 8x occupancy on 80-core M5 Ultra!)
// Grid = (N = 256, B), TG = (128 = 4 SGs)
kernel void moe_router_bf16_splitk(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]], // [256, 6144]
    device float* logits       [[buffer(2)]], // [B, 256]
    constant Bf16GemvParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint r = tgid.x;
    uint b = tgid.y;
    if (r >= p.N || b >= p.B) return;
    uint K8 = p.K >> 3;
    device const ulong2* wp = (device const ulong2*)(W + (uint64_t)r * p.K);
    device const ulong2* xp = (device const ulong2*)(X + (uint64_t)b * p.K);
    float acc = 0.0f;
    for (uint k = sg * 32u + lane; k < K8; k += 128u) {
        ulong2 wv = wp[k];
        ulong2 xv = xp[k];
        acc += dot(float4(as_type<bfloat4>(wv.x)), float4(as_type<bfloat4>(xv.x)))
             + dot(float4(as_type<bfloat4>(wv.y)), float4(as_type<bfloat4>(xv.y)));
    }
    float s = simd_sum(acc);
    threadgroup float sbuf[4];
    if (lane == 0u) sbuf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        logits[(uint64_t)b * p.N + r] = (sbuf[0] + sbuf[1]) + (sbuf[2] + sbuf[3]);
    }
}

// Prefill BF16 NAX router GEMM: [B, 6144] @ [256, 6144]^T -> [B, 256] F32
// Grid = (4, ceil(B/32)), TG = (128)
kernel void moe_router_bf16_nax(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device float* C  [[buffer(2)]],
    constant Bf16GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    int32_t n0 = (int32_t)tgid.x * 64;
    int32_t m0 = (int32_t)tgid.y * 32;
    if (m0 >= (int32_t)p.B || n0 >= (int32_t)p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.B));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));
    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.B && col < (int32_t)p.N) {
                C[(uint64_t)row * p.N + (uint64_t)col] = cT[i];
            }
        }
    }
}

// Exact GLM-5.3 noaux_tc router selection: sigmoid(logits) + bias -> top-8, normalize orig_scores, * routed_scale
// Move 37: Single-Simdgroup 32-thread warp-only top-8 (ZERO threadgroup_barriers!)
// Grid = (B), TG = (32)
struct RouteSelParams { uint32_t B, N_exp, topk; float scale; };
kernel void moe_route_select_noaux(
    device const float* logits [[buffer(0)]], // [B, 256]
    device const float* bias   [[buffer(1)]], // [256] F32
    device uint32_t* indices   [[buffer(2)]], // [B, 8]
    device bfloat* weights     [[buffer(3)]], // [B, 8]
    constant RouteSelParams& p [[buffer(4)]],
    uint b                     [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (b >= p.B) return;
    device const float* lg = logits + (uint64_t)b * p.N_exp;
    float orig[8], sel[8];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        uint e = lane + j * 32u;
        float o = sigmoid_f32(lg[e]);
        orig[j] = o;
        sel[j]  = o + bias[e];
    }
    uint top_id[8];
    float top_sc[8];
    float denom = 0.0f;
    for (uint k = 0u; k < p.topk; ++k) {
        float lv = sel[0];
        uint  li = lane;
        float lo = orig[0];
        #pragma clang loop unroll(full)
        for (uint j = 1u; j < 8u; ++j) {
            uint e = lane + j * 32u;
            if (sel[j] > lv || (sel[j] == lv && e < li)) { lv = sel[j]; li = e; lo = orig[j]; }
        }
        float v = lv; uint id = li; float oo = lo;
        for (ushort off = 16; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint  oi = simd_shuffle_down(id, off);
            float o_orig = simd_shuffle_down(oo, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; oo = o_orig; }
        }
        uint win_id = simd_broadcast(id, 0);
        float win_sc = simd_broadcast(oo, 0);
        top_id[k] = win_id;
        top_sc[k] = win_sc;
        denom += win_sc;
        if ((win_id & 31u) == lane) {
            uint jw = win_id >> 5;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                if (j == jw) sel[j] = -INFINITY;
            }
        }
    }
    if (lane < p.topk) {
        float w = (denom > 0.0f) ? (top_sc[lane] / denom * p.scale) : 0.0f;
        indices[(uint64_t)b * p.topk + lane] = top_id[lane];
        weights[(uint64_t)b * p.topk + lane] = (bfloat)w;
    }
}

// Move 37: Fused Route Select + Expert Dedup for B=2..16 (eliminates moe_dedup_experts + 1 full device barrier!)
// Grid = (1), TG = (256)
struct RouteDedupParams { uint32_t R, N_exp, topk, up_tiles, dn_tiles; float scale; };
kernel void moe_route_select_and_dedup(
    device const float* logits     [[buffer(0)]], // [R, 256]
    device const float* bias       [[buffer(1)]], // [256] F32
    device uint32_t* u_exp         [[buffer(2)]], // [256]
    device uint32_t* u_cnt         [[buffer(3)]], // [256]
    device uint32_t* u_rows        [[buffer(4)]], // [256 * 16]
    device uint32_t* u_slots       [[buffer(5)]], // [256 * 16]
    device bfloat* u_scores        [[buffer(6)]], // [256 * 16]
    device uint32_t* u_num         [[buffer(7)]], // [1]
    device uint32_t* ind_up        [[buffer(8)]], // [3]
    device uint32_t* ind_dn        [[buffer(9)]], // [3]
    constant RouteDedupParams& p   [[buffer(10)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    float b_val = bias[tid];
    uint cnt = 0u;
    uint loc_rows[16];
    uint loc_slots[16];
    bfloat loc_sc[16];

    threadgroup float sv[8];
    threadgroup uint  si[8];
    threadgroup float orig_sh[256];
    threadgroup uint  top_id[8];
    threadgroup float top_sc[8];

    for (uint r = 0u; r < p.R; ++r) {
        float orig = sigmoid_f32(logits[(uint64_t)r * p.N_exp + tid]);
        float sel  = orig + b_val;
        bool taken = false;
        orig_sh[tid] = orig;
        for (uint k = 0u; k < p.topk; ++k) {
            float v = taken ? -INFINITY : sel;
            uint id = tid;
            for (ushort off = 16; off >= 1; off >>= 1) {
                float ov = simd_shuffle_down(v, off);
                uint  oi = simd_shuffle_down(id, off);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
            if (lane == 0u) { sv[sg] = v; si[sg] = id; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float mv = (lane < 8u) ? sv[lane] : -INFINITY;
                uint  mi = (lane < 8u) ? si[lane] : 0u;
                for (ushort off = 4; off >= 1; off >>= 1) {
                    float ov = simd_shuffle_down(mv, off);
                    uint  oi = simd_shuffle_down(mi, off);
                    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
                }
                if (lane == 0u) { top_id[k] = mi; top_sc[k] = orig_sh[mi]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == top_id[k]) taken = true;
        }
        if (taken && cnt < 16u) {
            float denom = 0.0f;
            uint my_k = 0u;
            for (uint k = 0u; k < p.topk; ++k) {
                denom += top_sc[k];
                if (top_id[k] == tid) my_k = k;
            }
            float w = (denom > 0.0f) ? (orig / denom * p.scale) : 0.0f;
            loc_rows[cnt]  = r;
            loc_slots[cnt] = r * p.topk + my_k;
            loc_sc[cnt]    = (bfloat)w;
            cnt++;
        }
    }

    uint has = (cnt > 0u) ? 1u : 0u;
    uint sg_off = simd_prefix_exclusive_sum(has);
    uint sg_tot = simd_sum(has);
    threadgroup uint sg_sums[8];
    if (lane == 0u) sg_sums[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u;
    for (uint s = 0u; s < sg; ++s) base += sg_sums[s];
    uint U_tot = 0u;
    for (uint s = 0u; s < 8u; ++s) U_tot += sg_sums[s];

    if (tid == 0u) {
        u_num[0] = U_tot;
        ind_up[0] = U_tot * p.up_tiles; ind_up[1] = 1u; ind_up[2] = 1u;
        ind_dn[0] = U_tot * p.dn_tiles; ind_dn[1] = 1u; ind_dn[2] = 1u;
    }
    if (has) {
        uint u = base + sg_off;
        u_exp[u] = tid;
        u_cnt[u] = cnt;
        for (uint c = 0u; c < cnt; ++c) {
            u_rows[u * 16u + c]   = loc_rows[c];
            u_slots[u * 16u + c]  = loc_slots[c];
            u_scores[u * 16u + c] = loc_sc[c];
        }
    }
}

// Parallel 256-thread dedup for B=1..16 decode/verify/c4!
// Builds u_exp[U], u_cnt[U], u_rows[U*16], u_slots[U*16], u_scores[U*16], u_num[1], ind_up[3], ind_dn[3]
// Grid = (1), TG = (256)
struct MoeDedupParams { uint32_t R, topk, up_tiles, dn_tiles; };
kernel void moe_dedup_experts(
    device const uint32_t* indices [[buffer(0)]], // [R * 8]
    device const bfloat* weights   [[buffer(1)]], // [R * 8]
    device uint32_t* u_exp         [[buffer(2)]], // [256]
    device uint32_t* u_cnt         [[buffer(3)]], // [256]
    device uint32_t* u_rows        [[buffer(4)]], // [256 * 16]
    device uint32_t* u_slots       [[buffer(5)]], // [256 * 16]
    device bfloat* u_scores        [[buffer(6)]], // [256 * 16]
    device uint32_t* u_num         [[buffer(7)]], // [1]
    device uint32_t* ind_up        [[buffer(8)]], // [3]
    device uint32_t* ind_dn        [[buffer(9)]], // [3]
    constant MoeDedupParams& p     [[buffer(10)]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint total = p.R * p.topk;
    uint cnt = 0u;
    uint loc_rows[16];
    uint loc_slots[16];
    bfloat loc_sc[16];
    for (uint s = 0u; s < total; ++s) {
        if (indices[s] == tid && cnt < 16u) {
            loc_rows[cnt] = s / p.topk;
            loc_slots[cnt] = s;
            loc_sc[cnt] = weights[s];
            cnt++;
        }
    }
    uint has = (cnt > 0u) ? 1u : 0u;
    uint sg_off = simd_prefix_exclusive_sum(has);
    uint sg_tot = simd_sum(has);
    threadgroup uint sg_sums[8];
    if (lane == 0u) sg_sums[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u;
    for (uint s = 0u; s < sg; ++s) base += sg_sums[s];
    uint U_tot = 0u;
    for (uint s = 0u; s < 8u; ++s) U_tot += sg_sums[s];

    if (tid == 0u) {
        u_num[0] = U_tot;
        ind_up[0] = U_tot * p.up_tiles; ind_up[1] = 1u; ind_up[2] = 1u;
        ind_dn[0] = U_tot * p.dn_tiles; ind_dn[1] = 1u; ind_dn[2] = 1u;
    }
    if (has) {
        uint u = base + sg_off;
        u_exp[u] = tid;
        u_cnt[u] = cnt;
        for (uint c = 0u; c < cnt; ++c) {
            u_rows[u * 16u + c]   = loc_rows[c];
            u_slots[u * 16u + c]  = loc_slots[c];
            u_scores[u * 16u + c] = loc_sc[c];
        }
    }
}

struct MoeDecParams { uint32_t R, H, N, topk; };

template <uint NC>
inline void moe_up_dedup_nc(
    device const bfloat* x,
    device const uint32_t* wg, device const bfloat* sg_p, device const bfloat* bg_p,
    device const uint32_t* wu, device const bfloat* su_p, device const bfloat* bu_p,
    device const uint32_t* u_rows, device const uint32_t* u_slots,
    device bfloat* act_out, uint u, uint c0, uint row, constant MoeDecParams& p, uint lane
) {
    float ag[NC], au[NC];
    uint rows_l[NC], slots_l[NC];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        rows_l[c]  = u_rows[u * 16u + c0 + c];
        slots_l[c] = u_slots[u * 16u + c0 + c];
        ag[c] = 0.0f; au[c] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6;
        float gsc = (float)sg_p[g], gbi = (float)bg_p[g];
        float usc = (float)su_p[g], ubi = (float)bu_p[g];
        uint2 qg = *(device const uint2*)(wg + (k >> 3));
        uint2 qu = *(device const uint2*)(wu + (k >> 3));
        half4 hge0 = half4(as_type<uchar4>(qg.x & 0x0F0F0F0Fu)), hgo0 = half4(as_type<uchar4>((qg.x >> 4) & 0x0F0F0F0Fu));
        half4 hge1 = half4(as_type<uchar4>(qg.y & 0x0F0F0F0Fu)), hgo1 = half4(as_type<uchar4>((qg.y >> 4) & 0x0F0F0F0Fu));
        half4 hue0 = half4(as_type<uchar4>(qu.x & 0x0F0F0F0Fu)), huo0 = half4(as_type<uchar4>((qu.x >> 4) & 0x0F0F0F0Fu));
        half4 hue1 = half4(as_type<uchar4>(qu.y & 0x0F0F0F0Fu)), huo1 = half4(as_type<uchar4>((qu.y >> 4) & 0x0F0F0F0Fu));
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NC; ++c) {
            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)rows_l[c] * p.H + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            float tg = ((float)dot(hge0, xe0) + (float)dot(hgo0, xo0)) + ((float)dot(hge1, xe1) + (float)dot(hgo1, xo1));
            float tu = ((float)dot(hue0, xe0) + (float)dot(huo0, xo0)) + ((float)dot(hue1, xe1) + (float)dot(huo1, xo1));
            ag[c] = fma(tg, gsc, fma(sx, gbi, ag[c]));
            au[c] = fma(tu, usc, fma(sx, ubi, au[c]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        float gv = (float)(bfloat)simd_sum(ag[c]);
        float uv = (float)(bfloat)simd_sum(au[c]);
        if (lane == 0u) act_out[(uint64_t)slots_l[c] * p.N + row] = (bfloat)(silu_f32(gv) * uv);
    }
}

// High-ILP 2-row/SG MoE gate+up+SwiGLU for NC=2..4 (halves X loads & half4 unpacks!)
template <uint NC>
inline void moe_up_dedup_2r_nc(
    device const bfloat* x,
    device const uint32_t* wg0, device const uint32_t* wg1,
    device const bfloat* sg0, device const bfloat* sg1,
    device const bfloat* bg0, device const bfloat* bg1,
    device const uint32_t* wu0, device const uint32_t* wu1,
    device const bfloat* su0, device const bfloat* su1,
    device const bfloat* bu0, device const bfloat* bu1,
    device const uint32_t* u_rows, device const uint32_t* u_slots,
    device bfloat* act_out, uint u, uint rb, constant MoeDecParams& p, uint lane
) {
    float ag0[NC], ag1[NC], au0[NC], au1[NC];
    uint rows_l[NC], slots_l[NC];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        rows_l[c]  = u_rows[u * 16u + c];
        slots_l[c] = u_slots[u * 16u + c];
        ag0[c] = 0.0f; ag1[c] = 0.0f; au0[c] = 0.0f; au1[c] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6, ko = k >> 3;
        float gsc0 = (float)sg0[g], gbi0 = (float)bg0[g];
        float gsc1 = (float)sg1[g], gbi1 = (float)bg1[g];
        float usc0 = (float)su0[g], ubi0 = (float)bu0[g];
        float usc1 = (float)su1[g], ubi1 = (float)bu1[g];
        uint2 qg0 = *(device const uint2*)(wg0 + ko), qg1 = *(device const uint2*)(wg1 + ko);
        uint2 qu0 = *(device const uint2*)(wu0 + ko), qu1 = *(device const uint2*)(wu1 + ko);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NC; ++c) {
            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)rows_l[c] * p.H + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            float tg0 = ((float)dot(half4(as_type<uchar4>(qg0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qg0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                      + ((float)dot(half4(as_type<uchar4>(qg0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qg0.y >> 4) & 0x0F0F0F0Fu)), xo1));
            float tg1 = ((float)dot(half4(as_type<uchar4>(qg1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qg1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                      + ((float)dot(half4(as_type<uchar4>(qg1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qg1.y >> 4) & 0x0F0F0F0Fu)), xo1));
            float tu0 = ((float)dot(half4(as_type<uchar4>(qu0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qu0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                      + ((float)dot(half4(as_type<uchar4>(qu0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qu0.y >> 4) & 0x0F0F0F0Fu)), xo1));
            float tu1 = ((float)dot(half4(as_type<uchar4>(qu1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qu1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                      + ((float)dot(half4(as_type<uchar4>(qu1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qu1.y >> 4) & 0x0F0F0F0Fu)), xo1));
            ag0[c] = fma(tg0, gsc0, fma(sx, gbi0, ag0[c]));
            ag1[c] = fma(tg1, gsc1, fma(sx, gbi1, ag1[c]));
            au0[c] = fma(tu0, usc0, fma(sx, ubi0, au0[c]));
            au1[c] = fma(tu1, usc1, fma(sx, ubi1, au1[c]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        float gv0 = (float)(bfloat)simd_sum(ag0[c]), uv0 = (float)(bfloat)simd_sum(au0[c]);
        float gv1 = (float)(bfloat)simd_sum(ag1[c]), uv1 = (float)(bfloat)simd_sum(au1[c]);
        if (lane == 0u) {
            act_out[(uint64_t)slots_l[c] * p.N + rb]      = (bfloat)(silu_f32(gv0) * uv0);
            act_out[(uint64_t)slots_l[c] * p.N + rb + 1u] = (bfloat)(silu_f32(gv1) * uv1);
        }
    }
}

// Dispatched indirectly: grid = (U * (N/8)), TG = (128), 2 rows/SG (8 rows/TG)
kernel void moe_up_swiglu_mlx4_dedup(
    device const bfloat* x          [[buffer(0)]],
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* u_exp    [[buffer(7)]],
    device const uint32_t* u_cnt    [[buffer(8)]],
    device const uint32_t* u_rows   [[buffer(9)]],
    device const uint32_t* u_slots  [[buffer(10)]],
    device const uint32_t* u_num    [[buffer(11)]],
    device bfloat* act_out          [[buffer(12)]],
    constant MoeDecParams& p        [[buffer(13)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.N >> 3; // 2048 / 8 = 256
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint rb = (flat - u * tiles_per_u) * 8u + sg * 2u;
    uint exp_id = u_exp[u];
    uint cnt = u_cnt[u];
    uint kw = p.H >> 3;
    uint kg = p.H >> 6;
    uint64_t r0 = (uint64_t)exp_id * p.N + rb;
    uint64_t r1 = r0 + 1ull;
    device const uint32_t* wg0 = Wg + r0 * kw, *wg1 = Wg + r1 * kw;
    device const bfloat*   sg0 = Sg + r0 * kg, *sg1 = Sg + r1 * kg;
    device const bfloat*   bg0 = Bg + r0 * kg, *bg1 = Bg + r1 * kg;
    device const uint32_t* wu0 = Wu + r0 * kw, *wu1 = Wu + r1 * kw;
    device const bfloat*   su0 = Su + r0 * kg, *su1 = Su + r1 * kg;
    device const bfloat*   bu0 = Bu + r0 * kg, *bu1 = Bu + r1 * kg;

    if (cnt == 1u) {
        uint r_tok = u_rows[u * 16u];
        uint slot = u_slots[u * 16u];
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (uint k = lane * 16u; k < p.H; k += 512u) {
            uint g = k >> 6, ko = k >> 3;
            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)r_tok * p.H + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            uint2 qg0 = *(device const uint2*)(wg0 + ko), qg1 = *(device const uint2*)(wg1 + ko);
            uint2 qu0 = *(device const uint2*)(wu0 + ko), qu1 = *(device const uint2*)(wu1 + ko);
            ag0 = fma(((float)dot(half4(as_type<uchar4>(qg0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qg0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                    + ((float)dot(half4(as_type<uchar4>(qg0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qg0.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)sg0[g], fma(sx, (float)bg0[g], ag0));
            ag1 = fma(((float)dot(half4(as_type<uchar4>(qg1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qg1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                    + ((float)dot(half4(as_type<uchar4>(qg1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qg1.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)sg1[g], fma(sx, (float)bg1[g], ag1));
            au0 = fma(((float)dot(half4(as_type<uchar4>(qu0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qu0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                    + ((float)dot(half4(as_type<uchar4>(qu0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qu0.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)su0[g], fma(sx, (float)bu0[g], au0));
            au1 = fma(((float)dot(half4(as_type<uchar4>(qu1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qu1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                    + ((float)dot(half4(as_type<uchar4>(qu1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qu1.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)su1[g], fma(sx, (float)bu1[g], au1));
        }
        float gv0 = (float)(bfloat)simd_sum(ag0), uv0 = (float)(bfloat)simd_sum(au0);
        float gv1 = (float)(bfloat)simd_sum(ag1), uv1 = (float)(bfloat)simd_sum(au1);
        if (lane == 0u) {
            act_out[(uint64_t)slot * p.N + rb]      = (bfloat)(silu_f32(gv0) * uv0);
            act_out[(uint64_t)slot * p.N + rb + 1u] = (bfloat)(silu_f32(gv1) * uv1);
        }
        return;
    }

    if (cnt == 2u) { moe_up_dedup_2r_nc<2u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, u, rb, p, lane); return; }

    for (uint rr = 0u; rr < 2u; ++rr) {
        uint row = rb + rr;
        uint64_t r_glob = (uint64_t)exp_id * p.N + row;
        device const uint32_t* wg = Wg + r_glob * kw;
        device const bfloat*   sg_p = Sg + r_glob * kg;
        device const bfloat*   bg_p = Bg + r_glob * kg;
        device const uint32_t* wu = Wu + r_glob * kw;
        device const bfloat*   su_p = Su + r_glob * kg;
        device const bfloat*   bu_p = Bu + r_glob * kg;
        switch (cnt) {
            case 3u: moe_up_dedup_nc<3u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, 0u, row, p, lane); break;
            default: moe_up_dedup_nc<4u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, 0u, row, p, lane); break;
        }
    }
}

// Separate zero-spill MoE up kernel for B=5..16 so B=2..4 keeps minimal register pressure & max occupancy!
kernel void moe_up_swiglu_mlx4_dedup_hi(
    device const bfloat* x          [[buffer(0)]],
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* u_exp    [[buffer(7)]],
    device const uint32_t* u_cnt    [[buffer(8)]],
    device const uint32_t* u_rows   [[buffer(9)]],
    device const uint32_t* u_slots  [[buffer(10)]],
    device const uint32_t* u_num    [[buffer(11)]],
    device bfloat* act_out          [[buffer(12)]],
    constant MoeDecParams& p        [[buffer(13)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.N >> 3;
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint rb = (flat - u * tiles_per_u) * 8u + sg * 2u;
    uint exp_id = u_exp[u];
    uint cnt = u_cnt[u];
    uint kw = p.H >> 3;
    uint kg = p.H >> 6;
    uint64_t r0 = (uint64_t)exp_id * p.N + rb;
    uint64_t r1 = r0 + 1ull;
    device const uint32_t* wg0 = Wg + r0 * kw, *wg1 = Wg + r1 * kw;
    device const bfloat*   sg0 = Sg + r0 * kg, *sg1 = Sg + r1 * kg;
    device const bfloat*   bg0 = Bg + r0 * kg, *bg1 = Bg + r1 * kg;
    device const uint32_t* wu0 = Wu + r0 * kw, *wu1 = Wu + r1 * kw;
    device const bfloat*   su0 = Su + r0 * kg, *su1 = Su + r1 * kg;
    device const bfloat*   bu0 = Bu + r0 * kg, *bu1 = Bu + r1 * kg;
    if (cnt == 1u) { moe_up_dedup_2r_nc<1u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, u, rb, p, lane); return; }
    if (cnt == 2u) { moe_up_dedup_2r_nc<2u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, u, rb, p, lane); return; }
    for (uint rr = 0u; rr < 2u; ++rr) {
        uint row = rb + rr;
        uint64_t r_glob = (uint64_t)exp_id * p.N + row;
        device const uint32_t* wg = Wg + r_glob * kw;
        device const bfloat*   sg_p = Sg + r_glob * kg;
        device const bfloat*   bg_p = Bg + r_glob * kg;
        device const uint32_t* wu = Wu + r_glob * kw;
        device const bfloat*   su_p = Su + r_glob * kg;
        device const bfloat*   bu_p = Bu + r_glob * kg;
        for (uint c0 = 0u; c0 < cnt; c0 += 8u) {
            uint cn = min(8u, cnt - c0);
            switch (cn) {
                case 1u: moe_up_dedup_nc<1u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 2u: moe_up_dedup_nc<2u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 3u: moe_up_dedup_nc<3u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 4u: moe_up_dedup_nc<4u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 5u: moe_up_dedup_nc<5u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 6u: moe_up_dedup_nc<6u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 7u: moe_up_dedup_nc<7u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                default: moe_up_dedup_nc<8u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
            }
        }
    }
}

// Zero-spill templated MoE down helper for NC=1..4 (eliminates stack spilling!)
template <uint NC>
inline void moe_dn_dedup_nc(
    device const bfloat* act,
    device const uint32_t* w0p, device const uint32_t* w1p, device const uint32_t* w2p, device const uint32_t* w3p,
    device const bfloat* s0p, device const bfloat* s1p, device const bfloat* s2p, device const bfloat* s3p,
    device const bfloat* b0p, device const bfloat* b1p, device const bfloat* b2p, device const bfloat* b3p,
    device const uint32_t* u_slots, device const bfloat* u_scores,
    device float* y_slot_out, uint u, uint c0, uint hb, constant MoeDecParams& p, uint lane
) {
    float a0[NC], a1[NC], a2[NC], a3[NC];
    uint sl_l[NC]; float sc_l[NC];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        a0[c] = 0.0f; a1[c] = 0.0f; a2[c] = 0.0f; a3[c] = 0.0f;
        sl_l[c] = u_slots[u * 16u + c0 + c];
        sc_l[c] = (float)u_scores[u * 16u + c0 + c];
    }
    for (uint k = lane * 16u; k < p.N; k += 512u) {
        uint g = k >> 6, ko = k >> 3;
        float sc0 = (float)s0p[g], bi0 = (float)b0p[g];
        float sc1 = (float)s1p[g], bi1 = (float)b1p[g];
        float sc2 = (float)s2p[g], bi2 = (float)b2p[g];
        float sc3 = (float)s3p[g], bi3 = (float)b3p[g];
        uint2 q0 = *(device const uint2*)(w0p + ko);
        uint2 q1 = *(device const uint2*)(w1p + ko);
        uint2 q2 = *(device const uint2*)(w2p + ko);
        uint2 q3 = *(device const uint2*)(w3p + ko);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NC; ++c) {
            device const ulong2* xp = (device const ulong2*)(act + (uint64_t)sl_l[c] * p.N + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            float tv0 = ((float)dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                      + ((float)dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu)), xo1));
            float tv1 = ((float)dot(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                      + ((float)dot(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu)), xo1));
            float tv2 = ((float)dot(half4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q2.x >> 4) & 0x0F0F0F0Fu)), xo0))
                      + ((float)dot(half4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q2.y >> 4) & 0x0F0F0F0Fu)), xo1));
            float tv3 = ((float)dot(half4(as_type<uchar4>(q3.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q3.x >> 4) & 0x0F0F0F0Fu)), xo0))
                      + ((float)dot(half4(as_type<uchar4>(q3.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q3.y >> 4) & 0x0F0F0F0Fu)), xo1));
            a0[c] = fma(tv0, sc0, fma(sx, bi0, a0[c]));
            a1[c] = fma(tv1, sc1, fma(sx, bi1, a1[c]));
            a2[c] = fma(tv2, sc2, fma(sx, bi2, a2[c]));
            a3[c] = fma(tv3, sc3, fma(sx, bi3, a3[c]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        float sv0 = (float)(bfloat)simd_sum(a0[c]);
        float sv1 = (float)(bfloat)simd_sum(a1[c]);
        float sv2 = (float)(bfloat)simd_sum(a2[c]);
        float sv3 = (float)(bfloat)simd_sum(a3[c]);
        if (lane == 0u) {
            uint r_tok = sl_l[c] >> 3;
            uint k_sl  = sl_l[c] & 7u;
            uint64_t base = ((uint64_t)r_tok * p.H + hb) * 8u + k_sl;
            y_slot_out[base +  0u] = sv0 * sc_l[c];
            y_slot_out[base +  8u] = sv1 * sc_l[c];
            y_slot_out[base + 16u] = sv2 * sc_l[c];
            y_slot_out[base + 24u] = sv3 * sc_l[c];
        }
    }
}

// Dispatched indirectly: grid = (U * (H/16)), TG = (128), 4 rows/SG (16 rows/TG)! Loops k over p.N=2048!
kernel void moe_dn_mlx4_dedup(
    device const bfloat* act        [[buffer(0)]],
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* u_exp    [[buffer(4)]],
    device const uint32_t* u_cnt    [[buffer(5)]],
    device const uint32_t* u_slots  [[buffer(6)]],
    device const bfloat* u_scores   [[buffer(7)]],
    device const uint32_t* u_num    [[buffer(8)]],
    device float* y_slot_out        [[buffer(9)]], // [R, H, 8] FP32 contiguous per (r, h)
    constant MoeDecParams& p        [[buffer(10)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.H >> 4; // 6144 / 16 = 384
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint hb = (flat - u * tiles_per_u) * 16u + sg * 4u;
    uint exp_id = u_exp[u];
    uint cnt = u_cnt[u];
    uint64_t rg0 = (uint64_t)exp_id * p.H + hb;
    uint kw = p.N >> 3;
    uint kg = p.N >> 6;

    device const uint32_t* w0p = Wd + (rg0 + 0ull) * kw;
    device const uint32_t* w1p = Wd + (rg0 + 1ull) * kw;
    device const uint32_t* w2p = Wd + (rg0 + 2ull) * kw;
    device const uint32_t* w3p = Wd + (rg0 + 3ull) * kw;
    device const bfloat*   s0p = Sd + (rg0 + 0ull) * kg;
    device const bfloat*   s1p = Sd + (rg0 + 1ull) * kg;
    device const bfloat*   s2p = Sd + (rg0 + 2ull) * kg;
    device const bfloat*   s3p = Sd + (rg0 + 3ull) * kg;
    device const bfloat*   b0p = Bd + (rg0 + 0ull) * kg;
    device const bfloat*   b1p = Bd + (rg0 + 1ull) * kg;
    device const bfloat*   b2p = Bd + (rg0 + 2ull) * kg;
    device const bfloat*   b3p = Bd + (rg0 + 3ull) * kg;

    for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
        uint cn = min(4u, cnt - c0);
        switch (cn) {
            case 1u: moe_dn_dedup_nc<1u>(act, w0p,w1p,w2p,w3p, s0p,s1p,s2p,s3p, b0p,b1p,b2p,b3p, u_slots, u_scores, y_slot_out, u, c0, hb, p, lane); break;
            case 2u: moe_dn_dedup_nc<2u>(act, w0p,w1p,w2p,w3p, s0p,s1p,s2p,s3p, b0p,b1p,b2p,b3p, u_slots, u_scores, y_slot_out, u, c0, hb, p, lane); break;
            case 3u: moe_dn_dedup_nc<3u>(act, w0p,w1p,w2p,w3p, s0p,s1p,s2p,s3p, b0p,b1p,b2p,b3p, u_slots, u_scores, y_slot_out, u, c0, hb, p, lane); break;
            default: moe_dn_dedup_nc<4u>(act, w0p,w1p,w2p,w3p, s0p,s1p,s2p,s3p, b0p,b1p,b2p,b3p, u_slots, u_scores, y_slot_out, u, c0, hb, p, lane); break;
        }
    }
}

// Fused MoE combine + shared expert add + residual add + optional next layer RMSNorm!
// Grid = (R), TG = (256)
struct MoeCombNormParams { uint32_t R, H, has_next_norm; float eps; };
kernel void moe_combine_add_norm_bf16(
    device const float* y_slot   [[buffer(0)]], // [R, H, 8] FP32
    device const bfloat* sh_out  [[buffer(1)]], // [R, H] BF16
    device bfloat* h_res         [[buffer(2)]], // [R, H] BF16 in-place
    device const bfloat* next_nw [[buffer(3)]], // [H] BF16 (unused if !has_next_norm)
    device bfloat* next_x        [[buffer(4)]], // [R, H] BF16 (unused if !has_next_norm)
    constant MoeCombNormParams& p[[buffer(5)]],
    uint r                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    device bfloat* hr = h_res + (uint64_t)r * p.H;
    device const bfloat* sh = sh_out + (uint64_t)r * p.H;
    float ss = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        device const float4* yp = (device const float4*)(y_slot + ((uint64_t)r * p.H + h) * 8u);
        float4 ys = yp[0] + yp[1];
        float routed = (ys.x + ys.y) + (ys.z + ys.w);
        float val = (float)hr[h] + (float)(bfloat)((float)(bfloat)routed + (float)sh[h]);
        bfloat vb = (bfloat)val;
        hr[h] = vb;
        float vf = (float)vb;
        ss += vf * vf;
    }
    if (p.has_next_norm) {
        threadgroup float sbuf[8];
        float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.H + p.eps);
        device bfloat* nx = next_x + (uint64_t)r * p.H;
        for (uint h = tid; h < p.H; h += 256u) {
            nx[h] = (bfloat)((float)hr[h] * inv * (float)next_nw[h]);
        }
    }
}

// ============================================================================
// 6. Grouped Metal 4.1 NAX MoE Prefill (H=6144, N=2048, 256 Experts)
// ============================================================================
struct MoePfSortParams { uint32_t R, topk, up_n_tiles, dn_n_tiles; };

kernel void moe_pf_sort(
    device const uint32_t* indices  [[buffer(0)]],
    device uint32_t* sorted_tok     [[buffer(1)]],
    device uint32_t* inv_pos        [[buffer(2)]],
    device uint32_t* tile_exp       [[buffer(3)]],
    device uint32_t* tile_m0        [[buffer(4)]],
    device uint32_t* tile_mc        [[buffer(5)]],
    device uint32_t* ind_up         [[buffer(6)]],
    device uint32_t* ind_dn         [[buffer(7)]],
    constant MoePfSortParams& p     [[buffer(8)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint cnt[256];
    threadgroup uint off[256], t_cnt[256], t_off[256];
    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = p.R * p.topk;
    for (uint i = tid; i < total; i += 256u) {
        atomic_fetch_add_explicit(&cnt[indices[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint sum_m = 0u, sum_t = 0u;
        for (uint e = 0u; e < 256u; ++e) {
            uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            off[e] = sum_m; sum_m += c;
            uint nt = (c + 63u) >> 6;
            t_cnt[e] = nt; t_off[e] = sum_t; sum_t += nt;
            atomic_store_explicit(&cnt[e], off[e], memory_order_relaxed);
        }
        ind_up[0] = sum_t * p.up_n_tiles; ind_up[1] = 1u; ind_up[2] = 1u; // 2048/32 = 64 (BN=32) or 32 (BN=64)
        ind_dn[0] = sum_t * p.dn_n_tiles; ind_dn[1] = 1u; ind_dn[2] = 1u; // 6144/64 = 96
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_nt = t_cnt[tid], my_m0 = off[tid];
    uint my_c  = (tid < 255u ? off[tid + 1u] : total) - my_m0;
    uint my_t0 = t_off[tid];
    for (uint ti = 0u; ti < my_nt; ++ti) {
        tile_exp[my_t0 + ti] = tid;
        tile_m0[my_t0 + ti]  = my_m0 + ti * 64u;
        tile_mc[my_t0 + ti]  = min(64u, my_c - ti * 64u);
    }

    for (uint i = tid; i < total; i += 256u) {
        uint e = indices[i];
        uint dst = atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
        sorted_tok[dst] = i / p.topk;
        inv_pos[i] = dst;
    }
}

struct GatherXParams { uint32_t H; };
kernel void moe_pf_gather_x(
    device const bfloat* x            [[buffer(0)]],
    device const uint32_t* sorted_tok [[buffer(1)]],
    device bfloat* x_packed           [[buffer(2)]],
    constant GatherXParams& p         [[buffer(3)]],
    uint row                          [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint tok = sorted_tok[row];
    uint H8 = p.H >> 3;
    device const ulong2* src = (device const ulong2*)(x + (uint64_t)tok * p.H);
    device ulong2* dst       = (device ulong2*)(x_packed + (uint64_t)row * p.H);
    for (uint i = tid; i < H8; i += 256u) dst[i] = src[i];
}

// Grouped NAX Gate+Up+SwiGLU: Dynamic 3-way BM=32/64/128 + staggered G/U overlap!
template <int BM>
inline void moe_pf_up_impl(
    device bfloat* x_packed,
    device const uint32_t* Wg, device const bfloat* Sg, device const bfloat* Bg,
    device const uint32_t* Wu, device const bfloat* Su, device const bfloat* Bu,
    device bfloat* act_packed,
    threadgroup bfloat* smW_g, threadgroup bfloat* smW_u,
    uint e, uint m0, int32_t mc, uint n0, uint tid
) {
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x_packed + (uint64_t)m0 * 6144u, dextents<int32_t, 2>(6144, mc));
    auto tSmG = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_g, extents<int32_t, 64, 64>());
    auto tSmU = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_u, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmG), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmU), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    uint r_loc = tid >> 1;
    uint c_off = (tid & 1u) * 32u;
    uint64_t r_glob = (uint64_t)e * 2048ull + n0 + r_loc;

    for (uint k0 = 0u; k0 < 6144u; k0 += 64u) {
        uint g = k0 >> 6;
        float gsc = (float)Sg[r_glob * 96u + g], gbi = (float)Bg[r_glob * 96u + g];
        uint4 qg = *(device const uint4*)(Wg + r_glob * 768u + ((k0 + c_off) >> 3));
        threadgroup bfloat4* dg = (threadgroup bfloat4*)(smW_g + r_loc * 64u + c_off);
        unpack_u4_8_to_bf4(qg.x, gsc, gbi, dg + 0u); unpack_u4_8_to_bf4(qg.y, gsc, gbi, dg + 2u);
        unpack_u4_8_to_bf4(qg.z, gsc, gbi, dg + 4u); unpack_u4_8_to_bf4(qg.w, gsc, gbi, dg + 6u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, 0);
        op.run(mA, tSmG, cG);

        float usc = (float)Su[r_glob * 96u + g], ubi = (float)Bu[r_glob * 96u + g];
        uint4 qu = *(device const uint4*)(Wu + r_glob * 768u + ((k0 + c_off) >> 3));
        threadgroup bfloat4* du = (threadgroup bfloat4*)(smW_u + r_loc * 64u + c_off);
        unpack_u4_8_to_bf4(qu.x, usc, ubi, du + 0u); unpack_u4_8_to_bf4(qu.y, usc, ubi, du + 2u);
        unpack_u4_8_to_bf4(qu.z, usc, ubi, du + 4u); unpack_u4_8_to_bf4(qu.w, usc, ubi, du + 6u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mA, tSmU, cU);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 2048u) {
                float gv = (float)(bfloat)cG[i], uv = (float)(bfloat)cU[i];
                act_packed[(uint64_t)(m0 + (uint)row) * 2048u + col] = (bfloat)(silu_f32(gv) * uv);
            }
        }
    }
}

kernel void moe_pf_up_nax_mlx4(
    device bfloat* x_packed         [[buffer(0)]],
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* tile_exp [[buffer(7)]],
    device const uint32_t* tile_m0  [[buffer(8)]],
    device const uint32_t* tile_mc  [[buffer(9)]],
    device bfloat* act_packed       [[buffer(10)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 5;
    uint n_tile = flat & 31u; // 2048 / 64 = 32
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    uint n0 = n_tile * 64u;
    threadgroup bfloat smW_g[4096], smW_u[4096];
    if (mc <= 32) {
        moe_pf_up_impl<32>(x_packed, Wg, Sg, Bg, Wu, Su, Bu, act_packed, smW_g, smW_u, e, m0, mc, n0, tid);
    } else if (mc <= 64) {
        moe_pf_up_impl<64>(x_packed, Wg, Sg, Bg, Wu, Su, Bu, act_packed, smW_g, smW_u, e, m0, mc, n0, tid);
    } else {
        moe_pf_up_impl<64>(x_packed, Wg, Sg, Bg, Wu, Su, Bu, act_packed, smW_g, smW_u, e, m0, 64, n0, tid);
        moe_pf_up_impl<64>(x_packed, Wg, Sg, Bg, Wu, Su, Bu, act_packed, smW_g, smW_u, e, m0 + 64u, mc - 64, n0, tid);
    }
}

// Zero-spill BN=32 BK=64 Grouped NAX Gate+Up+SwiGLU: ONLY 32 accs/thread (BM=64) / 16 (BM=32), 8 KB TG mem (2x occupancy!)
template <int BM>
inline void moe_pf_up_bn32_impl(
    device bfloat* x_packed,
    device const uint32_t* Wg, device const bfloat* Sg, device const bfloat* Bg,
    device const uint32_t* Wu, device const bfloat* Su, device const bfloat* Bu,
    device bfloat* act_packed,
    threadgroup bfloat* smW_g, threadgroup bfloat* smW_u,
    uint e, uint m0, int32_t mc, uint n0, uint tid
) {
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x_packed + (uint64_t)m0 * 6144u, dextents<int32_t, 2>(6144, mc));
    auto tSmG = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_g, extents<int32_t, 64, 32>());
    auto tSmU = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_u, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmG), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmU), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    uint r_loc = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) * 16u;  // 0, 16, 32, 48
    uint64_t r_glob = (uint64_t)e * 2048ull + n0 + r_loc;

    for (uint k0 = 0u; k0 < 6144u; k0 += 64u) {
        uint g = k0 >> 6;
        float gsc = (float)Sg[r_glob * 96u + g], gbi = (float)Bg[r_glob * 96u + g];
        uint2 qg = *(device const uint2*)(Wg + r_glob * 768u + ((k0 + c_off) >> 3));
        threadgroup bfloat4* dg = (threadgroup bfloat4*)(smW_g + r_loc * 64u + c_off);
        unpack_u4_8_to_bf4(qg.x, gsc, gbi, dg + 0u);
        unpack_u4_8_to_bf4(qg.y, gsc, gbi, dg + 2u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, 0);
        op.run(mA, tSmG, cG);

        float usc = (float)Su[r_glob * 96u + g], ubi = (float)Bu[r_glob * 96u + g];
        uint2 qu = *(device const uint2*)(Wu + r_glob * 768u + ((k0 + c_off) >> 3));
        threadgroup bfloat4* du = (threadgroup bfloat4*)(smW_u + r_loc * 64u + c_off);
        unpack_u4_8_to_bf4(qu.x, usc, ubi, du + 0u);
        unpack_u4_8_to_bf4(qu.y, usc, ubi, du + 2u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mA, tSmU, cU);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 2048u) {
                float gv = (float)(bfloat)cG[i], uv = (float)(bfloat)cU[i];
                act_packed[(uint64_t)(m0 + (uint)row) * 2048u + col] = (bfloat)(silu_f32(gv) * uv);
            }
        }
    }
}

kernel void moe_pf_up_nax_bn32_mlx4(
    device bfloat* x_packed         [[buffer(0)]],
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* tile_exp [[buffer(7)]],
    device const uint32_t* tile_m0  [[buffer(8)]],
    device const uint32_t* tile_mc  [[buffer(9)]],
    device bfloat* act_packed       [[buffer(10)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 6;
    uint n_tile = flat & 63u; // 2048 / 32 = 64
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    uint n0 = n_tile * 32u;
    threadgroup bfloat smW_g[2048], smW_u[2048];
    if (mc <= 32) {
        moe_pf_up_bn32_impl<32>(x_packed, Wg, Sg, Bg, Wu, Su, Bu, act_packed, smW_g, smW_u, e, m0, mc, n0, tid);
    } else {
        moe_pf_up_bn32_impl<64>(x_packed, Wg, Sg, Bg, Wu, Su, Bu, act_packed, smW_g, smW_u, e, m0, mc, n0, tid);
    }
}

// Grouped NAX Down: Dynamic 3-way BM=32/64/128 + double-buffered smW!
template <int BM>
inline void moe_pf_dn_impl(
    device bfloat* act_packed,
    device const uint32_t* Wd, device const bfloat* Sd, device const bfloat* Bd,
    device bfloat* y_packed, threadgroup bfloat* smW_pair,
    uint e, uint m0, int32_t mc, uint h0, uint tid
) {
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(act_packed + (uint64_t)m0 * 2048u, dextents<int32_t, 2>(2048, mc));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cD = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) if (cD.is_valid_element(i)) cD[i] = 0.0f;

    uint r_loc = tid >> 1;
    uint c_off = (tid & 1u) * 32u;
    uint64_t r_glob = (uint64_t)e * 6144ull + h0 + r_loc;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < 2048u; k0 += 64u) {
        uint g = k0 >> 6;
        float sc = (float)Sd[r_glob * 32u + g], bi = (float)Bd[r_glob * 32u + g];
        uint4 q = *(device const uint4*)(Wd + r_glob * 256u + ((k0 + c_off) >> 3));
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u); unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
        unpack_u4_8_to_bf4(q.z, sc, bi, dst + 4u); unpack_u4_8_to_bf4(q.w, sc, bi, dst + 6u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, 0);
        if (buf == 0u) op.run(mA, tSmW0, cD);
        else           op.run(mA, tSmW1, cD);
        buf ^= 1u;
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) {
            auto idx = cD.get_multidimensional_index(i);
            uint col = h0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 6144u) {
                y_packed[(uint64_t)(m0 + (uint)row) * 6144u + col] = (bfloat)cD[i];
            }
        }
    }
}

kernel void moe_pf_dn_nax_mlx4(
    device bfloat* act_packed       [[buffer(0)]],
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* tile_exp [[buffer(4)]],
    device const uint32_t* tile_m0  [[buffer(5)]],
    device const uint32_t* tile_mc  [[buffer(6)]],
    device bfloat* y_packed         [[buffer(7)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat / 96u;
    uint n_tile = flat - m_tile * 96u; // 6144 / 64 = 96
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    uint h0 = n_tile * 64u;
    threadgroup bfloat smW_pair[8192];
    if (mc <= 32) {
        moe_pf_dn_impl<32>(act_packed, Wd, Sd, Bd, y_packed, smW_pair, e, m0, mc, h0, tid);
    } else {
        moe_pf_dn_impl<64>(act_packed, Wd, Sd, Bd, y_packed, smW_pair, e, m0, mc, h0, tid);
    }
}

// Prefill combine + shared + residual add + optional next layer RMSNorm!
// Grid = (R), TG = (256)
kernel void moe_pf_combine_add_norm(
    device const bfloat* y_packed  [[buffer(0)]], // [R*8, 6144]
    device const uint32_t* inv_pos [[buffer(1)]], // [R*8]
    device const bfloat* scores    [[buffer(2)]], // [R*8]
    device const bfloat* sh_out    [[buffer(3)]], // [R, 6144]
    device bfloat* h_res           [[buffer(4)]], // [R, 6144]
    device const bfloat* next_nw   [[buffer(5)]], // [6144]
    device bfloat* next_x          [[buffer(6)]], // [R, 6144]
    constant MoeCombNormParams& p  [[buffer(7)]],
    uint r                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    uint base_slot = r * 8u;
    uint H8 = p.H >> 3; // 768
    device ulong2* hr = (device ulong2*)(h_res + (uint64_t)r * p.H);
    device const ulong2* sh = (device const ulong2*)(sh_out + (uint64_t)r * p.H);
    uint p_rows[8];
    float scs[8];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        p_rows[k] = inv_pos[base_slot + k];
        scs[k] = (float)scores[base_slot + k];
    }
    float ss = 0.0f;
    for (uint i = tid; i < H8; i += 256u) {
        ulong2 sh_raw = sh[i];
        float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            ulong2 yr = ((device const ulong2*)(y_packed + (uint64_t)p_rows[k] * p.H))[i];
            acc0 += float4(as_type<bfloat4>(yr.x)) * scs[k];
            acc1 += float4(as_type<bfloat4>(yr.y)) * scs[k];
        }
        float4 s0 = float4(bfloat4(acc0)) + float4(as_type<bfloat4>(sh_raw.x));
        float4 s1 = float4(bfloat4(acc1)) + float4(as_type<bfloat4>(sh_raw.y));
        ulong2 h_old = hr[i];
        bfloat4 r0 = bfloat4(float4(as_type<bfloat4>(h_old.x)) + float4(bfloat4(s0)));
        bfloat4 r1 = bfloat4(float4(as_type<bfloat4>(h_old.y)) + float4(bfloat4(s1)));
        hr[i] = ulong2(as_type<uint64_t>(r0), as_type<uint64_t>(r1));
        float4 f0 = float4(r0), f1 = float4(r1);
        ss += dot(f0, f0) + dot(f1, f1);
    }
    if (p.has_next_norm) {
        threadgroup float sbuf[8];
        float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.H + p.eps);
        uint H4 = p.H >> 2;
        device const bfloat4* hp4 = (device const bfloat4*)(h_res + (uint64_t)r * p.H);
        device const bfloat4* nw4 = (device const bfloat4*)next_nw;
        device bfloat4* nx4 = (device bfloat4*)(next_x + (uint64_t)r * p.H);
        for (uint i = tid; i < H4; i += 256u) {
            nx4[i] = bfloat4(float4(hp4[i]) * inv * float4(nw4[i]));
        }
    }
}

// ============================================================================
// 7. Two-Stage GPU Argmax over F32 Logits [B, V]
// ============================================================================
struct ArgmaxParams { uint32_t B, V, blocks; };

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* blk_val      [[buffer(1)]],
    device int32_t* blk_idx    [[buffer(2)]],
    constant ArgmaxParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B || tgid.x >= p.blocks) return;
    uint chunk = (p.V + p.blocks - 1u) / p.blocks;
    uint start = tgid.x * chunk;
    uint end = min(start + chunk, p.V);
    device const float* row = logits + (uint64_t)b * p.V;

    float bv = -INFINITY; int32_t bi = 0;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > bv) { bv = v; bi = (int32_t)i; }
    }
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(bv, off); int32_t oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si[lane] : 0;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off); int32_t oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0u) {
            blk_val[(uint64_t)b * p.blocks + tgid.x] = v;
            blk_idx[(uint64_t)b * p.blocks + tgid.x] = idx;
        }
    }
}

kernel void argmax_f32_stage2(
    device const float* blk_val   [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* out_ids       [[buffer(2)]],
    constant ArgmaxParams& p      [[buffer(3)]],
    uint b                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (b >= p.B) return;
    device const float* rv = blk_val + (uint64_t)b * p.blocks;
    device const int32_t* ri = blk_idx + (uint64_t)b * p.blocks;
    float bv = (tid < p.blocks) ? rv[tid] : -INFINITY;
    int32_t bi = (tid < p.blocks) ? ri[tid] : 0;
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(bv, off); int32_t oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si[lane] : 0;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off); int32_t oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0u) out_ids[b] = idx;
    }
}

// ============================================================================
// 8. Exp 2 High-Throughput Decode & NAX Prefill Kernels
// ============================================================================

// 4-row/SG half4 embed_q + q_pe RoPE for B=1..4 (zero TG barrier, 2048 TGs across 80 cores!)
// Grid = (64 * 32 = 2048, 1), TG = (128)
template <uint NB>
inline void mla_absorb_dec_impl(
    device const bfloat* Q, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const float* inv_freq, device const uint32_t* pos_ids, device bfloat* q_lat,
    uint h, uint tile, uint sg, uint lane
) {
    if (tile == 0u && sg == 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* qpe = Q + ((uint64_t)i * 64u + h) * 256u + 192u;
            float x0 = (float)qpe[lane * 2u + 0u];
            float x1 = (float)qpe[lane * 2u + 1u];
            float ang = (float)pos_ids[i] * inv_freq[lane];
            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
            device bfloat* dst_pe = q_lat + ((uint64_t)i * 64u + h) * 576u + 512u;
            dst_pe[lane * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
            dst_pe[lane * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
        }
    }
    uint rb = tile * 16u + sg * 4u;
    bool active = (lane < 24u);
    uint g = min(lane >> 3, 2u);
    uint col = active ? (lane * 8u) : 0u;
    device const uint32_t* wh = W + (uint64_t)h * 512u * 24u;
    device const bfloat*   sh = S + (uint64_t)h * 512u * 3u;
    device const bfloat*   bh = B_bias + (uint64_t)h * 512u * 3u;

    uint q0 = active ? wh[(uint64_t)(rb + 0u) * 24u + lane] : 0u;
    uint q1 = active ? wh[(uint64_t)(rb + 1u) * 24u + lane] : 0u;
    uint q2 = active ? wh[(uint64_t)(rb + 2u) * 24u + lane] : 0u;
    uint q3 = active ? wh[(uint64_t)(rb + 3u) * 24u + lane] : 0u;
    float sc0 = active ? (float)sh[(uint64_t)(rb + 0u) * 3u + g] : 0.0f, bi0 = active ? (float)bh[(uint64_t)(rb + 0u) * 3u + g] : 0.0f;
    float sc1 = active ? (float)sh[(uint64_t)(rb + 1u) * 3u + g] : 0.0f, bi1 = active ? (float)bh[(uint64_t)(rb + 1u) * 3u + g] : 0.0f;
    float sc2 = active ? (float)sh[(uint64_t)(rb + 2u) * 3u + g] : 0.0f, bi2 = active ? (float)bh[(uint64_t)(rb + 2u) * 3u + g] : 0.0f;
    float sc3 = active ? (float)sh[(uint64_t)(rb + 3u) * 3u + g] : 0.0f, bi3 = active ? (float)bh[(uint64_t)(rb + 3u) * 3u + g] : 0.0f;

    half4 we0 = half4(as_type<uchar4>(q0 & 0x0F0F0F0Fu)), wo0 = half4(as_type<uchar4>((q0 >> 4) & 0x0F0F0F0Fu));
    half4 we1 = half4(as_type<uchar4>(q1 & 0x0F0F0F0Fu)), wo1 = half4(as_type<uchar4>((q1 >> 4) & 0x0F0F0F0Fu));
    half4 we2 = half4(as_type<uchar4>(q2 & 0x0F0F0F0Fu)), wo2 = half4(as_type<uchar4>((q2 >> 4) & 0x0F0F0F0Fu));
    half4 we3 = half4(as_type<uchar4>(q3 & 0x0F0F0F0Fu)), wo3 = half4(as_type<uchar4>((q3 >> 4) & 0x0F0F0F0Fu));

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (active) {
            ulong2 xr = *(device const ulong2*)(Q + ((uint64_t)i * 64u + h) * 256u + col);
            half4 x0 = half4(as_type<bfloat4>(xr.x)), x1 = half4(as_type<bfloat4>(xr.y));
            half4 xe = half4(x0.x, x0.z, x1.x, x1.z), xo = half4(x0.y, x0.w, x1.y, x1.w);
            half4 xs = xe + xo;
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            a0 = fma((float)dot(we0, xe) + (float)dot(wo0, xo), sc0, sx * bi0);
            a1 = fma((float)dot(we1, xe) + (float)dot(wo1, xo), sc1, sx * bi1);
            a2 = fma((float)dot(we2, xe) + (float)dot(wo2, xo), sc2, sx * bi2);
            a3 = fma((float)dot(we3, xe) + (float)dot(wo3, xo), sc3, sx * bi3);
        }
        float o0 = simd_sum(a0), o1 = simd_sum(a1), o2 = simd_sum(a2), o3 = simd_sum(a3);
        if (lane == 0u) {
            device bfloat* dst = q_lat + ((uint64_t)i * 64u + h) * 576u + rb;
            dst[0] = (bfloat)o0; dst[1] = (bfloat)o1; dst[2] = (bfloat)o2; dst[3] = (bfloat)o3;
        }
    }
}

kernel void mla_absorb_q_rope_dec_mlx4(
    device const bfloat* Q         [[buffer(0)]],
    device const uint32_t* W       [[buffer(1)]],
    device const bfloat* S         [[buffer(2)]],
    device const bfloat* B_bias    [[buffer(3)]],
    device const float* inv_freq   [[buffer(4)]],
    device const uint32_t* pos_ids [[buffer(5)]],
    device bfloat* q_lat           [[buffer(6)]],
    constant MlaHeadProjParams& p  [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint flat = stripe_tile_id(tgid, 2048u);
    uint h = flat >> 5;
    uint tile = flat & 31u;
    switch (p.B) {
        case 1u: mla_absorb_dec_impl<1u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 2u: mla_absorb_dec_impl<2u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 3u: mla_absorb_dec_impl<3u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        default: mla_absorb_dec_impl<4u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
    }
}

kernel void mla_absorb_q_rope_dec_hi_mlx4(
    device const bfloat* Q         [[buffer(0)]],
    device const uint32_t* W       [[buffer(1)]],
    device const bfloat* S         [[buffer(2)]],
    device const bfloat* B_bias    [[buffer(3)]],
    device const float* inv_freq   [[buffer(4)]],
    device const uint32_t* pos_ids [[buffer(5)]],
    device bfloat* q_lat           [[buffer(6)]],
    constant MlaHeadProjParams& p  [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint flat = stripe_tile_id(tgid, 2048u);
    uint h = flat >> 5;
    uint tile = flat & 31u;
    switch (p.B) {
        case 5u:  mla_absorb_dec_impl<5u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 6u:  mla_absorb_dec_impl<6u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 7u:  mla_absorb_dec_impl<7u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 8u:  mla_absorb_dec_impl<8u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 9u:  mla_absorb_dec_impl<9u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 10u: mla_absorb_dec_impl<10u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 11u: mla_absorb_dec_impl<11u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        default:  mla_absorb_dec_impl<12u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
    }
}

// 4-row/SG half4 unembed_out for B=1..4 (zero TG barrier, 1024 TGs across 80 cores!)
// Grid = (64 * 16 = 1024, 1), TG = (128)
template <uint NB>
inline void mla_unembed_dec_impl(
    device const bfloat* o_lat, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device bfloat* out, uint h, uint tile, uint sg, uint lane
) {
    uint rb = tile * 16u + sg * 4u;
    uint col = lane * 16u;
    uint g = lane >> 2;
    uint ko = col >> 3;
    device const uint32_t* wh = W + (uint64_t)h * 256u * 64u;
    device const bfloat*   sh = S + (uint64_t)h * 256u * 8u;
    device const bfloat*   bh = B_bias + (uint64_t)h * 256u * 8u;

    uint2 q0 = *(device const uint2*)(wh + (uint64_t)(rb + 0u) * 64u + ko);
    uint2 q1 = *(device const uint2*)(wh + (uint64_t)(rb + 1u) * 64u + ko);
    uint2 q2 = *(device const uint2*)(wh + (uint64_t)(rb + 2u) * 64u + ko);
    uint2 q3 = *(device const uint2*)(wh + (uint64_t)(rb + 3u) * 64u + ko);
    float sc0 = (float)sh[(uint64_t)(rb + 0u) * 8u + g], bi0 = (float)bh[(uint64_t)(rb + 0u) * 8u + g];
    float sc1 = (float)sh[(uint64_t)(rb + 1u) * 8u + g], bi1 = (float)bh[(uint64_t)(rb + 1u) * 8u + g];
    float sc2 = (float)sh[(uint64_t)(rb + 2u) * 8u + g], bi2 = (float)bh[(uint64_t)(rb + 2u) * 8u + g];
    float sc3 = (float)sh[(uint64_t)(rb + 3u) * 8u + g], bi3 = (float)bh[(uint64_t)(rb + 3u) * 8u + g];

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        device const ulong2* xp = (device const ulong2*)(o_lat + ((uint64_t)i * 64u + h) * 512u + col);
        ulong2 x01 = xp[0], x23 = xp[1];
        half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
        half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
        half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
        half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
        half4 xs = (xe0 + xo0) + (xe1 + xo1);
        float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
        float d0 = ((float)dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float d1 = ((float)dot(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float d2 = ((float)dot(half4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q2.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q2.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float d3 = ((float)dot(half4(as_type<uchar4>(q3.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q3.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q3.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q3.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float o0 = simd_sum(fma(d0, sc0, sx * bi0));
        float o1 = simd_sum(fma(d1, sc1, sx * bi1));
        float o2 = simd_sum(fma(d2, sc2, sx * bi2));
        float o3 = simd_sum(fma(d3, sc3, sx * bi3));
        if (lane == 0u) {
            device bfloat* dst = out + ((uint64_t)i * 64u + h) * 256u + rb;
            dst[0] = (bfloat)o0; dst[1] = (bfloat)o1; dst[2] = (bfloat)o2; dst[3] = (bfloat)o3;
        }
    }
}

kernel void mla_unembed_out_dec_mlx4(
    device const bfloat* o_lat     [[buffer(0)]],
    device const uint32_t* W       [[buffer(1)]],
    device const bfloat* S         [[buffer(2)]],
    device const bfloat* B_bias    [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant MlaHeadProjParams& p  [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint flat = stripe_tile_id(tgid, 1024u);
    uint h = flat >> 4;
    uint tile = flat & 15u;
    switch (p.B) {
        case 1u: mla_unembed_dec_impl<1u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 2u: mla_unembed_dec_impl<2u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 3u: mla_unembed_dec_impl<3u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        default: mla_unembed_dec_impl<4u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
    }
}

kernel void mla_unembed_out_dec_hi_mlx4(
    device const bfloat* o_lat     [[buffer(0)]],
    device const uint32_t* W       [[buffer(1)]],
    device const bfloat* S         [[buffer(2)]],
    device const bfloat* B_bias    [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant MlaHeadProjParams& p  [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint flat = stripe_tile_id(tgid, 1024u);
    uint h = flat >> 4;
    uint tile = flat & 15u;
    switch (p.B) {
        case 5u:  mla_unembed_dec_impl<5u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 6u:  mla_unembed_dec_impl<6u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 7u:  mla_unembed_dec_impl<7u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 8u:  mla_unembed_dec_impl<8u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 9u:  mla_unembed_dec_impl<9u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 10u: mla_unembed_dec_impl<10u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 11u: mla_unembed_dec_impl<11u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        default:  mla_unembed_dec_impl<12u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
    }
}

// NAX 64x64x64 Batched-Head embed_q + q_pe RoPE for prefill (B > 8)!
// Grid = (8, ceil(B/64), 64), TG = (128)
kernel void mla_absorb_q_rope_nax_mlx4(
    device const bfloat* Q         [[buffer(0)]], // [B, 64, 256]
    device const uint32_t* W       [[buffer(1)]], // [64, 512, 24]
    device const bfloat* S         [[buffer(2)]], // [64, 512, 3]
    device const bfloat* B_bias    [[buffer(3)]], // [64, 512, 3]
    device const float* inv_freq   [[buffer(4)]], // [32]
    device const uint32_t* pos_ids [[buffer(5)]], // [B]
    device bfloat* q_lat           [[buffer(6)]], // [B, 64, 576]
    constant MlaHeadProjParams& p  [[buffer(7)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint n_tile = tgid.x; // 0..7 -> n0 = n_tile * 64
    uint m0 = tgid.y * 64u;
    uint h  = tgid.z;
    if (m0 >= p.B || h >= 64u) return;
    uint mc = min(64u, p.B - m0);
    uint n0 = n_tile * 64u;

    // Tile 0 also rotates q_pe[m0..m0+mc-1, h, 0..63] -> q_lat[m0..m0+mc-1, h, 512..575]
    if (n_tile == 0u) {
        uint pair = tid & 31u;
        uint r_start = tid >> 5; // 0..3
        for (uint r = r_start; r < mc; r += 4u) {
            device const bfloat* qpe = Q + ((uint64_t)(m0 + r) * 64u + h) * 256u + 192u;
            float x0 = (float)qpe[pair * 2u + 0u];
            float x1 = (float)qpe[pair * 2u + 1u];
            float ang = (float)pos_ids[m0 + r] * inv_freq[pair];
            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
            device bfloat* dst_pe = q_lat + ((uint64_t)(m0 + r) * 64u + h) * 576u + 512u;
            dst_pe[pair * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
            dst_pe[pair * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
        }
    }

    threadgroup bfloat smQ[4096]; // 64x64 BF16 = 8 KB
    threadgroup bfloat smW[4096]; // 64x64 BF16 = 8 KB
    auto tSmQ = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smQ, extents<int32_t, 64, 64>());
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tSmQ), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint r_loc = tid >> 1;          // 0..63
    uint c_off = (tid & 1u) * 32u;  // 0 or 32
    uint r_glob_w = n0 + r_loc;
    device const uint32_t* wh = W + ((uint64_t)h * 512u + r_glob_w) * 24u;
    device const bfloat*   sh = S + ((uint64_t)h * 512u + r_glob_w) * 3u;
    device const bfloat*   bh = B_bias + ((uint64_t)h * 512u + r_glob_w) * 3u;

    for (uint k0 = 0u; k0 < 192u; k0 += 64u) {
        // Load 32 BF16 = 64B (4 x ulong2) into smQ
        threadgroup ulong2* dq = (threadgroup ulong2*)(smQ + r_loc * 64u + c_off);
        if (r_loc < mc) {
            device const ulong2* sq = (device const ulong2*)(Q + ((uint64_t)(m0 + r_loc) * 64u + h) * 256u + k0 + c_off);
            dq[0] = sq[0]; dq[1] = sq[1]; dq[2] = sq[2]; dq[3] = sq[3];
        } else {
            dq[0] = ulong2(0ull); dq[1] = ulong2(0ull); dq[2] = ulong2(0ull); dq[3] = ulong2(0ull);
        }
        // Unpack 32 Q4 -> smW
        uint g = k0 >> 6;
        float sc = (float)sh[g], bi = (float)bh[g];
        uint4 q = *(device const uint4*)(wh + ((k0 + c_off) >> 3));
        threadgroup bfloat4* dw = (threadgroup bfloat4*)(smW + r_loc * 64u + c_off);
        unpack_u4_8_to_bf4(q.x, sc, bi, dw + 0u);
        unpack_u4_8_to_bf4(q.y, sc, bi, dw + 2u);
        unpack_u4_8_to_bf4(q.z, sc, bi, dw + 4u);
        unpack_u4_8_to_bf4(q.w, sc, bi, dw + 6u);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tSmQ, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = (uint)idx[1];
            if (row < mc && col < 512u) {
                q_lat[((uint64_t)(m0 + row) * 64u + h) * 576u + col] = (bfloat)cC[i];
            }
        }
    }
}

// NAX 64x64x64 Batched-Head unembed_out for prefill (B > 8)!
// Grid = (4, ceil(B/64), 64), TG = (128)
kernel void mla_unembed_out_nax_mlx4(
    device const bfloat* o_lat     [[buffer(0)]], // [B, 64, 512]
    device const uint32_t* W       [[buffer(1)]], // [64, 256, 64]
    device const bfloat* S         [[buffer(2)]], // [64, 256, 8]
    device const bfloat* B_bias    [[buffer(3)]], // [64, 256, 8]
    device bfloat* out             [[buffer(4)]], // [B, 64, 256]
    constant MlaHeadProjParams& p  [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint n_tile = tgid.x; // 0..3 -> n0 = n_tile * 64
    uint m0 = tgid.y * 64u;
    uint h  = tgid.z;
    if (m0 >= p.B || h >= 64u) return;
    uint mc = min(64u, p.B - m0);
    uint n0 = n_tile * 64u;

    threadgroup bfloat smO[4096];
    threadgroup bfloat smW[4096];
    auto tSmO = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smO, extents<int32_t, 64, 64>());
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tSmO), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint r_loc = tid >> 1;
    uint c_off = (tid & 1u) * 32u;
    uint r_glob_w = n0 + r_loc;
    device const uint32_t* wh = W + ((uint64_t)h * 256u + r_glob_w) * 64u;
    device const bfloat*   sh = S + ((uint64_t)h * 256u + r_glob_w) * 8u;
    device const bfloat*   bh = B_bias + ((uint64_t)h * 256u + r_glob_w) * 8u;

    for (uint k0 = 0u; k0 < 512u; k0 += 64u) {
        threadgroup ulong2* do_p = (threadgroup ulong2*)(smO + r_loc * 64u + c_off);
        if (r_loc < mc) {
            device const ulong2* so_p = (device const ulong2*)(o_lat + ((uint64_t)(m0 + r_loc) * 64u + h) * 512u + k0 + c_off);
            do_p[0] = so_p[0]; do_p[1] = so_p[1]; do_p[2] = so_p[2]; do_p[3] = so_p[3];
        } else {
            do_p[0] = ulong2(0ull); do_p[1] = ulong2(0ull); do_p[2] = ulong2(0ull); do_p[3] = ulong2(0ull);
        }
        uint g = k0 >> 6;
        float sc = (float)sh[g], bi = (float)bh[g];
        uint4 q = *(device const uint4*)(wh + ((k0 + c_off) >> 3));
        threadgroup bfloat4* dw = (threadgroup bfloat4*)(smW + r_loc * 64u + c_off);
        unpack_u4_8_to_bf4(q.x, sc, bi, dw + 0u);
        unpack_u4_8_to_bf4(q.y, sc, bi, dw + 2u);
        unpack_u4_8_to_bf4(q.z, sc, bi, dw + 4u);
        unpack_u4_8_to_bf4(q.w, sc, bi, dw + 6u);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tSmO, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = (uint)idx[1];
            if (row < mc && col < 256u) {
                out[((uint64_t)(m0 + row) * 64u + h) * 256u + col] = (bfloat)cC[i];
            }
        }
    }
}

// Direct B=1 MoE gate+up+SwiGLU (NO dedup kernel, NO indirect dispatch! Grid = (8 * 256 = 2048), TG = (128))
kernel void moe_up_swiglu_b1_mlx4(
    device const bfloat* x         [[buffer(0)]],
    device const uint32_t* Wg      [[buffer(1)]],
    device const bfloat* Sg        [[buffer(2)]],
    device const bfloat* Bg        [[buffer(3)]],
    device const uint32_t* Wu      [[buffer(4)]],
    device const bfloat* Su        [[buffer(5)]],
    device const bfloat* Bu        [[buffer(6)]],
    device const uint32_t* indices [[buffer(7)]], // [8]
    device bfloat* act_out         [[buffer(8)]], // [8, 2048]
    constant MoeDecParams& p       [[buffer(9)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint tiles_per_e = p.N >> 3; // 256
    uint total_tiles = 8u * tiles_per_e;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint slot = flat / tiles_per_e;
    uint rb = (flat - slot * tiles_per_e) * 8u + sg * 2u;
    uint exp_id = indices[slot];
    uint kw = p.H >> 3;
    uint kg = p.H >> 6;
    uint64_t r0 = (uint64_t)exp_id * p.N + rb;
    uint64_t r1 = r0 + 1ull;

    device const uint32_t* wg0 = Wg + r0 * kw, *wg1 = Wg + r1 * kw;
    device const bfloat*   sg0 = Sg + r0 * kg, *sg1 = Sg + r1 * kg;
    device const bfloat*   bg0 = Bg + r0 * kg, *bg1 = Bg + r1 * kg;
    device const uint32_t* wu0 = Wu + r0 * kw, *wu1 = Wu + r1 * kw;
    device const bfloat*   su0 = Su + r0 * kg, *su1 = Su + r1 * kg;
    device const bfloat*   bu0 = Bu + r0 * kg, *bu1 = Bu + r1 * kg;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6, ko = k >> 3;
        device const ulong2* xp = (device const ulong2*)(x + k);
        ulong2 x01 = xp[0], x23 = xp[1];
        half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
        half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
        half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
        half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
        half4 xs = (xe0 + xo0) + (xe1 + xo1);
        float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
        uint2 qg0 = *(device const uint2*)(wg0 + ko), qg1 = *(device const uint2*)(wg1 + ko);
        uint2 qu0 = *(device const uint2*)(wu0 + ko), qu1 = *(device const uint2*)(wu1 + ko);
        ag0 = fma(((float)dot(half4(as_type<uchar4>(qg0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qg0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                + ((float)dot(half4(as_type<uchar4>(qg0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qg0.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)sg0[g], fma(sx, (float)bg0[g], ag0));
        ag1 = fma(((float)dot(half4(as_type<uchar4>(qg1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qg1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                + ((float)dot(half4(as_type<uchar4>(qg1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qg1.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)sg1[g], fma(sx, (float)bg1[g], ag1));
        au0 = fma(((float)dot(half4(as_type<uchar4>(qu0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qu0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                + ((float)dot(half4(as_type<uchar4>(qu0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qu0.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)su0[g], fma(sx, (float)bu0[g], au0));
        au1 = fma(((float)dot(half4(as_type<uchar4>(qu1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qu1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                + ((float)dot(half4(as_type<uchar4>(qu1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qu1.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)su1[g], fma(sx, (float)bu1[g], au1));
    }
    float gv0 = (float)(bfloat)simd_sum(ag0), uv0 = (float)(bfloat)simd_sum(au0);
    float gv1 = (float)(bfloat)simd_sum(ag1), uv1 = (float)(bfloat)simd_sum(au1);
    if (lane == 0u) {
        act_out[(uint64_t)slot * p.N + rb]      = (bfloat)(silu_f32(gv0) * uv0);
        act_out[(uint64_t)slot * p.N + rb + 1u] = (bfloat)(silu_f32(gv1) * uv1);
    }
}

// Direct B=1 MoE down (4 rows/SG half4, NO dedup, NO indirect! Grid = (8 * 384 = 3072), TG = (128))
kernel void moe_dn_b1_mlx4(
    device const bfloat* act       [[buffer(0)]], // [8, 2048]
    device const uint32_t* Wd      [[buffer(1)]],
    device const bfloat* Sd        [[buffer(2)]],
    device const bfloat* Bd        [[buffer(3)]],
    device const uint32_t* indices [[buffer(4)]], // [8]
    device const bfloat* weights   [[buffer(5)]], // [8]
    device float* y_slot_out       [[buffer(6)]], // [1, H, 8]
    constant MoeDecParams& p       [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint tiles_per_e = p.H >> 4; // 384
    uint total_tiles = 8u * tiles_per_e;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint slot = flat / tiles_per_e;
    uint hb = (flat - slot * tiles_per_e) * 16u + sg * 4u;
    uint exp_id = indices[slot];
    float scr = (float)weights[slot];
    uint64_t rg0 = (uint64_t)exp_id * p.H + hb;
    uint kw = p.N >> 3;
    uint kg = p.N >> 6;

    device const uint32_t* w0p = Wd + (rg0 + 0ull) * kw, *w1p = Wd + (rg0 + 1ull) * kw;
    device const uint32_t* w2p = Wd + (rg0 + 2ull) * kw, *w3p = Wd + (rg0 + 3ull) * kw;
    device const bfloat*   s0p = Sd + (rg0 + 0ull) * kg, *s1p = Sd + (rg0 + 1ull) * kg;
    device const bfloat*   s2p = Sd + (rg0 + 2ull) * kg, *s3p = Sd + (rg0 + 3ull) * kg;
    device const bfloat*   b0p = Bd + (rg0 + 0ull) * kg, *b1p = Bd + (rg0 + 1ull) * kg;
    device const bfloat*   b2p = Bd + (rg0 + 2ull) * kg, *b3p = Bd + (rg0 + 3ull) * kg;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 16u; k < p.N; k += 512u) {
        uint g = k >> 6, ko = k >> 3;
        device const ulong2* xp = (device const ulong2*)(act + (uint64_t)slot * p.N + k);
        ulong2 x01 = xp[0], x23 = xp[1];
        half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
        half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
        half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
        half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
        half4 xs = (xe0 + xo0) + (xe1 + xo1);
        float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
        uint2 q0 = *(device const uint2*)(w0p + ko);
        uint2 q1 = *(device const uint2*)(w1p + ko);
        uint2 q2 = *(device const uint2*)(w2p + ko);
        uint2 q3 = *(device const uint2*)(w3p + ko);
        float tv0 = ((float)dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                  + ((float)dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float tv1 = ((float)dot(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                  + ((float)dot(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float tv2 = ((float)dot(half4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q2.x >> 4) & 0x0F0F0F0Fu)), xo0))
                  + ((float)dot(half4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q2.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float tv3 = ((float)dot(half4(as_type<uchar4>(q3.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q3.x >> 4) & 0x0F0F0F0Fu)), xo0))
                  + ((float)dot(half4(as_type<uchar4>(q3.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q3.y >> 4) & 0x0F0F0F0Fu)), xo1));
        a0 = fma(tv0, (float)s0p[g], fma(sx, (float)b0p[g], a0));
        a1 = fma(tv1, (float)s1p[g], fma(sx, (float)b1p[g], a1));
        a2 = fma(tv2, (float)s2p[g], fma(sx, (float)b2p[g], a2));
        a3 = fma(tv3, (float)s3p[g], fma(sx, (float)b3p[g], a3));
    }
    float sv0 = (float)(bfloat)simd_sum(a0);
    float sv1 = (float)(bfloat)simd_sum(a1);
    float sv2 = (float)(bfloat)simd_sum(a2);
    float sv3 = (float)(bfloat)simd_sum(a3);
    if (lane == 0u) {
        uint64_t base = (uint64_t)hb * 8u + slot;
        y_slot_out[base +  0u] = sv0 * scr;
        y_slot_out[base +  8u] = sv1 * scr;
        y_slot_out[base + 16u] = sv2 * scr;
        y_slot_out[base + 24u] = sv3 * scr;
    }
}

// Single-Simdgroup NAX Flash MLA Prefill (Dense & Sparse top-2048, 128-key tiles, FP32-accurate p_hi+p_lo!)
// Grid = (2, B), TG = (256 = 8 SGs: 2 groups of 16 heads x 4 quarters of 128 keys / 512 latent dims!)
// Only 2 barriers per 128-key tile, ZERO smK TG staging!
template <int GM_HEADS>
inline void mla_sdpa_mpp_pf_impl(
    device const bfloat* q_lat,
    device const bfloat* kv_cache,
    device const int32_t* sel_idx,
    device const uint32_t* pos_ids,
    device const uint32_t* slot_ids,
    device bfloat* o_lat,
    constant MlaNaxPfParams& p,
    threadgroup int (&key_at)[2][128],
    threadgroup float (&red_max)[2][4][16],
    threadgroup float (&red_sum)[2][4][16],
    threadgroup half (&p_hi)[2][8][256],
    uint2 group,
    uint sg,
    uint lane
) {
    constexpr int GM_D = 576, GM_RANK = 512, GM_BK = 128;
    const uint row = group.y;
    const uint half_heads = group.x;
    if (row >= p.B || half_heads >= (uint)(GM_HEADS / 32)) return;

    const uint pos = pos_ids[row];
    const uint slot = slot_ids[row];
    const uint vis = pos + 1u;
    const bool use_sparse = (vis > p.topk);
    const int count = (int)(use_sparse ? p.topk : vis);
    const int tiles = (count + GM_BK - 1) / GM_BK;

    device const bfloat* keys = kv_cache + (uint64_t)slot * p.kv_stride;
    device const int32_t* list = use_sparse ? (sel_idx + (uint64_t)row * p.topk) : nullptr;

    const float scale_log2 = p.scale * 1.44269504088896341f;
    const uint tid = sg * 32u + lane;
    const int hg = (int)sg / 4;
    const int j4 = (int)sg % 4;
    const int head0 = (int)half_heads * 32 + hg * 16;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.get_left_input_cooperative_tensor<half, bfloat, float>();
    auto pb = pv_op.get_right_input_cooperative_tensor<half, bfloat, float>();
    auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};

    device const bfloat* query = q_lat + (uint64_t)row * GM_HEADS * GM_D;
    device const bfloat* qr0 = query + (uint64_t)(head0 + fm) * GM_D + fn;
    device const bfloat* qr1 = query + (uint64_t)(head0 + fm + 8) * GM_D + fn;

    const auto stage = [&](int t, int b) {
        if (tid < uint(GM_BK)) {
            const int at = t * GM_BK + (int)tid;
            int k = -1;
            if (at < count) {
                k = use_sparse ? (int)list[at] : at;
                if (k < 0 || k > (int)pos) k = -1;
            }
            key_at[b][tid] = k;
        }
    };

    if (tiles > 0) stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < tiles; ++t) {
        const int buf = t & 1;
        const int tile_keys = min(GM_BK, count - t * GM_BK);

        auto qa = qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto kb = qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto sc = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            int64_t ks[2][2];
            for (short tn = 0; tn < 2; ++tn)
                for (short i = 0; i < 2; ++i) {
                    const int k = key_at[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    ks[tn][i] = (int64_t)max(k, 0);
                }
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_D; kk += 16) {
                const bfloat4 qv0 = *(device const bfloat4*)(qr0 + kk);
                const bfloat4 qv1 = *(device const bfloat4*)(qr1 + kk);
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qv0[j];
                    qa[4 + j] = qv1[j];
                }
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(keys + ks[tn][i] * GM_D + fn + kk);
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = key_at[buf][j4 * 32 + tn * 16 + fn + j] >= 0 && (j4 * 32 + tn * 16 + fn + j) < tile_keys;

        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j)
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[hg][j4][fm] = pmx[0];
            red_max[hg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < tiles) stage(t + 1, buf ^ 1);

        float factor[2];
        float mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            const float candidate = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], candidate);
            factor[i] = (m_run[i] == -FLT_MAX) ? 0.0f : fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<half, 8> h;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i]) : 0.0f;
                    h[i * 4 + j] = half(e);
                    rs[i] += e;
                }
            const int step = j4 * 2 + tn;
            *reinterpret_cast<threadgroup vec<half, 8>*>(&p_hi[hg][step][lane * 8]) = h;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[hg][j4][fm] = rs[0];
            red_sum[hg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float sum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<half, 8> h = *reinterpret_cast<const threadgroup vec<half, 8>*>(&p_hi[hg][step][lane * 8]);
            for (short e = 0; e < 8; ++e) pa[e] = h[e];
            const int64_t k0 = (int64_t)max(key_at[buf][step * 16 + fm], 0);
            const int64_t k1 = (int64_t)max(key_at[buf][step * 16 + fm + 8], 0);

            for (short np = 0; np < 4; ++np) {
                for (short tn = 0; tn < 2; ++tn) {
                    const int at = j4 * 128 + np * 32 + tn * 16 + fn;
                    const bfloat4 a4 = *(device const bfloat4*)(keys + k0 * GM_D + at);
                    const bfloat4 b4 = *(device const bfloat4*)(keys + k1 * GM_D + at);
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = a4[j];
                        pb[tn * 8 + 4 + j] = b4[j];
                    }
                }
                if (np == 0)      pv_op.run(pa, pb, o0);
                else if (np == 1) pv_op.run(pa, pb, o1);
                else if (np == 2) pv_op.run(pa, pb, o2);
                else              pv_op.run(pa, pb, o3);
            }
        }
    }

    for (short i = 0; i < 2; ++i) {
        device bfloat* o = o_lat + ((uint64_t)row * GM_HEADS + (uint64_t)(head0 + fm + i * 8)) * GM_RANK + j4 * 128 + fn;
        const float inv_l = l_run[i] > 0.0f ? (1.0f / l_run[i]) : 0.0f;
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                o[tn * 16 + j]      = (bfloat)(o0[e] * inv_l);
                o[32 + tn * 16 + j] = (bfloat)(o1[e] * inv_l);
                o[64 + tn * 16 + j] = (bfloat)(o2[e] * inv_l);
                o[96 + tn * 16 + j] = (bfloat)(o3[e] * inv_l);
            }
    }
}

// GPU-side MTP chain step preparation (eliminates CPU roundtrip between draft steps!)
// Grid = (1), TG = (256)
kernel void mla_sdpa_mpp_pf(
    device const bfloat* q_lat      [[buffer(0)]],
    device const bfloat* kv_cache   [[buffer(1)]],
    device const int32_t* sel_idx   [[buffer(2)]],
    device const uint32_t* pos_ids  [[buffer(3)]],
    device const uint32_t* slot_ids [[buffer(4)]],
    device bfloat* o_lat            [[buffer(5)]],
    constant MlaNaxPfParams& p      [[buffer(6)]],
    uint2 group                     [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup int key_at[2][128];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup half p_hi[2][8][256];
    mla_sdpa_mpp_pf_impl<64>(q_lat, kv_cache, sel_idx, pos_ids, slot_ids, o_lat, p, key_at, red_max, red_sum, p_hi, group, sg, lane);
}

kernel void mla_sdpa_mpp_pf_32h(
    device const bfloat* q_lat      [[buffer(0)]],
    device const bfloat* kv_cache   [[buffer(1)]],
    device const int32_t* sel_idx   [[buffer(2)]],
    device const uint32_t* pos_ids  [[buffer(3)]],
    device const uint32_t* slot_ids [[buffer(4)]],
    device bfloat* o_lat            [[buffer(5)]],
    constant MlaNaxPfParams& p      [[buffer(6)]],
    uint2 group                     [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup int key_at[2][128];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup half p_hi[2][8][256];
    mla_sdpa_mpp_pf_impl<32>(q_lat, kv_cache, sel_idx, pos_ids, slot_ids, o_lat, p, key_at, red_max, red_sum, p_hi, group, sg, lane);
}

struct MtpChainPrepParams {
    uint32_t draft_idx, next_m_pos, slot, last_row, H, use_draft, draft_lo, draft_hi, vocab_size;
};
kernel void mtp_chain_prep(
    device const int32_t* am_out [[buffer(0)]],
    device const bfloat* h_norm  [[buffer(1)]],
    device int32_t* draft_out    [[buffer(2)]],
    device int32_t* tok_ids      [[buffer(3)]],
    device uint32_t* pos_ids     [[buffer(4)]],
    device uint32_t* slot_ids    [[buffer(5)]],
    device bfloat* chain_h       [[buffer(6)]],
    constant MtpChainPrepParams& p [[buffer(7)]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    if (tid == 0u) {
        int32_t raw = am_out[0];
        int32_t tok = (p.use_draft && (uint32_t)raw >= p.draft_lo)
                          ? ((int32_t)(p.vocab_size - p.draft_hi) + (raw - (int32_t)p.draft_lo))
                          : raw;
        draft_out[p.draft_idx] = tok;
        tok_ids[0] = tok;
        pos_ids[0] = p.next_m_pos;
        slot_ids[0] = p.slot;
    }
    uint H8 = p.H >> 3;
    device const ulong2* src = (device const ulong2*)(h_norm + (uint64_t)p.last_row * p.H);
    device ulong2* dst       = (device ulong2*)chain_h;
    for (uint i = tid; i < H8; i += 256u) dst[i] = src[i];
}

// GPU-side MTP -> Main Verify handoff (fuses drafting + 78L verification into ONE command buffer!)
// Grid = (1), TG = (32)
struct MtpVerifyPrepParams {
    uint32_t K, start_pos, slot, use_draft, draft_lo, draft_hi, vocab_size;
    int32_t last_tok;
};
kernel void mtp_verify_prep(
    device const int32_t* am_out [[buffer(0)]],
    device int32_t* draft_out    [[buffer(1)]],
    device int32_t* tok_ids      [[buffer(2)]],
    device uint32_t* pos_ids     [[buffer(3)]],
    device uint32_t* slot_ids    [[buffer(4)]],
    constant MtpVerifyPrepParams& p [[buffer(5)]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    if (tid == 0u) {
        int32_t raw = am_out[0];
        int32_t tok = (p.use_draft && (uint32_t)raw >= p.draft_lo)
                          ? ((int32_t)(p.vocab_size - p.draft_hi) + (raw - (int32_t)p.draft_lo))
                          : raw;
        draft_out[p.K - 1u] = tok;
        tok_ids[0] = p.last_tok;
        pos_ids[0] = p.start_pos;
        slot_ids[0] = p.slot;
        for (uint d = 0u; d < p.K; ++d) {
            tok_ids[d + 1u] = draft_out[d];
            pos_ids[d + 1u] = p.start_pos + d + 1u;
            slot_ids[d + 1u] = p.slot;
        }
    }
}

// ============================================================================
// 9. Move 37 Round 2: GPU Argmax+Confidence (Exact p_max), Fast Sparse T>0
//    Candidate Extraction, Multi-Stream Gather, and Single-CB Draft Recording
// ============================================================================

// Single-pass GPU argmax + online logsumexp -> exact (argmax_id, max_val, sum_exp) per block
// Grid = (blocks=256, B), TG = (256)
kernel void argmax_prob_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* blk_val      [[buffer(1)]],
    device int32_t* blk_idx    [[buffer(2)]],
    device float* blk_sum      [[buffer(3)]],
    constant ArgmaxParams& p   [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B || tgid.x >= p.blocks) return;
    uint chunk = (p.V + p.blocks - 1u) / p.blocks;
    uint start = tgid.x * chunk;
    uint end = min(start + chunk, p.V);
    device const float* row = logits + (uint64_t)b * p.V;

    float bv = -INFINITY; int32_t bi = 0;
    float ls = 0.0f;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > bv) {
            ls = (bv == -INFINITY) ? 1.0f : (ls * fast::exp(bv - v) + 1.0f);
            bv = v;
            bi = (int32_t)i;
        } else {
            ls += fast::exp(v - bv);
        }
    }
    // Simdgroup online (m, l) + argmax reduction
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int32_t oi = simd_shuffle_down(bi, off);
        float ol = simd_shuffle_down(ls, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            if (ov > bv) {
                ls = (bv == -INFINITY) ? ol : (ol + ls * fast::exp(bv - ov));
            } else {
                ls += ol;
            }
            bv = ov; bi = oi;
        } else if (ov > -INFINITY) {
            ls += ol * fast::exp(ov - bv);
        }
    }
    threadgroup float sv[8], sl[8];
    threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; sl[sg] = ls; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si[lane] : 0;
        float l = (lane < 8u) ? sl[lane] : 0.0f;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            int32_t oi = simd_shuffle_down(idx, off);
            float ol = simd_shuffle_down(l, off);
            if (ov > v || (ov == v && oi < idx)) {
                if (ov > v) {
                    l = (v == -INFINITY) ? ol : (ol + l * fast::exp(v - ov));
                } else {
                    l += ol;
                }
                v = ov; idx = oi;
            } else if (ov > -INFINITY) {
                l += ol * fast::exp(ov - v);
            }
        }
        if (lane == 0u) {
            blk_val[(uint64_t)b * p.blocks + tgid.x] = v;
            blk_idx[(uint64_t)b * p.blocks + tgid.x] = idx;
            blk_sum[(uint64_t)b * p.blocks + tgid.x] = l;
        }
    }
}

kernel void argmax_prob_f32_stage2(
    device const float* blk_val   [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device const float* blk_sum   [[buffer(2)]],
    device int32_t* out_ids       [[buffer(3)]],
    device float* out_probs       [[buffer(4)]],
    device float* out_max         [[buffer(5)]],
    constant ArgmaxParams& p      [[buffer(6)]],
    uint b                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (b >= p.B) return;
    device const float* rv = blk_val + (uint64_t)b * p.blocks;
    device const int32_t* ri = blk_idx + (uint64_t)b * p.blocks;
    device const float* rl = blk_sum + (uint64_t)b * p.blocks;
    float bv = (tid < p.blocks) ? rv[tid] : -INFINITY;
    int32_t bi = (tid < p.blocks) ? ri[tid] : 0;
    float ls = (tid < p.blocks) ? rl[tid] : 0.0f;
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int32_t oi = simd_shuffle_down(bi, off);
        float ol = simd_shuffle_down(ls, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            if (ov > bv) {
                ls = (bv == -INFINITY) ? ol : (ol + ls * fast::exp(bv - ov));
            } else {
                ls += ol;
            }
            bv = ov; bi = oi;
        } else if (ov > -INFINITY) {
            ls += ol * fast::exp(ov - bv);
        }
    }
    threadgroup float sv[8], sl[8];
    threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; sl[sg] = ls; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si[lane] : 0;
        float l = (lane < 8u) ? sl[lane] : 0.0f;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            int32_t oi = simd_shuffle_down(idx, off);
            float ol = simd_shuffle_down(l, off);
            if (ov > v || (ov == v && oi < idx)) {
                if (ov > v) {
                    l = (v == -INFINITY) ? ol : (ol + l * fast::exp(v - ov));
                } else {
                    l += ol;
                }
                v = ov; idx = oi;
            } else if (ov > -INFINITY) {
                l += ol * fast::exp(ov - v);
            }
        }
        if (lane == 0u) {
            out_ids[b] = idx;
            out_probs[b] = (l > 0.0f) ? (1.0f / l) : 1.0f;
            out_max[b] = v;
        }
    }
}

// GPU-side MTP chain step preparation with confidence recording (for Bayes-Optimal K* pruning!)
// Grid = (1), TG = (256)
kernel void mtp_chain_prep_prob(
    device const int32_t* am_out [[buffer(0)]],
    device const float* am_prob  [[buffer(1)]],
    device const bfloat* h_norm  [[buffer(2)]],
    device int32_t* draft_out    [[buffer(3)]],
    device float* draft_prob     [[buffer(4)]],
    device int32_t* tok_ids      [[buffer(5)]],
    device uint32_t* pos_ids     [[buffer(6)]],
    device uint32_t* slot_ids    [[buffer(7)]],
    device bfloat* chain_h       [[buffer(8)]],
    constant MtpChainPrepParams& p [[buffer(9)]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    if (tid == 0u) {
        int32_t raw = am_out[0];
        int32_t tok = (p.use_draft && (uint32_t)raw >= p.draft_lo)
                          ? ((int32_t)(p.vocab_size - p.draft_hi) + (raw - (int32_t)p.draft_lo))
                          : raw;
        draft_out[p.draft_idx] = tok;
        draft_prob[p.draft_idx] = am_prob[0];
        if (p.next_m_pos != 0xFFFFFFFFu) {
            tok_ids[0] = tok;
            pos_ids[0] = p.next_m_pos;
            slot_ids[0] = p.slot;
        }
    }
    if (p.next_m_pos != 0xFFFFFFFFu) {
        uint H8 = p.H >> 3;
        device const ulong2* src = (device const ulong2*)(h_norm + (uint64_t)p.last_row * p.H);
        device ulong2* dst       = (device ulong2*)chain_h;
        for (uint i = tid; i < H8; i += 256u) dst[i] = src[i];
    }
}

// Gather selected rows from src_h [*, H] into dst_h [N, H] (for fused multi-stream Sync+Draft0!)
// Grid = (N), TG = (256)
struct GatherRowsParams { uint32_t N, H; };
kernel void gather_rows_bf16(
    device const bfloat* src_h     [[buffer(0)]],
    device const uint32_t* row_idx [[buffer(1)]],
    device bfloat* dst_h           [[buffer(2)]],
    constant GatherRowsParams& p   [[buffer(3)]],
    uint r                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    if (r >= p.N) return;
    uint sr = row_idx[r];
    uint H8 = p.H >> 3;
    device const ulong2* sp = (device const ulong2*)(src_h + (uint64_t)sr * p.H);
    device ulong2* dp       = (device ulong2*)(dst_h + (uint64_t)r * p.H);
    for (uint i = tid; i < H8; i += 256u) dp[i] = sp[i];
}

// Fast 1-pass GPU sparse candidate extractor for T>0 exact sampling (replaces 154,880-float CPU scan!)
// Extracts all (logit, id) where logit >= max_val[b] - cut_delta[b] into [B, MAX_CAND]
// Grid = (B), TG = (256)
struct ExtractCandParams { uint32_t B, V, max_cand; };
kernel void extract_cand_f32(
    device const float* logits   [[buffer(0)]],
    device const float* row_max  [[buffer(1)]],
    device const float* cut_delta[[buffer(2)]], // 16.0f * temp[b]
    device float* cand_val       [[buffer(3)]], // [B, max_cand]
    device int32_t* cand_idx     [[buffer(4)]], // [B, max_cand]
    device atomic_uint* cand_cnt [[buffer(5)]], // [B]
    constant ExtractCandParams& p[[buffer(6)]],
    uint b                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    if (b >= p.B) return;
    if (tid == 0u) atomic_store_explicit(&cand_cnt[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    float cut = row_max[b] - cut_delta[b];
    device const float* row = logits + (uint64_t)b * p.V;
    device float* dv = cand_val + (uint64_t)b * p.max_cand;
    device int32_t* di = cand_idx + (uint64_t)b * p.max_cand;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = row[i];
        if (v >= cut) {
            uint pos = atomic_fetch_add_explicit(&cand_cnt[b], 1u, memory_order_relaxed);
            if (pos < p.max_cand) {
                dv[pos] = v;
                di[pos] = (int32_t)i;
            }
        }
    }
}


// ============================================================================
// 9. GLM-5.3-MLX-8bit Dual-Mac TP=2 Kernels (MLX Q8_g64 + BF16 Indexer + TP=2 Partial Combine)
// ============================================================================

inline void unpack_u8_16_to_bf4(uint4 q, float sc, float bi, threadgroup bfloat4* dst) {
    dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
    dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
    dst[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
    dst[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
}

// 9.1 Embeddings (MLX Q8 g64) & MTP Norm+Concat (using 8-bit embed_tokens!)
kernel void embed_gather_mlx8(
    device const int32_t* tok_ids [[buffer(0)]],
    device const uint32_t* W      [[buffer(1)]], // [V, H/4]
    device const bfloat* S        [[buffer(2)]], // [V, H/64]
    device const bfloat* B_bias   [[buffer(3)]], // [V, H/64]
    device bfloat* out            [[buffer(4)]], // [B, H]
    constant EmbedParams& p       [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint64_t tok = (uint64_t)(uint32_t)tok_ids[tgid];
    uint kw = p.H >> 2;
    uint kg = p.H >> 6;
    device const uint32_t* wr = W + tok * kw;
    device const bfloat* sr = S + tok * kg;
    device const bfloat* br = B_bias + tok * kg;
    device bfloat4* dst = (device bfloat4*)(out + (uint64_t)tgid * p.H);
    for (uint i = tid; i < kw; i += 256u) {
        uint g = i >> 4;
        float sc = (float)sr[g];
        float bi = (float)br[g];
        float4 w = float4(as_type<uchar4>(wr[i]));
        dst[i] = bfloat4(fma(w, sc, bi));
    }
}

kernel void mtp_norm_concat_mlx8(
    device const int32_t* tok_ids [[buffer(0)]],
    device const uint32_t* W_emb  [[buffer(1)]], // [V, H/4]
    device const bfloat* S_emb    [[buffer(2)]], // [V, H/64]
    device const bfloat* B_emb    [[buffer(3)]], // [V, H/64]
    device const bfloat* h_in     [[buffer(4)]], // [R, H]
    device const bfloat* w_emb_n  [[buffer(5)]], // [H]
    device const bfloat* w_hid_n  [[buffer(6)]], // [H]
    device bfloat* out_2h         [[buffer(7)]], // [R, 2*H]
    constant MtpPrepParams& p     [[buffer(8)]],
    uint r                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    threadgroup float sbuf[8];
    uint64_t tok = (uint64_t)(uint32_t)tok_ids[r];
    uint kw = p.H >> 2;
    uint kg = p.H >> 6;
    device const uint32_t* wr = W_emb + tok * kw;
    device const bfloat* sr = S_emb + tok * kg;
    device const bfloat* br = B_emb + tok * kg;
    device bfloat4* dst_e = (device bfloat4*)(out_2h + (uint64_t)r * (2u * p.H));

    float sse = 0.0f;
    for (uint i = tid; i < kw; i += 256u) {
        uint g = i >> 4;
        float sc = (float)sr[g], bi = (float)br[g];
        bfloat4 b0 = bfloat4(fma(float4(as_type<uchar4>(wr[i])), sc, bi));
        dst_e[i] = b0;
        float4 f0 = float4(b0);
        sse += dot(f0, f0);
    }
    sse = block_sum<256>(sse, sbuf, lane, sg);
    float inv_e = metal::precise::rsqrt(sse / (float)p.H + p.eps);
    uint H4 = p.H >> 2;
    device const bfloat4* wen = (device const bfloat4*)w_emb_n;
    for (uint i = tid; i < H4; i += 256u) {
        dst_e[i] = bfloat4(float4(dst_e[i]) * inv_e * float4(wen[i]));
    }

    device const bfloat4* hp = (device const bfloat4*)(h_in + (uint64_t)r * p.H);
    device const bfloat4* whn = (device const bfloat4*)w_hid_n;
    device bfloat4* dst_h = (device bfloat4*)(out_2h + (uint64_t)r * (2u * p.H) + p.H);
    float ssh = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = float4(hp[i]);
        ssh += dot(v, v);
    }
    ssh = block_sum<256>(ssh, sbuf, lane, sg);
    float inv_h = metal::precise::rsqrt(ssh / (float)p.H + p.eps);
    for (uint i = tid; i < H4; i += 256u) {
        dst_h[i] = bfloat4(float4(hp[i]) * inv_h * float4(whn[i]));
    }
}

// 9.2 Separate-buffer MLA Prep for 8-bit Target (x_proj=[B,2624] MLX8 + idx_x=[B,160] BF16)
kernel void mla_prep_kv_idx_write_sep(
    device const bfloat* x_proj      [[buffer(0)]], // [B, 2624]
    device const bfloat* idx_x       [[buffer(1)]], // [B, 160] (wk[128] + weights_proj[32], unused if !has_indexer)
    device const bfloat* q_a_norm    [[buffer(2)]], // [2048]
    device const bfloat* kv_a_norm   [[buffer(3)]], // [512]
    device const bfloat* idx_kn_w    [[buffer(4)]], // [128]
    device const bfloat* idx_kn_b    [[buffer(5)]], // [128]
    device const float* inv_freq     [[buffer(6)]], // [32]
    device const uint32_t* pos_ids   [[buffer(7)]], // [B]
    device const uint32_t* slot_ids  [[buffer(8)]], // [B]
    device bfloat* qr_out            [[buffer(9)]], // [B, 2048]
    device bfloat* kv_cache          [[buffer(10)]],// [n_slots, max_ctx, 576]
    device bfloat* idx_k_cache       [[buffer(11)]],// [n_slots, max_ctx, 128]
    constant MlaPrepParams& p        [[buffer(12)]],
    uint b                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (b >= p.B) return;
    threadgroup float sbuf[8];
    uint pos = pos_ids[b];
    uint slot = slot_ids[b];
    device const bfloat* xp = x_proj + (uint64_t)b * 2624u;

    device const bfloat4* q_in4 = (device const bfloat4*)xp;
    device const bfloat4* q_nw4 = (device const bfloat4*)q_a_norm;
    device bfloat4* q_out4 = (device bfloat4*)(qr_out + (uint64_t)b * 2048u);
    float4 qv0 = float4(q_in4[tid * 2u + 0u]);
    float4 qv1 = float4(q_in4[tid * 2u + 1u]);
    float ss_q = block_sum<256>(dot(qv0, qv0) + dot(qv1, qv1), sbuf, lane, sg);
    float inv_q = metal::precise::rsqrt(ss_q / 2048.0f + p.mla_eps);
    q_out4[tid * 2u + 0u] = bfloat4(qv0 * inv_q * float4(q_nw4[tid * 2u + 0u]));
    q_out4[tid * 2u + 1u] = bfloat4(qv1 * inv_q * float4(q_nw4[tid * 2u + 1u]));

    device const bfloat* c_kv = xp + 2048u;
    float k0 = (float)c_kv[tid * 2u + 0u];
    float k1 = (float)c_kv[tid * 2u + 1u];
    float ss_kv = block_sum<256>(k0 * k0 + k1 * k1, sbuf, lane, sg);
    float inv_kv = metal::precise::rsqrt(ss_kv / 512.0f + p.mla_eps);
    device bfloat* kv_dst = kv_cache + (uint64_t)slot * p.kv_stride + (uint64_t)pos * 576u;
    kv_dst[tid * 2u + 0u] = (bfloat)(k0 * inv_kv * (float)kv_a_norm[tid * 2u + 0u]);
    kv_dst[tid * 2u + 1u] = (bfloat)(k1 * inv_kv * (float)kv_a_norm[tid * 2u + 1u]);

    if (tid < 32u) {
        device const bfloat* kp = xp + 2560u;
        float x0 = (float)kp[tid * 2u + 0u];
        float x1 = (float)kp[tid * 2u + 1u];
        float ang = (float)pos * inv_freq[tid];
        float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
        kv_dst[512u + tid * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
        kv_dst[512u + tid * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
    }

    if (p.has_indexer) {
        threadgroup float ik_tmp[128];
        device const bfloat* ikp = idx_x + (uint64_t)b * 160u;
        float val = (tid < 128u) ? (float)ikp[tid] : 0.0f;
        float mean = block_sum<256>(val, sbuf, lane, sg) / 128.0f;
        float diff = (tid < 128u) ? (val - mean) : 0.0f;
        float var = block_sum<256>(diff * diff, sbuf, lane, sg) / 128.0f;
        if (tid < 128u) {
            float kn = diff * metal::precise::rsqrt(var + p.mla_eps) * (float)idx_kn_w[tid] + (float)idx_kn_b[tid];
            ik_tmp[tid] = (float)(bfloat)kn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* ik_dst = idx_k_cache + (uint64_t)slot * p.idx_stride + (uint64_t)pos * 128u;
        if (tid < 32u) {
            float x0 = ik_tmp[tid * 2u + 0u];
            float x1 = ik_tmp[tid * 2u + 1u];
            float ang = (float)pos * inv_freq[tid];
            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
            ik_dst[tid * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
            ik_dst[tid * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
        } else if (tid >= 64u && tid < 128u) {
            ik_dst[tid] = (bfloat)ik_tmp[tid];
        }
    }
}

// 9.3 General BF16 Linear (for 21L DSA Indexers idx_x_proj [160,6144] & idx_wq_b [4096,2048])
template <uint NB>
inline void bf16_linear_2r_impl(
    device const bfloat* X, device const bfloat* w0, device const bfloat* w1,
    device bfloat* Y, uint b0, uint r0, uint r1, bool has_r1, constant Bf16GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 vw0 = *(device const ulong2*)(w0 + k);
        ulong2 vw1 = *(device const ulong2*)(w1 + k);
        float4 f0a = float4(as_type<bfloat4>(vw0.x)), f0b = float4(as_type<bfloat4>(vw0.y));
        float4 f1a = float4(as_type<bfloat4>(vw1.x)), f1b = float4(as_type<bfloat4>(vw1.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 vx = *(device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            float4 xa = float4(as_type<bfloat4>(vx.x)), xb = float4(as_type<bfloat4>(vx.y));
            a0[i] += dot(f0a, xa) + dot(f0b, xb);
            a1[i] += dot(f1a, xa) + dot(f1b, xb);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s0 = simd_sum(a0[i]), s1 = simd_sum(a1[i]);
        if (lane == 0u) {
            Y[(uint64_t)(b0 + i) * p.N + r0] = (bfloat)s0;
            if (has_r1) Y[(uint64_t)(b0 + i) * p.N + r1] = (bfloat)s1;
        }
    }
}

kernel void bf16_linear_mb(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat* Y           [[buffer(2)]],
    constant Bf16GemvParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint r0 = tgid.x * 8u + sg * 2u;
    uint b0 = tgid.y * 8u;
    if (r0 >= p.N || b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: bf16_linear_2r_impl<1u>(X, w0, w1, Y, b0, r0, r1, has_r1, p, lane); break;
        case 2u: bf16_linear_2r_impl<2u>(X, w0, w1, Y, b0, r0, r1, has_r1, p, lane); break;
        case 3u: bf16_linear_2r_impl<3u>(X, w0, w1, Y, b0, r0, r1, has_r1, p, lane); break;
        case 4u: bf16_linear_2r_impl<4u>(X, w0, w1, Y, b0, r0, r1, has_r1, p, lane); break;
        case 5u: bf16_linear_2r_impl<5u>(X, w0, w1, Y, b0, r0, r1, has_r1, p, lane); break;
        case 6u: bf16_linear_2r_impl<6u>(X, w0, w1, Y, b0, r0, r1, has_r1, p, lane); break;
        case 7u: bf16_linear_2r_impl<7u>(X, w0, w1, Y, b0, r0, r1, has_r1, p, lane); break;
        default: bf16_linear_2r_impl<8u>(X, w0, w1, Y, b0, r0, r1, has_r1, p, lane); break;
    }
}

kernel void bf16_linear_nax(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant Bf16GemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    int32_t n0 = (int32_t)tgid.x * 64;
    int32_t m0 = (int32_t)tgid.y * 32;
    if (m0 >= (int32_t)p.B || n0 >= (int32_t)p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.B));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));
    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.B && col < (int32_t)p.N) {
                C[(uint64_t)row * p.N + (uint64_t)col] = (bfloat)cT[i];
            }
        }
    }
}

// 9.4 Native MLX Affine Q8_g64 GEMV (FP32 dot precision -> ZERO overflow, bit-exact!) & NAX GEMM
// Move 37: High-occupancy B=1 MLX8 g64 GEMV (1 row/SG = 4 rows/TG, 4x TGs for N<=4096 like x_proj/sh_gu!)
// Grid = (ceil(N/4), 1), TG = (128)
kernel void gemv_mlx8_b1_4r(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]], // [N, K/4]
    device const bfloat* S     [[buffer(2)]], // [N, K/64]
    device const bfloat* B     [[buffer(3)]], // [N, K/64]
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid, num_tiles) * 4u + sg;
    if (r >= p.N) return;
    uint kw = p.K >> 2, kg = p.K >> 6;
    device const uint32_t* wp = W + (uint64_t)r * kw;
    device const bfloat*   sp = S + (uint64_t)r * kg;
    device const bfloat*   bp = B + (uint64_t)r * kg;

    uint sub_g = lane >> 2;
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    float acc = 0.0f;
    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        ulong2 xr0 = *(device const ulong2*)(X + col);
        ulong2 xr1 = *(device const ulong2*)(X + col + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        uint4 q = *(device const uint4*)(wp + (col >> 2));
        float d = dot(float4(as_type<uchar4>(q.x)), x0) + dot(float4(as_type<uchar4>(q.y)), x1)
                + dot(float4(as_type<uchar4>(q.z)), x2) + dot(float4(as_type<uchar4>(q.w)), x3);
        acc = fma(d, (float)sp[g], fma(sx, (float)bp[g], acc));
    }
    float o = simd_sum(acc);
    if (lane == 0u) {
        if (p.flags & 2u) o += (float)aux[r];
        if (p.flags & 1u) ((device bfloat*)Y)[r] = (bfloat)o;
        else              ((device float*)Y)[r]  = o;
    }
}

// B=1 MLX8 g64 GEMV: 4 rows/SG (16 rows/TG), 16B coalesced uint4 loads + dual-die stripe
// Grid = (ceil(N/16), 1), TG = (128)
kernel void gemv_mlx8_b1_g64(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]], // [N, K/4]
    device const bfloat* S     [[buffer(2)]], // [N, K/64]
    device const bfloat* B     [[buffer(3)]], // [N, K/64]
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 15u) >> 4;
    uint rb = stripe_tile_id(tgid, num_tiles) * 16u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    uint kw = p.K >> 2;
    uint kg = p.K >> 6;
    device const uint32_t* w0p = W + (uint64_t)r0 * kw, *w1p = W + (uint64_t)r1 * kw;
    device const uint32_t* w2p = W + (uint64_t)r2 * kw, *w3p = W + (uint64_t)r3 * kw;
    device const bfloat*   s0p = S + (uint64_t)r0 * kg, *s1p = S + (uint64_t)r1 * kg;
    device const bfloat*   s2p = S + (uint64_t)r2 * kg, *s3p = S + (uint64_t)r3 * kg;
    device const bfloat*   b0p = B + (uint64_t)r0 * kg, *b1p = B + (uint64_t)r1 * kg;
    device const bfloat*   b2p = B + (uint64_t)r2 * kg, *b3p = B + (uint64_t)r3 * kg;

    uint sub_g = lane >> 2; // 0..7 (4 lanes/group of 64 -> 16 elems/lane)
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        ulong2 xr0 = *(device const ulong2*)(X + col);
        ulong2 xr1 = *(device const ulong2*)(X + col + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        float4 xs = (x0 + x1) + (x2 + x3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);

        uint ko = col >> 2;
        uint4 q0 = *(device const uint4*)(w0p + ko);
        uint4 q1 = *(device const uint4*)(w1p + ko);
        uint4 q2 = *(device const uint4*)(w2p + ko);
        uint4 q3 = *(device const uint4*)(w3p + ko);

        float d0 = dot(float4(as_type<uchar4>(q0.x)), x0) + dot(float4(as_type<uchar4>(q0.y)), x1)
                 + dot(float4(as_type<uchar4>(q0.z)), x2) + dot(float4(as_type<uchar4>(q0.w)), x3);
        float d1 = dot(float4(as_type<uchar4>(q1.x)), x0) + dot(float4(as_type<uchar4>(q1.y)), x1)
                 + dot(float4(as_type<uchar4>(q1.z)), x2) + dot(float4(as_type<uchar4>(q1.w)), x3);
        float d2 = dot(float4(as_type<uchar4>(q2.x)), x0) + dot(float4(as_type<uchar4>(q2.y)), x1)
                 + dot(float4(as_type<uchar4>(q2.z)), x2) + dot(float4(as_type<uchar4>(q2.w)), x3);
        float d3 = dot(float4(as_type<uchar4>(q3.x)), x0) + dot(float4(as_type<uchar4>(q3.y)), x1)
                 + dot(float4(as_type<uchar4>(q3.z)), x2) + dot(float4(as_type<uchar4>(q3.w)), x3);

        a0 = fma(d0, (float)s0p[g], fma(sx, (float)b0p[g], a0));
        a1 = fma(d1, (float)s1p[g], fma(sx, (float)b1p[g], a1));
        a2 = fma(d2, (float)s2p[g], fma(sx, (float)b2p[g], a2));
        a3 = fma(d3, (float)s3p[g], fma(sx, (float)b3p[g], a3));
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1), o2 = simd_sum(a2), o3 = simd_sum(a3);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    if (lane == 0u) {
        if (add_r) { o0 += (float)aux[r0]; if (rb+1u<p.N) o1 += (float)aux[r1]; if (rb+2u<p.N) o2 += (float)aux[r2]; if (rb+3u<p.N) o3 += (float)aux[r3]; }
        if (is_bf) {
            ((device bfloat*)Y)[r0] = (bfloat)o0;
            if (rb+1u<p.N) ((device bfloat*)Y)[r1] = (bfloat)o1;
            if (rb+2u<p.N) ((device bfloat*)Y)[r2] = (bfloat)o2;
            if (rb+3u<p.N) ((device bfloat*)Y)[r3] = (bfloat)o3;
        } else {
            ((device float*)Y)[r0] = o0;
            if (rb+1u<p.N) ((device float*)Y)[r1] = o1;
            if (rb+2u<p.N) ((device float*)Y)[r2] = o2;
            if (rb+3u<p.N) ((device float*)Y)[r3] = o3;
        }
    }
}

template <uint NB>
inline void gemv_mlx8_mb_1r(
    device const bfloat* X,
    device const uint32_t* wr, device const bfloat* sr, device const bfloat* br,
    device const bfloat* aux, device void* Y,
    uint b0, uint r, constant MlxParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;

    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6;
        float sc = (float)sr[g], bi = (float)br[g];
        uint4 q = *(device const uint4*)(wr + (k >> 2));
        float4 w0 = float4(as_type<uchar4>(q.x)), w1 = float4(as_type<uchar4>(q.y));
        float4 w2 = float4(as_type<uchar4>(q.z)), w3 = float4(as_type<uchar4>(q.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 xs = (fx0 + fx1) + (fx2 + fx3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            float tv = dot(w0, fx0) + dot(w1, fx1) + dot(w2, fx2) + dot(w3, fx3);
            a[i] = fma(tv, sc, fma(sx, bi, a[i]));
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_mlx8_mb(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kw = p.K >> 2, kg = p.K >> 6;
    device const uint32_t* wr = W + (uint64_t)r * kw;
    device const bfloat*   sr = S + (uint64_t)r * kg;
    device const bfloat*   br = B + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_mlx8_mb_1r<1u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_mlx8_mb_1r<2u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_mlx8_mb_1r<3u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_mlx8_mb_1r<4u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_mlx8_mb_1r<5u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_mlx8_mb_1r<6u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_mlx8_mb_1r<7u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        default: gemv_mlx8_mb_1r<8u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_mlx8_mb_2r_impl(
    device const bfloat* X,
    device const uint32_t* w0p, device const bfloat* s0p, device const bfloat* b0p,
    device const uint32_t* w1p, device const bfloat* s1p, device const bfloat* b1p,
    device const bfloat* aux, device void* Y,
    uint r0, uint r1, bool has_r1, constant MlxParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6, ko = k >> 2;
        float sc0 = (float)s0p[g], bi0 = (float)b0p[g];
        float sc1 = (float)s1p[g], bi1 = (float)b1p[g];
        uint4 q0 = *(device const uint4*)(w0p + ko);
        uint4 q1 = *(device const uint4*)(w1p + ko);
        float4 w00 = float4(as_type<uchar4>(q0.x)), w01 = float4(as_type<uchar4>(q0.y));
        float4 w02 = float4(as_type<uchar4>(q0.z)), w03 = float4(as_type<uchar4>(q0.w));
        float4 w10 = float4(as_type<uchar4>(q1.x)), w11 = float4(as_type<uchar4>(q1.y));
        float4 w12 = float4(as_type<uchar4>(q1.z)), w13 = float4(as_type<uchar4>(q1.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)i * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 xs = (fx0 + fx1) + (fx2 + fx3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            float d0 = dot(w00, fx0) + dot(w01, fx1) + dot(w02, fx2) + dot(w03, fx3);
            float d1 = dot(w10, fx0) + dot(w11, fx1) + dot(w12, fx2) + dot(w13, fx3);
            a0[i] = fma(d0, sc0, fma(sx, bi0, a0[i]));
            a1[i] = fma(d1, sc1, fma(sx, bi1, a1[i]));
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]), o1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t idx0 = (uint64_t)i * p.N + r0;
            if (add_r) o0 += (float)aux[idx0];
            if (is_bf) ((device bfloat*)Y)[idx0] = (bfloat)o0;
            else       ((device float*)Y)[idx0]  = o0;
            if (has_r1) {
                uint64_t idx1 = (uint64_t)i * p.N + r1;
                if (add_r) o1 += (float)aux[idx1];
                if (is_bf) ((device bfloat*)Y)[idx1] = (bfloat)o1;
                else       ((device float*)Y)[idx1]  = o1;
            }
        }
    }
}

kernel void gemv_mlx8_mb_2r(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (r0 >= p.N) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint kw = p.K >> 2, kg = p.K >> 6;
    device const uint32_t* w0p = W + (uint64_t)r0 * kw, *w1p = W + (uint64_t)r1 * kw;
    device const bfloat*   s0p = S + (uint64_t)r0 * kg, *s1p = S + (uint64_t)r1 * kg;
    device const bfloat*   b0p = B + (uint64_t)r0 * kg, *b1p = B + (uint64_t)r1 * kg;
    switch (p.M) {
        case 1u: gemv_mlx8_mb_2r_impl<1u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 2u: gemv_mlx8_mb_2r_impl<2u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 3u: gemv_mlx8_mb_2r_impl<3u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        default: gemv_mlx8_mb_2r_impl<4u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
    }
}

kernel void gemv_mlx8_mb_2r_hi(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (r0 >= p.N) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint kw = p.K >> 2, kg = p.K >> 6;
    device const uint32_t* w0p = W + (uint64_t)r0 * kw, *w1p = W + (uint64_t)r1 * kw;
    device const bfloat*   s0p = S + (uint64_t)r0 * kg, *s1p = S + (uint64_t)r1 * kg;
    device const bfloat*   b0p = B + (uint64_t)r0 * kg, *b1p = B + (uint64_t)r1 * kg;
    switch (p.M) {
        case 5u:  gemv_mlx8_mb_2r_impl<5u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 6u:  gemv_mlx8_mb_2r_impl<6u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 7u:  gemv_mlx8_mb_2r_impl<7u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 8u:  gemv_mlx8_mb_2r_impl<8u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 9u:  gemv_mlx8_mb_2r_impl<9u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 10u: gemv_mlx8_mb_2r_impl<10u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        case 11u: gemv_mlx8_mb_2r_impl<11u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
        default:  gemv_mlx8_mb_2r_impl<12u>(X, w0p, s0p, b0p, w1p, s1p, b1p, aux, Y, r0, r1, has_r1, p, lane); break;
    }
}

// Double-buffered on-the-fly MLX8 g64 -> BF16 -> Metal 4.1 NAX GEMM
template <int BM>
inline void gemm_mlx8_nax_impl(
    device bfloat* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant MlxParams& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 2, kg = p.K >> 6;
    uint r_loc = tid >> 1;
    uint c_off = (tid & 1u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uint4* wp = (device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 2));
            unpack_u8_16_to_bf4(wp[0], sc, bi, dst + 0u);
            unpack_u8_16_to_bf4(wp[1], sc, bi, dst + 4u);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx8_nax_m32(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_nax_m64(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_nax_m128(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; gemm_mlx8_nax_impl<128>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// 9.5 MLX8 Batched-Head MLA embed_q (32H TP=2) & unembed_out (32H TP=2)
template <uint NB>
inline void mla_absorb_dec_mlx8_impl(
    device const bfloat* Q, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const float* inv_freq, device const uint32_t* pos_ids, device bfloat* q_lat,
    uint h, uint tile, uint sg, uint lane
) {
    constexpr uint NH = 32u;
    if (tile == 0u && sg == 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const bfloat* qpe = Q + ((uint64_t)i * NH + h) * 256u + 192u;
            float x0 = (float)qpe[lane * 2u + 0u];
            float x1 = (float)qpe[lane * 2u + 1u];
            float ang = (float)pos_ids[i] * inv_freq[lane];
            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
            device bfloat* dst_pe = q_lat + ((uint64_t)i * NH + h) * 576u + 512u;
            dst_pe[lane * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
            dst_pe[lane * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
        }
    }
    uint rb = tile * 16u + sg * 4u;
    bool active = (lane < 24u); // 24 lanes * 8 elems = 192
    uint g = min(lane >> 3, 2u);
    uint col = active ? (lane * 8u) : 0u;
    device const uint32_t* wh = W + (uint64_t)h * 512u * 48u; // 192 / 4 = 48 U32
    device const bfloat*   sh = S + (uint64_t)h * 512u * 3u;
    device const bfloat*   bh = B_bias + (uint64_t)h * 512u * 3u;

    uint2 q0 = active ? *(device const uint2*)(wh + (uint64_t)(rb + 0u) * 48u + lane * 2u) : uint2(0u);
    uint2 q1 = active ? *(device const uint2*)(wh + (uint64_t)(rb + 1u) * 48u + lane * 2u) : uint2(0u);
    uint2 q2 = active ? *(device const uint2*)(wh + (uint64_t)(rb + 2u) * 48u + lane * 2u) : uint2(0u);
    uint2 q3 = active ? *(device const uint2*)(wh + (uint64_t)(rb + 3u) * 48u + lane * 2u) : uint2(0u);
    float sc0 = active ? (float)sh[(uint64_t)(rb + 0u) * 3u + g] : 0.0f, bi0 = active ? (float)bh[(uint64_t)(rb + 0u) * 3u + g] : 0.0f;
    float sc1 = active ? (float)sh[(uint64_t)(rb + 1u) * 3u + g] : 0.0f, bi1 = active ? (float)bh[(uint64_t)(rb + 1u) * 3u + g] : 0.0f;
    float sc2 = active ? (float)sh[(uint64_t)(rb + 2u) * 3u + g] : 0.0f, bi2 = active ? (float)bh[(uint64_t)(rb + 2u) * 3u + g] : 0.0f;
    float sc3 = active ? (float)sh[(uint64_t)(rb + 3u) * 3u + g] : 0.0f, bi3 = active ? (float)bh[(uint64_t)(rb + 3u) * 3u + g] : 0.0f;

    float4 w0a = float4(as_type<uchar4>(q0.x)), w0b = float4(as_type<uchar4>(q0.y));
    float4 w1a = float4(as_type<uchar4>(q1.x)), w1b = float4(as_type<uchar4>(q1.y));
    float4 w2a = float4(as_type<uchar4>(q2.x)), w2b = float4(as_type<uchar4>(q2.y));
    float4 w3a = float4(as_type<uchar4>(q3.x)), w3b = float4(as_type<uchar4>(q3.y));

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (active) {
            ulong2 xr = *(device const ulong2*)(Q + ((uint64_t)i * NH + h) * 256u + col);
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            float4 xs = x0 + x1;
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            a0 = fma(dot(w0a, x0) + dot(w0b, x1), sc0, sx * bi0);
            a1 = fma(dot(w1a, x0) + dot(w1b, x1), sc1, sx * bi1);
            a2 = fma(dot(w2a, x0) + dot(w2b, x1), sc2, sx * bi2);
            a3 = fma(dot(w3a, x0) + dot(w3b, x1), sc3, sx * bi3);
        }
        float o0 = simd_sum(a0), o1 = simd_sum(a1), o2 = simd_sum(a2), o3 = simd_sum(a3);
        if (lane == 0u) {
            device bfloat* dst = q_lat + ((uint64_t)i * NH + h) * 576u + rb;
            dst[0] = (bfloat)o0; dst[1] = (bfloat)o1; dst[2] = (bfloat)o2; dst[3] = (bfloat)o3;
        }
    }
}

// Grid = (32 * 32 = 1024, 1), TG = (128)
kernel void mla_absorb_q_rope_dec_mlx8(
    device const bfloat* Q [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const float* inv_freq [[buffer(4)]], device const uint32_t* pos_ids [[buffer(5)]],
    device bfloat* q_lat [[buffer(6)]], constant MlaHeadProjParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint flat = stripe_tile_id(tgid, 1024u);
    uint h = flat >> 5, tile = flat & 31u;
    switch (p.B) {
        case 1u: mla_absorb_dec_mlx8_impl<1u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 2u: mla_absorb_dec_mlx8_impl<2u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 3u: mla_absorb_dec_mlx8_impl<3u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        default: mla_absorb_dec_mlx8_impl<4u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
    }
}

kernel void mla_absorb_q_rope_dec_hi_mlx8(
    device const bfloat* Q [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const float* inv_freq [[buffer(4)]], device const uint32_t* pos_ids [[buffer(5)]],
    device bfloat* q_lat [[buffer(6)]], constant MlaHeadProjParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint flat = stripe_tile_id(tgid, 1024u);
    uint h = flat >> 5, tile = flat & 31u;
    switch (p.B) {
        case 5u:  mla_absorb_dec_mlx8_impl<5u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 6u:  mla_absorb_dec_mlx8_impl<6u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 7u:  mla_absorb_dec_mlx8_impl<7u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 8u:  mla_absorb_dec_mlx8_impl<8u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 9u:  mla_absorb_dec_mlx8_impl<9u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 10u: mla_absorb_dec_mlx8_impl<10u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        case 11u: mla_absorb_dec_mlx8_impl<11u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
        default:  mla_absorb_dec_mlx8_impl<12u>(Q, W, S, B_bias, inv_freq, pos_ids, q_lat, h, tile, sg, lane); break;
    }
}

// Grid = (8, ceil(B/64), 32), TG = (128)
kernel void mla_absorb_q_rope_nax_mlx8(
    device const bfloat* Q [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const float* inv_freq [[buffer(4)]], device const uint32_t* pos_ids [[buffer(5)]],
    device bfloat* q_lat [[buffer(6)]], constant MlaHeadProjParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint NH = 32u;
    uint n_tile = tgid.x, m0 = tgid.y * 64u, h = tgid.z;
    if (m0 >= p.B || h >= NH) return;
    uint mc = min(64u, p.B - m0);
    uint n0 = n_tile * 64u;
    if (n_tile == 0u) {
        uint pair = tid & 31u, r_start = tid >> 5;
        for (uint r = r_start; r < mc; r += 4u) {
            device const bfloat* qpe = Q + ((uint64_t)(m0 + r) * NH + h) * 256u + 192u;
            float x0 = (float)qpe[pair * 2u + 0u], x1 = (float)qpe[pair * 2u + 1u];
            float ang = (float)pos_ids[m0 + r] * inv_freq[pair];
            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
            device bfloat* dst_pe = q_lat + ((uint64_t)(m0 + r) * NH + h) * 576u + 512u;
            dst_pe[pair * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
            dst_pe[pair * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
        }
    }
    threadgroup bfloat smQ[4096], smW[4096];
    auto tSmQ = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smQ, extents<int32_t, 64, 64>());
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tSmQ), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u;
    uint r_glob_w = n0 + r_loc;
    device const uint32_t* wh = W + ((uint64_t)h * 512u + r_glob_w) * 48u;
    device const bfloat*   sh = S + ((uint64_t)h * 512u + r_glob_w) * 3u;
    device const bfloat*   bh = B_bias + ((uint64_t)h * 512u + r_glob_w) * 3u;

    for (uint k0 = 0u; k0 < 192u; k0 += 64u) {
        threadgroup ulong2* dq = (threadgroup ulong2*)(smQ + r_loc * 64u + c_off);
        if (r_loc < mc) {
            device const ulong2* sq = (device const ulong2*)(Q + ((uint64_t)(m0 + r_loc) * NH + h) * 256u + k0 + c_off);
            dq[0] = sq[0]; dq[1] = sq[1]; dq[2] = sq[2]; dq[3] = sq[3];
        } else {
            dq[0] = ulong2(0ull); dq[1] = ulong2(0ull); dq[2] = ulong2(0ull); dq[3] = ulong2(0ull);
        }
        uint g = k0 >> 6;
        float sc = (float)sh[g], bi = (float)bh[g];
        device const uint4* wp = (device const uint4*)(wh + ((k0 + c_off) >> 2));
        threadgroup bfloat4* dw = (threadgroup bfloat4*)(smW + r_loc * 64u + c_off);
        unpack_u8_16_to_bf4(wp[0], sc, bi, dw + 0u);
        unpack_u8_16_to_bf4(wp[1], sc, bi, dw + 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tSmQ, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = (uint)idx[1];
            if (row < mc && col < 512u) q_lat[((uint64_t)(m0 + row) * NH + h) * 576u + col] = (bfloat)cC[i];
        }
    }
}

template <uint NB>
inline void mla_unembed_dec_mlx8_impl(
    device const bfloat* o_lat, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device bfloat* out, uint h, uint tile, uint sg, uint lane
) {
    constexpr uint NH = 32u;
    uint rb = tile * 16u + sg * 4u;
    uint col = lane * 16u;
    uint g = lane >> 2;
    uint ko = col >> 2;
    device const uint32_t* wh = W + (uint64_t)h * 256u * 128u; // 512 / 4 = 128 U32
    device const bfloat*   sh = S + (uint64_t)h * 256u * 8u;
    device const bfloat*   bh = B_bias + (uint64_t)h * 256u * 8u;

    uint4 q0 = *(device const uint4*)(wh + (uint64_t)(rb + 0u) * 128u + ko);
    uint4 q1 = *(device const uint4*)(wh + (uint64_t)(rb + 1u) * 128u + ko);
    uint4 q2 = *(device const uint4*)(wh + (uint64_t)(rb + 2u) * 128u + ko);
    uint4 q3 = *(device const uint4*)(wh + (uint64_t)(rb + 3u) * 128u + ko);
    float sc0 = (float)sh[(uint64_t)(rb + 0u) * 8u + g], bi0 = (float)bh[(uint64_t)(rb + 0u) * 8u + g];
    float sc1 = (float)sh[(uint64_t)(rb + 1u) * 8u + g], bi1 = (float)bh[(uint64_t)(rb + 1u) * 8u + g];
    float sc2 = (float)sh[(uint64_t)(rb + 2u) * 8u + g], bi2 = (float)bh[(uint64_t)(rb + 2u) * 8u + g];
    float sc3 = (float)sh[(uint64_t)(rb + 3u) * 8u + g], bi3 = (float)bh[(uint64_t)(rb + 3u) * 8u + g];

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        device const ulong2* xp = (device const ulong2*)(o_lat + ((uint64_t)i * NH + h) * 512u + col);
        ulong2 x01 = xp[0], x23 = xp[1];
        float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
        float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
        float4 xs = (fx0 + fx1) + (fx2 + fx3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        float d0 = dot(float4(as_type<uchar4>(q0.x)), fx0) + dot(float4(as_type<uchar4>(q0.y)), fx1) + dot(float4(as_type<uchar4>(q0.z)), fx2) + dot(float4(as_type<uchar4>(q0.w)), fx3);
        float d1 = dot(float4(as_type<uchar4>(q1.x)), fx0) + dot(float4(as_type<uchar4>(q1.y)), fx1) + dot(float4(as_type<uchar4>(q1.z)), fx2) + dot(float4(as_type<uchar4>(q1.w)), fx3);
        float d2 = dot(float4(as_type<uchar4>(q2.x)), fx0) + dot(float4(as_type<uchar4>(q2.y)), fx1) + dot(float4(as_type<uchar4>(q2.z)), fx2) + dot(float4(as_type<uchar4>(q2.w)), fx3);
        float d3 = dot(float4(as_type<uchar4>(q3.x)), fx0) + dot(float4(as_type<uchar4>(q3.y)), fx1) + dot(float4(as_type<uchar4>(q3.z)), fx2) + dot(float4(as_type<uchar4>(q3.w)), fx3);
        float o0 = simd_sum(fma(d0, sc0, sx * bi0));
        float o1 = simd_sum(fma(d1, sc1, sx * bi1));
        float o2 = simd_sum(fma(d2, sc2, sx * bi2));
        float o3 = simd_sum(fma(d3, sc3, sx * bi3));
        if (lane == 0u) {
            device bfloat* dst = out + ((uint64_t)i * NH + h) * 256u + rb;
            dst[0] = (bfloat)o0; dst[1] = (bfloat)o1; dst[2] = (bfloat)o2; dst[3] = (bfloat)o3;
        }
    }
}

// Grid = (32 * 16 = 512, 1), TG = (128)
kernel void mla_unembed_out_dec_mlx8(
    device const bfloat* o_lat [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant MlaHeadProjParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint flat = stripe_tile_id(tgid, 512u);
    uint h = flat >> 4, tile = flat & 15u;
    switch (p.B) {
        case 1u: mla_unembed_dec_mlx8_impl<1u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 2u: mla_unembed_dec_mlx8_impl<2u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 3u: mla_unembed_dec_mlx8_impl<3u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        default: mla_unembed_dec_mlx8_impl<4u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
    }
}

kernel void mla_unembed_out_dec_hi_mlx8(
    device const bfloat* o_lat [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant MlaHeadProjParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint flat = stripe_tile_id(tgid, 512u);
    uint h = flat >> 4, tile = flat & 15u;
    switch (p.B) {
        case 5u:  mla_unembed_dec_mlx8_impl<5u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 6u:  mla_unembed_dec_mlx8_impl<6u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 7u:  mla_unembed_dec_mlx8_impl<7u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 8u:  mla_unembed_dec_mlx8_impl<8u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 9u:  mla_unembed_dec_mlx8_impl<9u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 10u: mla_unembed_dec_mlx8_impl<10u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        case 11u: mla_unembed_dec_mlx8_impl<11u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
        default:  mla_unembed_dec_mlx8_impl<12u>(o_lat, W, S, B_bias, out, h, tile, sg, lane); break;
    }
}

// Grid = (4, ceil(B/64), 32), TG = (128)
kernel void mla_unembed_out_nax_mlx8(
    device const bfloat* o_lat [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant MlaHeadProjParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint NH = 32u;
    uint n_tile = tgid.x, m0 = tgid.y * 64u, h = tgid.z;
    if (m0 >= p.B || h >= NH) return;
    uint mc = min(64u, p.B - m0);
    uint n0 = n_tile * 64u;
    threadgroup bfloat smO[4096], smW[4096];
    auto tSmO = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smO, extents<int32_t, 64, 64>());
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tSmO), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint r_loc = tid >> 1, c_off = (tid & 1u) * 32u;
    uint r_glob_w = n0 + r_loc;
    device const uint32_t* wh = W + ((uint64_t)h * 256u + r_glob_w) * 128u;
    device const bfloat*   sh = S + ((uint64_t)h * 256u + r_glob_w) * 8u;
    device const bfloat*   bh = B_bias + ((uint64_t)h * 256u + r_glob_w) * 8u;

    for (uint k0 = 0u; k0 < 512u; k0 += 64u) {
        threadgroup ulong2* do_p = (threadgroup ulong2*)(smO + r_loc * 64u + c_off);
        if (r_loc < mc) {
            device const ulong2* so_p = (device const ulong2*)(o_lat + ((uint64_t)(m0 + r_loc) * NH + h) * 512u + k0 + c_off);
            do_p[0] = so_p[0]; do_p[1] = so_p[1]; do_p[2] = so_p[2]; do_p[3] = so_p[3];
        } else {
            do_p[0] = ulong2(0ull); do_p[1] = ulong2(0ull); do_p[2] = ulong2(0ull); do_p[3] = ulong2(0ull);
        }
        uint g = k0 >> 6;
        float sc = (float)sh[g], bi = (float)bh[g];
        device const uint4* wp = (device const uint4*)(wh + ((k0 + c_off) >> 2));
        threadgroup bfloat4* dw = (threadgroup bfloat4*)(smW + r_loc * 64u + c_off);
        unpack_u8_16_to_bf4(wp[0], sc, bi, dw + 0u);
        unpack_u8_16_to_bf4(wp[1], sc, bi, dw + 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tSmO, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = (uint)idx[1];
            if (row < mc && col < 256u) out[((uint64_t)(m0 + row) * NH + h) * 256u + col] = (bfloat)cC[i];
        }
    }
}

// 9.6 MLX8 MoE Decode (B=1 Direct + B=2..16 Zero-Spill Deduplicated) — works for any p.N (1024 TP=2!)
kernel void moe_up_swiglu_b1_mlx8(
    device const bfloat* x [[buffer(0)]],
    device const uint32_t* Wg [[buffer(1)]], device const bfloat* Sg [[buffer(2)]], device const bfloat* Bg [[buffer(3)]],
    device const uint32_t* Wu [[buffer(4)]], device const bfloat* Su [[buffer(5)]], device const bfloat* Bu [[buffer(6)]],
    device const uint32_t* indices [[buffer(7)]],
    device bfloat* act_out [[buffer(8)]],
    constant MoeDecParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint tiles_per_e = p.N >> 3;
    uint total_tiles = 8u * tiles_per_e;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint slot = flat / tiles_per_e;
    uint rb = (flat - slot * tiles_per_e) * 8u + sg * 2u;
    uint exp_id = indices[slot];
    uint kw = p.H >> 2, kg = p.H >> 6;
    uint64_t r0 = (uint64_t)exp_id * p.N + rb, r1 = r0 + 1ull;

    device const uint32_t* wg0 = Wg + r0 * kw, *wg1 = Wg + r1 * kw;
    device const bfloat*   sg0 = Sg + r0 * kg, *sg1 = Sg + r1 * kg;
    device const bfloat*   bg0 = Bg + r0 * kg, *bg1 = Bg + r1 * kg;
    device const uint32_t* wu0 = Wu + r0 * kw, *wu1 = Wu + r1 * kw;
    device const bfloat*   su0 = Su + r0 * kg, *su1 = Su + r1 * kg;
    device const bfloat*   bu0 = Bu + r0 * kg, *bu1 = Bu + r1 * kg;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6, ko = k >> 2;
        device const ulong2* xp = (device const ulong2*)(x + k);
        ulong2 x01 = xp[0], x23 = xp[1];
        float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
        float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
        float4 xs = (fx0 + fx1) + (fx2 + fx3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        uint4 qg0 = *(device const uint4*)(wg0 + ko), qg1 = *(device const uint4*)(wg1 + ko);
        uint4 qu0 = *(device const uint4*)(wu0 + ko), qu1 = *(device const uint4*)(wu1 + ko);
        float dg0 = dot(float4(as_type<uchar4>(qg0.x)), fx0) + dot(float4(as_type<uchar4>(qg0.y)), fx1) + dot(float4(as_type<uchar4>(qg0.z)), fx2) + dot(float4(as_type<uchar4>(qg0.w)), fx3);
        float dg1 = dot(float4(as_type<uchar4>(qg1.x)), fx0) + dot(float4(as_type<uchar4>(qg1.y)), fx1) + dot(float4(as_type<uchar4>(qg1.z)), fx2) + dot(float4(as_type<uchar4>(qg1.w)), fx3);
        float du0 = dot(float4(as_type<uchar4>(qu0.x)), fx0) + dot(float4(as_type<uchar4>(qu0.y)), fx1) + dot(float4(as_type<uchar4>(qu0.z)), fx2) + dot(float4(as_type<uchar4>(qu0.w)), fx3);
        float du1 = dot(float4(as_type<uchar4>(qu1.x)), fx0) + dot(float4(as_type<uchar4>(qu1.y)), fx1) + dot(float4(as_type<uchar4>(qu1.z)), fx2) + dot(float4(as_type<uchar4>(qu1.w)), fx3);
        ag0 = fma(dg0, (float)sg0[g], fma(sx, (float)bg0[g], ag0));
        ag1 = fma(dg1, (float)sg1[g], fma(sx, (float)bg1[g], ag1));
        au0 = fma(du0, (float)su0[g], fma(sx, (float)bu0[g], au0));
        au1 = fma(du1, (float)su1[g], fma(sx, (float)bu1[g], au1));
    }
    float gv0 = (float)(bfloat)simd_sum(ag0), uv0 = (float)(bfloat)simd_sum(au0);
    float gv1 = (float)(bfloat)simd_sum(ag1), uv1 = (float)(bfloat)simd_sum(au1);
    if (lane == 0u) {
        act_out[(uint64_t)slot * p.N + rb]      = (bfloat)(silu_f32(gv0) * uv0);
        act_out[(uint64_t)slot * p.N + rb + 1u] = (bfloat)(silu_f32(gv1) * uv1);
    }
}

kernel void moe_dn_b1_mlx8(
    device const bfloat* act [[buffer(0)]],
    device const uint32_t* Wd [[buffer(1)]], device const bfloat* Sd [[buffer(2)]], device const bfloat* Bd [[buffer(3)]],
    device const uint32_t* indices [[buffer(4)]], device const bfloat* weights [[buffer(5)]],
    device float* y_slot_out [[buffer(6)]], constant MoeDecParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint tiles_per_e = p.H >> 4;
    uint total_tiles = 8u * tiles_per_e;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint slot = flat / tiles_per_e;
    uint hb = (flat - slot * tiles_per_e) * 16u + sg * 4u;
    uint exp_id = indices[slot];
    float scr = (float)weights[slot];
    uint64_t rg0 = (uint64_t)exp_id * p.H + hb;
    uint kw = p.N >> 2, kg = p.N >> 6;

    device const uint32_t* w0p = Wd + (rg0 + 0ull) * kw, *w1p = Wd + (rg0 + 1ull) * kw;
    device const uint32_t* w2p = Wd + (rg0 + 2ull) * kw, *w3p = Wd + (rg0 + 3ull) * kw;
    device const bfloat*   s0p = Sd + (rg0 + 0ull) * kg, *s1p = Sd + (rg0 + 1ull) * kg;
    device const bfloat*   s2p = Sd + (rg0 + 2ull) * kg, *s3p = Sd + (rg0 + 3ull) * kg;
    device const bfloat*   b0p = Bd + (rg0 + 0ull) * kg, *b1p = Bd + (rg0 + 1ull) * kg;
    device const bfloat*   b2p = Bd + (rg0 + 2ull) * kg, *b3p = Bd + (rg0 + 3ull) * kg;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 16u; k < p.N; k += 512u) {
        uint g = k >> 6, ko = k >> 2;
        device const ulong2* xp = (device const ulong2*)(act + (uint64_t)slot * p.N + k);
        ulong2 x01 = xp[0], x23 = xp[1];
        float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
        float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
        float4 xs = (fx0 + fx1) + (fx2 + fx3);
        float sx = (xs.x + xs.y) + (xs.z + xs.w);
        uint4 q0 = *(device const uint4*)(w0p + ko), q1 = *(device const uint4*)(w1p + ko);
        uint4 q2 = *(device const uint4*)(w2p + ko), q3 = *(device const uint4*)(w3p + ko);
        float tv0 = dot(float4(as_type<uchar4>(q0.x)), fx0) + dot(float4(as_type<uchar4>(q0.y)), fx1) + dot(float4(as_type<uchar4>(q0.z)), fx2) + dot(float4(as_type<uchar4>(q0.w)), fx3);
        float tv1 = dot(float4(as_type<uchar4>(q1.x)), fx0) + dot(float4(as_type<uchar4>(q1.y)), fx1) + dot(float4(as_type<uchar4>(q1.z)), fx2) + dot(float4(as_type<uchar4>(q1.w)), fx3);
        float tv2 = dot(float4(as_type<uchar4>(q2.x)), fx0) + dot(float4(as_type<uchar4>(q2.y)), fx1) + dot(float4(as_type<uchar4>(q2.z)), fx2) + dot(float4(as_type<uchar4>(q2.w)), fx3);
        float tv3 = dot(float4(as_type<uchar4>(q3.x)), fx0) + dot(float4(as_type<uchar4>(q3.y)), fx1) + dot(float4(as_type<uchar4>(q3.z)), fx2) + dot(float4(as_type<uchar4>(q3.w)), fx3);
        a0 = fma(tv0, (float)s0p[g], fma(sx, (float)b0p[g], a0));
        a1 = fma(tv1, (float)s1p[g], fma(sx, (float)b1p[g], a1));
        a2 = fma(tv2, (float)s2p[g], fma(sx, (float)b2p[g], a2));
        a3 = fma(tv3, (float)s3p[g], fma(sx, (float)b3p[g], a3));
    }
    float sv0 = (float)(bfloat)simd_sum(a0), sv1 = (float)(bfloat)simd_sum(a1);
    float sv2 = (float)(bfloat)simd_sum(a2), sv3 = (float)(bfloat)simd_sum(a3);
    if (lane == 0u) {
        uint64_t base = (uint64_t)hb * 8u + slot;
        y_slot_out[base +  0u] = sv0 * scr;
        y_slot_out[base +  8u] = sv1 * scr;
        y_slot_out[base + 16u] = sv2 * scr;
        y_slot_out[base + 24u] = sv3 * scr;
    }
}

// Move 37: Fused B=1 MoE Down + Weighted Combine + Shared Add -> partial_out (ELIMINATES y_slot_out + moe_combine_partial + 1 device barrier!)
// Grid = (H / 8 = 768), TG = (128 = 4 SGs, 2 rows/SG -> 100% saturation of 80 M5 Ultra GPU cores!)
kernel void moe_dn_b1_fused_partial_mlx8(
    device const bfloat* act       [[buffer(0)]], // [8, N]
    device const uint32_t* Wd      [[buffer(1)]], // [256, H, N/4]
    device const bfloat* Sd        [[buffer(2)]], // [256, H, N/64]
    device const bfloat* Bd        [[buffer(3)]], // [256, H, N/64]
    device const uint32_t* indices [[buffer(4)]], // [8]
    device const bfloat* weights   [[buffer(5)]], // [8]
    device const bfloat* sh_out    [[buffer(6)]], // [H]
    device bfloat* partial_out     [[buffer(7)]], // [H]
    constant MoeDecParams& p       [[buffer(8)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint num_tiles = p.H >> 3;
    if (tgid >= num_tiles) return;
    uint hb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    uint kw = p.N >> 2, kg = p.N >> 6;

    float s0[8], s1[8];
    for (uint slot = 0u; slot < 8u; ++slot) {
        uint exp_id = indices[slot];
        float scr = (float)weights[slot];
        uint64_t r0 = (uint64_t)exp_id * p.H + hb;
        uint64_t r1 = r0 + 1ull;
        device const uint32_t* w0p = Wd + r0 * kw, *w1p = Wd + r1 * kw;
        device const bfloat*   s0p = Sd + r0 * kg, *s1p = Sd + r1 * kg;
        device const bfloat*   b0p = Bd + r0 * kg, *b1p = Bd + r1 * kg;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint k = lane * 16u; k < p.N; k += 512u) {
            uint g = k >> 6, ko = k >> 2;
            device const ulong2* xp = (device const ulong2*)(act + (uint64_t)slot * p.N + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 xs = (fx0 + fx1) + (fx2 + fx3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            uint4 q0 = *(device const uint4*)(w0p + ko), q1 = *(device const uint4*)(w1p + ko);
            float tv0 = dot(float4(as_type<uchar4>(q0.x)), fx0) + dot(float4(as_type<uchar4>(q0.y)), fx1) + dot(float4(as_type<uchar4>(q0.z)), fx2) + dot(float4(as_type<uchar4>(q0.w)), fx3);
            float tv1 = dot(float4(as_type<uchar4>(q1.x)), fx0) + dot(float4(as_type<uchar4>(q1.y)), fx1) + dot(float4(as_type<uchar4>(q1.z)), fx2) + dot(float4(as_type<uchar4>(q1.w)), fx3);
            a0 = fma(tv0, (float)s0p[g], fma(sx, (float)b0p[g], a0));
            a1 = fma(tv1, (float)s1p[g], fma(sx, (float)b1p[g], a1));
        }
        s0[slot] = (float)(bfloat)simd_sum(a0) * scr;
        s1[slot] = (float)(bfloat)simd_sum(a1) * scr;
    }
    if (lane == 0u) {
        float tot0 = ((s0[0] + s0[4]) + (s0[1] + s0[5])) + ((s0[2] + s0[6]) + (s0[3] + s0[7]));
        float tot1 = ((s1[0] + s1[4]) + (s1[1] + s1[5])) + ((s1[2] + s1[6]) + (s1[3] + s1[7]));
        partial_out[hb]      = (bfloat)((float)(bfloat)tot0 + (float)sh_out[hb]);
        partial_out[hb + 1u] = (bfloat)((float)(bfloat)tot1 + (float)sh_out[hb + 1u]);
    }
}

template <uint NC>
inline void moe8_up_dedup_nc(
    device const bfloat* x,
    device const uint32_t* wg, device const bfloat* sg_p, device const bfloat* bg_p,
    device const uint32_t* wu, device const bfloat* su_p, device const bfloat* bu_p,
    device const uint32_t* u_rows, device const uint32_t* u_slots,
    device bfloat* act_out, uint u, uint c0, uint row, constant MoeDecParams& p, uint lane
) {
    float ag[NC], au[NC];
    uint rows_l[NC], slots_l[NC];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        rows_l[c] = u_rows[u * 16u + c0 + c];
        slots_l[c] = u_slots[u * 16u + c0 + c];
        ag[c] = 0.0f; au[c] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6, ko = k >> 2;
        float gsc = (float)sg_p[g], gbi = (float)bg_p[g];
        float usc = (float)su_p[g], ubi = (float)bu_p[g];
        uint4 qg = *(device const uint4*)(wg + ko);
        uint4 qu = *(device const uint4*)(wu + ko);
        float4 fg0 = float4(as_type<uchar4>(qg.x)), fg1 = float4(as_type<uchar4>(qg.y));
        float4 fg2 = float4(as_type<uchar4>(qg.z)), fg3 = float4(as_type<uchar4>(qg.w));
        float4 fu0 = float4(as_type<uchar4>(qu.x)), fu1 = float4(as_type<uchar4>(qu.y));
        float4 fu2 = float4(as_type<uchar4>(qu.z)), fu3 = float4(as_type<uchar4>(qu.w));
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NC; ++c) {
            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)rows_l[c] * p.H + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 xs = (fx0 + fx1) + (fx2 + fx3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            float tg = dot(fg0, fx0) + dot(fg1, fx1) + dot(fg2, fx2) + dot(fg3, fx3);
            float tu = dot(fu0, fx0) + dot(fu1, fx1) + dot(fu2, fx2) + dot(fu3, fx3);
            ag[c] = fma(tg, gsc, fma(sx, gbi, ag[c]));
            au[c] = fma(tu, usc, fma(sx, ubi, au[c]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        float gv = (float)(bfloat)simd_sum(ag[c]), uv = (float)(bfloat)simd_sum(au[c]);
        if (lane == 0u) act_out[(uint64_t)slots_l[c] * p.N + row] = (bfloat)(silu_f32(gv) * uv);
    }
}

template <uint NC>
inline void moe8_up_dedup_2r_nc(
    device const bfloat* x,
    device const uint32_t* wg0, device const uint32_t* wg1,
    device const bfloat* sg0, device const bfloat* sg1,
    device const bfloat* bg0, device const bfloat* bg1,
    device const uint32_t* wu0, device const uint32_t* wu1,
    device const bfloat* su0, device const bfloat* su1,
    device const bfloat* bu0, device const bfloat* bu1,
    device const uint32_t* u_rows, device const uint32_t* u_slots,
    device bfloat* act_out, uint u, uint rb, constant MoeDecParams& p, uint lane
) {
    float ag0[NC], ag1[NC], au0[NC], au1[NC];
    uint rows_l[NC], slots_l[NC];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        rows_l[c] = u_rows[u * 16u + c];
        slots_l[c] = u_slots[u * 16u + c];
        ag0[c] = 0.0f; ag1[c] = 0.0f; au0[c] = 0.0f; au1[c] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6, ko = k >> 2;
        float gsc0 = (float)sg0[g], gbi0 = (float)bg0[g], gsc1 = (float)sg1[g], gbi1 = (float)bg1[g];
        float usc0 = (float)su0[g], ubi0 = (float)bu0[g], usc1 = (float)su1[g], ubi1 = (float)bu1[g];
        uint4 qg0 = *(device const uint4*)(wg0 + ko), qg1 = *(device const uint4*)(wg1 + ko);
        uint4 qu0 = *(device const uint4*)(wu0 + ko), qu1 = *(device const uint4*)(wu1 + ko);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NC; ++c) {
            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)rows_l[c] * p.H + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 xs = (fx0 + fx1) + (fx2 + fx3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            float tg0 = dot(float4(as_type<uchar4>(qg0.x)), fx0) + dot(float4(as_type<uchar4>(qg0.y)), fx1) + dot(float4(as_type<uchar4>(qg0.z)), fx2) + dot(float4(as_type<uchar4>(qg0.w)), fx3);
            float tg1 = dot(float4(as_type<uchar4>(qg1.x)), fx0) + dot(float4(as_type<uchar4>(qg1.y)), fx1) + dot(float4(as_type<uchar4>(qg1.z)), fx2) + dot(float4(as_type<uchar4>(qg1.w)), fx3);
            float tu0 = dot(float4(as_type<uchar4>(qu0.x)), fx0) + dot(float4(as_type<uchar4>(qu0.y)), fx1) + dot(float4(as_type<uchar4>(qu0.z)), fx2) + dot(float4(as_type<uchar4>(qu0.w)), fx3);
            float tu1 = dot(float4(as_type<uchar4>(qu1.x)), fx0) + dot(float4(as_type<uchar4>(qu1.y)), fx1) + dot(float4(as_type<uchar4>(qu1.z)), fx2) + dot(float4(as_type<uchar4>(qu1.w)), fx3);
            ag0[c] = fma(tg0, gsc0, fma(sx, gbi0, ag0[c]));
            ag1[c] = fma(tg1, gsc1, fma(sx, gbi1, ag1[c]));
            au0[c] = fma(tu0, usc0, fma(sx, ubi0, au0[c]));
            au1[c] = fma(tu1, usc1, fma(sx, ubi1, au1[c]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        float gv0 = (float)(bfloat)simd_sum(ag0[c]), uv0 = (float)(bfloat)simd_sum(au0[c]);
        float gv1 = (float)(bfloat)simd_sum(ag1[c]), uv1 = (float)(bfloat)simd_sum(au1[c]);
        if (lane == 0u) {
            act_out[(uint64_t)slots_l[c] * p.N + rb]      = (bfloat)(silu_f32(gv0) * uv0);
            act_out[(uint64_t)slots_l[c] * p.N + rb + 1u] = (bfloat)(silu_f32(gv1) * uv1);
        }
    }
}

kernel void moe_up_swiglu_mlx8_dedup(
    device const bfloat* x [[buffer(0)]],
    device const uint32_t* Wg [[buffer(1)]], device const bfloat* Sg [[buffer(2)]], device const bfloat* Bg [[buffer(3)]],
    device const uint32_t* Wu [[buffer(4)]], device const bfloat* Su [[buffer(5)]], device const bfloat* Bu [[buffer(6)]],
    device const uint32_t* u_exp [[buffer(7)]], device const uint32_t* u_cnt [[buffer(8)]],
    device const uint32_t* u_rows [[buffer(9)]], device const uint32_t* u_slots [[buffer(10)]],
    device const uint32_t* u_num [[buffer(11)]], device bfloat* act_out [[buffer(12)]],
    constant MoeDecParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.N >> 3;
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint rb = (flat - u * tiles_per_u) * 8u + sg * 2u;
    uint exp_id = u_exp[u], cnt = u_cnt[u];
    uint kw = p.H >> 2, kg = p.H >> 6;
    uint64_t r0 = (uint64_t)exp_id * p.N + rb, r1 = r0 + 1ull;
    device const uint32_t* wg0 = Wg + r0 * kw, *wg1 = Wg + r1 * kw;
    device const bfloat*   sg0 = Sg + r0 * kg, *sg1 = Sg + r1 * kg;
    device const bfloat*   bg0 = Bg + r0 * kg, *bg1 = Bg + r1 * kg;
    device const uint32_t* wu0 = Wu + r0 * kw, *wu1 = Wu + r1 * kw;
    device const bfloat*   su0 = Su + r0 * kg, *su1 = Su + r1 * kg;
    device const bfloat*   bu0 = Bu + r0 * kg, *bu1 = Bu + r1 * kg;

    if (cnt == 1u) { moe8_up_dedup_2r_nc<1u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, u, rb, p, lane); return; }
    if (cnt == 2u) { moe8_up_dedup_2r_nc<2u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, u, rb, p, lane); return; }
    if (cnt == 3u) { moe8_up_dedup_2r_nc<3u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, u, rb, p, lane); return; }
    moe8_up_dedup_2r_nc<4u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, u, rb, p, lane);
}

kernel void moe_up_swiglu_mlx8_dedup_hi(
    device const bfloat* x [[buffer(0)]],
    device const uint32_t* Wg [[buffer(1)]], device const bfloat* Sg [[buffer(2)]], device const bfloat* Bg [[buffer(3)]],
    device const uint32_t* Wu [[buffer(4)]], device const bfloat* Su [[buffer(5)]], device const bfloat* Bu [[buffer(6)]],
    device const uint32_t* u_exp [[buffer(7)]], device const uint32_t* u_cnt [[buffer(8)]],
    device const uint32_t* u_rows [[buffer(9)]], device const uint32_t* u_slots [[buffer(10)]],
    device const uint32_t* u_num [[buffer(11)]], device bfloat* act_out [[buffer(12)]],
    constant MoeDecParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.N >> 3;
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint rb = (flat - u * tiles_per_u) * 8u + sg * 2u;
    uint exp_id = u_exp[u], cnt = u_cnt[u];
    uint kw = p.H >> 2, kg = p.H >> 6;
    uint64_t r0 = (uint64_t)exp_id * p.N + rb, r1 = r0 + 1ull;
    device const uint32_t* wg0 = Wg + r0 * kw, *wg1 = Wg + r1 * kw;
    device const bfloat*   sg0 = Sg + r0 * kg, *sg1 = Sg + r1 * kg;
    device const bfloat*   bg0 = Bg + r0 * kg, *bg1 = Bg + r1 * kg;
    device const uint32_t* wu0 = Wu + r0 * kw, *wu1 = Wu + r1 * kw;
    device const bfloat*   su0 = Su + r0 * kg, *su1 = Su + r1 * kg;
    device const bfloat*   bu0 = Bu + r0 * kg, *bu1 = Bu + r1 * kg;
    if (cnt == 1u) { moe8_up_dedup_2r_nc<1u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, u, rb, p, lane); return; }
    if (cnt == 2u) { moe8_up_dedup_2r_nc<2u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, u, rb, p, lane); return; }
    for (uint rr = 0u; rr < 2u; ++rr) {
        uint row = rb + rr;
        uint64_t r_glob = (uint64_t)exp_id * p.N + row;
        device const uint32_t* wg = Wg + r_glob * kw, *wu = Wu + r_glob * kw;
        device const bfloat* sg_p = Sg + r_glob * kg, *bg_p = Bg + r_glob * kg;
        device const bfloat* su_p = Su + r_glob * kg, *bu_p = Bu + r_glob * kg;
        for (uint c0 = 0u; c0 < cnt; c0 += 8u) {
            uint cn = min(8u, cnt - c0);
            switch (cn) {
                case 1u: moe8_up_dedup_nc<1u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 2u: moe8_up_dedup_nc<2u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 3u: moe8_up_dedup_nc<3u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 4u: moe8_up_dedup_nc<4u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 5u: moe8_up_dedup_nc<5u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 6u: moe8_up_dedup_nc<6u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                case 7u: moe8_up_dedup_nc<7u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
                default: moe8_up_dedup_nc<8u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, c0, row, p, lane); break;
            }
        }
    }
}

template <uint NC>
inline void moe8_dn_dedup_nc(
    device const bfloat* act,
    device const uint32_t* w0p, device const uint32_t* w1p, device const uint32_t* w2p, device const uint32_t* w3p,
    device const bfloat* s0p, device const bfloat* s1p, device const bfloat* s2p, device const bfloat* s3p,
    device const bfloat* b0p, device const bfloat* b1p, device const bfloat* b2p, device const bfloat* b3p,
    device const uint32_t* u_slots, device const bfloat* u_scores,
    device float* y_slot_out, uint u, uint c0, uint hb, constant MoeDecParams& p, uint lane
) {
    float a0[NC], a1[NC], a2[NC], a3[NC];
    uint sl_l[NC]; float sc_l[NC];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        a0[c] = 0.0f; a1[c] = 0.0f; a2[c] = 0.0f; a3[c] = 0.0f;
        sl_l[c] = u_slots[u * 16u + c0 + c];
        sc_l[c] = (float)u_scores[u * 16u + c0 + c];
    }
    for (uint k = lane * 16u; k < p.N; k += 512u) {
        uint g = k >> 6, ko = k >> 2;
        float sc0 = (float)s0p[g], bi0 = (float)b0p[g], sc1 = (float)s1p[g], bi1 = (float)b1p[g];
        float sc2 = (float)s2p[g], bi2 = (float)b2p[g], sc3 = (float)s3p[g], bi3 = (float)b3p[g];
        uint4 q0 = *(device const uint4*)(w0p + ko), q1 = *(device const uint4*)(w1p + ko);
        uint4 q2 = *(device const uint4*)(w2p + ko), q3 = *(device const uint4*)(w3p + ko);
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NC; ++c) {
            device const ulong2* xp = (device const ulong2*)(act + (uint64_t)sl_l[c] * p.N + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 xs = (fx0 + fx1) + (fx2 + fx3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            float tv0 = dot(float4(as_type<uchar4>(q0.x)), fx0) + dot(float4(as_type<uchar4>(q0.y)), fx1) + dot(float4(as_type<uchar4>(q0.z)), fx2) + dot(float4(as_type<uchar4>(q0.w)), fx3);
            float tv1 = dot(float4(as_type<uchar4>(q1.x)), fx0) + dot(float4(as_type<uchar4>(q1.y)), fx1) + dot(float4(as_type<uchar4>(q1.z)), fx2) + dot(float4(as_type<uchar4>(q1.w)), fx3);
            float tv2 = dot(float4(as_type<uchar4>(q2.x)), fx0) + dot(float4(as_type<uchar4>(q2.y)), fx1) + dot(float4(as_type<uchar4>(q2.z)), fx2) + dot(float4(as_type<uchar4>(q2.w)), fx3);
            float tv3 = dot(float4(as_type<uchar4>(q3.x)), fx0) + dot(float4(as_type<uchar4>(q3.y)), fx1) + dot(float4(as_type<uchar4>(q3.z)), fx2) + dot(float4(as_type<uchar4>(q3.w)), fx3);
            a0[c] = fma(tv0, sc0, fma(sx, bi0, a0[c]));
            a1[c] = fma(tv1, sc1, fma(sx, bi1, a1[c]));
            a2[c] = fma(tv2, sc2, fma(sx, bi2, a2[c]));
            a3[c] = fma(tv3, sc3, fma(sx, bi3, a3[c]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        float sv0 = (float)(bfloat)simd_sum(a0[c]), sv1 = (float)(bfloat)simd_sum(a1[c]);
        float sv2 = (float)(bfloat)simd_sum(a2[c]), sv3 = (float)(bfloat)simd_sum(a3[c]);
        if (lane == 0u) {
            uint r_tok = sl_l[c] >> 3, k_sl = sl_l[c] & 7u;
            uint64_t base = ((uint64_t)r_tok * p.H + hb) * 8u + k_sl;
            y_slot_out[base +  0u] = sv0 * sc_l[c];
            y_slot_out[base +  8u] = sv1 * sc_l[c];
            y_slot_out[base + 16u] = sv2 * sc_l[c];
            y_slot_out[base + 24u] = sv3 * sc_l[c];
        }
    }
}

// Move 37: Zero-spill 2-row/SG MoE Down dedup (halves register pressure vs 4r/SG + 2x wave occupancy!)
template <uint NC>
inline void moe8_dn_dedup_2r_nc(
    device const bfloat* act,
    device const uint32_t* w0p, device const uint32_t* w1p,
    device const bfloat* s0p, device const bfloat* s1p,
    device const bfloat* b0p, device const bfloat* b1p,
    device const uint32_t* u_slots, device const bfloat* u_scores,
    device float* y_slot_out, uint u, uint c0, uint hb, constant MoeDecParams& p, uint lane
) {
    float a0[NC], a1[NC];
    uint sl_l[NC]; float sc_l[NC];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        a0[c] = 0.0f; a1[c] = 0.0f;
        sl_l[c] = u_slots[u * 16u + c0 + c];
        sc_l[c] = (float)u_scores[u * 16u + c0 + c];
    }
    for (uint k = lane * 16u; k < p.N; k += 512u) {
        uint g = k >> 6, ko = k >> 2;
        float sc0 = (float)s0p[g], bi0 = (float)b0p[g], sc1 = (float)s1p[g], bi1 = (float)b1p[g];
        uint4 q0 = *(device const uint4*)(w0p + ko), q1 = *(device const uint4*)(w1p + ko);
        float4 w00 = float4(as_type<uchar4>(q0.x)), w01 = float4(as_type<uchar4>(q0.y));
        float4 w02 = float4(as_type<uchar4>(q0.z)), w03 = float4(as_type<uchar4>(q0.w));
        float4 w10 = float4(as_type<uchar4>(q1.x)), w11 = float4(as_type<uchar4>(q1.y));
        float4 w12 = float4(as_type<uchar4>(q1.z)), w13 = float4(as_type<uchar4>(q1.w));
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NC; ++c) {
            device const ulong2* xp = (device const ulong2*)(act + (uint64_t)sl_l[c] * p.N + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 xs = (fx0 + fx1) + (fx2 + fx3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            float tv0 = dot(w00, fx0) + dot(w01, fx1) + dot(w02, fx2) + dot(w03, fx3);
            float tv1 = dot(w10, fx0) + dot(w11, fx1) + dot(w12, fx2) + dot(w13, fx3);
            a0[c] = fma(tv0, sc0, fma(sx, bi0, a0[c]));
            a1[c] = fma(tv1, sc1, fma(sx, bi1, a1[c]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        float sv0 = (float)(bfloat)simd_sum(a0[c]), sv1 = (float)(bfloat)simd_sum(a1[c]);
        if (lane == 0u) {
            uint r_tok = sl_l[c] >> 3, k_sl = sl_l[c] & 7u;
            uint64_t base = ((uint64_t)r_tok * p.H + hb) * 8u + k_sl;
            y_slot_out[base + 0u] = sv0 * sc_l[c];
            y_slot_out[base + 8u] = sv1 * sc_l[c];
        }
    }
}

kernel void moe_dn_mlx8_dedup(
    device const bfloat* act [[buffer(0)]],
    device const uint32_t* Wd [[buffer(1)]], device const bfloat* Sd [[buffer(2)]], device const bfloat* Bd [[buffer(3)]],
    device const uint32_t* u_exp [[buffer(4)]], device const uint32_t* u_cnt [[buffer(5)]],
    device const uint32_t* u_slots [[buffer(6)]], device const bfloat* u_scores [[buffer(7)]],
    device const uint32_t* u_num [[buffer(8)]], device float* y_slot_out [[buffer(9)]],
    constant MoeDecParams& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.H >> 3;
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint hb = (flat - u * tiles_per_u) * 8u + sg * 2u;
    uint exp_id = u_exp[u], cnt = u_cnt[u];
    uint64_t rg0 = (uint64_t)exp_id * p.H + hb;
    uint kw = p.N >> 2, kg = p.N >> 6;

    device const uint32_t* w0p = Wd + (rg0 + 0ull) * kw, *w1p = Wd + (rg0 + 1ull) * kw;
    device const bfloat*   s0p = Sd + (rg0 + 0ull) * kg, *s1p = Sd + (rg0 + 1ull) * kg;
    device const bfloat*   b0p = Bd + (rg0 + 0ull) * kg, *b1p = Bd + (rg0 + 1ull) * kg;

    for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
        uint cn = min(4u, cnt - c0);
        switch (cn) {
            case 1u: moe8_dn_dedup_2r_nc<1u>(act, w0p,w1p, s0p,s1p, b0p,b1p, u_slots, u_scores, y_slot_out, u, c0, hb, p, lane); break;
            case 2u: moe8_dn_dedup_2r_nc<2u>(act, w0p,w1p, s0p,s1p, b0p,b1p, u_slots, u_scores, y_slot_out, u, c0, hb, p, lane); break;
            case 3u: moe8_dn_dedup_2r_nc<3u>(act, w0p,w1p, s0p,s1p, b0p,b1p, u_slots, u_scores, y_slot_out, u, c0, hb, p, lane); break;
            default: moe8_dn_dedup_2r_nc<4u>(act, w0p,w1p, s0p,s1p, b0p,b1p, u_slots, u_scores, y_slot_out, u, c0, hb, p, lane); break;
        }
    }
}

// 9.7 TP=2 Parallel Partial Combine (24 TGs/row across 80 cores! 30us -> 3us!)
// Grid = (ceil(H/256) = 24, R, 1), TG = (256)
struct MoePartialCombParams { uint32_t R, H; };
kernel void moe_combine_partial_bf16(
    device const float* y_slot   [[buffer(0)]], // [R, H, 8] FP32
    device const bfloat* sh_out  [[buffer(1)]], // [R, H] BF16
    device bfloat* partial_out   [[buffer(2)]], // [R, H] BF16
    constant MoePartialCombParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint r = tgid.y;
    uint h = tgid.x * 256u + tid;
    if (r >= p.R || h >= p.H) return;
    device const float4* yp = (device const float4*)(y_slot + ((uint64_t)r * p.H + h) * 8u);
    float4 ys = yp[0] + yp[1];
    float routed = (ys.x + ys.y) + (ys.z + ys.w);
    partial_out[(uint64_t)r * p.H + h] = (bfloat)((float)(bfloat)routed + (float)sh_out[(uint64_t)r * p.H + h]);
}

kernel void moe_pf_combine_partial(
    device const bfloat* y_packed  [[buffer(0)]], // [R*8, 6144]
    device const uint32_t* inv_pos [[buffer(1)]], // [R*8]
    device const bfloat* scores    [[buffer(2)]], // [R*8]
    device const bfloat* sh_out    [[buffer(3)]], // [R, 6144]
    device bfloat* partial_out     [[buffer(4)]], // [R, 6144]
    constant MoePartialCombParams& p [[buffer(5)]],
    uint r                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    if (r >= p.R) return;
    uint base_slot = r * 8u;
    uint H8 = p.H >> 3;
    device ulong2* po = (device ulong2*)(partial_out + (uint64_t)r * p.H);
    device const ulong2* sh = (device const ulong2*)(sh_out + (uint64_t)r * p.H);
    uint p_rows[8];
    float scs[8];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        p_rows[k] = inv_pos[base_slot + k];
        scs[k] = (float)scores[base_slot + k];
    }
    for (uint i = tid; i < H8; i += 256u) {
        ulong2 sh_raw = sh[i];
        float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            ulong2 yr = ((device const ulong2*)(y_packed + (uint64_t)p_rows[k] * p.H))[i];
            acc0 += float4(as_type<bfloat4>(yr.x)) * scs[k];
            acc1 += float4(as_type<bfloat4>(yr.y)) * scs[k];
        }
        bfloat4 s0 = bfloat4(float4(bfloat4(acc0)) + float4(as_type<bfloat4>(sh_raw.x)));
        bfloat4 s1 = bfloat4(float4(bfloat4(acc1)) + float4(as_type<bfloat4>(sh_raw.y)));
        po[i] = ulong2(as_type<uint64_t>(s0), as_type<uint64_t>(s1));
    }
}

// 9.8 Grouped Metal 4.1 NAX MLX8 MoE Prefill (TP=2 Local Inner Dim N=1024, H=6144)
template <int BM>
inline void moe8_pf_up_bn32_impl(
    device bfloat* x_packed,
    device const uint32_t* Wg, device const bfloat* Sg, device const bfloat* Bg,
    device const uint32_t* Wu, device const bfloat* Su, device const bfloat* Bu,
    device bfloat* act_packed,
    threadgroup bfloat* smW_g, threadgroup bfloat* smW_u,
    uint e, uint m0, int32_t mc, uint n0, uint tid
) {
    constexpr uint N_LOC = 1024u;
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x_packed + (uint64_t)m0 * 6144u, dextents<int32_t, 2>(6144, mc));
    auto tSmG = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_g, extents<int32_t, 64, 32>());
    auto tSmU = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_u, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmG), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmU), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    uint r_loc = tid >> 2;         // 0..31
    uint c_off = (tid & 3u) * 16u; // 0, 16, 32, 48
    uint64_t r_glob = (uint64_t)e * N_LOC + n0 + r_loc;

    for (uint k0 = 0u; k0 < 6144u; k0 += 64u) {
        uint g = k0 >> 6;
        float gsc = (float)Sg[r_glob * 96u + g], gbi = (float)Bg[r_glob * 96u + g];
        uint4 qg = *(device const uint4*)(Wg + r_glob * 1536u + ((k0 + c_off) >> 2));
        threadgroup bfloat4* dg = (threadgroup bfloat4*)(smW_g + r_loc * 64u + c_off);
        unpack_u8_16_to_bf4(qg, gsc, gbi, dg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, 0);
        op.run(mA, tSmG, cG);

        float usc = (float)Su[r_glob * 96u + g], ubi = (float)Bu[r_glob * 96u + g];
        uint4 qu = *(device const uint4*)(Wu + r_glob * 1536u + ((k0 + c_off) >> 2));
        threadgroup bfloat4* du = (threadgroup bfloat4*)(smW_u + r_loc * 64u + c_off);
        unpack_u8_16_to_bf4(qu, usc, ubi, du);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mA, tSmU, cU);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < N_LOC) {
                float gv = (float)(bfloat)cG[i], uv = (float)(bfloat)cU[i];
                act_packed[(uint64_t)(m0 + (uint)row) * N_LOC + col] = (bfloat)(silu_f32(gv) * uv);
            }
        }
    }
}

kernel void moe_pf_up_nax_bn32_mlx8(
    device bfloat* x_packed [[buffer(0)]],
    device const uint32_t* Wg [[buffer(1)]], device const bfloat* Sg [[buffer(2)]], device const bfloat* Bg [[buffer(3)]],
    device const uint32_t* Wu [[buffer(4)]], device const bfloat* Su [[buffer(5)]], device const bfloat* Bu [[buffer(6)]],
    device const uint32_t* tile_exp [[buffer(7)]], device const uint32_t* tile_m0 [[buffer(8)]], device const uint32_t* tile_mc [[buffer(9)]],
    device bfloat* act_packed [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 5;
    uint n_tile = flat & 31u; // 1024 / 32 = 32
    uint e = tile_exp[m_tile], m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    uint n0 = n_tile * 32u;
    threadgroup bfloat smW_g[2048], smW_u[2048];
    if (mc <= 32) {
        moe8_pf_up_bn32_impl<32>(x_packed, Wg, Sg, Bg, Wu, Su, Bu, act_packed, smW_g, smW_u, e, m0, mc, n0, tid);
    } else {
        moe8_pf_up_bn32_impl<64>(x_packed, Wg, Sg, Bg, Wu, Su, Bu, act_packed, smW_g, smW_u, e, m0, mc, n0, tid);
    }
}

template <int BM>
inline void moe8_pf_dn_impl(
    device bfloat* act_packed,
    device const uint32_t* Wd, device const bfloat* Sd, device const bfloat* Bd,
    device bfloat* y_packed, threadgroup bfloat* smW_pair,
    uint e, uint m0, int32_t mc, uint h0, uint tid
) {
    constexpr uint N_LOC = 1024u;
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(act_packed + (uint64_t)m0 * N_LOC, dextents<int32_t, 2>(N_LOC, mc));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cD = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) if (cD.is_valid_element(i)) cD[i] = 0.0f;

    uint r_loc = tid >> 1;
    uint c_off = (tid & 1u) * 32u;
    uint64_t r_glob = (uint64_t)e * 6144ull + h0 + r_loc;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < N_LOC; k0 += 64u) {
        uint g = k0 >> 6;
        float sc = (float)Sd[r_glob * 16u + g], bi = (float)Bd[r_glob * 16u + g];
        device const uint4* wp = (device const uint4*)(Wd + r_glob * 256u + ((k0 + c_off) >> 2));
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        unpack_u8_16_to_bf4(wp[0], sc, bi, dst + 0u);
        unpack_u8_16_to_bf4(wp[1], sc, bi, dst + 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, 0);
        if (buf == 0u) op.run(mA, tSmW0, cD);
        else           op.run(mA, tSmW1, cD);
        buf ^= 1u;
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) {
            auto idx = cD.get_multidimensional_index(i);
            uint col = h0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 6144u) {
                y_packed[(uint64_t)(m0 + (uint)row) * 6144u + col] = (bfloat)cD[i];
            }
        }
    }
}

kernel void moe_pf_dn_nax_mlx8(
    device bfloat* act_packed [[buffer(0)]],
    device const uint32_t* Wd [[buffer(1)]], device const bfloat* Sd [[buffer(2)]], device const bfloat* Bd [[buffer(3)]],
    device const uint32_t* tile_exp [[buffer(4)]], device const uint32_t* tile_m0 [[buffer(5)]], device const uint32_t* tile_mc [[buffer(6)]],
    device bfloat* y_packed [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat / 96u;
    uint n_tile = flat - m_tile * 96u;
    uint e = tile_exp[m_tile], m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    uint h0 = n_tile * 64u;
    threadgroup bfloat smW_pair[8192];
    if (mc <= 32) {
        moe8_pf_dn_impl<32>(act_packed, Wd, Sd, Bd, y_packed, smW_pair, e, m0, mc, h0, tid);
    } else {
        moe8_pf_dn_impl<64>(act_packed, Wd, Sd, Bd, y_packed, smW_pair, e, m0, mc, h0, tid);
    }
}

#include "kernels_r2.metal"
#include "kernels_r3.metal"
