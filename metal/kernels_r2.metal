// ============================================================================
// kernels_r2.metal — Move 37 Round 2 High-Throughput Metal 4.1 + NAX Kernels
// for GLM-5.3-MLX-8bit Dual-Mac TP=2
// Credits:
//   - Apple MLX 230-TOPS Hardware INT8 NAX Staged QMM (qmm_t_int_nax_staged_impl)
//   - Direct-Gather BM=128 BK=128 Padded Ws[64*136] 8-SG MoE & 8-bit Byte-Radix
//     Top-K adapted from @LazyLocalLLM (opt-v8b, glm53-m5-ultra) building on
//     @u1tra_instinct (drowzeys) and @ashxhart (TensorFold).
//   - Distributed TP=2 GPU Batched Candidate Extraction inspired by oMLX PR #6203.
// ============================================================================

// 1. Distributed TP=2 GPU Batched Candidate Extractor (oMLX PR #6203 inspired)
struct CandExtractParams {
    uint32_t B;
    uint32_t V;
    uint32_t chunks;
    uint32_t max_cands; // 256 per row
    uint32_t id_offset; // 0 for rank 0, 77440 for rank 1
    float delta;        // 20.0f * temp
};

kernel void topk_cands_stage2_filter(
    device const float* logits    [[buffer(0)]],
    device const float* row_max   [[buffer(1)]], // [B]
    device atomic_uint* counts    [[buffer(2)]], // [B]
    device int32_t* out_ids       [[buffer(3)]], // [B, max_cands]
    device float* out_vals        [[buffer(4)]], // [B, max_cands]
    constant CandExtractParams& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    const uint start = chunk * 1024u;
    const uint end = min(start + 1024u, p.V);
    const float thresh = row_max[b] - p.delta;
    device const float* row = logits + (uint64_t)b * p.V;

    threadgroup atomic_uint loc_cnt;
    threadgroup int32_t loc_ids[64];
    threadgroup float   loc_vals[64];
    threadgroup uint    g_base;
    if (tid == 0u) atomic_store_explicit(&loc_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = start + tid; i < end; i += 256u) {
        const float v = row[i];
        if (v >= thresh) {
            const uint lp = atomic_fetch_add_explicit(&loc_cnt, 1u, memory_order_relaxed);
            if (lp < 64u) {
                loc_ids[lp] = (int32_t)(i + p.id_offset);
                loc_vals[lp] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = atomic_load_explicit(&loc_cnt, memory_order_relaxed);
    if (n == 0u) return;
    if (tid == 0u) {
        g_base = atomic_fetch_add_explicit(&counts[b], (n > 64u) ? (p.max_cands + 1u) : n, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n <= 64u && g_base + n <= p.max_cands) {
        device int32_t* di = out_ids  + (uint64_t)b * p.max_cands + g_base;
        device float*   dv = out_vals + (uint64_t)b * p.max_cands + g_base;
        if (tid < n) {
            di[tid] = loc_ids[tid];
            dv[tid] = loc_vals[tid];
        }
    }
}

// ============================================================================
// 2. Shared NAX Helpers (BM=128 BK=128 Padded Ws[64*136])
// ============================================================================
inline short2 r2_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

template <typename P>
inline void r2_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
    const threadgroup bfloat* q0 = Ws + (tn + home.y) * ld + (koff + home.x);
    const bfloat4 r0 = *(const threadgroup bfloat4*)q0;
    const bfloat4 r1 = *(const threadgroup bfloat4*)(q0 + 8 * ld);
    const threadgroup bfloat* q1 = Ws + (tn + 16 + home.y) * ld + (koff + home.x);
    const bfloat4 r2 = *(const threadgroup bfloat4*)q1;
    const bfloat4 r3 = *(const threadgroup bfloat4*)(q1 + 8 * ld);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[j] = r0[j]; pb[4 + j] = r1[j];
        pb[8 + j] = r2[j]; pb[12 + j] = r3[j];
    }
}

template <typename P>
inline void r2_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

// ============================================================================
// 3. Apple MLX 230-TOPS Hardware INT8 NAX Prefill (qmm_t_int_nax_staged_impl g=64)
//    Exact affine INT8 quantize + 16x64x32 register-ct_a + exact BF16 bias/offset!
// ============================================================================
struct QuantInt8Params { uint32_t M, K, kg, M_pad; };
kernel void quantize_bf16_to_int8_g64(
    device const bfloat* X     [[buffer(0)]],
    device int8_t* Xq          [[buffer(1)]],
    device float*  Xs          [[buffer(2)]], // [M_pad, kg]
    device bfloat* Xsum_hi     [[buffer(3)]], // [M_pad, kg]
    device bfloat* Xsum_lo     [[buffer(4)]], // [M_pad, kg]
    constant QuantInt8Params& p[[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    uint g_in_tg = tid >> 3;
    uint sub = tid & 7u;
    uint g = tgid.x * 16u + g_in_tg;
    if (row >= p.M_pad || g >= p.kg) return;
    uint k0 = g * 64u + sub * 8u;
    uint64_t off = (uint64_t)row * p.K + k0;
    if (row >= p.M) {
        *(device uint2*)(Xq + off) = uint2(0u, 0u);
        if (sub == 0u) {
            uint64_t goff = (uint64_t)row * p.kg + g;
            Xs[goff] = 0.0f;
            Xsum_hi[goff] = (bfloat)0.0f;
            Xsum_lo[goff] = (bfloat)0.0f;
        }
        return;
    }
    float4 v0 = float4(*(device const bfloat4*)(X + off));
    float4 v1 = float4(*(device const bfloat4*)(X + off + 4u));
    float amax = max(max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))),
                     max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    char4 q0 = char4(rint(v0 * inv));
    char4 q1 = char4(rint(v1 * inv));
    *(device uint2*)(Xq + off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    int qsum = (int)q0.x + (int)q0.y + (int)q0.z + (int)q0.w + (int)q1.x + (int)q1.y + (int)q1.z + (int)q1.w;
    qsum += simd_shuffle_xor(qsum, 1);
    qsum += simd_shuffle_xor(qsum, 2);
    qsum += simd_shuffle_xor(qsum, 4);
    if (sub == 0u) {
        float sc = amax / 127.0f;
        uint64_t goff = (uint64_t)row * p.kg + g;
        Xs[goff] = sc;
        float sm = sc * (float)qsum;
        bfloat hi = (bfloat)sm;
        Xsum_hi[goff] = hi;
        Xsum_lo[goff] = (bfloat)(sm - (float)hi);
    }
}

template <uint BM, uint NSG>
inline void gemm_mlx8_int8_nax_staged_impl(
    device int8_t* Xq, device const float* Xs, device bfloat* Xsum_hi, device bfloat* Xsum_lo,
    device const uchar* W, device bfloat* S, device bfloat* Bi,
    device const bfloat* aux, device void* C, constant MlxParams& p,
    threadgroup int8_t* Ws, threadgroup bfloat* Sb,
    uint2 tgid, uint tid, uint sg, uint lane
) {
    constexpr int BKP = 80;
    constexpr int TILE_SZ = 64 * BKP;
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * BM, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint sg_m = m0 + sg * 16u;
    const bool active_sg = (sg_m < p.M);
    const uint kg = p.K >> 6;

    const uint qid = lane >> 2;
    const uint fm  = ((qid & 4u) | ((lane >> 1) & 3u));
    const uint fn  = ((qid & 2u) | (lane & 1u)) * 4u;

    const device uint2* x0 = (const device uint2*)(Xq + (uint64_t)(sg_m + fm) * p.K + 2u * fn);
    const device uint2* x1 = x0 + p.K;
    const device float* xs0_p = Xs + (uint64_t)(sg_m + fm) * kg;
    const device float* xs1_p = Xs + (uint64_t)(sg_m + fm + 8u) * kg;

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_ten, int>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) ct_c[i] = 0;

    float acc[32];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) acc[i] = 0.0f;

    const uint bi = (NSG == 4u) ? (tid >> 1) : (tid >> 2);
    const uint bj = (NSG == 4u) ? ((tid & 1u) << 5) : ((tid & 3u) << 4);
    const uint r_glob = n0 + bi;
    const bool valid_r = (r_glob < p.N);
    const uint sb_idx = ((bi & 15u) >> 2) * 16u + (bi >> 4) * 4u + (bi & 3u);

    uint4 pf0, pf1;
    bfloat pf_sc = (bfloat)0.0f;
    auto fetch_w = [&](uint k_off, uint g) {
        if (valid_r) {
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k_off + bj;
            pf0 = *(device const uint4*)wp ^ uint4(0x80808080u);
            if constexpr (NSG == 4u) pf1 = *(device const uint4*)(wp + 16u) ^ uint4(0x80808080u);
            if (bj == 0u) pf_sc = S[(uint64_t)r_glob * kg + g];
        } else {
            pf0 = uint4(0u); pf1 = uint4(0u); pf_sc = (bfloat)0.0f;
        }
    };
    auto store_w = [&](uint st) {
        threadgroup int8_t* dst = Ws + st * TILE_SZ + bi * BKP;
        if constexpr (NSG == 4u) {
            dst += bj;
            *(threadgroup uint4*)(dst)       = uint4(pf0.x, pf0.z, pf1.x, pf1.z);
            *(threadgroup uint4*)(dst + 16u) = uint4(pf0.y, pf0.w, pf1.y, pf1.w);
        } else {
            uint blk = bj & ~31u;
            uint hi8 = (bj & 16u) >> 1;
            *(threadgroup uint2*)(dst + blk + hi8)       = uint2(pf0.x, pf0.z);
            *(threadgroup uint2*)(dst + blk + 16u + hi8) = uint2(pf0.y, pf0.w);
        }
        if (bj == 0u) Sb[st * 64u + sb_idx] = pf_sc;
    };

    uint2 a_cur[2];
    fetch_w(0u, 0u);
    store_w(0u);
    if (active_sg) {
        a_cur[0] = x0[0];
        a_cur[1] = x1[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u, it = 0u; k < p.K; k += 64u, ++it) {
        const bool more = (k + 64u < p.K);
        if (more) fetch_w(k + 64u, (k + 64u) >> 6);
        if (active_sg) {
            threadgroup int8_t* ws = Ws + (it & 1u) * TILE_SZ;
            const threadgroup bfloat* sb = Sb + (it & 1u) * 64u;
            const uint g = k >> 6;
            const float xg0 = xs0_p[g];
            const float xg1 = xs1_p[g];

            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 2u; ++s) {
                const uint kn = (s == 0u) ? (k + 32u) : (more ? (k + 64u) : k);
                const uint2 a_next[2] = {x0[kn >> 3], x1[kn >> 3]};
                #pragma clang loop unroll(full)
                for (short r = 0; r < 2; ++r) {
                    const char4 lo = as_type<char4>(a_cur[r].x);
                    const char4 hi = as_type<char4>(a_cur[r].y);
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        ct_a[4 * r + c]     = lo[c];
                        ct_a[8 + 4 * r + c] = hi[c];
                    }
                }
                b_ten tB(ws + 32u * s, b_ext(), array<int, 2>{1, BKP});
                op.run(ct_a, tB, ct_c);
                a_cur[0] = a_next[0];
                a_cur[1] = a_next[1];
            }

            const threadgroup bfloat4* sv = (const threadgroup bfloat4*)(sb + 4u * fn);
            const float4 sw[4] = {float4(sv[0]), float4(sv[1]), float4(sv[2]), float4(sv[3])};
            #pragma clang loop unroll(full)
            for (short n = 0; n < 4; ++n) {
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    acc[8 * n + c]     = fma((float)ct_c[8 * n + c],     xg0 * sw[n][c], acc[8 * n + c]);
                    acc[8 * n + 4 + c] = fma((float)ct_c[8 * n + 4 + c], xg1 * sw[n][c], acc[8 * n + 4 + c]);
                }
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 32; ++i) ct_c[i] = 0;
        }
        if (more) store_w((it + 1u) & 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Move 37 R3: Double-Buffered 32-Group TG-Staged Bi_eff = Bi + 128*S Epilogue (aliases Ws -> 0 extra TG mem!)
    // Cuts epilogue matmuls in half (4 device passes -> 2 TG-resident passes) & eliminates catastrophic cancellation!
    if ((kg & 31u) == 0u) {
        threadgroup bfloat* Beff = (threadgroup bfloat*)Ws; // [2][64 * 36] = 9.2 KB <= 10.2 KB Ws!
        constexpr int BLD = 36;
        constexpr int BTILE = 64 * BLD;
        constexpr uint NTHR = NSG * 32u;
        constexpr auto desc_f32 = matmul2d_descriptor(16, 64, 32, false, true, false,
                                                      matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_f32, execution_simdgroup> f_op;
        using td = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
        using tb = tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline>;
        auto ct_f = f_op.template get_destination_cooperative_tensor<td, tb, float>();
        if (active_sg) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 32; ++i) ct_f[i] = acc[i];
        }
        auto load_beff = [&](uint g0, uint st) {
            threadgroup bfloat* dst = Beff + st * BTILE;
            // 64 rows x 8 bfloat4 chunks = 512 bfloat4s per 32-group tile
            for (uint idx = tid; idx < 512u; idx += NTHR) {
                const uint r = idx >> 3;
                const uint c4 = (idx & 7u) << 2;
                const uint gr = n0 + r;
                if (gr < p.N) {
                    const uint64_t off = (uint64_t)gr * kg + g0 + c4;
                    const float4 bi4 = float4(*(device const bfloat4*)(Bi + off));
                    const float4 s4  = float4(*(device const bfloat4*)(S  + off));
                    *(threadgroup bfloat4*)(dst + r * BLD + c4) = bfloat4(fma(s4, 128.0f, bi4));
                } else {
                    *(threadgroup bfloat4*)(dst + r * BLD + c4) = bfloat4(float4(0.0f));
                }
            }
        };
        load_beff(0u, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g0 = 0u, it = 0u; g0 < kg; g0 += 32u, ++it) {
            const bool more = (g0 + 32u < kg);
            if (more) load_beff(g0 + 32u, (it + 1u) & 1u);
            if (active_sg) {
                tb tBeff(Beff + (it & 1u) * BTILE, extents<int, 32, 64>(), array<int, 2>{1, BLD});
                td tHi(Xsum_hi + (uint64_t)sg_m * kg + g0, dextents<int, 2>(32, 16), array<int, 2>{1, (int)kg});
                td tLo(Xsum_lo + (uint64_t)sg_m * kg + g0, dextents<int, 2>(32, 16), array<int, 2>{1, (int)kg});
                f_op.run(tHi, tBeff, ct_f);
                f_op.run(tLo, tBeff, ct_f);
            }
            if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!active_sg) return;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) acc[i] = ct_f[i];
    } else {
        if (!active_sg) return;
        constexpr auto desc_f = matmul2d_descriptor(16, 64, dynamic_length_v<int>, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_f, execution_simdgroup> f_op;
        using tt = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
        tt tHi(Xsum_hi + (uint64_t)sg_m * kg, dextents<int, 2>((int)kg, 16), array<int, 2>{1, (int)kg});
        tt tLo(Xsum_lo + (uint64_t)sg_m * kg, dextents<int, 2>((int)kg, 16), array<int, 2>{1, (int)kg});
        tt tBi(Bi + (uint64_t)n0 * kg, dextents<int, 2>((int)kg, 64), array<int, 2>{1, (int)kg});
        tt tS (S  + (uint64_t)n0 * kg, dextents<int, 2>((int)kg, 64), array<int, 2>{1, (int)kg});
        auto ct_f = f_op.template get_destination_cooperative_tensor<tt, tt, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) ct_f[i] = acc[i];
        f_op.run(tHi, tBi, ct_f);
        f_op.run(tLo, tBi, ct_f);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) { acc[i] = ct_f[i]; ct_f[i] = 0.0f; }
        f_op.run(tHi, tS, ct_f);
        f_op.run(tLo, tS, ct_f);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) acc[i] = fma(128.0f, ct_f[i], acc[i]);
    }

    const bool is_bf = (p.flags & 1u) != 0u;
    const bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        const uint col = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint row = sg_m + fm + r * 8u;
            if (row < p.M) {
                if (col + 3u < p.N) {
                    uint64_t off = (uint64_t)row * p.N + col;
                    float4 v = float4(acc[8u * n + 4u * r + 0u], acc[8u * n + 4u * r + 1u],
                                      acc[8u * n + 4u * r + 2u], acc[8u * n + 4u * r + 3u]);
                    if (add_r) v += float4(*(device const bfloat4*)(aux + off));
                    if (is_bf) *(device bfloat4*)((device bfloat*)C + off) = bfloat4(v);
                    else       *(device float4*) ((device float*) C + off) = v;
                } else {
                    for (uint c = 0u; c < 4u; ++c) {
                        if (col + c < p.N) {
                            uint64_t off = (uint64_t)row * p.N + col + c;
                            float v = acc[8u * n + 4u * r + c] + (add_r ? (float)aux[off] : 0.0f);
                            if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                            else       ((device float*)C)[off]  = v;
                        }
                    }
                }
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_mlx8_int8_nax_64x64(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device bfloat* Xsum_hi [[buffer(2)]], device bfloat* Xsum_lo [[buffer(3)]],
    device const uchar* W [[buffer(4)]], device bfloat* S [[buffer(5)]], device bfloat* Bi [[buffer(6)]],
    device const bfloat* aux [[buffer(7)]], device void* C [[buffer(8)]],
    constant MlxParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[2 * 64 * 80];
    threadgroup bfloat Sb[2 * 64];
    gemm_mlx8_int8_nax_staged_impl<64u, 4u>(Xq, Xs, Xsum_hi, Xsum_lo, W, S, Bi, aux, C, p, Ws, Sb, tgid, tid, sg, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_mlx8_int8_nax_128x64(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device bfloat* Xsum_hi [[buffer(2)]], device bfloat* Xsum_lo [[buffer(3)]],
    device const uchar* W [[buffer(4)]], device bfloat* S [[buffer(5)]], device bfloat* Bi [[buffer(6)]],
    device const bfloat* aux [[buffer(7)]], device void* C [[buffer(8)]],
    constant MlxParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[2 * 64 * 80];
    threadgroup bfloat Sb[2 * 64];
    gemm_mlx8_int8_nax_staged_impl<128u, 8u>(Xq, Xs, Xsum_hi, Xsum_lo, W, S, Bi, aux, C, p, Ws, Sb, tgid, tid, sg, lane);
}

// ============================================================================
// 4. Pure BF16-Activation BM=128 BN=64 BK=128 Padded Ws[64*136] 8-SG MLX8 GEMM
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_mlx8_nax_seg128(
    device const bfloat* A     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* Bi    [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* C             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;
    const int mc = (int)min(128u, p.M - m0);
    const uint tid = sg * 32u + lane;

    threadgroup bfloat Ws[64 * 136];

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + home.x;
    device const bfloat* ar2 = A + (uint64_t)r2 * p.K + home.x;
    device const bfloat* ar3 = A + (uint64_t)r3 * p.K + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint goff = ch >> 1;
    const uint r_glob = n0 + rw;
    const bool valid_r = (r_glob < p.N);
    const uint kw = p.K >> 2, kg = p.K >> 6;
    device const uint32_t* wbase = W + (uint64_t)r_glob * kw + goff * 16u + (ch & 1u) * 8u;
    device const bfloat*   sbase = S + (uint64_t)r_glob * kg + goff;
    device const bfloat*   bbase = Bi + (uint64_t)r_glob * kg + goff;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < kg; g += 2u) {
        uint4 w4_0 = uint4(0u), w4_1 = uint4(0u);
        float sc = 0.0f, bi = 0.0f;
        if (valid_r) {
            w4_0 = *(device const uint4*)(wbase + g * 16u);
            w4_1 = *(device const uint4*)(wbase + g * 16u + 4u);
            sc = (float)sbase[g];
            bi = (float)bbase[g];
        }
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        unpack_u8_16_to_bf4(w4_0, sc, bi, wdst + 0);
        unpack_u8_16_to_bf4(w4_1, sc, bi, wdst + 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r2_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r2_load_a_dev(pa, ar0 + kbase + koff, ar1 + kbase + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r2_load_a_dev(pa, ar2 + kbase + koff, ar3 + kbase + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const bool is_bf = (p.flags & 1u) != 0u;
        const bool add_r = (p.flags & 2u) != 0u;
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        auto store_row = [&](uint r_abs, float4 v0, float4 v1) {
            if (col0 + 3u < p.N) {
                uint64_t o0 = (uint64_t)r_abs * p.N + col0;
                if (add_r) v0 += float4(*(device const bfloat4*)(aux + o0));
                if (is_bf) *(device bfloat4*)((device bfloat*)C + o0) = bfloat4(v0);
                else       *(device float4*) ((device float*) C + o0) = v0;
            }
            if (col1 + 3u < p.N) {
                uint64_t o1 = (uint64_t)r_abs * p.N + col1;
                if (add_r) v1 += float4(*(device const bfloat4*)(aux + o1));
                if (is_bf) *(device bfloat4*)((device bfloat*)C + o1) = bfloat4(v1);
                else       *(device float4*) ((device float*) C + o1) = v1;
            }
        };
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                store_row(m0 + (uint)(tm + rr),
                          float4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]),
                          float4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]));
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    store_row(m0 + (uint)(tm + rr),
                              float4(c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]),
                              float4(c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]));
                }
            }
        }
    }
}

// ============================================================================
// 5. Direct-Gather BM=128 BN=64(32G+32U) BK=128 Padded Ws[64*136] 8-SG MLX8 MoE
//    TP=2 Local Inner Dim N_LOC = 1024 (32 N-tiles Up, 96 N-tiles Down)
// ============================================================================
kernel void moe_pf_sort_128(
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
            uint nt = (c + 127u) >> 7;
            t_cnt[e] = nt; t_off[e] = sum_t; sum_t += nt;
            atomic_store_explicit(&cnt[e], off[e], memory_order_relaxed);
        }
        ind_up[0] = sum_t * p.up_n_tiles; ind_up[1] = 1u; ind_up[2] = 1u;
        ind_dn[0] = sum_t * p.dn_n_tiles; ind_dn[1] = 1u; ind_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_nt = t_cnt[tid], my_m0 = off[tid];
    uint my_c  = (tid < 255u ? off[tid + 1u] : total) - my_m0;
    uint my_t0 = t_off[tid];
    for (uint ti = 0u; ti < my_nt; ++ti) {
        tile_exp[my_t0 + ti] = tid;
        tile_m0[my_t0 + ti]  = my_m0 + ti * 128u;
        tile_mc[my_t0 + ti]  = min(128u, my_c - ti * 128u);
    }

    for (uint i = tid; i < total; i += 256u) {
        uint e = indices[i];
        uint dst = atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
        sorted_tok[dst] = i / p.topk;
        inv_pos[i] = dst;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_up_seg128_mlx8(
    device const bfloat* x_norm     [[buffer(0)]], // [B, 6144]
    device const uint32_t* Wg       [[buffer(1)]], // [256, 1024, 1536]
    device const bfloat* Sg         [[buffer(2)]], // [256, 1024, 96]
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* sorted_tok [[buffer(7)]],
    device const uint32_t* tile_exp [[buffer(8)]],
    device const uint32_t* tile_m0  [[buffer(9)]],
    device const uint32_t* tile_mc  [[buffer(10)]],
    device bfloat* act_packed       [[buffer(11)]], // [B*8, 1024]
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    constexpr uint N_LOC = 1024u;
    const uint n_mtiles = num_tgs >> 5; // 32 N-tiles (1024 / 32)
    if (n_mtiles == 0u) return;
    const uint m_tile_raw = tgid >> 5;
    const uint m_tile = stripe_tile_id(m_tile_raw, n_mtiles);
    const uint n_tile = tgid & 31u;
    const uint e  = tile_exp[m_tile];
    const uint m0 = tile_m0[m_tile];
    const int  mc = (int)tile_mc[m_tile];
    const uint n0 = n_tile * 32u;

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, zero bank conflicts!

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    uint64_t a_off[2][2];
    #pragma clang loop unroll(full)
    for (short m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = min(tm + m * 16 + home.y + i * 8, mc - 1);
            a_off[m][i] = (uint64_t)sorted_tok[m0 + (uint)r] * 6144ull + (uint64_t)home.x;
        }
    }

    const uint rw = tid >> 2;          // 0..63
    const uint ch = tid & 3u;          // 0..3 (32 elems each)
    const uint goff = ch >> 1;         // 0 or 1
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u); // 0..31
    const uint64_t wrow = (uint64_t)e * N_LOC + n0 + n_loc;
    device const uint32_t* wbase = (is_up ? Wu : Wg) + wrow * 1536ull + goff * 16u + (ch & 1u) * 8u;
    device const bfloat*   sbase = (is_up ? Su : Sg) + wrow * 96ull + goff;
    device const bfloat*   bbase = (is_up ? Bu : Bg) + wrow * 96ull + goff;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < 96u; g += 2u) {
        const uint4 w4_0 = *(device const uint4*)(wbase + g * 16u);
        const uint4 w4_1 = *(device const uint4*)(wbase + g * 16u + 4u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        unpack_u8_16_to_bf4(w4_0, sc, bi, wdst + 0);
        unpack_u8_16_to_bf4(w4_1, sc, bi, wdst + 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = x_norm + (uint64_t)g * 64ull;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r2_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r2_load_a_dev(pa, xg + koff + a_off[0][0], xg + koff + a_off[0][1]);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r2_load_a_dev(pa, xg + koff + a_off[1][0], xg + koff + a_off[1][1]);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)sg_n * 16u + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r0 = home.y + i * 8;
            if (r0 < live) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    float gv = (float)(bfloat)c0_acc[i * 4 + j];
                    float uv = (float)(bfloat)c0_acc[8 + i * 4 + j];
                    o4[j] = (bfloat)(silu_f32(gv) * uv);
                }
                *(device bfloat4*)(act_packed + (uint64_t)(m0 + (uint)(tm + r0)) * N_LOC + col_base) = o4;
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int r1 = 16 + home.y + i * 8;
                if (r1 < live) {
                    bfloat4 o4;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        float gv = (float)(bfloat)c1_acc[i * 4 + j];
                        float uv = (float)(bfloat)c1_acc[8 + i * 4 + j];
                        o4[j] = (bfloat)(silu_f32(gv) * uv);
                    }
                    *(device bfloat4*)(act_packed + (uint64_t)(m0 + (uint)(tm + r1)) * N_LOC + col_base) = o4;
                }
            }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_dn_seg128_mlx8(
    device const bfloat* act_packed [[buffer(0)]], // [B*8, 1024]
    device const uint32_t* Wd       [[buffer(1)]], // [256, 6144, 256]
    device const bfloat* Sd         [[buffer(2)]], // [256, 6144, 16]
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* tile_exp [[buffer(4)]],
    device const uint32_t* tile_m0  [[buffer(5)]],
    device const uint32_t* tile_mc  [[buffer(6)]],
    device bfloat* y_packed         [[buffer(7)]], // [B*8, 6144]
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    constexpr uint N_LOC = 1024u;
    const uint n_mtiles = num_tgs / 96u; // 96 N-tiles (6144 / 64)
    if (n_mtiles == 0u) return;
    const uint m_tile_raw = tgid / 96u;
    const uint n_tile = tgid - m_tile_raw * 96u;
    const uint m_tile = stripe_tile_id(m_tile_raw, n_mtiles);
    const uint e  = tile_exp[m_tile];
    const uint m0 = tile_m0[m_tile];
    const int  mc = (int)tile_mc[m_tile];
    const uint h0 = n_tile * 64u;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* xr0 = act_packed + (uint64_t)(m0 + (uint)r0) * N_LOC + home.x;
    device const bfloat* xr1 = act_packed + (uint64_t)(m0 + (uint)r1) * N_LOC + home.x;
    device const bfloat* xr2 = act_packed + (uint64_t)(m0 + (uint)r2) * N_LOC + home.x;
    device const bfloat* xr3 = act_packed + (uint64_t)(m0 + (uint)r3) * N_LOC + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint goff = ch >> 1;
    const uint64_t wrow = (uint64_t)e * 6144ull + h0 + rw;
    device const uint32_t* wbase = Wd + wrow * 256ull + goff * 16u + (ch & 1u) * 8u;
    device const bfloat*   sbase = Sd + wrow * 16ull + goff;
    device const bfloat*   bbase = Bd + wrow * 16ull + goff;
    threadgroup bfloat4*   wdst  = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < 16u; g += 2u) {
        const uint4 w4_0 = *(device const uint4*)(wbase + g * 16u);
        const uint4 w4_1 = *(device const uint4*)(wbase + g * 16u + 4u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        unpack_u8_16_to_bf4(w4_0, sc, bi, wdst + 0);
        unpack_u8_16_to_bf4(w4_1, sc, bi, wdst + 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r2_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r2_load_a_dev(pa, xr0 + kbase + koff, xr1 + kbase + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r2_load_a_dev(pa, xr2 + kbase + koff, xr3 + kbase + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = h0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* yrow = y_packed + (uint64_t)(m0 + (uint)(tm + rr)) * 6144ull;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = y_packed + (uint64_t)(m0 + (uint)(tm + rr)) * 6144ull;
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 6. 8-Bit 256-Bin Byte-Radix DSA Top-2048 Selection (4 passes vs 8!)
//    + 4-Row Batched Indexer NAX Scoring (4x fewer idx_k_cache reads!)
// ============================================================================
kernel void mla_index_topk_r8(
    device const float* scores     [[buffer(0)]],
    device const uint32_t* pos_ids [[buffer(1)]],
    device int32_t* sel_idx        [[buffer(2)]],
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
    threadgroup atomic_uint hist[256];
    threadgroup uint s_prefix, s_mask, s_rem, s_done;
    if (tid == 0u) { s_prefix = 0u; s_mask = 0u; s_rem = p.topk; s_done = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (s_done != 0u) break;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pref = s_prefix;
        uint mask = s_mask;
        for (uint i = tid; i < vis; i += 256u) {
            uint key = float_to_order_key(sc[i]);
            if ((key & mask) == pref) {
                atomic_fetch_add_explicit(&hist[(key >> (uint)shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint first = 255u - 8u * lane;
            uint counts[8];
            uint sum = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                counts[j] = atomic_load_explicit(&hist[first - j], memory_order_relaxed);
                sum += counts[j];
            }
            uint prior = simd_prefix_exclusive_sum(sum);
            uint need = s_rem;
            if (prior < need && need <= prior + sum) {
                for (uint j = 0u; j < 8u; ++j) {
                    if (prior + counts[j] >= need) {
                        uint chosen = first - j;
                        s_prefix = pref | (chosen << (uint)shift);
                        s_mask = mask | (255u << (uint)shift);
                        s_rem = need - prior;
                        if (prior + counts[j] == need) s_done = 1u;
                        break;
                    }
                    prior += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint thresh = s_prefix;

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

kernel void mla_index_score_nax_4r(
    device bfloat* iq               [[buffer(0)]],
    device const bfloat* x_proj     [[buffer(1)]],
    device const bfloat* idx_k_cache[[buffer(2)]],
    device const uint32_t* pos_ids  [[buffer(3)]],
    device const uint32_t* slot_ids [[buffer(4)]],
    device float* scores            [[buffer(5)]],
    constant IdxScoreParams& p      [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    const uint b_loc0 = tgid.y * 4u;
    if (b_loc0 >= p.B) return;
    const uint n_rows = min(4u, p.B - b_loc0);
    const uint k0 = tgid.x * 64u;

    uint max_p = 0u;
    uint slot0 = slot_ids[p.row_off + b_loc0];
    bool same_slot = true;
    for (uint r = 0u; r < n_rows; ++r) {
        uint pos = pos_ids[p.row_off + b_loc0 + r];
        if (pos > max_p) max_p = pos;
        if (slot_ids[p.row_off + b_loc0 + r] != slot0) same_slot = false;
    }
    if (k0 > max_p) return;

    threadgroup bfloat smK[64 * 128];
    threadgroup float smW[32];
    threadgroup float smS[32 * 64];

    const uint k_cnt_max = min(64u, max_p + 1u - k0);
    if (same_slot) {
        device const ulong2* ksrc = (device const ulong2*)(idx_k_cache + (uint64_t)slot0 * p.idx_stride + (uint64_t)k0 * 128u);
        threadgroup ulong2* kdst = (threadgroup ulong2*)smK;
        uint n_u2 = k_cnt_max * 16u;
        for (uint i = tid; i < 64u * 16u; i += 128u) {
            kdst[i] = (i < n_u2) ? ksrc[i] : ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tSmK = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smK, extents<int32_t, 128, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (uint r = 0u; r < n_rows; ++r) {
        const uint b_loc = b_loc0 + r;
        const uint b = p.row_off + b_loc;
        const uint pos = pos_ids[b];
        if (k0 > pos) continue;
        const uint k_cnt = min(64u, pos + 1u - k0);
        const uint slot = slot_ids[b];

        if (!same_slot) {
            device const ulong2* ksrc = (device const ulong2*)(idx_k_cache + (uint64_t)slot * p.idx_stride + (uint64_t)k0 * 128u);
            threadgroup ulong2* kdst = (threadgroup ulong2*)smK;
            uint n_u2 = k_cnt * 16u;
            for (uint i = tid; i < 64u * 16u; i += 128u) {
                kdst[i] = (i < n_u2) ? ksrc[i] : ulong2(0ull);
            }
        }
        device const bfloat* wb = x_proj + (uint64_t)b * p.x_stride + p.iw_offset;
        if (tid < 32u) smW[tid] = (float)wb[tid] * p.wscale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* qb = iq + (uint64_t)b * 32u * 128u;
        auto tQ = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qb, extents<int32_t, 128, 32>());
        auto cS = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tSmK), float>();
        op.run(tQ, tSmK, cS);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                uint ki = (uint)idx[0];
                uint hi = (uint)idx[1];
                if (ki < 64u && hi < 32u) {
                    smS[ki * 32u + hi] = max(cS[i], 0.0f) * smW[hi];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ki_red = tid >> 1;
        uint h_half = (tid & 1u) * 16u;
        float acc = 0.0f;
        if (ki_red < k_cnt) {
            uint base = ki_red * 32u + h_half;
            #pragma clang loop unroll(full)
            for (uint h = 0u; h < 16u; ++h) acc += smS[base + h];
        }
        acc += simd_shuffle_xor(acc, ushort(1));
        if ((tid & 1u) == 0u && ki_red < k_cnt) {
            scores[(uint64_t)b_loc * p.score_stride + k0 + ki_red] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 7. Homogeneous BF16xBF16 Absorbed FlashMLA Prefill (32 Local Heads!)
//    Reversed row scheduling + homogeneous bfloatx bfloat NAX PV!
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_sdpa_mpp_pf_bf_32h(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* kv_cache [[buffer(1)]],
    device const int32_t* sel_idx [[buffer(2)]], device const uint32_t* pos_ids [[buffer(3)]],
    device const uint32_t* slot_ids [[buffer(4)]], device bfloat* o_lat [[buffer(5)]],
    constant MlaNaxPfParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr int GM_D = 576, GM_RANK = 512, GM_HEADS = 32, GM_BK = 128;
    const uint row = p.B - 1u - group.y;
    if (group.y >= p.B || group.x >= 1u) return;

    threadgroup int key_at[2][128];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup bfloat p_hi[2][8][256];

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
    const int head0 = hg * 16;
    const short2 home = r2_frag_home(lane);
    const short fm = home.y, fn = home.x;
    const bool row_writer = (lane & 9u) == 0u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = pv_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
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
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_keys) {
            device const bfloat* kr[2][2];
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const int k = key_at[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    kr[tn][i] = keys + (int64_t)max(k, 0) * GM_D + fn;
                }
            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < GM_D; kk += 16) {
                const bfloat4 qv0 = *(device const bfloat4*)(qr0 + kk);
                const bfloat4 qv1 = *(device const bfloat4*)(qr1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = qv0[j]; qa[4 + j] = qv1[j]; }
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn)
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 2; ++i) {
                        const bfloat4 kv4 = *(device const bfloat4*)(kr[tn][i] + kk);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kv4[j];
                    }
                qk_op.run(qa, kb, sc);
            }
        }

        bool ok[2][4];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j)
                ok[tn][j] = key_at[buf][j4 * 32 + tn * 16 + fn + j] >= 0 && (j4 * 32 + tn * 16 + fn + j) < tile_keys;

        float pmx[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                #pragma clang loop unroll(full)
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

        float factor[2], mnew[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            const float candidate = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], candidate);
            factor[i] = (m_run[i] == -FLT_MAX) ? 0.0f : fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            vec<bfloat, 8> h;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i)
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i]) : 0.0f;
                    h[i * 4 + j] = (bfloat)e;
                    rs[i] += e;
                }
            const int step = j4 * 2 + tn;
            *reinterpret_cast<threadgroup vec<bfloat, 8>*>(&p_hi[hg][step][lane * 8]) = h;
        }
        #pragma clang loop unroll(full)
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
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float sum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + sum;
        }

        const int steps = (tile_keys + 15) / 16;
        for (short step = 0; step < steps; ++step) {
            const vec<bfloat, 8> h = *reinterpret_cast<const threadgroup vec<bfloat, 8>*>(&p_hi[hg][step][lane * 8]);
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) pa[e] = h[e];
            const int64_t k0 = (int64_t)max(key_at[buf][step * 16 + fm], 0);
            const int64_t k1 = (int64_t)max(key_at[buf][step * 16 + fm + 8], 0);
            device const bfloat* v0 = keys + k0 * GM_D + j4 * 128 + fn;
            device const bfloat* v1 = keys + k1 * GM_D + j4 * 128 + fn;

            #pragma clang loop unroll(full)
            for (short np = 0; np < 4; ++np) {
                const int at0 = np * 32;
                const bfloat4 a0 = *(device const bfloat4*)(v0 + at0);
                const bfloat4 b0 = *(device const bfloat4*)(v1 + at0);
                const bfloat4 a1 = *(device const bfloat4*)(v0 + at0 + 16);
                const bfloat4 b1 = *(device const bfloat4*)(v1 + at0 + 16);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    pb[0 + j]  = a0[j]; pb[4 + j]  = b0[j];
                    pb[8 + j]  = a1[j]; pb[12 + j] = b1[j];
                }
                if (np == 0)      pv_op.run(pa, pb, o0);
                else if (np == 1) pv_op.run(pa, pb, o1);
                else if (np == 2) pv_op.run(pa, pb, o2);
                else              pv_op.run(pa, pb, o3);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        device bfloat* o = o_lat + ((uint64_t)row * GM_HEADS + (uint64_t)(head0 + fm + i * 8)) * GM_RANK + j4 * 128 + fn;
        const float inv_l = l_run[i] > 0.0f ? (1.0f / l_run[i]) : 0.0f;
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                o[tn * 16 + j]      = (bfloat)(o0[e] * inv_l);
                o[32 + tn * 16 + j] = (bfloat)(o1[e] * inv_l);
                o[64 + tn * 16 + j] = (bfloat)(o2[e] * inv_l);
                o[96 + tn * 16 + j] = (bfloat)(o3[e] * inv_l);
            }
    }
}

// ============================================================================
// 8. Non-Absorbed Masked FlashMLA (D_qk=256, D_v=256, 32 Local Heads!)
//    Used for L_kv <= 4608 (covers 100% of 4K prefill & Chunk 0 of 16K!)
//    100% lossless (exact causal + exact sel_idx sparse bitmask).
// ============================================================================
struct MlaNonAbsParams {
    uint32_t B;
    uint32_t L_kv;
    uint32_t kv_stride;
    uint32_t slot;
    uint32_t topk;
    uint32_t mask_words; // ceil(L_kv / 32) <= 144
    uint32_t use_mask;
    float scale;
};

kernel void mla_q_rope_inplace_32h(
    device bfloat* Q               [[buffer(0)]], // [B, 32, 256]
    device const float* inv_freq   [[buffer(1)]],
    device const uint32_t* pos_ids [[buffer(2)]],
    constant MlaNonAbsParams& p    [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint b = tgid.y * 8u + sg;
    if (h >= 32u || b >= p.B) return;
    device bfloat* qpe = Q + ((uint64_t)b * 32u + h) * 256u + 192u;
    const float x0 = (float)qpe[lane * 2u + 0u];
    const float x1 = (float)qpe[lane * 2u + 1u];
    const float ang = (float)pos_ids[b] * inv_freq[lane];
    const float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
    qpe[lane * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
    qpe[lane * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
}

// Project c_kv[0..L_kv-1, 0..511] @ embed_q[h, 0..511, 0..191] -> K_full[32, L_kv, 256] (MLX8!)
// Grid = (3, ceil(L_kv/128), 32), TG = (256)
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_kv_proj_k_seg128_mlx8(
    device const bfloat* kv_cache [[buffer(0)]],
    device const uint32_t* W      [[buffer(1)]], // [32, 512, 48] (N=512, K=192/4)
    device const bfloat* S        [[buffer(2)]], // [32, 512, 3]
    device const bfloat* B_bias   [[buffer(3)]], // [32, 512, 3]
    device bfloat* K_full         [[buffer(4)]], // [32, L_kv, 256] head-major!
    constant MlaNonAbsParams& p   [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint j_tile = tgid.x;
    const uint m0 = tgid.y * 128u;
    const uint h  = tgid.z;
    if (m0 >= p.L_kv || h >= 32u || j_tile >= 3u) return;
    const int mc = (int)min(128u, p.L_kv - m0);
    const uint j0 = j_tile * 64u;
    const uint tid = sg * 32u + lane;
    device const bfloat* kv_base = kv_cache + (uint64_t)p.slot * p.kv_stride;
    device bfloat* k_head = K_full + (uint64_t)h * p.L_kv * 256ull;

    if (j_tile == 0u) {
        const uint c4 = (tid & 15u) * 4u;
        for (uint r = (tid >> 4); r < (uint)mc; r += 16u) {
            *(device bfloat4*)(k_head + (uint64_t)(m0 + r) * 256ull + 192u + c4) =
                *(device const bfloat4*)(kv_base + (uint64_t)(m0 + r) * 576ull + 512u + c4);
        }
    }

    threadgroup bfloat Ws[128 * 72];

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* kr0 = kv_base + (uint64_t)r0 * 576ull + home.x;
    device const bfloat* kr1 = kv_base + (uint64_t)r1 * 576ull + home.x;
    device const bfloat* kr2 = kv_base + (uint64_t)r2 * 576ull + home.x;
    device const bfloat* kr3 = kv_base + (uint64_t)r3 * 576ull + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    threadgroup bfloat4* wdst0 = (threadgroup bfloat4*)(Ws + rw * 72u + ch * 16u);
    threadgroup bfloat4* wdst1 = (threadgroup bfloat4*)(Ws + (rw + 64u) * 72u + ch * 16u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint d0 = 0u; d0 < 512u; d0 += 128u) {
        const uint64_t dg0 = (uint64_t)h * 512ull + d0 + rw;
        const uint64_t dg1 = dg0 + 64ull;
        const uint4 w4_0 = *(device const uint4*)(W + dg0 * 48ull + j_tile * 16u + ch * 4u);
        const float sc0 = (float)S[dg0 * 3ull + j_tile], bi0 = (float)B_bias[dg0 * 3ull + j_tile];
        const uint4 w4_1 = *(device const uint4*)(W + dg1 * 48ull + j_tile * 16u + ch * 4u);
        const float sc1 = (float)S[dg1 * 3ull + j_tile], bi1 = (float)B_bias[dg1 * 3ull + j_tile];
        if (d0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        unpack_u8_16_to_bf4(w4_0, sc0, bi0, wdst0);
        unpack_u8_16_to_bf4(w4_1, sc1, bi1, wdst1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    const threadgroup bfloat* b0 = Ws + (koff + home.y) * 72 + (tn + home.x);
                    const threadgroup bfloat* b1 = b0 + 8 * 72;
                    const bfloat4 v0 = *(const threadgroup bfloat4*)(b0);
                    const bfloat4 v1 = *(const threadgroup bfloat4*)(b1);
                    const bfloat4 v2 = *(const threadgroup bfloat4*)(b0 + 16);
                    const bfloat4 v3 = *(const threadgroup bfloat4*)(b1 + 16);
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        pb[0 + j] = v0[j]; pb[4 + j] = v1[j];
                        pb[8 + j] = v2[j]; pb[12 + j] = v3[j];
                    }
                    r2_load_a_dev(pa, kr0 + d0 + koff, kr1 + d0 + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r2_load_a_dev(pa, kr2 + d0 + koff, kr3 + d0 + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = j0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* dst = k_head + (uint64_t)(m0 + (uint)(tm + rr)) * 256ull;
                *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* dst = k_head + (uint64_t)(m0 + (uint)(tm + rr)) * 256ull;
                    *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// Project c_kv[0..L_kv-1, 0..511] @ unembed_out[h, 0..255, 0..511]^T -> V_full[32, L_kv, 256] (MLX8!)
// Grid = (4, ceil(L_kv/128), 32), TG = (256)
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_kv_proj_v_seg128_mlx8(
    device const bfloat* kv_cache [[buffer(0)]],
    device const uint32_t* W      [[buffer(1)]], // [32, 256, 128]
    device const bfloat* S        [[buffer(2)]], // [32, 256, 8]
    device const bfloat* B_bias   [[buffer(3)]], // [32, 256, 8]
    device bfloat* V_full         [[buffer(4)]], // [32, L_kv, 256] head-major!
    constant MlaNonAbsParams& p   [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint n_tile = tgid.x;
    const uint m0 = tgid.y * 128u;
    const uint h  = tgid.z;
    if (m0 >= p.L_kv || h >= 32u) return;
    const int mc = (int)min(128u, p.L_kv - m0);
    const uint n0 = n_tile * 64u;
    const uint tid = sg * 32u + lane;
    device const bfloat* kv_base = kv_cache + (uint64_t)p.slot * p.kv_stride;
    device bfloat* v_head = V_full + (uint64_t)h * p.L_kv * 256ull;

    threadgroup bfloat Ws[64 * 136];

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* vr0 = kv_base + (uint64_t)r0 * 576ull + home.x;
    device const bfloat* vr1 = kv_base + (uint64_t)r1 * 576ull + home.x;
    device const bfloat* vr2 = kv_base + (uint64_t)r2 * 576ull + home.x;
    device const bfloat* vr3 = kv_base + (uint64_t)r3 * 576ull + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint goff = ch >> 1;
    const uint r_glob_w = n0 + rw;
    device const uint32_t* wh = W + ((uint64_t)h * 256u + r_glob_w) * 128u + goff * 16u + (ch & 1u) * 8u;
    device const bfloat*   sh = S + ((uint64_t)h * 256u + r_glob_w) * 8u + goff;
    device const bfloat*   bh = B_bias + ((uint64_t)h * 256u + r_glob_w) * 8u + goff;
    threadgroup bfloat4*   wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < 8u; g += 2u) {
        const uint4 w4_0 = *(device const uint4*)(wh + g * 16u);
        const uint4 w4_1 = *(device const uint4*)(wh + g * 16u + 4u);
        const float sc = (float)sh[g], bi = (float)bh[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        unpack_u8_16_to_bf4(w4_0, sc, bi, wdst + 0);
        unpack_u8_16_to_bf4(w4_1, sc, bi, wdst + 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r2_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r2_load_a_dev(pa, vr0 + kbase + koff, vr1 + kbase + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r2_load_a_dev(pa, vr2 + kbase + koff, vr3 + kbase + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* dst = v_head + (uint64_t)(m0 + (uint)(tm + rr)) * 256ull;
                *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* dst = v_head + (uint64_t)(m0 + (uint)(tm + rr)) * 256ull;
                    *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

kernel void mla_build_sparse_mask(
    device const int32_t* sel_idx  [[buffer(0)]],
    device const uint32_t* pos_ids [[buffer(1)]],
    device uint32_t* mask_out      [[buffer(2)]],
    constant MlaNonAbsParams& p    [[buffer(3)]],
    uint b                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    if (b >= p.B) return;
    threadgroup atomic_uint m[160];
    if (tid < p.mask_words) atomic_store_explicit(&m[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pos = pos_ids[b];
    const uint vis = pos + 1u;
    if (vis <= p.topk) {
        if (tid < p.mask_words) {
            uint k0 = tid * 32u;
            uint bits = 0u;
            if (k0 + 32u <= vis) bits = 0xFFFFFFFFu;
            else if (k0 < vis)   bits = (1u << (vis - k0)) - 1u;
            mask_out[(uint64_t)b * p.mask_words + tid] = bits;
        }
        return;
    }

    device const int32_t* row = sel_idx + (uint64_t)b * p.topk;
    for (uint i = tid; i < p.topk; i += 256u) {
        int32_t k = row[i];
        if (k >= 0 && (uint)k <= pos && (uint)k < p.L_kv) {
            atomic_fetch_or_explicit(&m[(uint)k >> 5], 1u << ((uint)k & 31u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.mask_words) {
        mask_out[(uint64_t)b * p.mask_words + tid] = atomic_load_explicit(&m[tid], memory_order_relaxed);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void mla_sdpa_dense_nax_256_32h(
    device const bfloat* Q_full    [[buffer(0)]], // [B, 32, 256]
    device const bfloat* K_full    [[buffer(1)]], // [32, L_kv, 256] head-major!
    device const bfloat* V_full    [[buffer(2)]], // [32, L_kv, 256] head-major!
    device const uint32_t* pos_ids [[buffer(3)]],
    device const uint32_t* mask_in [[buffer(4)]],
    device bfloat* O_full          [[buffer(5)]], // [B, 32, 256]
    constant MlaNonAbsParams& p    [[buffer(6)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint h = group.x;
    const uint n_qblks = (p.B + 63u) >> 6;
    if (h >= 32u || group.y >= n_qblks) return;
    const uint q_blk = n_qblks - 1u - group.y;
    const uint q0 = q_blk * 64u;
    const int qc = (int)min(64u, p.B - q0);

    threadgroup float red_max[4][2][16];
    threadgroup float red_sum[4][2][16];
    threadgroup bfloat p_hi[4][4][256];

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int qm = sg_m * 16;
    const int live = clamp(qc - qm, 0, 16);
    const short2 home = r2_frag_home(lane);
    const short fm = home.y, fn = home.x;
    const bool row_writer = (lane & 9u) == 0u;
    const float scale_log2 = p.scale * 1.44269504088896341f;

    const uint qr_idx0 = q0 + (uint)min(qm + fm, qc - 1);
    const uint qr_idx1 = q0 + (uint)min(qm + fm + 8, qc - 1);
    const uint qpos0 = pos_ids[qr_idx0];
    const uint qpos1 = pos_ids[qr_idx1];
    const uint max_qpos_blk = pos_ids[q0 + (uint)(qc - 1)];
    const uint max_k_tiles = (min(max_qpos_blk + 1u, p.L_kv) + 63u) >> 6;

    device const bfloat* qr0 = Q_full + ((uint64_t)qr_idx0 * 32u + h) * 256u + fn;
    device const bfloat* qr1 = Q_full + ((uint64_t)qr_idx1 * 32u + h) * 256u + fn;
    device const bfloat* k_head = K_full + (uint64_t)h * p.L_kv * 256ull;
    device const bfloat* v_head = V_full + (uint64_t)h * p.L_kv * 256ull;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = pv_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto o0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};

    const uint min_qpos_blk = pos_ids[q0];
    const bool use_mask = (p.use_mask != 0u) && (max_qpos_blk >= p.topk);
    device const uint32_t* mrow0 = use_mask ? (mask_in + (uint64_t)qr_idx0 * p.mask_words) : nullptr;
    device const uint32_t* mrow1 = use_mask ? (mask_in + (uint64_t)qr_idx1 * p.mask_words) : nullptr;

    for (uint kt = 0u; kt < max_k_tiles; ++kt) {
        const uint k0 = kt * 64u;
        const uint k_cnt = min(64u, p.L_kv - k0);
        const uint k_sg0 = k0 + (uint)sg_n * 32u;

        uint32_t mb0 = 0xFFFFFFFFu, mb1 = 0xFFFFFFFFu;
        bool sg_any = (live > 0) && (k_sg0 < p.L_kv);
        if (sg_any && use_mask) {
            const uint mw = (k_sg0 >> 5);
            mb0 = (mw < p.mask_words) ? mrow0[mw] : 0u;
            mb1 = (mw < p.mask_words) ? mrow1[mw] : 0u;
            uint32_t any_w = simd_or(mb0 | mb1);
            sg_any = (any_w != 0u);
        } else if (sg_any) {
            uint32_t max_qp = simd_max(max(qpos0, qpos1));
            sg_any = (k_sg0 <= max_qp);
        }

        auto sc = qk_op.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>())>,
            metal::remove_addrspace_t<decltype(qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>())>,
            float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (sg_any) {
            auto qa = qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto kb = qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            const uint k_lim = p.L_kv - 1u;
            device const bfloat* kr00 = k_head + (uint64_t)min(k_sg0 + 0u + (uint)fm, k_lim) * 256ull + fn;
            device const bfloat* kr01 = k_head + (uint64_t)min(k_sg0 + 0u + (uint)(fm + 8), k_lim) * 256ull + fn;
            device const bfloat* kr10 = k_head + (uint64_t)min(k_sg0 + 16u + (uint)fm, k_lim) * 256ull + fn;
            device const bfloat* kr11 = k_head + (uint64_t)min(k_sg0 + 16u + (uint)(fm + 8), k_lim) * 256ull + fn;

            #pragma clang loop unroll_count(4)
            for (short kk = 0; kk < 256; kk += 16) {
                const bfloat4 qv0 = *(device const bfloat4*)(qr0 + kk);
                const bfloat4 qv1 = *(device const bfloat4*)(qr1 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { qa[j] = qv0[j]; qa[4 + j] = qv1[j]; }
                const bfloat4 kv00 = *(device const bfloat4*)(kr00 + kk);
                const bfloat4 kv01 = *(device const bfloat4*)(kr01 + kk);
                const bfloat4 kv10 = *(device const bfloat4*)(kr10 + kk);
                const bfloat4 kv11 = *(device const bfloat4*)(kr11 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    kb[0 + j] = kv00[j]; kb[4 + j] = kv01[j];
                    kb[8 + j] = kv10[j]; kb[12 + j] = kv11[j];
                }
                qk_op.run(qa, kb, sc);
            }
        }

        const bool interior_dense = !use_mask && sg_any && (k_sg0 + 31u <= min_qpos_blk) && (k_sg0 + 31u < p.L_kv);
        bool ok0[2][4], ok1[2][4];
        if (interior_dense) {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { ok0[tn][j] = true; ok1[tn][j] = true; }
        } else {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const uint kbit = (uint)tn * 16u + (uint)fn + (uint)j;
                    const uint kabs = k_sg0 + kbit;
                    const bool in_b = sg_any && (kabs < p.L_kv);
                    ok0[tn][j] = in_b && (kabs <= qpos0) && (!use_mask || ((mb0 >> kbit) & 1u) != 0u);
                    ok1[tn][j] = in_b && (kabs <= qpos1) && (!use_mask || ((mb1 >> kbit) & 1u) != 0u);
                }
            }
        }

        float pmx[2] = {-FLT_MAX, -FLT_MAX};
        if (sg_any) {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    if (ok0[tn][j]) pmx[0] = max(pmx[0], float(sc[tn * 8 + 0 + j]));
                    if (ok1[tn][j]) pmx[1] = max(pmx[1], float(sc[tn * 8 + 4 + j]));
                }
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                pmx[i] = max(pmx[i], simd_shuffle_xor(pmx[i], ushort(1)));
                pmx[i] = max(pmx[i], simd_shuffle_xor(pmx[i], ushort(8)));
            }
        }
        if (row_writer) {
            red_max[sg_m][sg_n][fm]     = pmx[0];
            red_max[sg_m][sg_n][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float factor[2], mnew[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(red_max[sg_m][0][r], red_max[sg_m][1][r]);
            const float cand = (m == -FLT_MAX) ? -FLT_MAX : (m * scale_log2);
            mnew[i] = max(m_run[i], cand);
            factor[i] = (m_run[i] == -FLT_MAX) ? 0.0f : fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }

        float rs[2] = {0.0f, 0.0f};
        if (sg_any) {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                vec<bfloat, 8> h8;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float e0 = ok0[tn][j] ? fast::exp2(float(sc[tn * 8 + 0 + j]) * scale_log2 - mnew[0]) : 0.0f;
                    const float e1 = ok1[tn][j] ? fast::exp2(float(sc[tn * 8 + 4 + j]) * scale_log2 - mnew[1]) : 0.0f;
                    h8[0 + j] = (bfloat)e0;
                    h8[4 + j] = (bfloat)e1;
                    rs[0] += e0;
                    rs[1] += e1;
                }
                const int step = sg_n * 2 + tn;
                *reinterpret_cast<threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][step][lane * 8]) = h8;
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                rs[i] += simd_shuffle_xor(rs[i], ushort(1));
                rs[i] += simd_shuffle_xor(rs[i], ushort(8));
            }
        } else {
            const vec<bfloat, 8> z8 = vec<bfloat, 8>((bfloat)0.0f);
            *reinterpret_cast<threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][sg_n * 2 + 0][lane * 8]) = z8;
            *reinterpret_cast<threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][sg_n * 2 + 1][lane * 8]) = z8;
        }
        if (row_writer) {
            red_sum[sg_m][sg_n][fm]     = rs[0];
            red_sum[sg_m][sg_n][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (live > 0) {
            const float sum0 = red_sum[sg_m][0][fm] + red_sum[sg_m][1][fm];
            const float sum1 = red_sum[sg_m][0][fm + 8] + red_sum[sg_m][1][fm + 8];
            const bool tile_has_prob = simd_any((sum0 + sum1) > 0.0f);
            if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 16; ++e) {
                    const float f = factor[(e >> 2) & 1];
                    o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
                }
            }
            l_run[0] = l_run[0] * factor[0] + sum0;
            l_run[1] = l_run[1] * factor[1] + sum1;

            if (tile_has_prob) {
                const int steps = (int)((k_cnt + 15u) >> 4);
                const uint k_lim = p.L_kv - 1u;
                for (short step = 0; step < steps; ++step) {
                    const vec<bfloat, 8> h8 = *reinterpret_cast<const threadgroup vec<bfloat, 8>*>(&p_hi[sg_m][step][lane * 8]);
                    #pragma clang loop unroll(full)
                    for (short e = 0; e < 8; ++e) pa[e] = h8[e];
                    const uint kv0 = min(k0 + (uint)step * 16u + (uint)fm, k_lim);
                    const uint kv1 = min(k0 + (uint)step * 16u + (uint)(fm + 8), k_lim);
                    device const bfloat* v0 = v_head + (uint64_t)kv0 * 256ull + (uint)sg_n * 128u + fn;
                    device const bfloat* v1 = v_head + (uint64_t)kv1 * 256ull + (uint)sg_n * 128u + fn;

                    #pragma clang loop unroll(full)
                    for (short np = 0; np < 4; ++np) {
                        const int at0 = np * 32;
                        const bfloat4 a0 = *(device const bfloat4*)(v0 + at0);
                        const bfloat4 b0 = *(device const bfloat4*)(v1 + at0);
                        const bfloat4 a1 = *(device const bfloat4*)(v0 + at0 + 16);
                        const bfloat4 b1 = *(device const bfloat4*)(v1 + at0 + 16);
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            pb[0 + j]  = a0[j]; pb[4 + j]  = b0[j];
                            pb[8 + j]  = a1[j]; pb[12 + j] = b1[j];
                        }
                        if (np == 0)      pv_op.run(pa, pb, o0);
                        else if (np == 1) pv_op.run(pa, pb, o1);
                        else if (np == 2) pv_op.run(pa, pb, o2);
                        else              pv_op.run(pa, pb, o3);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col_base = (uint)sg_n * 128u + (uint)fn;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = fm + i * 8;
            if (rr < live) {
                device bfloat* o = O_full + ((uint64_t)(q0 + (uint)(qm + rr)) * 32u + h) * 256u + col_base;
                const float inv_l = l_run[i] > 0.0f ? (1.0f / l_run[i]) : 0.0f;
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    const short b = tn * 8 + i * 4;
                    *(device bfloat4*)(o + 0  + tn * 16) = bfloat4((bfloat)(o0[b+0]*inv_l), (bfloat)(o0[b+1]*inv_l), (bfloat)(o0[b+2]*inv_l), (bfloat)(o0[b+3]*inv_l));
                    *(device bfloat4*)(o + 32 + tn * 16) = bfloat4((bfloat)(o1[b+0]*inv_l), (bfloat)(o1[b+1]*inv_l), (bfloat)(o1[b+2]*inv_l), (bfloat)(o1[b+3]*inv_l));
                    *(device bfloat4*)(o + 64 + tn * 16) = bfloat4((bfloat)(o2[b+0]*inv_l), (bfloat)(o2[b+1]*inv_l), (bfloat)(o2[b+2]*inv_l), (bfloat)(o2[b+3]*inv_l));
                    *(device bfloat4*)(o + 96 + tn * 16) = bfloat4((bfloat)(o3[b+0]*inv_l), (bfloat)(o3[b+1]*inv_l), (bfloat)(o3[b+2]*inv_l), (bfloat)(o3[b+3]*inv_l));
                }
            }
        }
    }
}

// ============================================================================
// 11. Zero-Copy GPU-Fused 2-Partial Residual Add + RMSNorm (for Ping-Pong Prefill RDMA!)
//     Matches CPU rdma_allreduce_sum_bf16 + GPU add_rms_norm_bf16 bit-for-bit!
//     Grid = (B, 1, 1), TG = (256)
// ============================================================================
kernel void add2_rms_norm_bf16(
    device bfloat* h           [[buffer(0)]], // [B, D] in-place residual
    device const bfloat* a     [[buffer(1)]], // [B, D] local partial (rdma_send_gpu[prev])
    device const bfloat* b     [[buffer(2)]], // [B, D] remote partial (rdma_recv_gpu[prev])
    device const bfloat* w     [[buffer(3)]], // [D] norm weight
    device bfloat* y           [[buffer(4)]], // [B, D] normed output
    constant RmsNormParams& p  [[buffer(5)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    const uint64_t off = (uint64_t)tgid * p.D;
    device bfloat* hr = h + off;
    device const bfloat* ar = a + off;
    device const bfloat* br = b + off;
    device bfloat* yr = y + off;

    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        bfloat4 av = *(device const bfloat4*)(ar + i);
        bfloat4 bv = *(device const bfloat4*)(br + i);
        bfloat4 hv = *(device const bfloat4*)(hr + i);
        bfloat4 dv = bfloat4((bfloat)((float)av.x + (float)bv.x),
                             (bfloat)((float)av.y + (float)bv.y),
                             (bfloat)((float)av.z + (float)bv.z),
                             (bfloat)((float)av.w + (float)bv.w));
        bfloat4 nv = bfloat4((bfloat)((float)hv.x + (float)dv.x),
                             (bfloat)((float)hv.y + (float)dv.y),
                             (bfloat)((float)hv.z + (float)dv.z),
                             (bfloat)((float)hv.w + (float)dv.w));
        *(device bfloat4*)(hr + i) = nv;
        float4 nf = float4(nv);
        ss += dot(nf, nf);
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? sm[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) sm[0] = rsqrt(tot / (float)p.D + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm[0];
    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        float4 hf = float4(*(device const bfloat4*)(hr + i));
        float4 wf = float4(*(device const bfloat4*)(w + i));
        *(device bfloat4*)(yr + i) = bfloat4((hf * inv) * wf);
    }
}

// ============================================================================
// 12. High-Throughput 8-SG BM=128 Zero-smQ MLA embed_q + q_pe RoPE (32H TP=2 MLX8)
//     Grid = (8, ceil(B/128), 32), TG = (256)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_absorb_q_rope_seg128_mlx8(
    device const bfloat* Q         [[buffer(0)]], // [B, 32, 256]
    device const uint32_t* W       [[buffer(1)]], // [32, 512, 48] (192 / 4)
    device const bfloat* S         [[buffer(2)]], // [32, 512, 3]
    device const bfloat* B_bias    [[buffer(3)]], // [32, 512, 3]
    device const float* inv_freq   [[buffer(4)]], // [32]
    device const uint32_t* pos_ids [[buffer(5)]], // [B]
    device bfloat* q_lat           [[buffer(6)]], // [B, 32, 576]
    constant MlaHeadProjParams& p  [[buffer(7)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr uint NH = 32u;
    const uint n_tile = tgid.x; // 0..7 -> n0 = n_tile * 64
    const uint m0 = tgid.y * 128u;
    const uint h  = tgid.z;
    if (m0 >= p.B || h >= NH) return;
    const int mc = (int)min(128u, p.B - m0);
    const uint n0 = n_tile * 64u;
    const uint tid = sg * 32u + lane;

    if (n_tile == 0u) {
        const uint pair = lane;
        for (uint r = sg; r < (uint)mc; r += 8u) {
            device const bfloat* qpe = Q + ((uint64_t)(m0 + r) * NH + h) * 256u + 192u;
            float x0 = (float)qpe[pair * 2u + 0u];
            float x1 = (float)qpe[pair * 2u + 1u];
            float ang = (float)pos_ids[m0 + r] * inv_freq[pair];
            float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
            device bfloat* dst_pe = q_lat + ((uint64_t)(m0 + r) * NH + h) * 576u + 512u;
            dst_pe[pair * 2u + 0u] = (bfloat)(x0 * cs - x1 * sn);
            dst_pe[pair * 2u + 1u] = (bfloat)(x0 * sn + x1 * cs);
        }
    }

    threadgroup bfloat Ws[64 * 72]; // 9.0 KiB, padded stride 72 = zero bank conflicts

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* qr0 = Q + ((uint64_t)r0 * NH + h) * 256u + home.x;
    device const bfloat* qr1 = Q + ((uint64_t)r1 * NH + h) * 256u + home.x;
    device const bfloat* qr2 = Q + ((uint64_t)r2 * NH + h) * 256u + home.x;
    device const bfloat* qr3 = Q + ((uint64_t)r3 * NH + h) * 256u + home.x;

    const uint rw = tid >> 2;          // 0..63
    const uint ch = tid & 3u;          // 0..3 -> 16 elements each = 64 total!
    const uint r_glob_w = n0 + rw;
    device const uint32_t* wh = W + ((uint64_t)h * 512u + r_glob_w) * 48u + ch * 4u;
    device const bfloat*   sh = S + ((uint64_t)h * 512u + r_glob_w) * 3u;
    device const bfloat*   bh = B_bias + ((uint64_t)h * 512u + r_glob_w) * 3u;
    threadgroup bfloat4*   wdst = (threadgroup bfloat4*)(Ws + rw * 72u + ch * 16u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint g = 0u; g < 3u; ++g) {
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 w4 = *(device const uint4*)(wh + g * 16u);
        unpack_u8_16_to_bf4(w4, (float)sh[g], (float)bh[g], wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(full)
            for (int koff = 0; koff < 64; koff += 16) {
                r2_load_b_tg(pb, Ws, 72, tn, koff, home);
                r2_load_a_dev(pa, qr0 + kbase + koff, qr1 + kbase + koff);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    r2_load_a_dev(pa, qr2 + kbase + koff, qr3 + kbase + koff);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* dst = q_lat + ((uint64_t)(m0 + (uint)(tm + rr)) * NH + h) * 576u;
                *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* dst = q_lat + ((uint64_t)(m0 + (uint)(tm + rr)) * NH + h) * 576u;
                    *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 13. High-Throughput 8-SG BM=128 Zero-smO MLA unembed_out (BK=128, Ws[64*136], 32H TP=2 MLX8)
//     Grid = (4, ceil(B/128), 32), TG = (256)
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_unembed_out_seg128_mlx8(
    device const bfloat* o_lat     [[buffer(0)]], // [B, 32, 512]
    device const uint32_t* W       [[buffer(1)]], // [32, 256, 128] (512 / 4)
    device const bfloat* S         [[buffer(2)]], // [32, 256, 8]
    device const bfloat* B_bias    [[buffer(3)]], // [32, 256, 8]
    device bfloat* out             [[buffer(4)]], // [B, 32, 256]
    constant MlaHeadProjParams& p  [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr uint NH = 32u;
    const uint n_tile = tgid.x; // 0..3 -> n0 = n_tile * 64
    const uint m0 = tgid.y * 128u;
    const uint h  = tgid.z;
    if (m0 >= p.B || h >= NH) return;
    const int mc = (int)min(128u, p.B - m0);
    const uint n0 = n_tile * 64u;
    const uint tid = sg * 32u + lane;

    threadgroup bfloat Ws[64 * 136];

    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm = 32 * sg_m;
    const int tn = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    const uint r2 = m0 + (uint)min(tm + 16 + home.y, mc - 1);
    const uint r3 = m0 + (uint)min(tm + 16 + home.y + 8, mc - 1);
    device const bfloat* or0 = o_lat + ((uint64_t)r0 * NH + h) * 512u + home.x;
    device const bfloat* or1 = o_lat + ((uint64_t)r1 * NH + h) * 512u + home.x;
    device const bfloat* or2 = o_lat + ((uint64_t)r2 * NH + h) * 512u + home.x;
    device const bfloat* or3 = o_lat + ((uint64_t)r3 * NH + h) * 512u + home.x;

    const uint rw = tid >> 2;          // 0..63
    const uint ch = tid & 3u;          // 0..3 -> 32 elements each = 128 total!
    const uint goff = ch >> 1;         // 0 or 1 (two 64-elem groups per 128-elem BK!)
    const uint r_glob_w = n0 + rw;
    device const uint32_t* wh = W + ((uint64_t)h * 256u + r_glob_w) * 128u + goff * 16u + (ch & 1u) * 8u;
    device const bfloat*   sh = S + ((uint64_t)h * 256u + r_glob_w) * 8u + goff;
    device const bfloat*   bh = B_bias + ((uint64_t)h * 256u + r_glob_w) * 8u + goff;
    threadgroup bfloat4*   wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    for (uint kb = 0u; kb < 4u; ++kb) {
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sc = (float)sh[kb * 2u], bi = (float)bh[kb * 2u];
        device const uint4* wp = (device const uint4*)(wh + kb * 32u);
        unpack_u8_16_to_bf4(wp[0], sc, bi, wdst + 0u);
        unpack_u8_16_to_bf4(wp[1], sc, bi, wdst + 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            const uint kbase = kb * 128u;
            #pragma clang loop unroll(full)
            for (int koff = 0; koff < 128; koff += 16) {
                r2_load_b_tg(pb, Ws, 136, tn, koff, home);
                r2_load_a_dev(pa, or0 + kbase + koff, or1 + kbase + koff);
                mma_op.run(pa, pb, c0_acc);
                if (live > 16) {
                    r2_load_a_dev(pa, or2 + kbase + koff, or3 + kbase + koff);
                    mma_op.run(pa, pb, c1_acc);
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                device bfloat* dst = out + ((uint64_t)(m0 + (uint)(tm + rr)) * NH + h) * 256u;
                *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* dst = out + ((uint64_t)(m0 + (uint)(tm + rr)) * NH + h) * 256u;
                    *(device bfloat4*)(dst + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    *(device bfloat4*)(dst + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 14. MOVE 37 #1: Direct-Gather Hardware INT8xINT8 NAX Routed MoE Prefill (230 TOPS!)
//     Zero extra RSS (+0.00 MiB, reuses s_xq/s_xs/s_xsum_hi/s_xsum_lo exactly!)
//     - moe_pf_up_int8_nax_mlx8: BM=128 BN=64(32G+32U) BK=64, 8-SG, Direct-Gather Xq + Fused SwiGLU
//     - moe_pf_dn_int8_nax_mlx8: BM=128 BN=64 BK=64, 8-SG, Contiguous Quantized s_pf_act -> s_pf_y
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_up_int8_nax_mlx8(
    device const int8_t* Xq        [[buffer(0)]], // [B, 6144] int8
    device const float*  Xs        [[buffer(1)]], // [B, 96]
    device const bfloat* Xsum_hi   [[buffer(2)]], // [B, 96]
    device const bfloat* Xsum_lo   [[buffer(3)]], // [B, 96]
    device const uchar*  Wg        [[buffer(4)]], // [256, 1024, 6144] u8
    device const bfloat* Sg        [[buffer(5)]], // [256, 1024, 96]
    device const bfloat* Bg        [[buffer(6)]], // [256, 1024, 96]
    device const uchar*  Wu        [[buffer(7)]], // [256, 1024, 6144] u8
    device const bfloat* Su        [[buffer(8)]], // [256, 1024, 96]
    device const bfloat* Bu        [[buffer(9)]], // [256, 1024, 96]
    device const uint32_t* sorted_tok [[buffer(10)]],
    device const uint32_t* tile_exp   [[buffer(11)]],
    device const uint32_t* tile_m0    [[buffer(12)]],
    device const uint32_t* tile_mc    [[buffer(13)]],
    device bfloat* pf_act          [[buffer(14)]], // [B*8, 1024]
    uint tgid                      [[threadgroup_position_in_grid]],
    uint num_tgs                   [[threadgroups_per_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr uint H = 6144u;
    constexpr uint N_LOC = 1024u;
    constexpr uint KG = H >> 6; // 96
    constexpr int BKP = 80;
    constexpr int TILE_SZ = 64 * BKP;

    const uint n_mtiles = num_tgs >> 5; // 32 N-tiles (1024 / 32)
    if (n_mtiles == 0u) return;
    const uint tile_id = stripe_tile_id(tgid >> 5, n_mtiles);
    const uint n0 = (tgid & 31u) * 32u;
    const uint exp_id = tile_exp[tile_id];
    const uint m0 = tile_m0[tile_id];
    const uint mc = tile_mc[tile_id];
    if (mc == 0u || n0 >= N_LOC) return;

    const uint sg_row = sg * 16u;
    const bool active_sg = (sg_row < mc);

    const uint qid = lane >> 2;
    const uint fm  = ((qid & 4u) | ((lane >> 1) & 3u));
    const uint fn  = ((qid & 2u) | (lane & 1u)) * 4u;

    const uint l0 = min(sg_row + fm, mc - 1u);
    const uint l1 = min(sg_row + fm + 8u, mc - 1u);
    const uint tok0 = sorted_tok[m0 + l0];
    const uint tok1 = sorted_tok[m0 + l1];

    const device uint2* x0 = (const device uint2*)(Xq + (uint64_t)tok0 * H + 2u * fn);
    const device uint2* x1 = (const device uint2*)(Xq + (uint64_t)tok1 * H + 2u * fn);
    const device float*  xs0_p = Xs + (uint64_t)tok0 * KG;
    const device float*  xs1_p = Xs + (uint64_t)tok1 * KG;
    const device bfloat* xh0_p = Xsum_hi + (uint64_t)tok0 * KG;
    const device bfloat* xl0_p = Xsum_lo + (uint64_t)tok0 * KG;
    const device bfloat* xh1_p = Xsum_hi + (uint64_t)tok1 * KG;
    const device bfloat* xl1_p = Xsum_lo + (uint64_t)tok1 * KG;

    threadgroup int8_t Ws[2 * TILE_SZ];
    threadgroup bfloat Sb[2 * 64];
    threadgroup float  Bb[2 * 64];

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_ten, int>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) ct_c[i] = 0;

    float acc[32];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) acc[i] = 0.0f;

    // 8-SG (256 threads): bi in 0..63 (0..31 = Gate, 32..63 = Up), bj in {0, 16, 32, 48}
    const uint bi = tid >> 2;
    const uint bj = (tid & 3u) << 4;
    const bool is_up = (bi >= 32u);
    const uint64_t r_glob = (uint64_t)exp_id * N_LOC + n0 + (bi & 31u);
    device const uchar*  w_row = (is_up ? Wu : Wg) + r_glob * H + bj;
    device const bfloat* s_row = (is_up ? Su : Sg) + r_glob * KG;
    device const bfloat* b_row = (is_up ? Bu : Bg) + r_glob * KG;
    const uint sb_idx = ((bi & 15u) >> 2) * 16u + (bi >> 4) * 4u + (bi & 3u);

    uint4 pf0;
    bfloat pf_sc = (bfloat)0.0f;
    float  pf_bo = 0.0f;
    auto fetch_w = [&](uint k_off, uint g) {
        pf0 = *(device const uint4*)(w_row + k_off) ^ uint4(0x80808080u);
        if (bj == 0u) {
            pf_sc = s_row[g];
            pf_bo = fma(128.0f, (float)pf_sc, (float)b_row[g]);
        }
    };
    auto store_w = [&](uint st) {
        threadgroup int8_t* dst = Ws + st * TILE_SZ + bi * BKP;
        uint blk = bj & ~31u;
        uint hi8 = (bj & 16u) >> 1;
        *(threadgroup uint2*)(dst + blk + hi8)       = uint2(pf0.x, pf0.z);
        *(threadgroup uint2*)(dst + blk + 16u + hi8) = uint2(pf0.y, pf0.w);
        if (bj == 0u) {
            Sb[st * 64u + sb_idx] = pf_sc;
            Bb[st * 64u + sb_idx] = pf_bo;
        }
    };

    uint2 a_cur[2];
    fetch_w(0u, 0u);
    store_w(0u);
    if (active_sg) {
        a_cur[0] = x0[0];
        a_cur[1] = x1[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u, it = 0u; k < H; k += 64u, ++it) {
        const bool more = (k + 64u < H);
        if (more) fetch_w(k + 64u, (k + 64u) >> 6);
        if (active_sg) {
            threadgroup int8_t* ws = Ws + (it & 1u) * TILE_SZ;
            const threadgroup bfloat* sb = Sb + (it & 1u) * 64u;
            const threadgroup float*  bb = Bb + (it & 1u) * 64u;
            const uint g = k >> 6;
            const float xg0 = xs0_p[g];
            const float xg1 = xs1_p[g];
            const float xm0 = (float)xh0_p[g] + (float)xl0_p[g];
            const float xm1 = (float)xh1_p[g] + (float)xl1_p[g];

            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 2u; ++s) {
                const uint kn = (s == 0u) ? (k + 32u) : (more ? (k + 64u) : k);
                const uint2 a_next[2] = {x0[kn >> 3], x1[kn >> 3]};
                #pragma clang loop unroll(full)
                for (short r = 0; r < 2; ++r) {
                    const char4 lo = as_type<char4>(a_cur[r].x);
                    const char4 hi = as_type<char4>(a_cur[r].y);
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        ct_a[4 * r + c]     = lo[c];
                        ct_a[8 + 4 * r + c] = hi[c];
                    }
                }
                b_ten tB(ws + 32u * s, b_ext(), array<int, 2>{1, BKP});
                op.run(ct_a, tB, ct_c);
                a_cur[0] = a_next[0];
                a_cur[1] = a_next[1];
            }

            const threadgroup bfloat4* sv = (const threadgroup bfloat4*)(sb + 4u * fn);
            const threadgroup float4*  bv = (const threadgroup float4*)(bb + 4u * fn);
            const float4 sw[4] = {float4(sv[0]), float4(sv[1]), float4(sv[2]), float4(sv[3])};
            const float4 bw[4] = {bv[0], bv[1], bv[2], bv[3]};
            #pragma clang loop unroll(full)
            for (short n = 0; n < 4; ++n) {
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    acc[8 * n + c]     = fma(xm0, bw[n][c], fma((float)ct_c[8 * n + c],     xg0 * sw[n][c], acc[8 * n + c]));
                    acc[8 * n + 4 + c] = fma(xm1, bw[n][c], fma((float)ct_c[8 * n + 4 + c], xg1 * sw[n][c], acc[8 * n + 4 + c]));
                }
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 32; ++i) ct_c[i] = 0;
        }
        if (more) store_w((it + 1u) & 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;

    // Register-local SwiGLU(Gate[n=0,1], Up[n=2,3]) -> pf_act[m0 + row, n0 + col]
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 2u; ++n) {
        const uint col = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint loc_row = sg_row + fm + r * 8u;
            if (loc_row < mc) {
                uint64_t off = (uint64_t)(m0 + loc_row) * N_LOC + col;
                float4 gv = float4(acc[8u * n + 4u * r + 0u], acc[8u * n + 4u * r + 1u],
                                   acc[8u * n + 4u * r + 2u], acc[8u * n + 4u * r + 3u]);
                float4 uv = float4(acc[8u * (n + 2u) + 4u * r + 0u], acc[8u * (n + 2u) + 4u * r + 1u],
                                   acc[8u * (n + 2u) + 4u * r + 2u], acc[8u * (n + 2u) + 4u * r + 3u]);
                bfloat4 res = bfloat4(
                    (bfloat)(silu_f32(gv.x) * uv.x), (bfloat)(silu_f32(gv.y) * uv.y),
                    (bfloat)(silu_f32(gv.z) * uv.z), (bfloat)(silu_f32(gv.w) * uv.w));
                *(device bfloat4*)(pf_act + off) = res;
            }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_dn_int8_nax_mlx8(
    device const int8_t* Xq        [[buffer(0)]], // [B*8, 1024] int8 (quantized s_pf_act!)
    device const float*  Xs        [[buffer(1)]], // [B*8, 16]
    device const bfloat* Xsum_hi   [[buffer(2)]], // [B*8, 16]
    device const bfloat* Xsum_lo   [[buffer(3)]], // [B*8, 16]
    device const uchar*  Wd        [[buffer(4)]], // [256, 6144, 1024] u8
    device const bfloat* Sd        [[buffer(5)]], // [256, 6144, 16]
    device const bfloat* Bd        [[buffer(6)]], // [256, 6144, 16]
    device const uint32_t* tile_exp[[buffer(7)]],
    device const uint32_t* tile_m0 [[buffer(8)]],
    device const uint32_t* tile_mc [[buffer(9)]],
    device bfloat* pf_y            [[buffer(10)]], // [B*8, 6144]
    uint tgid                      [[threadgroup_position_in_grid]],
    uint num_tgs                   [[threadgroups_per_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr uint H = 6144u;
    constexpr uint N_LOC = 1024u;
    constexpr uint KG = N_LOC >> 6; // 16
    constexpr int BKP = 80;
    constexpr int TILE_SZ = 64 * BKP;

    const uint n_mtiles = num_tgs / 96u; // 96 N-tiles (6144 / 64)
    if (n_mtiles == 0u) return;
    const uint tile_id = stripe_tile_id(tgid / 96u, n_mtiles);
    const uint n0 = (tgid % 96u) * 64u;
    const uint exp_id = tile_exp[tile_id];
    const uint m0 = tile_m0[tile_id];
    const uint mc = tile_mc[tile_id];
    if (mc == 0u || n0 >= H) return;

    const uint sg_row = sg * 16u;
    const bool active_sg = (sg_row < mc);

    const uint qid = lane >> 2;
    const uint fm  = ((qid & 4u) | ((lane >> 1) & 3u));
    const uint fn  = ((qid & 2u) | (lane & 1u)) * 4u;

    const uint r0 = m0 + min(sg_row + fm, mc - 1u);
    const uint r1 = m0 + min(sg_row + fm + 8u, mc - 1u);

    const device uint2* x0 = (const device uint2*)(Xq + (uint64_t)r0 * N_LOC + 2u * fn);
    const device uint2* x1 = (const device uint2*)(Xq + (uint64_t)r1 * N_LOC + 2u * fn);
    const device float*  xs0_p = Xs + (uint64_t)r0 * KG;
    const device float*  xs1_p = Xs + (uint64_t)r1 * KG;
    const device bfloat* xh0_p = Xsum_hi + (uint64_t)r0 * KG;
    const device bfloat* xl0_p = Xsum_lo + (uint64_t)r0 * KG;
    const device bfloat* xh1_p = Xsum_hi + (uint64_t)r1 * KG;
    const device bfloat* xl1_p = Xsum_lo + (uint64_t)r1 * KG;

    threadgroup int8_t Ws[2 * TILE_SZ];
    threadgroup bfloat Sb[2 * 64];
    threadgroup float  Bb[2 * 64];

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_ten, int>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) ct_c[i] = 0;

    float acc[32];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) acc[i] = 0.0f;

    const uint bi = tid >> 2;
    const uint bj = (tid & 3u) << 4;
    const uint64_t r_glob = (uint64_t)exp_id * H + n0 + bi;
    device const uchar*  w_row = Wd + r_glob * N_LOC + bj;
    device const bfloat* s_row = Sd + r_glob * KG;
    device const bfloat* b_row = Bd + r_glob * KG;
    const uint sb_idx = ((bi & 15u) >> 2) * 16u + (bi >> 4) * 4u + (bi & 3u);

    uint4 pf0;
    bfloat pf_sc = (bfloat)0.0f;
    float  pf_bo = 0.0f;
    auto fetch_w = [&](uint k_off, uint g) {
        pf0 = *(device const uint4*)(w_row + k_off) ^ uint4(0x80808080u);
        if (bj == 0u) {
            pf_sc = s_row[g];
            pf_bo = fma(128.0f, (float)pf_sc, (float)b_row[g]);
        }
    };
    auto store_w = [&](uint st) {
        threadgroup int8_t* dst = Ws + st * TILE_SZ + bi * BKP;
        uint blk = bj & ~31u;
        uint hi8 = (bj & 16u) >> 1;
        *(threadgroup uint2*)(dst + blk + hi8)       = uint2(pf0.x, pf0.z);
        *(threadgroup uint2*)(dst + blk + 16u + hi8) = uint2(pf0.y, pf0.w);
        if (bj == 0u) {
            Sb[st * 64u + sb_idx] = pf_sc;
            Bb[st * 64u + sb_idx] = pf_bo;
        }
    };

    uint2 a_cur[2];
    fetch_w(0u, 0u);
    store_w(0u);
    if (active_sg) {
        a_cur[0] = x0[0];
        a_cur[1] = x1[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u, it = 0u; k < N_LOC; k += 64u, ++it) {
        const bool more = (k + 64u < N_LOC);
        if (more) fetch_w(k + 64u, (k + 64u) >> 6);
        if (active_sg) {
            threadgroup int8_t* ws = Ws + (it & 1u) * TILE_SZ;
            const threadgroup bfloat* sb = Sb + (it & 1u) * 64u;
            const threadgroup float*  bb = Bb + (it & 1u) * 64u;
            const uint g = k >> 6;
            const float xg0 = xs0_p[g];
            const float xg1 = xs1_p[g];
            const float xm0 = (float)xh0_p[g] + (float)xl0_p[g];
            const float xm1 = (float)xh1_p[g] + (float)xl1_p[g];

            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 2u; ++s) {
                const uint kn = (s == 0u) ? (k + 32u) : (more ? (k + 64u) : k);
                const uint2 a_next[2] = {x0[kn >> 3], x1[kn >> 3]};
                #pragma clang loop unroll(full)
                for (short r = 0; r < 2; ++r) {
                    const char4 lo = as_type<char4>(a_cur[r].x);
                    const char4 hi = as_type<char4>(a_cur[r].y);
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        ct_a[4 * r + c]     = lo[c];
                        ct_a[8 + 4 * r + c] = hi[c];
                    }
                }
                b_ten tB(ws + 32u * s, b_ext(), array<int, 2>{1, BKP});
                op.run(ct_a, tB, ct_c);
                a_cur[0] = a_next[0];
                a_cur[1] = a_next[1];
            }

            const threadgroup bfloat4* sv = (const threadgroup bfloat4*)(sb + 4u * fn);
            const threadgroup float4*  bv = (const threadgroup float4*)(bb + 4u * fn);
            const float4 sw[4] = {float4(sv[0]), float4(sv[1]), float4(sv[2]), float4(sv[3])};
            const float4 bw[4] = {bv[0], bv[1], bv[2], bv[3]};
            #pragma clang loop unroll(full)
            for (short n = 0; n < 4; ++n) {
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    acc[8 * n + c]     = fma(xm0, bw[n][c], fma((float)ct_c[8 * n + c],     xg0 * sw[n][c], acc[8 * n + c]));
                    acc[8 * n + 4 + c] = fma(xm1, bw[n][c], fma((float)ct_c[8 * n + 4 + c], xg1 * sw[n][c], acc[8 * n + 4 + c]));
                }
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 32; ++i) ct_c[i] = 0;
        }
        if (more) store_w((it + 1u) & 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;

    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        const uint col = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint loc_row = sg_row + fm + r * 8u;
            if (loc_row < mc) {
                uint64_t off = (uint64_t)(m0 + loc_row) * H + col;
                *(device bfloat4*)(pf_y + off) = bfloat4(
                    (bfloat)acc[8u * n + 4u * r + 0u], (bfloat)acc[8u * n + 4u * r + 1u],
                    (bfloat)acc[8u * n + 4u * r + 2u], (bfloat)acc[8u * n + 4u * r + 3u]);
            }
        }
    }
}
