// ============================================================================
// kernels_r3.metal — Move 37 Round 3 High-Throughput Metal 4.1 + NAX Kernels
// for GLM-5.3-MLX-8bit Dual-Mac TP=2
//   1. Register-Shuffle 16-Row Batched NAX DSA Indexer (mla_index_score_nax_r3)
//      - 16 KiB smK[64*128], ZERO smS, 1 barrier per 16 query rows x 64 keys!
//      - 8 SGs x 2 query rows = 16 query rows/TG sharing ONE K_idx load!
//      - Direct 2-instruction simd_shuffle_xor(1, 8) weighted ReLU reduction!
//   2. Count-Split Double-Buffered BM=16 MLX8 NAX MoE (B=2..64, MAX_DEC_B=64)
//      - moe8_dedup_split_r3: 1-TG dedup splitting light (c<=th) vs heavy (c>th)
//      - moe8_up_dedup_r3 / moe8_dn_dedup_r3: stride-64 zero-barrier MLX8 GEMV
//      - moe8_up_nax16_db_r3 / moe8_dn_nax16_db_r3: TG=64 (2-SG), 17 KiB
//        Ws[2][64*68] double-buffered BM=16 Hardware NAX, 1 barrier/K64!
//   3. Split-K BN=32 Double-Buffered MLX8 NAX GEMM (B=13..64 occupancy bridge)
//      - gemm_mlx8_nax_sk_m16/m32/m64_r3 + splitk_reduce_f32_to_bf16_r3
// ============================================================================

// ============================================================================
// 1. Move 37 R3: Register-Shuffle 16-Row Batched NAX DSA Indexer
//    Grid = (ceil(max_vis / 64), ceil(B_blk / 16)), TG = (256 = 8 SGs)
//    Requires all rows in the dispatch to share the same slot (single-slot prefill).
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void mla_index_score_nax_r3(
    device const bfloat* iq          [[buffer(0)]], // [B_tot, 32, 128]
    device const bfloat* x_proj      [[buffer(1)]], // [B_tot, x_stride] (iw at +iw_offset)
    device const bfloat* idx_k_cache [[buffer(2)]], // [n_slots, max_ctx, 128]
    device const uint32_t* pos_ids   [[buffer(3)]], // [B_tot]
    device const uint32_t* slot_ids  [[buffer(4)]], // [B_tot]
    device float* scores             [[buffer(5)]], // [B_blk, score_stride]
    constant IdxScoreParams& p       [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint b_loc0 = tgid.y * 16u;
    if (b_loc0 >= p.B) return;
    const uint n_rows = min(16u, p.B - b_loc0);
    const uint k0 = tgid.x * 64u;

    uint max_p = 0u;
    const uint slot0 = slot_ids[p.row_off + b_loc0];
    for (uint r = 0u; r < n_rows; ++r) {
        uint pos = pos_ids[p.row_off + b_loc0 + r];
        if (pos > max_p) max_p = pos;
    }
    if (max_p < 2048u || k0 > max_p) return;

    // Stage K[k0..k0+63, 0..127] ONCE into 16 KiB threadgroup memory (shared by all 16 query rows!)
    threadgroup bfloat smK[64 * 128]; // 16.0 KiB -> 2 TGs/core!
    const uint k_cnt_max = min(64u, max_p + 1u - k0);
    device const bfloat* idx_base = idx_k_cache + (uint64_t)slot0 * p.idx_stride;
    device const ulong2* ksrc = (device const ulong2*)(idx_base + (uint64_t)k0 * 128u);
    threadgroup ulong2* kdst = (threadgroup ulong2*)smK;
    const uint n_u2 = k_cnt_max * 16u; // 128 bfloats = 16 ulong2 per key
    for (uint i = tid; i < 64u * 16u; i += 256u) {
        kdst[i] = (i < n_u2) ? ksrc[i] : ulong2(0ull);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Apple M5 NAX execution_simdgroup 16x32x16 lane layout:
    //   A = K[16 keys, 128], B = Q[32 heads, 128]^T -> C = S[16 keys, 32 heads]
    //   Each lane holds 2 keys (fm, fm+8) x 8 heads (fn..fn+3 and 16+fn..16+fn+3).
    //   Summing across all 32 heads per key requires ONLY 2 simd_shuffle_xor(1, 8)!
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    auto ka = qk_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qb = qk_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();

    // Each of the 8 SGs processes 2 query rows (r = sg, sg + 8) with ZERO extra barriers!
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint r = sg + pass * 8u;
        if (r >= n_rows) continue;
        const uint b_loc = b_loc0 + r;
        const uint b = p.row_off + b_loc;
        const uint pos = pos_ids[b];
        if (pos < 2048u || k0 > pos) continue;
        const uint k_cnt = min(64u, pos + 1u - k0);

        device const bfloat* wb = x_proj + (uint64_t)b * p.x_stride + p.iw_offset;
        const float4 w0 = float4(*(device const bfloat4*)(wb + fn)) * p.wscale;
        const float4 w1 = float4(*(device const bfloat4*)(wb + 16u + fn)) * p.wscale;

        device const bfloat* qbase = iq + (uint64_t)b * 32u * 128u + fn;
        device const bfloat* qr00 = qbase + (uint)(fm) * 128u;
        device const bfloat* qr01 = qbase + (uint)(fm + 8) * 128u;
        device const bfloat* qr10 = qbase + (uint)(16 + fm) * 128u;
        device const bfloat* qr11 = qbase + (uint)(16 + fm + 8) * 128u;

        const uint n_kb2 = (k_cnt + 31u) >> 5;
        for (uint kb2 = 0u; kb2 < n_kb2; ++kb2) {
            const uint k_off0 = kb2 * 32u;
            const bool has_hi = (k_off0 + 16u < k_cnt);
            auto sc0 = qk_op.get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ka)>, metal::remove_addrspace_t<decltype(qb)>, float>();
            auto sc1 = qk_op.get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ka)>, metal::remove_addrspace_t<decltype(qb)>, float>();
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) { sc0[e] = 0.0f; sc1[e] = 0.0f; }

            const threadgroup bfloat* kp00 = smK + (k_off0 + (uint)fm) * 128u + fn;
            const threadgroup bfloat* kp01 = smK + (k_off0 + (uint)(fm + 8)) * 128u + fn;
            const threadgroup bfloat* kp10 = smK + (k_off0 + 16u + (uint)fm) * 128u + fn;
            const threadgroup bfloat* kp11 = smK + (k_off0 + 16u + (uint)(fm + 8)) * 128u + fn;

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 128u; kk += 16u) {
                const bfloat4 qv00 = *(device const bfloat4*)(qr00 + kk);
                const bfloat4 qv01 = *(device const bfloat4*)(qr01 + kk);
                const bfloat4 qv10 = *(device const bfloat4*)(qr10 + kk);
                const bfloat4 qv11 = *(device const bfloat4*)(qr11 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    qb[0 + j]  = qv00[j];
                    qb[4 + j]  = qv01[j];
                    qb[8 + j]  = qv10[j];
                    qb[12 + j] = qv11[j];
                }

                const bfloat4 kv00 = *(const threadgroup bfloat4*)(kp00 + kk);
                const bfloat4 kv01 = *(const threadgroup bfloat4*)(kp01 + kk);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) { ka[j] = kv00[j]; ka[4 + j] = kv01[j]; }
                qk_op.run(ka, qb, sc0);

                if (has_hi) {
                    const bfloat4 kv10 = *(const threadgroup bfloat4*)(kp10 + kk);
                    const bfloat4 kv11 = *(const threadgroup bfloat4*)(kp11 + kk);
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) { ka[j] = kv10[j]; ka[4 + j] = kv11[j]; }
                    qk_op.run(ka, qb, sc1);
                }
            }

            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    acc = fma(max(float(sc0[0 * 8 + i * 4 + j]), 0.0f), w0[j], acc);
                    acc = fma(max(float(sc0[1 * 8 + i * 4 + j]), 0.0f), w1[j], acc);
                }
                acc += simd_shuffle_xor(acc, ushort(1));
                acc += simd_shuffle_xor(acc, ushort(8));
                const uint kl = k_off0 + (uint)(fm + i * 8);
                if (row_writer && kl < k_cnt) {
                    scores[(uint64_t)b_loc * p.score_stride + k0 + kl] = acc;
                }
            }
            if (has_hi) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    float acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        acc = fma(max(float(sc1[0 * 8 + i * 4 + j]), 0.0f), w0[j], acc);
                        acc = fma(max(float(sc1[1 * 8 + i * 4 + j]), 0.0f), w1[j], acc);
                    }
                    acc += simd_shuffle_xor(acc, ushort(1));
                    acc += simd_shuffle_xor(acc, ushort(8));
                    const uint kl = k_off0 + 16u + (uint)(fm + i * 8);
                    if (row_writer && kl < k_cnt) {
                        scores[(uint64_t)b_loc * p.score_stride + k0 + kl] = acc;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Move 37 R3: Count-Split Double-Buffered BM=16 MLX8 NAX MoE (B=2..64, TP=2)
//    TP=2 dims: H=6144, N_LOC=1024 (gate/up), 256 experts, top-8
// ============================================================================

struct Moe8SplitDedupParams {
    uint32_t R;          // B <= 64
    uint32_t topk;       // 8
    uint32_t up_tiles_lo;// N_LOC/8 = 128 (for GEMV)
    uint32_t dn_tiles_lo;// H/8 = 768 (for 2r/SG GEMV)
    uint32_t up_tiles_hi;// N_LOC/32 = 32 (for NAX16)
    uint32_t dn_tiles_hi;// H/64 = 96 (for NAX16)
    uint32_t split_th;   // count <= split_th -> GEMV, count > split_th -> NAX16 (999 = pure GEMV)
};

// 1-TG (256 threads) Deduplicator & Count-Splitter for B <= 64 (stride = 64 per expert!)
kernel void moe8_dedup_split_r3(
    device const uint32_t* moe_idx   [[buffer(0)]],  // [R, 8]
    device const bfloat* moe_wts     [[buffer(1)]],  // [R, 8]
    device uint32_t* u_exp           [[buffer(2)]],  // [256] low-count experts
    device uint32_t* u_cnt           [[buffer(3)]],  // [256]
    device uint32_t* u_rows          [[buffer(4)]],  // [256, 64] (indexed by exp_id for BOTH lo & hi!)
    device uint32_t* u_slots         [[buffer(5)]],  // [256, 64]
    device bfloat* u_scores          [[buffer(6)]],  // [256, 64]
    device uint32_t* u_num           [[buffer(7)]],  // [4]: [0]=U_lo, [1]=T_hi
    device uint32_t* ind_lo_up       [[buffer(8)]],  // [3] indirect grid
    device uint32_t* ind_lo_dn       [[buffer(9)]],  // [3] indirect grid
    device uint32_t* hi_exp          [[buffer(10)]], // [320] BM=16 tiles for c > split_th
    device uint32_t* hi_m0           [[buffer(11)]], // [320] start offset in u_rows[exp*64 + m0]
    device uint32_t* hi_mc           [[buffer(12)]], // [320] count in tile (1..16)
    device uint32_t* ind_hi_up       [[buffer(13)]], // [3] indirect grid
    device uint32_t* ind_hi_dn       [[buffer(14)]], // [3] indirect grid
    constant Moe8SplitDedupParams& p [[buffer(15)]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t lo_flag[256];
    threadgroup uint32_t hi_tiles[256];

    uint e = tid;
    uint c = 0u;
    uint tot = p.R * p.topk;
    uint base = e * 64u;
    for (uint s = 0u; s < tot; ++s) {
        if (moe_idx[s] == e && c < 64u) {
            u_rows[base + c]   = s / p.topk;
            u_slots[base + c]  = s;
            u_scores[base + c] = moe_wts[s];
            c++;
        }
    }
    lo_flag[e]  = (c > 0u && c <= p.split_th) ? 1u : 0u;
    hi_tiles[e] = (c > p.split_th) ? ((c + 15u) >> 4) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 1u; off < 256u; off <<= 1) {
        uint vl = (e >= off) ? lo_flag[e - off] : 0u;
        uint vh = (e >= off) ? hi_tiles[e - off] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lo_flag[e]  += vl;
        hi_tiles[e] += vh;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c > 0u && c <= p.split_th) {
        uint u = lo_flag[e] - 1u;
        u_exp[u] = e;
        u_cnt[u] = c;
    } else if (c > p.split_th) {
        uint nt = (c + 15u) >> 4;
        uint t0 = hi_tiles[e] - nt;
        for (uint t = 0u; t < nt; ++t) {
            uint m0 = t * 16u;
            hi_exp[t0 + t] = e;
            hi_m0[t0 + t]  = m0;
            hi_mc[t0 + t]  = min(16u, c - m0);
        }
    }

    if (e == 255u) {
        uint U_lo = lo_flag[255];
        uint T_hi = hi_tiles[255];
        u_num[0] = U_lo;
        u_num[1] = T_hi;
        ind_lo_up[0] = U_lo * p.up_tiles_lo; ind_lo_up[1] = 1u; ind_lo_up[2] = 1u;
        ind_lo_dn[0] = U_lo * p.dn_tiles_lo; ind_lo_dn[1] = 1u; ind_lo_dn[2] = 1u;
        ind_hi_up[0] = T_hi * p.up_tiles_hi; ind_hi_up[1] = 1u; ind_hi_up[2] = 1u;
        ind_hi_dn[0] = T_hi * p.dn_tiles_hi; ind_hi_dn[1] = 1u; ind_hi_dn[2] = 1u;
    }
}

// Stride-64 MLX8 MoE Up+SwiGLU GEMV (2 rows/SG for c=1..2, 1 row/SG for c=3..8 chunks)
template <uint NC>
inline void r3_moe8_up_2r_nc(
    device const bfloat* x,
    device const uint32_t* wg0, device const uint32_t* wg1,
    device const bfloat* sg0, device const bfloat* sg1,
    device const bfloat* bg0, device const bfloat* bg1,
    device const uint32_t* wu0, device const uint32_t* wu1,
    device const bfloat* su0, device const bfloat* su1,
    device const bfloat* bu0, device const bfloat* bu1,
    device const uint32_t* u_rows, device const uint32_t* u_slots,
    device bfloat* act_out, uint e_base, uint rb, constant MoeDecParams& p, uint lane
) {
    uint r_tok[NC], slot[NC];
    float ag0[NC], ag1[NC], au0[NC], au1[NC];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        r_tok[j] = u_rows[e_base + j];
        slot[j]  = u_slots[e_base + j];
        ag0[j] = 0.0f; ag1[j] = 0.0f; au0[j] = 0.0f; au1[j] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6, ko = k >> 2;
        uint4 qg0 = *(device const uint4*)(wg0 + ko), qg1 = *(device const uint4*)(wg1 + ko);
        uint4 qu0 = *(device const uint4*)(wu0 + ko), qu1 = *(device const uint4*)(wu1 + ko);
        float fsg0 = (float)sg0[g], fbg0 = (float)bg0[g], fsg1 = (float)sg1[g], fbg1 = (float)bg1[g];
        float fsu0 = (float)su0[g], fbu0 = (float)bu0[g], fsu1 = (float)su1[g], fbu1 = (float)bu1[g];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < NC; ++j) {
            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)r_tok[j] * p.H + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 xs = (fx0 + fx1) + (fx2 + fx3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            float dg0 = dot(float4(as_type<uchar4>(qg0.x)), fx0) + dot(float4(as_type<uchar4>(qg0.y)), fx1)
                      + dot(float4(as_type<uchar4>(qg0.z)), fx2) + dot(float4(as_type<uchar4>(qg0.w)), fx3);
            float dg1 = dot(float4(as_type<uchar4>(qg1.x)), fx0) + dot(float4(as_type<uchar4>(qg1.y)), fx1)
                      + dot(float4(as_type<uchar4>(qg1.z)), fx2) + dot(float4(as_type<uchar4>(qg1.w)), fx3);
            float du0 = dot(float4(as_type<uchar4>(qu0.x)), fx0) + dot(float4(as_type<uchar4>(qu0.y)), fx1)
                      + dot(float4(as_type<uchar4>(qu0.z)), fx2) + dot(float4(as_type<uchar4>(qu0.w)), fx3);
            float du1 = dot(float4(as_type<uchar4>(qu1.x)), fx0) + dot(float4(as_type<uchar4>(qu1.y)), fx1)
                      + dot(float4(as_type<uchar4>(qu1.z)), fx2) + dot(float4(as_type<uchar4>(qu1.w)), fx3);
            ag0[j] = fma(dg0, fsg0, fma(sx, fbg0, ag0[j]));
            ag1[j] = fma(dg1, fsg1, fma(sx, fbg1, ag1[j]));
            au0[j] = fma(du0, fsu0, fma(sx, fbu0, au0[j]));
            au1[j] = fma(du1, fsu1, fma(sx, fbu1, au1[j]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        float gv0 = (float)(bfloat)simd_sum(ag0[j]), uv0 = (float)(bfloat)simd_sum(au0[j]);
        float gv1 = (float)(bfloat)simd_sum(ag1[j]), uv1 = (float)(bfloat)simd_sum(au1[j]);
        if (lane == 0u) {
            act_out[(uint64_t)slot[j] * p.N + rb]      = (bfloat)(silu_f32(gv0) * uv0);
            act_out[(uint64_t)slot[j] * p.N + rb + 1u] = (bfloat)(silu_f32(gv1) * uv1);
        }
    }
}

template <uint NC>
inline void r3_moe8_up_1r_nc(
    device const bfloat* x,
    device const uint32_t* wg, device const bfloat* sg_p, device const bfloat* bg_p,
    device const uint32_t* wu, device const bfloat* su_p, device const bfloat* bu_p,
    device const uint32_t* u_rows, device const uint32_t* u_slots,
    device bfloat* act_out, uint e_base, uint c0, uint row, constant MoeDecParams& p, uint lane
) {
    uint r_tok[NC], slot[NC];
    float ag[NC], au[NC];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        r_tok[j] = u_rows[e_base + c0 + j];
        slot[j]  = u_slots[e_base + c0 + j];
        ag[j] = 0.0f; au[j] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6, ko = k >> 2;
        uint4 qg = *(device const uint4*)(wg + ko);
        uint4 qu = *(device const uint4*)(wu + ko);
        float fsg = (float)sg_p[g], fbg = (float)bg_p[g];
        float fsu = (float)su_p[g], fbu = (float)bu_p[g];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < NC; ++j) {
            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)r_tok[j] * p.H + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 xs = (fx0 + fx1) + (fx2 + fx3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            float dg = dot(float4(as_type<uchar4>(qg.x)), fx0) + dot(float4(as_type<uchar4>(qg.y)), fx1)
                     + dot(float4(as_type<uchar4>(qg.z)), fx2) + dot(float4(as_type<uchar4>(qg.w)), fx3);
            float du = dot(float4(as_type<uchar4>(qu.x)), fx0) + dot(float4(as_type<uchar4>(qu.y)), fx1)
                     + dot(float4(as_type<uchar4>(qu.z)), fx2) + dot(float4(as_type<uchar4>(qu.w)), fx3);
            ag[j] = fma(dg, fsg, fma(sx, fbg, ag[j]));
            au[j] = fma(du, fsu, fma(sx, fbu, au[j]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        float gv = (float)(bfloat)simd_sum(ag[j]);
        float uv = (float)(bfloat)simd_sum(au[j]);
        if (lane == 0u) act_out[(uint64_t)slot[j] * p.N + row] = (bfloat)(silu_f32(gv) * uv);
    }
}

kernel void moe8_up_dedup_r3(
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
    uint e_base = exp_id * 64u;
    uint kw = p.H >> 2, kg = p.H >> 6;
    uint64_t r0 = (uint64_t)exp_id * p.N + rb, r1 = r0 + 1ull;
    device const uint32_t* wg0 = Wg + r0 * kw, *wg1 = Wg + r1 * kw;
    device const bfloat*   sg0 = Sg + r0 * kg, *sg1 = Sg + r1 * kg;
    device const bfloat*   bg0 = Bg + r0 * kg, *bg1 = Bg + r1 * kg;
    device const uint32_t* wu0 = Wu + r0 * kw, *wu1 = Wu + r1 * kw;
    device const bfloat*   su0 = Su + r0 * kg, *su1 = Su + r1 * kg;
    device const bfloat*   bu0 = Bu + r0 * kg, *bu1 = Bu + r1 * kg;
    if (cnt == 1u) { r3_moe8_up_2r_nc<1u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, e_base, rb, p, lane); return; }
    if (cnt == 2u) { r3_moe8_up_2r_nc<2u>(x, wg0,wg1, sg0,sg1, bg0,bg1, wu0,wu1, su0,su1, bu0,bu1, u_rows, u_slots, act_out, e_base, rb, p, lane); return; }
    for (uint rr = 0u; rr < 2u; ++rr) {
        uint row = rb + rr;
        uint64_t rg = (uint64_t)exp_id * p.N + row;
        for (uint c0 = 0u; c0 < cnt; c0 += 8u) {
            uint cn = min(8u, cnt - c0);
            switch (cn) {
                case 1u: r3_moe8_up_1r_nc<1u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 2u: r3_moe8_up_1r_nc<2u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 3u: r3_moe8_up_1r_nc<3u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 4u: r3_moe8_up_1r_nc<4u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 5u: r3_moe8_up_1r_nc<5u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 6u: r3_moe8_up_1r_nc<6u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                case 7u: r3_moe8_up_1r_nc<7u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
                default: r3_moe8_up_1r_nc<8u>(x, Wg+rg*kw, Sg+rg*kg, Bg+rg*kg, Wu+rg*kw, Su+rg*kg, Bu+rg*kg, u_rows, u_slots, act_out, e_base, c0, row, p, lane); break;
            }
        }
    }
}

// Stride-64 zero-spill 2-row/SG MLX8 MoE Down GEMV (2x wave occupancy!)
template <uint NC>
inline void r3_moe8_dn_2r_nc(
    device const bfloat* act_in,
    device const uint32_t* Wd, device const bfloat* Sd, device const bfloat* Bd,
    device const uint32_t* u_slots, device const bfloat* u_scores,
    device float* yslot, uint e_base, uint c0, uint exp_id, uint rb, constant MoeDecParams& p, uint lane
) {
    uint kw = p.N >> 2, kg = p.N >> 6;
    uint64_t r0 = (uint64_t)exp_id * p.H + rb;
    device const uint32_t* wd0 = Wd + r0 * kw, *wd1 = wd0 + kw;
    device const bfloat*   sd0 = Sd + r0 * kg, *sd1 = sd0 + kg;
    device const bfloat*   bd0 = Bd + r0 * kg, *bd1 = bd0 + kg;
    uint slot[NC];
    float sc_w[NC], a0[NC], a1[NC];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        slot[j] = u_slots[e_base + c0 + j];
        sc_w[j] = (float)u_scores[e_base + c0 + j];
        a0[j] = 0.0f; a1[j] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.N; k += 512u) {
        uint g = k >> 6, ko = k >> 2;
        uint4 q0 = *(device const uint4*)(wd0 + ko), q1 = *(device const uint4*)(wd1 + ko);
        float fs0 = (float)sd0[g], fb0 = (float)bd0[g], fs1 = (float)sd1[g], fb1 = (float)bd1[g];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < NC; ++j) {
            device const ulong2* xp = (device const ulong2*)(act_in + (uint64_t)slot[j] * p.N + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 xs = (fx0 + fx1) + (fx2 + fx3);
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            float d0 = dot(float4(as_type<uchar4>(q0.x)), fx0) + dot(float4(as_type<uchar4>(q0.y)), fx1)
                     + dot(float4(as_type<uchar4>(q0.z)), fx2) + dot(float4(as_type<uchar4>(q0.w)), fx3);
            float d1 = dot(float4(as_type<uchar4>(q1.x)), fx0) + dot(float4(as_type<uchar4>(q1.y)), fx1)
                     + dot(float4(as_type<uchar4>(q1.z)), fx2) + dot(float4(as_type<uchar4>(q1.w)), fx3);
            a0[j] = fma(d0, fs0, fma(sx, fb0, a0[j]));
            a1[j] = fma(d1, fs1, fma(sx, fb1, a1[j]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NC; ++j) {
        float y0 = (float)(bfloat)simd_sum(a0[j]) * sc_w[j];
        float y1 = (float)(bfloat)simd_sum(a1[j]) * sc_w[j];
        if (lane == 0u) {
            uint row_b = slot[j] / p.topk;
            uint s_k   = slot[j] - row_b * p.topk;
            uint64_t b0 = ((uint64_t)row_b * p.H + rb) * p.topk + s_k;
            yslot[b0 + 0u * p.topk] = y0;
            yslot[b0 + 1u * p.topk] = y1;
        }
    }
}

kernel void moe8_dn_dedup_r3(
    device const bfloat* act_in     [[buffer(0)]],
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* u_exp    [[buffer(4)]],
    device const uint32_t* u_cnt    [[buffer(5)]],
    device const uint32_t* u_slots  [[buffer(6)]],
    device const bfloat* u_scores   [[buffer(7)]],
    device const uint32_t* u_num    [[buffer(8)]],
    device float* yslot             [[buffer(9)]],
    constant MoeDecParams& p        [[buffer(10)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.H >> 3;
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint rb = (flat - u * tiles_per_u) * 8u + sg * 2u;
    uint exp_id = u_exp[u];
    uint cnt = u_cnt[u];
    uint e_base = exp_id * 64u;
    for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
        uint cn = min(4u, cnt - c0);
        switch (cn) {
            case 1u: r3_moe8_dn_2r_nc<1u>(act_in, Wd, Sd, Bd, u_slots, u_scores, yslot, e_base, c0, exp_id, rb, p, lane); break;
            case 2u: r3_moe8_dn_2r_nc<2u>(act_in, Wd, Sd, Bd, u_slots, u_scores, yslot, e_base, c0, exp_id, rb, p, lane); break;
            case 3u: r3_moe8_dn_2r_nc<3u>(act_in, Wd, Sd, Bd, u_slots, u_scores, yslot, e_base, c0, exp_id, rb, p, lane); break;
            default: r3_moe8_dn_2r_nc<4u>(act_in, Wd, Sd, Bd, u_slots, u_scores, yslot, e_base, c0, exp_id, rb, p, lane); break;
        }
    }
}

// ============================================================================
// 3. Double-Buffered BM=16 BN=32(G+U) BK=64 MLX8 NAX MoE Up+SwiGLU (TG=64 = 2 SGs)
//    - TP=2: N_LOC=1024 (32 N-tiles), H=6144 (96 groups of 64)
//    - 17.0 KiB Ws[2][64*68] double-buffered -> ONLY 1 barrier per K=64 group!
//    - Runs concurrently with moe8_up_dedup_r3 in the same GPU wave!
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void moe8_up_nax16_db_r3(
    device const bfloat* x_norm     [[buffer(0)]], // [B, 6144]
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* u_rows   [[buffer(7)]], // [256, 64]
    device const uint32_t* u_slots  [[buffer(8)]], // [256, 64]
    device const uint32_t* hi_exp   [[buffer(9)]],
    device const uint32_t* hi_m0    [[buffer(10)]],
    device const uint32_t* hi_mc    [[buffer(11)]],
    device bfloat* act_out          [[buffer(12)]], // [B*8, 1024]
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint n_mtiles = num_tgs >> 5; // 32 N-tiles (1024 / 32)
    if (n_mtiles == 0u) return;
    const uint m_tile_raw = tgid >> 5;
    const uint m_tile = stripe_tile_id(m_tile_raw, n_mtiles);
    const uint n_tile = tgid & 31u;
    const uint e  = hi_exp[m_tile];
    const uint m0 = hi_m0[m_tile];
    const int  mc = (int)hi_mc[m_tile];
    const uint n0 = n_tile * 32u;

    threadgroup bfloat Ws[2][64 * 68]; // 17.0 KiB double-buffered, zero bank conflicts!

    const uint tid = sg * 32u + lane;
    const int tn = int(sg) * 32;
    const short2 home = r2_frag_home(lane);

    const uint e_base = e * 64u + m0;
    const int r0 = min(int(home.y), mc - 1);
    const int r1 = min(int(home.y) + 8, mc - 1);
    const uint64_t a_off0 = (uint64_t)u_rows[e_base + (uint)r0] * 6144ull + (uint64_t)home.x;
    const uint64_t a_off1 = (uint64_t)u_rows[e_base + (uint)r1] * 6144ull + (uint64_t)home.x;

    // 64 threads -> 1 thread per row in [0..63]: rows 0..15=G0, 16..31=U0, 32..47=G1, 48..63=U1
    const uint rw = tid;
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u);
    const uint64_t wrow = (uint64_t)e * 1024ull + n0 + n_loc;
    device const uint32_t* wbase = (is_up ? Wu : Wg) + wrow * 1536ull; // 6144 / 4 = 1536
    device const bfloat*   sbase = (is_up ? Su : Sg) + wrow * 96ull;
    device const bfloat*   bbase = (is_up ? Bu : Bg) + wrow * 96ull;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    // Prologue: load group 0 (64 bytes = 4 x uint4) into buf 0
    {
        device const uint4* wp = (device const uint4*)(wbase);
        const float sc = (float)sbase[0], bi = (float)bbase[0];
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(Ws[0] + rw * 68u);
        unpack_u8_16_to_bf4(wp[0], sc, bi, dst + 0u);
        unpack_u8_16_to_bf4(wp[1], sc, bi, dst + 4u);
        unpack_u8_16_to_bf4(wp[2], sc, bi, dst + 8u);
        unpack_u8_16_to_bf4(wp[3], sc, bi, dst + 12u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < 96u; ++g) {
        const uint cur = g & 1u;
        const uint nxt = cur ^ 1u;
        uint4 nw0 = uint4(0u), nw1 = uint4(0u), nw2 = uint4(0u), nw3 = uint4(0u);
        float nsc = 0.0f, nbi = 0.0f;
        if (g + 1u < 96u) {
            device const uint4* nwp = (device const uint4*)(wbase + (g + 1u) * 16u);
            nw0 = nwp[0]; nw1 = nwp[1]; nw2 = nwp[2]; nw3 = nwp[3];
            nsc = (float)sbase[g + 1u];
            nbi = (float)bbase[g + 1u];
        }
        device const bfloat* xg = x_norm + (uint64_t)g * 64ull;
        #pragma clang loop unroll(full)
        for (int koff = 0; koff < 64; koff += 16) {
            r2_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r2_load_a_dev(pa, xg + koff + a_off0, xg + koff + a_off1);
            mma_op.run(pa, pb, c_acc);
        }
        if (g + 1u < 96u) {
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(Ws[nxt] + rw * 68u);
            unpack_u8_16_to_bf4(nw0, nsc, nbi, dst + 0u);
            unpack_u8_16_to_bf4(nw1, nsc, nbi, dst + 4u);
            unpack_u8_16_to_bf4(nw2, nsc, nbi, dst + 8u);
            unpack_u8_16_to_bf4(nw3, nsc, nbi, dst + 12u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col_base = n0 + sg * 16u + (uint)home.x;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int r = int(home.y) + i * 8;
        if (r < mc) {
            bfloat4 o4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                float gv = (float)(bfloat)c_acc[i * 4 + j];
                float uv = (float)(bfloat)c_acc[8 + i * 4 + j];
                o4[j] = (bfloat)(silu_f32(gv) * uv);
            }
            const uint sl = u_slots[e_base + (uint)r];
            *(device bfloat4*)(act_out + (uint64_t)sl * 1024ull + col_base) = o4;
        }
    }
}

// ============================================================================
// 4. Double-Buffered BM=16 BN=64 BK=64 MLX8 NAX MoE Down (TG=64 = 2 SGs)
//    - TP=2: K=N_LOC=1024 (16 groups of 64), N=H=6144 (96 N-tiles)
//    - 17.0 KiB Ws[2][64*68] double-buffered -> ONLY 1 barrier per K=64 group!
// ============================================================================
[[max_total_threads_per_threadgroup(64)]]
kernel void moe8_dn_nax16_db_r3(
    device const bfloat* act_in     [[buffer(0)]], // [B*8, 1024]
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* u_slots  [[buffer(4)]], // [256, 64]
    device const bfloat* u_scores   [[buffer(5)]], // [256, 64]
    device const uint32_t* hi_exp   [[buffer(6)]],
    device const uint32_t* hi_m0    [[buffer(7)]],
    device const uint32_t* hi_mc    [[buffer(8)]],
    device float* yslot             [[buffer(9)]], // [B, 6144, 8]
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint n_mtiles = num_tgs / 96u; // 96 N-tiles (6144 / 64)
    if (n_mtiles == 0u) return;
    const uint m_tile_raw = tgid / 96u;
    const uint n_tile = tgid - m_tile_raw * 96u;
    const uint m_tile = stripe_tile_id(m_tile_raw, n_mtiles);
    const uint e  = hi_exp[m_tile];
    const uint m0 = hi_m0[m_tile];
    const int  mc = (int)hi_mc[m_tile];
    const uint n0 = n_tile * 64u;

    threadgroup bfloat Ws[2][64 * 68]; // 17.0 KiB double-buffered!

    const uint tid = sg * 32u + lane;
    const int tn = int(sg) * 32;
    const short2 home = r2_frag_home(lane);

    const uint e_base = e * 64u + m0;
    const int r0 = min(int(home.y), mc - 1);
    const int r1 = min(int(home.y) + 8, mc - 1);
    const uint sl0 = u_slots[e_base + (uint)r0];
    const uint sl1 = u_slots[e_base + (uint)r1];
    const uint64_t a_off0 = (uint64_t)sl0 * 1024ull + (uint64_t)home.x;
    const uint64_t a_off1 = (uint64_t)sl1 * 1024ull + (uint64_t)home.x;

    const uint rw = tid;
    const uint64_t wrow = (uint64_t)e * 6144ull + n0 + rw;
    device const uint32_t* wbase = Wd + wrow * 256ull; // 1024 / 4 = 256
    device const bfloat*   sbase = Sd + wrow * 16ull;
    device const bfloat*   bbase = Bd + wrow * 16ull;

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    {
        device const uint4* wp = (device const uint4*)(wbase);
        const float sc = (float)sbase[0], bi = (float)bbase[0];
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(Ws[0] + rw * 68u);
        unpack_u8_16_to_bf4(wp[0], sc, bi, dst + 0u);
        unpack_u8_16_to_bf4(wp[1], sc, bi, dst + 4u);
        unpack_u8_16_to_bf4(wp[2], sc, bi, dst + 8u);
        unpack_u8_16_to_bf4(wp[3], sc, bi, dst + 12u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < 16u; ++g) {
        const uint cur = g & 1u;
        const uint nxt = cur ^ 1u;
        uint4 nw0 = uint4(0u), nw1 = uint4(0u), nw2 = uint4(0u), nw3 = uint4(0u);
        float nsc = 0.0f, nbi = 0.0f;
        if (g + 1u < 16u) {
            device const uint4* nwp = (device const uint4*)(wbase + (g + 1u) * 16u);
            nw0 = nwp[0]; nw1 = nwp[1]; nw2 = nwp[2]; nw3 = nwp[3];
            nsc = (float)sbase[g + 1u];
            nbi = (float)bbase[g + 1u];
        }
        device const bfloat* ag = act_in + (uint64_t)g * 64ull;
        #pragma clang loop unroll(full)
        for (int koff = 0; koff < 64; koff += 16) {
            r2_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r2_load_a_dev(pa, ag + koff + a_off0, ag + koff + a_off1);
            mma_op.run(pa, pb, c_acc);
        }
        if (g + 1u < 16u) {
            threadgroup bfloat4* dst = (threadgroup bfloat4*)(Ws[nxt] + rw * 68u);
            unpack_u8_16_to_bf4(nw0, nsc, nbi, dst + 0u);
            unpack_u8_16_to_bf4(nw1, nsc, nbi, dst + 4u);
            unpack_u8_16_to_bf4(nw2, nsc, nbi, dst + 8u);
            unpack_u8_16_to_bf4(nw3, nsc, nbi, dst + 12u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col_base = n0 + sg * 32u + (uint)home.x;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int r = int(home.y) + i * 8;
        if (r < mc) {
            const uint sl = (i == 0) ? sl0 : sl1;
            const float w_sc = (float)u_scores[e_base + (uint)r];
            const uint row_b = sl >> 3;
            const uint s_k   = sl & 7u;
            uint64_t ybase0 = ((uint64_t)row_b * 6144ull + col_base) * 8ull + s_k;
            uint64_t ybase1 = ((uint64_t)row_b * 6144ull + col_base + 16u) * 8ull + s_k;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                yslot[ybase0 + (uint64_t)j * 8ull] = (float)(bfloat)c_acc[i * 4 + j] * w_sc;
                yslot[ybase1 + (uint64_t)j * 8ull] = (float)(bfloat)c_acc[8 + i * 4 + j] * w_sc;
            }
        }
    }
}

// ============================================================================
// 5. Move 37 R3: Split-K BN=32 Double-Buffered MLX8 NAX GEMM (B=13..64 Bridge)
//    - 8 KiB smW[2][32*64] (4 TGs/core!), SK=4 -> 8x higher occupancy on 80C!
// ============================================================================
struct MlxSkParams { uint32_t M, N, K, flags, sk; };

template <int BM>
inline void gemm_mlx8_nax_sk_impl(
    device bfloat* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device float* part, constant MlxSkParams& p,
    threadgroup bfloat* smW_pair, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    uint sp = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sp >= p.sk) return;

    uint kg = p.K >> 6;
    uint g_start = (sp * kg) / p.sk;
    uint g_end   = ((sp + 1u) * kg) / p.sk;
    if (g_start >= g_end) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_pair, extents<int32_t, 64, 32>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_pair + 2048, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 2;
    uint r_loc = tid >> 2;         // 0..31
    uint c_off = (tid & 3u) * 16u; // 0, 16, 32, 48
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint g = g_start; g < g_end; ++g) {
        uint k0 = g << 6;
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 64u + c_off);
        if (valid_r) {
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 2));
            unpack_u8_16_to_bf4(q, sc, bi, dst);
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    uint64_t sp_off = (uint64_t)sp * (uint64_t)p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                part[sp_off + (uint64_t)row * p.N + col] = cC[i];
            }
        }
    }
}

kernel void gemm_mlx8_nax_sk_m16_r3(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* part [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_nax_sk_impl<16>(A, W, S, B_bias, part, p, smW, tgid, tid); }

kernel void gemm_mlx8_nax_sk_m32_r3(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* part [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_nax_sk_impl<32>(A, W, S, B_bias, part, p, smW, tgid, tid); }

kernel void gemm_mlx8_nax_sk_m64_r3(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* part [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_nax_sk_impl<64>(A, W, S, B_bias, part, p, smW, tgid, tid); }

kernel void splitk_reduce_f32_to_bf16_r3(
    device const float* part   [[buffer(0)]],
    device const bfloat* aux   [[buffer(1)]],
    device void* C             [[buffer(2)]],
    constant MlxSkParams& p    [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]]
) {
    uint64_t total = (uint64_t)p.M * p.N;
    uint64_t idx = (uint64_t)gid * 4ull;
    if (idx >= total) return;
    float4 acc = float4(0.0f);
    for (uint sp = 0u; sp < p.sk; ++sp) {
        acc += *(device const float4*)(part + (uint64_t)sp * total + idx);
    }
    if (p.flags & 2u) {
        acc += float4(*(device const bfloat4*)(aux + idx));
    }
    if (p.flags & 1u) {
        *(device bfloat4*)((device bfloat*)C + idx) = bfloat4(acc);
    } else {
        *(device float4*)((device float*)C + idx) = acc;
    }
}

// ============================================================================
// 6. Move 37 R3: Strided BM=192 Direct-Gather MLX8 MoE Prefill + Split Partial
//    - Eliminates ~95% of 2nd-tile DRAM weight spills at B=4414 (c_avg=138)!
//    - Strided 16-row SG assignment (m*64 + sg_m*16) -> 100% load balance for
//      mc<=64 (1 MMA/SG), mc<=128 (2 MMAs/SG), and mc<=192 (3 MMAs/SG)!
// ============================================================================
kernel void moe_pf_sort_192(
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
            uint nt = (c + 191u) / 192u;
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
        tile_m0[my_t0 + ti]  = my_m0 + ti * 192u;
        tile_mc[my_t0 + ti]  = min(192u, my_c - ti * 192u);
    }

    for (uint i = tid; i < total; i += 256u) {
        uint e = indices[i];
        uint dst = atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
        sorted_tok[dst] = i / p.topk;
        inv_pos[i] = dst;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_up_seg192_mlx8(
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
    const uint n_mtiles = num_tgs >> 5;
    if (n_mtiles == 0u) return;
    const uint m_tile_raw = tgid >> 5;
    const uint m_tile = stripe_tile_id(m_tile_raw, n_mtiles);
    const uint n_tile = tgid & 31u;
    const uint e  = tile_exp[m_tile];
    const uint m0 = tile_m0[m_tile];
    const int  mc = (int)tile_mc[m_tile];
    const uint n0 = n_tile * 32u;

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, zero bank conflicts

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tn = 32 * sg_n;
    const int base0 = sg_m * 16;
    const int base1 = 64 + sg_m * 16;
    const int base2 = 128 + sg_m * 16;
    const bool live0 = (base0 < mc);
    const bool live1 = (base1 < mc);
    const bool live2 = (base2 < mc);
    const short2 home = r2_frag_home(lane);

    uint32_t tok00 = sorted_tok[m0 + (uint)min(base0 + home.y, mc - 1)];
    uint32_t tok01 = sorted_tok[m0 + (uint)min(base0 + home.y + 8, mc - 1)];
    uint32_t tok10 = sorted_tok[m0 + (uint)min(base1 + home.y, mc - 1)];
    uint32_t tok11 = sorted_tok[m0 + (uint)min(base1 + home.y + 8, mc - 1)];
    uint32_t tok20 = sorted_tok[m0 + (uint)min(base2 + home.y, mc - 1)];
    uint32_t tok21 = sorted_tok[m0 + (uint)min(base2 + home.y + 8, mc - 1)];

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint goff = ch >> 1;
    const bool is_up = ((rw >> 4) & 1u) != 0u;
    const uint n_loc = ((rw >> 5) * 16u) + (rw & 15u);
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
    auto c2_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; c2_acc[i] = 0.0f; }

    device const bfloat* x00 = x_norm + (uint64_t)tok00 * 6144ull + (uint64_t)home.x;
    device const bfloat* x01 = x_norm + (uint64_t)tok01 * 6144ull + (uint64_t)home.x;
    device const bfloat* x10 = x_norm + (uint64_t)tok10 * 6144ull + (uint64_t)home.x;
    device const bfloat* x11 = x_norm + (uint64_t)tok11 * 6144ull + (uint64_t)home.x;
    device const bfloat* x20 = x_norm + (uint64_t)tok20 * 6144ull + (uint64_t)home.x;
    device const bfloat* x21 = x_norm + (uint64_t)tok21 * 6144ull + (uint64_t)home.x;

    for (uint g = 0u; g < 96u; g += 2u) {
        const uint4 w4_0 = *(device const uint4*)(wbase + g * 16u);
        const uint4 w4_1 = *(device const uint4*)(wbase + g * 16u + 4u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        unpack_u8_16_to_bf4(w4_0, sc, bi, wdst + 0);
        unpack_u8_16_to_bf4(w4_1, sc, bi, wdst + 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    const uint ktot = kbase + (uint)koff;
                    r2_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r2_load_a_dev(pa, x00 + ktot, x01 + ktot);
                    mma_op.run(pa, pb, c0_acc);
                    if (live1) {
                        r2_load_a_dev(pa, x10 + ktot, x11 + ktot);
                        mma_op.run(pa, pb, c1_acc);
                    }
                    if (live2) {
                        r2_load_a_dev(pa, x20 + ktot, x21 + ktot);
                        mma_op.run(pa, pb, c2_acc);
                    }
                }
            }
        }
    }

    const uint col_base = n0 + (uint)sg_n * 16u + (uint)home.x;
    #define STORE_UP_M(LIVE, BASE, ACC) \
        if (LIVE) { \
            for (short i = 0; i < 2; ++i) { \
                const int rr = (BASE) + home.y + i * 8; \
                if (rr < mc) { \
                    bfloat4 o4; \
                    for (short j = 0; j < 4; ++j) { \
                        float gv = (float)(bfloat)ACC[i * 4 + j]; \
                        float uv = (float)(bfloat)ACC[8 + i * 4 + j]; \
                        o4[j] = (bfloat)(silu_f32(gv) * uv); \
                    } \
                    *(device bfloat4*)(act_packed + (uint64_t)(m0 + (uint)rr) * N_LOC + col_base) = o4; \
                } \
            } \
        }
    STORE_UP_M(live0, base0, c0_acc);
    STORE_UP_M(live1, base1, c1_acc);
    STORE_UP_M(live2, base2, c2_acc);
    #undef STORE_UP_M
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_pf_dn_seg192_mlx8(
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
    const uint n_mtiles = num_tgs / 96u;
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
    const int tn = 32 * sg_n;
    const int base0 = sg_m * 16;
    const int base1 = 64 + sg_m * 16;
    const int base2 = 128 + sg_m * 16;
    const bool live0 = (base0 < mc);
    const bool live1 = (base1 < mc);
    const bool live2 = (base2 < mc);
    const short2 home = r2_frag_home(lane);

    device const bfloat* x00 = act_packed + (uint64_t)(m0 + (uint)min(base0 + home.y, mc - 1)) * N_LOC + home.x;
    device const bfloat* x01 = act_packed + (uint64_t)(m0 + (uint)min(base0 + home.y + 8, mc - 1)) * N_LOC + home.x;
    device const bfloat* x10 = act_packed + (uint64_t)(m0 + (uint)min(base1 + home.y, mc - 1)) * N_LOC + home.x;
    device const bfloat* x11 = act_packed + (uint64_t)(m0 + (uint)min(base1 + home.y + 8, mc - 1)) * N_LOC + home.x;
    device const bfloat* x20 = act_packed + (uint64_t)(m0 + (uint)min(base2 + home.y, mc - 1)) * N_LOC + home.x;
    device const bfloat* x21 = act_packed + (uint64_t)(m0 + (uint)min(base2 + home.y + 8, mc - 1)) * N_LOC + home.x;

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
    auto c2_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; c2_acc[i] = 0.0f; }

    for (uint g = 0u; g < 16u; g += 2u) {
        const uint4 w4_0 = *(device const uint4*)(wbase + g * 16u);
        const uint4 w4_1 = *(device const uint4*)(wbase + g * 16u + 4u);
        const float sc = (float)sbase[g], bi = (float)bbase[g];
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        unpack_u8_16_to_bf4(w4_0, sc, bi, wdst + 0);
        unpack_u8_16_to_bf4(w4_1, sc, bi, wdst + 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live0) {
            const uint kbase = g * 64u;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    const uint ktot = kbase + (uint)koff;
                    r2_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r2_load_a_dev(pa, x00 + ktot, x01 + ktot);
                    mma_op.run(pa, pb, c0_acc);
                    if (live1) {
                        r2_load_a_dev(pa, x10 + ktot, x11 + ktot);
                        mma_op.run(pa, pb, c1_acc);
                    }
                    if (live2) {
                        r2_load_a_dev(pa, x20 + ktot, x21 + ktot);
                        mma_op.run(pa, pb, c2_acc);
                    }
                }
            }
        }
    }

    const uint col0 = h0 + (uint)tn + (uint)home.x;
    const uint col1 = col0 + 16u;
    #define STORE_DN_M(LIVE, BASE, ACC) \
        if (LIVE) { \
            for (short i = 0; i < 2; ++i) { \
                const int rr = (BASE) + home.y + i * 8; \
                if (rr < mc) { \
                    device bfloat* yrow = y_packed + (uint64_t)(m0 + (uint)rr) * 6144ull; \
                    *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)ACC[i*4+0], (bfloat)ACC[i*4+1], (bfloat)ACC[i*4+2], (bfloat)ACC[i*4+3]); \
                    *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)ACC[8+i*4+0], (bfloat)ACC[8+i*4+1], (bfloat)ACC[8+i*4+2], (bfloat)ACC[8+i*4+3]); \
                } \
            } \
        }
    STORE_DN_M(live0, base0, c0_acc);
    STORE_DN_M(live1, base1, c1_acc);
    STORE_DN_M(live2, base2, c2_acc);
    #undef STORE_DN_M
}

struct MoeSplitPartialCombParams { uint32_t R, H, B0; };
kernel void moe_pf_combine_partial_split(
    device const bfloat* y_packed  [[buffer(0)]],
    device const uint32_t* inv_pos [[buffer(1)]],
    device const bfloat* scores    [[buffer(2)]],
    device const bfloat* sh_out    [[buffer(3)]],
    device bfloat* partial_out0    [[buffer(4)]], // [B0, H] -> rdma_send_gpu[0]
    device bfloat* partial_out1    [[buffer(5)]], // [B1, H] -> rdma_send_gpu[1]
    constant MoeSplitPartialCombParams& p [[buffer(6)]],
    uint r                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    if (r >= p.R) return;
    uint base_slot = r * 8u;
    uint H8 = p.H >> 3;
    device ulong2* po = (r < p.B0)
        ? (device ulong2*)(partial_out0 + (uint64_t)r * p.H)
        : (device ulong2*)(partial_out1 + (uint64_t)(r - p.B0) * p.H);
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
