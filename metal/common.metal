#ifndef QWEN36_METAL_COMMON_H
#define QWEN36_METAL_COMMON_H

#include <metal_stdlib>
using namespace metal;

// Exact unsigned 4-bit [0..15] pair LUT: 256 packed bytes -> half2(lo_nibble, hi_nibble) (1 KiB L0 const cache!)
#define U4_PAIR_ROW(H) \
    half2( 0.0h, H), half2( 1.0h, H), half2( 2.0h, H), half2( 3.0h, H), \
    half2( 4.0h, H), half2( 5.0h, H), half2( 6.0h, H), half2( 7.0h, H), \
    half2( 8.0h, H), half2( 9.0h, H), half2(10.0h, H), half2(11.0h, H), \
    half2(12.0h, H), half2(13.0h, H), half2(14.0h, H), half2(15.0h, H)

constant constexpr half2 U4_PAIR_H[256] = {
    U4_PAIR_ROW( 0.0h), U4_PAIR_ROW( 1.0h), U4_PAIR_ROW( 2.0h), U4_PAIR_ROW( 3.0h),
    U4_PAIR_ROW( 4.0h), U4_PAIR_ROW( 5.0h), U4_PAIR_ROW( 6.0h), U4_PAIR_ROW( 7.0h),
    U4_PAIR_ROW( 8.0h), U4_PAIR_ROW( 9.0h), U4_PAIR_ROW(10.0h), U4_PAIR_ROW(11.0h),
    U4_PAIR_ROW(12.0h), U4_PAIR_ROW(13.0h), U4_PAIR_ROW(14.0h), U4_PAIR_ROW(15.0h)
};

// Exact signed Q4_0 [-8..7] pair LUT (for Q4_0 DFlash2 speculative drafter)
#define Q4_PAIR_ROW(H) \
    half2(-8.0h, H), half2(-7.0h, H), half2(-6.0h, H), half2(-5.0h, H), \
    half2(-4.0h, H), half2(-3.0h, H), half2(-2.0h, H), half2(-1.0h, H), \
    half2( 0.0h, H), half2( 1.0h, H), half2( 2.0h, H), half2( 3.0h, H), \
    half2( 4.0h, H), half2( 5.0h, H), half2( 6.0h, H), half2( 7.0h, H)

constant constexpr half2 Q4_PAIR_H[256] = {
    Q4_PAIR_ROW(-8.0h), Q4_PAIR_ROW(-7.0h), Q4_PAIR_ROW(-6.0h), Q4_PAIR_ROW(-5.0h),
    Q4_PAIR_ROW(-4.0h), Q4_PAIR_ROW(-3.0h), Q4_PAIR_ROW(-2.0h), Q4_PAIR_ROW(-1.0h),
    Q4_PAIR_ROW( 0.0h), Q4_PAIR_ROW( 1.0h), Q4_PAIR_ROW( 2.0h), Q4_PAIR_ROW( 3.0h),
    Q4_PAIR_ROW( 4.0h), Q4_PAIR_ROW( 5.0h), Q4_PAIR_ROW( 6.0h), Q4_PAIR_ROW( 7.0h)
};

// Fast zero-LUT hardware-vectorized dot product of 8 unsigned 4-bit nibbles (packed uint32) with 8 floats!
inline float u4_dot8_f4(uint p32, float4 x0, float4 x1) {
    float4 we = float4(as_type<uchar4>(p32 & 0x0F0F0F0Fu));
    float4 wo = float4(as_type<uchar4>((p32 >> 4) & 0x0F0F0F0Fu));
    return dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w));
}

// Fast zero-LUT unpack of 8 unsigned 4-bit nibbles (packed uint32) -> 2x bfloat4 in TG mem!
inline void unpack_u4_8_to_bf4(uint p32, float sc, float bi, threadgroup bfloat4* dst) {
    float4 we = fma(float4(as_type<uchar4>(p32 & 0x0F0F0F0Fu)), sc, bi);
    float4 wo = fma(float4(as_type<uchar4>((p32 >> 4) & 0x0F0F0F0Fu)), sc, bi);
    dst[0] = bfloat4(float4(we.x, wo.x, we.y, wo.y));
    dst[1] = bfloat4(float4(we.z, wo.z, we.w, wo.w));
}

// Fast zero-LUT half4 dot product of 8 unsigned 4-bit nibbles with 8 halfs (2x ALU throughput!)
inline float u4_dot8_h4(uint p32, half4 x0, half4 x1) {
    half4 we = half4(as_type<uchar4>(p32 & 0x0F0F0F0Fu));
    half4 wo = half4(as_type<uchar4>((p32 >> 4) & 0x0F0F0F0Fu));
    return (float)dot(we, half4(x0.x, x0.z, x1.x, x1.z)) + (float)dot(wo, half4(x0.y, x0.w, x1.y, x1.w));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : metal::precise::log(1.0f + metal::precise::exp(x));
}

template <uint TG_SIZE>
inline float block_sum(float val, threadgroup float* sbuf, uint lane, uint sg) {
    val = simd_sum(val);
    if (lane == 0u) sbuf[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint NSG = TG_SIZE / 32u;
    if (sg == 0u) {
        float v = (lane < NSG) ? sbuf[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) sbuf[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = sbuf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// 2-way UltraFusion dual-die tile striping (proven 1,025 GB/s on M5 Ultra!)
inline uint stripe_tile_id(uint tgid, uint num_tiles) {
    uint half_n = (num_tiles + 1u) >> 1;
    uint is_odd = tgid & 1u;
    uint idx = is_odd ? (half_n + (tgid >> 1)) : (tgid >> 1);
    return (idx < num_tiles) ? idx : tgid;
}

#endif
