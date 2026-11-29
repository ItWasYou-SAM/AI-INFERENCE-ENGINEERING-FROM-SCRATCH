// Shared helpers for the Module 9 CUDA labs: the Module 8 helpers (FP16 buffers, us_per_call,
// and through them Modules 4-7).
#pragma once
#include "../m08/common.cuh"

constexpr unsigned FULL_MASK = 0xffffffffu;
__device__ inline float warp_sum(float v) { for (int o = 16; o > 0; o /= 2) v += __shfl_xor_sync(FULL_MASK, v, o); return v; }

// 4 consecutive halves (8 bytes) as floats
__device__ inline void load4(const __half* p, float f[4]) {
    float2 raw = *reinterpret_cast<const float2*>(p);
    float2 a = __half22float2(*reinterpret_cast<__half2*>(&raw.x)), b = __half22float2(*reinterpret_cast<__half2*>(&raw.y));
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
}
