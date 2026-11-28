// Shared helpers for the Module 8 labs: the Module 7 helpers (and through them, Modules 4-6),
// plus FP16 buffers and a timer for kernels too short to time one at a time.
//
// Transformer kernels store activations in FP16 and do their arithmetic in FP32, so most
// helpers here move between the two.
#pragma once
#include <cuda_fp16.h>
#include <algorithm>
#include <vector>
#include "../m07/common.cuh"

// A device buffer of n halves filled with offset + scale * uniform[-1, 1).
inline __half* random_half(size_t n, unsigned seed, float scale = 1.0f, float offset = 0.0f) {
    std::vector<__half> h(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    for (auto& v : h) v = __float2half(offset + scale * U(rng));
    __half* d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
    return d;
}

inline __half* zeros_half(size_t n) {
    __half* d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d, 0, n * sizeof(__half)));
    return d;
}

// Copy n halves from the device into a host vector of floats.
inline std::vector<float> to_host(const __half* d, size_t n) {
    std::vector<__half> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> f(n);
    for (size_t i = 0; i < n; i++) f[i] = __half2float(h[i]);
    return f;
}

inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); i++) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

// Microseconds per call of fn(), launched `iters` times back to back: what a model pays per call,
// including the launch, when the GPU is fed faster than it drains. Median of 7 windows.
template <class F>
double us_per_call(F fn, int iters = 200) {
    for (int i = 0; i < 20; i++) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    double w[7];
    GpuTimer timer;
    for (auto& x : w) {
        timer.start();
        for (int i = 0; i < iters; i++) fn();
        x = 1e3 * timer.stop_ms() / iters;
    }
    std::sort(w, w + 7);
    return w[3];
}

// Effective bandwidth in GB/s for `bytes` moved in `us` microseconds.
inline double gbs(double bytes, double us) { return bytes / (us * 1e3); }
