// Lab 8.1 — RMSNorm, LayerNorm and the fused residual add
//
// FP16 activations, FP32 arithmetic, one row per token. Prints, for a prefill-sized and a
// decode-sized batch:
//
//   rms two-pass    one block per row; pass 1 sums squares, pass 2 re-reads the row to normalize
//   rms registers   one block per row; each thread loads its 16-byte chunks once and keeps them
//   add, then rms   the usual pair: residual add kernel, then RMSNorm
//   fused add+rms   one kernel: r = x + h, write r (the residual stream) and RMSNorm(r)
//
// "GB/s" counts only the minimum traffic of each kernel, so it says how close it gets to a
// perfect one. Then LayerNorm two ways on data with a large mean, to show why the one-pass
// variance formula is not used.
//
// Build & run:  nvcc -O2 -arch=native norms.cu -o norms && ./norms
#include <cmath>
#include "../common.cuh"

constexpr int D = 4096;               // hidden size (Llama-2-7B)
constexpr int THREADS = 256;
constexpr int VEC = 8;                // halves per 16-byte load
constexpr int PER_T = D / (THREADS * VEC);   // 16-byte chunks per thread: 2
constexpr float EPS = 1e-6f;
constexpr unsigned FULL = 0xffffffffu;

__device__ float warp_sum(float v) { for (int o = 16; o > 0; o /= 2) v += __shfl_xor_sync(FULL, v, o); return v; }

// Sum over the block; every thread gets the result.
__device__ float block_sum(float v) {
    __shared__ float tmp[THREADS / 32];
    v = warp_sum(v);
    __syncthreads();
    if (threadIdx.x % 32 == 0) tmp[threadIdx.x / 32] = v;
    __syncthreads();
    int lane = threadIdx.x % 32;
    v = lane < THREADS / 32 ? tmp[lane] : 0.0f;              // every warp re-reduces the partials
    return warp_sum(v);
}

// 16 bytes = 8 halves, loaded and stored with one instruction each.
struct alignas(16) H8 { __half2 h[4]; };

// ---- RMSNorm, two passes over global memory -------------------------------------------------
__global__ void rms_two_pass(const __half* x, const __half* w, __half* y) {
    const __half* row = x + (size_t)blockIdx.x * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += THREADS) { float v = __half2float(row[i]); ss += v * v; }
    float inv = rsqrtf(block_sum(ss) / D + EPS);
    for (int i = threadIdx.x; i < D; i += THREADS)          // reads the row again
        y[(size_t)blockIdx.x * D + i] = __float2half(__half2float(row[i]) * inv * __half2float(w[i]));
}

// ---- RMSNorm, row held in registers ---------------------------------------------------------
__global__ void rms_registers(const __half* x, const __half* w, __half* y) {
    const H8* row = reinterpret_cast<const H8*>(x + (size_t)blockIdx.x * D);
    H8 v[PER_T];
    float ss = 0.0f;
    #pragma unroll
    for (int c = 0; c < PER_T; c++) {
        v[c] = row[threadIdx.x + c * THREADS];               // consecutive threads, consecutive 16 B
        #pragma unroll
        for (int k = 0; k < 4; k++) { float2 f = __half22float2(v[c].h[k]); ss += f.x * f.x + f.y * f.y; }
    }
    float inv = rsqrtf(block_sum(ss) / D + EPS);
    const H8* wv = reinterpret_cast<const H8*>(w);
    H8* out = reinterpret_cast<H8*>(y + (size_t)blockIdx.x * D);
    #pragma unroll
    for (int c = 0; c < PER_T; c++) {
        H8 g = wv[threadIdx.x + c * THREADS], o;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 f = __half22float2(v[c].h[k]), gw = __half22float2(g.h[k]);
            o.h[k] = __floats2half2_rn(f.x * inv * gw.x, f.y * inv * gw.y);
        }
        out[threadIdx.x + c * THREADS] = o;
    }
}

// ---- residual add on its own ----------------------------------------------------------------
__global__ void add_kernel(__half* x, const __half* h, size_t n8) {
    size_t i = blockIdx.x * (size_t)THREADS + threadIdx.x;
    if (i >= n8) return;
    H8 a = reinterpret_cast<H8*>(x)[i], b = reinterpret_cast<const H8*>(h)[i];
    #pragma unroll
    for (int k = 0; k < 4; k++) a.h[k] = __hadd2(a.h[k], b.h[k]);
    reinterpret_cast<H8*>(x)[i] = a;
}

// ---- fused: x += h; y = RMSNorm(x) ----------------------------------------------------------
__global__ void add_rms_fused(__half* x, const __half* h, const __half* w, __half* y) {
    size_t base = (size_t)blockIdx.x * D / VEC;
    H8* xr = reinterpret_cast<H8*>(x) + base;
    const H8* hr = reinterpret_cast<const H8*>(h) + base;
    H8 v[PER_T];
    float ss = 0.0f;
    #pragma unroll
    for (int c = 0; c < PER_T; c++) {
        int i = threadIdx.x + c * THREADS;
        H8 a = xr[i], b = hr[i];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            a.h[k] = __hadd2(a.h[k], b.h[k]);                // same rounding as add_kernel
            float2 f = __half22float2(a.h[k]); ss += f.x * f.x + f.y * f.y;
        }
        v[c] = a;
        xr[i] = a;                                           // the residual stream, updated in place
    }
    float inv = rsqrtf(block_sum(ss) / D + EPS);
    const H8* wv = reinterpret_cast<const H8*>(w);
    H8* out = reinterpret_cast<H8*>(y) + base;
    #pragma unroll
    for (int c = 0; c < PER_T; c++) {
        H8 g = wv[threadIdx.x + c * THREADS], o;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 f = __half22float2(v[c].h[k]), gw = __half22float2(g.h[k]);
            o.h[k] = __floats2half2_rn(f.x * inv * gw.x, f.y * inv * gw.y);
        }
        out[threadIdx.x + c * THREADS] = o;
    }
}

// ---- LayerNorm: one-pass E[x^2] - E[x]^2, or two passes over registers -------------------------
template <bool ONE_PASS>
__global__ void layernorm(const __half* x, const __half* w, const __half* b, __half* y) {
    const H8* row = reinterpret_cast<const H8*>(x + (size_t)blockIdx.x * D);
    float f[PER_T * VEC];
    float s = 0.0f, ss = 0.0f;
    #pragma unroll
    for (int c = 0; c < PER_T; c++) {
        H8 v = row[threadIdx.x + c * THREADS];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 p = __half22float2(v.h[k]);
            f[c * VEC + 2 * k] = p.x; f[c * VEC + 2 * k + 1] = p.y;
            s += p.x + p.y; ss += p.x * p.x + p.y * p.y;
        }
    }
    float mean = block_sum(s) / D, var;
    if (ONE_PASS) {
        var = block_sum(ss) / D - mean * mean;               // cancels badly when mean^2 >> var
    } else {
        float d2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < PER_T * VEC; i++) { float d = f[i] - mean; d2 += d * d; }
        var = block_sum(d2) / D;                             // second pass, but over registers
    }
    float inv = rsqrtf(fmaxf(var, 0.0f) + EPS);
    #pragma unroll
    for (int c = 0; c < PER_T; c++)
        #pragma unroll
        for (int k = 0; k < VEC; k++) {
            int col = (threadIdx.x + c * THREADS) * VEC + k;
            y[(size_t)blockIdx.x * D + col] = __float2half((f[c * VEC + k] - mean) * inv * __half2float(w[col]) + __half2float(b[col]));
        }
}

// ---- CPU references (double) on a few rows ------------------------------------------------------
std::vector<float> rms_ref(const std::vector<float>& x, const std::vector<float>& w, int rows) {
    std::vector<float> y((size_t)rows * D);
    for (int r = 0; r < rows; r++) {
        double ss = 0;
        for (int i = 0; i < D; i++) ss += (double)x[(size_t)r * D + i] * x[(size_t)r * D + i];
        double inv = 1.0 / std::sqrt(ss / D + EPS);
        for (int i = 0; i < D; i++) y[(size_t)r * D + i] = float(x[(size_t)r * D + i] * inv * w[i]);
    }
    return y;
}
std::vector<float> ln_ref(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b, int rows) {
    std::vector<float> y((size_t)rows * D);
    for (int r = 0; r < rows; r++) {
        double m = 0, v = 0;
        for (int i = 0; i < D; i++) m += x[(size_t)r * D + i];
        m /= D;
        for (int i = 0; i < D; i++) { double d = x[(size_t)r * D + i] - m; v += d * d; }
        double inv = 1.0 / std::sqrt(v / D + EPS);
        for (int i = 0; i < D; i++) y[(size_t)r * D + i] = float((x[(size_t)r * D + i] - m) * inv * w[i] + b[i]);
    }
    return y;
}
std::vector<float> head(const std::vector<float>& v, int rows) { return std::vector<float>(v.begin(), v.begin() + (size_t)rows * D); }

void run(int rows, const char* label) {
    const size_t n = (size_t)rows * D, bytes = n * sizeof(__half);
    __half *x = random_half(n, 1), *h = random_half(n, 2, 0.5f), *w = random_half(D, 3, 0.2f, 1.0f);
    __half *y = zeros_half(n), *x0 = zeros_half(n);
    CUDA_CHECK(cudaMemcpy(x0, x, bytes, cudaMemcpyDeviceToDevice));
    const int check = std::min(rows, 64);
    auto wf = to_host(w, D);

    std::printf("\n%s: %d rows x %d, FP16 (%.1f MB per activation)\n", label, rows, D, bytes / 1e6);
    std::printf("  %-16s %9s %9s %8s %10s\n", "kernel", "us/call", "GB/s", "of peak", "max error");
    const double peak = peak_bandwidth_gbs();
    auto report = [&](const char* name, double us, double moved, float err) {
        if (std::isnan(err)) std::printf("  %-16s %9.1f %9.1f %7.0f%% %10s\n", name, us, gbs(moved, us), 100 * gbs(moved, us) / peak, "-");
        else std::printf("  %-16s %9.1f %9.1f %7.0f%% %10.1e\n", name, us, gbs(moved, us), 100 * gbs(moved, us) / peak, err);
    };

    // RMSNorm alone: reads x, writes y (the weight vector is 8 KB and stays in cache)
    auto ref = rms_ref(head(to_host(x, n), check), wf, check);
    rms_two_pass<<<rows, THREADS>>>(x, w, y); CUDA_CHECK_LAUNCH();
    float e1 = max_abs_diff(head(to_host(y, n), check), ref);
    report("rms two-pass", us_per_call([&] { rms_two_pass<<<rows, THREADS>>>(x, w, y); }), 2.0 * bytes, e1);
    rms_registers<<<rows, THREADS>>>(x, w, y); CUDA_CHECK_LAUNCH();
    float e2 = max_abs_diff(head(to_host(y, n), check), ref);
    report("rms registers", us_per_call([&] { rms_registers<<<rows, THREADS>>>(x, w, y); }), 2.0 * bytes, e2);

    // add then RMSNorm vs fused. Both update x, so restore it before each timed run's check.
    const unsigned add_blocks = unsigned((n / VEC + THREADS - 1) / THREADS);
    auto unfused = [&] { add_kernel<<<add_blocks, THREADS>>>(x, h, n / VEC); rms_registers<<<rows, THREADS>>>(x, w, y); };
    auto fused = [&] { add_rms_fused<<<rows, THREADS>>>(x, h, w, y); };
    unfused(); CUDA_CHECK_LAUNCH();
    auto xa = to_host(x, n), ya = to_host(y, n);
    CUDA_CHECK(cudaMemcpy(x, x0, bytes, cudaMemcpyDeviceToDevice));
    fused(); CUDA_CHECK_LAUNCH();
    float ef = std::max(max_abs_diff(to_host(x, n), xa), max_abs_diff(to_host(y, n), ya));
    double tu = us_per_call(unfused), tf = us_per_call(fused);
    report("add, then rms", tu, 5.0 * bytes, NAN);            // add: read x, h, write x; rms: read x, write y (the reference)
    report("fused add+rms", tf, 4.0 * bytes, ef);             // read x, h; write x, y
    std::printf("  fused vs unfused: %.2fx faster  (max |fused - unfused| = %.1e)\n", tu / tf, ef);
    cudaFree(x); cudaFree(h); cudaFree(w); cudaFree(y); cudaFree(x0);
}

void layernorm_precision() {
    const int rows = 256;
    const size_t n = (size_t)rows * D;
    std::printf("\nLayerNorm on rows with mean 300 and spread 1 (%d rows x %d):\n", rows, D);
    __half *x = random_half(n, 4, 1.0f, 300.0f), *w = random_half(D, 5, 0.2f, 1.0f), *b = random_half(D, 6, 0.1f), *y = zeros_half(n);
    auto ref = ln_ref(to_host(x, n), to_host(w, D), to_host(b, D), rows);
    layernorm<true><<<rows, THREADS>>>(x, w, b, y); CUDA_CHECK_LAUNCH();
    std::printf("  one-pass  E[x^2] - E[x]^2     max error %.3f\n", max_abs_diff(to_host(y, n), ref));
    layernorm<false><<<rows, THREADS>>>(x, w, b, y); CUDA_CHECK_LAUNCH();
    std::printf("  two-pass  E[(x - mean)^2]     max error %.3f\n", max_abs_diff(to_host(y, n), ref));
    cudaFree(x); cudaFree(w); cudaFree(b); cudaFree(y);
}

int main() {
    print_device();
    std::printf("peak DRAM bandwidth (from clocks): %.0f GB/s\n", peak_bandwidth_gbs());
    run(4096, "prefill");
    run(8, "decode");
    layernorm_precision();
}
