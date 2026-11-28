// Lab 8.3 — The SwiGLU MLP block
//
//   y = (SiLU(x Wg) * (x Wu)) Wd       x: M x d, Wg and Wu: d x H, Wd: H x d, all FP16
//
// with d = 2048 and H = 5632 (8/3 d, rounded up to a multiple of 256, see 7.5). Three versions:
//
//   v1  3 GEMMs, SiLU and the multiply as two element-wise kernels (what F.silu(g) * u runs)
//   v2  3 GEMMs, one fused SiLU*mul kernel
//   v3  gate and up as ONE GEMM against [Wg | Wu] (d x 2H), fused SiLU*mul, then the down GEMM
//
// at M = 2048 tokens (prefill) down to M = 1 (decode). Prefill is reported in TFLOP/s; decode,
// which has to read all 69 MB of weights per call, in GB/s of weights.
//
// Build & run:  nvcc -O2 -arch=native -DUSE_CUBLAS swiglu.cu -o swiglu -lcublas && ./swiglu
#include <cmath>
#include "../common.cuh"

constexpr int D = 2048, H = 5632;

// Row-major C[M x N] = A[M x K] * B[K x N] in FP16 with FP32 accumulation (same trick as 6.1:
// ask column-major cuBLAS for C^T = B^T A^T). ldb is B's row stride, so a column slice of a wider
// matrix works too.
void hgemm(cublasHandle_t h, int M, int N, int K, const __half* A, const __half* B, int ldb, __half* C, int ldc) {
    const float one = 1.0f, zero = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, CUDA_R_16F, ldb, A, CUDA_R_16F, K,
                              &zero, C, CUDA_R_16F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

__device__ float silu(float g) { return g / (1.0f + __expf(-g)); }

__global__ void silu_kernel(__half* g, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) g[i] = __float2half(silu(__half2float(g[i])));
}
__global__ void mul_kernel(__half* a, const __half* b, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) a[i] = __hmul(a[i], b[i]);
}
// a[m, j] = SiLU(g[m, j]) * u[m, j]. g and u are rows of length H with row strides ldg (so the
// same kernel reads either two separate buffers or the two halves of one M x 2H buffer).
__global__ void silu_mul(const __half* g, const __half* u, int ld, __half* a, int M) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)M * H) return;
    size_t m = i / H, j = i % H;
    a[i] = __float2half(silu(__half2float(g[m * ld + j])) * __half2float(u[m * ld + j]));
}

struct Bufs { __half *x, *wg, *wu, *wgu, *wd, *g, *u, *gu, *a, *y; };

void v1(cublasHandle_t h, const Bufs& b, int M) {
    size_t n = (size_t)M * H; unsigned blocks = unsigned((n + 255) / 256);
    hgemm(h, M, H, D, b.x, b.wg, H, b.g, H);
    hgemm(h, M, H, D, b.x, b.wu, H, b.u, H);
    silu_kernel<<<blocks, 256>>>(b.g, n);
    mul_kernel<<<blocks, 256>>>(b.g, b.u, n);
    hgemm(h, M, D, H, b.g, b.wd, D, b.y, D);
}
void v2(cublasHandle_t h, const Bufs& b, int M) {
    size_t n = (size_t)M * H;
    hgemm(h, M, H, D, b.x, b.wg, H, b.g, H);
    hgemm(h, M, H, D, b.x, b.wu, H, b.u, H);
    silu_mul<<<unsigned((n + 255) / 256), 256>>>(b.g, b.u, H, b.a, M);
    hgemm(h, M, D, H, b.a, b.wd, D, b.y, D);
}
void v3(cublasHandle_t h, const Bufs& b, int M) {
    size_t n = (size_t)M * H;
    hgemm(h, M, 2 * H, D, b.x, b.wgu, 2 * H, b.gu, 2 * H);     // one GEMM, output [g | u] per row
    silu_mul<<<unsigned((n + 255) / 256), 256>>>(b.gu, b.gu + H, 2 * H, b.a, M);
    hgemm(h, M, D, H, b.a, b.wd, D, b.y, D);
}

// Double-precision reference for the first `rows` rows.
std::vector<float> reference(const std::vector<float>& x, const std::vector<float>& wg, const std::vector<float>& wu,
                             const std::vector<float>& wd, int rows) {
    std::vector<float> y((size_t)rows * D);
    std::vector<double> a(H);
    for (int m = 0; m < rows; m++) {
        for (int j = 0; j < H; j++) {
            double g = 0, u = 0;
            for (int k = 0; k < D; k++) { g += (double)x[(size_t)m * D + k] * wg[(size_t)k * H + j]; u += (double)x[(size_t)m * D + k] * wu[(size_t)k * H + j]; }
            a[j] = g / (1 + std::exp(-g)) * u;
        }
        for (int n = 0; n < D; n++) { double s = 0; for (int j = 0; j < H; j++) s += a[j] * wd[(size_t)j * D + n]; y[(size_t)m * D + n] = float(s); }
    }
    return y;
}

int main() {
    print_device();
    cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    const int MAXM = 2048;
    const float ws = 1.0f / std::sqrt(float(D));
    Bufs b;
    b.x = random_half((size_t)MAXM * D, 1);
    b.wg = random_half((size_t)D * H, 2, ws);
    b.wu = random_half((size_t)D * H, 3, ws);
    b.wd = random_half((size_t)H * D, 4, 1.0f / std::sqrt(float(H)));
    // [Wg | Wu]: row k holds Wg's row k, then Wu's row k
    CUDA_CHECK(cudaMalloc(&b.wgu, (size_t)D * 2 * H * 2));
    CUDA_CHECK(cudaMemcpy2D(b.wgu, 2 * H * 2, b.wg, H * 2, H * 2, D, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy2D(b.wgu + H, 2 * H * 2, b.wu, H * 2, H * 2, D, cudaMemcpyDeviceToDevice));
    b.g = zeros_half((size_t)MAXM * H); b.u = zeros_half((size_t)MAXM * H); b.a = zeros_half((size_t)MAXM * H);
    b.gu = zeros_half((size_t)MAXM * 2 * H); b.y = zeros_half((size_t)MAXM * D);

    // correctness: 4 rows against a double-precision reference
    const int R = 4;
    auto ref = reference(to_host(b.x, (size_t)R * D), to_host(b.wg, (size_t)D * H), to_host(b.wu, (size_t)D * H), to_host(b.wd, (size_t)H * D), R);
    std::printf("max |y - reference| on %d rows (y is ~0.1-1):", R);
    for (int v = 1; v <= 3; v++) {
        if (v == 1) v1(h, b, R); else if (v == 2) v2(h, b, R); else v3(h, b, R);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::printf("  v%d %.1e", v, max_abs_diff(to_host(b.y, (size_t)R * D), ref));
    }
    std::printf("\n");

    const double wbytes = 3.0 * D * H * 2;
    std::printf("\nd = %d, H = %d, FP16 weights: %.1f MB; minimum weight-read time at peak bandwidth: %.0f us\n",
                D, H, wbytes / 1e6, wbytes / (peak_bandwidth_gbs() * 1e3));
    std::printf("  %-6s %-40s %10s %10s %10s\n", "M", "version", "us/call", "TFLOP/s", "weight GB/s");
    const char* names[] = {"", "v1 3 GEMMs + SiLU kernel + mul kernel", "v2 3 GEMMs + fused SiLU*mul", "v3 [Wg|Wu] GEMM + fused SiLU*mul + down"};
    for (int M : {2048, 256, 64, 16, 1}) {
        double flop = 2.0 * M * D * H * 3;
        double t[4];
        for (int v = 1; v <= 3; v++) {
            t[v] = us_per_call([&] { if (v == 1) v1(h, b, M); else if (v == 2) v2(h, b, M); else v3(h, b, M); }, M > 16 ? 20 : 200);
            std::printf("  %-6d %-40s %10.1f %10.2f %10.1f\n", M, names[v], t[v], flop / (t[v] * 1e6), gbs(wbytes, t[v]));
        }
        std::printf("  %-6s v1 -> v3: %.2fx\n", "", t[1] / t[3]);
    }
    CUDA_CHECK_LAUNCH();
    cublasDestroy(h);
}
