// Lab 8.8 — Fused QKV + RoPE + KV-cache update
//
// One decode step of one attention layer, Llama-2-7B shape (d = 4096, 32 heads x 128), for a batch
// of B sequences, each at its own position. After the QKV projection (one GEMM against the fused
// [Wq | Wk | Wv] weight, giving qkv: B x 3d), the step must:
//
//   rotate q with RoPE                 -> q_out [B, heads, 128], what attention reads
//   rotate k with RoPE, write it into the K cache at that sequence's position
//   write v into the V cache at that position
//
//   unfused   rope(q), rope(k) into a temporary, copy k into the cache, copy v into the cache: 4 kernels
//   fused     one kernel does all of it, reading each qkv value once
//
// Both use the same precomputed cos/sin table (8.2). The QKV GEMM is timed too, for scale.
//
// Build & run:  nvcc -O2 -arch=native -DUSE_CUBLAS fused_qkv.cu -o fused_qkv -lcublas && ./fused_qkv
#include <cmath>
#include "../common.cuh"

constexpr int D = 4096, HEADS = 32, HD = 128, HALF = HD / 2, MAXL = 1024;   // cache slots per sequence

// thread i -> (b, h, pair); src points at the head's 128 values, dst likewise
__device__ void rotate(const __half* src, __half* dst, float2 cs, int pair) {
    float a = __half2float(src[pair]), b = __half2float(src[pair + HALF]);
    dst[pair] = __float2half(a * cs.x - b * cs.y);
    dst[pair + HALF] = __float2half(a * cs.y + b * cs.x);
}

// ---- unfused: four kernels -------------------------------------------------------------------------
// rope over one third of qkv (part 0 = q, 1 = k), into a contiguous [B, heads, 128] output
__global__ void rope_part(const __half* qkv, int part, const int* pos, const float2* table, __half* out, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * HEADS * HALF) return;
    int pair = i % HALF, bh = i / HALF, b = bh / HEADS, h = bh % HEADS;
    rotate(qkv + (size_t)b * 3 * D + part * D + h * HD, out + (size_t)bh * HD, table[pos[b] * HALF + pair], pair);
}
// copy [B, heads, 128] (row stride `ld` between sequences) into cache[b, h, pos[b], :]
__global__ void cache_write(const __half* src, int ld, const int* pos, __half* cache, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * HEADS * HD) return;
    int c = i % HD, bh = i / HD, b = bh / HEADS, h = bh % HEADS;
    cache[(((size_t)b * HEADS + h) * MAXL + pos[b]) * HD + c] = src[(size_t)b * ld + h * HD + c];
}

// ---- fused: one kernel ------------------------------------------------------------------------------
__global__ void qkv_rope_cache(const __half* qkv, const int* pos, const float2* table, __half* q_out,
                               __half* kc, __half* vc, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * HEADS * HALF) return;
    int pair = i % HALF, bh = i / HALF, b = bh / HEADS, h = bh % HEADS, p = pos[b];
    float2 cs = table[p * HALF + pair];
    const __half* row = qkv + (size_t)b * 3 * D + h * HD;
    size_t slot = (((size_t)b * HEADS + h) * MAXL + p) * HD;
    rotate(row, q_out + (size_t)bh * HD, cs, pair);                 // q
    rotate(row + D, kc + slot, cs, pair);                           // k, straight into the cache
    vc[slot + pair] = row[2 * D + pair];                            // v
    vc[slot + pair + HALF] = row[2 * D + pair + HALF];
}

template <class T>
T* upload(const std::vector<T>& h) {
    T* d;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

int main() {
    print_device();
    cublasHandle_t hb;
    CUBLAS_CHECK(cublasCreate(&hb));
    std::vector<float2> tab((size_t)MAXL * HALF);
    for (int p = 0; p < MAXL; p++)
        for (int i = 0; i < HALF; i++) {
            double a = p * std::pow(10000.0, -2.0 * i / HD);
            tab[(size_t)p * HALF + i] = make_float2(float(std::cos(a)), float(std::sin(a)));
        }
    float2* table = upload(tab);
    const int MAXB = 64;
    __half* w = random_half((size_t)D * 3 * D, 1, 1.0f / 64);       // [Wq | Wk | Wv], 100 MB
    __half* x = random_half((size_t)MAXB * D, 2);
    __half* qkv = zeros_half((size_t)MAXB * 3 * D);
    __half *q1 = zeros_half((size_t)MAXB * D), *q2 = zeros_half((size_t)MAXB * D), *ktmp = zeros_half((size_t)MAXB * D);

    std::printf("\nOne decode step of one layer: d = %d, %d heads x %d, KV cache up to %d tokens per sequence\n", D, HEADS, HD, MAXL);
    std::printf("  %4s %12s %14s %13s %10s %18s\n", "B", "QKV GEMM us", "4 kernels us", "fused us", "saved us", "saved, 32 layers");
    for (int B : {1, 8, 32, 64}) {
        const size_t nc = (size_t)B * HEADS * MAXL * HD;
        __half *k1 = zeros_half(nc), *v1 = zeros_half(nc), *k2 = zeros_half(nc), *v2 = zeros_half(nc);
        std::vector<int> hp(B);
        for (int b = 0; b < B; b++) hp[b] = (b * 397 + 11) % MAXL;          // every sequence somewhere else
        int* pos = upload(hp);
        const float one = 1.0f, zero = 0.0f;
        auto gemm = [&] {   // qkv[B x 3d] = x[B x d] W[d x 3d], row-major via the column-major trick
            CUBLAS_CHECK(cublasGemmEx(hb, CUBLAS_OP_N, CUBLAS_OP_N, 3 * D, B, D, &one, w, CUDA_R_16F, 3 * D, x, CUDA_R_16F, D,
                                      &zero, qkv, CUDA_R_16F, 3 * D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        };
        const int nh = B * HEADS * HALF, nf = B * HEADS * HD;
        auto unfused = [&] {
            rope_part<<<(nh + 255) / 256, 256>>>(qkv, 0, pos, table, q1, B);
            rope_part<<<(nh + 255) / 256, 256>>>(qkv, 1, pos, table, ktmp, B);
            cache_write<<<(nf + 255) / 256, 256>>>(ktmp, D, pos, k1, B);
            cache_write<<<(nf + 255) / 256, 256>>>(qkv + 2 * D, 3 * D, pos, v1, B);
        };
        auto fused = [&] { qkv_rope_cache<<<(nh + 255) / 256, 256>>>(qkv, pos, table, q2, k2, v2, B); };
        gemm(); unfused(); fused(); CUDA_CHECK_LAUNCH();
        // identical math, so identical bits: compare q and the written cache rows
        float err = max_abs_diff(to_host(q1, (size_t)B * D), to_host(q2, (size_t)B * D));
        for (int b = 0; b < B; b += std::max(1, B / 4))
            for (int h = 0; h < HEADS; h += 7) {
                size_t slot = (((size_t)b * HEADS + h) * MAXL + hp[b]) * HD;
                err = std::max({err, max_abs_diff(to_host(k1 + slot, HD), to_host(k2 + slot, HD)),
                                max_abs_diff(to_host(v1 + slot, HD), to_host(v2 + slot, HD))});
            }
        double tg = us_per_call(gemm, 100), tu = us_per_call(unfused, 500), tf = us_per_call(fused, 500);
        std::printf("  %4d %12.1f %14.1f %13.1f %10.1f %15.0f us   (max |fused - unfused| = %.0e)\n", B, tg, tu, tf, tu - tf, 32 * (tu - tf), err);
        cudaFree(k1); cudaFree(v1); cudaFree(k2); cudaFree(v2); cudaFree(pos);
    }
    cublasDestroy(hb);
}
