// Lab 8.4 — A multi-head attention kernel
//
// Part 1, prefill: standard causal attention, the way it is written in a framework without
// FlashAttention. Q, K, V are [heads, T, head_dim] FP16; per head:
//
//   S = Q K^T / sqrt(hd)        batched cuBLAS GEMM, S stored as FP16 [heads, T, T]
//   P = causal_softmax(S)       one block per row, FP32 math, in place
//   O = P V                     batched cuBLAS GEMM
//
// for T = 512 .. 16384, as long as the scores fit in memory. It prints the time of each phase
// and the memory the scores take.
//
// Part 2, decode: one new query per head against a KV cache of L tokens. A single kernel, one
// block per head, reports how close it gets to the DRAM bandwidth needed to read K and V once.
//
// Build & run:  nvcc -O2 -arch=native -DUSE_CUBLAS attention.cu -o attention -lcublas && ./attention
#include <cfloat>
#include <cmath>
#include "../common.cuh"

constexpr int HEADS = 32, HD = 128;            // Llama-2-7B
constexpr int THREADS = 256;
constexpr unsigned FULL = 0xffffffffu;

__device__ float warp_sum(float v) { for (int o = 16; o > 0; o /= 2) v += __shfl_xor_sync(FULL, v, o); return v; }
__device__ float warp_max(float v) { for (int o = 16; o > 0; o /= 2) v = fmaxf(v, __shfl_xor_sync(FULL, v, o)); return v; }
template <bool MAX>
__device__ float block_reduce(float v) {
    __shared__ float tmp[THREADS / 32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = MAX ? warp_max(v) : warp_sum(v);
    __syncthreads();
    if (lane == 0) tmp[warp] = v;
    __syncthreads();
    v = lane < THREADS / 32 ? tmp[lane] : (MAX ? -FLT_MAX : 0.0f);
    return MAX ? warp_max(v) : warp_sum(v);
}

// ---- part 1: standard attention -------------------------------------------------------------------
// Row-major S[T x T] = Q[T x hd] K^T for every head: column-major cuBLAS computes S^T = K Q^T.
void scores(cublasHandle_t h, const __half* Q, const __half* K, __half* S, int T, float scale) {
    const float zero = 0.0f;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD, &scale,
        K, CUDA_R_16F, HD, (long long)T * HD, Q, CUDA_R_16F, HD, (long long)T * HD,
        &zero, S, CUDA_R_16F, T, (long long)T * T, HEADS, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
// Row-major O[T x hd] = P[T x T] V[T x hd]: column-major O^T = V^T P^T.
void pv(cublasHandle_t h, const __half* P, const __half* V, __half* O, int T) {
    const float one = 1.0f, zero = 0.0f;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T, &one,
        V, CUDA_R_16F, HD, (long long)T * HD, P, CUDA_R_16F, T, (long long)T * T,
        &zero, O, CUDA_R_16F, HD, (long long)T * HD, HEADS, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
// Row i of each head may attend to keys 0..i. Masked entries become exactly 0.
__global__ void causal_softmax(__half* S, int T) {
    size_t r = blockIdx.x;                       // head * T + i
    int i = r % T;
    __half* row = S + r * T;
    float m = -FLT_MAX;
    for (int j = threadIdx.x; j <= i; j += THREADS) m = fmaxf(m, __half2float(row[j]));
    m = block_reduce<true>(m);
    float s = 0.0f;
    for (int j = threadIdx.x; j <= i; j += THREADS) s += __expf(__half2float(row[j]) - m);
    float inv = 1.0f / block_reduce<false>(s);
    for (int j = threadIdx.x; j < T; j += THREADS)
        row[j] = j <= i ? __float2half(__expf(__half2float(row[j]) - m) * inv) : __float2half(0.0f);
}

// Double-precision causal attention for query rows `rows` of head 0.
std::vector<float> attn_ref(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                            int T, const std::vector<int>& rows) {
    std::vector<float> out;
    for (int i : rows) {
        std::vector<double> s(i + 1);
        double m = -1e300, sum = 0;
        for (int j = 0; j <= i; j++) {
            double d = 0;
            for (int c = 0; c < HD; c++) d += (double)q[(size_t)i * HD + c] * k[(size_t)j * HD + c];
            s[j] = d / std::sqrt(double(HD)); m = std::max(m, s[j]);
        }
        for (auto& x : s) { x = std::exp(x - m); sum += x; }
        for (int c = 0; c < HD; c++) {
            double o = 0;
            for (int j = 0; j <= i; j++) o += s[j] / sum * v[(size_t)j * HD + c];
            out.push_back(float(o));
        }
    }
    return out;
}

void prefill(cublasHandle_t h) {
    std::printf("\nPrefill: standard causal attention, %d heads x head_dim %d, FP16 (one sequence)\n", HEADS, HD);
    std::printf("  %6s %10s %10s %10s %10s %10s %9s\n", "T", "scores MB", "QK^T us", "softmax us", "PV us", "total us", "softmax %");
    const float scale = 1.0f / std::sqrt(float(HD));
    for (int T : {512, 1024, 2048, 4096, 8192, 16384}) {
        const size_t nq = (size_t)HEADS * T * HD, ns = (size_t)HEADS * T * T;
        size_t free_b, total_b;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        if (ns * 2 + 4 * nq * 2 > free_b) {
            std::printf("  %6d %10.0f   does not fit: the scores alone need %.1f GB, %.1f GB is free\n", T, ns * 2 / 1e6, ns * 2 / 1e9, free_b / 1e9);
            continue;
        }
        __half *Q = random_half(nq, 1), *K = random_half(nq, 2), *V = random_half(nq, 3), *O = zeros_half(nq), *S = zeros_half(ns);
        auto run_all = [&] { scores(h, Q, K, S, T, scale); causal_softmax<<<HEADS * T, THREADS>>>(S, T); pv(h, S, V, O, T); };
        run_all(); CUDA_CHECK_LAUNCH();
        if (T == 1024) {                         // check a few rows of head 0
            std::vector<int> rows = {0, 1, 100, 1023};
            auto ref = attn_ref(to_host(Q, (size_t)T * HD), to_host(K, (size_t)T * HD), to_host(V, (size_t)T * HD), T, rows);
            auto o = to_host(O, (size_t)T * HD);
            float e = 0; size_t p = 0;
            for (int i : rows) for (int c = 0; c < HD; c++) e = std::max(e, std::fabs(o[(size_t)i * HD + c] - ref[p++]));
            std::printf("  (T = 1024, head 0, rows 0, 1, 100, 1023: max |O - reference| = %.1e)\n", e);
        }
        int it = T >= 4096 ? 5 : 20;
        double t1 = us_per_call([&] { scores(h, Q, K, S, T, scale); }, it);
        double t2 = us_per_call([&] { causal_softmax<<<HEADS * T, THREADS>>>(S, T); }, it);
        double t3 = us_per_call([&] { pv(h, S, V, O, T); }, it);
        double tt = t1 + t2 + t3;
        std::printf("  %6d %10.0f %10.0f %10.0f %10.0f %10.0f %8.0f%%\n", T, ns * 2 / 1e6, t1, t2, t3, tt, 100 * t2 / tt);
        cudaFree(Q); cudaFree(K); cudaFree(V); cudaFree(O); cudaFree(S);
    }
}

// ---- part 2: decode attention -----------------------------------------------------------------------
// One block per head. Lane l of each warp owns dimensions 4l..4l+3 of the 128.
// 1) scores: warps take keys j = warp, warp + 8, ...; each key row is read as one 256-byte request.
// 2) softmax over the L scores in shared memory.
// 3) output: warps take keys again, lanes accumulate p_j * V[j] for their 4 dims; warps then combine.
__global__ void decode_attn(const __half* q, const __half* K, const __half* V, __half* o, int L, float scale) {
    extern __shared__ float sc[];               // L scores, then 8 x 128 partial outputs
    float* part = sc + L;
    const int h = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32, NW = THREADS / 32;
    const __half* Kh = K + (size_t)h * L * HD;
    const __half* Vh = V + (size_t)h * L * HD;
    const float2* q2 = reinterpret_cast<const float2*>(q + h * HD);   // 4 halves = 8 bytes
    float2 qq = q2[lane];
    __half2 qa = *reinterpret_cast<__half2*>(&qq.x), qb = *reinterpret_cast<__half2*>(&qq.y);
    float2 fa = __half22float2(qa), fb = __half22float2(qb);
    for (int j = warp; j < L; j += NW) {
        float2 kk = reinterpret_cast<const float2*>(Kh + (size_t)j * HD)[lane];
        float2 ka = __half22float2(*reinterpret_cast<__half2*>(&kk.x)), kb = __half22float2(*reinterpret_cast<__half2*>(&kk.y));
        float d = warp_sum(fa.x * ka.x + fa.y * ka.y + fb.x * kb.x + fb.y * kb.y);
        if (lane == 0) sc[j] = d * scale;
    }
    __syncthreads();
    float m = -FLT_MAX;
    for (int j = threadIdx.x; j < L; j += THREADS) m = fmaxf(m, sc[j]);
    m = block_reduce<true>(m);
    float s = 0.0f;
    for (int j = threadIdx.x; j < L; j += THREADS) { float e = __expf(sc[j] - m); sc[j] = e; s += e; }
    float inv = 1.0f / block_reduce<false>(s);   // its __syncthreads also publishes sc[]
    float acc[4] = {0, 0, 0, 0};
    for (int j = warp; j < L; j += NW) {
        float p = sc[j];
        float2 vv = reinterpret_cast<const float2*>(Vh + (size_t)j * HD)[lane];
        float2 va = __half22float2(*reinterpret_cast<__half2*>(&vv.x)), vb = __half22float2(*reinterpret_cast<__half2*>(&vv.y));
        acc[0] += p * va.x; acc[1] += p * va.y; acc[2] += p * vb.x; acc[3] += p * vb.y;
    }
    for (int c = 0; c < 4; c++) part[warp * HD + lane * 4 + c] = acc[c];
    __syncthreads();
    if (threadIdx.x < HD) {
        float r = 0.0f;
        for (int w = 0; w < NW; w++) r += part[w * HD + threadIdx.x];
        o[h * HD + threadIdx.x] = __float2half(r * inv);
    }
}

void decode() {
    std::printf("\nDecode: 1 query per head against a KV cache of L tokens (%d heads x %d, FP16)\n", HEADS, HD);
    std::printf("  %6s %10s %9s %9s %8s %10s\n", "L", "KV MB", "us/call", "GB/s", "of peak", "max error");
    const float scale = 1.0f / std::sqrt(float(HD));
    for (int L : {512, 2048, 4096, 8192}) {
        const size_t nkv = (size_t)HEADS * L * HD;
        __half *q = random_half(HEADS * HD, 4), *K = random_half(nkv, 5), *V = random_half(nkv, 6), *o = zeros_half(HEADS * HD);
        const size_t smem = (L + 8 * HD) * sizeof(float);
        CUDA_CHECK(cudaFuncSetAttribute(decode_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        decode_attn<<<HEADS, THREADS, smem>>>(q, K, V, o, L, scale); CUDA_CHECK_LAUNCH();
        // reference: head 0 and head 31, treating the new query as position L (it sees every key)
        float err = 0;
        auto qh = to_host(q, HEADS * HD), oh = to_host(o, HEADS * HD);
        for (int hh : {0, HEADS - 1}) {
            std::vector<float> qrow((size_t)L * HD, 0.0f);
            for (int c = 0; c < HD; c++) qrow[(size_t)(L - 1) * HD + c] = qh[hh * HD + c];
            auto kh = to_host(K + (size_t)hh * L * HD, (size_t)L * HD), vh = to_host(V + (size_t)hh * L * HD, (size_t)L * HD);
            auto ref = attn_ref(qrow, kh, vh, L, {L - 1});
            for (int c = 0; c < HD; c++) err = std::max(err, std::fabs(oh[hh * HD + c] - ref[c]));
        }
        double us = us_per_call([&] { decode_attn<<<HEADS, THREADS, smem>>>(q, K, V, o, L, scale); }, 100);
        double bytes = 2.0 * nkv * 2;
        std::printf("  %6d %10.1f %9.1f %9.1f %7.0f%% %10.1e\n", L, bytes / 1e6, us, gbs(bytes, us), 100 * gbs(bytes, us) / peak_bandwidth_gbs(), err);
        cudaFree(q); cudaFree(K); cudaFree(V); cudaFree(o);
    }
    std::printf("  (one block per head: %d blocks for %d SMs x up to 6 resident blocks each)\n", HEADS, 20);
}

int main() {
    print_device();
    cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    prefill(h);
    decode();
    cublasDestroy(h);
}
