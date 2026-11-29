// Lab 9.5 — Split-KV and FlashDecoding
//
// Decode attention for ONE sequence: 32 query heads x head_dim 128, FP16, against a KV cache of L tokens,
// with 32 KV heads (MHA) or 8 (GQA, 4 query heads per KV head). Both kernels use the online softmax
// (8.5), so nothing grows with L except the loop.
//
//   one block per KV head   the block reads each K and V row once and serves all the query heads that
//                           share it. Grid: KV heads blocks. With GQA that is 8 blocks for 20 SMs.
//   split-KV                the L keys of each KV head are cut into S chunks, one block per chunk; each
//                           writes a partial (max, sum, unnormalized output), and a second kernel merges
//                           the S partials per query head with the same rescaling. Grid: KV heads x S.
//
// The lab checks both against a double-precision reference, then times them; GB/s counts reading K and V once.
//
// Build & run:  nvcc -O2 -arch=native split_kv.cu -o split_kv && ./split_kv
#include <cfloat>
#include <cmath>
#include "../common.cuh"

constexpr int HQ = 32, HD = 128, THREADS = 256, NW = THREADS / 32;
constexpr int GMAX = 4;                                   // query heads per KV head, at most

// Per block: KV head kvh, keys [k0, k1). Lane l owns dims 4l..4l+3. Each warp runs an online softmax over
// keys k0 + warp, k0 + warp + 8, ... for the G query heads of this KV head; then the 8 warps merge.
// Writes either the final output (S == 1) or a partial for chunk `split`.
template <int G>
__global__ void decode_attn(const __half* q, const __half* K, const __half* V, int L, int S, float scale,
                            __half* out, float* pm, float* pl, float* pacc) {
    const int kvh = blockIdx.x, split = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int chunk = (L + S - 1) / S, k0 = split * chunk, k1 = min(L, k0 + chunk);
    const __half* Kh = K + (size_t)kvh * L * HD;
    const __half* Vh = V + (size_t)kvh * L * HD;
    float qf[G][4], m[G], l[G], acc[G][4];
    for (int g = 0; g < G; g++) {
        load4(q + (kvh * G + g) * HD + lane * 4, qf[g]);
        m[g] = -FLT_MAX; l[g] = 0.0f;
        for (int c = 0; c < 4; c++) acc[g][c] = 0.0f;
    }
    for (int j = k0 + warp; j < k1; j += NW) {
        float kf[4], vf[4];
        load4(Kh + (size_t)j * HD + lane * 4, kf);         // one 256-byte request per warp per row
        load4(Vh + (size_t)j * HD + lane * 4, vf);
        for (int g = 0; g < G; g++) {                      // K and V read once, used by G query heads
            float s = warp_sum(qf[g][0] * kf[0] + qf[g][1] * kf[1] + qf[g][2] * kf[2] + qf[g][3] * kf[3]) * scale;
            float mn = fmaxf(m[g], s), a = __expf(m[g] - mn), p = __expf(s - mn);
            l[g] = l[g] * a + p;
            for (int c = 0; c < 4; c++) acc[g][c] = acc[g][c] * a + p * vf[c];
            m[g] = mn;
        }
    }
    // merge the 8 warps' running states, per query head
    __shared__ float sm[NW][GMAX], sl[NW][GMAX], sacc[NW][GMAX][HD];
    for (int g = 0; g < G; g++) {
        if (lane == 0) { sm[warp][g] = m[g]; sl[warp][g] = l[g]; }
        for (int c = 0; c < 4; c++) sacc[warp][g][lane * 4 + c] = acc[g][c];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < G * HD; i += THREADS) {
        int g = i / HD, d = i % HD;
        float M = -FLT_MAX;
        for (int w = 0; w < NW; w++) M = fmaxf(M, sm[w][g]);
        float sum = 0.0f, o = 0.0f;
        for (int w = 0; w < NW; w++) {
            float e = sm[w][g] == -FLT_MAX ? 0.0f : __expf(sm[w][g] - M);   // a warp may have had no keys
            sum += sl[w][g] * e; o += sacc[w][g][d] * e;
        }
        int qh = kvh * G + g;
        if (S == 1) {
            out[qh * HD + d] = __float2half(o / sum);
        } else {                                           // partial for this chunk, merged later
            size_t p = (size_t)qh * S + split;
            pacc[p * HD + d] = o;
            if (d == 0) { pm[p] = M; pl[p] = sum; }
        }
    }
}

// One block per query head: merge S partials with the online-softmax rescaling.
__global__ void combine(const float* pm, const float* pl, const float* pacc, int S, __half* out) {
    const int qh = blockIdx.x, d = threadIdx.x;
    float M = -FLT_MAX;
    for (int s = 0; s < S; s++) M = fmaxf(M, pm[qh * S + s]);
    float sum = 0.0f, o = 0.0f;
    for (int s = 0; s < S; s++) {
        float e = __expf(pm[qh * S + s] - M);
        sum += pl[qh * S + s] * e;
        o += pacc[((size_t)qh * S + s) * HD + d] * e;
    }
    out[qh * HD + d] = __float2half(o / sum);
}

struct Run {
    int kvh, L;
    __half *q, *K, *V, *out;
    float *pm, *pl, *pacc;
};

void launch(const Run& r, int S) {
    const int G = HQ / r.kvh;
    const float scale = 1.0f / std::sqrt(float(HD));
    dim3 grid(r.kvh, S);
    if (G == 1) decode_attn<1><<<grid, THREADS>>>(r.q, r.K, r.V, r.L, S, scale, r.out, r.pm, r.pl, r.pacc);
    else decode_attn<4><<<grid, THREADS>>>(r.q, r.K, r.V, r.L, S, scale, r.out, r.pm, r.pl, r.pacc);
    if (S > 1) combine<<<HQ, HD>>>(r.pm, r.pl, r.pacc, S, r.out);
}

// double-precision reference for query head qh
std::vector<double> reference(const Run& r, int qh) {
    const int G = HQ / r.kvh, kvh = qh / G;
    auto q = to_host(r.q + qh * HD, HD);
    auto K = to_host(r.K + (size_t)kvh * r.L * HD, (size_t)r.L * HD), V = to_host(r.V + (size_t)kvh * r.L * HD, (size_t)r.L * HD);
    std::vector<double> s(r.L), o(HD, 0.0);
    double M = -1e300, sum = 0;
    for (int j = 0; j < r.L; j++) {
        double d = 0;
        for (int c = 0; c < HD; c++) d += (double)q[c] * K[(size_t)j * HD + c];
        s[j] = d / std::sqrt(double(HD)); M = std::max(M, s[j]);
    }
    for (int j = 0; j < r.L; j++) { s[j] = std::exp(s[j] - M); sum += s[j]; }
    for (int j = 0; j < r.L; j++) for (int c = 0; c < HD; c++) o[c] += s[j] / sum * V[(size_t)j * HD + c];
    return o;
}

int main() {
    print_device();
    int sms;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int MAXS = 64;
    std::printf("\nDecode attention, 1 sequence, %d query heads x %d, FP16 KV cache\n", HQ, HD);
    std::printf("  %-10s %6s %-24s %7s %9s %9s %8s %9s\n", "KV heads", "L", "kernel", "blocks", "us/call", "GB/s", "of peak", "max error");
    for (int kvh : {32, 8}) {
        for (int L : {1024, 4096, 16384, 32768}) {
            Run r{kvh, L};
            const size_t nkv = (size_t)kvh * L * HD;
            r.q = random_half(HQ * HD, 1); r.K = random_half(nkv, 2); r.V = random_half(nkv, 3); r.out = zeros_half(HQ * HD);
            CUDA_CHECK(cudaMalloc(&r.pm, HQ * MAXS * 4)); CUDA_CHECK(cudaMalloc(&r.pl, HQ * MAXS * 4));
            CUDA_CHECK(cudaMalloc(&r.pacc, (size_t)HQ * MAXS * HD * 4));
            // split so the grid has about 8 blocks per SM, but at least 256 keys per block
            int S = std::max(1, std::min({MAXS, (8 * sms + kvh - 1) / kvh, L / 256}));
            const double bytes = 2.0 * nkv * 2;
            for (int s : {1, S}) {
                launch(r, s); CUDA_CHECK_LAUNCH();
                auto o = to_host(r.out, HQ * HD);
                float err = 0;
                for (int qh : {0, 13, HQ - 1}) {
                    auto ref = reference(r, qh);
                    for (int c = 0; c < HD; c++) err = std::max(err, float(std::fabs(o[qh * HD + c] - ref[c])));
                }
                double us = us_per_call([&] { launch(r, s); }, 50);
                char name[32];
                std::snprintf(name, sizeof name, s == 1 ? "one block per KV head" : "split-KV, S = %d", s);
                std::printf("  %-10s %6d %-24s %7d %9.1f %9.1f %7.0f%% %9.1e\n", kvh == HQ ? "32 (MHA)" : "8 (GQA)", L, name,
                            kvh * s, us, gbs(bytes, us), 100 * gbs(bytes, us) / peak_bandwidth_gbs(), err);
            }
            cudaFree(r.q); cudaFree(r.K); cudaFree(r.V); cudaFree(r.out); cudaFree(r.pm); cudaFree(r.pl); cudaFree(r.pacc);
        }
    }
    // how the number of splits matters, for GQA at 16K
    std::printf("\nGQA, L = 16384: time against the number of splits S\n  ");
    Run r{8, 16384};
    const size_t nkv = (size_t)8 * 16384 * HD;
    r.q = random_half(HQ * HD, 1); r.K = random_half(nkv, 2); r.V = random_half(nkv, 3); r.out = zeros_half(HQ * HD);
    CUDA_CHECK(cudaMalloc(&r.pm, HQ * MAXS * 4)); CUDA_CHECK(cudaMalloc(&r.pl, HQ * MAXS * 4));
    CUDA_CHECK(cudaMalloc(&r.pacc, (size_t)HQ * MAXS * HD * 4));
    for (int s : {1, 2, 4, 8, 16, 32, 64}) std::printf("S=%-2d %6.1f us   ", s, us_per_call([&] { launch(r, s); }, 50));
    std::printf("\n");
}
