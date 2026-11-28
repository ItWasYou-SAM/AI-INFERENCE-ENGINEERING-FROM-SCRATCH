// Lab 8.2 — RoPE and ALiBi
//
// Part 1: RoPE on a [tokens, heads, head_dim] FP16 tensor, in place, in the half-split layout
// (Llama, GPT-NeoX): dimension i is paired with i + head_dim/2. Three ways to get cos and sin:
//
//   sincosf     angle = pos * theta_i in FP32, then the accurate sincosf
//   __sincosf   the same angle, then the fast special-function-unit version
//   table       cos and sin precomputed on the CPU in double precision, read from memory
//
// Then the error of each against a double-precision reference, at positions up to 128K.
//
// Part 2: ALiBi adds -slope_h * (i - j) to each attention score. Adding it from a materialized
// [heads, T, T] bias tensor, or computing it inside the kernel that touches the scores anyway.
//
// Build & run:  nvcc -O2 -arch=native rope.cu -o rope && ./rope
#include <cmath>
#include "../common.cuh"

constexpr int HEADS = 32, HD = 128, HALF = HD / 2;   // Llama-2-7B
constexpr double BASE = 10000.0;

enum Mode { ACCURATE, FAST, TABLE };

// One thread per (token, head, pair). pos[t] is the token's position in its sequence.
template <Mode M>
__global__ void rope(__half* x, const int* pos, const float2* table, int tokens) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)tokens * HEADS * HALF) return;
    int pair = i % HALF;
    size_t th = i / HALF;                                   // token * HEADS + head
    int t = th / HEADS;
    float c, s;
    if (M == TABLE) {
        float2 cs = table[(size_t)pos[t] * HALF + pair];
        c = cs.x; s = cs.y;
    } else {
        float theta = powf(float(BASE), -2.0f * pair / HD);
        float ang = pos[t] * theta;                         // rounded to FP32 here
        if (M == FAST) __sincosf(ang, &s, &c); else sincosf(ang, &s, &c);
    }
    __half* v = x + th * HD;
    float a = __half2float(v[pair]), b = __half2float(v[pair + HALF]);
    v[pair] = __float2half(a * c - b * s);
    v[pair + HALF] = __float2half(a * s + b * c);
}

std::vector<float2> make_table(int max_pos) {
    std::vector<float2> t((size_t)max_pos * HALF);
    for (int p = 0; p < max_pos; p++)
        for (int i = 0; i < HALF; i++) {
            double ang = p * std::pow(BASE, -2.0 * i / HD);
            t[(size_t)p * HALF + i] = make_float2(float(std::cos(ang)), float(std::sin(ang)));
        }
    return t;
}

template <class T>
T* upload(const std::vector<T>& h) {
    T* d;
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <Mode M>
void launch(__half* x, const int* pos, const float2* table, int tokens) {
    size_t n = (size_t)tokens * HEADS * HALF;
    rope<M><<<unsigned((n + 255) / 256), 256>>>(x, pos, table, tokens);
}

void rope_speed() {
    const int T = 4096;
    const size_t n = (size_t)T * HEADS * HD;
    std::vector<int> hp(T);
    for (int t = 0; t < T; t++) hp[t] = t;
    int* pos = upload(hp);
    float2* table = upload(make_table(T));
    __half* q = random_half(n, 1);
    const double bytes = 2.0 * n * sizeof(__half);             // read and write q once
    std::printf("\nRoPE speed: q is %d tokens x %d heads x %d, FP16 (%.1f MB), positions 0..%d\n", T, HEADS, HD, n * 2 / 1e6, T - 1);
    std::printf("  %-11s %9s %9s %8s\n", "cos/sin", "us/call", "GB/s", "of peak");
    auto row = [&](const char* name, double us) {
        std::printf("  %-11s %9.1f %9.1f %7.0f%%\n", name, us, gbs(bytes, us), 100 * gbs(bytes, us) / peak_bandwidth_gbs());
    };
    row("sincosf", us_per_call([&] { launch<ACCURATE>(q, pos, table, T); }, 50));
    row("__sincosf", us_per_call([&] { launch<FAST>(q, pos, table, T); }, 50));
    row("table", us_per_call([&] { launch<TABLE>(q, pos, table, T); }, 50));
    std::printf("  (the table adds %.1f MB of reads, mostly from L2: every head of a token shares its row)\n", T * HALF * 8 / 1e6);
    CUDA_CHECK_LAUNCH();
    cudaFree(pos); cudaFree(table); cudaFree(q);
}

// Rotate one token at each of several positions and compare with a double-precision rotation
// of the same FP16 input. Reports the largest error over all heads and pairs.
void rope_accuracy() {
    const int P[] = {100, 1000, 4000, 16000, 32000, 64000, 128000};
    const int NP = sizeof(P) / sizeof(int);
    const int max_pos = 128001;
    std::vector<int> hp(P, P + NP);
    int* pos = upload(hp);
    float2* table = upload(make_table(max_pos));
    const size_t n = (size_t)NP * HEADS * HD;
    __half* x0 = random_half(n, 7);
    __half* x = zeros_half(n);
    auto in = to_host(x0, n);

    std::vector<std::vector<float>> out(3);
    for (int m = 0; m < 3; m++) {
        CUDA_CHECK(cudaMemcpy(x, x0, n * 2, cudaMemcpyDeviceToDevice));
        if (m == 0) launch<ACCURATE>(x, pos, table, NP);
        if (m == 1) launch<FAST>(x, pos, table, NP);
        if (m == 2) launch<TABLE>(x, pos, table, NP);
        CUDA_CHECK_LAUNCH();
        out[m] = to_host(x, n);
    }
    std::printf("\nRoPE accuracy: largest error per position, vs a double-precision rotation (outputs are ~1)\n");
    std::printf("  %8s %12s %12s %12s\n", "position", "sincosf", "__sincosf", "table");
    for (int k = 0; k < NP; k++) {
        float e[3] = {0, 0, 0};
        for (int h = 0; h < HEADS; h++)
            for (int i = 0; i < HALF; i++) {
                size_t o = ((size_t)k * HEADS + h) * HD;
                double ang = P[k] * std::pow(BASE, -2.0 * i / HD), a = in[o + i], b = in[o + i + HALF];
                double ra = a * std::cos(ang) - b * std::sin(ang), rb = a * std::sin(ang) + b * std::cos(ang);
                for (int m = 0; m < 3; m++)
                    e[m] = std::max({e[m], float(std::fabs(out[m][o + i] - ra)), float(std::fabs(out[m][o + i + HALF] - rb))});
            }
        std::printf("  %8d %12.4f %12.4f %12.4f\n", P[k], e[0], e[1], e[2]);
    }
    std::printf("  (FP16 output alone rounds to ~0.0005-0.001 for values near 1)\n");
    cudaFree(pos); cudaFree(table); cudaFree(x0); cudaFree(x);
}

// ---- ALiBi --------------------------------------------------------------------------------------
// Slopes: a geometric sequence starting at 2^(-8/H), the original recipe for a power-of-two H.
__device__ float alibi_slope(int h) { return exp2f(-8.0f * (h + 1) / HEADS); }

// scores[h, i, j] += bias[h, i, j], read from a tensor the size of the scores
__global__ void add_bias_tensor(__half* s, const __half* bias, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) s[i] = __hadd(s[i], bias[i]);
}
// the same bias, computed from (h, i, j). Grid: x is the row (h, i), y covers j: no 64-bit divisions.
__global__ void add_bias_inline(__half* s, int T) {
    int j = blockIdx.y * blockDim.x + threadIdx.x, row = blockIdx.x, i = row % T, h = row / T;
    if (j < T) { size_t idx = (size_t)row * T + j; s[idx] = __hadd(s[idx], __float2half(-alibi_slope(h) * (i - j))); }
}
__global__ void fill_bias(__half* bias, int T) {
    int j = blockIdx.y * blockDim.x + threadIdx.x, row = blockIdx.x, i = row % T, h = row / T;
    if (j < T) bias[(size_t)row * T + j] = __float2half(-alibi_slope(h) * (i - j));
}

void alibi() {
    const int T = 2048;
    const size_t n = (size_t)HEADS * T * T;
    const unsigned blocks = unsigned((n + 255) / 256);
    const dim3 grid2(HEADS * T, (T + 255) / 256);   // x: the (h, i) row (grid y is capped at 65535)
    __half *s = random_half(n, 9), *s0 = zeros_half(n), *bias = zeros_half(n);
    CUDA_CHECK(cudaMemcpy(s0, s, n * 2, cudaMemcpyDeviceToDevice));
    fill_bias<<<grid2, 256>>>(bias, T);
    add_bias_tensor<<<blocks, 256>>>(s, bias, n);
    auto a = to_host(s, n);
    CUDA_CHECK(cudaMemcpy(s, s0, n * 2, cudaMemcpyDeviceToDevice));
    add_bias_inline<<<grid2, 256>>>(s, T);
    CUDA_CHECK_LAUNCH();
    float err = max_abs_diff(a, to_host(s, n));
    double tt = us_per_call([&] { add_bias_tensor<<<blocks, 256>>>(s, bias, n); }, 10);
    double ti = us_per_call([&] { add_bias_inline<<<grid2, 256>>>(s, T); }, 10);
    std::printf("\nALiBi on %d heads x %d x %d FP16 scores (%.0f MB)\n", HEADS, T, T, n * 2 / 1e6);
    std::printf("  %-22s %8s %9s %14s\n", "", "us", "GB/s", "extra memory");
    std::printf("  %-22s %8.0f %9.1f %11.0f MB\n", "bias from a tensor", tt, gbs(3.0 * n * 2, tt), n * 2 / 1e6);
    std::printf("  %-22s %8.0f %9.1f %11d MB\n", "bias computed inline", ti, gbs(2.0 * n * 2, ti), 0);
    std::printf("  inline is %.2fx faster; max difference %.0e\n", tt / ti, err);
    cudaFree(s); cudaFree(s0); cudaFree(bias);
}

int main() {
    print_device();
    rope_speed();
    rope_accuracy();
    alibi();
}
