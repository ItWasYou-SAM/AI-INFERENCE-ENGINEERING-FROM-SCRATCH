// Lab 9.6, part 2 — Decode attention reading a quantized KV cache (needs a CUDA GPU)
//
// The split-KV decode kernel of 9.5 (32 query heads, 8 KV heads, head_dim 128, one sequence), with the cache
// stored three ways:
//
//   FP16        2 bytes per value
//   INT8        1 byte per value, plus one FP32 scale per (token, KV head) for K and for V
//   FP8 E4M3    1 byte per value, scale 1 (no calibration), converted with cuda_fp8.h. On sm_86 that
//               conversion has no hardware instruction (cvt ... e4m3x2 needs sm_89+) and runs in software.
//   FP8, bits   the same bytes, converted with a bit trick: move each byte's 7 exponent/mantissa bits to
//               their FP16 positions and multiply by 2^8 to fix the exponent bias (subnormals come out right)
//
// Dequantization happens in registers as the kernel reads each row, so the cache stays small in memory and
// in DRAM traffic. GB/s counts the bytes each format actually reads.
//
// Build & run:  nvcc -O2 -arch=native kv_decode.cu -o kv_decode && ./kv_decode
#include <cfloat>
#include <cmath>
#include <cuda_fp8.h>
#include "../common.cuh"

constexpr int HQ = 32, KVH = 8, G = HQ / KVH, HD = 128, THREADS = 256, NW = THREADS / 32;

enum Fmt { F16, I8, F8, F8B };

// Load this lane's 8 values (dims 8*sub .. 8*sub+7) of row j of one KV head, as floats.
template <Fmt F>
__device__ inline void load_row(const void* base, const float* scale, size_t j, int sub, float f[8]) {
    if (F == F16) {
        uint4 raw = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(base) + j * HD)[sub];   // 16 bytes
        const __half2* h = reinterpret_cast<const __half2*>(&raw);
        for (int i = 0; i < 4; i++) { float2 x = __half22float2(h[i]); f[2 * i] = x.x; f[2 * i + 1] = x.y; }
    } else if (F == I8) {
        int2 raw = reinterpret_cast<const int2*>(reinterpret_cast<const int8_t*>(base) + j * HD)[sub];     // 8 bytes
        const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
        float sc = scale[j];
        for (int i = 0; i < 8; i++) f[i] = c[i] * sc;
    } else if (F == F8B) {
        int2 raw = reinterpret_cast<const int2*>(reinterpret_cast<const uint8_t*>(base) + j * HD)[sub];    // 8 bytes
        const unsigned w[2] = {unsigned(raw.x), unsigned(raw.y)};
        const __half2 bias = __floats2half2_rn(256.0f, 256.0f);
        for (int i = 0; i < 2; i++)
            for (int k = 0; k < 2; k++) {
                // bytes 2k, 2k+1 of w[i] into the high byte of each 16-bit half: [0, b, 0, b']
                unsigned h = __byte_perm(w[i], 0, k ? 0x3424 : 0x1404);
                h = (h & 0x80008000u) | ((h & 0x7F007F00u) >> 1);     // s eeee mmm -> FP16 sign, exponent, mantissa bits
                __half2 x = __hmul2(*reinterpret_cast<__half2*>(&h), bias);
                float2 fx = __half22float2(x);
                f[4 * i + 2 * k] = fx.x; f[4 * i + 2 * k + 1] = fx.y;
            }
    } else {
        int2 raw = reinterpret_cast<const int2*>(reinterpret_cast<const uint8_t*>(base) + j * HD)[sub];    // 8 bytes
        const __nv_fp8x4_e4m3* v = reinterpret_cast<const __nv_fp8x4_e4m3*>(&raw);
        for (int i = 0; i < 2; i++) { float4 x = static_cast<float4>(v[i]); f[4 * i] = x.x; f[4 * i + 1] = x.y; f[4 * i + 2] = x.z; f[4 * i + 3] = x.w; }
    }
}

// sum over the 16 lanes of a half-warp
__device__ inline float half_sum(float v) { for (int o = 8; o > 0; o /= 2) v += __shfl_xor_sync(FULL_MASK, v, o); return v; }

template <Fmt F>
__global__ void decode_attn(const __half* q, const void* K, const void* V, const float* ks, const float* vs, int L, int S,
                            float scale, float* pm, float* pl, float* pacc) {
    // A half-warp (16 lanes x 8 dims) handles one key, so each warp works on two keys at a time and each
    // dot product needs 4 shuffle steps instead of 5: less instruction work per byte of cache read.
    const int kvh = blockIdx.x, split = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int half = lane / 16, sub = lane % 16, hw = warp * 2 + half, NH = 2 * NW;   // 16 half-warps
    const int chunk = (L + S - 1) / S, k0 = split * chunk, k1 = min(L, k0 + chunk);
    const size_t bpv = F == F16 ? 2 : 1, off = (size_t)kvh * L * HD * bpv;
    const char* Kh = reinterpret_cast<const char*>(K) + off;
    const char* Vh = reinterpret_cast<const char*>(V) + off;
    const float* ksh = ks + (size_t)kvh * L;
    const float* vsh = vs + (size_t)kvh * L;
    float qf[G][8], m[G], l[G], acc[G][8];
    for (int g = 0; g < G; g++) {
        load4(q + (kvh * G + g) * HD + sub * 8, qf[g]);
        load4(q + (kvh * G + g) * HD + sub * 8 + 4, qf[g] + 4);
        m[g] = -FLT_MAX; l[g] = 0.0f;
        for (int c = 0; c < 8; c++) acc[g][c] = 0.0f;
    }
    // every lane runs the same number of iterations (inactive keys are skipped by `valid`), so shuffles stay convergent
    for (int base = k0; base < k1; base += NH) {
        int j = base + hw;
        bool valid = j < k1;
        float kf[8], vf[8];
        if (valid) { load_row<F>(Kh, ksh, j, sub, kf); load_row<F>(Vh, vsh, j, sub, vf); }
        else for (int c = 0; c < 8; c++) kf[c] = vf[c] = 0.0f;
        for (int g = 0; g < G; g++) {
            float d = 0.0f;
            for (int c = 0; c < 8; c++) d += qf[g][c] * kf[c];
            float s = half_sum(d) * scale;
            if (!valid) continue;
            float mn = fmaxf(m[g], s), a = __expf(m[g] - mn), p = __expf(s - mn);
            l[g] = l[g] * a + p;
            for (int c = 0; c < 8; c++) acc[g][c] = acc[g][c] * a + p * vf[c];
            m[g] = mn;
        }
    }
    __shared__ float sm[2 * NW][G], sl[2 * NW][G], sacc[2 * NW][G][HD];
    for (int g = 0; g < G; g++) {
        if (sub == 0) { sm[hw][g] = m[g]; sl[hw][g] = l[g]; }
        for (int c = 0; c < 8; c++) sacc[hw][g][sub * 8 + c] = acc[g][c];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < G * HD; i += THREADS) {
        int g = i / HD, d = i % HD;
        float M = -FLT_MAX;
        for (int w = 0; w < NH; w++) M = fmaxf(M, sm[w][g]);
        float sum = 0.0f, o = 0.0f;
        for (int w = 0; w < NH; w++) {
            float e = sm[w][g] == -FLT_MAX ? 0.0f : __expf(sm[w][g] - M);
            sum += sl[w][g] * e; o += sacc[w][g][d] * e;
        }
        size_t p = (size_t)(kvh * G + g) * S + split;
        pacc[p * HD + d] = o;
        if (d == 0) { pm[p] = M; pl[p] = sum; }
    }
}

__global__ void combine(const float* pm, const float* pl, const float* pacc, int S, float* out) {
    const int qh = blockIdx.x, d = threadIdx.x;
    float M = -FLT_MAX;
    for (int s = 0; s < S; s++) M = fmaxf(M, pm[qh * S + s]);
    float sum = 0.0f, o = 0.0f;
    for (int s = 0; s < S; s++) {
        float e = __expf(pm[qh * S + s] - M);
        sum += pl[qh * S + s] * e;
        o += pacc[((size_t)qh * S + s) * HD + d] * e;
    }
    out[qh * HD + d] = o / sum;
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
    const int S = 20;
    const float scale = 1.0f / std::sqrt(float(HD));
    std::printf("\nDecode attention, split-KV (S = %d), %d query heads / %d KV heads x %d, one sequence\n", S, HQ, KVH, HD);
    std::printf("  %6s %-9s %10s %9s %9s %8s %16s\n", "L", "cache", "KV MB", "us/call", "GB/s", "speedup", "max |o - o_fp16|");
    for (int L : {4096, 16384, 32768}) {
        const size_t n = (size_t)KVH * L * HD;
        // one set of K and V values, stored three ways
        std::vector<float> kf(n), vf(n);
        std::mt19937 rng(L);
        std::normal_distribution<float> N(0.0f, 1.0f);
        for (size_t i = 0; i < n; i++) { kf[i] = N(rng); vf[i] = N(rng); }
        std::vector<__half> kh(n), vh(n);
        std::vector<int8_t> k8(n), v8(n);
        std::vector<__nv_fp8_e4m3> kf8(n), vf8(n);
        std::vector<float> ksc((size_t)KVH * L), vsc((size_t)KVH * L), ones((size_t)KVH * L, 1.0f);
        for (size_t r = 0; r < (size_t)KVH * L; r++) {           // INT8: one scale per (KV head, token) row
            float km = 0, vm = 0;
            for (int c = 0; c < HD; c++) { km = std::max(km, std::fabs(kf[r * HD + c])); vm = std::max(vm, std::fabs(vf[r * HD + c])); }
            ksc[r] = km / 127; vsc[r] = vm / 127;
            for (int c = 0; c < HD; c++) {
                size_t i = r * HD + c;
                k8[i] = (int8_t)std::lrint(kf[i] / ksc[r]); v8[i] = (int8_t)std::lrint(vf[i] / vsc[r]);
            }
        }
        for (size_t i = 0; i < n; i++) {
            kh[i] = __float2half(kf[i]); vh[i] = __float2half(vf[i]);
            kf8[i] = __nv_fp8_e4m3(kf[i]); vf8[i] = __nv_fp8_e4m3(vf[i]);
        }
        __half* q = random_half(HQ * HD, 1);
        void *K16 = upload(kh), *V16 = upload(vh), *K8 = upload(k8), *V8 = upload(v8), *KF8 = upload(kf8), *VF8 = upload(vf8);
        float *ks = upload(ksc), *vs = upload(vsc), *one = upload(ones);
        float *pm, *pl, *pacc, *out;
        CUDA_CHECK(cudaMalloc(&pm, HQ * S * 4)); CUDA_CHECK(cudaMalloc(&pl, HQ * S * 4));
        CUDA_CHECK(cudaMalloc(&pacc, (size_t)HQ * S * HD * 4)); CUDA_CHECK(cudaMalloc(&out, HQ * HD * 4));
        dim3 grid(KVH, S);
        auto run = [&](Fmt f) {
            if (f == F16) decode_attn<F16><<<grid, THREADS>>>(q, K16, V16, one, one, L, S, scale, pm, pl, pacc);
            if (f == I8) decode_attn<I8><<<grid, THREADS>>>(q, K8, V8, ks, vs, L, S, scale, pm, pl, pacc);
            if (f == F8) decode_attn<F8><<<grid, THREADS>>>(q, KF8, VF8, one, one, L, S, scale, pm, pl, pacc);
            if (f == F8B) decode_attn<F8B><<<grid, THREADS>>>(q, KF8, VF8, one, one, L, S, scale, pm, pl, pacc);
            combine<<<HQ, HD>>>(pm, pl, pacc, S, out);
        };
        std::vector<float> o16(HQ * HD), o(HQ * HD);
        double t16 = 0;
        for (Fmt f : {F16, I8, F8, F8B}) {
            run(f); CUDA_CHECK_LAUNCH();
            CUDA_CHECK(cudaMemcpy(o.data(), out, HQ * HD * 4, cudaMemcpyDeviceToHost));
            if (f == F16) o16 = o;
            float err = 0;
            for (int i = 0; i < HQ * HD; i++) err = std::max(err, std::fabs(o[i] - o16[i]));
            double bytes = 2.0 * n * (f == F16 ? 2 : 1) + (f == I8 ? 2.0 * KVH * L * 4 : 0);
            double us = us_per_call([&] { run(f); }, 50);
            if (f == F16) t16 = us;
            const char* name = f == F16 ? "FP16" : f == I8 ? "INT8" : f == F8 ? "FP8 E4M3" : "FP8, bits";
            std::printf("  %6d %-9s %10.1f %9.1f %9.1f %7.2fx %16.1e\n", L, name, bytes / 1e6, us, gbs(bytes, us), t16 / us, err);
        }
        cudaFree(q); cudaFree(K16); cudaFree(V16); cudaFree(K8); cudaFree(V8); cudaFree(KF8); cudaFree(VF8);
        cudaFree(ks); cudaFree(vs); cudaFree(one); cudaFree(pm); cudaFree(pl); cudaFree(pacc); cudaFree(out);
    }
}
