// 7.6 Lab: three buggy kernels. Two of them give the right answer anyway. compute-sanitizer finds all three.
//   nvcc -O2 -lineinfo -o buggy buggy.cu
//   ./buggy oob                                     # looks fine
//   compute-sanitizer --tool memcheck  ./buggy oob
//   compute-sanitizer --tool racecheck ./buggy race
//   compute-sanitizer --tool initcheck --track-unused-memory no ./buggy uninit
//   ./buggy fixed   (all three tools should be silent)
#include <cstdio>
#include <cstring>
#include <vector>

constexpr int N = 1024, T = 64;

// 3-point average. BUG: the first and last elements read x[-1] and x[N].
__global__ void stencil_oob(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (x[i - 1] + x[i] + x[i + 1]) / 3;
}
__global__ void stencil_ok(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = ((i > 0 ? x[i - 1] : 0) + x[i] + (i + 1 < n ? x[i + 1] : 0)) / 3;
}

// Reverse each block through shared memory. BUG: no barrier between the write and the read of another thread's slot.
template <bool BARRIER>
__global__ void reverse(const float* x, float* y) {
  __shared__ float s[T];
  int base = blockIdx.x * T;
  s[threadIdx.x] = x[base + threadIdx.x];
  if (BARRIER) __syncthreads();
  y[base + threadIdx.x] = s[T - 1 - threadIdx.x];
}

// Running sums per block. BUG: the accumulator in device memory was never set to zero.
__global__ void add_into(const float* x, float* acc, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) acc[i] += x[i];
}

int main(int argc, char** argv) {
  const char* what = argc > 1 ? argv[1] : "fixed";
  bool fixed = !strcmp(what, "fixed");
  std::vector<float> h(N), out(N);
  for (int i = 0; i < N; i++) h[i] = i % 7;
  float *x, *y;
  cudaMalloc(&x, N * sizeof(float));
  cudaMalloc(&y, N * sizeof(float));
  cudaMemcpy(x, h.data(), N * sizeof(float), cudaMemcpyHostToDevice);
  int bad = 0;
  auto fetch = [&] { cudaMemcpy(out.data(), y, N * sizeof(float), cudaMemcpyDeviceToHost); };
  if (fixed || !strcmp(what, "oob")) {
    if (fixed) stencil_ok<<<N / T, T>>>(x, y, N); else stencil_oob<<<N / T, T>>>(x, y, N);
    fetch();
    for (int i = 1; i < N - 1; i++) bad += out[i] != (h[i - 1] + h[i] + h[i + 1]) / 3;
  }
  if (fixed || !strcmp(what, "race")) {
    if (fixed) reverse<true><<<N / T, T>>>(x, y); else reverse<false><<<N / T, T>>>(x, y);
    fetch();
    for (int i = 0; i < N; i++) bad += out[i] != h[i / T * T + T - 1 - i % T];
  }
  if (fixed || !strcmp(what, "uninit")) {
    if (fixed) cudaMemset(y, 0, N * sizeof(float));
    add_into<<<N / T, T>>>(x, y, N);
    fetch();
    for (int i = 0; i < N; i++) bad += out[i] != h[i];
  }
  printf("%s: %d wrong values, last error: %s\n", what, bad, cudaGetErrorString(cudaGetLastError()));
}
