// 8.10 Lab: what does a kernel boundary cost? The same 64 dependent steps, launched four ways.
// Every step reads the whole output of the previous one (each block reads another block's chunk), so none may start early.
//   nvcc -O3 -o boundaries boundaries.cu && ./boundaries
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

constexpr int STEPS = 64, THREADS = 256;

// one step: y[i] = a * x[(i + shift) mod n] + b
__device__ void work(const float* x, float* y, int n, int shift, int blocks) {
  for (int i = blockIdx.x * THREADS + threadIdx.x; i < n; i += blocks * THREADS) {
    int j = i + shift;
    y[i] = 0.5f * x[j < n ? j : j - n] + 1.0f;
  }
}
__global__ void step(const float* x, float* y, int n, int shift) { work(x, y, n, shift, gridDim.x); }

// a "megakernel": all steps in one launch. Between steps, all blocks meet at a barrier built from one atomic counter.
// Only safe if every block is resident at once (a block that hasn't started can't report in, and the others spin forever), so
// the grid is at most 4 blocks of 256 threads per SM, which fits on any recent GPU that has nothing else to do.
__global__ void mega(float* a, float* b, int n, int shift, unsigned* counter) {
  for (int s = 0; s < STEPS; s++) {
    work(s & 1 ? b : a, s & 1 ? a : b, n, shift, gridDim.x);
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();                                            // my results are visible before I report in
      atomicAdd(counter, 1u);
      while (*(volatile unsigned*)counter < (s + 1) * gridDim.x) {}   // wait for everyone else
      __threadfence();
    }
    __syncthreads();
  }
}

template <class F> double us(F f) {                               // median of 15 runs, in microseconds
  std::vector<double> t;
  for (int r = 0; r < 18; r++) {
    cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    f();
    cudaDeviceSynchronize();
    if (r >= 3) t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

int main() {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  const int sms = p.multiProcessorCount, maxn = 1 << 22;
  float *a, *b;
  unsigned* ctr;
  cudaMalloc(&a, maxn * sizeof(float));
  cudaMalloc(&b, maxn * sizeof(float));
  cudaMalloc(&ctr, 4);
  std::vector<float> h(maxn), ref(maxn), out(maxn);
  for (int i = 0; i < maxn; i++) h[i] = i % 13;
  printf("%s, %d SMs: %d dependent steps, microseconds per step\n\n", p.name, sms, STEPS);
  printf("%10s %12s %12s %12s %12s\n", "elements", "sync each", "async", "CUDA graph", "megakernel");
  for (int n = 1 << 10; n <= maxn; n <<= 2) {
    const int shift = n / 2 + 1, blocks = std::min(4 * sms, std::max(1, n / THREADS));
    auto launch = [&](int s) { step<<<blocks, THREADS>>>(s & 1 ? b : a, s & 1 ? a : b, n, shift); };
    auto reset = [&] { cudaMemcpy(a, h.data(), n * 4, cudaMemcpyHostToDevice); };
    auto grab = [&](std::vector<float>& v) { cudaMemcpy(v.data(), a, n * 4, cudaMemcpyDeviceToHost); };   // STEPS is even
    reset();
    for (int s = 0; s < STEPS; s++) launch(s);
    grab(ref);
    double t_sync = us([&] { for (int s = 0; s < STEPS; s++) { launch(s); cudaDeviceSynchronize(); } });
    double t_async = us([&] { for (int s = 0; s < STEPS; s++) launch(s); });

    cudaStream_t st;
    cudaStreamCreate(&st);
    cudaGraph_t g;
    cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    for (int s = 0; s < STEPS; s++) step<<<blocks, THREADS, 0, st>>>(s & 1 ? b : a, s & 1 ? a : b, n, shift);
    cudaStreamEndCapture(st, &g);
    cudaGraphInstantiate(&ge, g, 0);
    double t_graph = us([&] { cudaGraphLaunch(ge, st); });

    auto run_mega = [&] { cudaMemset(ctr, 0, 4); mega<<<blocks, THREADS>>>(a, b, n, shift, ctr); };
    double t_mega = us(run_mega);
    reset();
    run_mega();
    grab(out);
    bool ok = std::equal(out.begin(), out.begin() + n, ref.begin());

    printf("%10d %12.2f %12.2f %12.2f %12.2f%s\n", n, t_sync / STEPS, t_async / STEPS, t_graph / STEPS, t_mega / STEPS,
           ok ? "" : "   MEGAKERNEL RESULT IS WRONG");
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaStreamDestroy(st);
  }
}
