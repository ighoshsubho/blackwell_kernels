#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                                               \
  do {                                                                                                                 \
    cudaError_t err = (call);                                                                                          \
    if (err != cudaSuccess) {                                                                                          \
      std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << "\n";         \
      std::exit(EXIT_FAILURE);                                                                                         \
    }                                                                                                                  \
  } while (0)

using MatmulBF16Fn = void (*)(const nv_bfloat16 *A, const nv_bfloat16 *B, nv_bfloat16 *C, int M, int N, int K);

void matmul_v0_bf16(const nv_bfloat16 *A, const nv_bfloat16 *B, nv_bfloat16 *C, int M, int N, int K);
void matmul_v1_bf16(const nv_bfloat16 *A, const nv_bfloat16 *B, nv_bfloat16 *C, int M, int N, int K);
void matmul_v2_bf16(const nv_bfloat16 *A, const nv_bfloat16 *B, nv_bfloat16 *C, int M, int N, int K);
void matmul_v3_bf16(const nv_bfloat16 *A, const nv_bfloat16 *B, nv_bfloat16 *C, int M, int N, int K);
void matmul_v4_bf16(const nv_bfloat16 *A, const nv_bfloat16 *B, nv_bfloat16 *C, int M, int N, int K);
void matmul_v5_bf16(const nv_bfloat16 *A, const nv_bfloat16 *B, nv_bfloat16 *C, int M, int N, int K);
void matmul_v6_bf16(const nv_bfloat16 *A, const nv_bfloat16 *B, nv_bfloat16 *C, int M, int N, int K);
void matmul_v7_bf16(const nv_bfloat16 *A, const nv_bfloat16 *B, nv_bfloat16 *C, int M, int N, int K);

struct KernelEntry {
  const char *name;
  MatmulBF16Fn fn;
};

struct Shape {
  int M, N, K;
};

struct BenchResult {
  const char *name;
  bool pass;
  float max_diff;
  float avg_ms;
  float med_ms;
  float min_ms;
  double tflops;
};

// Spot-check random output coordinates on CPU in FP32 to sanity-check v0
static float spot_check_cpu(
    const std::vector<nv_bfloat16> &hA,
    const std::vector<nv_bfloat16> &hB,
    const std::vector<nv_bfloat16> &hC,
    int M, int N, int K,
    int num_samples = 64) {
  std::mt19937 rng(123);
  std::uniform_int_distribution<int> dist_m(0, M - 1);
  std::uniform_int_distribution<int> dist_n(0, N - 1);
  float max_err = 0.0f;
  for (int s = 0; s < num_samples; ++s) {
    int r = dist_m(rng);
    int c = dist_n(rng);
    float acc = 0.0f;
    const nv_bfloat16 *a_row = hA.data() + static_cast<size_t>(r) * K;
    const nv_bfloat16 *b_col = hB.data() + static_cast<size_t>(c) * K;
    for (int k = 0; k < K; ++k) {
      acc += __bfloat162float(a_row[k]) * __bfloat162float(b_col[k]);
    }
    float ref = __bfloat162float(__float2bfloat16(acc));
    float got = __bfloat162float(hC[static_cast<size_t>(r) * N + c]);
    max_err = std::max(max_err, std::fabs(got - ref));
  }
  return max_err;
}

static float max_abs_diff(const std::vector<nv_bfloat16> &a, const std::vector<nv_bfloat16> &b) {
  float max_err = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    float d = std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i]));
    if (d > max_err) max_err = d;
  }
  return max_err;
}

static void run_shape(const Shape &s, const std::vector<KernelEntry> &kernels, void *l2_flush, size_t l2_bytes) {
  const int M = s.M, N = s.N, K = s.K;
  const size_t size_A = static_cast<size_t>(M) * K;
  const size_t size_B = static_cast<size_t>(N) * K; // B is col-major [K, N], stored as [N, K]
  const size_t size_C = static_cast<size_t>(M) * N;

  std::vector<nv_bfloat16> hA(size_A), hB(size_B), hC(size_C), hRef(size_C);

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(static_cast<float>(K)));
  for (size_t i = 0; i < size_A; ++i) hA[i] = __float2bfloat16(dist(rng));
  for (size_t i = 0; i < size_B; ++i) hB[i] = __float2bfloat16(dist(rng));

  nv_bfloat16 *dA = nullptr, *dB = nullptr, *dC = nullptr;
  CUDA_CHECK(cudaMalloc(&dA, size_A * sizeof(nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&dB, size_B * sizeof(nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&dC, size_C * sizeof(nv_bfloat16)));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), size_A * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), size_B * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));

  const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
  const int warmup = (flops >= 1e12) ? 5 : 10;
  const int iters  = (flops >= 1e12) ? 15 : (flops >= 1e11 ? 30 : 60);

  cudaEvent_t ev_start, ev_stop;
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_stop));

  std::vector<BenchResult> results;
  results.reserve(kernels.size());

  for (size_t idx = 0; idx < kernels.size(); ++idx) {
    const auto &k = kernels[idx];

    CUDA_CHECK(cudaMemset(dC, 0, size_C * sizeof(nv_bfloat16)));
    k.fn(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, size_C * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));

    float diff = 0.0f;
    if (idx == 0) {
      hRef = hC;
      diff = spot_check_cpu(hA, hB, hC, M, N, K);
    } else {
      diff = max_abs_diff(hC, hRef);
    }

    for (int w = 0; w < warmup; ++w) k.fn(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> times_ms(iters);
    for (int it = 0; it < iters; ++it) {
      CUDA_CHECK(cudaMemsetAsync(l2_flush, 0, l2_bytes));
      CUDA_CHECK(cudaEventRecord(ev_start));
      k.fn(dA, dB, dC, M, N, K);
      CUDA_CHECK(cudaEventRecord(ev_stop));
      CUDA_CHECK(cudaEventSynchronize(ev_stop));
      CUDA_CHECK(cudaEventElapsedTime(&times_ms[it], ev_start, ev_stop));
    }

    float sum_ms = 0.0f;
    for (float t : times_ms) sum_ms += t;
    std::sort(times_ms.begin(), times_ms.end());
    float med_ms = times_ms[iters / 2];

    results.push_back({
        k.name,
        diff <= 0.05f,
        diff,
        sum_ms / static_cast<float>(iters),
        med_ms,
        times_ms.front(),
        flops / (static_cast<double>(med_ms) * 1e9),
    });
  }

  std::cout << "\n=== M=" << M << ", N=" << N << ", K=" << K
            << " (warmup=" << warmup << ", iters=" << iters << ") ===\n";
  std::cout << std::left  << std::setw(26) << "Kernel"
            << std::setw(8)  << "Check"
            << std::right << std::setw(10) << "MaxDiff"
            << std::setw(11) << "Avg (ms)"
            << std::setw(11) << "Med (ms)"
            << std::setw(11) << "Min (ms)"
            << std::setw(11) << "TFLOPS"
            << std::setw(9)  << "vs v0" << "\n";
  std::cout << std::string(97, '-') << "\n";

  const double v0_tflops = results.empty() ? 1.0 : results[0].tflops;
  for (const auto &r : results) {
    std::cout << std::left  << std::setw(26) << r.name
              << std::setw(8)  << (r.pass ? "PASS" : "FAIL")
              << std::right << std::fixed
              << std::setprecision(4) << std::setw(10) << r.max_diff
              << std::setprecision(3) << std::setw(11) << r.avg_ms
              << std::setprecision(3) << std::setw(11) << r.med_ms
              << std::setprecision(3) << std::setw(11) << r.min_ms
              << std::setprecision(2) << std::setw(11) << r.tflops
              << std::setprecision(2) << std::setw(8)  << (r.tflops / v0_tflops) << "x\n";
  }

  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_stop));
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
}

int main(int argc, char **argv) {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::cout << "Device: " << prop.name
            << " | SM " << prop.major << "." << prop.minor
            << " | SMs: " << prop.multiProcessorCount
            << " | L2: " << (prop.l2CacheSize / (1024 * 1024)) << " MB\n";

  std::vector<KernelEntry> kernels = {
      {"v0 (cp.async)",           matmul_v0_bf16},
      {"v1 (TMA)",                matmul_v1_bf16},
      {"v2 (warp spec)",          matmul_v2_bf16},
      {"v3 (persistent)",         matmul_v3_bf16},
      {"v4 (ping-pong 2xWG)",     matmul_v4_bf16},
      {"v5 (v2 ping-pong 2xWG)",  matmul_v5_bf16},
      {"v6 (v2 + k-prefetch)",    matmul_v6_bf16},
      {"v7 (v4 pp + k-prefetch)", matmul_v7_bf16},
  };

  std::vector<Shape> shapes;
  if (argc == 4) {
    shapes.push_back({std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3])});
  } else {
    shapes = {
        {1024, 1024, 1024},
        {2048, 2048, 2048},
        {4096, 4096, 4096},
        {8192, 8192, 8192},
        {2048, 4096, 4096},
        {4096, 14336, 4096},
    };
  }

  const size_t l2_bytes = 64ULL * 1024 * 1024;
  void *l2_flush = nullptr;
  CUDA_CHECK(cudaMalloc(&l2_flush, l2_bytes));

  for (const auto &s : shapes) {
    run_shape(s, kernels, l2_flush, l2_bytes);
  }

  CUDA_CHECK(cudaFree(l2_flush));
  return 0;
}
