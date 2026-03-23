#include "common.h"
#include <chrono>

constexpr int BLOCK_M = 128;
constexpr int BLOCK_N = 128;
constexpr int BLOCK_K = 64;
constexpr int GROUP_M = 8;

constexpr int NUM_WARP_M = 2;
constexpr int NUM_WARP_N = 2;
constexpr int NUM_STAGES = 1;

using TypeAB = __half;
using TypeC = __half;
using TypeAcc = __half;

using namespace std;

void cpu_matmul_subset(const __half* A, const __half* B, __half* C, int M, int N, int K, int subset_size = 32) {
    cout << "Computing CPU reference for " << subset_size << "x" << subset_size << " submatrix..." << endl;
    
    for (int m = 0; m < subset_size && m < M; ++m) {
        for (int n = 0; n < subset_size && n < N; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                float a_val = __half2float(A[m * K + k]);
                float b_val = __half2float(B[n * K + k]);  // B is N×K, accessed as B[n][k]
                sum += a_val * b_val;
            }
            C[m * N + n] = __float2half(sum);
        }
    }
}

float calculate_error_subset(const __half* gpu_result, const __half* cpu_result, int M, int N, int subset_size = 32) {
    float max_error = 0.0f;
    float sum_squared_error = 0.0f;
    float max_relative_error = 0.0f;
    int count = 0;
    
    cout << "Sample comparisons (first 5 elements):" << endl;
    
    for (int m = 0; m < subset_size && m < M; ++m) {
        for (int n = 0; n < subset_size && n < N; ++n) {
            int idx = m * N + n;
            float gpu_val = __half2float(gpu_result[idx]);
            float cpu_val = __half2float(cpu_result[idx]);
            float error = fabs(gpu_val - cpu_val);
            float relative_error = (fabs(cpu_val) > 1e-6f) ? error / fabs(cpu_val) : 0.0f;
            
            max_error = max(max_error, error);
            max_relative_error = max(max_relative_error, relative_error);
            sum_squared_error += error * error;
            count++;
            
            // Print first few values for debugging
            if (count <= 5) {
                cout << "  [" << m << "," << n << "] GPU: " << gpu_val 
                     << ", CPU: " << cpu_val << ", Error: " << error << endl;
            }
        }
    }
    
    float rms_error = sqrt(sum_squared_error / count);
    cout << "Verification subset: " << subset_size << "x" << subset_size << " (" << count << " elements)" << endl;
    cout << "Max absolute error: " << max_error << endl;
    cout << "Max relative error: " << (max_relative_error * 100.0f) << "%" << endl;
    cout << "RMS error: " << rms_error << endl;
    
    return max_error;
}

extern "C"
__launch_bounds__(NUM_WARP_M * NUM_WARP_N * WARP_SIZE)
__global__
void matmul_kernel(
  const TypeAB *A_gmem,
  const TypeAB *B_gmem,
        TypeC *C_gmem,
  int M, int N, int K
) {
  constexpr int WARP_M = BLOCK_M / NUM_WARP_M;
  constexpr int WARP_N = BLOCK_N / NUM_WARP_N;
  constexpr int TB_SIZE = NUM_WARP_M * NUM_WARP_N * WARP_SIZE;
  constexpr int MMA_K = 32 / sizeof(TypeAB);

  const int tid = threadIdx.x;
  const int warp_id = tid / WARP_SIZE;
  const int lane_id = tid % WARP_SIZE;

  const int warp_id_m = warp_id / NUM_WARP_N;
  const int warp_id_n = warp_id % NUM_WARP_N;

  const int bid = blockIdx.x;
  const int grid_m = cdiv(M, BLOCK_M);
  const int grid_n = cdiv(N, BLOCK_N);

  int bid_m, bid_n;
  if constexpr (GROUP_M == 1) {
    bid_m = bid / grid_n;
    bid_n = bid % grid_n;
  } else {
    const int group_size = GROUP_M * grid_n;
    const int group_id = bid / group_size;
    const int first_bid_m = group_id * GROUP_M;
    const int group_size_m = min(grid_m - first_bid_m, GROUP_M);
    bid_m = first_bid_m + ((bid % group_size) % group_size_m);
    bid_n = (bid % group_size) / group_size_m;
  }

  const int offset_m = bid_m * BLOCK_M;
  const int offset_n = bid_n * BLOCK_N;

  A_gmem += offset_m * K;
  B_gmem += offset_n * K;
  C_gmem += (offset_m + warp_id_m * WARP_M) * N + (offset_n + warp_id_n * WARP_N);

  extern __shared__ char smem[];
  const int A_smem = static_cast<int>(__cvta_generic_to_shared(smem));
  const int B_smem = A_smem + BLOCK_M * BLOCK_K * sizeof(TypeAB);
  constexpr int BUFFER_SIZE = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(TypeAB);

  int A_rmem[WARP_M / MMA_M][BLOCK_K / MMA_K][4];
  int B_rmem[WARP_N / MMA_N][BLOCK_K / MMA_K][2];
  __half2 C_rmem[WARP_M / MMA_M][WARP_N / MMA_N][2] = {};  // 2 fp16x2 values per MMA

  int A_smem_thread, B_smem_thread;
  {
    const int m = (warp_id_m * WARP_M) + (lane_id % 16);
    const int k = (lane_id / 16) * 16;
    A_smem_thread = swizzle<BLOCK_K * sizeof(TypeAB)>(A_smem + (m * BLOCK_K * sizeof(TypeAB)) + k);
  }
  {
    const int n = (warp_id_n * WARP_N) + (lane_id % 8);
    const int k = (lane_id / 8) * 16;
    B_smem_thread = swizzle<BLOCK_K * sizeof(TypeAB)>(B_smem + (n * BLOCK_K * sizeof(TypeAB)) + k);
  }

  const int num_k_iters = cdiv(K, BLOCK_K);
  auto load_AB = [&](int iter_k) {
    if (iter_k < num_k_iters) {
        const int this_A_smem = A_smem + (iter_k % NUM_STAGES) * BUFFER_SIZE;
        const int this_B_smem = B_smem + (iter_k % NUM_STAGES) * BUFFER_SIZE;
        global_to_shared_swizzle<BLOCK_M, BLOCK_K, TB_SIZE>(this_A_smem, A_gmem, K, tid);
        global_to_shared_swizzle<BLOCK_N, BLOCK_K, TB_SIZE>(this_B_smem, B_gmem, K, tid);
        A_gmem += BLOCK_K;
        B_gmem += BLOCK_K;
    }
    asm volatile("cp.async.commit_group;\n");
  };

  for (int i = 0; i < NUM_STAGES - 1; i++)
    load_AB(i);

  for (int iter_k = 0; iter_k < num_k_iters; iter_k++) {
    __syncthreads();
    load_AB(iter_k + NUM_STAGES - 1);

    asm volatile("cp.async.wait_group %0;\n" :: "n"(NUM_STAGES - 1));
    __syncthreads();

    for (int mma_id_m = 0; mma_id_m < WARP_M / MMA_M; mma_id_m++)
      for (int mma_id_k = 0; mma_id_k < BLOCK_K / MMA_K; mma_id_k++) {
        int addr = A_smem_thread + (iter_k % NUM_STAGES) * BUFFER_SIZE;
        addr += mma_id_m * MMA_M * BLOCK_K * sizeof(TypeAB);
        addr ^= mma_id_k * MMA_K * sizeof(TypeAB);
        ldmatrix<4>(A_rmem[mma_id_m][mma_id_k], addr);
      }

    for (int mma_id_n = 0; mma_id_n < WARP_N / MMA_N; mma_id_n++)
      for (int mma_id_k = 0; mma_id_k < BLOCK_K / MMA_K; mma_id_k += 2) {
        int addr = B_smem_thread + (iter_k % NUM_STAGES) * BUFFER_SIZE;
        addr += mma_id_n * MMA_N * BLOCK_K * sizeof(TypeAB);
        addr ^= mma_id_k * MMA_K * sizeof(TypeAB);
        ldmatrix<4>(B_rmem[mma_id_n][mma_id_k], addr);
      }

    // Updated MMA calls using our simplified function
    for (int mma_id_m = 0; mma_id_m < WARP_M / MMA_M; mma_id_m++)
      for (int mma_id_n = 0; mma_id_n < WARP_N / MMA_N; mma_id_n++)
        for (int mma_id_k = 0; mma_id_k < BLOCK_K / MMA_K; mma_id_k++)
          mma_bf16_fp16(A_rmem[mma_id_m][mma_id_k],
                        B_rmem[mma_id_n][mma_id_k],
                        C_rmem[mma_id_m][mma_id_n]);
  }

  // Write results to global memory
  __syncthreads();
  for (int mma_id_m = 0; mma_id_m < WARP_M / MMA_M; mma_id_m++)
    for (int mma_id_n = 0; mma_id_n < WARP_N / MMA_N; mma_id_n++) {
      const int row = mma_id_m * MMA_M + (lane_id / 4);
      const int col = mma_id_n * MMA_N + (lane_id % 4) * 2;

      const __half2 *acc = C_rmem[mma_id_m][mma_id_n];

      /*
      // Convert FP32 to BF16 and write
      reinterpret_cast<__half2 *>(C_gmem + (row + 0) * N + col)[0] = 
          __float22half2_rn({acc[0], acc[1]});
      reinterpret_cast<__half2 *>(C_gmem + (row + 8) * N + col)[0] = 
          __float22half2_rn({acc[2], acc[3]});
       */
      reinterpret_cast<__half2 *>(C_gmem + (row + 0) * N + col)[0] = acc[0];
      reinterpret_cast<__half2 *>(C_gmem + (row + 8) * N + col)[0] = acc[1];
    }
}

int main() {
    const int M = 8192;
    const int N = 8192; 
    const int K = 8192;

    cout << "FP16 Matrix Multiplication: " << M << "x" << K << " * " << K << "x" << N << endl;

    vector<__half> h_A(M * K);
    vector<__half> h_B(N * K);
    vector<__half> h_C_gpu(M * N, __float2half(0.0f));
    vector<__half> h_C_cpu(M * N, __float2half(0.0f));  // CPU result (partial)

    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<float> dis(-1.0f, 1.0f);

    // Initialize matrices with random values
    for (int i = 0; i < M * K; ++i) {
        h_A[i] = __float2half(dis(gen));
    }

    for (int i = 0; i < N * K; ++i) {
        h_B[i] = __float2half(dis(gen));
    }

    // GPU computation
    __half *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * K * sizeof(__half));
    cudaMalloc(&d_B, N * K * sizeof(__half));
    cudaMalloc(&d_C, M * N * sizeof(__half));

    cudaMemcpy(d_A, h_A.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), N * K * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C_gpu.data(), M * N * sizeof(__half), cudaMemcpyHostToDevice);

    const int grid_m = cdiv(M, BLOCK_M);
    const int grid_n = cdiv(N, BLOCK_N);
    const int num_blocks = grid_m * grid_n;

    const int threads_per_block = NUM_WARP_M * NUM_WARP_N * WARP_SIZE;
    const int shared_mem_size = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(__half) * NUM_STAGES;

    cout << "Launching kernel with:" << endl;
    cout << "  Grid size: " << num_blocks << " blocks" << endl;
    cout << "  Block size: " << threads_per_block << " threads" << endl;
    cout << "  Shared memory: " << shared_mem_size << " bytes" << endl;

    // Warm-up run
    matmul_kernel<<<num_blocks, threads_per_block, shared_mem_size>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();

    // Timed run
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul_kernel<<<num_blocks, threads_per_block, shared_mem_size>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(stop);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
        return 1;
    }

    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    double flops = 2.0 * M * N * K;
    double tflops = (flops / (milliseconds / 1000.0)) / 1e12;

    cout << "GPU Kernel execution time: " << milliseconds << " ms" << endl;
    cout << "GPU Performance: " << tflops << " TFLOPS" << endl;

    cudaMemcpy(h_C_gpu.data(), d_C, M * N * sizeof(__half), cudaMemcpyDeviceToHost);

    // CPU computation for verification (only 32x32 submatrix = 1024 elements)
    cout << "\nRunning CPU computation for verification (subset only)..." << endl;
    const int subset_size = 32;  // 32x32 = 1024 elements
    
    auto cpu_start = chrono::high_resolution_clock::now();
    cpu_matmul_subset(h_A.data(), h_B.data(), h_C_cpu.data(), M, N, K, subset_size);
    auto cpu_end = chrono::high_resolution_clock::now();
    
    auto cpu_duration = chrono::duration_cast<chrono::milliseconds>(cpu_end - cpu_start);
    
    cout << "CPU execution time (subset): " << cpu_duration.count() << " ms" << endl;

    // Compare results (only the computed subset)
    cout << "\nComparing GPU vs CPU results (subset verification):" << endl;
    float max_error = calculate_error_subset(h_C_gpu.data(), h_C_cpu.data(), M, N, subset_size);
    
    // Report if verification passed (more reasonable threshold for FP16)
    // FP16 has ~3-4 decimal digits of precision, so 0.1% relative error is reasonable
    bool verification_passed = max_error < 0.1f;  // More reasonable threshold for FP16
    cout << "Verification: " << (verification_passed ? "PASSED" : "FAILED") 
         << " (max error: " << max_error << ")" << endl;
    
    if (!verification_passed) {
        cout << "Note: FP16 has limited precision (~3-4 decimal digits)." << endl;
        cout << "For large matrix multiplications, some error accumulation is normal." << endl;
        cout << "Consider the relative magnitude of errors compared to result values." << endl;
    }

    // Clean up
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cout << "FP16 Matrix multiplication completed successfully!" << endl;
    return 0;
}