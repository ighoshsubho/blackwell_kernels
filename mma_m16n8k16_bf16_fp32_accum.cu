#include "common.h"

constexpr int BLOCK_M = 128;
constexpr int BLOCK_N = 128;
constexpr int BLOCK_K = 64;
constexpr int GROUP_M = 8;

constexpr int NUM_WARP_M = 2;
constexpr int NUM_WARP_N = 2;
constexpr int NUM_STAGES = 1;

using TypeAB = nv_bfloat16;
using TypeC = nv_bfloat16;
using TypeAcc = float;

using namespace std;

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
  float C_rmem[WARP_M / MMA_M][WARP_N / MMA_N][4] = {};  // 4 fp32 values per MMA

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
          mma_bf16_fp32(A_rmem[mma_id_m][mma_id_k],
                        B_rmem[mma_id_n][mma_id_k],
                        C_rmem[mma_id_m][mma_id_n]);
  }

  // Write results to global memory
  __syncthreads();
  for (int mma_id_m = 0; mma_id_m < WARP_M / MMA_M; mma_id_m++)
    for (int mma_id_n = 0; mma_id_n < WARP_N / MMA_N; mma_id_n++) {
      const int row = mma_id_m * MMA_M + (lane_id / 4);
      const int col = mma_id_n * MMA_N + (lane_id % 4) * 2;

      const float *acc = C_rmem[mma_id_m][mma_id_n];

      // Convert FP32 to BF16 and write
      reinterpret_cast<nv_bfloat162 *>(C_gmem + (row + 0) * N + col)[0] = 
          __float22bfloat162_rn({acc[0], acc[1]});
      reinterpret_cast<nv_bfloat162 *>(C_gmem + (row + 8) * N + col)[0] = 
          __float22bfloat162_rn({acc[2], acc[3]});
    }
}

int main() {
    const int M = 8192;
    const int N = 8192; 
    const int K = 8192;

    cout << "Matrix Multiplication: " << M << "x" << K << " * " << K << "x" << N << endl;

    vector<nv_bfloat16> h_A(M * K);

    vector<nv_bfloat16> h_B(N * K);

    vector<nv_bfloat16> h_C(M * N, __float2bfloat16(0.0f));

    random_device rd;
    mt19937 gen(rd());

    uniform_real_distribution<float> dis(-1.0f, 1.0f);

    for (int i = 0; i < M * K; ++i) {
        h_A[i] = __float2bfloat16(dis(gen));
    }

    for (int i = 0; i < N * K; ++i) {
        h_B[i] = __float2bfloat16(dis(gen));
    }

    nv_bfloat16 *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * K * sizeof(nv_bfloat16));
    cudaMalloc(&d_B, N * K * sizeof(nv_bfloat16));
    cudaMalloc(&d_C, M * N * sizeof(nv_bfloat16));

    cudaMemcpy(d_A, h_A.data(), M * K * sizeof(nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), N * K * sizeof(nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C.data(), M * N * sizeof(nv_bfloat16), cudaMemcpyHostToDevice);

    const int grid_m = cdiv(M, BLOCK_M);
    const int grid_n = cdiv(N, BLOCK_N);
    const int num_blocks = grid_m * grid_n;

    const int threads_per_block = NUM_WARP_M * NUM_WARP_N * WARP_SIZE;
    const int shared_mem_size = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(nv_bfloat16) * NUM_STAGES;

    cout << "Launching kernel with:" << endl;
    cout << "  Grid size: " << num_blocks << " blocks" << endl;
    cout << "  Block size: " << threads_per_block << " threads" << endl;
    cout << "  Shared memory: " << shared_mem_size << " bytes" << endl;

    matmul_kernel<<<num_blocks, threads_per_block, shared_mem_size>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();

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

    cout << "Kernel execution time: " << milliseconds << " ms" << endl;
    cout << "Performance: " << tflops << " TFLOPS" << endl;

    cudaMemcpy(h_C.data(), d_C, M * N * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cout << "Matrix multiplication completed successfully!" << endl;
    return 0;
}