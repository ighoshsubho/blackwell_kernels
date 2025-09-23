#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <iostream>
#include <vector>
#include <random>

inline constexpr int WARP_SIZE = 32;
inline constexpr int MMA_M = 16;
inline constexpr int MMA_N = 8;
inline constexpr int MMA_K_FP4 = 64; // K dimension for FP4 MMA

__device__ __host__ constexpr
int cdiv(int a, int b) { return (a + b - 1) / b; }

template <int STRIDE>
__device__
int swizzle(int index) {
  if constexpr (STRIDE == 16)
    return index;

  int row_idx = (index / STRIDE) % 8;
  int bits_to_xor = row_idx / max(64 / STRIDE, 1);
  return index ^ (bits_to_xor << 4);
}

template <int HEIGHT, int WIDTH, int TB_SIZE, typename T>
__device__ inline
void global_to_shared_swizzle(int dst, const T *src, int src_stride, int tid) {
  static_assert(WIDTH * sizeof(T) >= 16);
  constexpr int num_elems = 16 / sizeof(T);

  auto load = [&](int idx) {
    const int row = idx / WIDTH;
    const int col = idx % WIDTH;

    const int dst_addr = swizzle<WIDTH * sizeof(T)>(dst + (row * WIDTH + col) * sizeof(T));
    const T *src_addr = src + (row * src_stride + col);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_addr), "l"(src_addr));
  };

  constexpr int num_iters = HEIGHT * WIDTH / (TB_SIZE * num_elems);
  for (int iter = 0; iter < num_iters; iter++)
    load((iter * TB_SIZE + tid) * num_elems);

  if constexpr ((HEIGHT * WIDTH) % (TB_SIZE * num_elems) != 0) {
    const int idx = (num_iters * TB_SIZE + tid) * num_elems;
    if (idx < HEIGHT * WIDTH)
      load(idx);
  }
}

template <int num>
__device__ inline
void ldmatrix(int *regs, int addr) {
  static_assert(num == 1 || num == 2 || num == 4);
  if constexpr (num == 1)
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"
                : "=r"(regs[0])
                : "r"(addr));
  else if constexpr (num == 2)
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                : "=r"(regs[0]), "=r"(regs[1])
                : "r"(addr));
  else if constexpr (num == 4)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
                : "r"(addr));
}

// MXFP4 MMA with block scaling - following the attention pattern
__device__ inline
void mma_mxfp4_fp32(int A[4], int B[2], float C[4],
                    int scale_A, short byte_id_A, short thread_id_A,
                    int scale_B, short byte_id_B, short thread_id_B) {
  asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
              "{%0, %1, %2, %3}, "
              "{%4, %5, %6, %7}, "
              "{%8, %9}, "
              "{%10, %11, %12, %13}, "
              "{%14}, {%15, %16}, "
              "{%17}, {%18, %19};"
              : "=f"(C[0]), "=f"(C[1]), "=f"(C[2]), "=f"(C[3])
              : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),
                "r"(B[0]), "r"(B[1]),
                "f"(C[0]), "f"(C[1]), "f"(C[2]), "f"(C[3]),
                "r"(scale_A), "h"(byte_id_A), "h"(thread_id_A),
                "r"(scale_B), "h"(byte_id_B), "h"(thread_id_B));
}

constexpr int BLOCK_M = 128;
constexpr int BLOCK_N = 128;
constexpr int BLOCK_K = 128; // Must be divisible by 64 for FP4
constexpr int GROUP_M = 8;

constexpr int NUM_WARP_M = 2;
constexpr int NUM_WARP_N = 2;
constexpr int NUM_STAGES = 1;

using TypeAB = __nv_fp4_e2m1;
using TypeC = nv_bfloat16;
using TypeAcc = float;
using TypeScale = __nv_fp8_e8m0; // UE8M0 for scales

extern "C"
__launch_bounds__(NUM_WARP_M * NUM_WARP_N * WARP_SIZE)
__global__
void matmul_mxfp4_kernel(
  const TypeAB *A_gmem, // [M, K]
  const TypeAB *B_gmem, // [N, K]
  const TypeScale *scale_A_gmem,  // [M/2, K/8] scale matrix for A
  const TypeScale *scale_B_gmem,  // [N/4, K/8] scale matrix for B  
        TypeC *C_gmem, // [M, N]
  int M, int N, int K
) {
  constexpr int WARP_M = BLOCK_M / NUM_WARP_M; // 64
  constexpr int WARP_N = BLOCK_N / NUM_WARP_N; // 64
  constexpr int TB_SIZE = NUM_WARP_M * NUM_WARP_N * WARP_SIZE; // 128
  constexpr int MMA_K = MMA_K_FP4; // 64

  const int tid = threadIdx.x; // 0, 1, 2, ..., 127
  const int warp_id = tid / WARP_SIZE; // 0, 1, 2, 3
  const int lane_id = tid % WARP_SIZE; // 0, 1, 2, ..., 31

  const int warp_id_m = warp_id / NUM_WARP_N; // 0, 1, 2, 3
  const int warp_id_n = warp_id % NUM_WARP_N; // 0, 1, 2, 3

  const int bid = blockIdx.x;
  const int grid_m = cdiv(M, BLOCK_M); // 64
  const int grid_n = cdiv(N, BLOCK_N); // 64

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

  const int offset_m = bid_m * (BLOCK_M/4);
  const int offset_n = bid_n * (BLOCK_N/4);

  A_gmem += offset_m * K;
  B_gmem += offset_n * K;
  scale_A_gmem += offset_m * (K / 8);
  scale_B_gmem += offset_n * (K / 8);
  C_gmem += (offset_m + warp_id_m * WARP_M) * N + (offset_n + warp_id_n * WARP_N);

  extern __shared__ char smem[];
  const int A_smem = static_cast<int>(__cvta_generic_to_shared(smem));
  const int B_smem = A_smem + BLOCK_M * BLOCK_K * sizeof(TypeAB);
  const int scale_A_smem = B_smem + BLOCK_N * BLOCK_K * sizeof(TypeAB);
  const int scale_B_smem = scale_A_smem + BLOCK_M * (BLOCK_K / 32) * sizeof(TypeScale);
  
  constexpr int BUFFER_SIZE = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(TypeAB) +
                              (BLOCK_M + BLOCK_N) * (BLOCK_K / 32) * sizeof(TypeScale);

  int A_rmem[WARP_M / MMA_M][BLOCK_K / MMA_K][4];
  int B_rmem[WARP_N / MMA_N][BLOCK_K / MMA_K][2];
  float C_rmem[WARP_M / MMA_M][WARP_N / MMA_N][4] = {};
  
  int scale_A_rmem[WARP_M / 32];
  int scale_B_rmem[WARP_N / 32];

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
  
  uint32_t scale_A_smem_thread = scale_A_smem + (warp_id_m * WARP_M / 4 + lane_id) * 16;
  uint32_t scale_B_smem_thread = scale_B_smem + (warp_id_n * WARP_N / 4 + lane_id) * 16;

  const int num_k_iters = cdiv(K, BLOCK_K);
  
  auto load_AB_and_scales = [&](int iter_k) {
    if (iter_k < num_k_iters) {
        const int this_A_smem = A_smem + (iter_k % NUM_STAGES) * BUFFER_SIZE;
        const int this_B_smem = B_smem + (iter_k % NUM_STAGES) * BUFFER_SIZE;

        const int this_scale_A_smem = scale_A_smem + (iter_k % NUM_STAGES) * BUFFER_SIZE;
        const int this_scale_B_smem = scale_B_smem + (iter_k % NUM_STAGES) * BUFFER_SIZE;
        
        // Load A and B matrices
        global_to_shared_swizzle<BLOCK_M, BLOCK_K, TB_SIZE>(this_A_smem, A_gmem, K, tid);
        global_to_shared_swizzle<BLOCK_N, BLOCK_K, TB_SIZE>(this_B_smem, B_gmem, K, tid);

        global_to_shared_swizzle<BLOCK_M / 4, BLOCK_K / 8, TB_SIZE>(this_scale_A_smem, scale_A_gmem, K / 8, tid);
        global_to_shared_swizzle<BLOCK_N / 4, BLOCK_K / 8, TB_SIZE>(this_scale_B_smem, scale_B_gmem, K / 8, tid);
        
        A_gmem += BLOCK_K;
        B_gmem += BLOCK_K;
        scale_A_gmem += BLOCK_K / 8;
        scale_B_gmem += BLOCK_K / 8;
    }
    asm volatile("cp.async.commit_group;\n");
  };

  for (int i = 0; i < NUM_STAGES - 1; i++)
    load_AB_and_scales(i);

  for (int iter_k = 0; iter_k < num_k_iters; iter_k++) {
    __syncthreads();
    load_AB_and_scales(iter_k + NUM_STAGES - 1);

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

    ldmatrix<2>(scale_A_rmem, scale_A_smem_thread);
    ldmatrix<2>(scale_B_rmem, scale_B_smem_thread);

    /*
    for (int mma_id_k = 0; mma_id_k < BLOCK_K / MMA_K; mma_id_k++)
      for (int mma_id_m = 0; mma_id_m < WARP_M / MMA_M; mma_id_m++)
        for (int mma_id_n = 0; mma_id_n < WARP_N / MMA_N; mma_id_n++)

          mma_mxfp4_fp32(A_rmem[mma_id_m][mma_id_k],
                        B_rmem[mma_id_n][mma_id_k],
                        C_rmem[mma_id_m][mma_id_n],
                        scale_A_rmem[mma_id_m / 2], mma_id_k*2, mma_id_m % 2,
                        scale_B_rmem[mma_id_n / 4], mma_id_k*2, mma_id_n % 4);
    */

    for (int mma_id_m = 0; mma_id_m < WARP_M / MMA_M; mma_id_m++)
      for (int mma_id_n = 0; mma_id_n < WARP_N / MMA_N; mma_id_n++)
        for (int mma_id_k = 0; mma_id_k < BLOCK_K / MMA_K; mma_id_k++)

            mma_mxfp4_fp32(A_rmem[mma_id_m][mma_id_k],
                        B_rmem[mma_id_n][mma_id_k],
                        C_rmem[mma_id_m][mma_id_n],
                        scale_A_rmem[mma_id_m / 2], mma_id_k*2, mma_id_m % 2,
                        scale_B_rmem[mma_id_n / 4], mma_id_k*2, mma_id_n % 4);
  }

  __syncthreads();
  for (int mma_id_m = 0; mma_id_m < WARP_M / MMA_M; mma_id_m++)
    for (int mma_id_n = 0; mma_id_n < WARP_N / MMA_N; mma_id_n++) {
      const int row = mma_id_m * MMA_M + (lane_id / 4);
      const int col = mma_id_n * MMA_N + (lane_id % 4) * 2;

      const float *acc = C_rmem[mma_id_m][mma_id_n];

      reinterpret_cast<nv_bfloat162 *>(C_gmem + (row + 0) * N + col)[0] = 
          __float22bfloat162_rn({acc[0], acc[1]});
      reinterpret_cast<nv_bfloat162 *>(C_gmem + (row + 8) * N + col)[0] = 
          __float22bfloat162_rn({acc[2], acc[3]});
    }
}

// Helper function to generate random FP4 values
__device__ __host__ __nv_fp4_e2m1 float_to_fp4_e2m1(float val) {
    // Clamp to FP4 E2M1 range and convert
    val = fmaxf(-6.0f, fminf(6.0f, val));
    __nv_fp4_e2m1 result;
    // This is a simplified conversion - proper implementation would use CUDA's conversion functions
    reinterpret_cast<uint8_t&>(result) = static_cast<uint8_t>((val + 6.0f) / 12.0f * 15.0f);
    return result;
}

__device__ __host__ __nv_fp8_e8m0 float_to_fp8_e8m0(float val) {
    // Convert to UE8M0 format (unsigned)
    val = fmaxf(0.0f, fminf(240.0f, val));
    __nv_fp8_e8m0 result;
    reinterpret_cast<uint8_t&>(result) = static_cast<uint8_t>(val);
    return result;
}

int main() {
    const int M = 8192;
    const int N = 8192; 
    const int K = 8192;

    std::cout << "MXFP4 Matrix Multiplication: " << M << "x" << K << " * " << K << "x" << N << std::endl;

    // Allocate host memory
    std::vector<__nv_fp4_e2m1> h_A(M * K);
    std::vector<__nv_fp4_e2m1> h_B(N * K);
    std::vector<__nv_fp8_e8m0> h_scale_A(M * (K / 32));  // [M, K/32] scale matrix
    std::vector<__nv_fp8_e8m0> h_scale_B(N * (K / 32));  // [N, K/32] scale matrix
    std::vector<nv_bfloat16> h_C(M * N, __float2bfloat16(0.0f));

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(-2.0f, 2.0f);
    std::uniform_real_distribution<float> scale_dis(0.5f, 2.0f);

    // Initialize matrices with random values
    for (int i = 0; i < M * K; ++i) {
        h_A[i] = float_to_fp4_e2m1(dis(gen));
    }

    for (int i = 0; i < N * K; ++i) {
        h_B[i] = float_to_fp4_e2m1(dis(gen));
    }

    // Initialize scale matrices
    for (int i = 0; i < M * (K / 32); ++i) {
        h_scale_A[i] = float_to_fp8_e8m0(scale_dis(gen));
    }

    for (int i = 0; i < N * (K / 32); ++i) {
        h_scale_B[i] = float_to_fp8_e8m0(scale_dis(gen));
    }

    // Allocate device memory
    __nv_fp4_e2m1 *d_A, *d_B;
    __nv_fp8_e8m0 *d_scale_A, *d_scale_B;
    nv_bfloat16 *d_C;
    
    cudaMalloc(&d_A, M * K * sizeof(__nv_fp4_e2m1));
    cudaMalloc(&d_B, N * K * sizeof(__nv_fp4_e2m1));
    cudaMalloc(&d_scale_A, M * (K / 32) * sizeof(__nv_fp8_e8m0));
    cudaMalloc(&d_scale_B, N * (K / 32) * sizeof(__nv_fp8_e8m0));
    cudaMalloc(&d_C, M * N * sizeof(nv_bfloat16));

    // Copy data to device
    cudaMemcpy(d_A, h_A.data(), M * K * sizeof(__nv_fp4_e2m1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), N * K * sizeof(__nv_fp4_e2m1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scale_A, h_scale_A.data(), M * (K / 32) * sizeof(__nv_fp8_e8m0), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scale_B, h_scale_B.data(), N * (K / 32) * sizeof(__nv_fp8_e8m0), cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C.data(), M * N * sizeof(nv_bfloat16), cudaMemcpyHostToDevice);

    const int grid_m = cdiv(M, BLOCK_M);
    const int grid_n = cdiv(N, BLOCK_N);
    const int num_blocks = grid_m * grid_n;

    const int threads_per_block = NUM_WARP_M * NUM_WARP_N * WARP_SIZE;
    const int shared_mem_size = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(__nv_fp4_e2m1) * NUM_STAGES +
                                (BLOCK_M + BLOCK_N) * (BLOCK_K / 32) * sizeof(__nv_fp8_e8m0) * NUM_STAGES;

    std::cout << "Launching MXFP4 kernel with:" << std::endl;
    std::cout << "  Grid size: " << num_blocks << " blocks" << std::endl;
    std::cout << "  Block size: " << threads_per_block << " threads" << std::endl;
    std::cout << "  Shared memory: " << shared_mem_size << " bytes" << std::endl;
    std::cout << "  Scale A shape: [" << M << ", " << (K / 32) << "]" << std::endl;
    std::cout << "  Scale B shape: [" << N << ", " << (K / 32) << "]" << std::endl;

    // Launch kernel
    matmul_mxfp4_kernel<<<num_blocks, threads_per_block, shared_mem_size>>>(
        d_A, d_B, d_scale_A, d_scale_B, d_C, M, N, K);
    
    cudaDeviceSynchronize();

    // Performance measurement
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul_mxfp4_kernel<<<num_blocks, threads_per_block, shared_mem_size>>>(
        d_A, d_B, d_scale_A, d_scale_B, d_C, M, N, K);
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

    std::cout << "Kernel execution time: " << milliseconds << " ms" << std::endl;
    std::cout << "Performance: " << tflops << " TFLOPS" << std::endl;

    // Copy result back to host
    cudaMemcpy(h_C.data(), d_C, M * N * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost);

    // Cleanup
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_scale_A);
    cudaFree(d_scale_B);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::cout << "MXFP4 Matrix multiplication completed successfully!" << std::endl;
    return 0;
}