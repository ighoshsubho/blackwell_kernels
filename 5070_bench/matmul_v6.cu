#include "common.h"
#include <assert.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int NUM_WARP_M, int NUM_WARP_N, int NUM_STAGES, typename InType, typename OutType>
__launch_bounds__((NUM_WARP_M * NUM_WARP_N + 4) * WARP_SIZE, 1) // 8 MMA warps + 4 TMA warps (for setmaxnreg)
__global__
void matmul_v6_kernel(
  const __grid_constant__ CUtensorMap A_tmap,
  const __grid_constant__ CUtensorMap B_tmap,
  OutType *C_ptr,
  int M, int N, int K
) {
  constexpr int WARP_M = BLOCK_M / NUM_WARP_M;
  constexpr int WARP_N = BLOCK_N / NUM_WARP_N;
  constexpr int MMA_K  = 32 / sizeof(InType);
  constexpr int NUM_K_BLOCKS = BLOCK_K / MMA_K;

  static_assert(BLOCK_M % NUM_WARP_M == 0);
  static_assert(BLOCK_N % NUM_WARP_N == 0);
  static_assert(WARP_M % MMA_M == 0);
  static_assert(WARP_N % MMA_N == 0);
  static_assert(NUM_K_BLOCKS % 2 == 0);

  const int tid     = threadIdx.x;
  const int bid     = blockIdx.x;
  const int warp_id = warp_uniform(tid / WARP_SIZE);
  const int lane_id = tid % WARP_SIZE;

  // threadblock swizzling to improve L2 cache hit rate
  constexpr int GROUP_M = 8;
  const int grid_m = cdiv(M, BLOCK_M);
  const int grid_n = cdiv(N, BLOCK_N);

  const int group_size  = GROUP_M * grid_n;
  const int group_id    = bid / group_size;
  const int group_off_m = group_id * GROUP_M;
  const int group_m     = std::min(grid_m - group_off_m, GROUP_M);

  const int bid_m = warp_uniform(group_off_m + ((bid % group_size) % group_m));
  const int bid_n = warp_uniform((bid % group_size) / group_m);

  const int off_m = bid_m * BLOCK_M;
  const int off_n = bid_n * BLOCK_N;

  constexpr int A_size  = BLOCK_M * BLOCK_K * sizeof(InType);
  constexpr int B_size  = BLOCK_N * BLOCK_K * sizeof(InType);
  constexpr int AB_size = A_size + B_size;

  // set up smem
  extern __shared__ __align__(1024) char smem[];
  const int smem_addr     = static_cast<int>(__cvta_generic_to_shared(smem));
  const int A_smem        = smem_addr;
  const int B_smem        = A_smem + A_size;
  const int tma_mbar_addr = smem_addr + NUM_STAGES * AB_size;
  const int mma_mbar_addr = tma_mbar_addr + NUM_STAGES * 8;

  if (warp_id == 0 && elect_sync()) {
    for (int i = 0; i < NUM_STAGES; i++) {
      mbarrier_init(tma_mbar_addr + i * 8, 1);
      mbarrier_init(mma_mbar_addr + i * 8, NUM_WARP_M * NUM_WARP_N * WARP_SIZE);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }

  __syncthreads();

  const int num_k_iters = cdiv(K, BLOCK_K);

  if (warp_id >= NUM_WARP_M * NUM_WARP_N) {
    // TMA warpgroup
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(24));
    if (warp_id == NUM_WARP_M * NUM_WARP_N && elect_sync()) {
      int stage_id = 0;
      int phase = 1;

      for (int iter_k = 0; iter_k < num_k_iters; iter_k++) {
        const int mbar_addr = tma_mbar_addr + stage_id * 8;
        const int off_k     = iter_k * BLOCK_K;

        if (!mbarrier_test_wait(mma_mbar_addr + stage_id * 8, phase))
          mbarrier_wait(mma_mbar_addr + stage_id * 8, phase);
        tma_2d_g2s(A_smem + stage_id * AB_size, &A_tmap, off_k, off_m, mbar_addr);
        tma_2d_g2s(B_smem + stage_id * AB_size, &B_tmap, off_k, off_n, mbar_addr);
        mbarrier_arrive_expect_tx(mbar_addr, AB_size);

        stage_id = (stage_id + 1) % NUM_STAGES;
        if (stage_id == 0)
          phase ^= 1;
      }
    }
  }
  else {
    // MMA warps (all 8 warps active = 2 warps per SM sub-partition, 240 regs/thread)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(240));
    const int warp_id_m = warp_id / NUM_WARP_N;
    const int warp_id_n = warp_id % NUM_WARP_N;

    using AccType = typename GetType<InType>::acc;

    // Double-buffered rmem for 1-step k_block software pipelining
    int A_rmem[2][WARP_M / MMA_M][4];
    int B_rmem[2][WARP_N / MMA_N][2];
    AccType acc[WARP_M / MMA_M][WARP_N / MMA_N][4] = {};

    const int A_smem_thread = A_smem + swizzle<BLOCK_K * sizeof(InType)>(
        warp_id_m * WARP_M + (lane_id % 16), lane_id / 16);
    const int B_smem_thread = B_smem + swizzle<BLOCK_K * sizeof(InType)>(
        warp_id_n * WARP_N + (lane_id / 16) * 8 + (lane_id % 8), (lane_id / 8) % 2);

    // #2: non-blocking mbarrier.test_wait peek + single-lane elect_sync()
    #define WAIT_TMA(s, p)                                                                   \
      do {                                                                                   \
        if (warp_id == 0 && elect_sync()) {                                                  \
          if (!mbarrier_test_wait(tma_mbar_addr + (s) * 8, (p)))                             \
            mbarrier_wait(tma_mbar_addr + (s) * 8, (p));                                     \
        }                                                                                    \
        asm volatile("bar.sync %0, %1;" :: "n"(1), "n"(NUM_WARP_M * NUM_WARP_N * WARP_SIZE)); \
      } while (0)

    int stage_id = 0;
    int phase = 0;

    // Prologue: wait for stage 0 and prefetch k_block = 0 into buf 0
    WAIT_TMA(stage_id, phase);
    {
      int A_addr = A_smem_thread + stage_id * AB_size;
      #pragma unroll
      for (int m = 0; m < WARP_M / MMA_M; m++) {
        ldmatrix_x4(A_rmem[0][m], A_addr);
        A_addr += MMA_M * BLOCK_K * sizeof(InType);
      }
      int B_addr = B_smem_thread + stage_id * AB_size;
      #pragma unroll
      for (int n = 0; n < WARP_N / MMA_N; n += 2) {
        ldmatrix_x4(B_rmem[0][n], B_addr);
        B_addr += 2 * MMA_N * BLOCK_K * sizeof(InType);
      }
    }

    // Hot loop: all K-tiles except the last (unroll=1 prevents cicc from blowing up ptxas regalloc)
    #pragma unroll 1
    for (int iter_k = 0; iter_k < num_k_iters - 1; iter_k++) {
      // k = 0, 1, 2 (pure unrolled register ping-pong, no barriers)
      #pragma unroll
      for (int k = 0; k < NUM_K_BLOCKS - 1; k++) {
        const int cur_buf  = k & 1;
        const int next_buf = (k + 1) & 1;

        int A_addr = (A_smem_thread + stage_id * AB_size) ^ ((k + 1) * 32);
        #pragma unroll
        for (int m = 0; m < WARP_M / MMA_M; m++) {
          ldmatrix_x4(A_rmem[next_buf][m], A_addr);
          A_addr += MMA_M * BLOCK_K * sizeof(InType);
        }
        int B_addr = (B_smem_thread + stage_id * AB_size) ^ ((k + 1) * 32);
        #pragma unroll
        for (int n = 0; n < WARP_N / MMA_N; n += 2) {
          ldmatrix_x4(B_rmem[next_buf][n], B_addr);
          B_addr += 2 * MMA_N * BLOCK_K * sizeof(InType);
        }

        #pragma unroll
        for (int m = 0; m < WARP_M / MMA_M; m++)
          #pragma unroll
          for (int n = 0; n < WARP_N / MMA_N; n++)
            mma<InType>(A_rmem[cur_buf][m], B_rmem[cur_buf][n], acc[m][n]);
      }

      // k = NUM_K_BLOCKS - 1 (cur_buf = 1, next_buf = 0): release current SMEM stage,
      // wait for next TMA stage, prefetch next tile's k=0 into buf 0, then MMA buf 1!
      mbarrier_arrive(mma_mbar_addr + stage_id * 8);
      stage_id = (stage_id + 1) % NUM_STAGES;
      if (stage_id == 0)
        phase ^= 1;
      WAIT_TMA(stage_id, phase);

      {
        int A_addr = A_smem_thread + stage_id * AB_size;
        #pragma unroll
        for (int m = 0; m < WARP_M / MMA_M; m++) {
          ldmatrix_x4(A_rmem[0][m], A_addr);
          A_addr += MMA_M * BLOCK_K * sizeof(InType);
        }
        int B_addr = B_smem_thread + stage_id * AB_size;
        #pragma unroll
        for (int n = 0; n < WARP_N / MMA_N; n += 2) {
          ldmatrix_x4(B_rmem[0][n], B_addr);
          B_addr += 2 * MMA_N * BLOCK_K * sizeof(InType);
        }
      }

      #pragma unroll
      for (int m = 0; m < WARP_M / MMA_M; m++)
        #pragma unroll
        for (int n = 0; n < WARP_N / MMA_N; n++)
          mma<InType>(A_rmem[1][m], B_rmem[1][n], acc[m][n]);
    }

    // Hoisted last K-tile
    #pragma unroll
    for (int k = 0; k < NUM_K_BLOCKS - 1; k++) {
      const int cur_buf  = k & 1;
      const int next_buf = (k + 1) & 1;

      int A_addr = (A_smem_thread + stage_id * AB_size) ^ ((k + 1) * 32);
      #pragma unroll
      for (int m = 0; m < WARP_M / MMA_M; m++) {
        ldmatrix_x4(A_rmem[next_buf][m], A_addr);
        A_addr += MMA_M * BLOCK_K * sizeof(InType);
      }
      int B_addr = (B_smem_thread + stage_id * AB_size) ^ ((k + 1) * 32);
      #pragma unroll
      for (int n = 0; n < WARP_N / MMA_N; n += 2) {
        ldmatrix_x4(B_rmem[next_buf][n], B_addr);
        B_addr += 2 * MMA_N * BLOCK_K * sizeof(InType);
      }

      #pragma unroll
      for (int m = 0; m < WARP_M / MMA_M; m++)
        #pragma unroll
        for (int n = 0; n < WARP_N / MMA_N; n++)
          mma<InType>(A_rmem[cur_buf][m], B_rmem[cur_buf][n], acc[m][n]);
    }

    mbarrier_arrive(mma_mbar_addr + stage_id * 8);
    #pragma unroll
    for (int m = 0; m < WARP_M / MMA_M; m++)
      #pragma unroll
      for (int n = 0; n < WARP_N / MMA_N; n++)
        mma<InType>(A_rmem[1][m], B_rmem[1][n], acc[m][n]);

    #undef WAIT_TMA

    // epilogue
    C_ptr += (off_m + warp_id_m * WARP_M) * N + (off_n + warp_id_n * WARP_N);
    for (int m = 0; m < WARP_M / MMA_M; m++)
      for (int n = 0; n < WARP_N / MMA_N; n++) {
        const int row = m * MMA_M + (lane_id / 4);
        const int col = n * MMA_N + (lane_id % 4) * 2;

        if constexpr (std::is_same_v<InType, nv_bfloat16>) {
          static_assert(std::is_same_v<OutType, nv_bfloat16>);
          float *regs = acc[m][n];
          reinterpret_cast<nv_bfloat162 *>(C_ptr + ((row + 0) * N + col))[0] = __float22bfloat162_rn({regs[0], regs[1]});
          reinterpret_cast<nv_bfloat162 *>(C_ptr + ((row + 8) * N + col))[0] = __float22bfloat162_rn({regs[2], regs[3]});
        }

        if constexpr (std::is_same_v<InType, int8_t>) {
          static_assert(std::is_same_v<OutType, int>);
          int *regs = acc[m][n];
          reinterpret_cast<int2 *>(C_ptr + ((row + 0) * N + col))[0] = int2{regs[0], regs[1]};
          reinterpret_cast<int2 *>(C_ptr + ((row + 8) * N + col))[0] = int2{regs[2], regs[3]};
        }
      }
  }
}

void matmul_v6_bf16(const nv_bfloat16 *A_ptr, const nv_bfloat16 *B_ptr, nv_bfloat16 *C_ptr, int M, int N, int K) {
  const int BLOCK_M = 256, BLOCK_N = 128, BLOCK_K = 64;
  const int NUM_WARP_M = 4, NUM_WARP_N = 2;
  const int NUM_STAGES = 2;

  auto kernel = matmul_v6_kernel<BLOCK_M, BLOCK_N, BLOCK_K, NUM_WARP_M, NUM_WARP_N, NUM_STAGES, nv_bfloat16, nv_bfloat16>;

  const int TB_SIZE   = (NUM_WARP_M * NUM_WARP_N + 4) * WARP_SIZE;
  const int grid_size = cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N);
  const int smem_size = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(nv_bfloat16) * NUM_STAGES
                      + NUM_STAGES * 2 * 8;

  CUtensorMap A_tmap, B_tmap;
  init_tensor_map(&A_tmap, A_ptr, M, K, BLOCK_M, BLOCK_K);
  init_tensor_map(&B_tmap, B_ptr, N, K, BLOCK_N, BLOCK_K);

  launch_kernel(kernel, grid_size, TB_SIZE, smem_size, A_tmap, B_tmap, C_ptr, M, N, K);
}

void matmul_v6_int8(const int8_t *A_ptr, const int8_t *B_ptr, int *C_ptr, int M, int N, int K) {
  const int BLOCK_M = 256, BLOCK_N = 128, BLOCK_K = 128;
  const int NUM_WARP_M = 4, NUM_WARP_N = 2;
  const int NUM_STAGES = 2;

  auto kernel = matmul_v6_kernel<BLOCK_M, BLOCK_N, BLOCK_K, NUM_WARP_M, NUM_WARP_N, NUM_STAGES, int8_t, int>;

  const int TB_SIZE   = (NUM_WARP_M * NUM_WARP_N + 4) * WARP_SIZE;
  const int grid_size = cdiv(M, BLOCK_M) * cdiv(N, BLOCK_N);
  const int smem_size = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(int8_t) * NUM_STAGES
                      + NUM_STAGES * 2 * 8;

  CUtensorMap A_tmap, B_tmap;
  init_tensor_map(&A_tmap, A_ptr, M, K, BLOCK_M, BLOCK_K);
  init_tensor_map(&B_tmap, B_ptr, N, K, BLOCK_N, BLOCK_K);

  launch_kernel(kernel, grid_size, TB_SIZE, smem_size, A_tmap, B_tmap, C_ptr, M, N, K);
}
