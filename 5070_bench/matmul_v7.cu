#include "common.h"
#include <assert.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>

namespace {
struct TileOffsetV7 { int m, n; };
}

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int NUM_WARP_M, int NUM_WARP_N, int NUM_STAGES, typename InType, typename OutType>
__launch_bounds__((2 * NUM_WARP_M * NUM_WARP_N + 4) * WARP_SIZE, 1) // 2 MMA warpgroups + 1 TMA warpgroup
__global__
void matmul_v7_kernel(
  const __grid_constant__ CUtensorMap A_tmap,
  const __grid_constant__ CUtensorMap B_tmap,
  OutType *C_ptr,
  int M, int N, int K
) {
  constexpr int NUM_MMA_WG   = 2;
  constexpr int WG_WARPS     = NUM_WARP_M * NUM_WARP_N;
  constexpr int WG_THREADS   = WG_WARPS * WARP_SIZE;

  constexpr int WARP_M       = BLOCK_M / NUM_WARP_M;
  constexpr int WARP_N       = BLOCK_N / NUM_WARP_N;
  constexpr int MMA_K        = 32 / sizeof(InType);
  constexpr int NUM_K_BLOCKS = BLOCK_K / MMA_K;

  static_assert(BLOCK_M % NUM_WARP_M == 0);
  static_assert(BLOCK_N % NUM_WARP_N == 0);
  static_assert(WARP_M % MMA_M == 0);
  static_assert(WARP_N % MMA_N == 0);
  static_assert(NUM_K_BLOCKS % 2 == 0);

  const int tid     = threadIdx.x;
  const int warp_id = warp_uniform(tid / WARP_SIZE);
  const int lane_id = tid % WARP_SIZE;

  // threadblock swizzling to improve L2 cache hit rate
  constexpr int GROUP_M = 8;
  const int grid_m = cdiv(M, BLOCK_M);
  const int grid_n = cdiv(N, BLOCK_N);
  const int group_size = GROUP_M * grid_n;

  auto compute_off_mn = [&](int bid) -> TileOffsetV7 {
    const int group_id = bid / group_size;
    const int group_off_m = group_id * GROUP_M;
    const int group_m = std::min(grid_m - group_off_m, GROUP_M);

    const int bid_m = warp_uniform(group_off_m + ((bid % group_size) % group_m));
    const int bid_n = warp_uniform((bid % group_size) / group_m);
    return {bid_m * BLOCK_M, bid_n * BLOCK_N};
  };

  constexpr int A_size  = BLOCK_M * BLOCK_K * sizeof(InType);
  constexpr int B_size  = BLOCK_N * BLOCK_K * sizeof(InType);
  constexpr int AB_size = A_size + B_size;

  // set up smem
  extern __shared__ __align__(1024) char smem[];
  const int smem_addr         = static_cast<int>(__cvta_generic_to_shared(smem));
  const int A_smem            = smem_addr;
  const int B_smem            = A_smem + A_size;
  const int tma_mbar_addr     = smem_addr + NUM_STAGES * AB_size;
  const int mma_mbar_addr     = tma_mbar_addr + NUM_STAGES * 8;
  const int wg_turn_mbar_addr = mma_mbar_addr + NUM_STAGES * 8; // 2 mbarriers: [0]=WG0, [1]=WG1

  if (warp_id == 0 && elect_sync()) {
    for (int i = 0; i < NUM_STAGES; i++) {
      mbarrier_init(tma_mbar_addr + i * 8, 1);
      mbarrier_init(mma_mbar_addr + i * 8, WG_THREADS);
    }
    mbarrier_init(wg_turn_mbar_addr + 0 * 8, 1);
    mbarrier_init(wg_turn_mbar_addr + 1 * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;");

    // Unlock WG0 immediately for tile 0; WG1 waits until WG0 finishes tile 0's K-loop
    mbarrier_arrive(wg_turn_mbar_addr + 0 * 8);
  }

  __syncthreads();

  const int num_k_iters = cdiv(K, BLOCK_K);

  if (warp_id >= NUM_MMA_WG * WG_WARPS) {
    // TMA warpgroup (WG2: warps 8..11, only 1 thread active)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(24));

    if (warp_id == NUM_MMA_WG * WG_WARPS && elect_sync()) {
      int stage_id = 0;
      int phase = 1;

      for (int bid = blockIdx.x; bid < grid_m * grid_n; bid += gridDim.x) {
        auto [off_m, off_n] = compute_off_mn(bid);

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
  }
  else {
    // MMA consumer warpgroups (WG0: warps 0..3, WG1: warps 4..7)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(240));

    const int wg_id         = warp_id / WG_WARPS;       // 0 or 1
    const int local_warp_id = warp_id % WG_WARPS;       // 0..3
    const int warp_id_m     = local_warp_id / NUM_WARP_N;
    const int warp_id_n     = local_warp_id % NUM_WARP_N;

    using AccType = typename GetType<InType>::acc;

    // Double-buffered rmem for 1-step k_block software pipelining
    int A_rmem[2][WARP_M / MMA_M][4];
    int B_rmem[2][WARP_N / MMA_N][2];
    AccType acc[WARP_M / MMA_M][WARP_N / MMA_N][4];

    const int A_smem_thread = A_smem + swizzle<BLOCK_K * sizeof(InType)>(
        warp_id_m * WARP_M + (lane_id % 16), lane_id / 16);
    const int B_smem_thread = B_smem + swizzle<BLOCK_K * sizeof(InType)>(
        warp_id_n * WARP_N + (lane_id / 16) * 8 + (lane_id % 8), (lane_id / 8) % 2);

    #define WG_BAR_SYNC()                                         \
      do {                                                        \
        if (wg_id == 0)                                           \
          asm volatile("bar.sync 1, %0;" :: "n"(WG_THREADS));     \
        else                                                      \
          asm volatile("bar.sync 2, %0;" :: "n"(WG_THREADS));     \
      } while (0)

    #define WAIT_TMA_V7(s, p)                                     \
      do {                                                        \
        if (local_warp_id == 0 && elect_sync()) {                 \
          if (!mbarrier_test_wait(tma_mbar_addr + (s) * 8, (p)))  \
            mbarrier_wait(tma_mbar_addr + (s) * 8, (p));          \
        }                                                         \
        WG_BAR_SYNC();                                            \
      } while (0)

    int turn_phase = 0;
    int local_tile = 0;

    // Ping-pong persistent loop
    for (int bid = blockIdx.x + wg_id * gridDim.x;
         bid < grid_m * grid_n;
         bid += NUM_MMA_WG * gridDim.x, local_tile++) {

      // Wait for our warpgroup's turn to enter the Tensor Core mainloop
      if (local_warp_id == 0 && elect_sync()) {
        if (!mbarrier_test_wait(wg_turn_mbar_addr + wg_id * 8, turn_phase))
          mbarrier_wait(wg_turn_mbar_addr + wg_id * 8, turn_phase);
      }
      WG_BAR_SYNC();
      turn_phase ^= 1;

      memset(acc, 0, (WARP_M / MMA_M) * (WARP_N / MMA_N) * 4 * sizeof(AccType));

      const int k_tick = (NUM_MMA_WG * local_tile + wg_id) * num_k_iters;
      int stage_id = k_tick % NUM_STAGES;
      int phase    = (k_tick / NUM_STAGES) & 1;

      // Prologue: wait for first TMA stage of this tile and prefetch k=0 into buf 0
      WAIT_TMA_V7(stage_id, phase);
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

      // Hot loop: all K-tiles except the last
      #pragma unroll 1
      for (int iter_k = 0; iter_k < num_k_iters - 1; iter_k++) {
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

        // k = NUM_K_BLOCKS - 1: release current SMEM stage, wait next TMA stage,
        // prefetch next K-tile's k=0 into buf 0, then MMA buf 1
        mbarrier_arrive(mma_mbar_addr + stage_id * 8);
        stage_id = (stage_id + 1) % NUM_STAGES;
        if (stage_id == 0)
          phase ^= 1;
        WAIT_TMA_V7(stage_id, phase);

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

      // Hand off mainloop to the OTHER warpgroup BEFORE our epilogue
      WG_BAR_SYNC();
      if (local_warp_id == 0 && elect_sync())
        mbarrier_arrive(wg_turn_mbar_addr + (wg_id ^ 1) * 8);

      // epilogue (runs in parallel with the other warpgroup's MMA mainloop)
      auto [off_m, off_n] = compute_off_mn(bid);
      OutType *this_C_ptr = C_ptr + ((off_m + warp_id_m * WARP_M) * N + (off_n + warp_id_n * WARP_N));
      for (int m = 0; m < WARP_M / MMA_M; m++)
        for (int n = 0; n < WARP_N / MMA_N; n++) {
          const int row = m * MMA_M + (lane_id / 4);
          const int col = n * MMA_N + (lane_id % 4) * 2;

          if constexpr (std::is_same_v<InType, nv_bfloat16>) {
            static_assert(std::is_same_v<OutType, nv_bfloat16>);
            float *regs = acc[m][n];
            reinterpret_cast<nv_bfloat162 *>(this_C_ptr + ((row + 0) * N + col))[0] = __float22bfloat162_rn({regs[0], regs[1]});
            reinterpret_cast<nv_bfloat162 *>(this_C_ptr + ((row + 8) * N + col))[0] = __float22bfloat162_rn({regs[2], regs[3]});
          }

          if constexpr (std::is_same_v<InType, int8_t>) {
            static_assert(std::is_same_v<OutType, int>);
            int *regs = acc[m][n];
            reinterpret_cast<int2 *>(this_C_ptr + ((row + 0) * N + col))[0] = int2{regs[0], regs[1]};
            reinterpret_cast<int2 *>(this_C_ptr + ((row + 8) * N + col))[0] = int2{regs[2], regs[3]};
          }
        }
    }

    #undef WAIT_TMA_V7
    #undef WG_BAR_SYNC
  }
}

void matmul_v7_bf16(const nv_bfloat16 *A_ptr, const nv_bfloat16 *B_ptr, nv_bfloat16 *C_ptr, int M, int N, int K) {
  const int BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 64;
  const int NUM_WARP_M = 2, NUM_WARP_N = 2;
  const int NUM_STAGES = 3;

  auto kernel = matmul_v7_kernel<BLOCK_M, BLOCK_N, BLOCK_K, NUM_WARP_M, NUM_WARP_N, NUM_STAGES, nv_bfloat16, nv_bfloat16>;

  const int TB_SIZE = (2 * NUM_WARP_M * NUM_WARP_N + 4) * WARP_SIZE;
  int grid_size = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&grid_size, cudaDevAttrMultiProcessorCount, 0));
  const int smem_size = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(nv_bfloat16) * NUM_STAGES
                      + (NUM_STAGES * 2 + 2) * 8;

  CUtensorMap A_tmap, B_tmap;
  init_tensor_map(&A_tmap, A_ptr, M, K, BLOCK_M, BLOCK_K);
  init_tensor_map(&B_tmap, B_ptr, N, K, BLOCK_N, BLOCK_K);

  launch_kernel(kernel, grid_size, TB_SIZE, smem_size, A_tmap, B_tmap, C_ptr, M, N, K);
}

void matmul_v7_int8(const int8_t *A_ptr, const int8_t *B_ptr, int *C_ptr, int M, int N, int K) {
  const int BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 128;
  const int NUM_WARP_M = 2, NUM_WARP_N = 2;
  const int NUM_STAGES = 3;

  auto kernel = matmul_v7_kernel<BLOCK_M, BLOCK_N, BLOCK_K, NUM_WARP_M, NUM_WARP_N, NUM_STAGES, int8_t, int>;

  const int TB_SIZE = (2 * NUM_WARP_M * NUM_WARP_N + 4) * WARP_SIZE;
  int grid_size = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&grid_size, cudaDevAttrMultiProcessorCount, 0));
  const int smem_size = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(int8_t) * NUM_STAGES
                      + (NUM_STAGES * 2 + 2) * 8;

  CUtensorMap A_tmap, B_tmap;
  init_tensor_map(&A_tmap, A_ptr, M, K, BLOCK_M, BLOCK_K);
  init_tensor_map(&B_tmap, B_ptr, N, K, BLOCK_N, BLOCK_K);

  launch_kernel(kernel, grid_size, TB_SIZE, smem_size, A_tmap, B_tmap, C_ptr, M, N, K);
}
