#include "common.h"
#include <assert.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int NUM_WARP_M, int NUM_WARP_N, int NUM_STAGES, typename InType, typename OutType>
__launch_bounds__((2 * NUM_WARP_M * NUM_WARP_N + 1) * WARP_SIZE, 1) // 2 MMA warpgroups (8 warps) + 1 TMA warp = 288 threads
__global__
void matmul_v5_kernel(
  const __grid_constant__ CUtensorMap A_tmap,
  const __grid_constant__ CUtensorMap B_tmap,
  OutType *C_ptr,
  int M, int N, int K
) {
  constexpr int NUM_MMA_WG = 2;
  constexpr int WG_WARPS   = NUM_WARP_M * NUM_WARP_N; // 4 warps per consumer group
  constexpr int WG_THREADS = WG_WARPS * WARP_SIZE;    // 128 threads

  constexpr int WARP_M = BLOCK_M / NUM_WARP_M;
  constexpr int WARP_N = BLOCK_N / NUM_WARP_N;
  constexpr int MMA_K  = 32 / sizeof(InType);

  static_assert(BLOCK_M % NUM_WARP_M == 0);
  static_assert(BLOCK_N % NUM_WARP_N == 0);
  static_assert(WARP_M % MMA_M == 0);
  static_assert(WARP_N % MMA_N == 0);

  const int tid     = threadIdx.x;
  const int bid     = blockIdx.x;
  const int warp_id = warp_uniform(tid / WARP_SIZE);
  const int lane_id = tid % WARP_SIZE;

  // Each CTA covers (2 * BLOCK_M) x BLOCK_N = 256 x 128
  constexpr int CTA_M   = NUM_MMA_WG * BLOCK_M;
  constexpr int GROUP_M = 8;
  const int grid_m = cdiv(M, CTA_M);
  const int grid_n = cdiv(N, BLOCK_N);

  const int group_size  = GROUP_M * grid_n;
  const int group_id    = bid / group_size;
  const int group_off_m = group_id * GROUP_M;
  const int group_m     = std::min(grid_m - group_off_m, GROUP_M);

  const int bid_m = warp_uniform(group_off_m + ((bid % group_size) % group_m));
  const int bid_n = warp_uniform((bid % group_size) / group_m);

  const int off_m_cta = bid_m * CTA_M;
  const int off_n     = bid_n * BLOCK_N;

  constexpr int A_size  = BLOCK_M * BLOCK_K * sizeof(InType);
  constexpr int B_size  = BLOCK_N * BLOCK_K * sizeof(InType);
  constexpr int AB_size = A_size + B_size;

  // Shared memory layout: 3 stages of (A + B), then mbarriers
  extern __shared__ __align__(1024) char smem[];
  const int smem_addr         = static_cast<int>(__cvta_generic_to_shared(smem));
  const int A_smem            = smem_addr;
  const int B_smem            = A_smem + A_size;
  const int tma_mbar_addr     = smem_addr + NUM_STAGES * AB_size;
  const int mma_mbar_addr     = tma_mbar_addr + NUM_STAGES * 8;
  const int wg_turn_mbar_addr = mma_mbar_addr + NUM_STAGES * 8; // 1 mbarrier: WG0 -> WG1

  if (warp_id == 0 && elect_sync()) {
    for (int i = 0; i < NUM_STAGES; i++) {
      mbarrier_init(tma_mbar_addr + i * 8, 1);
      mbarrier_init(mma_mbar_addr + i * 8, WG_THREADS);
    }
    mbarrier_init(wg_turn_mbar_addr, 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();

  const int num_k_iters = cdiv(K, BLOCK_K);

  if (warp_id == NUM_MMA_WG * WG_WARPS) {
    // TMA producer warp (warp 8): streams half 0 (for WG0), then half 1 (for WG1)
    if (elect_sync()) {
      int stage_id = 0;
      int phase    = 1;

      for (int half = 0; half < NUM_MMA_WG; half++) {
        const int off_m = off_m_cta + half * BLOCK_M;

        for (int iter_k = 0; iter_k < num_k_iters; iter_k++) {
          const int mbar_addr = tma_mbar_addr + stage_id * 8;
          const int off_k     = iter_k * BLOCK_K;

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
    // MMA consumer warpgroups: WG0 (warps 0..3) = top 128x128, WG1 (warps 4..7) = bottom 128x128
    const int wg_id         = warp_id / WG_WARPS;       // 0 or 1
    const int local_warp_id = warp_id % WG_WARPS;       // 0..3
    const int warp_id_m     = local_warp_id / NUM_WARP_N;
    const int warp_id_n     = local_warp_id % NUM_WARP_N;

    using AccType = typename GetType<InType>::acc;

    int A_rmem[BLOCK_K / MMA_K][WARP_M / MMA_M][4];
    int B_rmem[BLOCK_K / MMA_K][WARP_N / MMA_N][2];
    AccType acc[WARP_M / MMA_M][WARP_N / MMA_N][4] = {};

    const int A_smem_thread = A_smem + swizzle<BLOCK_K * sizeof(InType)>(
        warp_id_m * WARP_M + (lane_id % 16), lane_id / 16);
    const int B_smem_thread = B_smem + swizzle<BLOCK_K * sizeof(InType)>(
        warp_id_n * WARP_N + (lane_id / 16) * 8 + (lane_id % 8), (lane_id / 8) % 2);

    auto wg_bar_sync = [&]() {
      if (wg_id == 0)
        asm volatile("bar.sync 1, %0;" :: "n"(WG_THREADS));
      else
        asm volatile("bar.sync 2, %0;" :: "n"(WG_THREADS));
    };

    // WG1 waits until WG0 finishes its K-loop; WG0 starts immediately
    if (wg_id == 1) {
      if (local_warp_id == 0 && elect_sync())
        mbarrier_wait(wg_turn_mbar_addr, 0);
      wg_bar_sync();
    }

    // Starting ring-buffer slot: WG0 starts at tick 0, WG1 starts at tick num_k_iters
    const int k_tick = wg_id * num_k_iters;
    int stage_id = k_tick % NUM_STAGES;
    int phase    = (k_tick / NUM_STAGES) & 1;

    for (int iter_k = 0; iter_k < num_k_iters; iter_k++) {
      if (local_warp_id == 0 && elect_sync())
        mbarrier_wait(tma_mbar_addr + stage_id * 8, phase);
      wg_bar_sync();

      for (int k = 0; k < BLOCK_K / MMA_K; k++) {
        int A_addr = (A_smem_thread + stage_id * AB_size) ^ (k * 32);
        for (int m = 0; m < WARP_M / MMA_M; m++) {
          ldmatrix_x4(A_rmem[k][m], A_addr);
          A_addr += MMA_M * BLOCK_K * sizeof(InType);
        }

        int B_addr = (B_smem_thread + stage_id * AB_size) ^ (k * 32);
        for (int n = 0; n < WARP_N / MMA_N; n += 2) {
          ldmatrix_x4(B_rmem[k][n], B_addr);
          B_addr += 2 * MMA_N * BLOCK_K * sizeof(InType);
        }

        if (k == BLOCK_K / MMA_K - 1)
          mbarrier_arrive(mma_mbar_addr + stage_id * 8);

        for (int m = 0; m < WARP_M / MMA_M; m++)
          for (int n = 0; n < WARP_N / MMA_N; n++)
            mma<InType>(A_rmem[k][m], B_rmem[k][n], acc[m][n]);
      }

      stage_id = (stage_id + 1) % NUM_STAGES;
      if (stage_id == 0)
        phase ^= 1;
    }

    // WG0 wakes WG1 BEFORE running WG0's epilogue
    if (wg_id == 0) {
      wg_bar_sync();
      if (local_warp_id == 0 && elect_sync())
        mbarrier_arrive(wg_turn_mbar_addr);
    }

    // Epilogue (WG0's epilogue overlaps with WG1's MMA mainloop)
    const int off_m = off_m_cta + wg_id * BLOCK_M;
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

void matmul_v5_bf16(const nv_bfloat16 *A_ptr, const nv_bfloat16 *B_ptr, nv_bfloat16 *C_ptr, int M, int N, int K) {
  const int BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 64;
  const int NUM_WARP_M = 2, NUM_WARP_N = 2;
  const int NUM_STAGES = 3;

  auto kernel = matmul_v5_kernel<BLOCK_M, BLOCK_N, BLOCK_K, NUM_WARP_M, NUM_WARP_N, NUM_STAGES, nv_bfloat16, nv_bfloat16>;

  const int TB_SIZE   = (2 * NUM_WARP_M * NUM_WARP_N + 1) * WARP_SIZE; // 288
  const int grid_size = cdiv(M, 2 * BLOCK_M) * cdiv(N, BLOCK_N);
  const int smem_size = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(nv_bfloat16) * NUM_STAGES
                      + (NUM_STAGES * 2 + 1) * 8;

  CUtensorMap A_tmap, B_tmap;
  init_tensor_map(&A_tmap, A_ptr, M, K, BLOCK_M, BLOCK_K);
  init_tensor_map(&B_tmap, B_ptr, N, K, BLOCK_N, BLOCK_K);

  launch_kernel(kernel, grid_size, TB_SIZE, smem_size, A_tmap, B_tmap, C_ptr, M, N, K);
}

void matmul_v5_int8(const int8_t *A_ptr, const int8_t *B_ptr, int *C_ptr, int M, int N, int K) {
  const int BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 128;
  const int NUM_WARP_M = 2, NUM_WARP_N = 2;
  const int NUM_STAGES = 3;

  auto kernel = matmul_v5_kernel<BLOCK_M, BLOCK_N, BLOCK_K, NUM_WARP_M, NUM_WARP_N, NUM_STAGES, int8_t, int>;

  const int TB_SIZE   = (2 * NUM_WARP_M * NUM_WARP_N + 1) * WARP_SIZE; // 288
  const int grid_size = cdiv(M, 2 * BLOCK_M) * cdiv(N, BLOCK_N);
  const int smem_size = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(int8_t) * NUM_STAGES
                      + (NUM_STAGES * 2 + 1) * 8;

  CUtensorMap A_tmap, B_tmap;
  init_tensor_map(&A_tmap, A_ptr, M, K, BLOCK_M, BLOCK_K);
  init_tensor_map(&B_tmap, B_ptr, N, K, BLOCK_N, BLOCK_K);

  launch_kernel(kernel, grid_size, TB_SIZE, smem_size, A_tmap, B_tmap, C_ptr, M, N, K);
}
