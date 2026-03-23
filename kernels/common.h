#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <iostream>
#include <vector>
#include <random>

inline constexpr int WARP_SIZE = 32;
inline constexpr int MMA_M = 16;
inline constexpr int MMA_N = 8;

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

__device__ __forceinline__ void mma_f16_f16(
    int A[4], int B[2], __half2 C[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%8, %9};\n"
        : "=r"(reinterpret_cast<int&>(C[0])), "=r"(reinterpret_cast<int&>(C[1]))
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),
          "r"(B[0]), "r"(B[1]),
          "r"(reinterpret_cast<const int&>(C[0])), "r"(reinterpret_cast<const int&>(C[1]))
    );
}

__device__ inline
void mma_bf16_fp32(int A[4], int B[2], float *C) {
    
    int *D = reinterpret_cast<int *>(C);
    
    // PTX assembly for bfloat16 MMA with fp32 accumulation
    // Format: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, "      // output: 4 fp32 values (C/D)
                "{%4, %5, %6, %7}, "      // input A: 4 registers containing bf16 values
                "{%8, %9}, "              // input B: 2 registers containing bf16 values  
                "{%10, %11, %12, %13};"   // input C: 4 fp32 accumulator values
                : "=r"(D[0]), "=r"(D[1]), "=r"(D[2]), "=r"(D[3])  // outputs
                : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),     // A matrix
                  "r"(B[0]), "r"(B[1]),                            // B matrix
                  "r"(D[0]), "r"(D[1]), "r"(D[2]), "r"(D[3]));    // C accumulator (input)
}

__device__ inline
void mma_f16_fp32(int A[4], int B[2], float *C) {
    
    int *D = reinterpret_cast<int *>(C);
    
    // PTX assembly for bfloat16 MMA with fp32 accumulation
    // Format: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, "      // output: 4 fp32 values (C/D)
                "{%4, %5, %6, %7}, "      // input A: 4 registers containing bf16 values
                "{%8, %9}, "              // input B: 2 registers containing bf16 values  
                "{%10, %11, %12, %13};"   // input C: 4 fp32 accumulator values
                : "=r"(D[0]), "=r"(D[1]), "=r"(D[2]), "=r"(D[3])  // outputs
                : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),     // A matrix
                  "r"(B[0]), "r"(B[1]),                            // B matrix
                  "r"(D[0]), "r"(D[1]), "r"(D[2]), "r"(D[3]));    // C accumulator (input)
}

template <typename TypeAB>
__device__ inline
void mma_mxf4(int A[4], int B[2], float C[4],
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