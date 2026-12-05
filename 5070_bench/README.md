# RTX 5070 (SM120) BF16 Matmul Kernels

CUDA BF16 GEMM kernels (`A` row-major `[M, K]`, `B` col-major `[K, N]`, FP32 accumulation) targeting NVIDIA GeForce Blackwell (`sm_120a`), benchmarked on an **RTX 5070** (48 SMs, 48 MB L2, ~70 TFLOPS dense BF16 peak).

## Acknowledgement

`common.h` and the baseline kernels (`v0`–`v3`) are adapted from **gaunerst**'s [learn-cuda](https://github.com/gau-nernst/learn-cuda) (`02_matmul_sm120`). `v4`–`v7` and the `#ifdef ENABLE_PROFILER` intra-CTA `%clock64` profiler (`profiler.h`, `v4_prof.cu`) extend that baseline.

## Kernel Summary

- **`v0` (`matmul_v0.cu`)**: Multi-stage `cp.async` GMEM→SMEM with swizzled shared memory, `ldmatrix.x4`, and `mma.sync.m16n8k16`.
- **`v1` (`matmul_v1.cu`)**: Replaces `cp.async` with 2D TMA bulk tensor loads (`cp.async.bulk.tensor.2d`) synchronized via `mbarrier`.
- **`v2` (`matmul_v2.cu`)**: Warp specialization (8 MMA warps + 1 dedicated TMA producer warp) on `256×128×64` tiles (2 stages).
- **`v3` (`matmul_v3.cu`)**: Persistent CTA loop with `setmaxnreg` (240 regs for 8 MMA warps, 24 regs for the TMA warpgroup).
- **`v4` (`matmul_v4.cu`)**: Persistent 2-warpgroup ping-pong (`128×128×64`, 3 stages) overlapping one warpgroup's epilogue with the other's MMA mainloop.
- **`v5` (`matmul_v5.cu`)**: Non-persistent `v2`-style 2-warpgroup ping-pong (9 warps, no `setmaxnreg`, 1 CTA = two `128×128` halves).
- **`v6` (`matmul_v6.cu`)**: `v2` + 1-step `k_block` double-buffered `ldmatrix` prefetching (`A_rmem[2]`/`B_rmem[2]`), `mbarrier.test_wait` peeking, and `setmaxnreg 240/24`.
- **`v7` (`matmul_v7.cu`)**: `v4` 2-warpgroup ping-pong combined with `v6`'s 1-step `k_block` prefetching and `mbarrier.test_wait` peeking.
- **`v4_prof.cu` + `profiler.h`**: Compile-time gated (`-DENABLE_PROFILER`) `%clock64` intra-CTA warp profiler (register-buffered, single 16B `uint4` store on `stop()`, zero overhead when disabled).

## Benchmark Results (RTX 5070, BF16, 64 MB L2 Flush)

Environment: **CUDA 12.9 (`sm_120a`)**, **PyTorch `2.11.0+cu128` (cuBLAS)**, **CUTLASS CuTe DSL `4.9.0`** (`blackwell_geforce/kernel/dense_gemm/dense_gemm.py`, `128×256×64`, `ab_stage=1, epi_stage=2`). All kernels verified against FP32 reference (`MaxDiff ≤ 0.0005`). Values are median **TFLOPS** (`ratio vs cuBLAS`):

| Kernel | `2048×2048×2048` | `4096×4096×4096` | `8192×8192×8192` | `2048×4096×4096` |
|---|---:|---:|---:|---:|
| **cuBLAS** (`torch.mm`, PyTorch 2.11.0+cu128) | **60.63** (1.00×) | **67.29** (1.00×) | **69.59** (1.00×) | 62.21 (1.00×) |
| **CuTe DSL 4.9.0** (`128×256×64`) | 52.38 (0.86×) | 59.37 (0.88×) | 59.13 (0.85×) | 54.19 (0.87×) |
| **`v0`** (`cp.async`) | 55.99 (0.92×) | 62.72 (0.93×) | 64.90 (0.93×) | 57.37 (0.92×) |
| **`v1`** (TMA) | 58.12 (0.96×) | 65.45 (0.97×) | 67.90 (0.98×) | 59.81 (0.96×) |
| **`v2`** (warp spec) | 58.52 (0.97×) | 66.03 (0.98×) | 68.54 (0.98×) | 60.42 (0.97×) |
| **`v3`** (persistent) | 58.53 (0.97×) | 60.55 (0.90×) | 61.23 (0.88×) | 60.20 (0.97×) |
| **`v4`** (ping-pong 2×WG) | 58.12 (0.96×) | 64.57 (0.96×) | 66.53 (0.96×) | 64.26 (1.03×) |
| **`v5`** (v2 ping-pong 2×WG) | 56.55 (0.93×) | 63.41 (0.94×) | 65.29 (0.94×) | 58.02 (0.93×) |
| **`v6`** (v2 + k-prefetch) | 59.79 (0.99×) | 67.24 (**1.00×**) | 69.44 (**1.00×**) | 61.53 (0.99×) |
| **`v7`** (v4 pp + k-prefetch) | 58.53 (0.97×) | 65.07 (0.97×) | 66.78 (0.96×) | **64.73 (1.04×)** |

## Build & Run

```bash
nvcc -O3 -std=c++17 -lineinfo --expt-relaxed-constexpr \
  -gencode=arch=compute_120a,code=sm_120a \
  main.cpp matmul_v0.cu matmul_v1.cu matmul_v2.cu matmul_v3.cu \
  matmul_v4.cu matmul_v5.cu matmul_v6.cu matmul_v7.cu \
  -L/usr/lib/wsl/lib -lcuda \
  -o bench_all

./bench_all                 # default shape suite
./bench_all 4096 4096 4096  # custom M N K
```
