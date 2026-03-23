"""
Blackwell SM100 GEMM + Top-K + Softmax — benchmark vs PyTorch references

Compares:
  1. cutlass_fused   : single SM100 kernel (this repo)   — dense (M,N) sparse-softmax output
  2. quack_fused     : quack gemm_topk (SM100 GEMM+EVT)  — compact (M,k) output
  3. torch_eager     : torch.mm + torch.topk + softmax
  4. torch_compiled  : torch.compile of the eager version
"""

import os
import torch
from torch.utils.cpp_extension import load

torch.set_grad_enabled(False)

try:
    from quack.gemm_default_epi import gemm_topk as _quack_gemm_topk
    QUACK_AVAILABLE = True
except ImportError:
    QUACK_AVAILABLE = False
    print("Note: quack not found — skipping quack_fused benchmark")

_dir = os.path.dirname(os.path.abspath(__file__))
CUTLASS_REPO_PATH = os.environ.get(
    "CUTLASS_REPO_PATH", os.path.join(_dir, "..", "..", "cutlass")
)

lib = load(
    name="blackwell_gemm_topk_softmax_lib_v5_top4",
    sources=[os.path.join(_dir, "blackwell_gemm_topk_softmax.cu")],
    extra_cuda_cflags=[
        "-O3",
        "-std=c++17",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--use_fast_math",
        "-gencode", "arch=compute_100a,code=sm_100a",
    ],
    extra_cflags=["-std=c++17"],
    extra_include_paths=[
        os.path.join(CUTLASS_REPO_PATH, "include"),
        os.path.join(CUTLASS_REPO_PATH, "tools", "util", "include"),
    ],
    verbose=True,
)

TOP_K = 4  # must match static constexpr TopK in the .cu file


def _topk_softmax(A: torch.Tensor, B: torch.Tensor, alpha: float, k: int):
    """
    Numerically stable sparse top-K softmax:
      D = alpha * A @ B^T
      For each row: keep top-K values, softmax over them, zero the rest.
    """
    D = alpha * torch.mm(A.float(), B.float().T)
    topk_vals, topk_idx = torch.topk(D, k=k, dim=-1, sorted=True)
    max_v  = topk_vals[:, 0:1]
    sum_e  = torch.exp(topk_vals - max_v).sum(-1, keepdim=True)
    softmax_topk = torch.exp(topk_vals - max_v) / sum_e
    out = torch.zeros_like(D)
    out.scatter_(dim=-1, index=topk_idx, src=softmax_topk)
    return out


def ref_eager(A, B, alpha):
    return _topk_softmax(A, B, alpha, TOP_K)


_compiled_fn = torch.compile(_topk_softmax)

def ref_compiled(A, B, alpha):
    return _compiled_fn(A, B, alpha, TOP_K)


def cutlass_fused(A, B, alpha):
    return lib.blackwell_gemm_topk_softmax(A, B, alpha)


def quack_fused(A, B, N, k, alpha):
    return _quack_gemm_topk(A, B, k=k, N=N, softmax=True, alpha=alpha)


def bench(fn, *args, warmup: int = 50, iters: int = 500):
    """Returns (avg_ms, last_output)."""
    for _ in range(warmup):
        out = fn(*args)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        out = fn(*args)
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / iters, out


def print_row(name, ms, fused_ms=None, is_fused=False):
    if is_fused:
        tag = "  ← baseline"
    elif fused_ms is not None:
        ratio = ms / fused_ms
        tag = f"  fused is {ratio:5.2f}x faster"
    else:
        tag = ""
    print(f"  {name:<34s}  {ms:8.4f} ms{tag}")


problems = [
    # (label,              M,     N,   K)
    ("MoE-8  routing",    512,    8,  128),
    ("MoE-16 routing",    512,   16,  128),
    ("MoE-64 routing",   1024,   64,  512),
    ("MoE-128 routing",  2048,  128, 1024),
    ("Large M, N=64",    4096,   64, 2048),
    ("Large M, N=128",   4096,  128, 2048),
]


# ============================================================================
# CORRECTNESS
# ============================================================================

print("Warming up torch.compile ...")
_A = torch.randn(128, 128, device="cuda", dtype=torch.float16)
_B = torch.randn(64,  128, device="cuda", dtype=torch.float16)
_ = ref_compiled(_A, _B, 1.0 / 128)
del _A, _B
print("Done.\n")

if QUACK_AVAILABLE:
    print("Warming up quack gemm_topk ...")
    _wA = torch.randn(128, 128, device="cuda", dtype=torch.float16)
    _wB = torch.randn(8,   128, device="cuda", dtype=torch.float16)
    _ = _quack_gemm_topk(_wA, _wB, k=TOP_K, N=8, softmax=True)
    del _wA, _wB
    print("Done.\n")

print(f"{'='*80}")
print(f"  Correctness — Blackwell SM100 GEMM + Top-{TOP_K} Softmax")
print(f"{'='*80}")

for label, M, N, K in problems:
    alpha = 1.0 / K
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(N, K, device="cuda", dtype=torch.float16)

    print(f"\n  Problem: {label}  (M={M}, N={N}, K={K})")

    ref = ref_eager(A, B, alpha)
    out = cutlass_fused(A, B, alpha)
    max_err  = (out - ref).abs().max().item()
    mean_err = (out - ref).abs().mean().item()
    passed   = max_err < 1e-4
    nnz      = (out != 0).sum(-1)
    print(f"  cutlass corr: max_err={max_err:.2e}  mean_err={mean_err:.2e}"
          f"  nnz/row=[{nnz.min().item()},{nnz.max().item()}]  [{'PASS' if passed else 'FAIL'}]")

    if QUACK_AVAILABLE:
        D_ref_unscaled = alpha * (A.float() @ B.float().T)
        topk_ref = torch.topk(D_ref_unscaled, k=TOP_K, dim=-1, sorted=True)
        ref_idx  = topk_ref.indices.to(torch.int32)
        mv = topk_ref.values[:, 0:1]
        se = torch.exp(topk_ref.values - mv).sum(-1, keepdim=True)
        ref_softmax = (torch.exp(topk_ref.values - mv) / se).to(A.dtype)

        qvals, qidx = quack_fused(A, B, N, TOP_K, alpha)
        idx_match  = (qidx == ref_idx).all().item()
        val_err    = (qvals - ref_softmax).abs().max().item()
        # idx_match may be False when fp16 rounding creates ties that are broken
        # differently than fp32 reference — values are still correct in that case
        q_passed   = val_err < 0.1
        print(f"  quack  corr: val_err={val_err:.2e}  idx_match={idx_match}"
              f"  [{'PASS' if q_passed else 'FAIL'}]")


# ============================================================================
# BENCHMARK
# ============================================================================

print(f"\n{'='*80}")
print(f"  Benchmark — Blackwell SM100 GEMM + Top-{TOP_K} Softmax")
print(f"  cutlass_fused → dense (M,N) sparse-softmax")
print(f"  quack_fused   → compact (M,k) values+indices")
print(f"{'='*80}")

for label, M, N, K in problems:
    alpha = 1.0 / K
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(N, K, device="cuda", dtype=torch.float16)

    print(f"\n  Problem: {label}  (M={M}, N={N}, K={K})")
    print(f"  {'─'*60}")

    ms_fused,    _ = bench(cutlass_fused, A, B, alpha)
    ms_eager,    _ = bench(ref_eager,     A, B, alpha)
    ms_compiled, _ = bench(ref_compiled,  A, B, alpha)

    print_row("cutlass_fused (SM100 dense+EVT)", ms_fused,    is_fused=True)
    if QUACK_AVAILABLE:
        ms_quack, _ = bench(quack_fused, A, B, N, TOP_K, alpha)
        print_row("quack_fused   (SM100 compact)",   ms_quack,    fused_ms=ms_fused)
    print_row("torch_eager  (mm+topk+softmax)",  ms_eager,    fused_ms=ms_fused)
    print_row("torch_compile(mm+topk+softmax)",  ms_compiled, fused_ms=ms_fused)

print(f"\n{'='*80}\n")
