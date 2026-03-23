# Copyright (c) 2025, Wentao Guo, Tri Dao.
import math
from typing import NamedTuple, Optional
from dataclasses import dataclass

import torch
from torch import Tensor

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Float32, const_expr

from quack.cute_dsl_utils import mlir_namedtuple, torch2cute_dtype_map, get_device_capacity, get_max_active_clusters
from quack.compile_utils import make_fake_tensor as fake_tensor
from quack.epi_composable import ComposableEpiMixin
from quack.epi_ops import EpiOp, Scalar, RowVecLoad, ColVecLoad
from quack.gemm_sm90 import GemmSm90
from quack.gemm_sm100 import GemmSm100
from quack.rounding import RoundingMode
from functools import partial
from quack.sort.bitonic_sort import bitonic_topk, bitonic_topk_merge
from quack.sm90_utils import partition_for_epilogue
from quack.cache_utils import jit_cache
from quack.gemm_tvm_ffi_utils import (
    get_major, perm3d_single,
    make_scheduler_args, make_varlen_args,
    make_fake_scheduler_args, make_fake_varlen_args,
    make_fake_gemm_tensors, compile_gemm_kernel, div_for_dtype,
)
import quack.utils as utils


class GemmDefaultEpiMixin(ComposableEpiMixin):
    _epi_ops = (
        Scalar("alpha"),
        Scalar("beta"),
        Scalar("sr_seed", dtype=Int32),
        RowVecLoad("mRowVecBroadcast"),
        ColVecLoad("mColVecBroadcast"),
    )

    @mlir_namedtuple
    class EpilogueArguments(NamedTuple):
        alpha: Optional[Float32 | cute.Tensor] = None
        beta: Optional[Float32 | cute.Tensor] = None
        mRowVecBroadcast: Optional[cute.Tensor] = None
        mColVecBroadcast: Optional[cute.Tensor] = None
        add_to_output: cutlass.Constexpr[bool] = False
        rounding_mode: cutlass.Constexpr[int] = RoundingMode.RN
        sr_seed: Optional[Int32 | cute.Tensor] = None

    @dataclass
    class EpilogueParams:
        alpha: Optional[Float32 | cute.Tensor] = None
        beta: Optional[Float32 | cute.Tensor] = None
        mRowVecBroadcast: Optional[cute.Tensor] = None
        mColVecBroadcast: Optional[cute.Tensor] = None
        sr_seed: Optional[Int32 | cute.Tensor] = None

    def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
        self.rounding_mode = args.rounding_mode
        d = self._epi_ops_to_params_dict(args)
        return self.EpilogueParams(**d)

    # epi_smem_bytes_per_stage, epi_get_smem_struct,
    # epi_get_smem_tensors, epi_get_tma_atoms, epi_begin, epi_begin_loop, epi_end
    # are all inherited from ComposableEpiMixin via _epi_ops.

    @cute.jit
    def epi_visit_subtile(
        self,
        params,
        epi_loop_tensors,
        tRS_rD: cute.Tensor,
        tRS_rC: Optional[cute.Tensor] = None,
    ) -> Optional[cute.Tensor]:
        alpha = epi_loop_tensors["alpha"]
        beta = epi_loop_tensors["beta"]
        tDrRowVec = epi_loop_tensors["mRowVecBroadcast"]
        tDrColVec = epi_loop_tensors["mColVecBroadcast"]
        rD = tRS_rD.load()
        if const_expr(hasattr(params, "alpha") and params.alpha is not None):
            alpha = utils.load_scalar_or_pointer(params.alpha)
            rD *= alpha
        if const_expr(tRS_rC is not None):
            if const_expr(not hasattr(params, "beta") or params.beta is None):
                # beta is None, default behavior: add C (beta=1.0)
                rD += tRS_rC.load().to(tRS_rD.element_type)
            else:
                beta = utils.load_scalar_or_pointer(params.beta)
                rD += beta * tRS_rC.load().to(tRS_rD.element_type)
        tRS_rD.store(rD)
        if const_expr(tDrRowVec is not None):
            for i in cutlass.range(cute.size(tDrRowVec), unroll_full=True):
                tRS_rD[i] += tDrRowVec[i]
        if const_expr(tDrColVec is not None):
            for i in cutlass.range(cute.size(tDrColVec), unroll_full=True):
                tRS_rD[i] += tDrColVec[i]
        return None

    def epi_setup_postact(
        self,
        params,
        epi_smem_tensors,
        tiled_copy_r2s,
        tiled_copy_t2r,
        tile_coord_mnkl,
        varlen_manager,
        tidx,
    ):
        """Returns None — default epilogue has no postact output."""
        return None

    @cute.jit
    def epi_convert_postact(
        self, tRS_rPostAct, sr_seed, tidx, tile_coord_mnkl, num_prev_subtiles, epi_idx
    ):
        """Convert postact from acc_dtype to output dtype. Override for custom postprocessing."""
        return tRS_rPostAct


class GemmDefaultSm90(GemmDefaultEpiMixin, GemmSm90):
    pass


class GemmDefaultSm100(GemmDefaultEpiMixin, GemmSm100):
    pass


# ---------------------------------------------------------------------------
# TopK epilogue — fused GEMM + Top-K + Softmax
# ---------------------------------------------------------------------------

class TopKCoordOp(EpiOp):
    """EpiOp for fused TopK epilogue.

    begin()      — allocates a topk_acc register buffer (k Float32, init -inf)
                   and captures the coordinate tensor for the full CTA tile.
    begin_loop() — slices coord to the current (epi_m, epi_n) N-subtile and
                   returns (topk_acc, coord_sub) so epi_visit_subtile can
                   accumulate top-k from each N-column slice.
    end()        — decodes topk_acc (column indices in low bits), optionally
                   applies softmax, then autovec_copies to the output tensors.
    """

    def __init__(self):
        super().__init__("topk_coord")

    def to_params(self, gemm, args):
        return {"topk_coord": (args.mValues, args.mIndices)}

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        tile_M, tile_N = gemm.cta_tile_shape_mnk[:2]
        coord = ctx.partition_for_epilogue_fn(cute.make_identity_tensor((tile_M, tile_N)))
        # Running top-k accumulator across N subtiles (init to -inf)
        topk_acc = cute.make_rmem_tensor((gemm.topk_k,), Float32)
        topk_acc.fill(-topk_acc.element_type.inf)
        return (topk_acc, coord)

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        topk_acc, coord = state
        coord_sub = cute.group_modes(coord, 3, cute.rank(coord))[None, None, None, epi_coord]
        return (topk_acc, coord_sub)

    @cute.jit
    def end(self, gemm, param, state, epi_tile,
            tiled_copy_t2r, tiled_copy_r2s,
            tile_coord_mnkl, varlen_manager, tidx):
        if const_expr(param is None):
            return
        mValues, mIndices = param
        topk_acc, coord   = state

        k       = const_expr(gemm.topk_k)
        N       = const_expr(gemm.topk_N)
        log_N   = const_expr(int(math.log2(N)))
        idx_mask = const_expr((1 << log_N) - 1)

        tile_M  = gemm.cta_tile_shape_mnk[0]
        partition_fn = partial(
            partition_for_epilogue,
            epi_tile=epi_tile,
            tiled_copy=tiled_copy_t2r if tiled_copy_t2r is not None else tiled_copy_r2s,
            tidx=tidx,
            reference_src=tiled_copy_t2r is None,
        )
        tDcD     = partition_fn(cute.make_identity_tensor((tile_M, gemm.cta_tile_shape_mnk[1])))
        tDcD_sub = cute.group_modes(tDcD, 3, cute.rank(tDcD))[None, None, None, 0]
        row_rel  = tDcD_sub[0][0]   # relative M row for this thread (same across all N subtiles)

        limit_m = min(mValues.shape[0] - tile_coord_mnkl[0] * tile_M, tile_M)
        if row_rel < limit_m:
            row_abs = tile_coord_mnkl[0] * tile_M + row_rel

            topk_i32     = cute.recast_tensor(topk_acc, Int32)
            topk_vals    = cute.make_rmem_tensor((k,), Float32)
            topk_indices = cute.make_rmem_tensor((k,), Int32)
            for i in cutlass.range(k, unroll_full=True):
                enc_idx      = Int32(topk_i32[i]) & idx_mask
                topk_i32[i]  = Int32(topk_i32[i]) & ~idx_mask
                col          = (~enc_idx if topk_acc[i] >= Float32(0) else enc_idx) & idx_mask
                topk_vals[i]    = topk_acc[i]
                topk_indices[i] = col

            if const_expr(gemm.topk_softmax):
                max_val = topk_vals[0]
                log2_e  = math.log2(math.e)
                exp_x   = cute.math.exp2(
                    topk_vals.load() * log2_e - max_val * log2_e, fastmath=True
                )
                denom = cute.arch.warp_reduction_sum(
                    exp_x.reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                    threads_in_group=1,
                )
                topk_vals.store(exp_x * cute.arch.rcp_approx(denom))

            out_dtype     = mValues.element_type
            vecsize_out   = const_expr(gemm.topk_vecsize_out)
            topk_vals_out = cute.make_rmem_tensor((k,), out_dtype)
            topk_vals_out.store(topk_vals.load().to(out_dtype))

            vals_store    = cute.tiled_divide(topk_vals_out, (vecsize_out,))
            indices_store = cute.tiled_divide(topk_indices,  (vecsize_out,))
            mVals_store   = cute.tiled_divide(mValues[row_abs, None],  (vecsize_out,))
            mIdx_store    = cute.tiled_divide(mIndices[row_abs, None], (vecsize_out,))
            for i in cutlass.range(k // vecsize_out, unroll_full=True):
                cute.autovec_copy(vals_store[None, i],    mVals_store[None, i])
                cute.autovec_copy(indices_store[None, i], mIdx_store[None, i])


class GemmTopKEpiMixin(GemmDefaultEpiMixin):
    """GEMM + in-epilogue Top-K + (optional) Softmax.

    Skips the D(M, N) write entirely — pass D=None when calling.
    Writes instead:
        mValues  (M, k)  — top-k values, same dtype as D
        mIndices (M, k)  — column positions, int32

    Design:
      epi_visit_subtile() runs on the accumulator registers (tRS_rD):
        1. alpha scale
        2. OOB mask  (columns >= N → -inf, so they lose the sort)
        3. encode column index into low bits of each float value
        4. bitonic_topk with warp_width=1 (one row per thread on SM100)
        5. decode clean values + indices from sorted encoded tensor
        6. optional softmax over the k values
        7. autovec_copy → mValues / mIndices in global memory

    Constraints (same as topk.py / CUTLASS LinCombTopKSoftmaxCol):
        N must be a power of 2
        N <= epi_tile_N   (one N subtile covers all columns)
        k must be a power of 2, k <= N
    """

    _epi_ops = (Scalar("alpha"), TopKCoordOp())

    @mlir_namedtuple
    class EpilogueArguments(NamedTuple):
        mValues:  cute.Tensor                          # (M, k)
        mIndices: cute.Tensor                          # (M, k) int32
        k:        cutlass.Constexpr[int] = 2
        N:        cutlass.Constexpr[int] = 8           # actual problem N
        softmax:  cutlass.Constexpr[bool] = False
        alpha:    Optional[Float32 | cute.Tensor] = None

    @dataclass
    class EpilogueParams:
        mValues:    cute.Tensor
        mIndices:   cute.Tensor
        topk_coord: tuple              # (mValues, mIndices) — accessed by TopKCoordOp.end()
        alpha:      Optional[Float32 | cute.Tensor] = None

    def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
        self.topk_k       = args.k
        self.topk_N       = args.N
        self.topk_softmax = args.softmax
        self.rounding_mode = RoundingMode.RN
        d_width  = args.mValues.element_type.width
        self.topk_vecsize_out = min(args.k, 128 // d_width, 128 // 32)
        d = self._epi_ops_to_params_dict(args)
        return self.EpilogueParams(
            mValues=args.mValues,
            mIndices=args.mIndices,
            topk_coord=(args.mValues, args.mIndices),   # mirrored for TopKCoordOp.end()
            alpha=d.get("alpha"),
        )

    @classmethod
    def epi_smem_bytes_per_stage(cls, args, cta_tile_shape_mnk, epi_tile):
        # Return minimum 16 bytes so _compute_stages doesn't divide by zero.
        # When D=None, epi_smem_layout_staged=None regardless of epi_stage,
        # so the larger epi_stage from this sentinel causes no SMEM allocation.
        return max(super().epi_smem_bytes_per_stage(args, cta_tile_shape_mnk, epi_tile), 16)

    def epi_get_smem_struct(self, params):
        # cute.struct raises TypeError for empty structs.
        # TopK has no SMEM ops, so add a zero-size padding field as sentinel.
        class EpiSharedStorage:
            _pad: cute.struct.MemRange[Float32, 0]
        return cute.struct(EpiSharedStorage)

    def epi_setup_postact(self, params, epi_smem_tensors, tiled_copy_r2s,
                          tiled_copy_t2r, tile_coord_mnkl, varlen_manager, tidx):
        """No postact TMA — writes happen directly from registers in epi_visit_subtile."""
        return None

    @cute.jit
    def epi_visit_subtile(
        self,
        params,
        epi_loop_tensors,
        tRS_rD: cute.Tensor,
        tRS_rC: Optional[cute.Tensor] = None,
    ) -> Optional[cute.Tensor]:
        # topk_acc persists across all N-subtile calls (updated via merge each time)
        topk_acc, coord_sub = epi_loop_tensors["topk_coord"]

        k        = const_expr(self.topk_k)
        N        = const_expr(self.topk_N)
        log_N    = const_expr(int(math.log2(N)))
        idx_mask = const_expr((1 << log_N) - 1)

        # tRS_rD may be fp16 (RegisterElementD=ElementD=fp16 when IsDirectR2S=True
        # on SM100). Must call .to(Float32) to avoid reinterpreting fp16 bits as fp32.
        rD_f32 = cute.make_rmem_tensor(tRS_rD.layout, Float32)
        rD_f32.store(tRS_rD.load().to(Float32))

        if const_expr(params.alpha is not None):
            alpha = utils.load_scalar_or_pointer(params.alpha)
            for i in cutlass.range(cute.size(rD_f32), unroll_full=True):
                rD_f32[i] = rD_f32[i] * alpha

        # IMPORTANT: do NOT encode OOB elements. Modifying the low bits of -inf
        # (0xFF800000) produces a NaN, which poisons fmax in bitonic_topk_merge.
        # Leave OOB elements as -inf so they sort to the bottom naturally.
        rD_i32 = cute.recast_tensor(rD_f32, Int32)
        for i in cutlass.range(cute.size(rD_i32), unroll_full=True):
            if coord_sub[i][1] < N:   # only encode valid columns
                col = Int32(coord_sub[i][1])
                enc = (~col if rD_f32[i] >= Float32(0) else col) & idx_mask
                rD_i32[i] = (rD_i32[i] & ~idx_mask) | enc
            else:
                rD_f32[i] = -Float32.inf   # ensure clean -inf, no NaN

        subtile_topk = bitonic_topk(rD_f32, k, warp_width=1)
        # After all N-subtile calls, topk_acc has global top-k across all N columns.
        bitonic_topk_merge(topk_acc, subtile_topk)

        return None   # decode + write happens in TopKCoordOp.end()


class GemmTopKSm90(GemmTopKEpiMixin, GemmSm90):
    pass


class GemmTopKSm100(GemmTopKEpiMixin, GemmSm100):
    pass


# ---------------------------------------------------------------------------
# Compile + run
# ---------------------------------------------------------------------------

@jit_cache
def _compile_gemm_topk(
    a_dtype, b_dtype, d_dtype,
    a_major, b_major,
    tile_shape_mn, cluster_shape_mnk,
    pingpong, persistent, has_semaphore,
    k_val, N_val, softmax,
    has_alpha,          # True → compile with scalar alpha; False → no scaling
    device_capacity,
):
    GemmCls = GemmTopKSm100 if device_capacity[0] > 9 else GemmTopKSm90
    mA, mB, mD, mC, m, n, k_sym, l = make_fake_gemm_tensors(
        a_dtype, b_dtype, d_dtype, None, a_major, b_major, "n", None
    )
    div_d  = div_for_dtype(d_dtype)
    mValues  = fake_tensor(d_dtype, (m, k_val), divisibility=min(k_val, div_d))
    mIndices = fake_tensor(Int32,   (m, k_val), divisibility=min(k_val, 4))
    # Use a fake scalar pointer when alpha is enabled so const_expr(alpha is not None)
    # evaluates to True at compile time, enabling the scaling branch.
    from cutlass.cute.runtime import make_ptr
    fake_alpha = Float32(1.0) if has_alpha else None
    epi_args = GemmCls.EpilogueArguments(
        mValues=mValues, mIndices=mIndices, k=k_val, N=N_val, softmax=softmax,
        alpha=fake_alpha,
    )
    scheduler_args = make_fake_scheduler_args(has_semaphore, False, l)
    varlen_args    = make_fake_varlen_args(False, False, False, None)
    return compile_gemm_kernel(
        GemmCls, a_dtype, tile_shape_mn, cluster_shape_mnk,
        pingpong, persistent, False, device_capacity,
        mA, mB, None, None, epi_args, scheduler_args, varlen_args,
    )


def gemm_topk(
    A: Tensor,          # (M, K) or (l, M, K)
    B: Tensor,          # (N, K) or (l, N, K)
    k: int,
    N: int,
    softmax: bool = False,
    alpha: Optional[float] = None,  # scaling applied before top-k (None = no scaling)
    tile_M: int = 128,
    tile_N: int = 128,
    cluster_M: int = 1,
    cluster_N: int = 1,
    pingpong: bool = False,
    persistent: bool = True,
    tile_count_semaphore: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Fused GEMM + Top-k + (optional) Softmax.

    Computes top-k per row of  (alpha * A @ B^T)  in a single kernel pass.

    Args:
        A, B      : input matrices (fp16 / bf16), shape (M, K) or (l, M, K)
        k         : number of top elements to keep per row (power of 2)
        N         : actual column count used in B (power of 2, N <= tile_N)
        softmax   : apply softmax over the top-k values
        alpha     : scalar applied to accumulator before top-k (default: no scaling)

    Returns:
        values   (M, k)  — top-k values, same dtype as A
        indices  (M, k)  — column positions, int32

    Note: pass D=None internally — D(M, N) is never written to global memory.
    """
    assert A.dtype == B.dtype, "A and B must have the same dtype"
    assert k & (k - 1) == 0,  "k must be a power of 2"
    assert N & (N - 1) == 0,  "N must be a power of 2"
    assert N <= tile_N,        "N must fit in one epilogue tile (N <= tile_N)"
    assert k <= N

    A_p = perm3d_single(A.unsqueeze(0) if A.ndim == 2 else A)
    B_p = perm3d_single(B.unsqueeze(0) if B.ndim == 2 else B)
    M   = A_p.shape[0]

    a_dtype = torch2cute_dtype_map[A.dtype]
    b_dtype = torch2cute_dtype_map[B.dtype]
    d_dtype = a_dtype

    values  = torch.empty((M, k), dtype=A.dtype,       device=A.device)
    indices = torch.empty((M, k), dtype=torch.int32,   device=A.device)

    device_capacity = get_device_capacity(A.device)
    assert device_capacity[0] in (9, 10, 11), "Only SM90/SM100/SM110 supported"

    compiled = _compile_gemm_topk(
        a_dtype, b_dtype, d_dtype,
        get_major(A_p, "m", "k"),
        get_major(B_p, "n", "k"),
        (tile_M, tile_N), (cluster_M, cluster_N, 1),
        pingpong, persistent,
        tile_count_semaphore is not None,
        k, N, softmax,
        alpha is not None,      # has_alpha: selects compiled variant
        device_capacity,
    )

    from quack.cache_utils import COMPILE_ONLY
    if COMPILE_ONLY:
        return values, indices

    max_active_clusters = get_max_active_clusters(cluster_M * cluster_N) if persistent else 0
    alpha_arg = Float32(alpha) if alpha is not None else None
    epi_args = GemmTopKEpiMixin.EpilogueArguments(
        mValues=values, mIndices=indices,
        k=None, N=None, softmax=None,   # Constexpr — pass None at call time
        alpha=alpha_arg,
    )
    scheduler_args = make_scheduler_args(max_active_clusters, 8, tile_count_semaphore)
    varlen_args    = make_varlen_args(None, None, None)

    if device_capacity[0] > 9:
        compiled(A_p, B_p, None, None, epi_args, scheduler_args, varlen_args, None, None)
    else:
        compiled(A_p, B_p, None, None, epi_args, scheduler_args, varlen_args)

    return values, indices
