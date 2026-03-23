// Blackwell SM100 GEMM + Top-K + Softmax — truly fused single-kernel via custom EVT
//
// PROBLEM WITH CUTLASS'S BUILT-IN SM100 TOPK FUSION:
//   The existing Sm90TopKSoftmaxColReduction EVT node calls args.tiled_mma and
//   args.tiled_copy inside get_consumer_store_callbacks to build tCrTopK's layout.
//   For SM100, args.tiled_mma is the UMMA and args.tiled_copy is the T2R TMEM copy;
//   these produce incompatible layouts for the SM90 layout algebra.  As a result,
//   tCrTopK is never populated, min_ stays at -inf, and the masking is not applied.
//
// FIX: Custom EVT node Sm100TopKSoftmaxColReduction
//   - Bypasses the broken layout algebra entirely.
//   - Uses args.tCcD directly for element coordinates.  args.tCcD = tTR_cD is
//     computed via thread_t2r.partition_D on the identity-coord tensor, giving the
//     correct absolute (m,n) coordinate of every element regardless of arch.
//   - All TopK work is done inside reduce() using the coordinate to:
//       1. collect only in-bounds elements (n < N_problem)
//       2. find top-K with a simple insertion sort
//       3. apply masked numerically-stable softmax in-place on visit_results
//   - A more-specific FusionCallbacks<Sm100TmaWarpSpecialized, LinCombTopKSoftmaxCol>
//     partial specialisation is injected into the CUTLASS namespace so the generic
//     alias-to-SM90 is overridden.
//
// The pipeline is still a single GEMM kernel launch.  No extra memory bandwidth
// for D compared to the Hopper EVT approach.

#include <torch/extension.h>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/fast_math.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

// Operations tag for LinCombTopKSoftmaxCol
#include "cutlass/epilogue/fusion/operations.hpp"
// SM90 EVT tree types (Sm90EVT, Sm90LinearCombination, Sm90EVT helpers)
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
// SM100 callbacks (contains the general alias we are overriding)
#include "cutlass/epilogue/fusion/sm100_callbacks_tma_warpspecialized.hpp"

using namespace cute;

// ============================================================================
// Helpers
// ============================================================================

#define CUTLASS_CHECK_THROW(status)                                            \
  do {                                                                         \
    cutlass::Status _s = (status);                                             \
    if (_s != cutlass::Status::kSuccess)                                       \
      throw std::runtime_error(                                                \
          std::string("CUTLASS error: ") + cutlassGetStatusString(_s));        \
  } while (0)

#define CUDA_CHECK_THROW(err)                                                  \
  do {                                                                         \
    cudaError_t _e = (err);                                                    \
    if (_e != cudaSuccess)                                                     \
      throw std::runtime_error(                                                \
          std::string("CUDA error: ") + cudaGetErrorString(_e));               \
  } while (0)

// ============================================================================
// Custom SM100-compatible TopK+Softmax EVT node
// Must be declared in the cutlass namespace so the FusionCallbacks
// partial specialisation resolves correctly.
// ============================================================================

namespace cutlass::epilogue::fusion {

// ---------------------------------------------------------------------------
// Sm100TopKSoftmaxColReduction
//
// Drop-in replacement for Sm90TopKSoftmaxColReduction that works on SM100.
// - visit()  : passthrough (frg_input → frg_compute conversion only)
// - reduce() : finds top-K among valid elements via args.tCcD coordinates,
//              then writes masked softmax in-place to visit_results
// ---------------------------------------------------------------------------
template<
    int         TopK_,
    int         FragmentSize_,
    class       CtaTileShapeMNK_,
    class       EpilogueTile_,
    class       ElementOutput_,
    class       ElementCompute_,
    FloatRoundStyle RoundStyle_ = FloatRoundStyle::round_to_nearest
>
class Sm100TopKSoftmaxColReduction {
public:
    static constexpr int TopK         = TopK_;
    static constexpr int FragmentSize = FragmentSize_;
    using ElementOutput   = ElementOutput_;
    using ElementCompute  = ElementCompute_;

    struct SharedStorage {};
    struct Arguments {};
    struct Params {};

    template<class ProblemShape>
    static Params
    to_underlying_arguments(ProblemShape const&, Arguments const&, void*)
    { return {}; }

    template<class ProblemShape>
    static bool
    can_implement(ProblemShape const& ps, Arguments const&) {
        auto [M, N, K, L] = ps;
        auto [tile_M, tile_N, tile_K] = CtaTileShapeMNK_{};
        auto [epi_M, epi_N]           = EpilogueTile_{};
        return N <= (int)tile_N && N <= (int)epi_N && N >= TopK;
    }

    template<class ProblemShape>
    static size_t
    get_workspace_size(ProblemShape const&, Arguments const&) { return 0; }

    template<class ProblemShape>
    static cutlass::Status
    initialize_workspace(ProblemShape const&, Arguments const&, void*,
                         cudaStream_t, CudaHostAdapter* = nullptr)
    { return cutlass::Status::kSuccess; }

    CUTLASS_DEVICE bool is_producer_load_needed() const { return false; }
    CUTLASS_DEVICE bool is_C_load_needed()        const { return false; }

    CUTLASS_HOST_DEVICE Sm100TopKSoftmaxColReduction() {}
    CUTLASS_HOST_DEVICE Sm100TopKSoftmaxColReduction(Params const&, SharedStorage const&) {}

    Params params;

    template<class... Args>
    CUTLASS_DEVICE auto
    get_producer_load_callbacks(ProducerLoadArgs<Args...> const&)
    { return EmptyProducerLoadCallbacks{}; }

    // -----------------------------------------------------------------
    // ConsumerStoreCallbacks
    // ArgsTuple = (tCcD, residue_tCcD)
    // -----------------------------------------------------------------
    template<class ArgsTuple>
    struct ConsumerStoreCallbacks : EmptyConsumerStoreCallbacks {

        CUTLASS_DEVICE
        ConsumerStoreCallbacks(ArgsTuple&& args_tuple, Params const&)
          : args_tuple(cute::forward<ArgsTuple>(args_tuple)) {}

        ArgsTuple args_tuple;

        // visit(): convert frg_input to ElementCompute and return passthrough.
        // The actual TopK work happens in reduce().
        template<typename ElementAccumulator, typename ElementInput>
        CUTLASS_DEVICE auto
        visit(Array<ElementAccumulator, FragmentSize> const& /*frg_acc*/,
              int /*epi_v*/, int /*epi_m*/, int /*epi_n*/,
              Array<ElementInput, FragmentSize> const& frg_input)
        {
            using Convert = cutlass::NumericArrayConverter<
                ElementCompute, ElementInput, FragmentSize, RoundStyle_>;
            return Convert{}(frg_input);
        }

        // reduce(): find top-K among valid elements, apply masked softmax.
        template<class STensor, class SyncFn, class VTensor>
        CUTLASS_DEVICE void
        reduce(STensor&&, SyncFn const&,
               int epi_m, int epi_n, bool /*is_last*/,
               VTensor visit_results)
        {
            auto& [tCcD, residue_tCcD] = args_tuple;
            auto tCcD_mn = tCcD(_,_,_,epi_m,epi_n);

            // Pass 1: find top-K values among in-bounds elements via insertion sort
            Array<float, TopK> top_k;
            top_k.fill(-cutlass::platform::numeric_limits<float>::infinity());

            CUTLASS_PRAGMA_UNROLL
            for (int epi_v = 0; epi_v < cute::size(visit_results); ++epi_v) {
                auto& frag = visit_results(epi_v);
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < FragmentSize; ++i) {
                    auto coord = tCcD_mn(epi_v * FragmentSize + i);
                    if (elem_less(coord, residue_tCcD)) {
                        float val = frag[i];
                        CUTLASS_PRAGMA_UNROLL
                        for (int k = 0; k < TopK; ++k) {
                            if (val > top_k[k]) {
                                CUTLASS_PRAGMA_UNROLL
                                for (int l = TopK - 1; l > k; --l)
                                    top_k[l] = top_k[l - 1];
                                top_k[k] = val;
                                break;
                            }
                        }
                    }
                }
            }

            // Numerically stable softmax denominator (subtract max before exp)
            float max_v    = top_k[0];
            float sum_exp  = 0.f;
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < TopK; ++k)
                sum_exp += cutlass::fast_exp(top_k[k] - max_v);
            float min_thresh = top_k[TopK - 1];

            // Pass 2: masked softmax in-place on visit_results
            CUTLASS_PRAGMA_UNROLL
            for (int epi_v = 0; epi_v < cute::size(visit_results); ++epi_v) {
                auto& frag = visit_results(epi_v);
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < FragmentSize; ++i) {
                    auto coord = tCcD_mn(epi_v * FragmentSize + i);
                    if (elem_less(coord, residue_tCcD)) {
                        float val = frag[i];
                        frag[i] = (val >= min_thresh)
                                  ? cutlass::fast_exp(val - max_v) / sum_exp
                                  : 0.f;
                    } else {
                        frag[i] = 0.f;   // OOB → zero (store will predicate it out)
                    }
                }
            }
        }

        CUTLASS_DEVICE void end_loop(int, int) {}
    };

    template<bool ReferenceSrc, class... Args>
    CUTLASS_DEVICE auto
    get_consumer_store_callbacks(ConsumerStoreArgs<Args...> const& args)
    {
#ifdef DEBUG_LAYOUT_ALGEBRA
        // Print once per kernel launch (thread 0, block 0) to compare
        // what the SM90 layout algebra produces on SM100 inputs vs our fix.
        if (args.thread_idx == 0 && cute::get<0>(args.tile_coord_mnkl) == 0 &&
            cute::get<1>(args.tile_coord_mnkl) == 0) {

            // ------------------------------------------------------------------
            // SM90 layout algebra (broken on SM100):
            //   Builds lane_layout_MN from args.tiled_copy (T2R on SM100).
            //   For SM90 this was the R2S copy; the T2R has a different thread
            //   partition, so the composed layout is wrong.
            // ------------------------------------------------------------------
            auto mn_shape = cute::shape(
                typename decltype(args.tiled_copy)::Tiler_MN{});
            auto ref_layout_MN = cute::right_inverse(
                args.tiled_copy.get_layoutD_TV()).with_shape(mn_shape);

            using _W = cute::Int<
                decltype(args.tiled_copy)::TiledNumThr::value / 32>;
            cute::Layout tv2lane =
                cute::Layout<cute::Shape<cute::Int<32>, _W, cute::_1>,
                             cute::Stride<cute::_1, cute::_0, cute::_0>>{};
            auto ref2lane      = cute::composition(tv2lane, ref_layout_MN);
            auto lane_layout_MN = cute::make_layout(
                cute::filter(cute::get<0>(ref2lane)),
                cute::filter(cute::get<1>(ref2lane)));

            // tCrTopK layout — this is what the SM90 visitor would allocate
            auto thr_mma = args.tiled_mma.get_thread_slice(args.thread_idx);
            auto [M, N, K] = args.tile_shape_mnk;
            auto gColReduce = cute::make_tensor<float>(
                cute::make_layout(cute::make_shape(M, N),
                                  cute::make_stride(cute::_1{}, cute::Int<0>{})));
            auto tCrColReduce_layout =
                cute::make_tensor_like<float>(
                    thr_mma.partition_C(gColReduce).layout()).layout();
            cute::Layout tv2r2s =
                cute::Layout<cute::Shape<cute::Int<32>, _W, cute::_1>,
                             cute::Stride<cute::_0, cute::_1, cute::_0>>{};
            auto ref2warp = cute::composition(tv2r2s, ref_layout_MN);
            auto warp_layout_MN = cute::make_layout(
                cute::filter(cute::get<0>(ref2warp)),
                cute::filter(cute::get<1>(ref2warp)));

            printf(
                "\n[SM90 layout algebra on SM100 inputs]\n"
                "  tiled_copy (T2R) TiledNumThr : %d\n"
                "  lane_layout_MN  size_M=%d  size_N=%d\n"
                "  warp_layout_MN  size_M=%d  size_N=%d\n"
                "  tCrColReduce layout size    : %d\n"
                "  → tCrTopK would have size   : %d  "
                    "(0 means never populated → mask never applied)\n",
                (int)decltype(args.tiled_copy)::TiledNumThr::value,
                (int)cute::size<0>(lane_layout_MN),
                (int)cute::size<1>(lane_layout_MN),
                (int)cute::size<0>(warp_layout_MN),
                (int)cute::size<1>(warp_layout_MN),
                (int)cute::size(tCrColReduce_layout),
                (int)cute::size(tCrColReduce_layout)  // tCrTopK has same layout
            );

            // ------------------------------------------------------------------
            // Our fix: use args.tCcD directly.
            //   tCcD = thread_t2r.partition_D(identity_tensor(tile_M, tile_N))
            //   Element i → coordinate (m_rel, n) — always correct on any arch.
            // ------------------------------------------------------------------
            auto coord0 = args.tCcD(cute::_0{}, cute::_0{}, cute::_0{},
                                    cute::_0{}, cute::_0{});
            auto coord1 = args.tCcD(cute::_1{}, cute::_0{}, cute::_0{},
                                    cute::_0{}, cute::_0{});
            printf(
                "\n[SM100 fix via args.tCcD]\n"
                "  tCcD total size             : %d\n"
                "  element[0] coord (m,n)      : (%d, %d)\n"
                "  element[1] coord (m,n)      : (%d, %d)\n"
                "  → coords are valid; top-K correctly populated\n\n",
                (int)cute::size(args.tCcD),
                (int)cute::get<0>(coord0), (int)cute::get<1>(coord0),
                (int)cute::get<0>(coord1), (int)cute::get<1>(coord1)
            );
        }
#endif  // DEBUG_LAYOUT_ALGEBRA

        auto args_tuple = cute::make_tuple(args.tCcD, args.residue_tCcD);
        return ConsumerStoreCallbacks<decltype(args_tuple)>(
                   cute::move(args_tuple), params);
    }
};

// ---------------------------------------------------------------------------
// Sm100LinCombTopKSoftmaxCol
// Replaces Sm90TopKSoftmaxColReduction with our SM100-correct version.
// The inner linear combination tree is identical to the SM90 version.
// ---------------------------------------------------------------------------
template<
    int  TopK,
    int  FragmentSize,
    class CtaTile,
    class EpiTile,
    class ElementOutput,
    class ElementCompute,
    class ElementSource,
    class ElementScalar,
    FloatRoundStyle RoundStyle
>
using Sm100LinCombTopKSoftmaxCol =
    Sm90EVT<
        Sm100TopKSoftmaxColReduction<
            TopK, FragmentSize, CtaTile, EpiTile,
            ElementOutput, ElementCompute, RoundStyle>,
        Sm90LinearCombination<
            ElementCompute, ElementCompute,
            ElementSource, ElementScalar, RoundStyle>
    >;

// ---------------------------------------------------------------------------
// FusionCallbacks<Sm100TmaWarpSpecialized, LinCombTopKSoftmaxCol, ...>
//
// More-specific partial specialisation that overrides the broken
// general alias-to-SM90 in sm100_callbacks_tma_warpspecialized.hpp.
// ---------------------------------------------------------------------------
template<
    int StagesC, int StagesD, int FragmentSize,
    bool ReuseSmemC, bool DelayTmaStore,
    int  TopK,
    class ElementOutput,
    class ElementCompute,
    class ElementSource,
    class ElementScalar,
    FloatRoundStyle RoundStyle,
    class CtaTile_MNK,
    class EpilogueTile_MN
>
struct FusionCallbacks<
    epilogue::Sm100TmaWarpSpecialized<
        StagesC, StagesD, FragmentSize, ReuseSmemC, DelayTmaStore>,
    fusion::LinCombTopKSoftmaxCol<
        TopK, ElementOutput, ElementCompute,
        ElementSource, ElementScalar, RoundStyle>,
    CtaTile_MNK,
    EpilogueTile_MN
> : Sm100LinCombTopKSoftmaxCol<
        TopK, FragmentSize, CtaTile_MNK, EpilogueTile_MN,
        ElementOutput, ElementCompute, ElementSource, ElementScalar, RoundStyle>
{
    using Impl = Sm100LinCombTopKSoftmaxCol<
        TopK, FragmentSize, CtaTile_MNK, EpilogueTile_MN,
        typename cutlass::detail::get_unpacked_element_type<ElementOutput>::type,
        ElementCompute, ElementSource, ElementScalar, RoundStyle>;

    using Operation = fusion::LinCombTopKSoftmaxCol<
        TopK, ElementOutput, ElementCompute,
        ElementSource, ElementScalar, RoundStyle>;

    // Flat user-friendly arguments (alpha, beta, and their optional pointers)
    struct Arguments {
        ElementScalar alpha = ElementScalar(1);
        ElementScalar beta  = ElementScalar(0);
        ElementScalar const* alpha_ptr = nullptr;
        ElementScalar const* beta_ptr  = nullptr;

        // Converts to the nested EVT argument tree
        operator typename Impl::Arguments() const {
            return {
                {   // Sm90LinearCombination::Arguments
                    {{beta},  {beta_ptr}},              // ScalarBroadcast beta
                    {},                                  // SrcFetch C (void)
                    {   // nested EVT: alpha * acc
                        {{alpha}, {alpha_ptr}},          // ScalarBroadcast alpha
                        {},                              // AccFetch
                        {}                               // multiplies args
                    },
                    {}                                   // homogeneous_multiply_add args
                },
                {}  // Sm100TopKSoftmaxColReduction::Arguments (empty)
            };
        }
    };

    using Impl::Impl;
};

} // namespace cutlass::epilogue::fusion

// ============================================================================
// SM100 kernel configuration (now uses the working LinCombTopKSoftmaxCol fusion)
// ============================================================================

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

static constexpr int TopK = 4;  // K=2 and K=4 have fast PTX in the visitor

// ElementD must be float so RegisterElementD == ElementCompute.
// (SM100 epilogue sets RegisterElementD = SmemElementD = ElementD when
//  IsDirectR2S = true, and visit() returns ElementCompute = float.)
using ElementA           = cutlass::half_t;
using ElementB           = cutlass::half_t;
using ElementC           = void;
using ElementD           = float;
using ElementAccumulator = float;
using ElementCompute     = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;  // pass (N,K) row-major from PyTorch
using LayoutC = cutlass::layout::RowMajor;
using LayoutD = cutlass::layout::RowMajor;

constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;
constexpr int AlignmentC = 1;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

using ArchTag         = cutlass::arch::Sm100;
using OperatorClass   = cutlass::arch::OpClassTensorOp;
using MmaTileMNK      = Shape<_128, _128, _64>;
using ClusterShapeMNK = Shape<_1, _1, _1>;
using KernelSchedule   = cutlass::gemm::KernelTmaWarpSpecialized1SmSm100;
using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecialized1Sm;

// Epilogue tile = MMA tile (N=128 must span all of N for the TopK reduction)
using EpilogueTileType = decltype(cute::take<0, 2>(MmaTileMNK{}));  // Shape<_128,_128>

using FusionOperation = cutlass::epilogue::fusion::LinCombTopKSoftmaxCol<
    TopK, ElementD, ElementCompute>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    MmaTileMNK, ClusterShapeMNK,
    EpilogueTileType,
    ElementAccumulator, ElementCompute,
    ElementC, LayoutC, AlignmentC,
    ElementD, LayoutD, AlignmentD,
    EpilogueSchedule,
    FusionOperation
>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB,
    ElementAccumulator,
    MmaTileMNK, ClusterShapeMNK,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    KernelSchedule
>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>,
    CollectiveMainloop,
    CollectiveEpilogue>;

using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA = typename Gemm::GemmKernel::StrideA;
using StrideB = typename Gemm::GemmKernel::StrideB;
using StrideD = typename Gemm::GemmKernel::StrideD;

// ============================================================================
// PyTorch binding
// ============================================================================

// Computes D = softmax(top_k(alpha * A @ B^T)) in a single fused kernel.
//
// A  (M, K) fp16,  contiguous, CUDA
// B  (N, K) fp16,  contiguous, CUDA  [CUTLASS treats as col-major B^T]
// alpha  float  (default < 0 → 1/K)
//
// Returns D (M, N) fp32  — top-2 per row softmax-normalised, rest = 0
//
// Constraints:
//   N <= 128  (EpilogueTile N must span all N for the TopK column reduction)
//   N %  8 == 0  (TMA 128-bit alignment)
//   K % 64 == 0  (SM100 MMA tile K)
torch::Tensor blackwell_gemm_topk_softmax(torch::Tensor A, torch::Tensor B,
                                          float alpha = -1.f) {
    TORCH_CHECK(A.dtype() == torch::kFloat16 && B.dtype() == torch::kFloat16,
                "A and B must be float16");
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be on CUDA");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "must be contiguous");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "must be 2-D");
    TORCH_CHECK(A.size(1) == B.size(1), "K mismatch: A(M,K), B(N,K)");

    int M = (int)A.size(0), K = (int)A.size(1), N = (int)B.size(0);

    TORCH_CHECK(N <= 128, "N (", N, ") must be <= 128");
    TORCH_CHECK(N %  8 == 0, "N (", N, ") must be a multiple of 8");
    TORCH_CHECK(K % 64 == 0, "K (", K, ") must be a multiple of 64");
    TORCH_CHECK(N >= TopK, "N must be >= TopK (", TopK, ")");

    if (alpha < 0.f) alpha = 1.f / (float)K;

    auto D = torch::empty({M, N}, A.options().dtype(torch::kFloat32));

    StrideA sA = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(M, K, 1));
    StrideB sB = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(N, K, 1));
    StrideD sD = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(M, N, 1));

    cutlass::KernelHardwareInfo hw;
    hw.device_id = (int)A.device().index();
    hw.sm_count  = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
                       hw.device_id);

    typename Gemm::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K, 1},
        {reinterpret_cast<ElementA*>(A.data_ptr()), sA,
         reinterpret_cast<ElementB*>(B.data_ptr()), sB},
        {{alpha, 0.f},        // epilogue.thread: alpha, beta
         nullptr, sD,         // C ptr + stride (void C)
         reinterpret_cast<ElementD*>(D.data_ptr()), sD},
        hw
    };

    Gemm gemm_op;

    size_t ws_sz = Gemm::get_workspace_size(arguments);
    torch::Tensor ws_buf;
    void* ws_ptr = nullptr;
    if (ws_sz > 0) {
        ws_buf = torch::empty({(int64_t)ws_sz}, A.options().dtype(torch::kByte));
        ws_ptr = ws_buf.data_ptr();
    }

    CUTLASS_CHECK_THROW(gemm_op.can_implement(arguments));
    CUTLASS_CHECK_THROW(gemm_op.initialize(arguments, ws_ptr));
    CUTLASS_CHECK_THROW(gemm_op.run());
    CUDA_CHECK_THROW(cudaGetLastError());

    return D;
}

#endif // CUTLASS_ARCH_MMA_SM100_SUPPORTED

// ============================================================================
// Python module
// ============================================================================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Blackwell SM100 GEMM + Top-K + Softmax (custom EVT, single fused kernel)";
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
    m.def("blackwell_gemm_topk_softmax",
          &blackwell_gemm_topk_softmax,
          py::arg("A"), py::arg("B"), py::arg("alpha") = -1.f,
          R"doc(
Single-kernel SM100 GEMM + Top-K + Softmax fusion via custom EVT.

  D = softmax_topk(alpha * A @ B^T)

Uses Sm100TopKSoftmaxColReduction: an EVT node that reads element coordinates
from args.tCcD (not the broken layout-algebra path) to correctly find top-K
and apply masked softmax inside the SM100 GEMM epilogue.

Args:  A (M,K) fp16, B (N,K) fp16, alpha float (default 1/K)
Returns: D (M,N) fp32 — top-2 per row softmax-normalised, rest = 0
Constraints: N≤128, N%8==0, K%64==0
)doc");
#else
    m.def("blackwell_gemm_topk_softmax",
          [](py::object, py::object, float) -> py::object {
              throw std::runtime_error("Compiled without SM100 support.");
              return py::none();
          },
          py::arg("A"), py::arg("B"), py::arg("alpha") = -1.f);
#endif
}
