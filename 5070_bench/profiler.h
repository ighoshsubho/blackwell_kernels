#pragma once
#include <cstdint>
#include <cuda_runtime.h>

enum ProfilerTag : uint32_t {
  PROF_SETUP = 0,
  PROF_WAIT_MMA,
  PROF_ISSUE_TMA,
  PROF_WAIT_TURN,
  PROF_WAIT_TMA,
  PROF_MMA,
  PROF_EPILOGUE,
  PROF_NUM_TAGS,
};

struct ProfEvent {
  uint32_t tag;
  uint32_t sm_id;
  uint32_t start_cyc; // cycles relative to CTA t0
  uint32_t dur_cyc;   // duration in cycles
};
static_assert(sizeof(ProfEvent) == 16);

#ifdef ENABLE_PROFILER

static __device__ uint4    *g_prof_buf         = nullptr;
static __device__ uint32_t *g_prof_counts      = nullptr;
static __device__ int       g_prof_max_entries = 0;

#define PROF_DEFINE_SETTER(fn_name)                                                    \
  void fn_name(void *d_buf, uint32_t *d_counts, int max_entries) {                     \
    uint4 *buf4 = reinterpret_cast<uint4 *>(d_buf);                                    \
    cudaMemcpyToSymbol(g_prof_buf, &buf4, sizeof(buf4));                               \
    cudaMemcpyToSymbol(g_prof_counts, &d_counts, sizeof(d_counts));                    \
    cudaMemcpyToSymbol(g_prof_max_entries, &max_entries, sizeof(max_entries));         \
  }

__device__ inline uint64_t prof_clock64() {
  uint64_t t;
  asm volatile("mov.u64 %0, %clock64;" : "=l"(t) :: "memory");
  return t;
}

struct WarpProfiler {
  uint4    *out_;
  uint32_t *cnt_ptr_;
  uint64_t  t0_;
  uint64_t  start_t_;
  uint32_t  sm_id_;
  uint32_t  tag_;
  int       cnt_;
  int       max_entries_;
  bool      active_;

  __device__ void init(int track_id, bool active, uint64_t cta_t0) {
    active_ = active && (g_prof_buf != nullptr);
    if (!active_) return;
    max_entries_ = g_prof_max_entries;
    out_         = g_prof_buf + static_cast<size_t>(track_id) * max_entries_;
    cnt_ptr_     = g_prof_counts + track_id;
    asm volatile("mov.u32 %0, %smid;" : "=r"(sm_id_));
    t0_  = cta_t0;
    cnt_ = 0;
  }

  __device__ void start(ProfilerTag tag) {
    if (!active_) return;
    tag_     = static_cast<uint32_t>(tag);
    start_t_ = prof_clock64();
  }

  __device__ void stop() {
    if (!active_ || cnt_ >= max_entries_) return;
    const uint64_t now = prof_clock64();
    // Single 16-byte global store, zero GMEM reads
    out_[cnt_++] = make_uint4(
        tag_,
        sm_id_,
        static_cast<uint32_t>(start_t_ - t0_),
        static_cast<uint32_t>(now - start_t_));
  }

  __device__ void flush() {
    if (!active_) return;
    *cnt_ptr_ = static_cast<uint32_t>(cnt_);
  }
};

#define PROF_DECL()                     WarpProfiler _prof; __shared__ uint64_t _prof_t0
#define PROF_MARK_T0(cond)              do { if (cond) _prof_t0 = prof_clock64(); } while (0)
#define PROF_INIT(track_id, cond)       _prof.init((track_id), (cond), _prof_t0)
#define PROF_START(tag)                 _prof.start((tag))
#define PROF_STOP()                     _prof.stop()
#define PROF_FLUSH()                    _prof.flush()

#else  // ENABLE_PROFILER not defined -> zero overhead

#define PROF_DEFINE_SETTER(fn_name)
#define PROF_DECL()                     ((void)0)
#define PROF_MARK_T0(cond)              ((void)0)
#define PROF_INIT(track_id, cond)       ((void)0)
#define PROF_START(tag)                 ((void)0)
#define PROF_STOP()                     ((void)0)
#define PROF_FLUSH()                    ((void)0)

#endif
