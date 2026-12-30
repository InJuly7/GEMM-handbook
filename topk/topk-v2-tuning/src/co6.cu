// hipcc -O3 -std=c++20 --offload-arch=gfx938 co6.cu -o test && ./test C
// DTK 26.04.1. SGLang 236bc3a6ced0abc3bb79f025cdd46e0946796759 vs 9a0f4fa266. Apache-2.0.
// co6 | ci0 plus exact first-pass rank dedicated late guard
// Upstream credits: vLLM persistent_topk.cuh and FlashInfer topk.cuh.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <numeric>
#include <limits>
#include <cfloat>
#include <cstring>
#include <dlfcn.h>
#define USE_ROCM 1
#define SGL_DEVICE __forceinline__ __device__
#ifndef __grid_constant__
#define __grid_constant__
#endif
namespace sglang::device {
constexpr unsigned kWarpThreads = 32;
using fp16_t = __half;
template<class T, class U> SGL_DEVICE T cast(U x) {return T(x);}
template<bool P> SGL_DEVICE void PDLWaitPrimary() {static_assert(!P);}
SGL_DEVICE void enable_smem_spilling() {}
namespace warp {
using mask_t = uint32_t;
template<class T> SGL_DEVICE T reduce_sum(T x) {
#pragma unroll
  for (int i=16;i;i>>=1) x += __shfl_xor(x,i,32);
  return x;
}
}
template<class T, unsigned N> struct alignas(sizeof(T)*N) AlignedVector {
  T a[N];
  SGL_DEVICE T& operator[](int i) {return a[i];}
  SGL_DEVICE T operator[](int i) const {return a[i];}
  SGL_DEVICE void fill(T x) {
#pragma unroll
    for(int i=0;i<N;i++) a[i]=x;
  }
  SGL_DEVICE void load(const T* p, unsigned i=0) {
    *this = reinterpret_cast<const AlignedVector*>(p)[i];
  }
};
}
namespace sglang {

namespace device::topk {

#ifndef USE_ROCM
namespace cg = cooperative_groups;
#endif

/// sgl_kernel names the warp size `kWarpThreads`; alias it locally as `kWarpSize`.
inline constexpr uint32_t kWarpSize = kWarpThreads;

// ---------------------------------------------------------------------------
// Shared-memory storage sized/aligned for several impl `Smem` types
// ---------------------------------------------------------------------------

/// Compile-time max over a non-empty pack (avoids an <algorithm> dependency).
template <typename T>
constexpr T ct_max(T a) {
  return a;
}
template <typename T, typename... Ts>
constexpr T ct_max(T a, Ts... rest) {
  const T m = ct_max(rest...);
  return a > m ? a : m;
}

/// Static shared-memory buffer sized + aligned to hold any one of the given
/// impl `Smem` types. A kernel that dispatches across several paths (e.g. the
/// fused small-batch kernel runs either Streaming or Cluster; the main kernel
/// runs any of Register2/Register4/Streaming) declares one
/// `__shared__ MaxSmem<...> smem` and hands `&smem` to whichever forward() it
/// calls -- instead of hand-picking "the largest" type and relying on it
/// staying the largest. `&smem` converts to the `void*` the forwards expect;
/// the buffer is aligned to the strictest member, so the cast is well-aligned.
template <typename... Smems>
struct MaxSmem {
  static constexpr size_t kSize = ct_max(sizeof(Smems)...);
  static constexpr size_t kAlign = ct_max(alignof(Smems)...);
  alignas(kAlign) uint8_t storage[kSize];
};

// ---------------------------------------------------------------------------
// Order-preserving float -> integer key extraction
// ---------------------------------------------------------------------------

SGL_DEVICE float normalize_exact_zero(float x) {
  return (__float_as_uint(x) & 0x7FFFFFFFu) == 0 ? 0.0f : x;
}

template <bool kExactLowIdx = false>
SGL_DEVICE uint32_t extract_exact_bin(float x) {
  if constexpr (kExactLowIdx) {
    if ((__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    x = normalize_exact_zero(x);
  }
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

template <uint32_t kBits, bool kExactLowIdx = false>
SGL_DEVICE uint32_t extract_coarse_bin(float x) {
  static_assert(0 < kBits && kBits < 15);
  if constexpr (kExactLowIdx) {
    // Reserve the lowest bin for either sign of NaN in the exact path.
    if ((__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    x = normalize_exact_zero(x);
  }
  const auto hx = cast<fp16_t>(x);
  const uint16_t bits = *reinterpret_cast<const uint16_t*>(&hx);
  const uint16_t key = (bits & 0x8000) ? ~bits : bits | 0x8000;
  return key >> (16 - kBits);
}

// Smallest fp32 value `v` for which `extract_coarse_bin<kBits>(v) >= bin`, i.e. the
// lower fp32 boundary of coarse bin `bin`. Because `extract_coarse_bin` is monotonic
// non-decreasing in its argument, the collect pass can classify an element with two
// fp32 comparisons against these boundaries instead of recomputing the fp16 bin --
// removing the F2F conversion and bit-twiddle from the (compute-bound) second pass.
// Returns -inf for bin 0 (everything qualifies) and +inf for bins past the top.
template <uint32_t kBits>
SGL_DEVICE float coarse_bin_lower_bound(uint32_t bin) {
  constexpr uint32_t kShift = 16 - kBits;
  const uint32_t key = bin << kShift;  // ordered16 key at the low edge of `bin`
  // ordered16 -> fp16 value (inverse of the transform in extract_coarse_bin);
  // finite keys only.
  const auto to_finite_val = [](uint32_t okey) -> float {
    const uint16_t ob = static_cast<uint16_t>(okey);
    const uint16_t hb = (ob & 0x8000) ? static_cast<uint16_t>(ob ^ 0x8000) : static_cast<uint16_t>(~ob);
    return cast<float>(*reinterpret_cast<const fp16_t*>(&hb));
  };
  // Fast path, hoisted above the per-key special cases so both keys are
  // range-checked at once: `key` and `key - 1` both land in the finite band
  // [0x0401, 0xFBFF] -- every boundary a finite-score threshold produces.
  // fp16 rounds to nearest, so the fp32 boundary is the midpoint between the
  // fp16 values at `key` and `key - 1`. (Verified bit-exact against the slow
  // path for every bin of kBits 10 and 12, and measured faster than either
  // per-key dispatch or an ordered-bit decrement trick -- the two conversions
  // are independent and issue in parallel.)
  if (key - 0x0401u <= 0xFBFFu - 0x0401u && bin < (1u << kBits)) {
    return 0.5f * (to_finite_val(key) + to_finite_val(key - 1));
  }
  // Slow path: an edge of `bin` touches the +/-inf keys or NaN key space.
  // The ordered-key line is: [0, 0x03FF) negative-NaN space, 0x03FF = -inf,
  // [0x0400, 0xFC00) finite, 0xFC00 = +inf, (0xFC00, 0xFFFF] positive-NaN
  // space. Treat the +/-inf keys as +/-65536 (one ideal step past fp16 max,
  // so the midpoint lands exactly on +/-65520 -- the fp32->fp16
  // round-to-nearest overflow threshold) and saturate NaN-space keys, keeping
  // the returned boundaries finite-or-inf and monotone. Otherwise a threshold
  // bin at/next to the inf bin gets NaN boundaries, the collect pass matches
  // nothing, and rows whose scores contain >= topk (+/-)inf or >65504 values
  // come back short -- the padded slots then illegal-address downstream.
  if (bin == 0) return -FLT_MAX;
  if (bin >= (1u << kBits)) return FLT_MAX;
  const auto to_val = [&](uint32_t okey) -> float {
    constexpr float k_Inf = std::numeric_limits<float>::infinity();
    if (okey < 0x03FFu) return -k_Inf;
    if (okey == 0x03FFu) return -65536.0f;
    if (okey == 0xFC00u) return 65536.0f;
    if (okey > 0xFC00u) return FLT_MAX;
    return to_finite_val(okey);
  };
  return 0.5f * (to_val(key) + to_val(key - 1));
}

SGL_DEVICE uint32_t warp_inclusive_sum(uint32_t lane_id, uint32_t val) {
#pragma unroll
  for (uint32_t offset = 1; offset < 32; offset *= 2) {
#ifdef USE_ROCM
    uint32_t n = __shfl_up(val, offset, 32);
#else
    uint32_t n = __shfl_up_sync(0xFFFFFFFF, val, offset);
#endif
    if (lane_id >= offset) val += n;
  }
  return val;
}

SGL_DEVICE uint32_t warp_sum_bool(bool pred, warp::mask_t mask = 0xFFFFFFFFu) {
#ifdef USE_ROCM
  // Each physical wave64 contains two independent logical warp32 groups.
  const uint32_t shift = warpSize == 64 ? (threadIdx.x & 32u) : 0u;
  const auto ballot = static_cast<uint64_t>(__ballot(pred));
  return __popc(static_cast<uint32_t>(ballot >> shift) & static_cast<uint32_t>(mask));
#else
  return __popc(__ballot_sync(mask, pred));
#endif
}

struct alignas(8) TieValue {
  float value;
  uint32_t idx;
  inline static constexpr uint32_t kInvalidIndex = 0xFFFFFFFFu;
  inline static constexpr TieValue invalid() {
    return TieValue{-FLT_MAX, kInvalidIndex};
  }
};

// ---------------------------------------------------------------------------
// Per-batch problem description + page-table transform sink
// ---------------------------------------------------------------------------

SGL_DEVICE int32_t page_to_indices(const int32_t* __restrict__ page_table, uint32_t i, uint32_t page_bits) {
  const uint32_t mask = (1u << page_bits) - 1u;
  return (page_table[i >> page_bits] << page_bits) | (i & mask);
}

/// One batch element's worth of work. `emit(pos, raw_idx)` writes the selected raw
/// index to output slot `pos`; `transform_output` then applies the page-table
/// transform in a separate pass.
struct TopKProblem {
  const float* __restrict__ in;
  int32_t* __restrict__ out;  // page_indices [topk]
  const int32_t* __restrict__ page_table;
  uint32_t topk;
  uint32_t seq_len;
  uint32_t page_bits;
  int32_t bias = 0;  // needed by ragged mode

  SGL_DEVICE void emit(uint32_t pos, uint32_t raw_idx) const {
    if (seq_len <= 16384) {
      const uint32_t shift = seq_len <= 8192 ? 3 : 4;
      const uint32_t mask = (1u << shift)-1;
      atomicOr(reinterpret_cast<uint32_t*>(out) + (raw_idx >> shift), 1u << (raw_idx & mask));
    } else {
      out[pos] = static_cast<int32_t>(raw_idx) + bias;
    }
  }
  SGL_DEVICE void transform_output(uint32_t t, int32_t raw) const {
    out[t] = raw < 0 ? -1 : page_to_indices(page_table, raw, page_bits);
  }
};

// ---------------------------------------------------------------------------
// Shared configuration + tie handling (exact radix select on the threshold bin)
// ---------------------------------------------------------------------------

struct TopKConfig {
  static constexpr uint32_t kMaxTopK = 2048;
  static constexpr uint32_t kBlockSize = 1024;
  static constexpr uint32_t kOccupancy = 2;
  static constexpr uint32_t kNumWarps = kBlockSize / kWarpSize;
  // kMaxNumTie must be >= kMaxTopK: the collect pass keeps at most kMaxNumTie
  // threshold-bin candidates, and up to `topk` output slots may have to be
  // filled from them (above_count can be 0, e.g. heavily tied or all-inf
  // scores). A smaller cap leaves slots that handle_tie can only pad, and
  // padded slots inside the first min(seq_len, topk) entries are dereferenced
  // by downstream sparse attention.
  static constexpr uint32_t kMaxNumTie = 2048;
  static constexpr uint32_t kRadixSize = 1 << 8;
  static constexpr uint32_t kTopKItems = (kMaxTopK + kBlockSize - 1) / kBlockSize;
  // tie candidates owned per thread in the strided handle_tie loops
  static constexpr uint32_t kTieItems = kMaxNumTie / kBlockSize;
  static_assert(kMaxNumTie >= kMaxTopK && kMaxNumTie % kBlockSize == 0 && kBlockSize % kNumWarps == 0);

  struct TieHandleSmem {
    struct alignas(16) MatchBin {
      uint32_t bin;
      uint32_t above_count;
      uint32_t equal_count;
      uint32_t _pad = 0;
    };
    alignas(128) uint32_t counter;
    alignas(128) uint32_t counter_final;
    MatchBin match;
    uint32_t warp_sum[kNumWarps];
    uint32_t histogram[2][kRadixSize];
  };

  /// Resolve the threshold bin's ties exactly. `base` is the number of strictly
  /// "above" elements already emitted (final output starts at slot `base`);
  /// `topk` here is the number of remaining slots to fill (== global_topk - base).
  template <bool kExactLowIdx = false>
  SGL_DEVICE static void handle_tie(  //
      const TieValue* tie_buffer,
      const TopKProblem& problem,
      const uint32_t base,
      const uint32_t num_ties,
      const uint32_t topk,
      TieHandleSmem* smem) {
    constexpr auto is_greater = [](const TieValue& a, const TieValue& b) {
      if constexpr (kExactLowIdx) {
        if (a.idx == TieValue::kInvalidIndex) return false;
        if (b.idx == TieValue::kInvalidIndex) return true;
        const auto a_key = extract_exact_bin<kExactLowIdx>(normalize_exact_zero(a.value));
        const auto b_key = extract_exact_bin<kExactLowIdx>(normalize_exact_zero(b.value));
        return a_key > b_key || (a_key == b_key && a.idx < b.idx);
      }
      return (a.value > b.value) || (a.value == b.value && a.idx < b.idx);
    };
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = tx / kWarpSize;
    static_assert(kNumWarps == kWarpSize);

    if (num_ties <= topk) {
      for (uint32_t t = tx; t < num_ties; t += kBlockSize) {
        problem.emit(base + t, tie_buffer[t].idx);
      }
      for (uint32_t t = num_ties + tx; t < topk; t += kBlockSize) {
        problem.emit(base + t, base + t);
      }
    } else if (num_ties <= kWarpSize) {
      if (lane_id >= num_ties || warp_id >= num_ties) return;  // some threads are idle
      /// NOTE: use long long to avoid mask overflow when num_tie == 32
      const auto mask = static_cast<warp::mask_t>((1ull << num_ties) - 1u);
      const auto tie = tie_buffer[lane_id];
      const auto target = tie_buffer[warp_id];
      const auto rank = warp_sum_bool(is_greater(tie, target), mask);
      if (lane_id == 0 && rank < topk) problem.emit(base + rank, target.idx);
    } else if (num_ties <= kWarpSize * 2) {
      // 64 x 64 topk implementation: each thread takes 2 elements
      const auto warp_id_0 = warp_id;
      const auto warp_id_1 = warp_id + kWarpSize;
      const auto lane_id_1 = lane_id + kWarpSize;
      const auto invalid = TieValue::invalid();
      const auto tie_0 = tie_buffer[lane_id];
      const auto tie_1 = lane_id_1 < num_ties ? tie_buffer[lane_id_1] : invalid;
      const auto target_0 = tie_buffer[warp_id_0];
      const auto target_1 = !kExactLowIdx || warp_id_1 < num_ties ? tie_buffer[warp_id_1] : invalid;
      if (true) {  // NOTE: warp_id_0 <= kNumWarps < num_ties
        const auto rank_0 = warp_sum_bool(is_greater(tie_0, target_0));
        const auto rank_1 = warp_sum_bool(is_greater(tie_1, target_0));
        const auto rank = rank_0 + rank_1;
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target_0.idx);
      }
      if (warp_id_1 < num_ties) {
        const auto rank_0 = warp_sum_bool(is_greater(tie_0, target_1));
        const auto rank_1 = warp_sum_bool(is_greater(tie_1, target_1));
        const auto rank = rank_0 + rank_1;
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target_1.idx);
      }
    } else if (num_ties <= kWarpSize * 4) {
      // 128 x 128 topk implementation: each thread takes 4 elements and does local sort + merge
      const auto invalid = TieValue::invalid();
      const TieValue tie[] = {
          tie_buffer[lane_id + 0 * kWarpSize],
          tie_buffer[lane_id + 1 * kWarpSize],
          lane_id + 2 * kWarpSize < num_ties ? tie_buffer[lane_id + 2 * kWarpSize] : invalid,
          lane_id + 3 * kWarpSize < num_ties ? tie_buffer[lane_id + 3 * kWarpSize] : invalid,
      };
      const TieValue target[] = {
          tie_buffer[warp_id + 0 * kWarpSize],
          tie_buffer[warp_id + 1 * kWarpSize],
          !kExactLowIdx || warp_id + 2 * kWarpSize < num_ties ? tie_buffer[warp_id + 2 * kWarpSize] : invalid,
          !kExactLowIdx || warp_id + 3 * kWarpSize < num_ties ? tie_buffer[warp_id + 3 * kWarpSize] : invalid,
      };
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i >= 2 && warp_id + i * kWarpSize >= num_ties) break;
        uint32_t rank = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          rank += warp_sum_bool(is_greater(tie[j], target[i]));
        }
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target[i].idx);
      }
    } else if (num_ties <= kBlockSize) {
      // Common case: one candidate per thread.
      radix_tie_select<1, kExactLowIdx>(tie_buffer, problem, base, num_ties, topk, smem);
    } else {
      // Rare overflow case (kBlockSize < num_ties <= kMaxNumTie), kept out of
      // the common path so it alone pays the multi-item register cost.
      radix_tie_select<kTieItems, kExactLowIdx>(tie_buffer, problem, base, num_ties, topk, smem);
    }
  }

  /// Exact radix select over the tie candidates: each thread owns kItems
  /// strided elements (inactive beyond num_ties). Requires
  /// num_ties <= kItems * kBlockSize.
  template <uint32_t kItems, bool kExactLowIdx>
  SGL_DEVICE static void radix_tie_select(  //
      const TieValue* tie_buffer,
      const TopKProblem& problem,
      const uint32_t base,
      const uint32_t num_ties,
      const uint32_t topk,
      TieHandleSmem* smem) {
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = tx / kWarpSize;

    using Key = std::conditional_t<kExactLowIdx, uint64_t, uint32_t>;
    constexpr int kRounds = sizeof(Key);
    bool active[kItems];
    Key key[kItems];
    uint32_t idx[kItems];
    uint32_t write_pos[kItems];
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      const auto t = tx + i * kBlockSize;
      active[i] = t < num_ties;
      const auto tie = active[i] ? tie_buffer[t] : TieValue::invalid();
      if constexpr (kExactLowIdx) {
        const auto score_key = extract_exact_bin<kExactLowIdx>(normalize_exact_zero(tie.value));
        key[i] = (static_cast<uint64_t>(score_key) << 32) | (UINT32_MAX - tie.idx);
      } else {
        key[i] = extract_exact_bin(tie.value);
      }
      idx[i] = tie.idx;
      write_pos[i] = topk;
    }
    uint32_t topk_remain = topk;
    if (tx < kRadixSize) smem->histogram[0][tx] = 0;
    if (tx == kRadixSize) smem->counter = smem->counter_final = 0;
    __syncthreads();
    uint32_t total_active = num_ties;

#pragma unroll
    for (int round = 0; round < kRounds; round++) {
      const bool last_round = round == kRounds - 1;
      const uint32_t shift = (kRounds - 1 - round) * 8;
      const auto hist_idx = round % 2;
      const auto histogram = smem->histogram[hist_idx];

#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        if (active[i]) atomicAdd(&histogram[(key[i] >> shift) & 0xFFu], 1);
      }
      if (!last_round && tx < kRadixSize) {
        smem->histogram[hist_idx ^ 1][tx] = 0;
      }
      __syncthreads();

      uint32_t hist_val = 0;
      uint32_t warp_inc = 0;
      if (tx < kRadixSize) {
        hist_val = histogram[tx];
        warp_inc = warp_inclusive_sum(lane_id, hist_val);
        if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc;
      }
      __syncthreads();
      if (tx < kRadixSize) {
        const auto inter = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0);
        const auto prefix = inter + warp_inc;      // inclusive prefix through this bin
        const auto above = total_active - prefix;  // elements in bins ABOVE this one
        // 3. Find threshold bin
        if (above < topk_remain && above + hist_val >= topk_remain) {
          smem->match = {tx, above, hist_val};
        }
      }
      __syncthreads();

      const auto [threshold_bin, above_count, equal_count, __] = smem->match;
      if (!last_round) total_active = equal_count;
      topk_remain -= above_count;

      // 4. Scatter
#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        if (!active[i]) continue;
        const uint32_t bin = (key[i] >> shift) & 0xFFu;
        if (bin > threshold_bin) {
          write_pos[i] = atomicAdd(&smem->counter, 1);
          active[i] = false;
        } else if (bin < threshold_bin) {
          active[i] = false;
        } else if (last_round) {
          write_pos[i] = topk - topk_remain + atomicAdd(&smem->counter_final, 1);
        }
        // Stay active for the next round when the bin matches the threshold.
      }

      if (last_round || topk_remain == 0) break;
    }

#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      if (write_pos[i] < topk) problem.emit(base + write_pos[i], idx[i]);
    }
  }
};

#ifdef USE_ROCM
// One logical warp per entry. Every warp scans the same 32 totals, so the
// block gets both a stable output position and the total without atomics.
struct BlockRank {
  uint32_t before;
  uint32_t total;
};

SGL_DEVICE BlockRank block_rank(uint32_t count, uint32_t* sums) {
  const auto lane = threadIdx.x % kWarpSize;
  const auto warp = threadIdx.x / kWarpSize;
  const auto inc = warp_inclusive_sum(lane, count);
  if (lane == kWarpSize - 1) sums[warp] = inc;
  __syncthreads();
  const auto prefix = warp_inclusive_sum(lane, sums[lane]);
  __syncthreads();
  const auto prior = __shfl(prefix, (warp + kWarpSize - 1) % kWarpSize, kWarpSize);
  return {inc - count + (warp ? prior : 0u), __shfl(prefix, kWarpSize - 1, kWarpSize)};
}

SGL_DEVICE uint32_t scan16(uint32_t v) {
  // Four shifts within one 16-lane row, with zero outside that row.
  v+=__builtin_amdgcn_mov_dpp(v,0x111,15,15,true);
  v+=__builtin_amdgcn_mov_dpp(v,0x112,15,15,true);
  v+=__builtin_amdgcn_mov_dpp(v,0x114,15,15,true);
  v+=__builtin_amdgcn_mov_dpp(v,0x118,15,15,true);
  return v;
}
SGL_DEVICE uint32_t scan32(uint32_t v) {
  const auto row=scan16(v);
  const auto carry=__shfl(row,15,32);
  return row+(threadIdx.x&16 ? carry : 0u);
}

SGL_DEVICE BlockRank cache_rank(uint32_t count,uint32_t* sums) {
  constexpr uint32_t width=32;
  constexpr uint32_t groups=1024/width;
  const auto lane=threadIdx.x%width, group=threadIdx.x/width;
  const auto inc=scan32(count);
  if (lane==width-1) sums[group]=inc;
  __syncthreads();
  const auto prefix=scan32(sums[lane]);
  // The next sums write is preceded by a separate block barrier.
  const auto prior=__shfl(prefix,(group+groups-1)%groups,groups);
  return {inc-count+(group ? prior : 0u),__shfl(prefix,groups-1,groups)};
}

template <uint32_t Words>
SGL_DEVICE void
write_bitmap(const uint32_t (&words)[Words], int32_t* out, int32_t offset, uint32_t start, uint32_t pos, uint32_t split = 0, uint32_t skip = 0) {
  const auto tx = threadIdx.x;
#pragma unroll
  for (uint32_t w = 0; w < Words; ++w) {
    auto word = words[w];
    while (word) {
      const uint32_t index = start + 32 * (tx * Words + w) + __ffs(word) - 1;
      out[pos++] = offset + static_cast<int32_t>(index < split ? index : index + skip);
      word &= word - 1;
    }
  }
}

// The fast selector reserves slots with atomics. Canonicalize its 2048
// distinct indices in LDS so eager and replay write identical permutations.
// Reuse the dead histogram/tie storage, tiling arbitrarily long windows.
SGL_DEVICE void emit_wide(const int32_t* selected, int32_t* out, uint32_t length, int32_t offset, uint32_t* bits) {
  constexpr auto threads = TopKConfig::kBlockSize;
  constexpr uint32_t words = 4;
  constexpr auto span = threads * 32 * words;
  const auto tx = threadIdx.x;
  const uint32_t a = selected[tx] - offset;
  const uint32_t b = selected[tx + threads] - offset;
  uint32_t base = 0;
  for (uint32_t start = 0; start < length; start += span) {
#pragma unroll
    for (uint32_t j=0; j<words; ++j) bits[tx*words+j] = 0;
    __syncthreads();
    if (a - start < span) atomicOr(bits + (a - start) / 32, 1u << (a % 32));
    if (b - start < span) atomicOr(bits + (b - start) / 32, 1u << (b % 32));
    __syncthreads();
    uint32_t local[words], count=0;
#pragma unroll
    for (uint32_t j=0; j<words; ++j) {
      local[j]=bits[tx*words+j];
      count+=__popc(local[j]);
    }
    const auto rank=block_rank(count,bits+threads*words);
    uint32_t pos = base + rank.before;
#pragma unroll
    for (uint32_t j=0; j<words; ++j) {
      auto word = local[j];
      const auto begin = start + 32*(tx*words+j);
      if (word == 0xffffffffu && (reinterpret_cast<uintptr_t>(out+pos) & 15u)==0) {
#pragma unroll
        for (uint32_t k=0; k<32; k+=4) {
          const int32_t v = offset + static_cast<int32_t>(begin+k);
          *reinterpret_cast<int4*>(out+pos+k) = make_int4(v,v+1,v+2,v+3);
        }
        pos += 32;
      } else {
        while (word) {
          out[pos++] = offset + static_cast<int32_t>(begin + __ffs(word) - 1);
          word &= word-1;
        }
      }
    }
    base += rank.total;
    if (base == TopKConfig::kMaxTopK) break;
  }
}

SGL_DEVICE void emit_sorted(const int32_t* selected, int32_t* out, uint32_t length, int32_t offset, uint32_t* bits) {
  constexpr auto threads = TopKConfig::kBlockSize;
  constexpr auto span = threads * 32;
  const auto tx = threadIdx.x;
  const uint32_t a = selected[tx] - offset;
  const uint32_t b = selected[tx + threads] - offset;
  uint32_t base = 0;
  for (uint32_t start = 0; start < length; start += span) {
    bits[tx] = 0;
    __syncthreads();
    if (a - start < span) atomicOr(bits + (a - start) / 32, 1u << (a % 32));
    if (b - start < span) atomicOr(bits + (b - start) / 32, 1u << (b % 32));
    __syncthreads();
    auto word = bits[tx];
    const auto rank = block_rank(__popc(word), bits + threads);
    auto pos = base + rank.before;
    while (word) {
      out[pos++] = offset + static_cast<int32_t>(start + 32 * tx + __ffs(word) - 1);
      word &= word - 1;
    }
    base += rank.total;
    if (base == TopKConfig::kMaxTopK) break;
  }
}

struct RepairSmem {
  static constexpr uint32_t kBins = 512;
  static constexpr uint32_t kShards = 1;
  uint32_t hist[kShards][kBins];
  uint32_t edge[2048];
  uint32_t packed[2048];
  uint32_t sums[TopKConfig::kNumWarps];
  uint32_t digit;
  uint32_t remaining;
};

// The coarse key rounds to half first. In the normal finite range, recover
// the interval in ordered FP32 space instead of treating it as a bit prefix.
// At a negative midpoint the lower half is even, so the boundary is open.
SGL_DEVICE uint32_t repair_boundary(uint32_t bin) {
  return extract_exact_bin<true>(coarse_bin_lower_bound<12>(bin)) + (bin < 0x800u);
}

template<bool narrow>
SGL_DEVICE void repair_impl(const float* in, int32_t* out, uint32_t length, int32_t offset, RepairSmem& smem) {
  constexpr auto threads = TopKConfig::kBlockSize;
  constexpr auto k = TopKConfig::kMaxTopK;
  constexpr auto bins = RepairSmem::kBins;
  constexpr auto shards = RepairSmem::kShards;
  const auto tx = threadIdx.x;
  const auto shard = tx % shards;
  const uint32_t hint = out[1];
  const uint32_t split = out[2], skip = out[3];
  length -= skip;
  const auto physical = [=](uint32_t i) { return i < split ? i : i + skip; };
  // Finish reading metadata before any wave writes the output.
  __syncthreads();
  const auto bin = (hint >> 12)&4095u;
  // Subnormals, zero, infinities, NaNs and unhinted rows use the full key.
  uint32_t threshold = narrow ? repair_boundary(bin) : 0u;
  uint32_t limit = narrow ? repair_boundary(bin + 1) - threshold - 1 : 0xffffffffu;
  uint32_t ties_left = narrow ? (hint & 0xfffu) : k;
  const uint32_t head = (-(reinterpret_cast<uintptr_t>(in) / sizeof(float))) & 3u;
  const uint32_t tail = head + ((length - head) & ~3u);
  // Opposite-sign values map to the other half of uint32. Same-sign
  // NaNs stay beyond infinity. Neither can fall inside a normal bucket.
  const uint32_t mask = bin < 0x800 ? 0xffffffffu : 0x80000000u;
  const auto radix_key = [=](float v) {
    return narrow ? (__float_as_uint(v) ^ mask) : extract_exact_bin<true>(v);
  };
  constexpr uint32_t stripes=3;
  const uint32_t pad=(4u-head)&3u;
  if (narrow && skip && length+pad<=stripes*4*threads && limit>=2047u) {
    const uint32_t upper=threshold+limit;
    // Reuse the histogram initialization barrier to share one wave's decision.
    if (tx<64) {
      const auto lane=tx%64;
      const auto pivot=(2*(lane/16)+1)*(length/8);
      const auto i=((pivot+pad)&~3u)-pad+4*(lane%16);
      AlignedVector<float,4> probes;
      probes.load(in+physical(i));
      uint32_t coverage=0;
  #pragma unroll
      for (uint32_t j=0;j<4;++j) {
        const auto distance=upper-radix_key(probes[j]);
        coverage+=__popcll(__ballot(distance<2048));
      }
      if (!tx) smem.digit=coverage*length>=128u*ties_left;
    }
    smem.packed[tx]=smem.packed[tx+threads]=0;
    __syncthreads();
    if (smem.digit) {
    AlignedVector<float,4> cache[stripes];
#pragma unroll
    for (uint32_t s=0;s<stripes;++s) {
      const uint32_t i=(s*threads+tx)*4;
      if (i>=pad && i+4<=length+pad) cache[s].load(in+physical(i-pad));
      else {
#pragma unroll
        for (uint32_t j=0;j<4;++j) {
          const uint32_t ix=i+j-pad;
          cache[s][j]=ix<length ? in[physical(ix)] : -__uint_as_float(0x7f800000u);
        }
      }
    }
#pragma unroll
    for (uint32_t s=0;s<stripes;++s) {
#pragma unroll
      for (uint32_t j=0;j<4;++j) {
        const uint32_t d=upper-radix_key(cache[s][j]);
        if (d<2048) atomicAdd(smem.packed+d,1u);
      }
    }
    __syncthreads();
    const auto first=smem.packed[2*tx],second=smem.packed[2*tx+1];
    const auto rank=cache_rank(first+second,smem.sums);
    if (rank.total>=ties_left) {
      if (rank.before<ties_left && rank.before+first+second>=ties_left) {
        const bool next=rank.before+first<ties_left;
        smem.digit=upper-(2*tx+uint32_t(next));
        smem.remaining=ties_left-rank.before-(next ? first : 0u);
      }
      __syncthreads();
      const float cut=__uint_as_float(smem.digit^mask);
      const uint32_t quota=smem.remaining;
      auto* bytes=reinterpret_cast<unsigned char*>(smem.packed);
#pragma unroll
      for (uint32_t s=0;s<4;++s) {
        uint32_t v=0;
        if (s<stripes) {
#pragma unroll
          for (uint32_t j=0;j<4;++j) {
            const auto f=cache[s][j];
            v|=(uint32_t(f==cut) | (uint32_t(f>cut)<<4))<<j;
          }
        }
        bytes[tx+s*threads]=static_cast<unsigned char>(v);
      }
      __syncthreads();
      const auto compact=[](uint32_t v) {
        v=(v&0x000f000fu) | ((v>>4)&0x00f000f0u);
        return (v&255u) | ((v>>8)&0xff00u);
      };
      const auto z=smem.packed[tx];
      auto eq=compact(z);
      const auto gt=compact(z>>4);
      const auto both=cache_rank(__popc(eq)+(__popc(gt)<<16),smem.sums);
      const uint32_t before=both.before&65535u;
      uint32_t pos=(both.before>>16)+min(before,quota);
      if (before>=quota) eq=0;
      else if (before+__popc(eq)>quota) {
        auto rest=eq;
        for (uint32_t j=before;j<quota;++j) rest&=rest-1;
        eq^=rest;
      }
      static_assert(stripes*4*threads<=65536);
      using Index16 [[gnu::may_alias]] = uint16_t;
      auto* indices=reinterpret_cast<Index16*>(smem.packed);
      auto word=eq|gt;
      while (word) {
        const uint32_t i=16*tx+__ffs(word)-1-pad;
        indices[pos++]=static_cast<uint16_t>(i);
        word&=word-1;
      }
      __syncthreads();
      static_assert(k==threads*2);
#pragma unroll
      for (uint32_t p=tx;p<k;p+=threads)
        out[p]=offset+static_cast<int32_t>(physical(uint32_t(indices[p])));
      return;
    }
    }
  }
  bool resolved=false;
  // Only attempt this on long, uncompressed rows in normal finite bins.
  // The hint already excludes every higher bin from ties_left.
  bool attempt=false;
  if (!(hint>>30) && narrow && !skip && length>=32768 && limit+1>=2048u) {
    uint32_t near=0;
    uint32_t repeats=0;
#pragma unroll
    for (uint32_t s=0; s<4; ++s) {
      const auto base=(2*s+1)*(length/(2*4));
      const auto d=threshold+limit-radix_key(in[base+tx%64]);
      near+=__popcll(__ballot(d<2048));
      const auto center=__shfl(d,1,64);
      repeats+=__popcll(__ballot(d<2048 && d==center));
    }
    attempt=uint64_t(near)*length>=128u*ties_left && repeats<80;
  }
  if (attempt) {
    constexpr uint32_t items=2048u/threads;
    const uint32_t upper=threshold+limit;
#pragma unroll
    for (uint32_t j=0; j<items; ++j) smem.edge[tx+j*threads]=0;
    __syncthreads();
    const auto tally=[&](float val) {
      const auto delta=upper-radix_key(val);
      if (delta<2048u) atomicAdd(&smem.edge[delta],1u);
    };
    if (tx < head) tally(in[tx]);
    if (tx < length-tail) tally(in[tail+tx]);
    for (uint32_t i=head+4*tx;i<tail;i+=4*threads) {
      AlignedVector<float,4> v;
      v.load(in+i);
#pragma unroll
      for (uint32_t j=0;j<4;++j) tally(v[j]);
    }
    __syncthreads();
    uint32_t bins_here[items],total=0;
#pragma unroll
    for (uint32_t j=0; j<items; ++j) {
      bins_here[j]=smem.edge[tx*items+j];
      total+=bins_here[j];
    }
    const auto partial=cache_rank(total,smem.sums);
    resolved=partial.total>=ties_left;
    if (resolved) {
      auto before=partial.before;
#pragma unroll
      for (uint32_t j=0;j<items;++j) {
        if (before<ties_left && before+bins_here[j]>=ties_left) {
          smem.digit=upper-(tx*items+j);
          smem.remaining=ties_left-before;
        }
        before+=bins_here[j];
      }
      __syncthreads();
      threshold=smem.digit;
      ties_left=smem.remaining;
    }
  }
  // A shortfall is not evidence of a particular cutoff. Re-run both
  // radix digits over the entire original interval with its original rank.
  if (!resolved) {
    // A normal bucket spans at most 16 half steps (18 FP32 bits).
  #pragma unroll 1
    for (int shift = narrow ? 9 : 27; shift >= 0; shift -= 9) {
  #pragma unroll
      for (uint32_t i = tx; i < shards * bins; i += threads)
        smem.hist[i / bins][i % bins] = 0;
      __syncthreads();
      const auto add = [&](float value) {
        const auto delta = radix_key(value) - threshold;
        if (delta <= limit) {
          const auto digit = delta >> shift;
          atomicAdd(&smem.hist[shard][digit], 1u);
        }
      };
      if (tx < head) add(in[physical(tx)]);
      if (tx < length - tail) add(in[physical(tail + tx)]);
      for (uint32_t i = head + 4 * tx; i < tail; i += 4 * threads) {
        AlignedVector<float, 4> v;
        v.load(in + physical(i));
  #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const auto delta = radix_key(v[j]) - threshold;
          const auto digit = delta >> shift;
          // Merge the lane-zero digit across the active wave. Other digits
          // are striped across banks, including when lane zero is filtered.
          const auto first = __shfl(delta <= limit ? digit : bins, 0);
          const auto votes = __ballot(delta <= limit && digit == first);
          if (delta <= limit && (digit != first || tx % warpSize == 0)) {
            const auto n = digit == first ? __popcll(votes) : 1u;
            atomicAdd(&smem.hist[shard][digit], n);
          }
        }
      }
      __syncthreads();
      const auto digit = bins - 1 - tx;
      uint32_t count = 0;
      if (tx < bins) {
  #pragma unroll
        for (uint32_t s = 0; s < shards; ++s)
          count += smem.hist[s][digit];
      }
      const auto rank = cache_rank(count, smem.sums);
      if (rank.before < ties_left && rank.before + count >= ties_left) {
        smem.digit = digit;
        smem.remaining = ties_left - rank.before;
      }
      __syncthreads();
      threshold += smem.digit << shift;
      limit = (1u << shift) - 1;
      ties_left = smem.remaining;
    }
  
  }
  // Only normal finite thresholds use FP32 comparison (NaNs compare false).
  const float cutoff = __uint_as_float(threshold ^ (bin < 0x800 ? 0xffffffffu : 0x80000000u));
  constexpr uint32_t span=threads*32;
  constexpr uint32_t words=1;
  const uint32_t rem=(reinterpret_cast<uintptr_t>(in)/sizeof(float))&3u;
  const auto extent=length+rem;
  uint32_t base=0;
  for (uint32_t start=0;start<extent && base<k;start+=span) {
    // Store one byte for each aligned float4. Low nibble denotes ties,
    // high nibble denotes strictly greater scores.
    auto bytes=reinterpret_cast<unsigned char*>(smem.packed);
    const uint32_t size=min(span,extent-start);
    for (uint32_t it=tx;it<threads*8;it+=threads) {
      const uint32_t i=start+it*4;
      uint32_t mask=0;
      if (i>=rem && i+4<=extent) {
        AlignedVector<float,4> v;
        v.load(in+physical(i-rem));
#pragma unroll
        for (uint32_t j=0;j<4;++j) {
          const auto key=extract_exact_bin<true>(v[j]);
          const bool eq=narrow ? v[j]==cutoff : key==threshold;
          const bool gt=narrow ? v[j]>cutoff : key>threshold;
          mask |= (uint32_t(eq) | (uint32_t(gt)<<4)) << j;
        }
      } else if (i<extent) {
#pragma unroll
        for (uint32_t j=0;j<4;++j) {
          const auto index=i+j-rem;
          if (index>=length) continue;
          const auto v=in[physical(index)];
          const auto key=extract_exact_bin<true>(v);
          const bool eq=narrow ? v==cutoff : key==threshold;
          const bool gt=narrow ? v>cutoff : key>threshold;
          mask |= (uint32_t(eq) | (uint32_t(gt)<<4)) << j;
        }
      }
      bytes[it]=static_cast<unsigned char>(mask);
    }
    __syncthreads();
    const auto compact=[](uint32_t x) {
      x = (x & 0x000f000fu) | ((x>>4)&0x00f000f0u);
      return (x&255u) | ((x>>8)&0xff00u);
    };
    auto a=smem.packed[2*tx],b=smem.packed[2*tx+1];
    uint32_t tied[1]={compact(a) | (compact(b)<<16)};
    uint32_t result[1]={compact(a>>4) | (compact(b>>4)<<16)};
    const auto count=__popc(tied[0])+(__popc(result[0])<<16);
    static_assert(span < 65536);
    const auto both = cache_rank(count, smem.sums);
    uint32_t before = both.before & 65535u;
    const auto used = min(ties_left, both.total & 65535u);
    const BlockRank rank{(both.before >> 16) + min(before, ties_left), (both.total >> 16) + used};
    auto word = tied[0];
    if (before >= ties_left) word = 0;
    else if (before + __popc(word) > ties_left) {
      auto rest = word;
      for (uint32_t j = before; j < ties_left; ++j) rest &= rest - 1;
      word ^= rest;
    }
    result[0] |= word;
    ties_left -= used;
    // Keep span results in order until the entire row is ready.
    static_assert(words==1 && k==threads*2);
    uint32_t slot=base+rank.before, remaining=result[0];
    while (remaining) {
      const uint32_t logical=start+32*tx+__ffs(remaining)-1-rem;
      smem.edge[slot++]=logical;
      remaining&=remaining-1;
    }
    base+=rank.total;
  }
  __syncthreads();
  #pragma unroll
  for (uint32_t p=tx;p<k;p+=threads)
    out[p]=offset+static_cast<int32_t>(physical(smem.edge[p]));
}

// The compacted row contains at least K copies of in[split - 1].
// With < 2K total entries, no other key can occupy rank K.
SGL_DEVICE void repair_small(const float* in, int32_t* out, uint32_t length, int32_t offset,
                             uint32_t split, uint32_t skip, RepairSmem& smem) {
  constexpr uint32_t k = TopKConfig::kMaxTopK;
  const auto cutoff = extract_exact_bin<true>(in[split-1]);
  const auto tx = threadIdx.x;
  uint32_t gt = 0, eq = 0;
#pragma unroll
  for (uint32_t j=0;j<4;++j) {
    const uint32_t i = tx*4+j;
    if (i < length) {
      const auto key = extract_exact_bin<true>(in[i < split ? i : i+skip]);
      gt |= (key > cutoff) << j;
      eq |= (key == cutoff) << j;
    }
  }
  const auto both = block_rank(__popc(eq) + (__popc(gt) << 16),smem.sums);
  const uint32_t quota = k - (both.total >> 16);
  uint32_t before = both.before & 65535u;
  uint32_t pos = (both.before >> 16) + min(quota,before);
#pragma unroll
  for (uint32_t j=0;j<4;++j) {
    const uint32_t i = tx*4+j;
    const bool tied = (eq >> j) & 1u;
    if (((gt >> j) & 1u) || (tied && before < quota))
      out[pos++] = offset + static_cast<int32_t>(i < split ? i : i+skip);
    before += tied;
  }
}

SGL_DEVICE void repair_exact(const float* in, int32_t* out, uint32_t length, int32_t offset, RepairSmem& smem) {
  const uint32_t skip = out[3];
  if (skip && length - skip < 2*TopKConfig::kMaxTopK) {
    if (skip==length) {
      const uint32_t begin=out[2];
      const uint32_t i=threadIdx.x;
      __syncthreads();
      out[i]=offset+static_cast<int32_t>(begin+i);
      out[i+TopKConfig::kBlockSize]=offset+static_cast<int32_t>(begin+i+TopKConfig::kBlockSize);
      return;
    }
    repair_small(in, out, length - skip, offset, out[2], skip, smem);
    return;
  }
  if (!skip && (uint32_t(out[1])>>31)) {
    const uint32_t hint=out[1];
    const uint32_t threshold=out[2];
    const uint32_t bin=(hint>>12)&4095u;
    uint32_t ties_left=hint&4095u;
    const auto cutoff=__uint_as_float(threshold^(bin<0x800 ? ~0u : 0x80000000u));
    const auto tx=threadIdx.x;
    constexpr uint32_t threads=TopKConfig::kBlockSize;
    constexpr uint32_t k=TopKConfig::kMaxTopK;
    constexpr bool narrow=true;
    constexpr uint32_t split=0;
    const auto physical=[](uint32_t i){return i;};
    __syncthreads();
    constexpr uint32_t span=threads*32;
    constexpr uint32_t words=1;
    const uint32_t rem=(reinterpret_cast<uintptr_t>(in)/sizeof(float))&3u;
    const auto extent=length+rem;
    uint32_t base=0;
    for (uint32_t start=0;start<extent && base<k;start+=span) {
      // Store one byte for each aligned float4. Low nibble denotes ties,
      // high nibble denotes strictly greater scores.
      auto bytes=reinterpret_cast<unsigned char*>(smem.packed);
      const uint32_t size=min(span,extent-start);
      for (uint32_t it=tx;it<threads*8;it+=threads) {
        const uint32_t i=start+it*4;
        uint32_t mask=0;
        if (i>=rem && i+4<=extent) {
          AlignedVector<float,4> v;
          v.load(in+physical(i-rem));
  #pragma unroll
          for (uint32_t j=0;j<4;++j) {
            const auto key=extract_exact_bin<true>(v[j]);
            const bool eq=narrow ? v[j]==cutoff : key==threshold;
            const bool gt=narrow ? v[j]>cutoff : key>threshold;
            mask |= (uint32_t(eq) | (uint32_t(gt)<<4)) << j;
          }
        } else if (i<extent) {
  #pragma unroll
          for (uint32_t j=0;j<4;++j) {
            const auto index=i+j-rem;
            if (index>=length) continue;
            const auto v=in[physical(index)];
            const auto key=extract_exact_bin<true>(v);
            const bool eq=narrow ? v==cutoff : key==threshold;
            const bool gt=narrow ? v>cutoff : key>threshold;
            mask |= (uint32_t(eq) | (uint32_t(gt)<<4)) << j;
          }
        }
        bytes[it]=static_cast<unsigned char>(mask);
      }
      __syncthreads();
      const auto compact=[](uint32_t x) {
        x = (x & 0x000f000fu) | ((x>>4)&0x00f000f0u);
        return (x&255u) | ((x>>8)&0xff00u);
      };
      auto a=smem.packed[2*tx],b=smem.packed[2*tx+1];
      uint32_t tied[1]={compact(a) | (compact(b)<<16)};
      uint32_t result[1]={compact(a>>4) | (compact(b>>4)<<16)};
      const auto count=__popc(tied[0])+(__popc(result[0])<<16);
      static_assert(span < 65536);
      const auto both = cache_rank(count, smem.sums);
      uint32_t before = both.before & 65535u;
      const auto used = min(ties_left, both.total & 65535u);
      const BlockRank rank{(both.before >> 16) + min(before, ties_left), (both.total >> 16) + used};
      auto word = tied[0];
      if (before >= ties_left) word = 0;
      else if (before + __popc(word) > ties_left) {
        auto rest = word;
        for (uint32_t j = before; j < ties_left; ++j) rest &= rest - 1;
        word ^= rest;
      }
      result[0] |= word;
      ties_left -= used;
      // Keep span results in order until the entire row is ready.
      static_assert(words==1 && k==threads*2);
      uint32_t slot=base+rank.before, remaining=result[0];
      while (remaining) {
        const uint32_t logical=start+32*tx+__ffs(remaining)-1-rem;
        smem.edge[slot++]=logical;
        remaining&=remaining-1;
      }
      base+=rank.total;
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t p=tx;p<k;p+=threads)
      out[p]=offset+static_cast<int32_t>(physical(smem.edge[p]));
    return;
  }
  const uint32_t bin = (uint32_t(out[1]) >> 12)&4095u;
  const bool narrow = (bin > 0x040 && bin < 0x7c0) || (bin > 0x840 && bin < 0xfbf);
  if (narrow) repair_impl<true>(in, out, length, offset, smem);
  else repair_impl<false>(in, out, length, offset, smem);
}
#endif

// ---------------------------------------------------------------------------
// Radix base: histogram storage + input iteration + threshold-bin search
// ---------------------------------------------------------------------------

template <uint32_t kHistBits_>
struct TopKRadixBase : TopKConfig {
  static constexpr uint32_t kVecSize = 4;
  static constexpr uint32_t kHistBits = kHistBits_;
  static constexpr uint32_t kHistSize = 1 << kHistBits;
  using vec_t = AlignedVector<float, kVecSize>;

  struct Smem {
    using kHistVec = AlignedVector<uint32_t, kHistSize / kBlockSize>;
    alignas(128) uint32_t count_eq;
    uint32_t count_above;
    uint32_t bucket_size;
    alignas(128) uint32_t count_gt;
    uint32_t threshold_bin;
    uint32_t repair_hint;
    uint32_t warp_sum[kNumWarps];
    // The coarse histogram is dead once find_threshold() has published
    // threshold_bin, and the tie machinery only comes alive after that: the
    // collect pass fills tie.values, then handle_tie works over them with
    // tie.handle as scratch. Overlaying the two phases keeps the
    // kMaxNumTie-candidate buffer from growing the block's shared-memory
    // footprint. tie.handle and tie.values are live TOGETHER, so they sit
    // side by side inside the overlay, not in a union with each other.
    union {
      uint32_t histogram[kHistSize];
      kHistVec hist_vecs[kBlockSize];
      struct {
        TieHandleSmem handle;
        TieValue values[kMaxNumTie];
      } tie;
    };
  };

 protected:
  template <typename F>
  SGL_DEVICE static void for_each_input(const float* __restrict__ in, uint32_t seq_len, F&& fn) {
    const auto tx = threadIdx.x;
    const uint32_t num_full = seq_len / kVecSize;  // fully-in-bounds vectors

    vec_t next_vec;
    uint32_t vi = tx;
    if (vi < num_full) next_vec.load(in, vi);
    while (vi < num_full) {
      const auto cur = next_vec;
      const auto base = vi * kVecSize;
      vi += kBlockSize;
      if (vi < num_full) next_vec.load(in, vi);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        fn(cur[j], base + j);
      }
    }

    // Tail: at most one partial vector, `rem` in [0, kVecSize).
    static_assert(kVecSize <= kBlockSize);  // ensure tail correctness
    const uint32_t tail_start = num_full * kVecSize;
    if (tx < seq_len - tail_start) {
      const auto idx = tail_start + tx;
      fn(in[idx], idx);
    }
  }

  // Return true when the row has been marked for repair.
  template <bool kExactLowIdx = false>
  SGL_DEVICE static bool
  find_threshold(const uint32_t topk, const uint32_t seq_len, Smem* smem, int32_t* out = nullptr) {
    const auto tx = threadIdx.x;
    constexpr uint32_t kItems = kHistSize / kBlockSize;
    uint32_t orig[kItems];
    const auto hist_vec = smem->hist_vecs[tx];
    uint32_t tmp_local_sum = 0;

#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      orig[i] = hist_vec[i];
      tmp_local_sum += orig[i];
    }

    const auto lane_id = tx % kWarpSize;
    const auto warp_id = tx / kWarpSize;
    const auto warp_inc = warp_inclusive_sum(lane_id, tmp_local_sum);
    const auto warp_exc = warp_inc - tmp_local_sum;
    if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc;

    __syncthreads();

    const auto tmp = smem->warp_sum[lane_id];
    // Exactly one bin satisfies: above < K && above + count >= K
    uint32_t prefix_sum = warp::reduce_sum(lane_id < warp_id ? tmp : 0);
    prefix_sum += warp_exc;
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      prefix_sum += orig[i];
      const auto above = seq_len - prefix_sum;
      if (above < topk && above + orig[i] >= topk) {
        smem->threshold_bin = tx * kItems + i;
        smem->count_above = above;
        smem->bucket_size = orig[i];
        if constexpr (kExactLowIdx) {
          // The collect pass cannot fit this bucket. Carry the bin and
          // one-based rank through unused output slots, even in scan mode.
          smem->repair_hint = orig[i] > kMaxNumTie ? ((tx * kItems + i) << 12) | (topk - above) : 0;
        }
      }
    }
    __syncthreads();
    if constexpr (kExactLowIdx) {
      if (smem->repair_hint) {
        if (threadIdx.x == 0) {
          out[0] = -2;
          out[1] = smem->repair_hint;
        }
        return true;
      }
    }
    return false;
  }

  template <bool kExactLowIdx>
  SGL_DEVICE static void finish_candidates(const TopKProblem& problem, Smem* smem) {
    const auto topk = problem.topk;
    const auto above_count = smem->count_gt;
    const auto equal_count = smem->count_eq;
    if constexpr (kExactLowIdx) {
      if (equal_count > kMaxNumTie || above_count > topk || above_count + equal_count < topk) {
        // The ragged kernel queues this row for exact device-side repair.
        if (threadIdx.x == 0) {
          problem.out[0] = -2;
          problem.out[1] = 0;
        }
        return;
      }
      if (above_count == topk) return;
    }
    const auto remain_topk = above_count < topk ? topk - above_count : 0;
    const auto tie_count = min(equal_count, kMaxNumTie);
    handle_tie<kExactLowIdx>(smem->tie.values, problem, above_count, tie_count, remain_topk, &smem->tie.handle);
  }
};

// ---------------------------------------------------------------------------
// Register path: scores stay resident in registers across both passes (read
// once). Templated on kLocalVecs so the caller picks the smallest covering
// kernel -- a larger kLocalVecs raises kMaxSeqLen but its fixed-unrolled loop
// wastes work on shorter sequences.
// ---------------------------------------------------------------------------

template <uint32_t kLocalVecs_>
struct TopKRegister : TopKRadixBase<12> {
  static constexpr uint32_t kLocalVecs = kLocalVecs_;
  static constexpr uint32_t kMaxSeqLen = kBlockSize * kVecSize * kLocalVecs;
  using Smem = typename TopKRadixBase<12>::Smem;

  template <bool kUsePDL, bool kExactLowIdx, bool aggregate>
  SGL_DEVICE static void forward(const TopKProblem problem, void* _smem, uint32_t left_skip, uint32_t hot) {
    const auto tx = threadIdx.x;
    const auto smem = static_cast<Smem*>(_smem);

    // One LDS word per thread. Initialization shares the histogram barrier.
    problem.out[tx]=0;
    {
      Smem::kHistVec hist_vec;
      hist_vec.fill(0);
      smem->hist_vecs[tx] = hist_vec;
    }
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }

    __syncthreads();
    PDLWaitPrimary<kUsePDL>();

    // A vector `vi` is fully in bounds iff vi < num_full; only full vectors are
    // vector-loaded (16B aligned, never straddling seq_len). The <kVecSize tail is
    // a scalar remainder on the LAST lanes (which own the fewest full vectors, so
    // it overlaps the busy lanes' extra vector). The full path has no per-element
    // bounds check, keeping register pressure low enough to hold all vectors.
    const uint32_t num_full = problem.seq_len / kVecSize;
    const uint32_t tail_start = num_full * kVecSize;
    const uint32_t tail = problem.seq_len - tail_start;

    // Phase 1: load full vectors + build histogram
    uint32_t hits = 0;
    const auto count_bin = [&](uint32_t bin, uint32_t idx) {
      if constexpr (kExactLowIdx) {
        if (idx < left_skip) return;
      }
      if (aggregate && bin == hot) ++hits;
      else atomicAdd(&smem->histogram[bin], 1);
    };
    uint32_t saved[kLocalVecs][kVecSize];
    vec_t local_vecs[kLocalVecs];
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      if (vi >= num_full) break;
      local_vecs[i].load(problem.in, vi);
    }
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      if (vi >= num_full) break;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        saved[i][j]=extract_coarse_bin<kHistBits,true>(local_vecs[i][j]);
        count_bin(saved[i][j],vi*kVecSize+j);
      }
    }
    if (tx >= kBlockSize - tail) {
      const uint32_t idx = tail_start + tx - (kBlockSize - tail);
      count_bin(extract_coarse_bin<kHistBits,true>(problem.in[idx]),idx);
    }
    const auto total = warp::reduce_sum(hits);
    if (aggregate && tx % kWarpSize == 0) atomicAdd(&smem->histogram[hot], total);
    __syncthreads();

    // Phase 2: Find the threshold bin
    if (find_threshold<kExactLowIdx>(problem.topk, problem.seq_len - (kExactLowIdx ? left_skip : 0), smem, problem.out))
      return;

    // Phase 3: collect raw indices. Exact mode reuses the histogram bins so
    // rounding at a bin boundary and the signed zeroes agree across both passes.
    const auto topk = problem.topk;
    const auto threshold_bin = smem->threshold_bin;
    const auto v_hi = coarse_bin_lower_bound<kHistBits>(threshold_bin + 1);
    const auto v_lo = coarse_bin_lower_bound<kHistBits>(threshold_bin);
    const bool take_all = smem->count_above + smem->bucket_size == topk;
    if (tx==0) smem->count_gt = smem->count_above;
    const auto collect = [&](float val, uint32_t idx, uint32_t bin) {
      if constexpr (kExactLowIdx) {
        if (idx < left_skip) return 0u;
      }
      if (bin >= threshold_bin + uint32_t(!take_all)) {
        return 1u;
      } else if (bin == threshold_bin) {
        const auto count_eq = atomicAdd(&smem->count_eq, 1);
        if (count_eq < kMaxNumTie) [[likely]]
          smem->tie.values[count_eq] = {val, idx};
      }
      return 0u;
    };
    // Every aligned vector lives entirely in one 8- or 16-bit output word.
    constexpr unsigned shift=kLocalVecs==2 ? 3 : 4;
    const auto merge=[&](uint32_t base, uint32_t bits) {
      if (bits) atomicOr(reinterpret_cast<uint32_t*>(problem.out)+(base>>shift),
                         bits << (base & ((1u<<shift)-1)));
    };
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      const auto base = vi * kVecSize;
      if (vi >= num_full) break;
      uint32_t bits=0;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        bits |= collect(local_vecs[i][j], base + j,saved[i][j])<<j;
      merge(base,bits);
    }
    if (tx >= kBlockSize - tail) {
      const uint32_t idx = tail_start + tx - (kBlockSize - tail);
      merge(idx,collect(problem.in[idx],idx,extract_coarse_bin<kHistBits,true>(problem.in[idx])));
    }

    if (take_all) return;
    // Phase 4: Handle ties.
    __syncthreads();
    finish_candidates<kExactLowIdx>(problem, smem);
  }
};

// ---------------------------------------------------------------------------
// Streaming path: seq_len > 8192 -- two vectorized passes over global memory
// ---------------------------------------------------------------------------

struct TopKStreaming : TopKRegister<2> {
 public:
  static constexpr uint32_t kMaxSeqLen = std::numeric_limits<uint32_t>::max();

  template <bool kUsePDL, bool kExactLowIdx = false>
  SGL_DEVICE static void forward(const TopKProblem problem, void* _smem, uint32_t left_skip = 0) {
    const auto tx = threadIdx.x;
    const auto smem = static_cast<Smem*>(_smem);

    {
      Smem::kHistVec hist_vec;
      hist_vec.fill(0);
      smem->hist_vecs[tx] = hist_vec;
    }
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }
    __syncthreads();
    PDLWaitPrimary<kUsePDL>();

    // Phase 1: Load and build histogram
    // Find an exact constant run around the sample. The first K equal
    // scores dominate all later copies, even at a cutoff tie.
    const auto candidate = extract_coarse_bin<kHistBits,true>(problem.in[left_skip]);
    const auto stash = [&](uint32_t bin, uint32_t idx) {
      const auto pos = atomicAdd(&smem->histogram[bin], 1u);
      if (bin == candidate && pos < problem.topk) problem.emit(pos, idx);
    };
    // All waves see the same 64 probes. Reuse a sampled score and its
    // actual position as the anchor. Only bitwise equality certifies a run.
    const auto pitch = (problem.seq_len - left_skip) / 8;
    const uint32_t idx = left_skip + (2*((tx % 32)/8)+1)*pitch + tx%8;
    const auto value = problem.in[idx];
    const auto key = extract_coarse_bin<kHistBits,true>(value);
    const auto primary = __shfl(key,8,64);
    const uint64_t votes = __ballot(primary == key);
    const auto second_lane = __ffsll(static_cast<unsigned long long>(~votes) | (1ull<<63))-1;
    const auto secondary = __shfl(key,second_lane,64);
    const auto n1 = __popcll(votes);
    const auto n2 = __popcll(__ballot(key == secondary && secondary != primary));
    const auto anchor = n1 >= n2 ? 8 : second_lane;
    const auto other = n1 >= n2 ? secondary : primary;
    const auto hot = n1 >= n2 ? primary : secondary;
    const bool track = max(n1,n2) >= 16;
    const auto mid = __shfl(idx,anchor,64);
    const auto sample = __shfl(value,anchor,64);
    uint32_t lo = left_skip, hi = problem.seq_len;
    uint32_t hits = 0;
    const bool sparse_winners = candidate > hot && __float_as_uint(problem.in[left_skip]) == __float_as_uint(problem.in[problem.seq_len-1]);
    const bool equal = min(n1,n2) < 8 && __float_as_uint(sample) == __float_as_uint(problem.in[mid+1]);
    const auto upper_bin = max(hot,other);
    const auto target = __shfl(value,primary == upper_bin ? 8 : second_lane,64);
    bool exclude=false;
    uint32_t first_upper=problem.seq_len, end_upper=left_skip;
    // Reuse the temporary index array only when no first-bin stash
    // can be live. Entries 0 and 1 are reserved for the repair marker.
    constexpr uint32_t edge_size=2046;
    const auto sign_mask=hot<0x800 ? ~0u : 0x80000000u;
    const auto upper=repair_boundary(hot+1)-1u;
    const bool regular=(hot>0x040 && hot<0x7c0)||(hot>0x840 && hot<0xfbf);
    bool refine=false;
    if (regular && track && min(n1,n2)<8 && candidate==hot && problem.seq_len>=32768 &&
        (!equal || __float_as_uint(problem.in[left_skip])!=__float_as_uint(sample))) {
      vec_t probe;
      probe.load(problem.in,problem.seq_len/8+tx%64);
      uint32_t near=0,repeats=0;
#pragma unroll
      for (uint32_t j=0;j<4;++j) {
        const auto test=__float_as_uint(probe[j]);
        const auto delta=upper-(test^sign_mask);
        near+=__popcll(__ballot(delta<edge_size));
        const auto ref=__shfl(delta,1,64);
        repeats+=__popcll(__ballot(delta<edge_size && delta==ref));
      }
      refine=repeats<80 && uint64_t(near)*problem.seq_len>=128u*problem.topk;
    }
    if (refine) {
      uint32_t higher=0;
      const auto low=repair_boundary(hot);
      problem.out[tx]=problem.out[tx+kBlockSize]=0;
      __syncthreads();
      for_each_input(problem.in,problem.seq_len,[&](float val,uint32_t idx) {
        if (idx<left_skip) return;
        const uint32_t delta=upper-(__float_as_uint(val)^sign_mask);
        if (delta<=upper-low) {
          ++hits;
          if (delta<edge_size) atomicAdd(problem.out+2+delta,1);
        } else {
          const auto bin=extract_coarse_bin<kHistBits,true>(val);
          higher+=bin>hot;
          atomicAdd(&smem->histogram[bin],1u);
        }
      });
      const auto total=warp::reduce_sum(hits);
      if (tx%kWarpSize==0 && total) atomicAdd(&smem->histogram[hot],total);
      if (higher) atomicAdd(&smem->count_gt,higher);
    } else if (min(n1,n2) >= 8) {
      uint32_t hits2 = 0;
      const auto lower_bin = min(hot,other);
      const auto lower = __shfl(value,primary==lower_bin ? 8 : second_lane,64);
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (idx < left_skip) return;
        if (__float_as_uint(val)==__float_as_uint(target)) ++hits;
        else {
          first_upper=min(first_upper,idx);
          end_upper=max(end_upper,idx+1);
          if (__float_as_uint(val)==__float_as_uint(lower)) ++hits2;
          else {
            const auto bin=extract_coarse_bin<kHistBits,true>(val);
            if (bin==upper_bin) ++hits;
            else if (bin==lower_bin) ++hits2;
            else atomicAdd(&smem->histogram[bin],1u);
          }
        }
      });
      if (hits) atomicAdd(&smem->histogram[upper_bin],hits);
      if (hits2) atomicAdd(&smem->histogram[lower_bin],hits2);
    } else if (track && !equal && ((hot > 0x040 && hot < 0x7c0) || (hot > 0x840 && hot < 0xfbf))) {
      const uint32_t open = hot < 0x800;
      const auto lower = __uint_as_float(__float_as_uint(coarse_bin_lower_bound<kHistBits>(hot)) - open);
      const auto upper = __uint_as_float(__float_as_uint(coarse_bin_lower_bound<kHistBits>(hot+1)) - open);
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (idx < left_skip) return;
        if (val >= lower && val < upper) ++hits;
        else stash(extract_coarse_bin<kHistBits, true>(val),idx);
      });
      if (hits) atomicAdd(&smem->histogram[hot],hits);
    } else if (track && !equal) {
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (idx < left_skip) return;
        const auto bin = extract_coarse_bin<kHistBits, true>(val);
        if (bin == hot) ++hits;
        else stash(bin,idx);
      });
      if (hits) atomicAdd(&smem->histogram[hot], hits);
    } else if (track && sparse_winners) {
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (idx < left_skip) return;
        if (__float_as_uint(val) != __float_as_uint(sample)) {
          const auto bin = __float_as_uint(val) == __float_as_uint(problem.in[left_skip])
                         ? candidate : extract_coarse_bin<kHistBits, kExactLowIdx>(val);
          if (bin == hot) ++hits;
          else stash(bin,idx);
        } else ++hits;
      });
      if (hits) atomicAdd(&smem->histogram[hot], hits);
    } else if (track) {
      uint32_t higher=0;
      const auto visit = [&](float val, uint32_t idx) {
        if (idx < left_skip) return;
        if (__float_as_uint(val) != __float_as_uint(sample)) {
          // K immediately preceding items dominate the deleted run
          // if every lower or unordered mismatch is at least K positions back.
          if (idx<mid) lo=max(lo,idx+1+(val>=sample ? 0u : problem.topk));
          else hi = min(hi, idx);
          const auto bin = __float_as_uint(val) == __float_as_uint(problem.in[left_skip])
                         ? candidate : extract_coarse_bin<kHistBits, kExactLowIdx>(val);
          // A different value in the same coarse bin can outrank the
          // sample. A hole in the initial K also prevents a direct write.
          exclude |= bin==hot || idx-left_skip<problem.topk;
          if (bin == hot) ++hits;
          else { higher+=bin>hot; stash(bin,idx); }
        } else ++hits;
      };
      const uint32_t full=problem.seq_len/kVecSize;
      const uint32_t tail=full*kVecSize;
      if (problem.seq_len-left_skip>=262144) {
        vec_t next,ahead;
        if (tx<full) next.load(problem.in,tx);
        if (tx+kBlockSize<full) ahead.load(problem.in,tx+kBlockSize);
        for (uint32_t vi=tx;vi<full;vi+=kBlockSize) {
          const auto cur=next;
          if (vi+kBlockSize<full) next=ahead;
          if (vi+2*kBlockSize<full) ahead.load(problem.in,vi+2*kBlockSize);
          const uint64_t pair=uint64_t(__float_as_uint(sample))*0x100000001ull;
          uint64_t halves[2];
          __builtin_memcpy(halves,&cur,sizeof(halves));
          const bool same=vi*kVecSize>=left_skip && halves[0]==pair && halves[1]==pair;
          if (same) hits+=kVecSize;
          else {
#pragma unroll
            for (uint32_t j=0;j<kVecSize;++j) visit(cur[j],vi*kVecSize+j);
          }
        }
      } else {
        constexpr uint32_t group=3;
        uint32_t vi=tx;
        const uint64_t pair=uint64_t(__float_as_uint(sample))*0x100000001ull;
        vec_t buf[group];
        if (vi+(group-1)*kBlockSize<full) {
#pragma unroll
          for (unsigned s=0;s<group;++s) buf[s].load(problem.in,vi+s*kBlockSize);
        }
        for (;vi+(group-1)*kBlockSize<full;vi+=group*kBlockSize) {
          vec_t cur[group];
#pragma unroll
          for (unsigned s=0;s<group;++s) cur[s]=buf[s];
          if (vi+(2*group-1)*kBlockSize<full) {
#pragma unroll
            for (unsigned s=0;s<group;++s) buf[s].load(problem.in,vi+(group+s)*kBlockSize);
          }
          bool same=vi*kVecSize>=left_skip;
#pragma unroll
          for (unsigned s=0;s<group;++s) {
            uint64_t halves[2];
            __builtin_memcpy(halves,&cur[s],sizeof(halves));
            same &= halves[0]==pair && halves[1]==pair;
          }
          if (same) hits+=group*kVecSize;
          else {
#pragma unroll
            for (unsigned s=0;s<group;++s) {
#pragma unroll
              for (unsigned j=0;j<kVecSize;++j) visit(cur[s][j],(vi+s*kBlockSize)*kVecSize+j);
            }
          }
        }
        for (;vi<full;vi+=kBlockSize) {
          vec_t cur;
          cur.load(problem.in,vi);
#pragma unroll
          for (unsigned j=0;j<kVecSize;++j) visit(cur[j],vi*kVecSize+j);
        }
      }
      if (tx<problem.seq_len-tail) visit(problem.in[tail+tx],tail+tx);
      const auto total=warp::reduce_sum(hits);
      if (tx%kWarpSize==0 && total) atomicAdd(&smem->histogram[hot],total);
      if (higher) atomicAdd(&smem->count_gt,higher);
    } else {
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if (idx >= left_skip)
          atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits, true>(val)], 1);
      });
    }
    __syncthreads();
    // The two single-hot paths have exact counts above the hot bin.
    const bool direct=(refine || (track && equal && !sparse_winners)) &&
                      smem->histogram[hot]>kMaxNumTie && smem->count_gt<problem.topk;
    if (direct && tx==0) {
      if (!refine) {
        smem->threshold_bin=hot;
        smem->count_above=smem->count_gt;
      }
      problem.out[0]=-2;
      problem.out[1]=(hot<<12)|(problem.topk-smem->count_gt);
    }
    if (direct || find_threshold<kExactLowIdx>(problem.topk, problem.seq_len - left_skip, smem, problem.out)) {
      if (refine) {
        // The first two edge counters are still needed. Delay metadata
        // publication until after block_rank's barriers.
        if (direct || smem->threshold_bin==hot) {
          const auto i=tx*2;
          const uint32_t first=i<edge_size ? problem.out[2+i] : 0;
          const uint32_t next=i+1<edge_size ? problem.out[3+i] : 0;
          const auto rank=block_rank(first+next,smem->warp_sum);
          const uint32_t q=problem.topk-(direct ? smem->count_gt : smem->count_above);
          if (rank.total>=q) {
            if (rank.before<q && rank.before+first+next>=q) {
              const bool second=rank.before+first<q;
              problem.out[1]=static_cast<int32_t>(0x80000000u|(hot<<12)|(q-rank.before-(second?first:0)));
              problem.out[2]=static_cast<int32_t>(upper-i-uint32_t(second));
              problem.out[3]=0;
            }
            return;
          }
        }
        if (tx==0) problem.out[2]=problem.out[3]=0;
        return;
      }
      // find_threshold already proved that the marked bucket exceeds K.
      // Check every item before emitting an arithmetic progression in repair.
      if (min(n1,n2)>=8 && smem->threshold_bin==upper_bin && smem->count_above==0) {
        const uint32_t population=smem->bucket_size;
        auto* limits=smem->histogram;
        if (tx==0) { limits[0]=problem.seq_len; limits[1]=left_skip; }
        __syncthreads();
#pragma unroll
        for (int d=32;d;d>>=1) {
          first_upper=min(first_upper,__shfl_xor(first_upper,d,64));
          end_upper=max(end_upper,__shfl_xor(end_upper,d,64));
        }
        if (tx%64==0) {
          atomicMin(limits,first_upper);
          atomicMax(limits+1,end_upper);
        }
        __syncthreads();
        if (tx==0) {
          const bool prefix=limits[0]-left_skip==population;
          const bool suffix=problem.seq_len-limits[1]==population;
          const bool proven=prefix || suffix;
          const auto begin=prefix ? 0u : limits[1]-left_skip;
          problem.out[2]=proven ? begin : 0;
          problem.out[3]=proven ? problem.seq_len-left_skip : 0;
        }
        return;
      }
      if (!track || !equal || sparse_winners) {
        if (tx == 0) problem.out[2] = problem.out[3] = 0;
        return;
      }
      // The coarse histogram is dead. Publish bounds via unused result slots.
      auto* bounds = smem->warp_sum;
      if (tx == 0) { bounds[0] = left_skip; bounds[1] = problem.seq_len; bounds[2]=0; }
      __syncthreads();
#pragma unroll
      for (int m = 32; m; m >>= 1) {
        lo = max(lo, __shfl_xor(lo, m, 64));
        hi = min(hi, __shfl_xor(hi, m, 64));
      }
      const auto excluded=__ballot(exclude);
      if (tx % 64 == 0) {
        if (excluded) atomicOr(bounds+2,1u);
        atomicMax(bounds, lo);
        atomicMin(bounds + 1, hi);
      }
      __syncthreads();
      if (tx == 0) {
        if (!bounds[2] && smem->threshold_bin==hot && smem->count_above==0) {
          problem.out[2]=0;
          problem.out[3]=problem.seq_len-left_skip;
          return;
        }
        uint32_t first=(max(bounds[0],left_skip+problem.topk)+3u)&~3u;
        const uint32_t last=bounds[1]&~3u;
        if (last>first && problem.seq_len-left_skip-(last-first)<2*problem.topk)
          first=(bounds[0]+problem.topk+3u)&~3u;
        problem.out[2] = first - left_skip;
        const auto removed=last>first ? last-first : 0u;
        problem.out[3]=removed>=2048u ? removed : 0u;
      }
      return;
    }

    if (tx==0) smem->count_gt=0;
    const bool complete = min(n1,n2) < 8 && track && candidate != hot && candidate == smem->threshold_bin &&
                          smem->count_above == 0 && smem->histogram[candidate] == problem.topk;
    __syncthreads();
    if (complete) return;
    // Phase 3: Collect candidates. The native path uses fp32 boundaries for
    // the second read; exact mode reuses the same bins as the histogram.
    const auto threshold_bin = smem->threshold_bin;
    const float v_hi = coarse_bin_lower_bound<kHistBits>(threshold_bin + 1);
    const float v_lo = coarse_bin_lower_bound<kHistBits>(threshold_bin);
    const auto topk = problem.topk;
    // Normal finite thresholds have representable FP32 midpoints.
    // Negative midpoint ties round down in ordered-key space.
    const bool normal = (threshold_bin > 0x040 && threshold_bin < 0x7c0) ||
                        (threshold_bin > 0x840 && threshold_bin < 0xfbf);
    if (normal) {
      const uint32_t open = threshold_bin < 0x800;
      const auto lo = __uint_as_float(__float_as_uint(v_lo) - open);
      const auto hi = __uint_as_float(__float_as_uint(v_hi) - open);
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if constexpr (kExactLowIdx) {
          if (idx < left_skip) return;
        }
        if (val >= hi) {
          const auto pos = atomicAdd(&smem->count_gt, 1);
          if (pos < topk) [[likely]] {
            problem.emit(pos, idx);
          }
        } else if (val >= lo) {
          const auto count_eq = atomicAdd(&smem->count_eq, 1);
          if (count_eq < kMaxNumTie) [[likely]] {
            smem->tie.values[count_eq] = {val, idx};
          }
        }
      });
    } else {
      for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
        if constexpr (kExactLowIdx) {
          if (idx < left_skip) return;
        }
        const auto bin = kExactLowIdx ? extract_coarse_bin<kHistBits, true>(val) : 0;
        if (kExactLowIdx ? bin > threshold_bin : val >= v_hi) {
          const auto pos = atomicAdd(&smem->count_gt, 1);
          if (pos < topk) [[likely]] {
            problem.emit(pos, idx);
          }
        } else if (kExactLowIdx ? bin == threshold_bin : val >= v_lo) {
          const auto count_eq = atomicAdd(&smem->count_eq, 1);
          if (count_eq < kMaxNumTie) [[likely]] {
            smem->tie.values[count_eq] = {val, idx};
          }
        }
      });
    }

    // Phase 4: Handle ties. Drive the output layout from the *collect* counts so it
    // is self-consistent with the fp32 classification above (rather than the fp16
    // histogram counts), even if rounding moves a boundary element between the
    // "above" and "tie" sets. above_count is < topk by the threshold-bin invariant,
    // so the count_gt guard above effectively never triggers.
    __syncthreads();
    finish_candidates<kExactLowIdx>(problem, smem);
  }
};

}}
namespace sglang {

namespace impl = device::topk;
using impl::TopKProblem;

enum class TopKMode {
  INDICES,     ///< raw selected indices into `out`; `page_table` unused
  PAGE_TABLE,  ///< page-table-transformed indices into `out`
};

using Register2 = impl::TopKRegister<2>;  // <= 8192, register-resident, 1 read
using Register4 = impl::TopKRegister<4>;  // <= 16384, register-resident, 1 read
using Streaming = impl::TopKStreaming;
#ifndef USE_ROCM
using Cluster = impl::TopKCluster<8>;
#endif

constexpr uint32_t kBlockSize = impl::TopKConfig::kBlockSize;
constexpr uint32_t kOccupancy = impl::TopKConfig::kOccupancy;
constexpr uint32_t kMaxTopK = impl::TopKConfig::kMaxTopK;
#ifndef USE_ROCM
constexpr uint32_t kClusterSize = Cluster::kClusterSize;
#endif
constexpr uint32_t kReg2MaxSeqLen = Register2::kMaxSeqLen;  // 8192
constexpr uint32_t kReg4MaxSeqLen = Register4::kMaxSeqLen;  // 16384

#define TOPK_KERNEL __global__ __attribute__((amdgpu_num_sgpr(80))) __launch_bounds__(kBlockSize, kOccupancy)
#ifndef USE_ROCM
#define CLUSTER_TOPK_KERNEL TOPK_KERNEL __cluster_dims__(1, kClusterSize, 1)
#endif

constexpr uint32_t kClusterFloor = 65536;
#ifndef USE_ROCM
constexpr uint32_t kClusterMaxBatch = 512;
constexpr uint32_t kNumPersistentClusters = 15 * kOccupancy;
#endif

struct TopKRaggedParams {
  float* __restrict__ scores;  // NOTE: may write
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ row_starts;
  const int32_t* __restrict__ out_offsets;
  int32_t* __restrict__ topk_indices;
  int64_t score_stride;
  uint32_t topk;
  uint32_t score_width;
  int32_t* overflow;  // count followed by row ids
  uint32_t capacity;
};
template <typename F>
SGL_DEVICE void for_each_item(uint32_t topk, const F& f) {
  constexpr uint32_t kNumElems = kMaxTopK / kBlockSize;
#pragma unroll
  for (uint32_t i = 0; i < kNumElems; ++i) {
    if (const auto tx = i * kBlockSize + threadIdx.x; tx < topk) {
      __builtin_assume(tx < kMaxTopK);
      f(tx, i);
    }
  }
}

/**
 * \brief Ragged (prefill) top-k: select inside a per-row window, emit indices
 * rebased onto the flattened KV.
 *
 * Row `b` selects the top-k of `scores[b][ks : ks + seq_lens[b]]` (`ks =
 * row_starts[b]`) and writes `selected_position + out_offsets[b]`, `-1` padded.
 * No page table and no plan: the DeepGEMM contiguous-KV indexer emits columns
 * that are already absolute positions in the batch's flattened KV, so an add is
 * the whole transform. One block per row -- prefill has thousands of rows, so
 * the cluster path (which exists to split ONE row across blocks) is never worth
 * it here.
 *
 * The window start is an arbitrary token offset, so the 16-byte vectorized load
 * needs the row pointer rounded down to a 4-float boundary. The <= 3 elements
 * that pulls in are columns of a preceding request and must be excluded.
 * HCU exact mode filters them in both passes. The native path masks them in
 * place first. That write races with nothing and needs no barrier of its own:
 *   - one block owns the row, and a column of row `b` is read by no other row;
 *   - the score buffer is dead once the top-k has run;
 *   - every forward() below opens with its smem init and a `__syncthreads()`
 *     before it reads any score. That barrier both publishes the mask to
 *     whichever thread loads the head vector and keeps the compiler from
 *     hoisting those loads above the store -- store and loads reach the same row
 *     through two `__restrict__` pointers, which otherwise licenses exactly that
 *     reordering.
 * It must however land after the PDL wait, or the indexer overwrites it.
 */
template <bool kPDL, bool kExactLowIdx>
__global__ __attribute__((amdgpu_num_sgpr(84))) __launch_bounds__(kBlockSize, kOccupancy) void topk_ragged_kernel(const __grid_constant__ TopKRaggedParams params) {
  device::enable_smem_spilling();
  constexpr uint32_t kVecSize = impl::TopKStreaming::kVecSize;
  const auto bx = blockIdx.x;
  // issue all metadata prefetch ahead of time
  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto offset = params.out_offsets[bx];
  const auto row_start = params.row_starts == nullptr ? 0u : params.row_starts[bx];
  const auto topk = params.topk;
  const auto out = params.topk_indices + bx * static_cast<int64_t>(topk);

  if constexpr (kExactLowIdx) {
    static_assert(!kPDL);
    // Negative starts and lengths wrap above the host-validated int32 width.
    constexpr auto kMaxIndex = std::numeric_limits<int32_t>::max();
    if (row_start > params.score_width || seq_len > params.score_width - row_start || offset < 0 ||
        (seq_len != 0 && seq_len - 1 > static_cast<uint32_t>(kMaxIndex - offset))) {
      if (threadIdx.x == 0) {
        __builtin_trap();
      }
      return;
    }
  }

  if (seq_len <= topk) {
    device::PDLWaitPrimary<kPDL>();
    for_each_item(topk, [&](uint32_t tx, uint32_t) {
      out[tx] = tx < seq_len ? static_cast<int32_t>(tx) + offset : -1;  // note: need offset
    });
    return;
  }

  const auto rem = row_start % kVecSize;
  const auto score = params.scores + bx * params.score_stride;
  if (!kExactLowIdx && rem != 0) {
    // The mask has to land after the indexer has retired
    // Otherwise it may be accidentally overwritten by DG upstream
    device::PDLWaitPrimary<kPDL>();
    static_assert(kVecSize <= kBlockSize, "not enough threads ");
    if (const auto tx = threadIdx.x; tx < rem) {
      score[row_start - rem + tx] = -std::numeric_limits<float>::max();
    }
  }

  __shared__ int32_t selected[kExactLowIdx ? kMaxTopK : 1];
  const auto problem = TopKProblem{
      .in = score + (row_start - rem),
      .out = kExactLowIdx ? selected : out,
      .page_table = nullptr,  // unused
      .topk = topk,
      .seq_len = seq_len + rem,
      .page_bits = 1,  // unused
      .bias = offset - static_cast<int32_t>(rem),
  };
  __shared__ impl::MaxSmem<Register2::Smem, Register4::Smem, Streaming::Smem> smem;
  if (problem.seq_len <= Register4::kMaxSeqLen) {
    const auto center = rem + seq_len/2;
    const auto probe = impl::extract_coarse_bin<12,true>(problem.in[center-32+(threadIdx.x%64)]);
    const auto common = __shfl(probe,32,64);
    const bool aggregate = __popcll(__ballot(common == probe)) >= 16;
    if (problem.seq_len <= Register2::kMaxSeqLen) {
      if (aggregate) Register2::forward<kPDL,kExactLowIdx,true>(problem,&smem,rem,common);
      else Register2::forward<kPDL,kExactLowIdx,false>(problem,&smem,rem,common);
    } else {
      if (aggregate) Register4::forward<kPDL,kExactLowIdx,true>(problem,&smem,rem,common);
      else Register4::forward<kPDL,kExactLowIdx,false>(problem,&smem,rem,common);
    }
  } else {
    Streaming::forward<kPDL, kExactLowIdx>(problem, &smem, rem);
  }
#ifdef USE_ROCM
  if constexpr (kExactLowIdx) {
    __syncthreads();
    if (selected[0] == -2) {
      if (threadIdx.x == 0) {
        out[0] = -2;
        out[1] = selected[1];
        const bool packed = problem.seq_len > Register4::kMaxSeqLen && selected[1] != 0;
        out[2] = packed ? selected[2] : 0;
        out[3] = packed ? selected[3] : 0;
        const auto slot = atomicAdd(params.overflow, 1);
        if (slot < params.capacity) params.overflow[1 + slot] = bx;
      }
      return;
    }
    if (problem.seq_len <= Register4::kMaxSeqLen) {
      const uint32_t width = problem.seq_len <= Register2::kMaxSeqLen ? 8 : 16;
      auto word = static_cast<uint32_t>(selected[threadIdx.x]);
      const auto rank = impl::block_rank(__popc(word), reinterpret_cast<uint32_t*>(smem.storage));
      auto pos = rank.before;
      while (word) {
        out[pos++] = problem.bias + static_cast<int32_t>(width*threadIdx.x + __ffs(word)-1);
        word &= word-1;
      }
    }
    else if (seq_len > 65536) impl::emit_wide(selected, out, seq_len, offset, reinterpret_cast<uint32_t*>(smem.storage));
    else impl::emit_sorted(selected, out, seq_len, offset, reinterpret_cast<uint32_t*>(smem.storage));
  }
#endif
  // PDL trigger secondary at the end the block typically has no use, so ignore it
}

#ifdef USE_ROCM
TOPK_KERNEL void topk_repair_kernel(const __grid_constant__ TopKRaggedParams params, uint32_t rows) {
  const uint32_t count = params.overflow[0];
  // Each row can enqueue once. If the queue filled, scan the row markers
  // instead of the truncated list. Only marked rows reread their scores.
  const bool scan = count > params.capacity;
  __shared__ impl::RepairSmem smem;
  __shared__ bool marked;
  static_assert(sizeof(smem) + sizeof(marked) <= 27392);
  for (uint32_t i = blockIdx.x; i < (scan ? rows : count); i += gridDim.x) {
    const int32_t row = scan ? static_cast<int32_t>(i) : params.overflow[1 + i];
    if (row < 0 || static_cast<uint32_t>(row) >= rows) continue;
    auto* out = params.topk_indices + static_cast<int64_t>(row) * kMaxTopK;
    // The compact queue contains only marked rows.
    if (scan) {
      if (threadIdx.x == 0) marked = out[0] == -2;
      __syncthreads();
      const bool repair = marked;
      __syncthreads();
      if (!repair) continue;
    }
    const auto start = params.row_starts ? params.row_starts[row] : 0;
    impl::repair_exact(
        params.scores + row * params.score_stride + start, out, params.seq_lens[row], params.out_offsets[row], smem);
  }
}
#endif

}
using namespace sglang;
#define HIP(x) do {auto rc=(x); if(rc!=hipSuccess){fprintf(stderr,"%d %s %s\n",__LINE__,#x,hipGetErrorString(rc));exit(2);}}while(0)

extern "C" unsigned launch(TopKRaggedParams p, unsigned rows, unsigned cu, int phase) {
  p.capacity = std::min(rows,cu);
  unsigned blocks = rows;
  if (phase < 0) {
    for (auto f : {(const void*)topk_ragged_kernel<false,true>, (const void*)topk_repair_kernel}) {
      hipFuncAttributes attr{};
      HIP(hipFuncGetAttributes(&attr,f));
      int active=0;
      HIP(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,f,1024,0));
      printf(" resource %d %zu %zu %d",attr.numRegs,attr.sharedSizeBytes,attr.localSizeBytes,active);
    }
    printf(" capacity %u blocks %u\n",p.capacity,blocks);
    return p.capacity;
  }
  if (phase==3) return p.capacity;
  if (phase==4) return 0;
  if (!phase) HIP(hipMemsetAsync(p.overflow,0,4));
  if (phase!=2) topk_ragged_kernel<false,true><<<rows,1024>>>(p);
  if (phase!=1) topk_repair_kernel<<<blocks,1024>>>(p, rows);
  return p.capacity;
}
template<class T> T* upload(std::vector<T>& a) {
  T* p;
  HIP(hipMalloc(&p, a.size()*sizeof(T)));
  HIP(hipMemcpy(p,a.data(),a.size()*sizeof(T),hipMemcpyHostToDevice));
  return p;
}

// C replicates test_hcu_topk_concentrated_overflow. H matches both endpoints.
// F spreads exactly K winners. Z forces full-key repair. B mixes boundary rows.
int main(int argc,char** argv) {
  char mode=argc>1?argv[1][0]:'C';
  std::vector<int> sizes={0,1,2047,2048,2049,8188,8192,8193,16384,16385,
      32767,32768,32769,65535,65536,65537,131071,131072,131073,262144};
  int rows=mode=='B'?48:mode=='L'?144:856;
  int width=mode=='B'?262144:mode=='L'?819200:mode=='S'?32768:mode=='M'?65536:strchr("RA",mode)?8188:strchr("TO",mode)?16380:131072, stride=width+4;
  hipDeviceProp_t prop{};
  HIP(hipGetDeviceProperties(&prop,0));
  printf("device %s %s CU %d wave %d mode %c rows %d stride %d\n",prop.name,prop.gcnArchName,
         prop.multiProcessorCount,prop.warpSize,mode,rows,stride);
  std::vector<float> scores(size_t(rows)*stride,-1.f);
  std::vector<int> len(rows),start(rows),off(rows),q(rows+1,-3),expected(rows*2048,-1),out(expected.size()+32,-1234);
  for(int r=0;r<rows;r++){
    int n=len[r]=mode=='B'?sizes[r%sizes.size()]:width-r;
    start[r]=mode=='C'?3:r%4;
    off[r]=r*7;
    auto x=scores.data()+size_t(r)*stride+start[r];
    std::fill(x-start[r],x,INFINITY);
    std::fill(x+n,x+stride-start[r],INFINITY);
    int k=std::min(n,2048);
    auto dst=expected.begin()+r*2048;
    if(mode=='B'){
      for(int i=0;i<n;i++){
        unsigned u=unsigned(i)*2654435761u+unsigned(r);
        if(r<20) x[i]= -INFINITY;
        else switch(r%7) {
          case 0:x[i]=NAN;break;
          case 1:x[i]=i%2?-0.f:0.f;break;
          case 2:x[i]=i%3?-INFINITY:NAN;break;
          case 3:x[i]=1+(u%3073)*0x1p-23f;break;
          case 4:x[i]=float(u%65537)/65536;break;
          case 5:x[i]=i%2?0x1p-20f:-0x1p-20f;break;
          default:x[i]=-1.f+(u%3073)*0x1p-24f;
        }
      }
      if(r<20 && k>1) for(int i=0;i<k;i++) x[int64_t(i)*(n-1)/(k-1)]=INFINITY;
      std::vector<int> v(n);
      std::iota(v.begin(),v.end(),0);
      std::stable_sort(v.begin(),v.end(),[&](int a,int b){
        return !std::isnan(x[a]) && (std::isnan(x[b]) || x[a]>x[b]);
      });
      std::sort(v.begin(),v.begin()+k);
      std::copy_n(v.begin(),k,dst);
    } else if(strchr("QVINW",mode)) {
      if (mode=='Q' || mode=='W') {
        if (mode=='Q') {
          std::fill_n(x,2045,1.f);
          for(int j=1;j<=3;j++) x[j*(n/4)]=1.f;
        } else {
          std::fill_n(x,2046,1.f);
          x[n/2]=x[n/2+1]=1.f;
        }
      } else if(mode=='I') {
        std::fill(x+n/2, x+n, 1.f);
      } else {
        for(int i=0;i<n;i++) {
          uint32_t u=uint32_t(i)*77471u+uint32_t(r)*997u;
          if (mode=='V') x[i]=float(int(u&131071u)-65536);
          else {
            u ^= u>>16; u*=0x7feb352du; u^=u>>15; u*=0x846ca68bu; u^=u>>16;
            x[i]=float(int(u >> 8)-8388608)*0x1p-23f;
          }
        }
        if(mode=='V') for(int j=1;j<=3;j++) x[j*(n/4)]=-INFINITY;
      }
      std::vector<int> v(n);
      std::iota(v.begin(),v.end(),0);
      std::partial_sort(v.begin(),v.begin()+k,v.end(),[&](int a,int b){
        return x[a]>x[b] || (x[a]==x[b] && a<b);
      });
      std::sort(v.begin(),v.begin()+k);
      std::copy_n(v.begin(),k,dst);
    } else if(mode=='X' || mode=='Y' || mode=='K') {
      // A misleading adjacent sample. X: many better values, Y: no overflow.
      for(int i=0;i<n;i++) {
        x[i]=mode=='X' ? 1.f : float(int((uint32_t(i)*77471u+uint32_t(r)*997u)&131071u)-65536);
      }
      x[n/2]=x[n/2+1]=-70000.f;
      if(mode=='K'){
        for(int j=1;j<=3;j++) x[j*(n/4)]=x[j*(n/4)+1]=-70000.f;
      }
      std::vector<int> v(n);
      std::iota(v.begin(),v.end(),0);
      std::partial_sort(v.begin(),v.begin()+k,v.end(),[&](int a,int b){
        return x[a]>x[b] || (x[a]==x[b] && a<b);
      });
      std::sort(v.begin(),v.begin()+k);
      std::copy_n(v.begin(),k,dst);
    } else if(mode=='D' || mode=='J'){
      // D has no exact constant run. J interleaves spikes through the row.
      for(int i=0;i<n;i++) {
        const unsigned u=uint32_t(i)*2654435761u+uint32_t(r)*37u;
        if(mode=='D'||i%16==0) x[i]=-1.f+float(u%3073)*0x1p-24f;
      }
      x[n-1]=INFINITY;
      std::vector<int> v(n);
      std::iota(v.begin(),v.end(),0);
      std::partial_sort(v.begin(),v.begin()+k,v.end(),[&](int a,int b){
        return x[a]>x[b] || (x[a]==x[b] && a<b);
      });
      std::sort(v.begin(),v.begin()+k);
      std::copy_n(v.begin(),k,dst);
    } else if(strchr("UAO",mode)) {
      for(int i=0;i<n;i++) x[i]=float(int((uint32_t(i)*77471u+uint32_t(r)*997u)&131071u)-65536);
      std::vector<int> v(n);
      std::iota(v.begin(),v.end(),0);
      std::partial_sort(v.begin(),v.begin()+k,v.end(),[&](int a,int b){ return x[a]>x[b]; });
      std::sort(v.begin(),v.begin()+k);
      std::copy_n(v.begin(),k,dst);
    } else if(strchr("FSMRTP",mode)||r>=850) {
      for(int i=0;i<2048;i++) x[dst[i]=mode=='P'?i:strchr("FSMRTP",mode)?int64_t(i)*(n-1)/2047:i]=1;
    } else if(mode=='Z'){
      std::fill_n(x,n,0.f);
      x[n-1]=1;
      std::iota(dst,dst+2047,0);
      dst[2047]=n-1;
    } else {
      std::vector<int> ids(8192);
      std::iota(ids.begin(),ids.end(),0);
      for(int i=0;i<8192;i++) x[i]=-1.f+(i*37%3073)*0x1p-24f;
      std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return x[a]>x[b];});
      std::sort(ids.begin(),ids.begin()+2047);
      std::copy_n(ids.begin(),2047,dst);
      x[dst[2047]=n-1-(mode=='H')]=INFINITY;
    }
    for(int i=0;i<k;i++) dst[i]+=off[r];
  }
  auto buffer=upload(out);
  TopKRaggedParams p{upload(scores),upload(len),upload(start),upload(off),buffer+16,stride,2048,
                     unsigned(stride),upload(q),0};
  std::vector<decltype(&launch)> ops;
  std::vector<const char*> names;
  for(int i=3;i<argc;i++){
    auto h=dlopen(argv[i],RTLD_NOW|RTLD_LOCAL);
    if(!h){fprintf(stderr,"%s\n",dlerror());return 3;}
    ops.push_back((decltype(&launch))dlsym(h,"launch"));
    if(!ops.back()) return 4;
    names.push_back(argv[i]);
  }
  if(ops.empty()){ops.push_back(launch);names.push_back("self");}
  auto run=[&](int i,int phase=0){return ops[i](p,rows,prop.multiProcessorCount,phase);};
  bool pmc=argc>2 && !strcmp(argv[2],"pmc");
  for(int i=0;i<int(ops.size());i++){
    HIP(hipMemset(buffer,0xa5,out.size()*4));
    HIP(hipMemset(p.overflow,0xff,q.size()*4));
    run(i);
    HIP(hipGetLastError());
    HIP(hipMemcpy(out.data(),buffer,out.size()*4,hipMemcpyDeviceToHost));
    HIP(hipMemcpy(q.data(),p.overflow,q.size()*4,hipMemcpyDeviceToHost));
    for(int j=0;j<int(out.size());j++){
      int want=j<16||j>=int(out.size())-16?int(0xa5a5a5a5):expected[j-16];
      if(out[j]!=want){fprintf(stderr,"%s %c mismatch %d got %d want %d\n",names[i],mode,j-16,out[j],want);return 5;}
    }
    if(mode!='B'){
      int count=strchr("FSMRTPUYKQVNWAO",mode)?0:std::min(rows,850);
      if(run(i,4)||mode=='D'||mode=='J'||mode=='X'||mode=='I') count=rows;
      if(q[0]!=count) return 6;
      std::vector<bool> seen(rows);
      int used=std::min(count,int(run(i,3)));
      for(int j=used+1;j<=rows;j++) if(q[j]!=-1) return 8;
      for(int j=1;j<=used;j++){
        if(q[j]<0||q[j]>=count||seen[q[j]]) return 7;
        seen[q[j]]=true;
      }
    }
    printf("ok %s %d %zu",names[i],q[0],expected.size());run(i,-1);
    if(pmc||mode=='B') continue;
    for(int j=0;j<5;j++) run(i);
    HIP(hipDeviceSynchronize());
  }
  if(mode=='B'||pmc) return 0;
  hipEvent_t a,b;
  HIP(hipEventCreate(&a)); HIP(hipEventCreate(&b));
  int rounds=argc>2?atoi(argv[2]):21;
  for(int t=0;t<rounds;t++) for(int pass=0;pass<2;pass++) for(int i=0;i<int(ops.size());i++){
    HIP(hipEventRecord(a));
    for(int j=0;j<3;j++) run(i);
    HIP(hipEventRecord(b));HIP(hipEventSynchronize(b));HIP(hipGetLastError());
    float ms;
    HIP(hipEventElapsedTime(&ms,a,b));
    printf("time %s %d %d %.7f\n",names[i],t,(pass+t)%2,ms*1000./3);
  }
  {
    hipEvent_t mid;
    HIP(hipEventCreate(&mid));
    for(int t=0;t<9;t++) for(int i=0;i<int(ops.size());i++){
      HIP(hipMemsetAsync(p.overflow,0,4));
      HIP(hipEventRecord(a));
      run(i,1);
      HIP(hipEventRecord(mid));
      run(i,2);
      HIP(hipEventRecord(b));
      HIP(hipEventSynchronize(b)); HIP(hipGetLastError());
      float x,y;
      HIP(hipEventElapsedTime(&x,a,mid)); HIP(hipEventElapsedTime(&y,mid,b));
      printf("stage %s %d %.7f %.7f\n",names[i],t,x*1000.,y*1000.);
    }
  }
  return 0;
}
