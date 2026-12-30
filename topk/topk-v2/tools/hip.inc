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
