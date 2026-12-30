// Run after generating src/s11.cu with hipcc -O3 -std=c++20 --offload-arch=gfx938 tools/bounds.cu -o bounds
#define main regular_test
#include "../src/s11.cu"
#undef main

// Check the exact ordered half-bin function at every edge in the specialized
// interval, with the midpoint and its two adjacent floats on each side.
__global__ __launch_bounds__(512) void check_edges(unsigned *counts) {
  using namespace sglang::device::topk;
  auto bin = unsigned(blockIdx.x);
  if (!((bin > 0x040 && bin < 0x7c0) || (bin > 0x840 && bin < 0xfbf))) return;
  const float lower = coarse_bin_lower_bound<12>(bin);
  const float upper = coarse_bin_lower_bound<12>(bin+1);
  const unsigned open = bin < 0x800;
  const float lo = __uint_as_float(__float_as_uint(lower) - open);
  const float hi = __uint_as_float(__float_as_uint(upper) - open);
  const unsigned tx=threadIdx.x;
  const unsigned special[] = {0u,0x80000000u,0x7f800000u,0xff800000u,0x7fc00000u,0xffc00000u,
                              1u,0x80000001u,0x7f800001u,0xff800001u};
  unsigned bits=(bin*2654435761u+tx*481129417u);
  if(tx<10) bits=__float_as_uint(tx<5?lower:upper) + (tx%5)-2;
  else if(tx<20) bits=special[tx-10];
  const float value=__uint_as_float(bits);
  const auto ref=extract_coarse_bin<12,true>(value);
  if((value >= hi) != (ref > bin) || (value >= lo) != (ref >= bin)) {
    auto i=atomicAdd(counts+1,1u);
    if(i<3) printf("bin %x bits %x key %x lo %x hi %x\n",bin,bits,ref,__float_as_uint(lo),__float_as_uint(hi));
  }
  if(tx==0) atomicAdd(counts,1u);
}
int main(){
  std::vector<unsigned> counts(2,0);
  auto p=upload(counts);
  check_edges<<<4096,512>>>(p);
  HIP(hipGetLastError());
  HIP(hipMemcpy(counts.data(),p,sizeof(unsigned)*2,hipMemcpyDeviceToHost));
  printf("bins %u probes %u mismatches %u\n",counts[0],counts[0]*512,counts[1]);
  return counts[0]!=((0x7c0-0x041)+(0xfbf-0x841)) || counts[1];
}
