// Device-side differential test of the specialized XOR, normal cutoff and rank domains.
#define main topk_bench
#include "../src/f2.cu"
#undef main

__global__ __launch_bounds__(1024) void verify_radix(unsigned *out) {
  using namespace sglang::device::topk;
  const unsigned bin = blockIdx.x;
  if (!((bin > 0x040 && bin < 0x7c0) || (bin > 0x840 && bin < 0xfbf))) return;
  const unsigned mask = bin < 0x800 ? 0xffffffffu : 0x80000000u;
  const unsigned lower = repair_boundary(bin);
  const unsigned upper = repair_boundary(bin+1);
  const unsigned tid = threadIdx.x;
  const unsigned cutoff = lower + (tid*2654435761u) % (upper-lower);
  unsigned data = bin * 22695477u + tid * 2654435761u;
  const unsigned special[] = {0u,0x80000000u,0x7f800000u,0xff800000u,0x7fc00000u,0xffc00000u,
                              1u,0x80000001u,0x7f800001u,0xff800001u,0x7fffffffu,0xffffffffu};
  if (tid < 12) data = special[tid];
  else if (tid < 24) data = ((tid < 18 ? lower : upper) + tid%6 - 3) ^ mask;
  else if (tid < 512) data = (cutoff + tid%3 - 1) ^ mask;
  else if (tid < 768) data = (lower + (data % (upper-lower))) ^ mask;
  const float v = __uint_as_float(data), pivot = __uint_as_float(cutoff ^ mask);
  const unsigned key = extract_exact_bin<true>(v);
  const unsigned delta = (data ^ mask) - lower;
  const bool in_bin = extract_coarse_bin<12,true>(v) == bin;
  const bool selected = delta < upper-lower;
  const bool good = (upper-lower <= (1u<<18)) && (selected == in_bin) &&
      (!selected || (key-lower == delta && (delta>>9) < 512)) &&
      ((v == pivot) == (key == cutoff)) && ((v > pivot) == (key > cutoff));
  if (!good && atomicAdd(out+1,1u) < 4) printf("bin %x value %x cutoff %x key %x\n",bin,data,cutoff,key);
  if (!tid) atomicAdd(out,1u);
}

int main() {
  std::vector<unsigned> result(2,0);
  auto dev = upload(result);
  verify_radix<<<4096,1024>>>(dev);
  HIP(hipGetLastError());
  HIP(hipMemcpy(result.data(),dev,8,hipMemcpyDeviceToHost));
  printf("bins %u probes %u mismatches %u\n", result[0], result[0]*1024, result[1]);
  return result[0] != (0x7c0-0x041)+(0xfbf-0x841) || result[1];
}
