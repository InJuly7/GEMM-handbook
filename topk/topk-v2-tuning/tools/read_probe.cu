// Read-only control for the C selector, matching grid, alignment, ragged stride
// and vector size. Each wave publishes a checksum so every load is observable.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#define HIP(x) do {auto rc=(x); if (rc!=hipSuccess) {fprintf(stderr,"%s\n",hipGetErrorString(rc));exit(1);}} while(0)
constexpr int rows=856, width=131072, stride=width+4;
__global__ __launch_bounds__(1024) void stream(const uint4* input, unsigned* output) {
  const auto n=(width-blockIdx.x+6)/4;
  const auto* row=input+blockIdx.x*(stride/4);
  uint4 s={0,0,0,0};
#pragma unroll 4
  for (unsigned i=threadIdx.x;i<n;i+=1024) {
    const uint4 a=row[i];
    s.x^=a.x; s.y^=a.y; s.z^=a.z; s.w^=a.w;
  }
  unsigned total=s.x^s.y^s.z^s.w;
#pragma unroll
  for (int i=32; i; i>>=1) total^=__shfl_xor(total,i,64);
  if (threadIdx.x%64==0) output[16*blockIdx.x+threadIdx.x/64]=total;
}
int main(){
  hipDeviceProp_t prop{};
  HIP(hipGetDeviceProperties(&prop,0));
  printf("%s %s CU %d wave %d pci %x\n",prop.name,prop.gcnArchName,prop.multiProcessorCount,prop.warpSize,prop.pciBusID);
  std::vector<unsigned> host(size_t(rows)*stride), reference(rows*16), check(rows*16);
  uint64_t bytes=0;
  for(unsigned r=0;r<rows;r++){
    const unsigned n=(width-r+6)/4;
    bytes+=16*n;
    for(unsigned i=0;i<n*4;i++){
      unsigned idx=r*stride+i;
      unsigned v=idx*2654435761u;
      v^=v>>17; v*=2654435761u;
      host[idx]=v;
      reference[16*r+(i/256)%16]^=v;
    }
  }
  uint4* x; unsigned* y;
  HIP(hipMalloc(&x,host.size()*4));
  HIP(hipMalloc(&y,check.size()*4));
  HIP(hipMemcpy(x,host.data(),host.size()*4,hipMemcpyHostToDevice));
  for(int i=0;i<12;i++) stream<<<rows,1024>>>(x,y);
  HIP(hipMemcpy(check.data(),y,check.size()*4,hipMemcpyDeviceToHost));
  if(check!=reference) return 2;
  hipEvent_t a,b;
  HIP(hipEventCreate(&a)); HIP(hipEventCreate(&b));
  std::vector<double> us;
  for(int i=0;i<41;i++) {
    HIP(hipEventRecord(a));
    for(int j=0;j<3;j++) stream<<<rows,1024>>>(x,y);
    HIP(hipEventRecord(b));
    HIP(hipEventSynchronize(b));
    float ms;
    HIP(hipEventElapsedTime(&ms,a,b));
    us.push_back(1000.*ms/3);
    printf("time %d %.6f\n",i,us.back());
  }
  std::sort(us.begin(),us.end());
  printf("verified %zu checksums, bytes %llu median_us %.3f decimal_GB_s %.2f\n",check.size(),
         (unsigned long long)bytes,us[20],bytes/(us[20]*1000.));
}
