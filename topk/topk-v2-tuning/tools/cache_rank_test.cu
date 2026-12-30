// Compile separately for each candidate and compare every lane against a serial CPU prefix.
#define main topk_bench
#include INPUT_FILE
#undef main

constexpr unsigned blocks_test=2048;
__host__ __device__ unsigned rank_value(unsigned row,unsigned lane) {
  const unsigned v=(row*2654435761u+lane*2246822519u)^(lane*47u+row*853u);
  switch (row%8) {
    case 0: return 0;
    case 1: return 16u;
    case 2: return 16u<<16;
    case 3: return lane==(row/8)*4 ? 12288u : 0;
    case 4: return lane%32==31 ? 1u : 0;
    case 5: return lane%64==0 ? 1u<<16 : 0;
    case 6: return (v>>16)%13;
    default: return ((v%9)<<16)+((v>>16)%9);
  }
}
__global__ __launch_bounds__(1024) void check_rank(unsigned* dst) {
  __shared__ unsigned sums[32];
  const unsigned lane=threadIdx.x,row=blockIdx.x;
  const auto r=sglang::device::topk::cache_rank(rank_value(row,lane),sums);
  const unsigned i=(row*1024+lane)*2;
  dst[i]=r.before;
  dst[i+1]=r.total;
}
int main() {
  std::vector<unsigned> host(blocks_test*1024*2,0xdeadbeef);
  auto device=upload(host);
  check_rank<<<blocks_test,1024>>>(device);
  HIP(hipGetLastError());
  HIP(hipMemcpy(host.data(),device,host.size()*sizeof(unsigned),hipMemcpyDeviceToHost));
  HIP(hipFree(device));
  for(unsigned row=0;row<blocks_test;++row) {
    unsigned prefix=0,total=0;
    for(unsigned j=0;j<1024;++j) total+=rank_value(row,j);
    for(unsigned lane=0;lane<1024;++lane) {
      const unsigned i=(row*1024+lane)*2;
      if(host[i]!=prefix || host[i+1]!=total) {
        fprintf(stderr,"row %u lane %u got %u %u want %u %u\n",row,lane,host[i],host[i+1],prefix,total);
        return 1;
      }
      prefix+=rank_value(row,lane);
    }
  }
  printf("%s %u lanes prefix and total match\n",INPUT_FILE,blocks_test*1024);
}
