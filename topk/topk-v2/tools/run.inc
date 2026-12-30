using namespace sglang;
#define HIP(x) do {auto rc=(x); if(rc!=hipSuccess){fprintf(stderr,"%d %s %s\n",__LINE__,#x,hipGetErrorString(rc));exit(2);}}while(0)

extern "C" unsigned launch(TopKRaggedParams p, unsigned rows, unsigned cu, int phase) {
  p.capacity = CAPACITY_EXPR;
  unsigned blocks = GRID_EXPR;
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
  int width=mode=='B'?262144:mode=='L'?819200:mode=='S'?32768:mode=='M'?65536:mode=='R'?8188:mode=='T'?16380:131072, stride=width+4;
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
      int count=strchr("FSMRTP",mode)?0:std::min(rows,850);
      if(run(i,4)) count=rows;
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
  if(mode=='C'){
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
