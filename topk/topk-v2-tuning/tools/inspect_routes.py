"""Generate an untimed host that inspects selection metadata between the two launches."""
from pathlib import Path
x=Path("src/aw1.cu").read_text()
assert x.count("    run(i);\n    HIP(hipGetLastError());")==1
host=r'''    HIP(hipMemset(p.overflow,0,4));
    run(i,1);
    HIP(hipGetLastError());
    HIP(hipMemcpy(out.data(),buffer,out.size()*4,hipMemcpyDeviceToHost));
    int direct=0,edge=0,small=0,regular=0,plain=0,short_cut=0,tile=0;
    std::vector<int> skips,remaining;
    for(int row=0;row<rows;++row) {
      const int* marker=out.data()+16+row*2048;
      if(marker[0]!=-2) continue;
      const int cut=marker[3],size=len[row]-cut;
      if(cut<0 || cut>len[row]) return 9;
      if(size==0) ++direct;
      else if(size==1) ++edge;
      else if(!cut) ++plain;
      else {
        if((cut&3) || marker[2]<0 || marker[2]>size) return 10;
        if(size<4096) ++small;
        else {
          ++regular;
          const auto bin=unsigned(marker[1])>>12;
          const bool normal=(bin>0x040 && bin<0x7c0)||(bin>0x840 && bin<0xfbf);
          tile+=normal && size+(start[row]&3)<=12288;
        }
        short_cut+=cut<2048;
        skips.push_back(cut);
        remaining.push_back(size);
      }
    }
    std::sort(skips.begin(),skips.end());
    std::sort(remaining.begin(),remaining.end());
    printf("route %s %c %d %d %d %d %d %d %d %d %d\n",names[i],mode,
           direct,edge,small,regular,plain,short_cut,tile,
           skips.empty()?0:skips[skips.size()/2],remaining.empty()?0:remaining[remaining.size()/2]);
    run(i,2);'''
print(x.replace('    run(i);\n    HIP(hipGetLastError());',host+'\n    HIP(hipGetLastError());'))
