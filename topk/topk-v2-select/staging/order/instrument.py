"""Diagnostic builds only. Record one flag and two timestamps per repair block."""

from pathlib import Path

for n in ("g08", "g12", "g15", "g17"):
    src = Path(f"src/{n}.cu").read_text()

    def patch(a, b):
        global src
        assert src.count(a) == 1, a
        src = src.replace(a, b)

    patch("struct RepairSmem {", "struct RepairSmem {\n  unsigned observed;")
    patch(
        "    if (smem.digit) {\n    AlignedVector<float,4> cache",
        "    if (smem.digit) {\n    if (!tx) smem.observed=1;\n    AlignedVector<float,4> cache",
    )
    patch(
        "      const float cut=__uint_as_float(smem.digit^mask);",
        "      if (!tx) smem.observed=2;\n      const float cut=__uint_as_float(smem.digit^mask);",
    )
    patch(
        "  const uint32_t count = params.overflow[0];",
        "  const auto tick=wall_clock64();\n  const uint32_t count = params.overflow[0];",
    )
    patch(
        "    impl::repair_exact(\n",
        "    if (!threadIdx.x) smem.observed=0;\n    impl::repair_exact(\n",
    )
    patch(
        "params.out_offsets[row], smem);",
        """params.out_offsets[row], smem);
    __syncthreads();
    if (!threadIdx.x) {
      const auto end=wall_clock64();
      int *dst=params.overflow+rows+1+6*i;
      dst[0]=row; dst[1]=smem.observed;
      dst[2]=int(tick); dst[3]=int(tick>>32);
      dst[4]=int(end); dst[5]=int(end>>32);
    }""",
    )
    Path(f"diag/{n}.cu").write_text(src)
s = Path("driver.cu").read_text().replace("q(rows+1,-3)", "q(7*rows+1,-3)")
a = s.index("    if(pmc||mode=='B') continue;")
s = (
    s[:a]
    + """    int khz=0;
    HIP(hipDeviceGetAttribute(&khz,hipDeviceAttributeWallClockRate,0));
    printf("clock %d\\n",khz);
    if(khz<=0) return 76;
    for (int round=-3;round<9;round++) {
      run(i);
      if(round<0) continue;
      HIP(hipMemcpy(q.data(),p.overflow,q.size()*4,hipMemcpyDeviceToHost));
      for (int j=0;j<rows;j++) {
        auto* dst=q.data()+rows+1+6*j;
        unsigned long long t0=uint32_t(dst[2])+(uint64_t(uint32_t(dst[3]))<<32);
        unsigned long long t1=uint32_t(dst[4])+(uint64_t(uint32_t(dst[5]))<<32);
        if(t1<=t0 || dst[0]<0 || dst[0]>=rows || dst[1]<0 || dst[1]>2) return 77;
        printf("block %d %d %d %d %llu %llu\\n",round,j,dst[0],dst[1],t0,t1);
      }
    }
  }
  return 0;
}
"""
)
Path("diag/clock.cu").write_text(s)
