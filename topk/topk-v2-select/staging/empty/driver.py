from pathlib import Path

s = Path("results/standard.cu").read_text()


def change(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


change(
    "ops.size()!=4 || (rounds>1 && rounds%8)",
    "ops.size()!=6 || (rounds>1 && rounds%12)",
)
change("constexpr int step[4]={0,1,3,2};", "constexpr int step[6]={0,1,5,2,4,3};")
change("slot<4;slot++", "slot<6;slot++")
change("(t+step[t%8<4 ? slot : 3-slot])%4", "(t+step[t%12<6 ? slot : 5-slot])%6")
change(
    "  hipEvent_t a,b;",
    """  const int phase=getenv("TIMED_PHASE")?atoi(getenv("TIMED_PHASE")):0;
  if (phase<0 || phase>2 || (phase && (!strchr("PW",mode) || q[0]))) return 27;
  const int repeats=phase==2?64:3;
  hipEvent_t a,b;""",
)
change("for(int j=0;j<3;j++) run(i);", "for(int j=0;j<repeats;j++) run(i,phase);")
change("ms*1000./3);", "ms*1000./repeats);")
change(
    "    hipEvent_t mid;",
    """    if (phase) {
      HIP(hipMemcpy(q.data(),p.overflow,q.size()*4,hipMemcpyDeviceToHost));
      if (q[0]!=0) return 28;
      fprintf(stderr,"verified phase %d repeats %d mode %c count %d\\n",phase,repeats,mode,q[0]);
    }
    hipEvent_t mid;""",
)
Path("empty/timed.cu").write_text(s)
