"""Generate a balanced measurement order without changing the HIP event body."""

from pathlib import Path

old = "  for(int t=0;t<rounds;t++) for(int pass=0;pass<2;pass++) for(int i=0;i<int(ops.size());i++){"
new = """  if(ops.size()!=6 || (rounds>1 && rounds%12)) return 17;
  for(int t=0;t<rounds;t++) for(int pass=0;pass<2;pass++) for(int slot=0;slot<6;slot++){
    constexpr int step[6]={0,1,5,2,4,3};
    const int i=(t+step[t%12<6 ? slot : 5-slot])%6;"""
src = Path("src/ak2.cu").read_text()
assert src.count(old) == 1
Path("balanced.cu").write_text(src.replace(old, new))
