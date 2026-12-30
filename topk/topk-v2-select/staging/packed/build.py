"""Create four-library balanced drivers from the frozen ak2 and order hosts."""

from pathlib import Path

old = "  for(int t=0;t<rounds;t++) for(int pass=0;pass<2;pass++) for(int i=0;i<int(ops.size());i++){"
new = """  if(ops.size()!=4 || (rounds>1 && rounds%8)) return 17;
  for(int t=0;t<rounds;t++) for(int pass=0;pass<2;pass++) for(int slot=0;slot<4;slot++){
    constexpr int step[4]={0,1,3,2};
    const int i=(t+step[t%8<4 ? slot : 3-slot])%4;"""
for name, f in [("standard", "src/ak2.cu"), ("custom", "driver.cu")]:
    s = Path(f).read_text()
    assert s.count(old) == 1
    Path(f"results/{name}.cu").write_text(s.replace(old, new))
