"""Rotate each loaded library through every slot. Reuse the entire original HIP timing body."""
from pathlib import Path
src=Path('src/ay3.cu').read_text()
loop='  for(int t=0;t<rounds;t++) for(int pass=0;pass<2;pass++) for(int i=0;i<int(ops.size());i++){'
assert src.count(loop)==1
print(src.replace(loop,'''  // Williams order and its mirror balance position and immediate predecessor.
  const int count=int(ops.size());
  if(rounds%(2*count)) return 17;
  for(int t=0;t<rounds;t++) for(int pass=0;pass<2;pass++) for(int slot=0;slot<count;slot++){
    const int j=(t/count)%2 ? count-1-slot : slot;
    const int step=j%2 ? (j+1)/2 : count-j/2;
    const int i=(step+t)%count;'''))
