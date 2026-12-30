"""Vary row width and the spacing of near-ties in the balanced host only."""
from contextlib import redirect_stdout
import io,runpy
with redirect_stdout(io.StringIO()) as out:
    runpy.run_path('tools/balanced.py')
src=out.getvalue()
a=src.index('  int rows=mode==')
b=src.index('  hipDeviceProp_t prop',a)
src=src[:a]+'''  if(mode!='L' && mode!='J') return 18;
  const int rows=144, width=atoi(getenv("WIDTH")), spacing=atoi(getenv("SPACING"));
  if(width<32768 || width>1048576 || spacing<1 || spacing>4096) return 19;
  const int stride=width+4;
  printf("sweep width %d spacing %d\\n",width,spacing);
'''+src[b:]
assert src.count('i%16==0) x[i]')==1
print(src.replace('i%16==0) x[i]','i%spacing==0) x[i]'))
