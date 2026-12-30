"""Hold scores, placements, row count and physical stride fixed during the length sweep."""
from contextlib import redirect_stdout
from io import StringIO
import runpy
f=StringIO()
with redirect_stdout(f):
    runpy.run_path("tools/balanced.py")
src=f.getvalue()
a=src.index("  int rows=mode=='B'")
b=src.index('  hipDeviceProp_t prop{};',a)
setup="""  const int sizes_k[]={32,36,40,48,56,64,72,80,96,112,128,160,192};
  int rows=mode=='B'?48:432;
  if (mode!='B' && (mode<'a'||mode>'m')) return 19;
  int width=mode=='B'?262144:1024*sizes_k[mode-'a'];
  int stride=mode=='B'?262148:196612;
"""
src=src[:a]+setup+src[b:]
i=src.index('  std::vector<float> scores',a)
print(src[:i]+'''  if (mode!='B') {
    printf("shape %c width %d rows %d stride %d\\n",mode,width,rows,stride);
    mode='C';
  }
'''+src[i:])
