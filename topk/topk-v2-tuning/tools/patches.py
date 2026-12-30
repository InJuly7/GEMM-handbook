"""Review-only device diffs from q09. The standalone files include the test harness."""
import difflib
from pathlib import Path
root = Path(__file__).resolve().parents[1]
base = root.parent/'topk-v2/trial/q09.cu'
def device(path):
    text=path.read_text()
    return text[text.index('#include'):text.index('// C replicates')].splitlines(keepends=True)
out=root/'patches'
out.mkdir(exist_ok=True)
for stem in ('f2','l2','i2','u3','aj2','ak2','ar1','aq1','as4','at4','au4','aw1','av3','ax2','ay1','ay3','ay4','az3','az4','bd2','be0','bf1','bf2','bg0','bg1','bg2','bh0','bi2','bj2','bk1','bl0','bm1','bn1','bn4','bo2','bp3','bq4','br2','bs1','bs3','bt0','bt2','bv0','bv2','bv4','bw2','bw3','bx1','by5','bz1','bz2','bz4','ca5','cb1','cc1','cc3','cd0','ch4','ci0','ci2','ck3','ck5','cl3','cm0','cn0','cn1','cn3','co0','co3','co5','cp1','cp5','cq0','cq1','cq3','cq4','cr1','cr2','cr4','cs0','cs1','cs3','cs4'):
    path=root/'src'/(stem+'.cu')
    delta=difflib.unified_diff(device(base),device(path),fromfile='q09',tofile=stem)
    (out/(stem+'.diff')).write_text(''.join(delta))

for parent,child in [('aw1','ay3'),('av3','ay4'),('ax2','az3'),('ay2','ay3'),('ay3','bd2'),('bd2','be0'),('ay3','bf2'),('bd2','bf2'),('ay3','bg1'),('bf2','bg1'),('ay3','bh0'),('bg1','bh0'),('bh0','bi2'),('bh0','bj2'),('bh0','bk1'),('bh0','bl0'),('bi2','bm1'),('bh0','bn1'),('bn1','bn4'),('bn1','bo2'),('bq1','bq4'),('bn1','br2'),('bn4','bs3'),('bq4','bt0'),('bt0','bt2'),('bn4','bv4'),('bs3','bv0'),('bs3','bw3'),('bw0','bw1'),('bw1','bw2'),('bt2','bx1'),('bs3','by5'),('bu1','bz0'),('bz0','bz1'),('bz1','bz2'),('bz2','bz4'),('bs3','bz4'),('bv0','ca5'),('bw2','cb1'),('bs3','cc3'),('bw3','cc1'),('cc1','cc3'),('bt2','cd0'),('bz2','ch4'),('cc3','ci0'),('ci0','ci2'),('ci0','ck3'),('ck3','ck5'),('ci0','ck5'),('ci0','cl3'),('ci0','cm0'),('ci0','cn0'),('ci0','cn3'),('cn0','cn1'),('ci0','co0'),('co0','co3'),('co0','co5'),('ck5','cp1'),('ck5','cp5'),('ck5','cq1'),('cq0','cq1'),('cq1','cq3'),('cq1','cq4'),('ck5','cr1'),('cr1','cr2'),('cr1','cr4'),('cq1','cs1'),('cs1','cs4')]:
    path=lambda n:root/'src'/(n+'.cu')
    delta=difflib.unified_diff(device(path(parent)),device(path(child)),fromfile=parent,tofile=child)
    (out/(parent+'-'+child+'.diff')).write_text(''.join(delta))
