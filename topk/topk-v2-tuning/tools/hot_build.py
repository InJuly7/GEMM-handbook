"""Pin the other card's test data and balance ten launch positions."""
from pathlib import Path
import hashlib
src=Path(__file__).resolve().parents[2]/'topk-v2-select/staging'
def load(path,expected):
    data=(src/path).read_bytes()
    assert hashlib.sha256(data).hexdigest()==expected
    return data.decode()
folder=Path('hot')
folder.mkdir(exist_ok=True)
x=load('order/driver.cu','2b7919c3c4cfde169d7776e4761026bccd80f51d1316dd0b06d4ebeb4fdbf14a')
y=load('order/inputs.py','4882b9c877386d21c0858277d64ba015c8427ef647f6071ebc8ec072055fde6e')
old='  for(int t=0;t<rounds;t++) for(int pass=0;pass<2;pass++) for(int i=0;i<int(ops.size());i++){'
new='''  if(ops.size()!=10 || rounds%20) return 71;
  for(int t=0;t<rounds;t++) for(int pass=0;pass<2;pass++) for(int slot=0;slot<10;slot++){
    constexpr int step[10]={0,1,9,2,8,3,7,4,6,5};
    const int i=(t+step[t%20<10 ? slot : 9-slot])%10;'''
assert x.count(old)==1
(folder/'driver.cu').write_text(x)
(folder/'balanced.cu').write_text(x.replace(old,new))
(folder/'inputs.py').write_text(y)
low=y.replace('-1 + 2**-24','-1 - 2**-23').replace('"abcdefg"','"hijklmn"').replace(
    '"e": 2047, "f": 1536','"l": 2047, "m": 1536').replace('np.argsort(-x,','np.argsort(-np.r_[x,np.full(24575,-1,np.float32)],')
assert low==(src/'packed/results/lower.py').read_text()
(folder/'lower.py').write_text(low)
lines=[s for s in (src/'packed/results/build.sha').read_text().splitlines() if '  input-' in s]
assert len(lines)==14
(folder/'compare.sha').write_text('\n'.join(lines)+'\n')
