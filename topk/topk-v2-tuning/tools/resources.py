"""Extract scalar/vector allocation metadata only from hash-matched device assembly."""
import csv
import gzip
import hashlib
from pathlib import Path
import re
import sys

writer=csv.writer(sys.stdout,lineterminator='\n')
fields='sgpr_count sgpr_spill_count vgpr_count vgpr_spill_count private_segment_fixed_size group_segment_fixed_size'.split()
writer.writerow(['batch','library','stage',*fields,'isa_sha256'])
for name in sys.argv[1:]:
    for path in sorted(Path(name).glob('*.s.gz')):
        lib=path.name.split('.')[0]
        source=gzip.open(path,'rb').read()
        digest=hashlib.sha256(source).hexdigest()
        assert digest==(path.parent/(lib+'.sha')).read_text().splitlines()[2].split()[0]
        text=source.decode()
        kernels=re.findall(r'^    \.name:\s+.*?topk_(repair|ragged)_kernel.*?$',text,re.M)
        assert sorted(kernels)==['ragged','repair'],path
        data=[re.findall(r'^    \.'+field+r':\s+(\d+)$',text,re.M) for field in fields]
        assert all(len(l)==2 for l in data),(path,data)
        for i,stage in enumerate(kernels):
            writer.writerow([name,lib,stage,*[l[i] for l in data],digest])
