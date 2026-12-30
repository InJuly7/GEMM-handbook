"""Check each nonzero scratch allocation against pinned compiler metadata."""
from functools import lru_cache
from pathlib import Path
import csv
ev=Path(__file__).resolve().parents[1]/'evidence'
@lru_cache(None)
def scratch(name,stage):
    if stage!='repair' or name not in ('bz0','cf1','cf2','cf3','cf4','cf5','cf6'):
        return 0
    with (ev/'verify/resources.csv').open() as stream:
        data=[row for row in csv.DictReader(stream) if row['library']==name and row['stage']==stage]
    row,=data
    assert row['isa_sha256']==(ev/row['batch']/(name+'.sha')).read_text().splitlines()[2].split()[0]
    assert row['vgpr_spill_count']=='1' and row['private_segment_fixed_size']=='8'
    return 8
