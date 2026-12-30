"""Verify that the README stage medians are sourced from the clean ROCProfiler runs."""
import csv
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parents[1]
with (root/'evidence/critical.csv').open() as f:
    times={r['version']:r for r in csv.DictReader(f)}

def emit(match):
    r=times[match[2]]
    return match[1]+' | '.join(f"{float(r[k]):.2f}" for k in ('select_us','repair_us','repair_pct'))+'% |'

readme=root/'README.md'
s=readme.read_text()
new,n=re.subn(r'^(\| \[(\w+)\]\([^\n]+?\) \| )[0-9.]+ \| [0-9.]+ \| [0-9.]+% \|',emit,s,flags=re.M)
assert n>=12
if '--write' in sys.argv:
    readme.write_text(new)
else:
    assert s==new,'Refresh the stage medians with python3 -B tools/path_table.py --write'
