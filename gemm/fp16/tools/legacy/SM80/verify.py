"""Run from the project root after reproduce.sh."""
import csv
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import experiment_metadata
import driver

root = Path(__file__).resolve().parents[3] / "experiments/src/legacy/shared"
dest = Path(sys.argv[1] if len(sys.argv) > 1 else "codex-output/sm80-stages").resolve()
logs = dest / 'evidence/logs'
edges = dest / 'edges'
edges.mkdir(parents=True, exist_ok=True)
checker = Path('.agents/skills/kernel-decompose/scripts/check_step.py')
cases = ['integer', 'uniform']
rounds = ['r1', 'r2', 'aa']
files = sorted(root.glob('*/*.hpp'))
headers = {p.stem: p for p in files}
assert files and len(headers) == len(files), "Kernel filenames must be unique across groups"
common = ['instructions.hpp', 'launch.hpp', 'main.cu', 'cublas.cu']
launch = (root/'launch.hpp').read_text()
targets = re.findall(r'^#(?:if|elif) defined\(HGEMM_(\w+)\)\n#include "([^"]+)"', launch, re.M)
assert sorted(targets) == sorted((n, str(p.relative_to(root))) for n, p in headers.items())
assert (root / 'main.cu').read_text().count('int main(') == 1
assert 'int main(' not in (driver.ROOT / 'benchmark.hpp').read_text()
assert 'cublasGemmEx(' in (root / 'cublas.cu').read_text()
results = {}
sass = {}
def read_run(tag):
    lines = (logs / (tag+'.run')).read_text().splitlines()
    assert len(lines) == 7 and 'M=4096 N=8192 K=8192 FP16 inputs/acc/output' in lines[0], tag
    values = {}
    for case, pos in zip(cases, [1, 4]):
        check = lines[pos]
        assert check.startswith(case+' count=33554432 nonfinite=0') and check.endswith(' PASS'), tag
        err = float(check.split('rel_L2=')[1].split()[0])
        assert 0 <= err <= (0 if case == 'integer' else 0.02), tag
        assert lines[pos+1].startswith('warmup=5 runs=7 batch=3 samples_ms:')
        samples = [float(x)*1000 for x in lines[pos+1].split(':')[1].split()]
        assert len(samples)==7 and min(samples)>0
        assert abs(median(samples)/1000 - float(lines[pos+2].split()[1].split('=')[1]))<1e-5
        values[case] = dict(us=samples, rel_L2=err, max_abs=float(check.split('max_abs=')[1].split()[0]))
    with (logs/(tag+'.gpu')).open() as f:
        rows = list(csv.reader(f))[1:]
    active = [r for r in rows if len(r)==9 and int(r[8].split()[0])>=700]
    assert active and all(r[2].strip() in lines[0] for r in active), tag
    values['gpu'] = active[0][2].strip()
    values['clocks_MHz'] = sorted({int(r[4].split()[0]) for r in active})
    return values

for v, header in headers.items():
    src = header.read_bytes()
    measured = (logs / (v+'.sha256')).read_text().splitlines()
    item = experiment_metadata.header(header)
    sha = measured[0].split()[0]
    assert driver.matches_legacy(header, sha), v
    current = sha == driver.digest(header)
    keys = common + (['../../../../benchmark.hpp'] if current else [])
    shared_sha = {f: line.split()[0] for f, line in zip(keys, measured[1:], strict=True)}
    assert (shared_sha['main.cu'] == driver.digest(root / 'main.cu')) == current, v
    assert all(driver.matches_legacy((root / f).resolve(), h) for f, h in shared_sha.items()), v
    assert measured == [f'{sha}  {header.relative_to(root)}'] + [f'{h}  {f}' for f,h in shared_sha.items()], v
    assert src.count(b'__global__') == 1 and not re.search(rb'__device__|cublas|int main\(|#define|#undef|namespace ', src), v
    parent, strategy = item.baseline, item.direction
    code = gzip.open(logs/(v+'.sass.gz'),'rt').read()
    asm = {}
    build = (logs/(v+'.build')).read_text()
    for arch in ['80','90']:
        assert f"for 'sm_{arch}'" in build
        # nvcc emits separate fatbins for main.cu and cublas.cu.
        kernel, = [s for part in code.split('arch = sm_'+arch)[1:]
                   for s in part.split('Fatbin')[0].split('Function : ')[1:]
                   if 'hgemm_' in s.split('\n')[0]]
        enc = re.findall(r'/\* 0x([0-9a-f]+) \*/',kernel)
        assert enc, v
        asm[arch] = dict(sha256=hashlib.sha256(''.join(enc).encode()).hexdigest(),
                         **{op:kernel.count(op) for op in ['HFMA2','HMMA.16816.F16','LDSM','LDGSTS','LDGDEPBAR','DEPBAR.LE','SHFL','STG.E.128']})
    sass[v] = asm
    runs = {r:read_run(v+'.'+r) for r in rounds}
    results[v] = dict(parent=parent,strategy=strategy,sha256=sha,shared_sha256=shared_sha,runs=runs)
assert len({r['gpu'] for v in results.values() for r in v['runs'].values()}) == 1
for arch in ['80','90']:
    assert sass['register_reuse'][arch] == sass['leetcuda_hgemm'][arch]

for v, entry in results.items():
    p = entry['parent']
    if p == '-':
        continue
    edge = dict(parent=os.path.relpath(headers[p],edges),child=os.path.relpath(headers[v],edges),
                strategy=entry['strategy'],cases={})
    prefix = p+'-'+v
    data = {k: [results[k]['runs'][r] for r in rounds[:2]] for k in [p, v]}
    for case in cases:
        noise = 0
        for k in (p,v):
            meds = [median(t[case]['us']) for t in results[k]['runs'].values()]
            noise = max(noise,(max(meds)-min(meds))/median(meds))
        edge['cases'][case]=dict(noise=noise,rounds=[
            dict(parent_ok=True,child_ok=True,parent_us=a[case]['us'],child_us=b[case]['us'])
            for a,b in zip(data[p],data[v])])
    file = edges/(prefix+'.json')
    file.write_text(json.dumps(edge,indent=2)+'\n')
    cmd = [sys.executable,str(checker),str(file),'--case','integer','--case','uniform']
    test = subprocess.run(cmd,text=True,capture_output=True)
    file.with_suffix('.txt').write_text(test.stdout+test.stderr)
    if test.returncode and '至少一轮未超过噪声' not in test.stderr:
        raise RuntimeError(test.stderr)
    entry['passed'] = test.returncode==0
    print(prefix, 'PASS' if entry['passed'] else 'BRANCH',test.stdout.splitlines()[-1])
for k, obj in [('verification',results),('sass',sass)]:
    (dest/(k+'.json')).write_text(json.dumps(obj,indent=2)+'\n')
