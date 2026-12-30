"""Check assembly metadata against resource queries and source digests."""

from pathlib import Path
import gzip
from hashlib import sha256
import csv
import re

names = "cc3 g25 g26 g27 g28 g29 g30 g31".split()


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


sources = {
    n: h
    for line in Path("sources.sha").read_text().splitlines()
    for h, n in [line.split()]
}
assert digest(Path("build.sh")) == sources["staging/repair_isa/build.sh"]
regs = {}
for test in ["wave", "gate4", "four"]:
    root = Path("..") / test / "data"
    for line in (root / "build.sha").read_text().splitlines():
        key, n = line.split()
        if n.startswith("src/"):
            assert sources[n] == key
    for line in (root / "standard/forward-C.log").read_text().splitlines()[1:5]:
        n = Path(line.split()[1]).stem
        values = [list(map(int, r.split()[:4])) for r in line.split(" resource ")[1:]]
        assert regs.setdefault(n, values) == values
keys = "sgpr_count vgpr_count sgpr_spill_count vgpr_spill_count group_segment_fixed_size private_segment_fixed_size".split()
sig = set()
with open("resources.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(["library", "kernel", *keys, "body_sha256"])
    for n in names:
        path = Path(n + ".s.gz")
        assert sources["isa/" + str(path)] == digest(path)
        with gzip.open(path, "rt") as f:
            code = f.read()
        bodies = dict(
            re.findall(
                r"Begin function \S*topk_(ragged|repair)_kernel.*?\n(.*?)End function",
                code,
                re.S,
            )
        )
        items = code.split(".amdgpu_metadata")[-1].split("  - .args:")[1:]
        assert len(items) == len(bodies) == 2
        for item in items:
            name = re.search(r"\.name:\s+\S*topk_(ragged|repair)_kernel", item)[1]
            vals = [int(re.search(r"\." + k + r":\s+(\d+)", item)[1]) for k in keys]
            if name == "repair":
                assert bodies[name].count("4-byte Folded Spill") == vals[3]
                assert bodies[name].count("4-byte Folded Reload") == vals[3]
            idx = int(name == "repair")
            assert regs[n][idx][:3] == [vals[1], *vals[-2:]], (n, vals, regs[n])
            fingerprint = sha256(bodies[name].encode()).hexdigest()
            if idx == 0:
                sig.add(fingerprint)
            else:
                print(n, *vals)
            w.writerow([n, name, *vals, fingerprint])
print("selection bodies", len(sig))
assert len(sig) == 1
