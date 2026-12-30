"""Confirm unchanged selection code and inspect compiled repair resource counts."""

from hashlib import sha256
from pathlib import Path
import re
import gzip
import csv


def manifest(path):
    return {
        name: key
        for key, name in (line.split() for line in Path(path).read_text().splitlines())
    }


hashes = manifest("data/isa/isa.sha")
build = manifest("data/build.sha")
sigs = set()
headers = []
with open("isa.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "library",
            "stage",
            "sgpr",
            "vgpr",
            "private",
            "sha256",
            "lds",
            "barriers",
        ]
    )
    for name in ("ck5", "cq0", "cq1", "cq3", "cq5", "ci0"):
        path = Path("data/isa") / (name + ".s.gz")
        key = "src/" + name + ".cu"
        assert hashes[key] == build[key]
        assert (
            sha256(path.read_bytes()).hexdigest() == hashes["single/isa/" + path.name]
        )
        assert (
            sha256(Path("isa.sh").read_bytes()).hexdigest()
            == hashes["staging/single/isa.sh"]
        )
        with gzip.open(path, "rt") as fp:
            code = fp.read()
        bodies = dict(
            re.findall(
                r"Begin function \S*topk_(ragged|repair)_kernel.*?\n(.*?)End function",
                code,
                re.S,
            )
        )
        for item in code.split(".amdgpu_metadata")[-1].split("  - .args:")[1:]:
            stage = re.search(r"\.name:\s+\S*topk_(ragged|repair)_kernel", item)[1]
            body = bodies[stage]
            meta = [
                int(re.search(r"\." + k + r":\s+(\d+)", item)[1])
                for k in ("sgpr_count", "vgpr_count", "private_segment_fixed_size")
            ]
            fingerprint = sha256(body.encode()).hexdigest()
            lds = int(re.search(r"\.group_segment_fixed_size:\s+(\d+)", item)[1])
            assert meta[2] == 0
            if stage == "ragged":
                sigs.add(fingerprint)
            writer.writerow(
                [name, stage, *meta, fingerprint, lds, body.count("s_barrier")]
            )
        if name in ("cq1", "cq3", "cq5"):
            for i, line in enumerate(bodies["repair"].splitlines()[:120]):
                if "s_load_dword" in line and ", s[16:17]," in line:
                    headers.append(f"{name} +{i} {line.strip()}")
assert [x.split()[2] for x in headers if x.startswith("cq3")] == [
    "s_load_dword",
    "s_load_dwordx2",
    "s_load_dword",
]
assert [x.split()[2] for x in headers if x.startswith("cq5")] == ["s_load_dwordx4"]
Path("header.txt").write_text("\n".join(headers) + "\n")
assert len(sigs) == 1
