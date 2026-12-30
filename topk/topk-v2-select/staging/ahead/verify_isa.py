"""Confirm unchanged selection code and count static histogram update sites."""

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
            "packed_hist_sites",
            "loads_between_first_last_site",
        ]
    )
    for name in ("cc3", "ci0", "g24"):
        path = Path("data/isa") / (name + ".s.gz")
        key = "src/" + name + ".cu"
        assert hashes[key] == build[key]
        assert sha256(path.read_bytes()).hexdigest() == hashes["ahead/isa/" + path.name]
        assert (
            sha256(Path("isa.sh").read_bytes()).hexdigest()
            == hashes["staging/ahead/isa.sh"]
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
            positions = [
                m.start() for m in re.finditer("ds_add_u32 .*offset:10240", body)
            ]
            if stage == "ragged":
                sigs.add(fingerprint)
                extra = ["", ""]
            else:
                assert meta[1:] == [61, 0]
                span = body[positions[0] : positions[-1]]
                extra = [len(positions), span.count("global_load_")]
            writer.writerow([name, stage, *meta, fingerprint, *extra])
assert len(sigs) == 1
