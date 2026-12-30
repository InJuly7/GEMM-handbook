"""Compare the common code around the Register2/4 region in the archived HCU assembly."""

import csv
import gzip
from hashlib import sha256
from pathlib import Path
import re


def inspect(n):
    with gzip.open(
        (Path("evidence") / ("spread" if n == "d06" else "combo")) / (n + ".s.gz"), "rt"
    ) as f:
        body = (
            f.read()
            .split("; -- Begin function _ZN6sglang18topk_ragged_kernel")[1]
            .split(".section")[0]
        )
    # The >16384 arm clears s[0:1] at the join. Zero vcc then skips
    # Register2/4 at the following conditional branch to the common suffix.
    assert re.search(
        r"s_cmpk_gt_u32 s33, 0x4000.*?s_cbranch_vccz \.LBB1_1079\n", body, re.S
    )
    cut = re.search(
        r"s_mov_b64 s\[0:1\], 0\s+\.LBB1_1079:\s+s_and_b64 vcc, exec, s\[0:1\]\s+s_cbranch_vccz (\.LBB1_\d+)",
        body,
    )
    assert cut
    suffix = cut[1]
    first, snd = body[: cut.end()] + "\n", body[body.index(suffix + ":") :]
    # Preserve registers, instruction order, operands, branch targets and labels.
    # Only block names vary between versions as the omitted code changes length.
    text = first + snd
    labels = re.findall(r"^(\.LBB1_\d+):", text, re.M)
    assert len(labels) == len(set(labels)) and set(
        re.findall(r"\.LBB1_\d+", text)
    ) == set(labels)
    remap = {label: f"BB{k}" for k, label in enumerate(labels)}

    def normalize(line):
        return re.sub(r"\.LBB1_\d+", lambda m: remap[m[0]], line.split(";")[0].strip())

    code = [
        normalize(line)
        for line in text.splitlines()
        if re.match(r"^(?:\t[a-z]|\.LBB1_)", line)
    ]
    assert not any(("s_setpc" in line or "s_swappc" in line) for line in code)
    return dict(
        version=n,
        suffix=suffix,
        instructions=len(code) - len(labels),
        labels=len(labels),
        sha256=sha256("\n".join(code).encode()).hexdigest(),
    )


if __name__ == "__main__":
    rows = [inspect(n) for n in ["ay3", "d01", "d02", "d03", "d04", "d05", "d06"]]
    assert len({r["sha256"] for r in rows}) == 1
    print("matching long paths", len(rows), rows[0])
    with Path("evidence/long_path.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
