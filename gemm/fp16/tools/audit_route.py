"""Count independent source changes on each retained edge, including repeated IDs."""
import json
from pathlib import Path

from leet_lineage import features
from standalone import features as humming_features, kernel_name
from lineage import BATCHES, HISTORY, MAINLINE, NEW, PLAN, ROUTE, SWITCH, path_for

HANDBOOK = Path("third-party/kernel-opt-handbook")


def verify_route(catalog=False):
    mapping = {row["point"]: row["strategy"] for t in BATCHES for n, row in PLAN[t].items() if n in HISTORY}
    refs = {}
    if catalog:
        book = json.loads((HANDBOOK / "curriculum.json").read_text())
        refs = {r["id"]: HANDBOOK / r["path"] for r in book["lessons"] if r.get("path")}
    retained = [n for t in BATCHES for n, row in PLAN[t].items() if row["group"] == "mainline"]
    if [k for k in MAINLINE if k not in NEW] != retained:
        raise ValueError("original order or retained sources changed")
    previous = "-"
    seen = {"-": set()}
    for n, src in MAINLINE.items():
        spec = ROUTE[n]
        batch, base = spec["batch"], spec["base"]
        text = src.read_text()
        if previous != base or (n in HISTORY and n not in PLAN[batch]):
            raise ValueError(f"{n}: expected previous mainline kernel {previous}")
        if src.stem[0].isdigit() or text.splitlines()[1].split()[1] != n:
            raise ValueError(f"{src}: semantic filename or capture ID mismatch")
        current = features(text) if batch == "leet" else humming_features(text)
        points = spec["points"]
        switch = (base, n) == SWITCH
        if switch:
            if (spec.get("kind") != "implementation-switch" or points or spec["strategies"]
                    or current or ROUTE[base]["batch"] != "leet" or batch != "humming"):
                raise ValueError("invalid implementation switch")
        elif spec.get("kind") or (base != "-" and ROUTE[base]["batch"] != batch):
            raise ValueError(f"unexpected implementation switch: {base} -> {n}")
        elif (not seen[base] <= current or set(points) != current - seen[base]
                or len(set(points)) != len(points) or len(points) > 3 or bool(points) != (base != "-")):
            raise ValueError(f"{base} -> {n}: invalid optimization points {current ^ seen[base]}")
        ids = [mapping[k] for k in points]
        if ids != spec["strategies"]:
            raise ValueError(f"{n}: wrong strategy attribution")
        if catalog and any(k not in refs or not refs[k].is_file() for k in ids):
            raise ValueError(f"{n}: missing handbook example")
        if n == "wgmma_wide":
            control = path_for(batch, "c01_no_grid")
            expected = control.read_text().replace(kernel_name(control), kernel_name(src))
            if text.splitlines()[5:] != expected.splitlines()[5:]:
                raise ValueError("wide WGMMA differs from the measured c01 control")
        previous = n
        seen[n] = current
    if next(iter(MAINLINE)) != "p00_thread4" or previous != "m08_stream":
        raise ValueError("changed endpoints")
    return refs


if __name__ == "__main__":
    verify_route(catalog=True)
    for name, src in MAINLINE.items():
        step = ROUTE[name]
        base = MAINLINE[step["base"]].stem if step["base"] != "-" else "-"
        print(base, "->", src.stem, step.get("kind", len(step["points"])), *step["strategies"])
