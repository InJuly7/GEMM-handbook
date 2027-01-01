"""Historical negative control, never used to generate the current route."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from check import TAGS, read_trial
from lineage import BASE, HISTORY, FAILED_PREPACK
from report import FIELDS, sass
from standalone_report import ROWS, capture, evaluate, Edge

PATH = BASE / "experiments/report/mainline/transition.json"
SIGNATURE = "3cb32fb4cf5a575bc0fabe994bdfa959366cd81fc3658208b99b8043a1b41721"
SEEDS = (("0x12345678u", "0x51ab03f7u"), ("0x9abcdef0u", "0xc26ed941u"))
BATCHES = ("primary", "confirm")


def source(n, batch):
    text = HISTORY[n].read_text()
    for old, new in SEEDS:
        if text.count(old) != 1:
            raise ValueError(f"unexpected input generator: {n}")
        if batch == "confirm":
            text = text.replace(old, new)
    return text.encode()


def collect(directory):
    """Verify order, device, source, validation and SASS before reading batch means."""
    data = {"order": {}, "entries": {n: {"runs": {}, "compiled": {}} for n in FAILED_PREPACK}}
    for batch in BATCHES:
        folder = directory / batch
        gpu = (folder / "gpu.csv").read_text().strip()
        if not gpu or data.setdefault("device", gpu) != gpu:
            raise ValueError("inconsistent GPU")
        order = [f"{tag} {HISTORY[n].stem}" for tag in TAGS
                 for n in (FAILED_PREPACK[::-1] if tag.endswith("rev") else FAILED_PREPACK)]
        if (folder / "order.log").read_text().splitlines() != order:
            raise ValueError(f"invalid order in {batch}")
        data["order"][batch] = list(FAILED_PREPACK)
        for n in FAILED_PREPACK:
            src = HISTORY[n]
            path = folder / src.stem
            body = (path / src.name).read_bytes()
            digest = sha256(body).hexdigest()
            if body != source(n, batch) or digest != (path / "source.sha").read_text().split()[0]:
                raise ValueError(f"unexpected source for {n} in {batch}")
            row = data["entries"][n]
            words = sass(path / "sass.gz")[1]
            code = sha256("".join(words).encode()).hexdigest()
            if not words or row.setdefault("sass", code) != code:
                raise ValueError(f"target instructions changed for {n}")
            row["compiled"][batch] = digest
            row["runs"][batch] = {t: read_trial(path / f"{t}.log") for t in TAGS}
    return data


def read_pair(path=PATH):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SIGNATURE:
        raise ValueError("changed negative control measurements")
    data = json.loads(raw)
    for n, row in data["entries"].items():
        for batch in BATCHES:
            if sha256(source(n, batch)).hexdigest() != row["compiled"][batch]:
                raise ValueError(f"changed paired source: {n}")
    if data["entries"][FAILED_PREPACK[1]]["sass"] != ROWS[FAILED_PREPACK[1]]["sass"]:
        raise ValueError("standalone NCU target differs from transition")
    return data


def summarize(data):
    return [evaluate(batch, *FAILED_PREPACK, data=data) for batch in BATCHES]


class FailedPrepack(Edge):
    """Use fresh paired times, retaining only NCU counters from matching targets."""

    def __init__(self):
        from mainline_report import FLOP, LABELS, metric
        data = read_pair()
        x, y = FAILED_PREPACK
        self.batch = "primary"
        (self.results, first), (self.confirmation, second) = summarize(data)
        self.g = float(self.results["uniform"][2])
        self.speed = 1 / (1 - self.g)
        self.fresh = {"G": f"{float(self.confirmation['uniform'][2]):+.5%}"}
        self.passed = all(s.startswith("主测提速") for s in (first, second))
        self.status = "归档对照, " + ("两轮通过" if self.passed else "未通过性能准入")
        samples = data["entries"][x]["runs"][self.batch]
        us = median(v * 1000 for tag in TAGS[:2] for v in samples[tag]["uniform"]["ms"])
        raw = data["baseline_counters"]
        self.a = SimpleNamespace(name=x, src=HISTORY[x], us=us, tf=FLOP/us/1e6,
                                 bw=sum(raw[f"dram__bytes_{op}.sum.per_second"] for op in ("read", "write")) / 1e9,
                                 values={k: metric(raw, k) for k in LABELS})
        self.b = capture(y)
        self.b.runs = data["entries"][y]["runs"][self.batch]
        self.b.compute()


def attach_baseline(data, archive):
    folder = archive / "leet"
    n = FAILED_PREPACK[0]
    words = sass(folder / n / "sass.gz")[1]
    if sha256("".join(words).encode()).hexdigest() != data["entries"][n]["sass"]:
        raise ValueError("next_a NCU target differs from transition")
    keys = {key for _, names, _ in FIELDS.values() for key in names.split()}
    keys.update(["dram__bytes_read.sum.per_second", "dram__bytes_write.sum.per_second"])
    raw = json.loads((folder / f"kda/metrics_all_{n}.json").read_text())
    data["baseline_counters"] = {r["name"]: r["value"] for r in raw if r["name"] in keys}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--archive", type=Path, help="include the verified LeetCUDA NCU baseline")
    args = parser.parse_args()
    data = collect(args.directory)
    if args.archive:
        attach_baseline(data, args.archive)
    dest = args.directory / "transition.json"
    dest.write_text(json.dumps(data, indent=2) + "\n")
    print(dest, sha256(dest.read_bytes()).hexdigest())
    for batch, (results, verdict) in zip(BATCHES, summarize(data)):
        print(batch, verdict)
        for case, (times, gains, g, noise, _) in results.items():
            print(case, *(f"{float(x):.3f}" for x in times),
                  f"G={float(g):+.5%} speed={1/(1-float(g)):.5f}x N={float(noise):.5%}")
