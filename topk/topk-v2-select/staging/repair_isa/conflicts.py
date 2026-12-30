"""Link repair PMCs to the ordered libraries and matched timestamp records."""

from pathlib import Path
import csv
from statistics import median
import re

root = Path(__file__).resolve().parent


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


with open(root / "lds.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "series",
            "mode",
            "library",
            "median_us",
            "SQ_LDS_BANK_CONFLICT",
            "SQ_WAIT_INST_LDS",
            "SQ_INSTS_LDS",
            "SQ_INSTS_VMEM_WR",
        ]
    )
    for series in (
        "packed",
        "hot",
        "wide",
        "pair",
        "generic",
        "wave",
        "gate4",
        "four",
        "probe55",
        "ahead",
    ):
        base = root.parent / series
        packets = records(base / "packets.csv")
        modes = list(dict.fromkeys(x["mode"] for x in packets))
        assert len(modes) == 8
        for m in modes:
            folder = base / ("extra" if series == "packed" else "data") / m
            names = re.findall(
                r"^ok ./([a-z0-9]+)\.so ", (folder / "pmc.log").read_text(), re.M
            )
            assert len(set(names)) == len(names) == 4
            assert names == re.findall(
                r"^ok ./([a-z0-9]+)\.so ", (folder / "stamp.log").read_text(), re.M
            )
            counters = records(folder / "metrics.csv")
            assert len(counters) == 8
            for n, row in zip(names, counters[1::2]):
                assert (
                    "topk_repair_kernel" in row["KernelName"] and row["gpu-id"] == "6"
                )
                stamps = [
                    float(x["repair_ns"])
                    for x in packets
                    if x["mode"] == m and x["library"] == n
                ]
                assert len(stamps) == 24
                w.writerow(
                    [
                        series,
                        m,
                        n,
                        f"{median(stamps) / 1000:.2f}",
                        *[
                            int(row[k])
                            for k in (
                                "SQ_LDS_BANK_CONFLICT",
                                "SQ_WAIT_INST_LDS",
                                "SQ_INSTS_LDS",
                                "SQ_INSTS_VMEM_WR",
                            )
                        ],
                    ]
                )
