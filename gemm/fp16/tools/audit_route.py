"""Count independent source changes on each retained edge, including repeated IDs."""
import json
from pathlib import Path

from leet_lineage import features, without_comments
from lineage import BATCHES, HISTORY, MAINLINE, NEW, PLAN, ROUTE

HANDBOOK = Path("third-party/kernel-opt-handbook")


def verify_route(catalog=False):
    mapping = {row["point"]: row["strategy"] for t in BATCHES for n, row in PLAN[t].items() if n in HISTORY}
    mapping.update({"limit": "register-budget", "panel-b": "smem-swizzle", "wgmma-ss": "tensor-core-dispatch"})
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
        if spec.get("kind") or batch not in ("leet", "native"):
            raise ValueError(f"invalid route step: {n}")
        if batch == "native":
            # SS consumes both fragments directly. The old explicit warp loads
            # and A lookahead cannot be toggled independently on this path.
            current = set(seen["p15_next_a"])
            text = without_comments(text)
            required = ("CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_A)), ld_gmem_A, 16);",
                        "CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_B)), ld_gmem_B, 16);", "constexpr int STAGES = 2;", "warp / 4",
                        "WGMMA_M64N128K16_F16F16F16(acc,", "k * 64 + ((n % 64) ^",
                        "st_smem_A_c = ld_gmem_A_c ^ ((st_smem_A_r & 4) << 1);",
                        "desc_A = (3ull << 62) | (16ull << 32) | (ld_smem_A >> 4);",
                        "desc_B = (1ull << 62) | (64ull << 32) | (128ull << 16) | (ld_smem_B >> 4);",
                        "WGMMA_WAIT_GROUP(0);")
            if any(k not in text for k in required) or "pack_b(" in text:
                raise ValueError(f"{n}: expected native SS path")
            current.update(("panel-b", "wgmma-ss"))
            if "tile += gridDim.x" in text and "dim3 grid(312);" in text.split("int main(")[-1]:
                current.add("persistent")
            if "constexpr int Grid = 312, Full = Grid * 6;" in text and "ARRIVE_LAST(old, counts" in text and "TailWorkspace<Tail, Slots>" in text:
                current.update(("persistent", "work"))
            if "__launch_bounds__(256, 4)" in text:
                current.add("limit")
        else:
            current = features(text)
        points = spec["points"]
        if (not seen[base] <= current or set(points) != current - seen[base]
                or len(set(points)) != len(points) or len(points) > 3 or bool(points) != (base != "-")):
            raise ValueError(f"{base} -> {n}: invalid optimization points {current ^ seen[base]}")
        ids = [mapping[k] for k in points]
        if ids != spec["strategies"]:
            raise ValueError(f"{n}: wrong strategy attribution")
        if catalog and any(k not in refs or not refs[k].is_file() for k in ids):
            raise ValueError(f"{n}: missing handbook example")
        previous = n
        seen[n] = current
    if next(iter(MAINLINE)) != "p00_thread4" or previous != "stream_64":
        raise ValueError("changed endpoints")
    return refs


if __name__ == "__main__":
    verify_route(catalog=True)
    for name, src in MAINLINE.items():
        step = ROUTE[name]
        base = MAINLINE[step["base"]].stem if step["base"] != "-" else "-"
        print(base, "->", src.stem, len(step["points"]), *step["strategies"])
