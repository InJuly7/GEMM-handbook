"""Audit direct deltas in the FP16 performance series and its ablations."""
from fractions import Fraction
from pathlib import Path
import re
from statistics import mean, median

LIMIT = Fraction(1, 200)
TRACKS = ("leet", "leet_experiments", "humming", "experiments")


def path_for(track, name):
    kind = "leet" if track.startswith("leet") else "humming"
    if track.endswith("experiments"):
        sub = "experiments"
    else:
        sub = "mainline" if name.startswith("p" if kind == "leet" else "m") else "controls"
    return Path("gemm/fp16", kind, sub, name + ".cu")


def inventory(track):
    dirs = {"humming": ("humming/mainline", "humming/controls"),
            "experiments": ("humming/experiments",), "leet": ("leet/mainline", "leet/controls"),
            "leet_experiments": ("leet/experiments",)}
    files = {}
    for sub in dirs[track]:
        for src in sorted(Path("gemm/fp16", sub).glob("*.cu")):
            if src != path_for(track, src.stem):
                raise ValueError(f"unexpected source location {src}")
            files[src.stem] = src
    return files


def verify_sources(files, plan):
    """After removing the declared delta, parent and child must agree in the entire TU."""
    fields = {
        "flat-b": ("const unsigned src =", "dst["),
        "stages": ("#define HUMMING_NUM_STAGES ", "static constexpr auto kNumStages ="),
        "unroll-consumer": ("#define HUMMING_CONSUMER_STAGE_UNROLL ", "static constexpr auto kConsumerStageUnroll ="),
        "persistent": ("constexpr int BM =",),
        "cta": ("constexpr int BM =", "#define HUMMING_BLOCK_SHAPE_M ", "#define HUMMING_BLOCK_SHAPE_N "),
        "warp": ("constexpr int BM =", "#define HUMMING_NUM_THREADS ", "#define HUMMING_NUM_MATH_THREADS ",
                 "#define HUMMING_NUM_LOAD_THREADS ", "static constexpr auto kNumThreads =",
                 "static constexpr auto kNumLoadThreads =", "static constexpr auto kNumMathThreads ="),
        "ss": ("#define HUMMING_MMA_TYPE_ID ", "static constexpr auto kMmaType =", "static constexpr auto kMmaTypeId ="),
        "work": ("#define HUMMING_USE_STREAM_K ", "static constexpr auto kUseStreamK =",
                 "constexpr uint32_t num_slice_iters =", "const uint32_t num_slice_iters ="),
    }

    def canonical(s, point):
        if point == "ss":
            s = re.sub(r"template <class Base>\s+struct PlainColumns .*?\n};", "", s, flags=re.S)
            s = re.sub(r"class MmaOpClass \{.*?\n};", "", s, flags=re.S)
            s = re.sub(r"using Ctx = .*?;", "", s, flags=re.S)
        return [line.strip() for line in s.splitlines()
                if line.strip() and not line.strip().startswith(("//", *fields[point]))]

    prev = None
    for n, src in files.items():
        spec = plan[n]
        if spec["group"] != src.parent.name:
            raise ValueError(f"group mismatch {n}")
        if spec["group"] != "mainline":
            continue
        s = src.read_text()
        point = spec["point"]
        if spec["parent"] != (prev or "-"):
            raise ValueError(f"mainline skipped a step at {n}")
        if prev:
            before = files[prev].read_text()
            if canonical(before, point) != canonical(s, point):
                raise ValueError(f"unrelated changes in {n} vs {prev}")
        # A hard-coded feature vector also checks fields sharing the same source line.
        bm, bn, wn, grid = map(int, re.search(r"BM = (\d+), BN = (\d+), WN = (\d+), Grid = (\d+)", s).groups())
        step = int(n[1:3])
        expected = (64, 256) if step >= 5 else (128, 128)
        if (bm, bn) != expected or wn != (64 if step >= 6 else 32) or grid != (156 if step >= 4 else 2048):
            raise ValueError(f"unexpected tiling or scheduling in {n}")
        required = [
            "struct ReadB {", "#define G2SMemoryLoaderB ReadB", "b + src, dst + (slab * BN + n) * 16",
            "kSmemReuseMode = SmemReuseMode::NONE;", "#define HUMMING_SMEM_REUSE_MODE_ID 0",
            "kRasterGroupM = 1u;", "kProducerStageUnroll = 1u;", "kUseWarpSpec = false;",
            f"kNumStages = {3 if step >= 2 else 2}u;", f"kConsumerStageUnroll = {3 if step >= 3 else 1}u;",
            f"kNumThreads = {128 if step >= 6 else 256}u;",
            f"kUseStreamK = {'true' if step >= 8 else 'false'};",
            "const unsigned src = k * 8192 + col;" if step else "const unsigned src = col * 1024 + k;",
            "dst[((k / 8) * N + n) * 8 + k % 8] = src[i];" if step else "dst[n * K + k] = src[i];",
        ]
        if step >= 7:
            required.extend(["kUseWgmmaCpAsyncNPermute = false;", "kUseWgmmaSsNLayout = true;",
                             "using Ctx = PlainColumns<", "wgmma.mma_async.sync.aligned."])
        forbidden = r"cursor|permute_wgmma_ss_row|setmaxnreg|prefetch_|mbarrier|tma_|CUtensorMap|kUseTma\w* = true|HUMMING_USE_TMA\w* 1"
        if any(t not in s for t in required) or re.search(forbidden, s):
            raise ValueError(f"unexpected optimization or missing prerequisite in {n}")
        prev = n


def verify_product(name, sass, spec):
    if spec["group"] != "mainline":
        return
    if re.search(r"\b(?:UTMA\w*|USETMAXREG|MBARRIER\w*)\b", sass) or "LDGSTS." not in sass:
        raise ValueError(f"unexpected memory path in {name}")
    if ("HGMMA." in sass) != (int(name[1:3]) >= 7):
        raise ValueError(f"incorrect tensor path in {name}")
    if ("ATOM.E.ADD.F16x2" in sass) != (spec["point"] == "work"):
        raise ValueError(f"incorrect reduction in {name}")


def savings(case):
    """Keep signed ratios exact through both medians and the paired mean."""
    def middle(samples):
        return median(Fraction(str(x)) for x in samples)
    if len(case["rounds"]) != 2:
        raise ValueError("expected one forward and one reverse round")
    return [1 - middle(r["child_us"]) / middle(r["parent_us"]) for r in case["rounds"]]


def _ablation(plan, edges, control, parent):
    cases = edges.get(control, {})
    spec = plan.get(control, {})
    return (spec.get("parent") == parent and spec.get("group") == "controls"
            and set(cases) == {"integer", "uniform"}
            and all(max(savings(c)) < -max(LIMIT, c["noise"]) for c in cases.values()))


def _dependency(name, plan):
    """Require the actual consumer and the constraint that prevents removing its prerequisite."""
    if name == "p13_slots" and plan.get("p14_pingpong", {}).get("parent") == name:
        code = path_for("leet", "p14_pingpong").read_text()
        # A single slot would let the next copy overwrite the tile still in use.
        return (plan["p14_pingpong"]["group"] == "mainline" and "constexpr int STAGES = 2;" in code
                and "load_tile(i * 32, i % STAGES);\n        compute_tile((i + 1) % STAGES);" in code)
    if name not in ("m02_ring", "m05_cta") or plan.get("m07_ss", {}).get("group") != "mainline":
        return False
    header = Path("third-party/humming/humming/include/humming/utils/context.cuh").read_text()
    consumer = path_for("humming", "m07_ss").read_text()
    if "kMmaType = MmaType::WGMMA;" not in consumer:
        return False
    if name == "m02_ring":
        return ("static_assert(!kUseWgmma || TuningConfig::kNumStages >= 3);" in header
                and "kNumStages = 3u;" in consumer)
    # With warp N=64 the previous CTA N=128 supplies only two of four required warps.
    return ("static_assert(!kUseWgmma || N_WARPS % 4 == 0);" in header
            and "N_WARPS = BlockShape::N / WarpShape::N;" in header
            and "BN = 256, WN = 64" in consumer and "BN = 128," in path_for("humming", "m04_persistent").read_text())


def verify_threshold(plan, edges):
    """Only a signed saving above +0.5% passes without independent evidence."""
    controls = {
        "p09_ld_b": [("q05_no_ld_b", "p12_async_a"), ("q11_scalar_b", "p15_next_a")],
        "p14_pingpong": [("q06_no_overlap", "p15_next_a")],
        "m04_persistent": [("c01_no_grid", "m07_ss")],
    }
    for n, spec in plan.items():
        if spec["group"] != "mainline" or spec.get("parent") == "-":
            continue
        if n not in edges or "uniform" not in edges[n]:
            raise ValueError(f"{n} has no paired target measurements")
        gain = mean(savings(edges[n]["uniform"]))
        if gain > LIMIT:
            cases = edges[n]
            if set(cases) != {"integer", "uniform"} or any(min(savings(c)) <= c["noise"] for c in cases.values()):
                raise ValueError(f"{n} needs stable paired measurements before promotion")
            continue
        if n in controls and all(_ablation(plan, edges, *pair) for pair in controls[n]):
            continue
        if _dependency(n, plan):
            continue
        raise ValueError(f"{n}: {float(gain):+.6%} does not exceed +0.5% and lacks verified synergy or dependency")
