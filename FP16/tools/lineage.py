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
    return Path("FP16", kind, sub, name + ".cu")


def inventory(track):
    dirs = {"humming": ("humming/mainline", "humming/controls"),
            "experiments": ("humming/experiments",), "leet": ("leet/mainline", "leet/controls"),
            "leet_experiments": ("leet/experiments",)}
    files = {}
    for sub in dirs[track]:
        for src in sorted(Path("FP16", sub).glob("*.cu")):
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
    # Logs carry six decimal places in ms. Recover integer ns before comparing
    # the mean of both ratios, so exactly +0.5% stays inside the closed interval.
    def ns(samples):
        return round(median(samples) * 1000)
    return [1 - Fraction(ns(r["child_us"]), ns(r["parent_us"])) for r in case["rounds"]]


def verify_threshold(plan, edges):
    """Use unrounded uniform-input paired savings. Do not promote an unproven exception."""
    # The LeetCUDA chain retains a slower fragment load and a small overlap
    # delta. Both must be supported by downstream paired reverse ablations.
    if "p15_next_a" in plan:
        for control, parent in (("q05_no_ld_b", "p12_async_a"), ("q06_no_overlap", "p15_next_a"),
                                ("q11_scalar_b", "p15_next_a")):
            if (plan[control]["parent"] != parent or
                    any(max(savings(c)) >= -max(LIMIT, c["noise"]) for c in edges[control].values())):
                raise ValueError(f"insufficient ablation evidence in {control}")
    for n, spec in plan.items():
        if spec["group"] != "mainline" or n not in edges:
            continue
        if abs(mean(savings(edges[n]["uniform"]))) > LIMIT:
            continue
        if "p15_next_a" in plan and n in ("p09_ld_b", "p14_pingpong"):
            continue
        if spec["point"] == "stages":
            header = Path("third-party/humming/humming/include/humming/utils/context.cuh").read_text()
            if ("static_assert(!kUseWgmma || TuningConfig::kNumStages >= 3);" in header
                    and plan["m07_ss"]["group"] == "mainline"):
                continue
        if spec["point"] == "persistent" and plan["c01_no_grid"]["parent"] == "m07_ss":
            # Reverse ablation. Turning off persistence must cost more than 0.5% and noise.
            if all(max(savings(c)) < -max(LIMIT, c["noise"]) for c in edges["c01_no_grid"].values()):
                continue
        raise ValueError(f"{n} is inside ±0.5% without verified synergy")
