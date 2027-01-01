"""Audit the dense CUDA paths without importing Humming or its build system."""
import re

HEADERS = {
    "cuda.h", "cuda_runtime.h", "cuda_fp16.h", "cublas_v2.h", "algorithm",
    "cmath", "cstdint", "cstdio", "cstdlib", "cstring", "vector",
}

SQUARE = {"square-ss": "ss", "square-store": "wg-store", "square-permute": "permute",
          "square-k": "work", "square-group": "raster", "square-wait": "split-wait"}


def dimensions(code):
    matches = re.search(r"BM = (\d+), BN = (\d+), WN = (\d+), Grid = (\d+)", code)
    if not matches:
        raise ValueError("missing CTA, warp or grid dimensions")
    return tuple(map(int, matches.groups()))


def features(code):
    bm, bn, wn, grid = dimensions(code)
    stages, threads, math = map(int, re.search(
        r"Stages = (\d+), Threads = (\d+), MathThreads = (\d+)", code).groups())
    if (bm, bn) not in ((128, 128), (64, 256)) or wn not in (32, 64) or grid not in (78, 156, 2048):
        raise ValueError("unexpected dense tile")
    if math != bm * bn * 32 // (64 * wn) or stages not in (2, 3):
        raise ValueError("inconsistent pipeline or warp partition")
    flags = {
        "flat-b": "dst[((k / 8) * N + n) * 8 + k % 8] = src[i];" in code,
        "stages": stages == 3,
        "unroll-consumer": "ConsumerUnroll = 3;" in code,
        "persistent": grid != 2048,
        "cta": (bm, bn) == (64, 256),
        "warp": wn == 64,
        "ss": "WGMMA_M64N64K16_F16F16F16(reg[j]" in code,
        "work": "while (scheduler.next())" in code,
        "storage": "OutputOffset = 1024;" in code,
        "advance": "b_ptr += 4 * 8192;" in code or "TMA_LOAD_5D(dst +" in code,
        "permute": "unsigned mapped =" in code or "TMA_LOAD_5D(dst +" in code,
        "mbar": "MBARRIER_INIT(ready(s)" in code,
        "tma-a": "TMA_LOAD_2D(dst, &mapA" in code or "TMA_LOAD_3D(dst, &mapA" in code,
        "prefetch-a": "TMA_PREFETCH_2D(&mapA" in code or "TMA_PREFETCH_3D(&mapA" in code,
        "tma-b": "TMA_LOAD_5D(dst +" in code,
        "tma-scale": "TMA_LOAD_4D(base, &mapS" in code,
        "prefetch-scale": "TMA_PREFETCH_4D(&mapS" in code,
        "tma-c": "TMA_STORE_3D(&mapC" in code,
        "roles": threads > math,
        "unroll-producer": bool(re.search(r"#pragma unroll 3\s+for [^\n]+produce_stage", code)),
        "budget": "SETMAXNREG_INC(232)" in code,
        "raster": "GroupM =" in code,
        "reduce": "TMA_REDUCE_ADD_3D(&mapC" in code,
        "wg-store": "BAR_SYNC(wg + 1" in code,
        "split-wait": "mma.issue(stage_addr(stage), k16, warp);\n                if (k16" in code,
        "no-a-xor": "TMA_LOAD_3D(dst, &mapA" in code,
        "no-c-xor": "BM, BN / 64},\n                      CU_TENSOR_MAP_SWIZZLE_NONE" in code,
        "early_scale": "if (step == 0) load_channel();" in code,
        "grid78": grid == 78,
        "bounds": "__launch_bounds__(Threads)" in code,
    }
    if flags["roles"] != ("SETMAXNREG_DEC(" in code) or flags["budget"] != ("SETMAXNREG_DEC(24)" in code):
        raise ValueError("warpgroup roles and register budgets disagree")
    if flags["flat-b"] == ("const unsigned src = col * 1024 + k;" in code):
        raise ValueError("B packing and GEMM disagree")
    if flags["work"] != ("LD_ACQUIRE_GPU(state, lock)" in code) or (
            flags["work"] and not flags["reduce"] and "atomicAdd(" not in code):
        raise ValueError("incomplete Stream-K protocol")
    if flags["ss"] and (stages != 3 or bn // wn % 4):
        raise ValueError("incomplete WGMMA stage or warpgroup")
    return {key for key, value in flags.items() if value}


def kernel_name(src):
    """Keep the profiler symbol searchable by the source file's strategy."""
    return f"gemm_fp16_{src.stem}"


def verify_source(src):
    code = src.read_text()
    includes = re.findall(r"^\s*#\s*include\b[ \t]*(.*)$", code, re.M)
    if not includes or any(h not in {f"<{x}>" for x in HEADERS} for h in includes):
        raise ValueError(f"non-SDK dependency in {src}")
    if any(x in code for x in (" -I", "HUMMING_", "KernelContext", "TuningConfig")):
        raise ValueError(f"stale template or build dependency in {src}")
    entry = kernel_name(src)
    for symbol in ("int main(", f"void {entry}(", "cublasGemmEx(", "cudaEventElapsedTime(", "validate(",
                   f"cudaFuncSetAttribute({entry},", f"{entry}<<<Grid, Threads, Smem>>>", src.name,
                   "SPDX-License-Identifier:", "2c3631b", "Apache-2.0", "GPL-3.0"):
        if symbol not in code:
            raise ValueError(f"{src} missing {symbol}")
    # A PTX statement must be inside a named macro, including continuations.
    for line in code.replace("\\\n", " ").splitlines():
        if re.search(r"\b(?:asm|__asm(?:__)?)\b", line) and not re.match(r"^#define [A-Z0-9_]+\(", line):
            raise ValueError(f"unwrapped PTX in {src}")
    required = {
        "mma.sync.aligned.m16n8k16": "HMMA16816",
        "wgmma.mma_async.sync.aligned": "WGMMA_M64N64K16_F16F16F16",
        "cp.async.commit_group": "CP_ASYNC_COMMIT_GROUP",
        "cp.async.wait_group": "CP_ASYNC_WAIT_GROUP",
        "wgmma.fence.sync.aligned": "WGMMA_FENCE",
        "wgmma.commit_group.sync.aligned": "WGMMA_COMMIT_GROUP",
        "wgmma.wait_group.sync.aligned": "WGMMA_WAIT_GROUP",
        "cp.async.cg.shared.global": "CP_ASYNC_CG",
        "cp.async.bulk.commit_group": "CP_ASYNC_BULK_COMMIT_GROUP",
        "cp.async.bulk.wait_group": "CP_ASYNC_BULK_WAIT_GROUP",
        "ldmatrix.sync.aligned.m8n8.x4": "LDMATRIX_X4",
        "ldmatrix.sync.aligned.m8n8.x2": "LDMATRIX_X2",
    }
    for instruction, macro in required.items():
        if instruction in code and (f"#define {macro}(" not in code or code.count(macro + "(") < 2):
            raise ValueError(f"{src} must use {macro}")
    return features(code)


def verify_sources(files, plan):
    states = {}
    for n, row in plan.items():
        state = verify_source(files[n])
        parent = row["parent"]
        point = row["point"].removeprefix("control-")
        expected = SQUARE.get(point, point)
        before = states[parent] if parent != "-" else set()
        # A second warpgroup on narrow WGMMA CTAs requires its own output region.
        changed = state ^ before
        changes = {expected} if parent != "-" else set()
        if n == "c02_no_wide":
            changes.add("wg-store")
        if changed != changes:
            raise ValueError(f"{n}: expected {point}, actual delta {changed}")
        states[n] = state


def verify_product(src, sass):
    flags = features(src.read_text())
    entry = kernel_name(src)
    target, = (s for s in sass.split("Function : ") if s.startswith(f"_Z{len(entry)}{entry}"))
    checks = {
        "HGMMA.": "ss" in flags, "HMMA.": "ss" not in flags,
        "LDGSTS.": "tma-scale" not in flags, "UTMALDG.": "tma-a" in flags,
        "UTMASTG.": "tma-c" in flags, "UTMAREDG.": "reduce" in flags,
        "UTMAPF.": "prefetch-a" in flags, "USETMAXREG.": "roles" in flags,
        "ATOM.E.ADD.F16x2": "work" in flags and "reduce" not in flags,
    }
    for op, required in checks.items():
        if (op in target) != required:
            raise ValueError(f"{src}: unexpected SASS for {op}")
    if "roles" in flags:
        dec, inc = ("0x18", "0xe8") if "budget" in flags else ("0x80", "0x80")
        if target.count("USETMAXREG.") != 2 or not all(
                re.search("USETMAXREG[.]" + op + r"[^;]*" + value + r"\s*;", target)
                for op, value in (("DEALLOC", dec), ("TRY_ALLOC", inc))):
            raise ValueError(f"{src}: register budgets not emitted")
