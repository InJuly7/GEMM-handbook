"""Bind pre-extraction captures to the reviewed CUDA files and shared drivers."""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("driver_manifest.json")
SIGNATURE = "2697daf4c4136cb0057ee4109fa5cf1fcbd4cb5f8c4f15001033540ef9d8ba19"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_manifest(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SIGNATURE:
        raise ValueError("changed FP16 driver migration evidence")
    return json.loads(raw)


INDEX = read_manifest(MANIFEST)


def dependencies(src):
    """Input files of the benchmark, in the same order as run.sh."""
    if "legacy" in src.parts and "standalone" in src.parts:
        return ["experiments/src/legacy/cooperative.hpp"]
    headers = ["benchmark.hpp"]
    if "#define FP16_PACKED_ARGS " in src.read_text():
        headers.append("packed.hpp")
    return headers


def headers(src):
    return {key: digest(ROOT / key) for key in dependencies(src)}


def check_headers(src, measured):
    if headers(src) != measured:
        raise ValueError(f"driver hash mismatch: {src}")


def check_capture(src, lines):
    expected = dependencies(src)
    if len(lines) != 1 + len(expected):
        raise ValueError(f"missing benchmark dependency: {src}")
    value, path = lines[0].split(maxsplit=1)
    if value != digest(src) or Path(path).resolve() != src.resolve():
        raise ValueError(f"unexpected source: {src}")
    measured = {}
    for line, key in zip(lines[1:], expected, strict=True):
        value, path = line.split(maxsplit=1)
        if Path(path).resolve() != ROOT / key:
            raise ValueError(f"unexpected driver path: {path}")
        measured[key] = value
    check_headers(src, measured)
    return measured


def verify_layout(src):
    text = src.read_text()
    includes = re.findall(r'^\s*#\s*include\b[ \t]*(.*)$', text, re.M)
    local = [h for h in includes if not re.fullmatch(r"<[\w.]+(?:/[\w.]+)*>", h)]
    expected = "../benchmark.hpp" if src.parent.name == "mainline" else "../../../benchmark.hpp"
    if (local != [f'"{expected}"'] or "int main(" in text or "void benchmark(" in text or
            (src.parent / expected).resolve() != ROOT / "benchmark.hpp"):
        raise ValueError(f"unexpected driver include in {src}")
    entry = re.search(r"^#define FP16_KERNEL (\w+)$", text, re.M)
    if not entry or text.count("__global__") != 1 or not re.search(
            rf"^// {entry[1]}<<<[^\n]+;", text, re.M):
        raise ValueError(f"missing GEMM or launch example: {src}")
    intro = text.split("__global__", 1)[0]
    for key in ("M=4096, N=8192, K=8192", "A[M,K]", "B[K,N]", "C[M,N]", "FP16", "grid(", "block(", "warp"):
        if key not in intro:
            raise ValueError(f"missing {key} in GEMM launch notes: {src}")
    return entry[1]


def verified(src):
    # A changed header invalidates the old capture even if the .cu did not change.
    path = src.resolve().relative_to(ROOT).as_posix()
    group = "patches" if src.suffix == ".patch" else "sources"
    row = INDEX[group].get(path)
    if not row or digest(src) != row["current"]:
        raise ValueError(f"source hash mismatch: {src}")
    keys = ["benchmark.hpp"] if group == "patches" else dependencies(src)
    check = INDEX["headers"]
    for key in keys:
        if digest(ROOT / key) != check[key]:
            raise ValueError(f"driver hash mismatch: {key}")
    return row


def require_archive(src, measured):
    row = verified(src)
    if measured not in (row["before"], row.get("metadata", "")) or not measured:
        raise ValueError(f"archived source mismatch: {src}")


def matches_legacy(src, measured):
    if digest(src) == measured:
        return True
    if src.resolve().relative_to(ROOT).as_posix() not in INDEX["sources"]:
        return False
    row = verified(src)
    return measured in (row["before"], row.get("metadata"))
