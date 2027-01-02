"""Bind pre-extraction captures to the reviewed CUDA files and shared drivers."""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("driver_manifest.json")
SIGNATURE = "63b1e9a52772e79a64aac5adf922ba23276013b348447bc909d5acccb7379f5e"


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
    if '/packed.hpp"' in src.read_text():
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
    prefix = "../" if src.parent.name == "mainline" else "../../../"
    expected = ["benchmark.hpp"]
    if "PackedWorkspace<" in text:
        expected.append("packed.hpp")
    if local != [f'"{prefix}{name}"' for name in expected] or any(
            (src.parent / prefix / key).resolve() != ROOT / key for key in expected):
        raise ValueError(f"unexpected driver include in {src}")
    intro, _, body = text.partition("__global__")
    if (text.count("__global__") != 1 or text.count("int main(") != 1 or
            "int main(" not in body or "FP16_KERNEL" in text or "FP16_PACKED_ARGS" in text
            or any(f'"{prefix}{key}"' not in intro for key in expected)):
        raise ValueError(f"expected top-level driver headers and local main: {src}")
    main = body.split("int main(", 1)[1]
    example = re.search(r"^// (\w+)(<<<.+;)$", intro, re.M)
    launches = re.findall(r"^\s*(\w+)(<<<.+;)$", main, re.M)
    if (not example or launches != [example.groups()] or
            not re.search(r"return benchmark\(argc, argv, \[(?:&ws)?\]\(auto a, auto b, auto c\) \{", main)
            or f"configure_smem({example[1]}, Smem);" not in main):
        raise ValueError(f"missing or inconsistent lambda launch in {src}")
    if "dim3 grid(" in main:
        grid = re.search(r"^// (dim3 grid\(.+;)$", intro, re.M)
        if not grid or grid[1] not in main:
            raise ValueError(f"wrong launch grid: {src}")
    for key in ("M=4096, N=8192, K=8192", "A[M,K]", "B[K,N]", "C[M,N]", "FP16", "grid(", "block(", "warp"):
        if key not in intro:
            raise ValueError(f"missing {key} in GEMM launch notes: {src}")
    return example[1]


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
