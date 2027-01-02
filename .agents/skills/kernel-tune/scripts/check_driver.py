#!/usr/bin/env python3
"""Check GEMM driver boundaries in the working directory or a complete Git tree.

Run at the repository root. This source check complements isolated builds and
runtime checks. It does not evaluate conditional compilation.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess


def git(*args):
    return subprocess.check_output(["git", *args]).decode()


def code(text):
    return re.sub(r"//[^\n]*|/\*.*?\*/", " ", text.replace("\\\n", ""), flags=re.S)


def check_source(path, header, text):
    src = code(text)
    expected = Path(os.path.relpath(header, path.parent)).as_posix()
    includes = list(re.finditer(r'^\s*#\s*include\s*"([^"\n]*benchmark\.hpp)"', src, re.M))
    first = re.search(r"\b(?:__device__|__global__|int\s+main)\b", src)
    if (len(includes) != 1 or includes[0][1] != expected
            or (first and includes[0].start() > first.start())):
        yield f'expected #include "{expected}" before device code'
    if re.search(r"\b(?:cudaEvent\w+|cudaMalloc|cudaFree|cublasCreate)\s*\(", src):
        yield "move benchmark setup and timing to the shared driver"
    parts = re.split(r"\bint\s+main\s*\(", src)
    if len(parts) != 2 or "__global__" not in parts[0]:
        yield "expected a local kernel and one standalone main"
    elif not re.search(r"\bbenchmark\s*(?:<[^;{}]+>)?\s*\(", parts[1]) or "<<<" not in parts[1]:
        yield "main must call benchmark and launch the kernel explicitly"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ref", help="inspect a commit or tree without using working files")
    cli.add_argument("--experiments", action="store_true", help="also check non-legacy experiments/src")
    args = cli.parse_args()
    if args.ref:
        tree = git("rev-parse", "--verify", "--end-of-options", args.ref + "^{tree}").strip()
        files = {Path(p) for p in git("ls-tree", "-r", "-z", "--name-only", tree, "gemm").split("\0") if p}
    else:
        files = {p for p in Path("gemm").rglob("*") if p.is_file()}

    def read(path):
        return git("show", f"{tree}:{path.as_posix()}") if args.ref else path.read_text()

    chapters = sorted({Path("gemm") / p.parts[1] for p in files
                       if len(p.parts) >= 4 and p.parts[2] == "mainline"})
    if not chapters:
        cli.error("no gemm/<chapter>/mainline found")
    errors = []
    for chapter in chapters:
        header = chapter / "benchmark.hpp"
        if header not in files or not re.search(r"\bint\s+benchmark\s*\(", code(read(header))):
            errors.append(f"{header}: missing shared benchmark driver")
        sources = [p for p in files if p.is_relative_to(chapter / "mainline") and p.suffix == ".cu"]
        if not sources:
            errors.append(f"{chapter}/mainline: no standalone CUDA sources")
        if args.experiments:
            exp = chapter / "experiments/src"
            sources.extend(p for p in files if p.is_relative_to(exp) and p.suffix == ".cu"
                           and not p.is_relative_to(exp / "legacy"))
        for path in sorted(sources):
            errors.extend(f"{path}: {error}" for error in check_source(path, header, read(path)))
        print(f"{chapter}: checked {len(sources)} CUDA sources")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
