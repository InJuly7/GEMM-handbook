"""Export a reproducible FP16 experiment with its relative includes intact."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

import driver


def materialize(name, out):
    if name.endswith(".cu"):
        src = Path(name).resolve()
        relative = src.relative_to(driver.ROOT)
        if "legacy" in relative.parts or "tools" in relative.parts:
            raise ValueError("use the legacy build scripts for this target")
        driver.verify_layout(src)
        body = src.read_bytes()
        headers = driver.dependencies(src)
    else:
        matches = [driver.ROOT / key for key in driver.INDEX["patches"] if Path(key).stem == name]
        if len(matches) != 1:
            raise ValueError(f"unknown experiment: {name}")
        patch, = matches
        row = driver.verified(patch)
        first, second = patch.read_text().splitlines()[:2]
        parent = driver.ROOT / "mainline" / Path(first).name
        driver.verified(parent)
        relative = Path("mainline") / f"{name}.cu"
        if second != f"+++ {relative.name}":
            raise ValueError(f"wrong output name: {name}")
        body = subprocess.check_output(["patch", "--batch", "-s", "-o", "-", str(parent)],
                                       input=patch.read_bytes())
        if sha256(body).hexdigest() != row["source"]:
            raise ValueError(f"incorrect patch result: {name}")
        headers = ["benchmark.hpp"]
    files = {out / key: (driver.ROOT / key).read_bytes() for key in headers}
    dest = out / relative
    files[dest] = body
    for path, data in files.items():
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(path)
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="path to a .cu file or patch name without .patch")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(materialize(args.name, args.out))
