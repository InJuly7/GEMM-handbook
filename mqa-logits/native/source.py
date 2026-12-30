"""Check the native demo against the original standalone reference manifest."""

import hashlib
import json
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
old = (root.parent / "mqa-130/clean.hip").read_text()
src = old[old.index("template <int kGroupedRows, int kRowsPerCta") :]
src = src[: src.index("\n}\n") + 3]
ref = '#pragma once\n#include "common.hpp"\nnamespace reference {\n' + src + "\n}\n"
manifest = json.loads((root / "source_manifest.json").read_text())["files"]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tokens(text):
    return re.findall(r"\w+|[^\s]", re.sub(r"//[^\n]*", "", text))


assert digest(ref) == manifest["reference.hpp"]
demo = Path("demos/native.cpp").read_text()
kernel = demo[demo.index("template <int kGroupedRows, int kRowsPerCta") :]
kernel = kernel[: kernel.index("\n}\n") + 3]
assert tokens(src) == tokens(kernel)


def helpers(common):
    return (
        common[common.index("using fp8x8") : common.index("template<bool")]
        + common[common.index("using v4i") : common.index("#define MQA_ARGS")]
    )


suffix = (root / "generate.py").read_text().split('"""')[1]
common = (
    "#pragma once\n"
    + old[: old.index("template <int kGroupedRows, int kRowsPerCta")]
    + suffix
)
assert digest(common) == manifest["common.hpp"]
assert tokens(helpers(common)) == tokens(
    demo[demo.index("using fp8x8") : demo.index("template <int kGroupedRows")]
)
print("reference.hpp (regenerated)", digest(ref))
print("common.hpp", digest(common))
print("native.cpp", digest(demo))
print("kernel token match", len(tokens(src)))
print("helper token match", len(tokens(helpers(common))))
