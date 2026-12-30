"""Apply the bn1 -> bs1 writeback change to bn4 or the f01 probe control."""

from pathlib import Path


def block(x):
    i = x.index("      auto word=eq|gt;")
    j = x.index("      return;", i)
    return x[i:j]


base = Path("../cross/src/bn1.cu").read_text()
bs1 = Path("src/bs1.cu").read_text()
original = block(base)
start = bs1.index("      auto* indices=smem.edge;")
change = bs1[start : bs1.index("      return;", start)]
assert base.replace(original, change).splitlines()[3:] == bs1.splitlines()[3:]
for parent, name in [("bn4", "g01"), ("f01", "g02")]:
    src = Path("../cross/src", parent + ".cu").read_text()
    assert src.count(original) == 1
    lines = src.replace(original, change).splitlines()
    lines[0] = lines[0].replace(parent, name)
    lines[2] = f"// {name} | {parent} stage logical indices in dead edge storage"
    Path("src", name + ".cu").write_text("\n".join(lines) + "\n")
