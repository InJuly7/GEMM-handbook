"""Combine two disjoint edits relative to bs3."""

from pathlib import Path

src = Path("../src")


def pieces(name):
    text = (src / (name + ".cu")).read_text()
    marker = "    const auto partial="
    anchor = "      bins_here[j]=smem.edge[tx*items+j];"
    assert text.count(anchor) == 1 and text.find(marker, text.index(anchor)) > 0
    left, right = text.split(anchor)
    return left, anchor + right


base, tail = pieces("bs3")
wide, end = pieces("ca5")
generic, fallback = pieces("cc3")
assert base.splitlines()[3:] == generic.splitlines()[3:] and end == tail
out = wide.replace("ca5.cu", "g24.cu").replace(
    "ca5 | bv0 explicit int32x4 on aligned output",
    "g24 | ca5 compressed cache plus cc3 generic repair",
)
(src / "g24.cu").write_text(out + fallback)
