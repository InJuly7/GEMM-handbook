"""Keep the ten-library driver fixed and mirror the suffix peak when asked."""

from pathlib import Path

s = Path("moving/standard.cu").read_text()
old = "std::fill(x+n/2, x+n, 1.f);"
assert s.count(old) == 1
Path("consecutive/standard.cu").write_text(
    s.replace(old, 'if (getenv("PREFIX_PEAK")) std::fill(x, x+n/2, 1.f); else ' + old)
)
