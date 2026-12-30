"""Separate empty launch cost from selection. Bound the grid only with a reuse barrier."""

from pathlib import Path

src = Path("../src")
base = (src / "ci0.cu").read_text()


def emit(text, n, desc):
    lines = text.splitlines(keepends=True)
    lines[0] = lines[0].replace("ci0.cu", n + ".cu")
    lines[2] = f"// {n} | ci0 {desc}\n"
    (src / (n + ".cu")).write_text("".join(lines))


point = "  const uint32_t count = params.overflow[0];"
assert base.count(point) == 1
emit(
    base.replace(point, point + "\n  if (!count) return;"),
    "g34",
    "uniform early exit before reading row markers",
)
tail = "        params.scores + row * params.score_stride + start, out, params.seq_lens[row], params.out_offsets[row], smem);"
assert base.count(tail) == base.count("unsigned blocks = rows;") == 1
for n, m in [("g35", 2), ("g36", 6)]:
    s = base.replace(
        tail,
        tail
        + """
    // A following row can reuse LDS only when all lanes finish consuming this row.
    if (i+gridDim.x < (scan ? rows : count)) __syncthreads();""",
    )
    s = s.replace(
        "unsigned blocks = rows;", f"unsigned blocks = std::min(rows,{m}u*cu);"
    )
    emit(s, n, f"at most {m} repair blocks per CU with shared-memory reuse barrier")
