"""Create and dry-run standalone device patches. Test harnesses stay unchanged."""

import difflib
from pathlib import Path
import subprocess
from report import edges

folder = Path("patches")
folder.mkdir(exist_ok=True)


def target(text):
    return text[text.index("#include") : text.index("template<class T> T* upload")]


def emit(path, child, stem):
    old = path.read_text()
    new = old.replace(target(old), target(Path("src", child + ".cu").read_text()))
    diff = "".join(
        difflib.unified_diff(
            old.splitlines(True),
            new.splitlines(True),
            "a/" + path.name,
            "b/" + path.name,
        )
    )
    result = subprocess.run(
        ["patch", "-s", "-o", "-", str(path)],
        input=diff,
        text=True,
        capture_output=True,
        check=True,
    )
    assert diff and result.stdout == new
    (folder / (stem + ".diff")).write_text(diff)


q = Path("../topk-v2/trial/q09.cu")
for variant, original in [("q09", q), ("r22", Path("../topk-v2/restore/r22.cu"))]:
    assert target(original.read_text()) == target(
        Path("src", variant + ".cu").read_text()
    )
for path in sorted(Path("src").glob("s*.cu")):
    emit(q, path.stem, path.stem)
for parent, child in [
    ("s11", "s19"),
    ("s11", "s21"),
    ("s11", "s23"),
    ("s11", "s24"),
    ("s16", "s29"),
    ("s11", "s33"),
    ("s11", "s34"),
    ("s33", "s34"),
    ("s29", "s32"),
    ("s34", "s36"),
    ("s11", "s36"),
    ("s33", "s35"),
    ("s36", "s39"),
    ("s36", "s40"),
    ("s36", "s41"),
    ("s36", "s42"),
    ("s36", "s43"),
    ("s36", "s44"),
    ("s36", "s45"),
    ("s36", "s46"),
    ("s39", "s47"),
    ("s40", "s48"),
    ("s40", "s49"),
    ("s40", "s50"),
    ("s40", "s51"),
    ("s40", "s52"),
    ("s40", "s53"),
    ("s40", "s54"),
    ("s40", "s55"),
    ("s40", "s56"),
    ("s40", "s57"),
    ("s40", "s58"),
    ("s58", "s59"),
    ("s59", "s60"),
    ("s59", "s61"),
    ("s59", "s62"),
    ("s52", "s61"),
    ("s57", "s60"),
    ("s60", "s63"),
    ("s60", "s64"),
    ("s60", "s65"),
    ("s65", "s66"),
    ("s63", "s66"),
    ("s52", "s66"),
    ("s40", "s66"),
    ("s60", "s66"),
]:
    emit(Path("src", parent + ".cu"), child, parent + "-" + child)


# Provide a harness-free diff for every pair in the report route.
for child, (_, parent, _, _) in edges.items():
    if parent != "q09":
        emit(Path("src", parent + ".cu"), child, parent + "-" + child)
