"""Generate ten-library Williams rotations from the checked six-library drivers."""

from pathlib import Path

for parent, name in [("empty/timed.cu", "standard"), ("tail/edge.cu", "edges")]:
    src = Path(parent).read_text()
    for old, new in [
        ("ops.size()!=6", "ops.size()!=10"),
        ("rounds%12", "rounds%20"),
        ("slot<6;", "slot<10;"),
        ("step[6]={0,1,5,2,4,3}", "step[10]={0,1,9,2,8,3,7,4,6,5}"),
        ("t%12<6 ? slot : 5-slot])%6;", "t%20<10 ? slot : 9-slot])%10;"),
    ]:
        assert src.count(old) == 1
        src = src.replace(old, new)
    Path("moving/" + name + ".cu").write_text(src)
