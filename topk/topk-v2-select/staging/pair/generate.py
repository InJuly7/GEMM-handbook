"""Group atomics by packed word. Change only one factor between stages."""

from pathlib import Path

src = Path("../src")
s = (src / "g20.cu").read_text()


def change(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


def emit(n, desc):
    (src / (n + ".cu")).write_text(
        s.replace("g20.cu", n + ".cu").replace(
            "g20 | g18 aligned int32x4 output from ca5", n + " | " + desc
        )
    )


change(
    "votes+=d==hot;",
    "const bool same=(d>>1)==(hot>>1);\n        votes+=uint32_t(same)<<((d&1u)*16);",
)
change("d<4096 && d!=hot", "d<4096 && !same")
change("votes<<((hot&1u)*16)", "votes")
emit("g21", "g20 count both halves of the candidate word locally")
change(
    "guess<4096 && probes[0]==probes[1]",
    "guess<4096 && (guess>>1)==((upper-radix_key(probes[1]))>>1)",
)
emit("g22", "g21 detect equal packed word instead of equal key")
change("__popcll(matches)>=8", "__popcll(matches)>=16")
emit("g23", "g22 require 16 pair matches")
