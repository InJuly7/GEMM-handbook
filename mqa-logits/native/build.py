"""Emit a paired native/demo benchmark from the existing HIP check and timing loops."""

import subprocess
import sys

# ids 1..10. First is only the full reference. P is capped at the chunk count.
configs = [
    (1, 0),
    (2, 0),
    (3, 128),
    (3, 0),
    (4, 0),
    (12, 0),
    (3, 256),
    (2, 128),
    (3, 64),
    (2, 32),
]
s = subprocess.check_output([sys.executable, "tools/build.py"], text=True)
s = "#define HIP_ENABLE_WARP_SYNC_BUILTINS\n" + s


def symbol(group, i):
    rows, p = configs[i - 1]
    return f"{group}{i:02d}::" + (
        f"paged_mqa_logits_grouped_native_fp8_kernel<6,{rows}>" if p else "kernel"
    )


def replace(start, end, content):
    global s
    a = s.index(start)
    s = s[:a] + content + s[s.index(end, a) :]


replace(
    "namespace mqa01",
    "using mqa12",
    "".join(
        f'namespace {group}{i:02d} {{\n#include "demos/{("native" if p else "v" + str(rows))}.cpp"\n}}\n'
        for group in ("mqa", "warm")
        for i, (rows, p) in enumerate(configs, 1)
    ),
)
s = s.replace("mqa12::", "mqa06::")
replace(
    "    auto grid",
    "        switch (id)",
    """
    const int cap[] = {0,0,0,128,0,0,0,256,128,64,32};
    auto threads = [&](int v){return cap[v] ? 256 : 64;};
    auto shared = [&](int v){return cap[v] ? 16384 : 0;};
    auto count = [&](int v){
        int chunks = (pages+3)/4;
        return !cap[v] ? persistent : cap[v]<chunks ? cap[v] : chunks;
    };
    auto grid = [&](int v){
        int rows = v==2 ? 1 : (cap[v] && v!=8 && v!=10 ? 3 : 2);
        return v==1 ? queries*pages : (queries/rows)*count(v);
    };
    auto launch = [&](int id) {
        int v=abs(id), blocks=grid(v);
""",
)
replace(
    "        case 1:",
    "        default:",
    "".join(
        f"        case {sign * i}: {symbol(group, i)}<<<blocks, threads(v), shared(v)>>>(dq, dk, page_bytes, dw, seq, pages, dlens, dout, dtable, dmask, count(v)); break;\n"
        for group, sign in [("mqa", 1), ("warm", -1)]
        for i in range(1, 11)
    ),
)
replace(
    "        reinterpret_cast<const void*>(mqa01",
    "    };",
    "".join(
        f"        reinterpret_cast<const void*>({symbol('mqa', i)}),\n"
        for i in range(1, 11)
    ),
)
s = (
    s.replace("v<=12", "v<=10")
    .replace("kernels[v], 64, 0", "kernels[v], threads(v), shared(v)")
    .replace("block=64", "block=%d")
    .replace(
        "grid(v), a.numRegs, a.sharedSizeBytes",
        "grid(v), threads(v), a.numRegs, a.sharedSizeBytes + shared(v)",
    )
)
s = (
    s.replace("for (int v=1; v<=10; ++v)", "for (int v=2; v<=10; ++v)")
    .replace("n=1; n<=12", "n=2; n<=10")
    .replace("13-n", "12-n")
)
assert "v=1; v<=10; v++" in s
# The profiler filters by substring "mqa". Keep it out of the warm-up symbols.
name = "paged_mqa_logits_grouped_native_fp8_kernel"
s = s.replace("namespace warm01", f"#define {name} warm_fp8\nnamespace warm01")
s = s.replace("using mqa06::check", f"#undef {name}\nusing mqa06::check")
for i in range(1, 11):
    s = s.replace(f"warm{i:02d}::{name}", f"warm{i:02d}::warm_fp8")
print(s)
