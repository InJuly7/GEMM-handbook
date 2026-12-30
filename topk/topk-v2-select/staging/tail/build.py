"""Four active prefix endpoints and both quota outcomes. Keep every active value above the plateau."""

from pathlib import Path
import numpy as np
from hashlib import sha256

base = Path("driver.cu").read_text()
old = Path("empty/timed.cu").read_text()
marker = "  hipEvent_t a,b;"
head = base[: base.index(marker)]
head = head.replace("8192,file)!=8192", "12288,file)!=12288")
assert head.count("12288,file)!=12288") == 1
Path("tail/solo.cu").write_text(base.replace("8192,file)!=8192", "12288,file)!=12288"))
Path("tail/edge.cu").write_text(head + old[old.index("  const int phase=getenv") :])
for m, upper in zip("abcdefgh", [8188, 8192, 12284, 12288] * 2):
    high = 2047 if m < "e" else 1536
    fn = Path(f"tail/input-{m}.bin")
    with fn.open("wb") as f:
        for r in range(432):
            count = upper - r % 4
            x = np.full(12288, -1, np.float32)
            x[:count] = np.float32(-1 + 2**-24)
            pos = np.random.default_rng(902314 + r).permutation(count)[:high]
            x[pos] = np.float32(-1 + 2**-12) - np.float32(2**-24) * (
                (np.arange(high) * 37) % 2048
            ).astype(np.float32)
            best = np.r_[np.sort(np.argsort(-x, kind="stable")[:2047]), 32767].astype(
                np.int32
            )
            if r % 2 == 0:
                best += 2**31 - 32768
            f.write(np.int32(r).tobytes() + x.tobytes() + best.tobytes())
    print(m, upper, high, sha256(fn.read_bytes()).hexdigest())
