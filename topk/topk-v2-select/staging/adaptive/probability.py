"""Probability under uniform sampling without replacement, not an estimate of production frequency."""

from scipy.stats import hypergeom
import numpy as np
from model import sizes


def rates(k):
    draws = hypergeom(8192, k, 256)
    zone = np.arange(32, 64)
    branch = draws.pmf(zone)
    accept = draws.sf(63)
    second = hypergeom(8192 - 256, k - zone, 768)
    # Both secondary layouts choose 768 extra distinct indices.
    probability = accept + np.dot(branch, second.sf(207 - zone))
    assert 0 <= accept <= probability + 1e-12 <= draws.sf(31) + 2e-12 <= 1 + 3e-12
    return [draws.sf(31), accept, draws.sf(39), probability, branch.sum()]


print("| 上沿项数 | bs3、g07 尝试 | g08 尝试 | g12 尝试 | g13、g14 尝试 | 触发补采 |")
print("|---|---:|---:|---:|---:|---:|")
for k in sizes:
    print(f"| {k} | " + " | ".join(f"{x:.4%}" for x in rates(k)) + " |")
