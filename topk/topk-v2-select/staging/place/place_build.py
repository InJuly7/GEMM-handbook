"""Generate diagnostic-only address controls with an uncalled padding function."""

from pathlib import Path

src = Path("src/ck5.cu").read_text()
at = src.index("using namespace sglang;")
for i in range(1, 5):
    pad = r"""
// Uncalled and outside both kernels. Check final symbol offsets and
// machine code in every library rather than trusting instruction counts.
__device__ __attribute__((used,noinline)) void placement_padding() {
    asm volatile(".rept COUNT\n s_nop 0\n.endr");
}
""".replace("COUNT", str(64 * i - 8))
    Path(f"pad{i}.cu").write_text(src[:at] + pad + src[at:])
