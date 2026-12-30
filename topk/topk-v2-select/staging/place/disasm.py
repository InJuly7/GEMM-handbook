"""Save instructions whose encoding varies with the GPU symbol address."""

from pathlib import Path
import io
import struct
from elftools.elf.elffile import ELFFile
import subprocess


def image(name):
    outer = ELFFile(io.BytesIO(Path(name + ".so").read_bytes()))
    data = outer.get_section_by_name(".hip_fatbin").data()
    i = len(b"__CLANG_OFFLOAD_BUNDLE__")
    (n,) = struct.unpack_from("<Q", data, i)
    i += 8
    for _ in range(n):
        at, size, k = struct.unpack_from("<QQQ", data, i)
        i += 24
        if b"gfx938" in data[i : i + k]:
            return data[at : at + size]
        i += k
    raise ValueError(name)


for name in "ck5 pad1 cp5 pad2 pad3 pad4".split():
    target = Path("place/" + name + ".hsaco")
    target.write_bytes(image(name))
    asm = subprocess.check_output(
        ["/opt/dtk/aillvm/bin/llvm-objdump", "-d", "--mcpu=gfx938", str(target)],
        text=True,
    )
    lines = asm.splitlines()
    snippets = [
        lines[i : i + 6] for i, line in enumerate(lines) if "s_getpc_b64" in line
    ]
    Path("place/" + name + ".pc").write_text(
        "\n\n".join("\n".join(s) for s in snippets) + "\n"
    )
