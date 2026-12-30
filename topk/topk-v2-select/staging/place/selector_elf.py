"""Hash actual gfx938 kernel instruction ranges in the linked HIP libraries."""

from pathlib import Path
from elftools.elf.elffile import ELFFile
import io
import hashlib
import struct
import sys


def read(name):
    blob = Path(name + ".so").read_bytes()
    outer = ELFFile(io.BytesIO(blob))
    section = outer.get_section_by_name(".hip_fatbin")
    buf = section.data()
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    assert buf.startswith(magic)
    (n,) = struct.unpack_from("<Q", buf, len(magic))
    i = len(magic) + 8
    gpu = []
    for _ in range(n):
        at, size, k = struct.unpack_from("<QQQ", buf, i)
        i += 24
        tag = buf[i : i + k].decode()
        i += k
        if "gfx938" in tag:
            gpu.append((at, size, tag))
    ((at, size, tag),) = gpu
    inner = ELFFile(io.BytesIO(buf[at : at + size]))
    for stage in ("ragged", "repair"):
        (symbol,) = [
            s
            for s in inner.get_section_by_name(".dynsym").iter_symbols()
            if "topk_" + stage + "_kernel" in s.name
            and s["st_info"]["type"] == "STT_FUNC"
        ]
        (j,) = inner.address_offsets(symbol["st_value"], symbol["st_size"])
        start = section["sh_offset"] + at + j
        code = blob[start : start + symbol["st_size"]]
        assert len(code) == symbol["st_size"] > 0
        print(
            name,
            hashlib.sha256(blob).hexdigest(),
            tag,
            stage,
            start,
            symbol["st_value"],
            len(code),
            hashlib.sha256(code).hexdigest(),
        )


for n in sys.argv[1:]:
    read(n)
