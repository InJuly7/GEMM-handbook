"""Cross-check S3 pyelftools against a local ELF64 parser and linked disassembly."""

from pathlib import Path
from hashlib import sha256
import csv
import struct
import sys
import re


def sections(buf):
    assert buf[:6] == b"\x7fELF\x02\x01"
    pos = struct.unpack_from("<Q", buf, 40)[0]
    stride, count, shstr = struct.unpack_from("<HHH", buf, 58)
    rows = [
        struct.unpack_from("<IIQQQQIIQQ", buf, pos + i * stride) for i in range(count)
    ]
    strings = rows[shstr][4]
    return {buf[strings + h[0] :].split(b"\0", 1)[0]: h for h in rows}


def symbols(blob):
    off = sections(blob)[b".hip_fatbin"][4]
    tag = b"__CLANG_OFFLOAD_BUNDLE__"
    assert blob[off : off + len(tag)] == tag
    cursor = off + len(tag)
    count = struct.unpack_from("<Q", blob, cursor)[0]
    cursor += 8
    choices = []
    for i in range(count):
        start, length, n = struct.unpack_from("<QQQ", blob, cursor)
        cursor += 24
        name = blob[cursor : cursor + n].decode()
        if "gfx938" in name:
            choices.append((start + off, length, name))
        cursor += n
    ((begin, size, arch),) = choices
    buf = blob[begin : begin + size]
    sec = sections(buf)
    names = sec[b".dynstr"][4]
    dyn = sec[b".dynsym"]
    text = sec[b".text"]
    for i in range(dyn[4], dyn[4] + dyn[5], dyn[9]):
        k, typ, _, _, addr, length = struct.unpack_from("<IBBHQQ", buf, i)
        if typ & 15 != 2:
            continue
        symbol = buf[names + k :].split(b"\0", 1)[0]
        stage = re.search(b"topk_(ragged|repair)_kernel", symbol)
        if not stage:
            continue
        assert text[3] <= addr < addr + length <= text[3] + text[5]
        fileoff = begin + text[4] + addr - text[3]
        yield (
            stage[1].decode(),
            (
                arch,
                fileoff,
                addr,
                length,
                sha256(blob[fileoff : fileoff + length]).hexdigest(),
            ),
        )


p = Path("data")
names = "ck5 pad1 cp5 pad2 pad3 pad4".split()
rows = {}
for line in (p / "elf.log").read_text().splitlines():
    n, digest, arch, stage, start, addr, size, key = line.split()
    assert f"{digest}  {n}.so" in (p / "build.sha").read_text()
    rows[n, stage] = arch, int(start), int(addr), int(size), key
assert len(rows) == 12 and rows["pad1", "ragged"] == rows["cp5", "ragged"]
base = rows["ck5", "ragged"]
with open("relative.csv", "w") as stream:
    wr = csv.writer(stream)
    wr.writerow(["name", "pc", "immediate_offset", "delta", "target"])
    canonical = None
    for n, steps in zip(names, [0, 1, 1, 2, 3, 4]):
        arch, start, addr, size, key = rows[n, "ragged"]
        assert addr == base[2] + 256 * steps and size == base[3]
        if n != "cp5":
            assert rows[n, "repair"] == rows["ck5", "repair"]
        else:
            assert rows[n, "repair"][-1] != rows["ck5", "repair"][-1]
        code = None
        if len(sys.argv) > 1:
            blob = (Path(sys.argv[1]) / (n + ".so")).read_bytes()
            assert dict(symbols(blob)) == {s: rows[n, s] for s in ["ragged", "repair"]}
            code = bytearray(blob[start : start + size])
        blocks = (p / (n + ".pc")).read_text().strip().split("\n\n")
        assert len(blocks) == 10
        for b in blocks:
            lines = b.splitlines()[:3]
            assert [x.strip().split()[0] for x in lines] == [
                "s_getpc_b64",
                "s_add_u32",
                "s_addc_u32",
            ]
            pcs = []
            for line in lines:
                pc, raw = line.split("//")[1].split(":")
                pc = int(pc, 16)
                pcs.append(pc)
                machine = b"".join(
                    int(w, 16).to_bytes(4, "little") for w in raw.split()
                )
                if code is not None:
                    assert code[pc - addr : pc - addr + len(machine)] == machine
            pc = pcs[0]
            assert pcs == [pc, pc + 4, pc + 12] and lines[2].endswith("FFFFFFFF")
            delta = int(lines[1].split()[-1], 16) - (1 << 32)
            assert pc + 4 + delta == 2944
            at = pc + 8 - addr
            wr.writerow([n, pc, at, delta, pc + 4 + delta])
            if code is not None:
                struct.pack_into("<i", code, at, delta + steps * 256)
        if code is not None:
            assert sha256(code).hexdigest() == base[-1]
