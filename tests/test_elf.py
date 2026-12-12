import struct

import pytest

from cubinspect.elf import ELF, SHT_STRTAB, SHT_SYMTAB, ELFError


def tiny_elf() -> bytes:
    """An ELF64 file with a name table, a string table and a one-symbol table."""
    shstr = b"\0.shstrtab\0.strtab\0.symtab\0"
    strtab = b"\0main\0"
    sym = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0) + struct.pack("<IBBHQQ", 1, 0x12, 0x10, 0, 0x40, 8)
    off = 64
    blobs = [shstr, strtab, sym]
    offsets = []
    for b in blobs:
        offsets.append(off)
        off += len(b)
    shoff = off
    sections = [
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        struct.pack("<IIQQQQIIQQ", 1, SHT_STRTAB, 0, 0, offsets[0], len(shstr), 0, 0, 1, 0),
        struct.pack("<IIQQQQIIQQ", 11, SHT_STRTAB, 0, 0, offsets[1], len(strtab), 0, 0, 1, 0),
        struct.pack("<IIQQQQIIQQ", 19, SHT_SYMTAB, 0, 0, offsets[2], len(sym), 2, 1, 8, 24),
    ]
    ident = b"\x7fELF" + bytes([2, 1, 1, 0x41, 8]) + b"\0" * 7
    header = ident + struct.pack("<HHIQQQIHHHHHH", 2, 190, 1, 0, 0, shoff, 0x5A04, 64, 0, 0, 64, len(sections), 1)
    return header + b"".join(blobs) + b"".join(sections)


def test_reads_sections_and_symbols():
    e = ELF.parse(tiny_elf())
    assert [s.name for s in e.sections] == ["", ".shstrtab", ".strtab", ".symtab"]
    assert e.header.machine == 190 and e.header.osabi == 0x41 and e.header.abiversion == 8
    syms = e.symbols()
    assert [(s.name, s.type, s.bind, s.other, s.value, s.size) for s in syms][1] == ("main", 2, 1, 0x10, 0x40, 8)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda b: b"\x7fELG" + b[4:], "not an ELF"),
        (lambda b: b[:4] + b"\x01" + b[5:], "64-bit"),
        (lambda b: b[:5] + b"\x02" + b[6:], "little-endian"),
        (lambda b: b[:200], "outside the file"),
    ],
)
def test_rejects_damaged_files(mutate, message):
    with pytest.raises(ELFError, match=message):
        ELF.parse(mutate(tiny_elf()))
