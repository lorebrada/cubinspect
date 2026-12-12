"""A reader for 64-bit little-endian ELF files, the container format of CUDA binaries.

Only what a reader of cubins and of host objects that embed them needs: the file
header, section headers and their names, program headers, symbols and
relocations. Nothing here is specific to CUDA; see cuda.py for that.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass, field

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1

ET_NAMES = {0: "NONE", 1: "REL", 2: "EXEC", 3: "DYN", 4: "CORE"}

SHT_NULL = 0
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_RELA = 4
SHT_NOBITS = 8
SHT_REL = 9

SHF_WRITE = 0x1
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4

STB_NAMES = {0: "LOCAL", 1: "GLOBAL", 2: "WEAK"}
STT_NAMES = {0: "NOTYPE", 1: "OBJECT", 2: "FUNC", 3: "SECTION", 4: "FILE", 13: "LOPROC", 15: "HIPROC"}


class ELFError(ValueError):
    """The bytes are not a well-formed 64-bit little-endian ELF file."""


@dataclass(frozen=True)
class Header:
    osabi: int
    abiversion: int
    type: int
    machine: int
    version: int
    entry: int
    phoff: int
    shoff: int
    flags: int
    ehsize: int
    phentsize: int
    phnum: int
    shentsize: int
    shnum: int
    shstrndx: int


@dataclass(frozen=True)
class Section:
    index: int
    name: str
    type: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    info: int
    addralign: int
    entsize: int


@dataclass(frozen=True)
class Segment:
    type: int
    flags: int
    offset: int
    vaddr: int
    paddr: int
    filesz: int
    memsz: int
    align: int


@dataclass(frozen=True)
class Symbol:
    index: int
    name: str
    value: int
    size: int
    info: int
    other: int
    shndx: int

    @property
    def bind(self) -> int:
        return self.info >> 4

    @property
    def type(self) -> int:
        return self.info & 0xF


@dataclass(frozen=True)
class Relocation:
    offset: int
    type: int
    symbol: int
    addend: int | None


@dataclass
class ELF:
    """A parsed ELF file. Section contents are slices of `data`, read on demand."""

    data: bytes
    header: Header
    sections: list[Section] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)

    @classmethod
    def parse(cls, data: bytes) -> ELF:
        data = bytes(data)
        if len(data) < 64 or data[:4] != ELF_MAGIC:
            raise ELFError("not an ELF file")
        if data[4] != ELFCLASS64:
            raise ELFError("not a 64-bit ELF file")
        if data[5] != ELFDATA2LSB:
            raise ELFError("not a little-endian ELF file")
        (
            e_type,
            e_machine,
            e_version,
            e_entry,
            e_phoff,
            e_shoff,
            e_flags,
            e_ehsize,
            e_phentsize,
            e_phnum,
            e_shentsize,
            e_shnum,
            e_shstrndx,
        ) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
        header = Header(
            data[7],
            data[8],
            e_type,
            e_machine,
            e_version,
            e_entry,
            e_phoff,
            e_shoff,
            e_flags,
            e_ehsize,
            e_phentsize,
            e_phnum,
            e_shentsize,
            e_shnum,
            e_shstrndx,
        )
        elf = cls(data, header)
        elf._read_sections()
        elf._read_segments()
        return elf

    def _check_range(self, offset: int, size: int, what: str) -> None:
        if offset < 0 or size < 0 or offset + size > len(self.data):
            raise ELFError(f"{what} at {offset:#x}+{size:#x} lies outside the file ({len(self.data):#x} bytes)")

    def _read_sections(self) -> None:
        h = self.header
        if h.shoff == 0 or h.shnum == 0:
            return
        if h.shentsize != 64:
            raise ELFError(f"section header size {h.shentsize}, expected 64")
        self._check_range(h.shoff, h.shnum * 64, "section header table")
        raw = [struct.unpack_from("<IIQQQQIIQQ", self.data, h.shoff + i * 64) for i in range(h.shnum)]
        if h.shstrndx >= h.shnum:
            raise ELFError("section name table index out of range")
        _, _, _, _, str_off, str_size, _, _, _, _ = raw[h.shstrndx]
        self._check_range(str_off, str_size, "section name table")
        names = self.data[str_off : str_off + str_size]
        for i, (name, typ, flags, addr, off, size, link, info, align, entsize) in enumerate(raw):
            if typ != SHT_NOBITS and typ != SHT_NULL:
                self._check_range(off, size, f"section {i}")
            self.sections.append(
                Section(i, _cstring(names, name), typ, flags, addr, off, size, link, info, align, entsize)
            )

    def _read_segments(self) -> None:
        h = self.header
        if h.phoff == 0 or h.phnum == 0:
            return
        if h.phentsize != 56:
            raise ELFError(f"program header size {h.phentsize}, expected 56")
        self._check_range(h.phoff, h.phnum * 56, "program header table")
        for i in range(h.phnum):
            typ, flags, off, vaddr, paddr, filesz, memsz, align = struct.unpack_from(
                "<IIQQQQQQ", self.data, h.phoff + i * 56
            )
            self.segments.append(Segment(typ, flags, off, vaddr, paddr, filesz, memsz, align))

    def section(self, name: str) -> Section | None:
        for s in self.sections:
            if s.name == name:
                return s
        return None

    def contents(self, section: Section) -> bytes:
        if section.type == SHT_NOBITS:
            return b""
        return self.data[section.offset : section.offset + section.size]

    def symbols(self) -> list[Symbol]:
        out: list[Symbol] = []
        for s in self.sections:
            if s.type != SHT_SYMTAB:
                continue
            if s.entsize != 24:
                raise ELFError(f"symbol entry size {s.entsize}, expected 24")
            strtab = self.contents(self.sections[s.link])
            body = self.contents(s)
            for i in range(len(body) // 24):
                name, info, other, shndx, value, size = struct.unpack_from("<IBBHQQ", body, i * 24)
                out.append(Symbol(i, _cstring(strtab, name), value, size, info, other, shndx))
        return out

    def relocations(self, section: Section) -> Iterator[Relocation]:
        body = self.contents(section)
        if section.type == SHT_REL:
            for i in range(len(body) // 16):
                off, info = struct.unpack_from("<QQ", body, i * 16)
                yield Relocation(off, info & 0xFFFFFFFF, info >> 32, None)
        elif section.type == SHT_RELA:
            for i in range(len(body) // 24):
                off, info, addend = struct.unpack_from("<QQq", body, i * 24)
                yield Relocation(off, info & 0xFFFFFFFF, info >> 32, addend)


def _cstring(table: bytes, offset: int) -> str:
    if offset >= len(table):
        return ""
    end = table.find(b"\0", offset)
    if end < 0:
        end = len(table)
    return table[offset:end].decode("utf-8", errors="replace")
