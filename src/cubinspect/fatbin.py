"""Fat binaries: the container nvcc puts around the cubins and PTX of a module.

A container is a 16-byte header (magic 0xBA55ED50, a version, the header size
and the size of what follows) and a run of entries. Each entry has its own
header, 64 bytes for cubins and 80 for PTX, then its payload, padded to 8 bytes:

    0   u16  kind: 1 PTX, 2 ELF (a cubin)
    2   u16  version of the entry format
    4   u32  header size
    8   u64  payload size, padded
    16  u32  compressed size, or 0
    20  u32  offset of the PTX extension in the header, or 0
    24  u16  minor version  (PTX ISA minor for PTX entries)
    26  u16  major version
    28  u32  SM number
    40  u64  flags; 0x2000 marks an LZ4 payload and 0x8000 a Zstandard one
    56  u64  decompressed size, or 0

fatbinary compresses PTX by default and cubins with --compress-all, with LZ4
in "speed" mode and Zstandard otherwise. Host objects and libraries carry
containers in their .nv_fatbin section (and __nv_relfatbin for relocatable
device code).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from . import lz4
from .elf import ELF, ELFError

MAGIC = 0xBA55ED50
KIND_PTX = 1
KIND_ELF = 2
FLAG_LZ4 = 0x2000
FLAG_ZSTD = 0x8000

FATBIN_SECTIONS = (".nv_fatbin", "__nv_relfatbin")


class FatbinError(ValueError):
    """Not a fatbin container, or a damaged one."""


def zstd_decompress(data: bytes, size: int) -> bytes:
    """Zstandard with whatever this Python has: the standard library from 3.14,
    or the zstandard package."""
    try:
        from compression import zstd  # type: ignore[import-not-found]

        return zstd.decompress(data)
    except ImportError:
        pass
    try:
        import zstandard  # type: ignore[import-not-found]
    except ImportError:
        raise FatbinError("this entry is compressed with Zstandard: use Python 3.14 or install zstandard") from None
    return zstandard.ZstdDecompressor().decompress(data, max_output_size=size)


@dataclass(frozen=True)
class Entry:
    kind: int
    version: int
    header_size: int
    payload_size: int
    compressed_size: int
    sm: int
    major: int
    minor: int
    flags: int
    decompressed_size: int
    offset: int
    payload: bytes

    @property
    def is_ptx(self) -> bool:
        return self.kind == KIND_PTX

    @property
    def is_elf(self) -> bool:
        return self.kind == KIND_ELF

    @property
    def compression(self) -> str | None:
        if self.flags & FLAG_ZSTD:
            return "zstd"
        if self.flags & FLAG_LZ4:
            return "lz4"
        return None

    @property
    def target(self) -> str:
        return f"{'compute' if self.is_ptx else 'sm'}_{self.sm}"

    def data(self) -> bytes:
        """The entry's contents: a cubin, or PTX text without its padding."""
        if self.compression is None:
            raw = self.payload
        else:
            packed = self.payload[: self.compressed_size or len(self.payload)]
            if self.compression == "lz4":
                raw = lz4.decompress_block(packed, self.decompressed_size)
            else:
                raw = zstd_decompress(packed, self.decompressed_size)
            if len(raw) != self.decompressed_size:
                raise FatbinError(
                    f"entry at {self.offset:#x}: decompressed {len(raw)} bytes, expected {self.decompressed_size}"
                )
        if self.is_ptx:
            return raw.rstrip(b"\0")
        return raw


@dataclass(frozen=True)
class Container:
    version: int
    offset: int
    size: int
    entries: list[Entry]


def parse_container(data: bytes, offset: int = 0) -> Container:
    if len(data) < offset + 16:
        raise FatbinError("too short for a fatbin header")
    magic, version, hsize, fsize = struct.unpack_from("<IHHQ", data, offset)
    if magic != MAGIC:
        raise FatbinError(f"bad magic {magic:#010x} at {offset:#x}")
    end = offset + hsize + fsize
    if end > len(data):
        raise FatbinError(f"container at {offset:#x} claims {fsize} bytes, {len(data) - offset - hsize} remain")
    entries = []
    i = offset + hsize
    while i < end:
        if i + 64 > end:
            raise FatbinError(f"truncated entry header at {i:#x}")
        kind, ever, ehs, psize = struct.unpack_from("<HHIQ", data, i)
        csize, _ext = struct.unpack_from("<II", data, i + 16)
        minor, major, sm = struct.unpack_from("<HHI", data, i + 24)
        (flags,) = struct.unpack_from("<Q", data, i + 40)
        (dsize,) = struct.unpack_from("<Q", data, i + 56)
        if ehs < 64 or i + ehs + psize > end:
            raise FatbinError(f"entry at {i:#x} runs past its container")
        payload = bytes(data[i + ehs : i + ehs + psize])
        entries.append(Entry(kind, ever, ehs, psize, csize, sm, major, minor, flags, dsize, i, payload))
        i += ehs + psize
    return Container(version, offset, hsize + fsize, entries)


def parse_all(data: bytes) -> list[Container]:
    """Every container in a buffer that holds one or more of them back to back,
    as a .nv_fatbin section does (each starts on an 8-byte boundary)."""
    out = []
    i = 0
    while i + 16 <= len(data):
        (magic,) = struct.unpack_from("<I", data, i)
        if magic != MAGIC:
            i += 8
            continue
        c = parse_container(data, i)
        out.append(c)
        i += (c.size + 7) & ~7
    return out


def from_host_elf(elf: ELF) -> list[Container]:
    out = []
    for s in elf.sections:
        if s.name in FATBIN_SECTIONS:
            out += parse_all(elf.contents(s))
    return out


def is_fatbin(data: bytes) -> bool:
    return len(data) >= 4 and struct.unpack_from("<I", data)[0] == MAGIC


def containers_in(data: bytes) -> list[Container]:
    """Containers in a .fatbin file or in a host ELF object, library or executable."""
    if is_fatbin(data):
        return parse_all(data)
    try:
        return from_host_elf(ELF.parse(data))
    except ELFError:
        return []
