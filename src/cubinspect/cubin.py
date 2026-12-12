"""CUDA binaries: what is in a cubin, kernel by kernel.

A cubin is an ELF file with machine EM_CUDA (190). Each kernel has its code in
.text.<name>, its parameter bank in .nv.constant0.<name>, its static shared
memory in .nv.shared.<name>, and its attributes in .nv.info.<name>; per-function
register counts and stack sizes are in the module-wide .nv.info, keyed by
symbol. The target is in the ELF flags, and the arch-specific "a" variants are
marked in .nv.compat.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from . import nvinfo
from .elf import ELF, SHT_NOBITS, ELFError, Section

EM_CUDA = 190
ELFOSABI_CUDA = 0x41
STO_CUDA_ENTRY = 0x10

CUDA_SECTION_TYPES = {
    0x70000000: "CUDA_INFO",
    0x70000001: "CUDA_CALLGRAPH",
    0x7000000B: "CUDA_RELOCINFO",
    0x70000086: "CUDA_COMPAT",
}

ATTR_REGCOUNT = 0x2F
ATTR_FRAME_SIZE = 0x11
ATTR_MIN_STACK_SIZE = 0x12


class CubinError(ValueError):
    """The file is not a cubin, or a cubin this module cannot read."""


@dataclass(frozen=True)
class Param:
    ordinal: int
    offset: int
    size: int
    log_alignment: int


@dataclass
class Kernel:
    """A function with an entry point, and the resources a launch of it needs."""

    name: str
    symbol: int
    entry: bool
    registers: int | None = None
    #: Bytes of stack per thread; None when ptxas could not bound it (recursion).
    stack: int | None = 0
    frame: int = 0
    shared: int = 0
    local: int = 0
    constant0: int = 0
    param_bytes: int = 0
    params: list[Param] = field(default_factory=list)
    max_registers: int | None = None
    max_threads: tuple[int, int, int] | None = None
    cluster: tuple[int, int, int] | None = None
    explicit_cluster: bool = False
    barriers: int = 0
    mbarriers: int = 0
    code_bytes: int = 0
    exit_offsets: list[int] = field(default_factory=list)
    attributes: list[nvinfo.Record] = field(default_factory=list)

    @property
    def instructions(self) -> int:
        """Instructions in the kernel's text section: 16 bytes each from Volta on."""
        return self.code_bytes // 16


@dataclass
class Cubin:
    elf: ELF
    sm: int
    accelerated: bool
    virtual_sm: int | None
    toolkit: str | None
    tool: dict[str, str]
    compat: list[nvinfo.Record]
    module_attributes: list[nvinfo.Record]
    kernels: list[Kernel]
    globals_bytes: int
    constant_banks: dict[int, int]

    @property
    def arch(self) -> str:
        """The target, as nvcc spells it: sm_90, sm_90a, sm_120a."""
        return f"sm_{self.sm}{'a' if self.accelerated else ''}"

    @property
    def isa_class(self) -> int | None:
        for r in self.compat:
            if r.code == 0x02:
                return r.value
        return None

    def kernel(self, name: str) -> Kernel:
        for k in self.kernels:
            if k.name == name:
                return k
        raise KeyError(name)

    @classmethod
    def parse(cls, data: bytes) -> Cubin:
        try:
            elf = ELF.parse(data)
        except ELFError as e:
            raise CubinError(str(e)) from None
        if elf.header.machine != EM_CUDA:
            raise CubinError(f"ELF machine {elf.header.machine}, not EM_CUDA ({EM_CUDA})")
        return _read(elf)

    @classmethod
    def load(cls, path: str) -> Cubin:
        with open(path, "rb") as f:
            return cls.parse(f.read())

    def resource_usage(self) -> dict[str, dict[str, object]]:
        """The numbers `cuobjdump -res-usage` prints, by function."""
        out: dict[str, dict[str, object]] = {}
        for k in self.kernels:
            if k.registers is None:
                continue
            out[k.name] = {
                "REG": k.registers,
                "STACK": "UNKNOWN" if k.stack is None else k.stack,
                "SHARED": k.shared,
                "LOCAL": k.local,
                "CONSTANT[0]": k.constant0,
                "TEXTURE": 0,
                "SURFACE": 0,
                "SAMPLER": 0,
            }
        return out

    def common_usage(self) -> dict[str, int]:
        out = {"GLOBAL": self.globals_bytes}
        for bank, size in self.constant_banks.items():
            out[f"CONSTANT[{bank}]"] = size
        return out


def sm_from_flags(flags: int, abiversion: int) -> int:
    """The SM number in e_flags. ABI version 8 (CUDA 12 and later) moved it up a byte."""
    return (flags >> 8) & 0xFF if abiversion >= 8 else flags & 0xFF


def section_type_name(t: int) -> str:
    from . import elf as E

    names = {
        E.SHT_NULL: "NULL",
        E.SHT_PROGBITS: "PROGBITS",
        E.SHT_SYMTAB: "SYMTAB",
        E.SHT_STRTAB: "STRTAB",
        E.SHT_RELA: "RELA",
        E.SHT_NOBITS: "NOBITS",
        E.SHT_REL: "REL",
        7: "NOTE",
    }
    return names.get(t) or CUDA_SECTION_TYPES.get(t) or f"{t:#x}"


def _notes(elf: ELF, section: Section) -> list[tuple[str, int, bytes]]:
    body = elf.contents(section)
    out = []
    i = 0
    while i + 12 <= len(body):
        namesz, descsz, typ = struct.unpack_from("<III", body, i)
        i += 12
        name = body[i : i + namesz].rstrip(b"\0").decode("utf-8", "replace")
        i += (namesz + 3) & ~3
        desc = body[i : i + descsz]
        i += (descsz + 3) & ~3
        out.append((name, typ, desc))
    return out


def _cuinfo(elf: ELF) -> tuple[int | None, str | None]:
    """Virtual SM and toolkit version from .note.nv.cuinfo."""
    s = elf.section(".note.nv.cuinfo")
    if s is None:
        return None, None
    for name, _, desc in _notes(elf, s):
        if name == "NVIDIA Corp" and len(desc) >= 6:
            _, virtual, tk = struct.unpack_from("<HHH", desc)
            return virtual, f"{tk // 10}.{tk % 10}"
    return None, None


def _tkinfo(elf: ELF) -> dict[str, str]:
    """The tool that produced the cubin, from .note.nv.tkinfo: four offsets into
    a string table that follows them."""
    s = elf.section(".note.nv.tkinfo")
    if s is None:
        return {}
    for name, _, desc in _notes(elf, s):
        if name != "NVIDIA Corp" or len(desc) < 24:
            continue
        _, _, *offsets = struct.unpack_from("<6I", desc)
        strings = desc[24:]
        values = []
        for off in offsets:
            end = strings.find(b"\0", off)
            values.append(strings[off : end if end >= 0 else len(strings)].decode("utf-8", "replace"))
        return dict(zip(("name", "version", "branch", "arguments"), values, strict=True))
    return {}


def _read(elf: ELF) -> Cubin:
    h = elf.header
    sm = sm_from_flags(h.flags, h.abiversion)
    compat_sec = elf.section(".nv.compat")
    compat = nvinfo.parse(elf.contents(compat_sec), compat=True) if compat_sec else []
    accelerated = any(r.code == 0x09 and r.value for r in compat)
    virtual, toolkit = _cuinfo(elf)

    symbols = elf.symbols()
    by_index = {s.index: s for s in symbols}
    module_sec = elf.section(".nv.info")
    module = nvinfo.parse(elf.contents(module_sec)) if module_sec else []

    kernels: dict[int, Kernel] = {}

    def kernel_for(sym_index: int) -> Kernel | None:
        if sym_index in kernels:
            return kernels[sym_index]
        sym = by_index.get(sym_index)
        if sym is None:
            return None
        k = Kernel(sym.name, sym_index, bool(sym.other & STO_CUDA_ENTRY))
        kernels[sym_index] = k
        return k

    for r in module:
        if r.code in (ATTR_REGCOUNT, ATTR_FRAME_SIZE, ATTR_MIN_STACK_SIZE):
            v = r.decode()
            if not isinstance(v, dict):
                continue
            k = kernel_for(v["symbol"])
            if k is None:
                continue
            if r.code == ATTR_REGCOUNT:
                k.registers = v["value"]
            elif r.code == ATTR_FRAME_SIZE:
                k.frame = v["value"]
            else:
                k.stack = None if v["value"] == nvinfo.UNKNOWN_STACK else v["value"]

    # Entry points without any module-level record still count as kernels.
    for s in symbols:
        if s.type == 2 and s.other & STO_CUDA_ENTRY:
            kernel_for(s.index)

    for k in kernels.values():
        _fill_kernel(elf, k)

    globals_bytes = sum(s.size for s in elf.sections if s.name in (".nv.global", ".nv.global.init"))
    banks: dict[int, int] = {}
    for s in elf.sections:
        rest = s.name[len(".nv.constant") :] if s.name.startswith(".nv.constant") else ""
        if rest.isdigit():
            banks[int(rest)] = s.size

    ordered = sorted(kernels.values(), key=lambda k: k.symbol)
    return Cubin(elf, sm, accelerated, virtual, toolkit, _tkinfo(elf), compat, module, ordered, globals_bytes, banks)


def _size(elf: ELF, name: str) -> int:
    s = elf.section(name)
    return s.size if s is not None else 0


def _fill_kernel(elf: ELF, k: Kernel) -> None:
    k.shared = _size(elf, f".nv.shared.{k.name}")
    k.local = _size(elf, f".nv.local.{k.name}")
    k.constant0 = _size(elf, f".nv.constant0.{k.name}")
    text = elf.section(f".text.{k.name}")
    if text is not None and text.type != SHT_NOBITS:
        k.code_bytes = text.size
    info = elf.section(f".nv.info.{k.name}")
    if info is None:
        return
    k.attributes = nvinfo.parse(elf.contents(info))
    for r in k.attributes:
        v = r.decode()
        if r.code == 0x19:
            k.param_bytes = v
        elif r.code == 0x17 and isinstance(v, dict):
            k.params.append(Param(v["ordinal"], v["offset"], v["size"], v["log_alignment"]))
        elif r.code == 0x1B:
            k.max_registers = v
        elif r.code == 0x05:
            k.max_threads = v
        elif r.code == 0x3D:
            k.cluster = v
        elif r.code == 0x3E:
            k.explicit_cluster = True
        elif r.code == 0x4C:
            k.barriers = v
        elif r.code == 0x38:
            k.mbarriers = v if isinstance(v, int) else 0
        elif r.code == 0x1C:
            k.exit_offsets = list(v)
    k.params.sort(key=lambda p: p.ordinal)
