"""The attribute sections of a cubin: .nv.info, .nv.info.<kernel> and .nv.compat.

They are sequences of records with a four-byte header: a format byte, an
attribute code, and a 16-bit field. For EIFMT_NVAL the field is unused, for
EIFMT_BVAL and EIFMT_HVAL it is the value, and for EIFMT_SVAL it is the length
of the payload that follows.

The names are the ones cuobjdump prints. Each code below was matched against
cuobjdump 13.5 on the kernels in tools/corpus, compiled for sm_75 to sm_120;
codes that cuobjdump itself does not name, or that never appeared, are reported
by number.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

EIFMT_NVAL = 0x01
EIFMT_BVAL = 0x02
EIFMT_HVAL = 0x03
EIFMT_SVAL = 0x04

FORMAT_NAMES = {
    EIFMT_NVAL: "EIFMT_NVAL",
    EIFMT_BVAL: "EIFMT_BVAL",
    EIFMT_HVAL: "EIFMT_HVAL",
    EIFMT_SVAL: "EIFMT_SVAL",
}

EIATTR = {
    0x04: "EIATTR_CTAIDZ_USED",
    0x05: "EIATTR_MAX_THREADS",
    0x0A: "EIATTR_PARAM_CBANK",
    0x11: "EIATTR_FRAME_SIZE",
    0x12: "EIATTR_MIN_STACK_SIZE",
    0x17: "EIATTR_KPARAM_INFO",
    0x19: "EIATTR_CBANK_PARAM_SIZE",
    0x1B: "EIATTR_MAXREG_COUNT",
    0x1C: "EIATTR_EXIT_INSTR_OFFSETS",
    0x1E: "EIATTR_CRS_STACK_SIZE",
    0x28: "EIATTR_COOP_GROUP_INSTR_OFFSETS",
    0x29: "EIATTR_COOP_GROUP_MASK_REGIDS",
    0x2B: "EIATTR_WMMA_USED",
    0x2F: "EIATTR_REGCOUNT",
    0x31: "EIATTR_INT_WARP_WIDE_INSTR_OFFSETS",
    0x36: "EIATTR_SW_WAR",
    0x37: "EIATTR_CUDA_API_VERSION",
    0x38: "EIATTR_NUM_MBARRIERS",
    0x39: "EIATTR_MBARRIER_INSTR_OFFSETS",
    0x3D: "EIATTR_CTA_PER_CLUSTER",
    0x3E: "EIATTR_EXPLICIT_CLUSTER",
    0x41: "EIATTR_RESERVED_SMEM_USED",
    0x4A: "EIATTR_VRC_CTA_INIT_COUNT",
    0x4C: "EIATTR_NUM_BARRIERS",
    0x50: "EIATTR_SPARSE_MMA_MASK",
    0x55: "EIATTR_ANNOTATIONS",
    0x66: "EIATTR_LANGUAGE",
    0x6B: "EIATTR_NVSAL_SW_WAR",
    0x6D: "EIATTR_PREEXIT_USED",
}

EICOMPAT = {
    0x02: "EICOMPAT_ATTR_ISA_CLASS",
    0x03: "EICOMPAT_ATTR_INST_TENSORMAP_V1",
    0x05: "EICOMPAT_ATTR_INST_TCGEN05_MMA",
    0x09: "EICOMPAT_ATTR_CUDA_ACCELERATOR_TARGET",
    0x0B: "EICOMPAT_ATTR_CAN_FASTPATH_FINALIZE",
    0x0C: "EICOMPAT_ATTR_CUDA_INTERNAL_TARGET",
    0x0E: "EICOMPAT_ATTR_FINALIZER_VERSION",
}

# Attributes whose payload is a symbol index followed by one 32-bit value.
SYMBOL_VALUE = {0x11: "frame size", 0x12: "min stack size", 0x2F: "register count"}
# Attributes whose payload is a list of byte offsets into the kernel's code.
OFFSET_LISTS = {0x1C, 0x28, 0x31, 0x39}
# Attributes whose payload is three 32-bit dimensions.
DIMENSIONS = {0x05, 0x3D}

LANGUAGES = {3: "PTX"}
# Kinds of EIATTR_ANNOTATIONS entries, each a (kind, code offset) pair.
ANNOTATION_KINDS = {1: "SpillRefill"}

UNKNOWN_STACK = 0xFFFFFFFF


class NvInfoError(ValueError):
    """An attribute section is truncated or has an unknown record format."""


@dataclass(frozen=True)
class Record:
    """One attribute record. `value` holds the 16-bit field of NVAL, BVAL and
    HVAL records; `payload` holds the bytes of an SVAL record."""

    format: int
    code: int
    value: int | None
    payload: bytes | None
    compat: bool = False

    @property
    def name(self) -> str:
        table = EICOMPAT if self.compat else EIATTR
        prefix = "EICOMPAT_ATTR" if self.compat else "EIATTR"
        return table.get(self.code, f"{prefix}_{self.code:#04x}")

    @property
    def known(self) -> bool:
        return self.code in (EICOMPAT if self.compat else EIATTR)

    @property
    def format_name(self) -> str:
        return FORMAT_NAMES[self.format]

    def words(self) -> list[int]:
        """The payload of an SVAL record as little-endian 32-bit words."""
        if self.payload is None:
            return []
        n = len(self.payload) // 4
        return list(struct.unpack_from(f"<{n}I", self.payload))

    def decode(self) -> object:
        """A structured value for the attributes this module understands, else
        the raw value or the list of words."""
        if self.format == EIFMT_NVAL:
            return None
        if self.format != EIFMT_SVAL:
            if self.compat and self.code == 0x0E:
                return finalizer_version(self.value or 0)
            return self.value
        w = self.words()
        if self.compat:
            return w
        if self.code in SYMBOL_VALUE and len(w) == 2:
            return {"symbol": w[0], "value": w[1]}
        if self.code == 0x0A and len(w) == 2:
            return {"symbol": w[0], "offset": w[1] & 0xFFFF, "size": w[1] >> 16}
        if self.code == 0x17 and self.payload is not None and len(self.payload) == 12:
            return kparam_info(self.payload)
        if self.code in DIMENSIONS and len(w) == 3:
            return tuple(w)
        if self.code in OFFSET_LISTS:
            return w
        if self.code == 0x55 and len(w) % 2 == 0:
            return [{"kind": ANNOTATION_KINDS.get(k, k), "offset": off} for k, off in zip(w[::2], w[1::2], strict=True)]
        if self.code == 0x66 and len(w) == 1:
            return LANGUAGES.get(w[0], w[0])
        if len(w) == 1:
            return w[0]
        return w


def kparam_info(payload: bytes) -> dict[str, int]:
    """One kernel parameter: where it lives in the parameter constant bank."""
    index, ordinal, offset, flags = struct.unpack("<IHHI", payload)
    return {
        "index": index,
        "ordinal": ordinal,
        "offset": offset,
        "size": flags >> 18,
        "log_alignment": flags & 0xFF,
        "space": (flags >> 8) & 0xF,
        "cbank": (flags >> 12) & 0x1F,
    }


def finalizer_version(v: int) -> str:
    """EICOMPAT_ATTR_FINALIZER_VERSION packs major.minor.patch as 6+4+6 bits."""
    return f"{v >> 10}.{(v >> 6) & 0xF}.{v & 0x3F}"


def parse(data: bytes, compat: bool = False) -> list[Record]:
    records: list[Record] = []
    i = 0
    while i < len(data):
        if i + 4 > len(data):
            raise NvInfoError(f"truncated record header at offset {i:#x}")
        fmt, code, field = data[i], data[i + 1], struct.unpack_from("<H", data, i + 2)[0]
        if fmt == EIFMT_SVAL:
            if i + 4 + field > len(data):
                raise NvInfoError(f"record at {i:#x} claims {field} bytes, {len(data) - i - 4} remain")
            records.append(Record(fmt, code, None, bytes(data[i + 4 : i + 4 + field]), compat))
            i += 4 + field
        elif fmt == EIFMT_NVAL:
            records.append(Record(fmt, code, None, None, compat))
            i += 4
        elif fmt == EIFMT_BVAL:
            records.append(Record(fmt, code, field & 0xFF, None, compat))
            i += 4
        elif fmt == EIFMT_HVAL:
            records.append(Record(fmt, code, field, None, compat))
            i += 4
        else:
            raise NvInfoError(f"unknown record format {fmt:#x} at offset {i:#x}")
    return records
