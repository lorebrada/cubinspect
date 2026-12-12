"""cubinspect: read NVIDIA CUDA binaries without the CUDA toolkit.

import cubinspect
for item in cubinspect.load("model.so"):
    if item.cubin:
        for k in item.cubin.kernels:
            print(item.label, k.name, k.registers, k.shared)
"""

from __future__ import annotations

from dataclasses import dataclass

from . import fatbin, occupancy
from .cubin import Cubin, CubinError, Kernel
from .elf import ELF, ELFError
from .occupancy import DEVICES, Device, Occupancy, device_for_sm

__version__ = "0.1.0"

__all__ = [
    "Cubin",
    "CubinError",
    "Device",
    "DEVICES",
    "Item",
    "Kernel",
    "Occupancy",
    "device_for_sm",
    "load",
    "load_bytes",
    "occupancy",
]


@dataclass
class Item:
    """One binary found in a file: a cubin, or the PTX text of a fatbin entry."""

    label: str
    cubin: Cubin | None = None
    ptx: str | None = None
    entry: fatbin.Entry | None = None
    raw: bytes = b""


def load_bytes(data: bytes, name: str = "<bytes>") -> list[Item]:
    """Everything inside a cubin, a fatbin, a host object, library or
    executable with embedded fatbins, or a PTX file."""
    if fatbin.is_fatbin(data):
        return _from_containers(fatbin.parse_all(data), name)
    try:
        elf = ELF.parse(data)
    except ELFError:
        text = data.decode("utf-8", errors="replace")
        if ".version" in text and ".target" in text:
            return [Item(name, ptx=text, raw=data)]
        raise CubinError(f"{name}: not a cubin, fatbin, ELF file or PTX") from None
    if elf.header.machine == 190:
        return [Item(name, cubin=Cubin.parse(data), raw=data)]
    return _from_containers(fatbin.from_host_elf(elf), name)


def load(path: str) -> list[Item]:
    with open(path, "rb") as f:
        return load_bytes(f.read(), path)


def _from_containers(containers: list[fatbin.Container], name: str) -> list[Item]:
    items = []
    for ci, c in enumerate(containers):
        for ei, e in enumerate(c.entries):
            label = f"{name}[{ci}.{ei}] {e.target}"
            data = e.data()
            if e.is_elf:
                items.append(Item(label, cubin=Cubin.parse(data), entry=e, raw=data))
            elif e.is_ptx:
                items.append(Item(label, ptx=data.decode("utf-8", errors="replace"), entry=e, raw=data))
    return items
