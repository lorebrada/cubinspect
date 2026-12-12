"""The command line: `cubinspect FILE...`."""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import CubinError, Item, load
from .cubin import Cubin, section_type_name
from .fatbin import FatbinError
from .occupancy import DEVICES, calculate, device_for_sm


def _static_shared(c: Cubin, k) -> int:
    """Static shared memory as the binary declares it: the size of
    .nv.shared.<kernel>. On sm_90 and later ptxas can include the 1 KiB the
    system reserves per block in that size; this is reported as found."""
    return k.shared


def summary(item: Item, block: int) -> str:
    lines = []
    if item.cubin is None:
        ptx = item.ptx or ""
        head = [ln.strip() for ln in ptx.splitlines() if ln.strip().startswith((".version", ".target"))]
        lines.append(f"{item.label}: PTX, {len(ptx):,} bytes, {' '.join(head[:2])}")
        return "\n".join(lines)
    c = item.cubin
    tool = c.tool.get("version", "")
    lines.append(f"{item.label}: cubin for {c.arch}, CUDA {c.toolkit or '?'}" + (f" ({tool})" if tool else ""))
    common = ", ".join(f"{k} {v:,}" for k, v in c.common_usage().items())
    lines.append(f"  module: {common}")
    columns = f"{'regs':>5}{'stack':>7}{'shared':>8}{'const0':>8}{'params':>7}{'instr':>7}"
    header = f"  {'kernel':<28}{columns}  occupancy at {block} threads"
    lines.append(header)
    for k in c.kernels:
        if not k.entry:
            continue
        stack = "?" if k.stack is None else str(k.stack)
        regs = "-" if k.registers is None else str(k.registers)
        name = k.name if len(k.name) <= 27 else k.name[:24] + "..."
        lines.append(
            f"  {name:<28}{regs:>5}{stack:>7}{k.shared:>8}{k.constant0:>8}{k.param_bytes:>7}{k.instructions:>7}  "
            + _occ(c, k, block)
        )
    return "\n".join(lines)


def _occ(c: Cubin, k, block: int) -> str:
    try:
        dev = device_for_sm(c.sm)
    except KeyError:
        return "-"
    if k.registers is None:
        return "-"
    limit = k.max_threads[0] * k.max_threads[1] * k.max_threads[2] if k.max_threads else None
    if limit is not None and block > limit:
        return f"block too large (launch bounds {limit})"
    o = calculate(dev, block, k.registers, static_shared=_static_shared(c, k), barriers=k.barriers)
    return f"{100 * o.fraction:.0f}%, {o.blocks_per_sm} blocks, limited by {' and '.join(o.limited_by)}"


def res_usage(item: Item) -> str:
    """The same report as `cuobjdump -res-usage`."""
    c = item.cubin
    if c is None:
        return ""
    out = ["Resource usage:", " Common:", "  " + " ".join(f"{k}:{v}" for k, v in c.common_usage().items())]
    for name, usage in c.resource_usage().items():
        out.append(f" Function {name}:")
        out.append("  " + " ".join(f"{k}:{v}" for k, v in usage.items()))
    return "\n".join(out)


def nvinfo_dump(item: Item) -> str:
    c = item.cubin
    if c is None:
        return ""
    out = []
    sections = [s for s in c.elf.sections if s.name.startswith(".nv.info") or s.name == ".nv.compat"]
    from . import nvinfo

    for s in sections:
        out.append(s.name)
        for r in nvinfo.parse(c.elf.contents(s), compat=s.name == ".nv.compat"):
            v = r.decode()
            out.append(f"  {r.name:<40} {r.format_name:<11} {'' if v is None else v}")
    return "\n".join(out)


def sections_dump(item: Item) -> str:
    c = item.cubin
    if c is None:
        return ""
    out = [f"  {'#':>3} {'name':<40} {'type':<15} {'offset':>8} {'size':>8} {'flags':>10}"]
    for s in c.elf.sections:
        out.append(
            f"  {s.index:>3} {s.name:<40} {section_type_name(s.type):<15} {s.offset:>8x} {s.size:>8x} {s.flags:>10x}"
        )
    return "\n".join(out)


def as_json(item: Item, block: int) -> dict:
    d: dict = {"label": item.label}
    if item.cubin is None:
        d["ptx_bytes"] = len(item.ptx or "")
        return d
    c = item.cubin
    d.update(
        {"arch": c.arch, "toolkit": c.toolkit, "isa_class": c.isa_class, "common": c.common_usage(), "kernels": []}
    )
    for k in c.kernels:
        kd = {
            "name": k.name,
            "entry": k.entry,
            "registers": k.registers,
            "stack": k.stack,
            "frame": k.frame,
            "shared": k.shared,
            "local": k.local,
            "constant0": k.constant0,
            "param_bytes": k.param_bytes,
            "params": [p.__dict__ for p in k.params],
            "max_registers": k.max_registers,
            "max_threads": k.max_threads,
            "cluster": k.cluster,
            "barriers": k.barriers,
            "instructions": k.instructions,
        }
        if k.entry and k.registers is not None and f"{c.sm // 10}.{c.sm % 10}" in DEVICES:
            o = calculate(
                device_for_sm(c.sm), block, k.registers, static_shared=_static_shared(c, k), barriers=k.barriers
            )
            kd["occupancy"] = {
                "block": block,
                "blocks_per_sm": o.blocks_per_sm,
                "fraction": o.fraction,
                "limited_by": list(o.limited_by),
            }
        d["kernels"].append(kd)
    return d


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="cubinspect", description="Read CUDA cubins, fatbins and the fatbins inside host binaries."
    )
    p.add_argument("files", nargs="+", help="cubin, fatbin, PTX, or a host object, library or executable")
    p.add_argument("--block", type=int, default=256, help="threads per block for the occupancy column (default 256)")
    p.add_argument("--res-usage", action="store_true", help="print what cuobjdump -res-usage prints")
    p.add_argument("--nvinfo", action="store_true", help="dump the attribute sections")
    p.add_argument("--sections", action="store_true", help="list the ELF sections")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--extract", metavar="DIR", help="write every cubin and PTX found into DIR")
    args = p.parse_args(argv)

    status = 0
    everything = []
    for path in args.files:
        try:
            items = load(path)
        except (OSError, CubinError, FatbinError, ValueError) as e:
            print(f"cubinspect: {path}: {e}", file=sys.stderr)
            status = 1
            continue
        if not items:
            print(f"{path}: no CUDA binaries found")
            continue
        for n, item in enumerate(items):
            if args.extract:
                os.makedirs(args.extract, exist_ok=True)
                base = os.path.basename(path)
                ext = "cubin" if item.cubin else "ptx"
                tag = item.cubin.arch if item.cubin else (item.entry.target if item.entry else "ptx")
                out = os.path.join(args.extract, f"{base}.{n}.{tag}.{ext}")
                with open(out, "wb") as f:
                    f.write(item.raw)
                print(out)
                continue
            if args.json:
                everything.append(as_json(item, args.block))
                continue
            if args.res_usage:
                print(res_usage(item) if item.cubin else f"{item.label}: PTX")
            elif args.nvinfo:
                print(f"{item.label}\n{nvinfo_dump(item)}")
            elif args.sections:
                print(f"{item.label}\n{sections_dump(item)}")
            else:
                print(summary(item, args.block))
    if args.json:
        print(json.dumps(everything, indent=2))
    return status


if __name__ == "__main__":
    sys.exit(main())
