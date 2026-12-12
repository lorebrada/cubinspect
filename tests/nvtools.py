"""Find NVIDIA's command-line tools and read what cuobjdump prints.

The differential tests compile the kernels in tools/corpus with nvcc and compare
cubinspect with cuobjdump on every result. They are skipped when the tools are
not installed; `pip install nvidia-cuda-nvcc nvidia-cuda-cuobjdump nvidia-cuda-cccl`
provides them on Linux x86-64, without a GPU.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path


def cuda_bin() -> Path | None:
    env = os.environ.get("CUBINSPECT_CUDA_BIN")
    if env:
        return Path(env)
    try:
        import nvidia  # type: ignore[import-not-found]

        for base in nvidia.__path__:
            for sub in sorted(Path(base).glob("cu*/bin"), reverse=True):
                if (sub / "cuobjdump").exists():
                    return sub
    except ImportError:
        pass
    found = shutil.which("cuobjdump")
    return Path(found).parent if found else None


def tool(name: str) -> Path | None:
    b = cuda_bin()
    if b is None:
        return None
    p = b / name
    return p if p.exists() else None


def run(name: str, *args: str, cwd: str | None = None) -> str:
    exe = tool(name)
    assert exe is not None, f"{name} not found"
    env = dict(os.environ)
    b = cuda_bin()
    nvvm = b.parent / "nvvm" / "bin"
    env["PATH"] = f"{b}{os.pathsep}{nvvm}{os.pathsep}{env.get('PATH', '')}"
    out = subprocess.run([str(exe), *args], capture_output=True, text=True, cwd=cwd, env=env)
    if out.returncode != 0:
        raise RuntimeError(f"{name} {' '.join(args)} failed:\n{out.stderr}")
    return out.stdout


def include_dir() -> Path | None:
    b = cuda_bin()
    if b is None:
        return None
    inc = b.parent / "include"
    return inc if inc.exists() else None


# --- cuobjdump -elf ------------------------------------------------------------


def elf_header(text: str) -> dict[str, str]:
    """The first line, e.g. '64-bit ELF: type=ET_EXEC, ABI=8, sm=90a, toolkit=13.5, flags=0x6005a04'."""
    line = next(ln for ln in text.splitlines() if ln.startswith("64-bit ELF"))
    return dict(kv.split("=", 1) for kv in re.findall(r"\w+=[^,\s]+", line))


def sections(text: str) -> list[dict[str, str]]:
    rows = []
    lines = text.splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith("Index Offset"))
    for ln in lines[i + 1 :]:
        if not ln.strip():
            break
        parts = ln.split()
        # Index Offset Size ES Align Type Flags Link Info Name
        rows.append(
            {
                "index": int(parts[0], 16),
                "offset": int(parts[1], 16),
                "size": int(parts[2], 16),
                "type": parts[5],
                "name": parts[-1],
            }
        )
    return rows


def attribute_sections(text: str) -> dict[str, list[dict[str, str]]]:
    """Records of every .nv.info* and .nv.compat section, in order."""
    out: dict[str, list[dict[str, str]]] = {}
    cur = None
    for ln in text.splitlines():
        if re.match(r"^\.nv\.(info|compat)", ln):
            cur = ln.strip()
            out[cur] = []
        elif cur is not None and ln.startswith("\tAttribute:"):
            out[cur].append({"name": ln.split("\t")[2].strip(), "value": ""})
        elif cur is not None and ln.startswith("\tFormat:"):
            out[cur][-1]["format"] = ln.split("\t")[2].strip()
        elif cur is not None and ln.startswith("\tValue:"):
            out[cur][-1]["value"] = ln.split("\t", 2)[2].strip()
        elif cur is not None and ln.startswith("\t\t") and out[cur]:
            out[cur][-1]["value"] += " " + ln.strip()
        elif ln.startswith(".") and cur is not None:
            cur = None
    return out


# --- cuobjdump -res-usage ----------------------------------------------------


def res_usage(text: str) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    common: dict[str, str] = {}
    funcs: dict[str, dict[str, str]] = {}
    fn = None
    in_common = False
    for ln in text.splitlines():
        s = ln.strip()
        if s == "Common:":
            in_common, fn = True, None
        elif s.startswith("Function "):
            fn, in_common = s[len("Function ") : -1], False
        elif ":" in s and (in_common or fn):
            kv = dict(item.split(":", 1) for item in s.split())
            if in_common:
                common.update(kv)
            else:
                funcs[fn] = kv
    return common, funcs


def value_numbers(value: str) -> list[int]:
    """The numbers in one of cuobjdump's Value fields, ignoring function names."""
    value = re.sub(r"function: \S*\(", "(", value)
    return [int(t, 16) if t.startswith("0x") else int(t) for t in re.findall(r"0x[0-9a-fA-F]+|\d+", value)]
