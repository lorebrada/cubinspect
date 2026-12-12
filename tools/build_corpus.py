"""Compile tools/corpus/*.cu with nvcc for every target into a directory.

    python tools/build_corpus.py OUT_DIR

Produces one cubin per source and target, fatbins in every compression mode,
and a host object with an embedded fatbin. Needs nvcc, ptxas and the CCCL
headers, which `pip install nvidia-cuda-nvcc nvidia-cuda-cccl` provides.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))
import nvtools  # noqa: E402

TARGETS = ["75", "80", "86", "89", "90", "90a", "100", "100a", "103a", "110", "120", "120a"]
FATBIN = [
    "-gencode",
    "arch=compute_80,code=sm_80",
    "-gencode",
    "arch=compute_90,code=sm_90",
    "-gencode",
    "arch=compute_90,code=compute_90",
]


def build(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    inc = nvtools.include_dir()
    flags = ["-I", str(inc)] if inc else []
    made = []
    for src in sorted((HERE / "corpus").glob("*.cu")):
        for t in TARGETS:
            dst = out / f"{src.stem}_sm{t}.cubin"
            nvtools.run("nvcc", "-cubin", f"-arch=sm_{t}", *flags, "-o", str(dst), str(src))
            made.append(dst)
    src = HERE / "corpus" / "basics.cu"
    for mode in ("none", "speed", "size", "balance"):
        dst = out / f"basics_{mode}.fatbin"
        extra = [] if mode == "none" else ["-Xfatbin=--compress-all"]
        nvtools.run(
            "nvcc", "-fatbin", *FATBIN, *flags, *extra, f"-Xfatbin=--compress-mode={mode}", "-o", str(dst), str(src)
        )
        made.append(dst)
    dst = out / "host_basics.o"
    nvtools.run("nvcc", "-c", *FATBIN, *flags, "-o", str(dst), str(src))
    made.append(dst)
    return made


if __name__ == "__main__":
    for p in build(Path(sys.argv[1])):
        print(p)
