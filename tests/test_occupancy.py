import itertools
import shutil
import subprocess

import nvtools
import pytest

from cubinspect.occupancy import DEVICES, KIB
from cubinspect.occupancy import calculate as occupancy


def test_hopper_by_hand():
    h100 = DEVICES["9.0"]
    # 256 threads, 32 registers: 8 warps a block; 64 warps fit and so do 64 warps of registers.
    o = occupancy(h100, 256, 32)
    assert (o.blocks_per_sm, o.fraction) == (8, 1.0)
    assert set(o.limited_by) == {"warps", "registers"}
    # 64 registers: each sub-partition holds 16,384 / 2,048 = 8 warps, 32 in all.
    o = occupancy(h100, 256, 64)
    assert (o.blocks_per_sm, o.fraction, o.limited_by) == (4, 0.5, ("registers",))


def test_shared_memory_and_the_reserved_kilobyte():
    a100 = DEVICES["8.0"]
    # 48 KiB static plus 1 KiB reserved: 3 blocks fit in the 164 KiB carveout.
    o = occupancy(a100, 128, 32, static_shared=48 * KIB)
    assert (o.blocks_per_sm, o.shared_per_block, o.limited_by) == (3, 49 * KIB, ("shared memory",))
    # Past 48 KiB a block must opt in.
    assert occupancy(a100, 128, 32, static_shared=48 * KIB, dynamic_shared=4 * KIB).blocks_per_sm == 0
    assert occupancy(a100, 128, 32, static_shared=48 * KIB, dynamic_shared=4 * KIB, opt_in=True).blocks_per_sm == 3


def test_turing_and_limits():
    t4 = DEVICES["7.5"]
    assert occupancy(t4, 1024, 64).blocks_per_sm == 1
    assert occupancy(t4, 1024, 65).blocks_per_sm == 0  # 65 * 32, rounded to 2,304 per warp, overflows 64 Ki
    assert occupancy(t4, 2048, 16).blocks_per_sm == 0  # more than 1,024 threads
    # Named barriers bind on Hopper: 32 blocks, two barrier sets each, 16 barriers per block.
    assert occupancy(DEVICES["9.0"], 64, 16, barriers=16).blocks_per_sm == 4


def header_path():
    inc = nvtools.include_dir()
    if inc is None or not (inc / "cuda_occupancy.h").exists():
        return None
    return inc


@pytest.mark.skipif(header_path() is None or shutil.which("g++") is None, reason="needs cuda_occupancy.h and g++")
def test_agrees_with_cuda_occupancy_h(tmp_path):
    exe = tmp_path / "occ"
    here = nvtools.Path(__file__).parent
    subprocess.run(["g++", "-O1", "-I", str(header_path()), str(here / "occ_driver.cpp"), "-o", str(exe)], check=True)
    cases = []
    for dev in DEVICES.values():
        for block, regs, smem, dyn, bars, opt in itertools.product(
            (32, 64, 96, 128, 192, 256, 288, 512, 640, 1024),
            (0, 16, 24, 32, 40, 48, 64, 72, 96, 128, 168, 255),
            (0, 1000, 16 * KIB, 47 * KIB, 48 * KIB, 60 * KIB, 99 * KIB),
            (0, 3000),
            (0, 1, 3),
            (0, 1),
        ):
            cases.append((dev, regs, smem, block, dyn, bars, opt))
    lines = "".join(
        f"{d.major} {d.minor} {d.max_threads_per_sm} {d.shared_per_sm} {d.shared_per_block_optin} "
        f"{r} {s} {b} {y} {k} {o}\n"
        for d, r, s, b, y, k, o in cases
    )
    out = subprocess.run([str(exe)], input=lines, capture_output=True, text=True, check=True).stdout.split()
    assert len(out) == len(cases)
    mismatches = []
    for (d, r, s, b, y, k, o), theirs in zip(cases, out, strict=True):
        mine = occupancy(d, b, r, static_shared=s, dynamic_shared=y, barriers=k, opt_in=bool(o)).blocks_per_sm
        if mine != int(theirs):
            mismatches.append((d.cc, b, r, s, y, k, o, mine, theirs))
    assert not mismatches, f"{len(mismatches)} of {len(cases)} differ, first: {mismatches[:5]}"
