"""How many blocks of a kernel fit on one SM at a time.

The limits are the four the hardware enforces: warps, registers, shared memory
and resident blocks, plus named barriers from Hopper on. Registers are given out
per warp in units of 256 and split across four sub-partitions; shared memory is
given out per block in units of 128 bytes (256 on Turing), plus 1 KiB the
system reserves per block from Ampere on, and the SM's shared memory is one of a
fixed set of carveouts of its L1. This follows the logic of NVIDIA's occupancy
calculator; tests/test_occupancy.py checks it against cuda_occupancy.h.

The per-architecture numbers come from the "Compute Capabilities" appendix of
the CUDA Programming Guide. Compute capability 8.7 is left out because the
table does not give all of its values clearly.
"""

from __future__ import annotations

from dataclasses import dataclass

KIB = 1024


@dataclass(frozen=True)
class Device:
    major: int
    minor: int
    max_threads_per_sm: int
    max_blocks_per_sm: int
    #: Largest shared memory carveout, bytes.
    shared_per_sm: int
    #: Largest shared memory one block can opt into, bytes.
    shared_per_block_optin: int
    #: Shared memory capacities the unified L1 can be configured to, KiB.
    carveouts_kib: tuple[int, ...]
    regs_per_sm: int = 64 * KIB
    regs_per_block: int = 64 * KIB
    max_regs_per_thread: int = 255
    max_threads_per_block: int = 1024
    #: Default per-block limit without opting in.
    shared_per_block: int = 48 * KIB
    warp_size: int = 32
    reg_alloc_unit: int = 256
    sub_partitions: int = 4

    @property
    def cc(self) -> str:
        return f"{self.major}.{self.minor}"

    @property
    def shared_alloc_unit(self) -> int:
        return 256 if self.major < 8 else 128

    @property
    def reserved_shared_per_block(self) -> int:
        return 0 if self.major < 8 else 1 * KIB

    @property
    def barrier_blocks_factor(self) -> int:
        """Named-barrier sets per resident block slot (Hopper and later)."""
        if self.major == 9 or (self.major == 10 and self.minor == 0):
            return 2
        return 1


_SMALL = (0, 8, 16, 32, 64, 100)
_LARGE = (0, 8, 16, 32, 64, 100, 132, 164, 196, 228)

DEVICES: dict[str, Device] = {
    "7.5": Device(7, 5, 1024, 16, 64 * KIB, 64 * KIB, (32, 64)),
    "8.0": Device(8, 0, 2048, 32, 164 * KIB, 163 * KIB, (0, 8, 16, 32, 64, 100, 132, 164)),
    "8.6": Device(8, 6, 1536, 16, 100 * KIB, 99 * KIB, _SMALL),
    "8.9": Device(8, 9, 1536, 24, 100 * KIB, 99 * KIB, _SMALL),
    "9.0": Device(9, 0, 2048, 32, 228 * KIB, 227 * KIB, _LARGE),
    "10.0": Device(10, 0, 2048, 32, 228 * KIB, 227 * KIB, _LARGE),
    "10.3": Device(10, 3, 2048, 32, 228 * KIB, 227 * KIB, _LARGE),
    "11.0": Device(11, 0, 1536, 24, 228 * KIB, 227 * KIB, _LARGE),
    "12.0": Device(12, 0, 1536, 24, 100 * KIB, 99 * KIB, _SMALL),
    "12.1": Device(12, 1, 1536, 24, 100 * KIB, 99 * KIB, _SMALL),
}


def device_for_sm(sm: int) -> Device:
    key = f"{sm // 10}.{sm % 10}"
    if key not in DEVICES:
        raise KeyError(f"no occupancy data for compute capability {key}; known: {', '.join(DEVICES)}")
    return DEVICES[key]


@dataclass(frozen=True)
class Occupancy:
    blocks_per_sm: int
    warps_per_sm: int
    #: Active warps over the most the SM can hold.
    fraction: float
    limits: dict[str, int]
    limited_by: tuple[str, ...]
    shared_per_block: int
    shared_carveout: int


INF = 1 << 30


def _round_up(x: int, unit: int) -> int:
    return -(-x // unit) * unit


def _carveout(dev: Device, need: int) -> int | None:
    """The smallest carveout, in bytes, that holds `need` bytes."""
    for kib in dev.carveouts_kib:
        if need <= kib * KIB:
            return kib * KIB
    return None


def calculate(
    dev: Device,
    block_size: int,
    registers: int,
    static_shared: int = 0,
    dynamic_shared: int = 0,
    barriers: int = 0,
    opt_in: bool = False,
) -> Occupancy:
    """Resident blocks per SM for a kernel using `registers` per thread and the
    given shared memory per block, with the default L1/shared carveout."""
    if block_size <= 0:
        raise ValueError("block size must be positive")
    warps = -(-block_size // dev.warp_size)

    # Warps.
    if block_size > dev.max_threads_per_block:
        by_warps = 0
    else:
        by_warps = (dev.max_threads_per_sm // dev.warp_size) // warps

    # Registers: per warp, rounded to the allocation unit; a block's warps are
    # spread over the sub-partitions, each with its share of the register file.
    regs_warp = _round_up(registers * dev.warp_size, dev.reg_alloc_unit)
    regs_block = regs_warp * warps
    regs_assumed = regs_warp * _round_up(warps, dev.sub_partitions)
    if regs_block > dev.regs_per_block or regs_assumed > dev.regs_per_block or registers > dev.max_regs_per_thread:
        by_regs = 0
    elif regs_warp == 0:
        by_regs = INF
    else:
        warps_per_partition = (dev.regs_per_sm // dev.sub_partitions) // regs_warp
        by_regs = (warps_per_partition * dev.sub_partitions) // warps

    # Shared memory.
    static = static_shared + dev.reserved_shared_per_block
    allocated = _round_up(static + dynamic_shared, dev.shared_alloc_unit)
    limit = dev.shared_per_block
    if opt_in and static + dynamic_shared > dev.shared_per_block:
        limit = dev.shared_per_block_optin
    limit += dev.reserved_shared_per_block
    carveout = _carveout(dev, dev.shared_per_sm) or dev.shared_per_sm
    if allocated > limit:
        by_shared = 0
    else:
        if carveout < allocated:
            carveout = _carveout(dev, allocated) or 0
        by_shared = carveout // allocated if allocated > 0 else INF

    by_blocks = dev.max_blocks_per_sm
    limits = {"warps": by_warps, "registers": by_regs, "shared memory": by_shared, "blocks": by_blocks}
    if dev.major >= 9 and barriers > 0:
        limits["barriers"] = (by_blocks * dev.barrier_blocks_factor) // barriers

    active = min(limits.values())
    limited_by = tuple(k for k, v in limits.items() if v == active)
    max_warps = dev.max_threads_per_sm // dev.warp_size
    return Occupancy(
        blocks_per_sm=active,
        warps_per_sm=active * warps,
        fraction=active * warps / max_warps,
        limits={k: (v if v < INF else -1) for k, v in limits.items()},
        limited_by=limited_by,
        shared_per_block=allocated,
        shared_carveout=carveout,
    )
