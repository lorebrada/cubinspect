# cubinspect

[![CI](https://github.com/lorebrada/cubinspect/actions/workflows/ci.yml/badge.svg)](https://github.com/lorebrada/cubinspect/actions/workflows/ci.yml)

A reader for NVIDIA CUDA binaries in pure Python, with no dependencies and no CUDA toolkit or GPU needed. It opens cubins, fatbins (including LZ4 and Zstandard compressed ones), and host objects, libraries and executables that carry fatbins inside. For every kernel it reports what a launch needs: registers, stack, shared and constant memory, parameters, launch bounds, cluster dimensions and barriers. Its occupancy calculator follows NVIDIA's.

I wanted to look inside the binaries that ship in Python wheels without installing a toolkit, and to know which of the numbers I was reading I could trust. So every field it reads is checked against `cuobjdump` on freshly compiled kernels for every target from sm_75 to sm_120a.

## Example

```
$ cubinspect tests/data/basics_sm80.cubin
tests/data/basics_sm80.cubin: cubin for sm_80, CUDA 13.5 (Cuda compilation tools, release 13.5, V13.5.79)
  module: GLOBAL 4, CONSTANT[4] 8, CONSTANT[3] 64
  kernel                       regs  stack  shared  const0 params  instr  occupancy at 256 threads
  spills                         32    376       0     368     16    592  100%, 8 blocks, limited by warps and registers
  many_registers                 40      0       0     368     16    344  75%, 6 blocks, limited by registers
  atomics                        12      0       0     360      8     32  100%, 8 blocks, limited by warps
  calls                          24      ?       0     364     12     48  100%, 8 blocks, limited by warps
  local_array                     9      0       0     364     12    216  100%, 8 blocks, limited by warps
  bounded                         8      0       0     360      8     24  block too large (launch bounds 128)
  dyn_shared                     12      0       0     360      8     48  100%, 8 blocks, limited by warps
  reverse_tile                    8      0    2048     364     12     32  100%, 8 blocks, limited by warps
  vector_add                     12      0       0     380     28     32  100%, 8 blocks, limited by warps
```

`?` is a stack ptxas could not bound, here because `calls` is recursive. Other options:

- `--res-usage` prints the same report as `cuobjdump -res-usage`.
- `--nvinfo` dumps every attribute record and `--sections` lists the ELF sections.
- `--json` gives everything in machine-readable form.
- `--extract DIR` writes out every cubin and PTX found in a fatbin, an object or a shared library.

From Python:

```python
import cubinspect

for item in cubinspect.load("libsomething.so"):
    if item.cubin:
        for k in item.cubin.kernels:
            print(item.cubin.arch, k.name, k.registers, k.shared, k.max_threads)

dev = cubinspect.DEVICES["9.0"]
print(cubinspect.occupancy.calculate(dev, block_size=256, registers=64).fraction)   # 0.5
```

## What is in a CUDA binary

A **cubin** is an ELF file for machine `EM_CUDA` (190):

- Each kernel's code is in `.text.<kernel>`, at 16 bytes per instruction.
- Its parameters are in `.nv.constant0.<kernel>` and its static shared memory in `.nv.shared.<kernel>`.
- Its attributes are in `.nv.info.<kernel>`.
- Register counts and stack sizes for every function sit together in the module-wide `.nv.info`, keyed by symbol.

The attribute sections are runs of records with a four-byte header: a format, an attribute code and a 16-bit field that is either the value or the length of a payload. The 29 attribute names in [`nvinfo.py`](src/cubinspect/nvinfo.py) are the ones `cuobjdump` prints, matched code by code. Codes it doesn't name are reported by number.

A few things I only learned by compiling the same kernels for every target and diffing:

- With ELF ABI version 8 (CUDA 12 onward) the SM number sits in bits 8 to 15 of `e_flags`, not in the low byte.
- The `a` of `sm_90a` and `sm_100a` is not in the ELF flags at all. It lives in a separate `.nv.compat` section, as `EICOMPAT_ATTR_CUDA_ACCELERATOR_TARGET = 1`, in the same record format. That section also gives sm_120 a different ISA class (2) from sm_90 and sm_100 (1).
- Family targets such as `sm_100f` and `sm_120f` produce cubins identical in header and compatibility records to plain `sm_100` and `sm_120`.
- On sm_90 and later, ptxas sometimes counts the 1 KiB of shared memory the system reserves per block inside a kernel's `.nv.shared` section. cubinspect reports it as found.

A **fatbin** is a 16-byte header (magic `0xBA55ED50`) followed by entries, each with a 64-byte header (80 for PTX). The entry header holds the kind, the SM number, the PTX ISA version for PTX entries, sizes and flags. Flag `0x2000` marks an LZ4 block and `0x8000` a Zstandard frame. [`fatbin.py`](src/cubinspect/fatbin.py) has the layout field by field. LZ4 is decoded by [`lz4.py`](src/cubinspect/lz4.py). Zstandard uses the standard library from Python 3.14, or the `zstandard` package before that. Host binaries keep their fatbins in `.nv_fatbin`, or in `__nv_relfatbin` for relocatable device code.

## How it is tested

- **Against cuobjdump** ([`tests/test_against_cuobjdump.py`](tests/test_against_cuobjdump.py)). The kernels in [`tools/corpus`](tools/corpus) cover shared memory, barriers, launch bounds, spills, recursion, atomics, constant memory, tensor cores, warp intrinsics, cooperative groups, clusters and mbarriers. They are compiled with nvcc for 12 targets (sm_75, 80, 86, 89, 90, 90a, 100, 100a, 103a, 110, 120 and 120a). For all 24 cubins the test checks the following against cuobjdump:
  - the target and toolkit in the ELF header line;
  - the whole section table;
  - all 2,899 attribute records, by name, format and value;
  - the complete `-res-usage` report.

  The fatbins, in all four compression modes, and a host object must contain exactly the entries `cuobjdump -xelf -xptx` extracts, byte for byte. NVIDIA's compilers come from PyPI (`pip install nvidia-cuda-nvcc nvidia-cuda-cuobjdump nvidia-cuda-cccl`), so CI runs all of this on a machine without a GPU.
- **Against cuda_occupancy.h** ([`tests/test_occupancy.py`](tests/test_occupancy.py)). A small C++ driver feeds 100,800 combinations of architecture, block size, registers, static and dynamic shared memory, barriers and opt-in to NVIDIA's header-only occupancy calculator. Every answer must equal cubinspect's. The test fails if any one entry of the device table is wrong, which I checked by breaking one on purpose.
- **Offline**, with committed binaries in [`tests/data`](tests/data): known values for each kernel, both compression formats, extraction from an object file, and damaged inputs for the ELF, attribute, LZ4 and fatbin parsers.

## Limitations

- Attribute names cover only the codes seen in the corpus. A binary built with other features will show some attributes by number until a kernel that produces them is added to the corpus.
- Only ELF ABI version 8 (CUDA 12 and later) has been checked. Older cubins should parse, but their targets come from a different field that I haven't been able to test.
- No disassembly. `nvdisasm` and `cuobjdump -sass` do that, and the instruction encodings are not documented.
- Texture, surface and sampler counts are always 0. Modern kernels use bindless handles and don't have them.
- The occupancy model assumes the default split between L1 and shared memory, and it ignores how clusters are scheduled across SMs. The device table covers compute capability 7.5 to 12.1 except 8.7, whose values the programming guide does not state clearly.

## License

MIT
