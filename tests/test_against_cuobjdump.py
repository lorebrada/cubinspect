"""cubinspect against NVIDIA's cuobjdump, on freshly compiled kernels.

For every cubin of tools/corpus compiled for sm_75 to sm_120a: the ELF header
line, the section table, every attribute record (name, format and value), and
the full `-res-usage` report must match. For fatbins in every compression mode
and for a host object: the entries must be the ones cuobjdump lists, byte for
byte the files it extracts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nvtools
import pytest

import cubinspect
from cubinspect import Cubin, nvinfo

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))

pytestmark = pytest.mark.skipif(
    nvtools.tool("cuobjdump") is None or nvtools.tool("nvcc") is None,
    reason="needs nvcc and cuobjdump (pip install nvidia-cuda-nvcc nvidia-cuda-cuobjdump nvidia-cuda-cccl)",
)


@pytest.fixture(scope="session")
def corpus(tmp_path_factory) -> list[Path]:
    import build_corpus

    return build_corpus.build(tmp_path_factory.mktemp("corpus"))


def cubins(corpus):
    return [p for p in corpus if p.suffix == ".cubin"]


def numbers(r: nvinfo.Record) -> list[int] | str:
    v = r.decode()
    if v is None:
        return []
    if isinstance(v, str):
        return [int(x) for x in v.split(".")] if v[0].isdigit() else v
    if isinstance(v, int):
        return [v]
    if isinstance(v, dict):
        if r.code == 0x17:
            return [v[k] for k in ("index", "ordinal", "offset", "size", "log_alignment", "space", "cbank")]
        if r.code == 0x0A:
            return r.words()
        return [v["symbol"], v["value"]]
    if r.code == 0x55:
        return [a["offset"] for a in v]
    return list(v)


def test_headers_sections_and_attributes(corpus):
    checked = 0
    for path in cubins(corpus):
        c = Cubin.load(str(path))
        text = nvtools.run("cuobjdump", "-elf", str(path))
        hdr = nvtools.elf_header(text)
        assert hdr["sm"] == c.arch[3:], path.name
        assert hdr["toolkit"] == c.toolkit, path.name
        assert [(s.index, s.name, s.size) for s in c.elf.sections[1:]] == [
            (r["index"], r["name"], r["size"]) for r in nvtools.sections(text)
        ], path.name
        attrs = nvtools.attribute_sections(text)
        for s in c.elf.sections:
            if not (s.name.startswith(".nv.info") or s.name == ".nv.compat"):
                continue
            mine = nvinfo.parse(c.elf.contents(s), compat=s.name == ".nv.compat")
            theirs = attrs[s.name]
            assert len(mine) == len(theirs), f"{path.name} {s.name}"
            for r, t in zip(mine, theirs, strict=True):
                assert (r.name if r.known else "unknown Attribute") == t["name"], f"{path.name} {s.name}"
                assert r.format_name == t["format"], f"{path.name} {s.name} {r.name}"
                expected = nvtools.value_numbers(t["value"])
                if r.format == nvinfo.EIFMT_SVAL and not t["value"]:
                    continue  # cuobjdump prints nothing for this payload
                got = numbers(r)
                if isinstance(got, str):
                    assert t["value"].split()[-1] == got
                else:
                    assert got == expected, f"{path.name} {s.name} {r.name}"
                checked += 1
    assert checked > 1000


def test_resource_usage(corpus):
    for path in cubins(corpus):
        c = Cubin.load(str(path))
        common, funcs = nvtools.res_usage(nvtools.run("cuobjdump", "-res-usage", str(path)))
        assert {k: str(v) for k, v in c.common_usage().items()} == common, path.name
        mine = {name: {k: str(v) for k, v in u.items()} for name, u in c.resource_usage().items()}
        assert mine == funcs, path.name


@pytest.mark.parametrize(
    "name",
    ["basics_none.fatbin", "basics_speed.fatbin", "basics_size.fatbin", "basics_balance.fatbin", "host_basics.o"],
)
def test_fatbin_entries_match_extraction(corpus, tmp_path, name):
    pytest.importorskip("zstandard") if "speed" not in name and "none" not in name and sys.version_info < (
        3,
        14,
    ) else None
    path = next(p for p in corpus if p.name == name)
    nvtools.run("cuobjdump", "-xelf", "all", "-xptx", "all", str(path), cwd=str(tmp_path))
    extracted = sorted(tmp_path.iterdir())
    items = cubinspect.load(str(path))
    assert len(items) == len(extracted)
    theirs = sorted(p.read_bytes() for p in extracted)
    assert sorted(i.raw for i in items) == theirs
