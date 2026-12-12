import hashlib
import importlib.util
import sys

import pytest
from conftest import DATA

import cubinspect
from cubinspect import fatbin

HAVE_ZSTD = sys.version_info >= (3, 14) or importlib.util.find_spec("zstandard") is not None
SM80 = (DATA / "basics_sm80.cubin").read_bytes()


def test_lz4_fatbin_holds_the_same_cubin_and_ptx():
    # fatbinary --compress-all --compress-mode=speed: both entries are LZ4.
    (c,) = fatbin.parse_all((DATA / "basics_speed.fatbin").read_bytes())
    assert [(e.target, e.compression) for e in c.entries] == [("sm_80", "lz4"), ("compute_90", "lz4")]
    assert c.entries[0].data() == SM80
    ptx = c.entries[1].data()
    # 33,530 bytes, as cuobjdump -xptx extracts it.
    assert len(ptx) == 33530 and b".version 9.5" in ptx and b".target sm_90" in ptx
    assert (c.entries[1].major, c.entries[1].minor) == (9, 5)


@pytest.mark.skipif(not HAVE_ZSTD, reason="needs Python 3.14 or the zstandard package")
def test_zstd_fatbin():
    (c,) = fatbin.parse_all((DATA / "basics_size.fatbin").read_bytes())
    assert [e.compression for e in c.entries] == ["zstd", "zstd"]
    assert hashlib.sha256(c.entries[0].data()).digest() == hashlib.sha256(SM80).digest()


def test_host_object_carries_a_fatbin():
    items = cubinspect.load(str(DATA / "host_basics.o"))
    assert [(i.entry.target, i.cubin is not None) for i in items] == [("sm_80", True), ("compute_90", False)]
    assert items[0].raw == SM80


def test_damaged_containers_are_reported():
    data = (DATA / "basics_speed.fatbin").read_bytes()
    with pytest.raises(fatbin.FatbinError):
        fatbin.parse_container(data[:100])
    with pytest.raises(fatbin.FatbinError, match="magic"):
        fatbin.parse_container(b"\0" * 32)
