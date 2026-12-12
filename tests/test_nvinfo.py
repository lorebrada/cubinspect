import struct

import pytest

from cubinspect import nvinfo


def rec(fmt, code, field, payload=b""):
    return bytes([fmt, code]) + struct.pack("<H", field) + payload


def test_parses_every_format():
    data = (
        rec(nvinfo.EIFMT_NVAL, 0x3E, 0)
        + rec(nvinfo.EIFMT_BVAL, 0x09, 1, b"")
        + rec(nvinfo.EIFMT_HVAL, 0x19, 0x1C)
        + rec(nvinfo.EIFMT_SVAL, 0x2F, 8, struct.pack("<II", 7, 40))
    )
    rs = nvinfo.parse(data)
    assert [(r.name, r.format_name) for r in rs] == [
        ("EIATTR_EXPLICIT_CLUSTER", "EIFMT_NVAL"),
        ("EIATTR_0x09", "EIFMT_BVAL"),
        ("EIATTR_CBANK_PARAM_SIZE", "EIFMT_HVAL"),
        ("EIATTR_REGCOUNT", "EIFMT_SVAL"),
    ]
    assert rs[2].decode() == 0x1C
    assert rs[3].decode() == {"symbol": 7, "value": 40}


def test_kernel_parameter_layout():
    # As cuobjdump prints it: Index 0x0, Ordinal 0x3, Offset 0x18, Size 0x4, cbank 0x1f.
    payload = struct.pack("<IHHI", 0, 3, 0x18, 0x0011F000)
    r = nvinfo.parse(rec(nvinfo.EIFMT_SVAL, 0x17, 12, payload))[0]
    assert r.decode() == {
        "index": 0,
        "ordinal": 3,
        "offset": 0x18,
        "size": 4,
        "log_alignment": 0,
        "space": 0,
        "cbank": 0x1F,
    }


def test_compat_names_and_finalizer_version():
    rs = nvinfo.parse(rec(nvinfo.EIFMT_BVAL, 0x09, 1) + rec(nvinfo.EIFMT_HVAL, 0x0E, 0x440), compat=True)
    assert rs[0].name == "EICOMPAT_ATTR_CUDA_ACCELERATOR_TARGET" and rs[0].decode() == 1
    assert rs[1].decode() == "1.1.0"


@pytest.mark.parametrize("data", [b"\x04\x2f\x08\x00\x01\x00", b"\x04\x2f", b"\x07\x01\x00\x00"])
def test_rejects_damaged_sections(data):
    with pytest.raises(nvinfo.NvInfoError):
        nvinfo.parse(data)
