import json

from conftest import DATA

from cubinspect.cli import main


def test_summary(capsys):
    assert main([str(DATA / "basics_sm80.cubin")]) == 0
    out = capsys.readouterr().out
    assert "cubin for sm_80, CUDA 13.5" in out
    assert "vector_add" in out and "limited by" in out
    assert "block too large (launch bounds 128)" in out


def test_res_usage_is_cuobjdump_compatible(capsys):
    main(["--res-usage", str(DATA / "basics_sm80.cubin")])
    out = capsys.readouterr().out
    assert (
        " Function vector_add:\n  REG:12 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:380 TEXTURE:0 SURFACE:0 SAMPLER:0" in out
    )
    assert "  GLOBAL:4 CONSTANT[4]:8 CONSTANT[3]:64" in out


def test_json(capsys):
    main(["--json", "--block", "128", str(DATA / "features_sm90a.cubin")])
    data = json.loads(capsys.readouterr().out)
    k = {k["name"]: k for k in data[0]["kernels"]}
    assert data[0]["arch"] == "sm_90a"
    assert k["clustered"]["cluster"] == [2, 1, 1]
    assert k["clustered"]["occupancy"]["block"] == 128


def test_extract(tmp_path, capsys):
    main(["--extract", str(tmp_path), str(DATA / "host_basics.o")])
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["host_basics.o.0.sm_80.cubin", "host_basics.o.1.compute_90.ptx"]
    assert (tmp_path / files[0]).read_bytes() == (DATA / "basics_sm80.cubin").read_bytes()


def test_errors_are_reported(tmp_path, capsys):
    junk = tmp_path / "junk.bin"
    junk.write_bytes(b"not a binary at all")
    assert main([str(junk)]) == 1
    assert "not a cubin" in capsys.readouterr().err
