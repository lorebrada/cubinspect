"""Values read from committed cubins, as cuobjdump 13.5 reports them for the same files."""

import pytest
from conftest import DATA

from cubinspect import Cubin, CubinError


@pytest.fixture(scope="module")
def sm80():
    return Cubin.load(str(DATA / "basics_sm80.cubin"))


def test_target_and_toolkit(sm80):
    assert sm80.arch == "sm_80"
    assert sm80.toolkit == "13.5"
    assert sm80.virtual_sm == 80
    assert sm80.tool["name"] == "ptxas"
    assert sm80.tool["version"].startswith("Cuda compilation tools, release 13.5")


def test_resource_usage_matches_cuobjdump(sm80):
    # cuobjdump -res-usage basics_sm80.cubin
    assert sm80.common_usage() == {"GLOBAL": 4, "CONSTANT[4]": 8, "CONSTANT[3]": 64}
    usage = sm80.resource_usage()
    expected = {
        "spills": (32, 376, 0, 368),
        "many_registers": (40, 0, 0, 368),
        "atomics": (12, 0, 0, 360),
        "calls": (24, "UNKNOWN", 0, 364),
        "local_array": (9, 0, 0, 364),
        "bounded": (8, 0, 0, 360),
        "dyn_shared": (12, 0, 0, 360),
        "reverse_tile": (8, 0, 2048, 364),
        "vector_add": (12, 0, 0, 380),
    }
    assert set(usage) == set(expected)
    for name, (reg, stack, shared, const0) in expected.items():
        u = usage[name]
        assert (u["REG"], u["STACK"], u["SHARED"], u["CONSTANT[0]"]) == (reg, stack, shared, const0), name


def test_kernel_details(sm80):
    va = sm80.kernel("vector_add")
    assert va.entry and va.param_bytes == 28
    assert [(p.ordinal, p.offset, p.size) for p in va.params] == [(0, 0, 8), (1, 8, 8), (2, 16, 8), (3, 24, 4)]
    assert va.max_registers == 255
    assert va.instructions * 16 == va.code_bytes and va.exit_offsets
    assert sm80.kernel("bounded").max_threads == (128, 1, 1)
    assert sm80.kernel("reverse_tile").barriers == 1
    assert sm80.kernel("dyn_shared").barriers == 2
    assert sm80.kernel("calls").stack is None
    # The recursive helper is a function of its own, not an entry point.
    helpers = [k for k in sm80.kernels if not k.entry]
    assert any("helper" in k.name for k in helpers)


def test_arch_specific_targets_and_clusters():
    h = Cubin.load(str(DATA / "features_sm90a.cubin"))
    assert h.arch == "sm_90a" and h.isa_class == 1
    c = h.kernel("clustered")
    assert c.cluster == (2, 1, 1) and c.explicit_cluster and c.mbarriers == 1
    assert c.shared == 1032
    b = Cubin.load(str(DATA / "features_sm100a.cubin"))
    assert b.arch == "sm_100a"
    assert any(r.name == "EICOMPAT_ATTR_INST_TCGEN05_MMA" for r in b.compat)


def test_rejects_other_elf_machines():
    with pytest.raises(CubinError, match="EM_CUDA"):
        Cubin.load(str(DATA / "host_basics.o"))
