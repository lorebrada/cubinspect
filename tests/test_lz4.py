import pytest

from cubinspect.lz4 import LZ4Error, decompress_block


def test_literals_only():
    assert decompress_block(b"\x50hello", 5) == b"hello"


def test_overlapping_match_repeats_a_pattern():
    # "ab" then a match of 10 at offset 2: the copy reads what it writes.
    block = bytes([0x26]) + b"ab" + bytes([2, 0]) + bytes([0x00])
    assert decompress_block(block, 12) == b"ab" * 6


def test_long_lengths_continue_in_extra_bytes():
    literal = bytes(range(20))
    # literal length 15 + 5, then a match of 4 + 15 + 1 = 20 at offset 20, then an empty last sequence.
    block = bytes([0xFF, 5]) + literal + bytes([20, 0, 1]) + bytes([0x00])
    assert decompress_block(block, 40) == literal * 2


@pytest.mark.parametrize(
    "block, size",
    [
        (b"\x50hel", 5),  # literals cut short
        (bytes([0x10]) + b"a" + bytes([5, 0]), 10),  # offset beyond the output
        (b"\x50hello", 6),  # wrong declared size
    ],
)
def test_rejects_bad_blocks(block, size):
    with pytest.raises(LZ4Error):
        decompress_block(block, size)
