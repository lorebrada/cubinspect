"""Decompression of LZ4 blocks, the format fatbinary uses with --compress-mode=speed.

An LZ4 block is a sequence of sequences. Each starts with a token whose high
nibble is a literal length and low nibble a match length minus four; a nibble of
15 continues in extra bytes of 255. The literals follow, then a two-byte
little-endian offset back into the output, and the match is copied from there,
possibly overlapping itself. The last sequence has literals only.
"""

from __future__ import annotations


class LZ4Error(ValueError):
    """The input is not a valid LZ4 block."""


def decompress_block(src: bytes, size: int) -> bytes:
    """Decompress one LZ4 block whose decompressed size is known."""
    out = bytearray()
    i, n = 0, len(src)
    while i < n:
        token = src[i]
        i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                if i >= n:
                    raise LZ4Error("literal length runs past the input")
                b = src[i]
                i += 1
                lit += b
                if b != 255:
                    break
        if i + lit > n:
            raise LZ4Error("literals run past the input")
        out += src[i : i + lit]
        i += lit
        if i >= n:
            break  # the last sequence has no match
        if i + 2 > n:
            raise LZ4Error("truncated match offset")
        offset = src[i] | (src[i + 1] << 8)
        i += 2
        if offset == 0 or offset > len(out):
            raise LZ4Error(f"match offset {offset} outside the {len(out)} bytes written")
        match = (token & 0xF) + 4
        if (token & 0xF) == 15:
            while True:
                if i >= n:
                    raise LZ4Error("match length runs past the input")
                b = src[i]
                i += 1
                match += b
                if b != 255:
                    break
        start = len(out) - offset
        if match <= offset:
            out += out[start : start + match]
        else:
            # The copy overlaps what it writes: repeat the last `offset` bytes.
            for k in range(match):
                out.append(out[start + k])
        if len(out) > size:
            raise LZ4Error(f"output exceeds the declared {size} bytes")
    if len(out) != size:
        raise LZ4Error(f"decompressed {len(out)} bytes, expected {size}")
    return bytes(out)
