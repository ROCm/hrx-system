# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compose AIE register shuffles and verify every route against byte coordinates."""

import argparse
from collections import deque
from math import prod
from pathlib import Path

from loom.gen.support.files import write_text_file
from loom.gen.support.generated_file import line_comment_header

# (cell bytes, rows, columns) -> AIE2P and AIE4 VSHUFFLE controls.
# These are the LLVM-AIE T<bits>_<rows>x<columns> modes. A 128-byte
# mode has consecutive low and high controls. Smaller modes repeat.
_MODES = {
    (2, 2, 4): (41, 101),
    (2, 4, 2): (40, 87),
    (1, 4, 8): (47, 75),
    (1, 8, 4): (46, 89),
    (2, 2, 8): (43, 77),
    (2, 4, 4): (39, 91),
    (2, 8, 2): (42, 105),
    (1, 4, 16): (37, 58),
    (1, 8, 8): (35, 72),
    (1, 16, 4): (36, 86),
    (2, 2, 16): (45, 60),
    (2, 4, 8): (29, 74),
    (2, 8, 4): (28, 88),
    (2, 16, 2): (44, 102),
    (4, 2, 8): (None, 76),
    (4, 4, 4): (34, 90),
    (4, 8, 2): (None, 104),
    (8, 2, 4): (None, 92),
    (8, 4, 2): (None, 106),
    (1, 2, 64): (20, 98),
    (1, 64, 2): (0, 28),
    (2, 2, 32): (18, 82),
    (2, 4, 16): (26, 68),
    (2, 8, 8): (52, 54),
    (2, 16, 4): (24, 40),
    (2, 32, 2): (2, 26),
    (4, 2, 16): (16, 66),
    (4, 4, 8): (32, 52),
    (4, 8, 4): (30, 38),
    (4, 16, 2): (4, 24),
    (8, 2, 8): (14, 50),
    (8, 4, 4): (None, 36),
    (8, 8, 2): (6, 22),
    (16, 2, 4): (12, 34),
    (16, 4, 2): (8, 20),
    (32, 2, 2): (10, 18),
}

_Shape = tuple[int, int, int]
_EXCHANGE = (64, 2, 2)  # Rename four X packets from [0, 1, 2, 3] to [0, 2, 1, 3].


def _axis_bits(shape: _Shape) -> tuple[int, int, int]:
    """Two adjacent bit fields of a byte address, column below row."""
    cell, rows, columns = (v.bit_length() - 1 for v in shape)
    return cell, cell + columns, cell + columns + rows


def _exchange(bits: bytes, fields: tuple[int, int, int]) -> bytes:
    start, split, end = fields
    return bits[:start] + bits[split:end] + bits[start:split] + bits[end:]


def _routes(width: int, modes: dict[_Shape, int]) -> dict[_Shape, tuple[_Shape, ...]]:
    # Search permutations of at most eight bit positions. A step either
    # shuffles each live packet or exchanges the middle two packet names.
    # A shorter tile never needs a larger carrier than its containing X.
    identity = bytes(range(width))
    wanted = {}
    for end in range(2 if width == 6 else width, width + 1):
        for split in range(1, end):
            for start in range(split):
                key = _exchange(identity, (start, split, end))
                wanted[key] = (1 << start, 1 << (end - split), 1 << (split - start))
    steps = [(m, _axis_bits(m)) for m in modes if prod(m) <= 1 << width]
    if width == 8:
        steps.append((_EXCHANGE, _axis_bits(_EXCHANGE)))
    paths: dict[bytes, tuple[_Shape, ...]] = {identity: ()}
    pending = deque([identity])
    missing = set(wanted)
    while pending and missing:
        bits = pending.popleft()
        for shape, fields in steps:
            next_bits = _exchange(bits, fields)
            if next_bits not in paths:
                paths[next_bits] = (*paths[bits], shape)
                pending.append(next_bits)
                missing.discard(next_bits)
    if missing:
        raise ValueError(f"unroutable transposes: {[wanted[k] for k in sorted(missing)]}")
    return {shape: paths[key] for key, shape in wanted.items()}


def _transpose(source: bytes, shape: _Shape) -> bytes:
    cell, rows, columns = shape
    result = bytearray()
    for tile in range(0, len(source), prod(shape)):
        for column in range(columns):
            for row in range(rows):
                offset = tile + (row * columns + column) * cell
                result.extend(source[offset : offset + cell])
    return bytes(result)


def _table(arch: str, modes: dict[_Shape, int]) -> list[str]:
    controls = set()
    for shape, low in modes.items():
        pair = prod(shape) == 128
        for control in range(low, low + 1 + pair):
            if control in controls or not (0 if pair else 1) <= control < 127:
                raise ValueError(f"invalid {arch} control {control} for {shape}")
            controls.add(control)

    lines = [f"const loom_aie_transpose_route_t loom_{arch}_transpose_routes[] = {{"]
    for width in (6, 7, 8):
        for shape, path in _routes(width, modes).items():
            source = bytes(range(1 << width))
            result = source
            sequence = []
            for step in path:
                result = _transpose(result, step)
                if step == _EXCHANGE:
                    sequence.append("LOOM_AIE_TRANSPOSE_EXCHANGE")
                elif prod(step) == 128:
                    sequence.append(f"LOOM_AIE_TRANSPOSE_PAIR | {modes[step]}")
                else:
                    sequence.append(str(modes[step]))
            if result != _transpose(source, shape) or len(path) > 4:
                raise ValueError(f"invalid {arch} route for {shape}: {path}")
            cell, rows, columns = shape
            lines.append("  {{" + ", ".join(sequence) + f"}}}},  // T{8 * cell}_{rows}x{columns}")
    return [*lines, "};"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = list(line_comment_header("//", generator="loom.gen.target.arch.amd.xdna.transpose_routes"))
    for index, arch in enumerate(("aie2p", "aie4")):
        modes = {shape: v[index] for shape, v in _MODES.items() if v[index] is not None}
        lines.extend(_table(arch, modes))
    write_text_file(args.output, "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
