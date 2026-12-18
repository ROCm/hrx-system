# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Generates sparse Unicode 17.0 normalization tables for UAX #15.

Pass the directory containing UnicodeData.txt and DerivedNormalizationProps.txt
from https://www.unicode.org/Public/17.0.0/ucd/ to regenerate the adjacent
unicode_normalization_tables.h. NormalizationTest.txt is independent test data.
"""

import hashlib
import sys
from pathlib import Path


def read_fields(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected Unicode data in {path}")
    for line in data.decode().splitlines():
        fields = line.partition("#")[0].strip()
        if fields:
            yield fields.split(";")


def generate(directory):
    classes = {}
    mappings = {}
    compatibility = set()
    for fields in read_fields(
        directory / "UnicodeData.txt",
        "2e1efc1dcb59c575eedf5ccae60f95229f706ee6d031835247d843c11d96470c",
    ):
        scalar = int(fields[0], 16)
        if int(fields[3]):
            classes[scalar] = int(fields[3])
        if fields[5]:
            parts = fields[5].split()
            if parts[0].startswith("<"):
                compatibility.add(scalar)
                parts = parts[1:]
            mappings[scalar] = tuple(int(part, 16) for part in parts)

    excluded = set()
    for fields in read_fields(
        directory / "DerivedNormalizationProps.txt",
        "71fd6a206a2c0cdd41feb6b7f656aa31091db45e9cedc926985d718397f9e488",
    ):
        if fields[1].strip() == "Full_Composition_Exclusion":
            bounds = fields[0].split("..")
            excluded.update(range(int(bounds[0], 16), int(bounds[-1], 16) + 1))

    # Composition inverts single steps, even when decomposition takes several.
    # Algorithmic Hangul pairs have a vowel or trailing Jamo on the right.
    pairs = []
    ascii_composes = [0, 0]
    backwards = set(range(0x1161, 0x1176)) | set(range(0x11A8, 0x11C3))
    for scalar in mappings.keys() - compatibility - excluded:
        first, second = mappings[scalar]
        assert first not in classes
        if first < 128:
            ascii_composes[first >> 6] |= 1 << (first & 63)
        backwards.add(second)
        pairs.append((first << 42) | (second << 21) | scalar)
    assert len({pair >> 21 for pair in pairs}) == len(pairs)

    def expand(scalar, compatible):
        if scalar not in mappings or (not compatible and scalar in compatibility):
            return (scalar,)
        return tuple(
            part for child in mappings[scalar] for part in expand(child, compatible)
        )

    # A missing entry is an unchanged starter that cannot compose backwards.
    # Mark entries include even the identity mapping so a pending mark can
    # refer to a table position carrying both its scalar and combining class.
    keys = mappings.keys() | classes.keys() | backwards
    assert min(keys) >= 0x80 and not (compatibility & (classes.keys() | backwards))
    canonical = {k: expand(k, False) for k in keys - compatibility}
    compatible = {k: expand(k, True) for k in keys}
    # The scalar API returns the starter prefix and a view of the ordered
    # nonstarter suffix. Check that canonical expansions fit that shape.
    for sequence in canonical.values():
        starter_count = sum(c not in classes for c in sequence)
        assert starter_count <= 3 and len(sequence) <= 4
        assert all(c not in classes for c in sequence[:starter_count])
        assert starter_count or len(sequence) <= 2
    assert max(map(len, compatible.values())) <= 18

    # Store expansions longest first so shorter mappings can share suffixes.
    # Each word carries a scalar, backward composition and continuation bits,
    # and its class. Index 0 is reserved for unchanged starters.
    symbols = [0]
    indices = {}
    expansions = set(canonical.values()) | set(compatible.values())
    for sequence in sorted(expansions, key=lambda s: (-len(s), s)):
        if sequence in indices:
            continue
        last_class = 0
        for i, scalar in enumerate(sequence):
            assert not 0xAC00 <= scalar <= 0xD7A3
            combining_class = classes.get(scalar, 0)
            assert not combining_class or last_class <= combining_class
            last_class = combining_class
            indices[sequence[i:]] = len(symbols)
            symbols.append(
                scalar
                | (int(scalar in backwards) << 21)
                | (int(i + 1 < len(sequence)) << 22)
                | (combining_class << 24)
            )

    # Only a few canonical expansions themselves contain compatibility
    # characters. Those inputs select between two different expansion starts.
    entries = {}
    alternatives = []
    for scalar in sorted(keys):
        kd = indices[compatible[scalar]]
        if scalar in compatibility:
            entries[scalar] = 0x8000 | kd
        elif canonical[scalar] == compatible[scalar]:
            entries[scalar] = kd
        else:
            entries[scalar] = 0x4000 | len(alternatives)
            alternatives.extend((indices[canonical[scalar]], kd))
    assert len(symbols) <= 0x4000 and len(alternatives) <= 0x4000

    # A nonempty 256-scalar page has four presence masks. The population
    # count below a present bit gives its offset within that mask's entries.
    pages = [0] * ((max(keys) >> 8) + 1)
    masks = []
    starts = []
    offsets = []
    for page in sorted({k >> 8 for k in keys}):
        pages[page] = len(masks) // 4 + 1
        for first in range(page << 8, (page + 1) << 8, 64):
            masks.append(0)
            starts.append(len(offsets))
            for scalar in range(first, first + 64):
                if scalar in entries:
                    masks[-1] |= 1 << (scalar - first)
                    offsets.append(entries[scalar])
    assert len(offsets) == len(keys) <= 0xFFFF and max(pages) < 256

    lines = [
        "// Generated by generate_unicode_normalization.py from Unicode 17.0.0.",
        "// Copyright 1991-2025 Unicode, Inc. See LICENSE.unicode.",
        "// SPDX-License-Identifier: Unicode-3.0",
        "",
        "#ifndef IREE_BASE_INTERNAL_UNICODE_NORMALIZATION_TABLES_H_",
        "#define IREE_BASE_INTERNAL_UNICODE_NORMALIZATION_TABLES_H_",
        "",
        "#include <stdint.h>",
        "",
        "// clang-format off",
    ]
    for name, values, width in (
        ("pages", pages, 8),
        ("masks", masks, 64),
        ("starts", starts, 16),
        ("offsets", offsets, 16),
        ("alternatives", alternatives, 16),
        ("symbols", symbols, 32),
        ("ascii_composes", ascii_composes, 64),
        ("pairs", sorted(pairs), 64),
    ):
        lines.extend(["", f"static const uint{width}_t iree_unicode_{name}[] = {{"])
        columns = 108 // (3 + width // 4)
        for i in range(0, len(values), columns):
            row = values[i : i + columns]
            lines.append("    " + ",".join(f"0x{v:0{width // 4}X}" for v in row) + ",")
        lines.append("};")
    lines.extend(["", "#endif  // IREE_BASE_INTERNAL_UNICODE_NORMALIZATION_TABLES_H_"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path(__file__).with_name("unicode_normalization_tables.h").write_text(
        generate(Path(sys.argv[1]))
    )
