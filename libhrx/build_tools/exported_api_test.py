# Copyright 2026 The HRX Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PUBLIC_HEADERS = (
    REPO_ROOT / "libhrx/include/hrx_atomic.h",
    REPO_ROOT / "libhrx/include/hrx_base.h",
    REPO_ROOT / "libhrx/include/hrx_device.h",
    REPO_ROOT / "libhrx/include/hrx_memory.h",
    REPO_ROOT / "libhrx/include/hrx_runtime.h",
)
MACOS_EXPORTS = REPO_ROOT / "libhrx/exports/hrx_exports_macos.txt"


def public_api_names(text: str) -> set[str]:
    """Extracts function names from HRX_API declarations."""
    text = re.sub(r"^[ \t]*#[^\n]*(?:\\\n[^\n]*)*\n?", "", text, flags=re.M)
    text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)
    declarations = re.findall(r"\bHRX_API\b(.*?);", text, flags=re.S)
    if len(declarations) != len(re.findall(r"\bHRX_API\b", text)):
        raise ValueError("every HRX_API must annotate one declaration")

    names = set()
    for declaration in declarations:
        function = re.search(r"\b(hrx_[A-Za-z0-9_]+)\s*\(", declaration)
        if function is None:
            raise ValueError(f"expected an HRX API function: {declaration!r}")
        name = function.group(1)
        if name in names:
            raise ValueError(f"duplicate HRX API declaration: {name}")
        names.add(name)
    return names


def macos_export_names(text: str) -> set[str]:
    """Extracts exact HRX function names from Darwin's linker allowlist."""
    symbols = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    malformed = [
        symbol for symbol in symbols if not re.fullmatch(r"_hrx_[A-Za-z0-9_]+", symbol)
    ]
    if malformed:
        raise ValueError(f"malformed Darwin exports: {malformed}")
    if len(symbols) != len(set(symbols)):
        raise ValueError("duplicate Darwin export")
    return {symbol[1:] for symbol in symbols}


class ExportedApiTest(unittest.TestCase):
    def test_declaration_parser_handles_public_header_shape(self):
        self.assertEqual(
            public_api_names(
                """
                #define HRX_API __attribute__((visibility("default")))
                // HRX_API int hrx_commented_out(void);
                HRX_API int hrx_first(void);
                HRX_API
                const char* hrx_second(
                    void (*callback)(int));
                """
            ),
            {"hrx_first", "hrx_second"},
        )

    def test_macos_exports_match_public_api(self):
        public_names = set()
        for header in PUBLIC_HEADERS:
            header_names = public_api_names(header.read_text(encoding="utf-8"))
            duplicates = public_names & header_names
            self.assertFalse(duplicates, f"duplicate public declarations: {duplicates}")
            public_names.update(header_names)

        export_names = macos_export_names(MACOS_EXPORTS.read_text(encoding="utf-8"))
        missing = public_names - export_names
        unexpected = export_names - public_names
        self.assertFalse(
            missing or unexpected,
            f"missing exports: {sorted(missing)}; unexpected exports: {sorted(unexpected)}",
        )


if __name__ == "__main__":
    unittest.main()
