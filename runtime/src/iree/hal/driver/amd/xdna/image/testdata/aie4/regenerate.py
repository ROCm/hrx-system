#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Links the native arithmetic fixtures with LLVM-AIE tools on PATH."""

import subprocess
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
TILE = """
extern "C" void tile_entry() {
  auto lhs = reinterpret_cast<const unsigned*>(0xe1000);
  auto rhs = reinterpret_cast<const unsigned*>(0xe1100);
  auto out = reinterpret_cast<unsigned*>(0xe1200);
  for (unsigned i = 0; i < 16; ++i) out[i] = lhs[i] OP rhs[i];
  done();
}
"""

# PT_LOAD's physical address is the allocation ordinal. Its virtual address
# is the offset in that allocation. The linker emits an explicit zero tail.
LAYOUT = """
PHDRS {
  metadata 0x6c584408 FLAGS(4);
  command PT_LOAD FLAGS(4);
}
SECTIONS {
  .metadata 0 : { *(.xdna.metadata) } :metadata
  .command 0 : { *(.xdna.command) } :command
  .padding (NOLOAD) : { . = 8192; } :command
  /DISCARD/ : { *(.text) *(.comment) }
}
"""


def build(work: Path, target: str, operator: str) -> bytes:
    def run(*args):
        subprocess.run(args, cwd=work, check=True)

    triple = f"--target={target}-none-unknown-elf"
    run(
        "clang++",
        triple,
        "-std=c++20",
        "-O2",
        "-fno-unroll-loops",
        "-fno-exceptions",
        "-fno-rtti",
        f"-DOP={operator}",
        "-c",
        "tile.cc",
    )
    run(
        "ld.lld",
        "-e",
        "tile_entry",
        "-Ttext=0",
        "--oformat=binary",
        "tile.o",
        "-o",
        "tile.bin",
    )
    run("clang", triple, "-c", SOURCE / "arithmetic.s", "-o", "image.o")
    run(
        "ld.lld",
        "-s",
        "-e0",
        "--nmagic",
        "-T",
        "layout.ld",
        "image.o",
        "-o",
        "image.elf",
    )
    return (work / "image.elf").read_bytes()


def main():
    images = {}
    with tempfile.TemporaryDirectory(prefix="aie4-elf-") as temporary:
        work = Path(temporary)
        (work / "tile.cc").write_text(TILE)
        (work / "layout.ld").write_text(LAYOUT)
        for name, operator in (("add_i32", "+"), ("mul_i32", "*")):
            (work / "name.bin").write_bytes(name.encode("ascii"))
            image = build(work, "aie4a", operator)
            if image != build(work, "aie4b", operator):
                raise ValueError(
                    f"compiler produced different AIE4 variants for {name}"
                )
            images[name] = image
    for name, image in images.items():
        output = SOURCE.parent / f"{name}_aie4.xdna"
        output.write_bytes(image)
        print(f"{output.name}: {len(image):,} bytes")


if __name__ == "__main__":
    main()
