# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Project AIE2 array-program descriptors into immutable compiler tables."""

import argparse
from pathlib import Path

from loom.gen.support.files import write_text_file
from loom.gen.target.low.low_descriptors import generate_descriptor_set
from loom.target.arch.amd.xdna.aie2.array_descriptors import (
    AIE2_ARRAY_DESCRIPTOR_SET,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    generated = generate_descriptor_set(AIE2_ARRAY_DESCRIPTOR_SET)
    write_text_file(args.header, generated.header)
    write_text_file(args.source, generated.source)


if __name__ == "__main__":
    main()
