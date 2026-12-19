# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE2P configured vector data-path control words."""

# AIE2P crRnd encoding for IEEE round-to-nearest, ties-to-even conversion.
BF16_CONVERSION_ROUNDING = 12

# T8_2x64_lo interleaves the low thirty-two byte lanes of two X carriers.
I8_INTERLEAVE_CONTROL = 20


def vector_data_path_control(
    *,
    sign_x: bool,
    sign_y: bool,
    accumulator_mode: int,
    multiplication_mode: int,
    compute_mode: int,
) -> int:
    """Encodes the shared AIE2P vector multiply/accumulate control word."""

    if accumulator_mode < 0 or accumulator_mode > 0b11:
        raise ValueError("AIE2P accumulator mode must fit two bits")
    if multiplication_mode < 0 or multiplication_mode > 0b11:
        raise ValueError("AIE2P multiplication mode must fit two bits")
    if compute_mode < 0 or compute_mode > 0b111:
        raise ValueError("AIE2P compute mode must fit three bits")
    return (
        int(sign_x) << 9
        | int(sign_y) << 8
        | accumulator_mode << 1
        | multiplication_mode << 3
        | compute_mode << 5
    )


def halfword_product_control(*, sign_x: bool, sign_y: bool) -> int:
    """Multiplies 32 halfword pairs into 64-bit accumulator lanes."""

    return vector_data_path_control(
        sign_x=sign_x,
        sign_y=sign_y,
        accumulator_mode=1,
        multiplication_mode=3,
        compute_mode=2,
    )


# Shared configured-add mode for native binary32 accumulator arithmetic.
F32_ACCUMULATOR_ADD_CONTROL = vector_data_path_control(
    sign_x=False,
    sign_y=False,
    accumulator_mode=2,
    multiplication_mode=3,
    compute_mode=1,
)
