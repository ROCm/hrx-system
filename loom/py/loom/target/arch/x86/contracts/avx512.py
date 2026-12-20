# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""x86 AVX512 source-to-low contract fragment."""

from __future__ import annotations

from collections.abc import Sequence

from loom.dialect.scalar import ALL_SCALAR_OPS
from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.view import ALL_VIEW_OPS
from loom.target.arch.x86.contracts.avx512_predicate import (
    avx512_predicate_rules,
)
from loom.target.arch.x86.contracts.float_conversion import float_conversion_rules
from loom.target.arch.x86.contracts.float_integer import (
    avx512_scalar_float_integer_rules,
    avx512_vector_float_integer_rules,
)
from loom.target.arch.x86.contracts.float_narrowing import (
    packed_fraction_narrowing_rules,
)
from loom.target.arch.x86.contracts.float_roots import (
    scalar_float_root_rules,
    vector_float_root_rules,
)
from loom.target.arch.x86.contracts.float_rounding import float_rounding_rules
from loom.target.arch.x86.contracts.floating_extrema import (
    avx512_float_extrema_rules,
)
from loom.target.arch.x86.contracts.floating_reduction import (
    avx512_float_dot_rules,
    avx512_float_reduction_rules,
)
from loom.target.arch.x86.contracts.half_conversion import half_conversion_rules
from loom.target.arch.x86.contracts.integer_float import (
    avx512_integer_float_rules,
    avx512_vector_integer_float_rules,
)
from loom.target.arch.x86.contracts.integer_reduction import (
    avx512_integer_reduction_rules,
)
from loom.target.arch.x86.contracts.integer_rotation import (
    avx512_vector_rotation_rules,
)
from loom.target.arch.x86.contracts.interleave import (
    deinterleave_rules,
    interleave_rules,
)
from loom.target.arch.x86.contracts.lane_movement import (
    avx512_lane_movement_rules,
)
from loom.target.arch.x86.contracts.memory import (
    x86_scalar_float_memory_rules,
    x86_vector_memory_rules,
)
from loom.target.arch.x86.contracts.packed_dot import integer_dot_pair_rules
from loom.target.arch.x86.contracts.predicate_bitstream import (
    avx512_predicate_bitpack_rules,
)
from loom.target.arch.x86.contracts.scalar_float import scalar_bit_transfer_rules
from loom.target.arch.x86.contracts.shuffle import avx512_shuffle_rules
from loom.target.arch.x86.contracts.vector_arithmetic import (
    avx512_vector_arithmetic_rules,
)
from loom.target.arch.x86.contracts.vector_construction import (
    avx512_vector_construction_rules,
)
from loom.target.arch.x86.contracts.vector_integer_conversion import (
    avx512_vector_integer_narrowing_rules,
    vector_integer_widening_rules,
)
from loom.target.arch.x86.contracts.vector_integer_count import (
    avx512_vector_integer_count_rules,
)
from loom.target.arch.x86.descriptors import X86_AVX512_CORE_DESCRIPTOR_SET
from loom.target.arch.x86.vector_families import (
    AVX512_CARRIER_VECTOR_BIT_WIDTHS,
    AVX512_FLOAT_ROOT_FAMILIES,
    AVX512_FLOAT_ROUNDING_FAMILIES,
    AVX512_ROOT_VECTOR_BIT_WIDTHS,
    AVX512_SCALAR_FLOAT_ROOT_FAMILIES,
    AVX512_VECTOR_BIT_WIDTHS,
)
from loom.target.contracts import (
    ContractCase,
    ContractFragment,
    DescriptorRule,
    GuardDiagnostic,
    descriptor_by_key,
)
from loom.target.low_descriptors import Descriptor

_SOURCE_MEMORY_DIAGNOSTIC = GuardDiagnostic(
    subject_role="source-memory",
    subject_name="x86-avx512",
    constraint_key="x86.avx512.source_memory",
)


def _descriptor(key: str) -> Descriptor:
    return descriptor_by_key(X86_AVX512_CORE_DESCRIPTOR_SET, key)


def _memory_rules() -> tuple[DescriptorRule, ...]:
    return x86_vector_memory_rules(
        _descriptor,
        descriptor_key_prefix="x86.avx512",
        vector_bit_widths=(8, 16, 32, 64, 128, 256, 512),
        priority=1,
        diagnostic=_SOURCE_MEMORY_DIAGNOSTIC,
    )


def _cases() -> Sequence[ContractCase]:
    exact_roots = tuple(
        family for family in AVX512_FLOAT_ROOT_FAMILIES if not family.approximate
    )
    approximate_roots = tuple(
        family for family in AVX512_FLOAT_ROOT_FAMILIES if family.approximate
    )
    return (
        *scalar_bit_transfer_rules(
            _descriptor, descriptor_key_prefix="x86.avx512", priority=1
        ),
        *x86_scalar_float_memory_rules(
            _descriptor,
            descriptor_key_prefix="x86.avx512",
            priority=1,
            diagnostic=_SOURCE_MEMORY_DIAGNOSTIC,
        ),
        *avx512_integer_float_rules(_descriptor),
        *float_rounding_rules(
            _descriptor,
            descriptor_key_prefix="x86.avx512",
            families=AVX512_FLOAT_ROUNDING_FAMILIES,
            vector_bit_widths=AVX512_CARRIER_VECTOR_BIT_WIDTHS,
            priority=1,
        ),
        *avx512_vector_integer_float_rules(_descriptor),
        *avx512_scalar_float_integer_rules(_descriptor),
        *avx512_vector_float_integer_rules(_descriptor),
        *float_conversion_rules(_descriptor, evex=True),
        *packed_fraction_narrowing_rules(_descriptor, evex=True),
        *half_conversion_rules(_descriptor, evex=True),
        *avx512_vector_construction_rules(_descriptor),
        *interleave_rules(_descriptor, evex=True),
        *deinterleave_rules(_descriptor, evex=True),
        *vector_integer_widening_rules(
            _descriptor,
            descriptor_key_prefix="x86.avx512",
            source_vector_bit_widths=AVX512_CARRIER_VECTOR_BIT_WIDTHS,
            result_vector_bit_widths=(512,),
        ),
        *avx512_vector_integer_narrowing_rules(_descriptor),
        *avx512_vector_integer_count_rules(_descriptor),
        *avx512_vector_rotation_rules(_descriptor),
        *avx512_predicate_rules(_descriptor),
        *avx512_predicate_bitpack_rules(_descriptor),
        *avx512_vector_arithmetic_rules(_descriptor),
        *scalar_float_root_rules(
            _descriptor,
            descriptor_key_prefix="x86.avx512",
            families=AVX512_SCALAR_FLOAT_ROOT_FAMILIES,
            priority=1,
        ),
        *vector_float_root_rules(
            _descriptor,
            descriptor_key_prefix="x86.avx512",
            families=exact_roots,
            vector_bit_widths=AVX512_VECTOR_BIT_WIDTHS,
            priority=1,
        ),
        *vector_float_root_rules(
            _descriptor,
            descriptor_key_prefix="x86.avx512",
            families=approximate_roots,
            vector_bit_widths=AVX512_ROOT_VECTOR_BIT_WIDTHS,
            priority=1,
        ),
        *avx512_float_extrema_rules(_descriptor),
        *avx512_integer_reduction_rules(_descriptor),
        *avx512_float_reduction_rules(_descriptor),
        *avx512_float_dot_rules(_descriptor),
        *integer_dot_pair_rules(_descriptor, 512),
        *avx512_lane_movement_rules(_descriptor),
        *avx512_shuffle_rules(_descriptor),
        *_memory_rules(),
    )


X86_AVX512_CONTRACT_DIALECT_OPS = {
    "scalar": ALL_SCALAR_OPS,
    "vector": ALL_VECTOR_OPS,
    "view": ALL_VIEW_OPS,
}

X86_AVX512_CONTRACT_FRAGMENT = ContractFragment(
    name="x86.avx512",
    descriptor_set=X86_AVX512_CORE_DESCRIPTOR_SET,
    public_header="loom/target/arch/x86/contracts/avx512.h",
    cases=_cases(),
)
