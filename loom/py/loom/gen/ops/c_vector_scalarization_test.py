# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Family-completeness tests for vector scalarization metadata."""

from dataclasses import replace

import pytest

from loom.dialect.scalar.math import scalar_frexpf
from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.vector.defs import VECTOR_CAST_OPS, VECTOR_FLOAT_ARITHMETIC_OPS, vector_frexpf
from loom.gen.ops.c_traits import (
    _is_shape_preserving_elementwise_vector_decomposable,
    _same_type_constraint_covers,
)
from loom.gen.ops.c_vector_scalarization import (
    _EXPLICIT_VECTOR_LANE_PROGRAMS,
    _validate_pair,
    collect_vector_scalarization_rows,
)


def test_every_decomposable_vector_op_has_a_reference_lane_program() -> None:
    decomposable_ops = {op.name for op in ALL_VECTOR_OPS if _is_shape_preserving_elementwise_vector_decomposable(op) or any(trait.name == "Decomposable" for trait in op.traits)}
    generated_scalarizations = {
        row.vector_op.name
        for row in collect_vector_scalarization_rows()
        if len(row.vector_op.results) == 1 or _same_type_constraint_covers(row.vector_op, {result.name for result in row.vector_op.results})
    }

    assert decomposable_ops == generated_scalarizations | _EXPLICIT_VECTOR_LANE_PROGRAMS


def test_vector_index_cast_uses_index_dialect_scalar_semantics() -> None:
    rows = {row.vector_op.name: row for row in collect_vector_scalarization_rows()}

    assert rows["vector.index_cast"].scalar_op.name == "index.cast"


def test_vector_casts_have_reference_lane_programs() -> None:
    generated_scalarizations = {row.vector_op.name for row in collect_vector_scalarization_rows()}
    cast_ops = {op.name for op in VECTOR_CAST_OPS}

    assert cast_ops - generated_scalarizations == {"vector.bitcast"}


def test_vector_float_arithmetic_has_reference_lane_programs() -> None:
    generated_scalarizations = {row.vector_op.name for row in collect_vector_scalarization_rows()}
    float_ops = {op.name for op in VECTOR_FLOAT_ARITHMETIC_OPS}

    assert float_ops <= generated_scalarizations


def test_same_type_scalar_functions_exclude_mixed_and_multiple_results() -> None:
    rows = {row.vector_op.name for row in collect_vector_scalarization_rows() if row.same_type_result_count == 1}
    assert {"vector.sinpif", "vector.geluf", "vector.clampf", "vector.shrui"} <= rows
    assert not rows.intersection({"vector.ldexpf", "vector.divremsi", "vector.extf", "vector.cmpf"})


def test_multi_result_vector_ops_share_scalar_semantics() -> None:
    rows = {row.vector_op.name: row for row in collect_vector_scalarization_rows()}

    signed = rows["vector.divremsi"]
    assert signed.scalar_op.name == "scalar.divremsi"
    assert signed.same_type_result_count == 2
    assert signed.seed_operand_index == 0xFF

    unsigned = rows["vector.divremui"]
    assert unsigned.scalar_op.name == "scalar.divremui"
    assert unsigned.seed_operand_index == 0xFF

    carry_add = rows["vector.addcarryui"]
    assert carry_add.scalar_op.name == "scalar.addcarryui"
    assert carry_add.same_type_result_count == 0
    assert carry_add.seed_operand_index == 0xFF

    borrow_subtract = rows["vector.subborrowui"]
    assert borrow_subtract.scalar_op.name == "scalar.subborrowui"
    assert borrow_subtract.same_type_result_count == 0
    assert borrow_subtract.seed_operand_index == 0xFF

    decomposition = rows["vector.frexpf"]
    assert decomposition.scalar_op is scalar_frexpf
    assert decomposition.same_type_result_count == 0
    assert decomposition.seed_operand_index == 0xFF


def test_multi_result_scalarization_requires_matching_lane_shapes() -> None:
    unrelated_shapes = replace(vector_frexpf, constraints=[constraint for constraint in vector_frexpf.constraints if constraint.name != "SameShape"])
    with pytest.raises(ValueError, match="same-shaped operands and results"):
        _validate_pair(unrelated_shapes, scalar_frexpf)
