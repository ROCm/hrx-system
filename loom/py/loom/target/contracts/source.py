# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Source op field references used by target contracts."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Self

from loom.dsl import AttrDef, Op, Operand, Result, TiedResult
from loom.target.contracts.kinds import SourceValueKind


@dataclass(frozen=True, slots=True)
class ValueRef:
    """Named source value consumed or produced by a contract row."""

    kind: SourceValueKind
    field: str
    source_node: str = ""
    materializer: str | None = None
    element: int = 0

    @classmethod
    def operand(
        cls,
        field: str,
        *,
        source_node: str = "",
        materializer: str | None = None,
        element: int = 0,
    ) -> Self:
        return cls(
            kind=SourceValueKind.OPERAND,
            field=field,
            source_node=source_node,
            materializer=materializer,
            element=element,
        )

    @classmethod
    def result(
        cls,
        field: str,
        *,
        source_node: str = "",
        element: int = 0,
    ) -> Self:
        return cls(
            kind=SourceValueKind.RESULT,
            field=field,
            source_node=source_node,
            element=element,
        )

    @classmethod
    def exact_lane_origin_operand(
        cls,
        field: str,
        *,
        source_node: str = "",
        element: int = 0,
    ) -> Self:
        """References the exact whole-vector lane origin of an operand."""
        return cls(
            kind=SourceValueKind.EXACT_LANE_ORIGIN_OPERAND,
            field=field,
            source_node=source_node,
            element=element,
        )

    @classmethod
    def uniform_element_origin_operand(
        cls,
        field: str,
        *,
        source_node: str = "",
        element: int = 0,
    ) -> Self:
        """References the same-type scalar shared by every operand element."""
        return cls(
            kind=SourceValueKind.UNIFORM_ELEMENT_ORIGIN_OPERAND,
            field=field,
            source_node=source_node,
            element=element,
        )

    @classmethod
    def exact_uniform_element_origin_operand(
        cls,
        field: str,
        *,
        source_node: str = "",
        element: int = 0,
    ) -> Self:
        """References the exact scalar origin, including before exact widening."""
        return cls(
            kind=SourceValueKind.EXACT_UNIFORM_ELEMENT_ORIGIN_OPERAND,
            field=field,
            source_node=source_node,
            element=element,
        )

    @classmethod
    def temporary(cls, field: str) -> Self:
        return cls(kind=SourceValueKind.TEMPORARY, field=field)

    @classmethod
    def source_memory_dynamic_term(cls, *, term: int = 0) -> Self:
        return cls(
            kind=SourceValueKind.SOURCE_MEMORY_DYNAMIC_TERM,
            field="",
            element=term,
        )

    @classmethod
    def source_memory_dynamic_byte_offset(cls) -> Self:
        return cls(
            kind=SourceValueKind.SOURCE_MEMORY_DYNAMIC_BYTE_OFFSET,
            field="",
        )

    @classmethod
    def source_memory_byte_offset(cls) -> Self:
        """Returns the complete byte offset selected by source-memory analysis."""
        return cls(
            kind=SourceValueKind.SOURCE_MEMORY_BYTE_OFFSET,
            field="",
        )

    @classmethod
    def source_memory_address(cls) -> Self:
        """Returns the complete address selected by source-memory analysis."""
        return cls(
            kind=SourceValueKind.SOURCE_MEMORY_ADDRESS,
            field="",
        )

    @classmethod
    def source_memory_element_stride(cls, *, axis: int) -> Self:
        """Returns a trailing matrix-axis stride in source element units.

        Axes zero and one name the trailing two axes of a row-major or
        column-major source-memory layout. Leading source-view axes contribute
        to the tile origin but do not change the matrix stride contract.
        """
        return cls(
            kind=SourceValueKind.SOURCE_MEMORY_ELEMENT_STRIDE,
            field="",
            element=axis,
        )

    @classmethod
    def source_memory_root(cls) -> Self:
        """Returns the address base paired with the plan's byte coordinates.

        An independently materialized view can be this base while the plan
        retains a different root for storage provenance and alias analysis.
        """
        return cls(
            kind=SourceValueKind.SOURCE_MEMORY_ROOT,
            field="",
        )

    def validate(
        self,
        source_op: Op,
        subject: str,
        *,
        defined_temporaries: Iterable[str] = (),
    ) -> None:
        if self.source_node and self.kind not in (
            SourceValueKind.OPERAND,
            SourceValueKind.RESULT,
            SourceValueKind.EXACT_LANE_ORIGIN_OPERAND,
            SourceValueKind.EXACT_UNIFORM_ELEMENT_ORIGIN_OPERAND,
            SourceValueKind.UNIFORM_ELEMENT_ORIGIN_OPERAND,
        ):
            raise ValueError(
                f"{source_op.name}: {subject} source node requires an operand or result"
            )
        if self.materializer is not None:
            if not self.materializer:
                raise ValueError(
                    f"{source_op.name}: {subject} materializer must be non-empty"
                )
            if self.kind not in (
                SourceValueKind.OPERAND,
                SourceValueKind.EXACT_LANE_ORIGIN_OPERAND,
                SourceValueKind.EXACT_UNIFORM_ELEMENT_ORIGIN_OPERAND,
                SourceValueKind.UNIFORM_ELEMENT_ORIGIN_OPERAND,
            ):
                raise ValueError(
                    f"{source_op.name}: {subject} materializer requires an operand"
                )
        if self.kind in (
            SourceValueKind.OPERAND,
            SourceValueKind.EXACT_LANE_ORIGIN_OPERAND,
            SourceValueKind.EXACT_UNIFORM_ELEMENT_ORIGIN_OPERAND,
            SourceValueKind.UNIFORM_ELEMENT_ORIGIN_OPERAND,
        ):
            if not self.field:
                raise ValueError(f"{source_op.name}: {subject} field must be non-empty")
            operand = _require_operand(source_op, self.field, subject)
            if self.element < 0:
                raise ValueError(
                    f"{source_op.name}: {subject} operand element must be non-negative"
                )
            if self.element != 0 and not operand.variadic:
                raise ValueError(
                    f"{source_op.name}: {subject} operand field '{self.field}' "
                    "is not variadic"
                )
            return
        if self.kind == SourceValueKind.RESULT:
            if not self.field:
                raise ValueError(f"{source_op.name}: {subject} field must be non-empty")
            result = _require_result(source_op, self.field, subject)
            if self.element < 0:
                raise ValueError(
                    f"{source_op.name}: {subject} result element must be non-negative"
                )
            if self.element != 0 and not result.variadic:
                raise ValueError(
                    f"{source_op.name}: {subject} result field '{self.field}' "
                    "is not variadic"
                )
            return
        if self.kind == SourceValueKind.SOURCE_MEMORY_DYNAMIC_TERM:
            if self.field:
                raise ValueError(
                    f"{source_op.name}: {subject} source-memory term must not name "
                    "a source field"
                )
            if self.element < 0:
                raise ValueError(
                    f"{source_op.name}: {subject} source-memory term must be "
                    "non-negative"
                )
            return
        if self.kind in (
            SourceValueKind.SOURCE_MEMORY_DYNAMIC_BYTE_OFFSET,
            SourceValueKind.SOURCE_MEMORY_BYTE_OFFSET,
        ):
            if self.field:
                raise ValueError(
                    f"{source_op.name}: {subject} source-memory byte offset must "
                    "not name a source field"
                )
            if self.element != 0:
                raise ValueError(
                    f"{source_op.name}: {subject} source-memory byte offset must "
                    "not select an element"
                )
            return
        if self.kind == SourceValueKind.SOURCE_MEMORY_ADDRESS:
            if self.field:
                raise ValueError(
                    f"{source_op.name}: {subject} source-memory address must not "
                    "name a source field"
                )
            if self.element != 0:
                raise ValueError(
                    f"{source_op.name}: {subject} source-memory address must not "
                    "select an element"
                )
            return
        if self.kind == SourceValueKind.SOURCE_MEMORY_ELEMENT_STRIDE:
            if self.field or not 0 <= self.element <= 1:
                raise ValueError(
                    f"{source_op.name}: {subject} matrix stride requires axis 0 or 1 "
                    "and no source field"
                )
            return
        if self.kind == SourceValueKind.SOURCE_MEMORY_ROOT:
            if self.field:
                raise ValueError(
                    f"{source_op.name}: {subject} source-memory root must not "
                    "name a source field"
                )
            if self.element != 0:
                raise ValueError(
                    f"{source_op.name}: {subject} source-memory root must not "
                    "select an element"
                )
            return
        if not self.field:
            raise ValueError(f"{source_op.name}: {subject} field must be non-empty")
        if self.element != 0:
            raise ValueError(
                f"{source_op.name}: {subject} element selection requires an operand"
            )
        if self.field not in set(defined_temporaries):
            raise ValueError(
                f"{source_op.name}: {subject} temporary '{self.field}' is not defined"
            )


def _require_operand(source_op: Op, field: str, subject: str) -> Operand:
    operand = source_op.operand(field)
    if operand is None:
        raise ValueError(
            f"{source_op.name}: {subject} field '{field}' is not an operand"
        )
    return operand


def _require_result(source_op: Op, field: str, subject: str) -> Result | TiedResult:
    result = source_op.result(field)
    if result is None:
        raise ValueError(f"{source_op.name}: {subject} field '{field}' is not a result")
    return result


def _require_attr(source_op: Op, field: str, subject: str) -> AttrDef:
    attr = source_op.attr(field)
    if attr is None:
        raise ValueError(f"{source_op.name}: {subject} field '{field}' is not an attr")
    return attr


def _require_value(source_op: Op, field: str, subject: str) -> None:
    if source_op.operand(field) is None and source_op.result(field) is None:
        raise ValueError(
            f"{source_op.name}: {subject} field '{field}' is not an operand or result"
        )
