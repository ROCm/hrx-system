# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Type patterns used by target contract guards."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

type CTypeExpression = int | str
type ScalarElementPattern = str | Sequence[str]


@dataclass(frozen=True, slots=True)
class TypePattern:
    """Type predicate requested by a target contract guard."""

    kind: str
    element: str | None = None
    elements: tuple[str, ...] = ()
    lanes: int | None = None
    dims: tuple[int, ...] = ()
    minimum_lanes: CTypeExpression | None = None
    maximum_lanes: CTypeExpression | None = None
    minimum_static_elements: CTypeExpression | None = None
    maximum_static_elements: CTypeExpression | None = None

    @property
    def count_range(self) -> tuple[CTypeExpression, CTypeExpression] | None:
        """Inclusive bounds on rank-one lanes or the total static element count."""
        if self.minimum_lanes is not None and self.maximum_lanes is not None:
            return self.minimum_lanes, self.maximum_lanes
        if (
            self.minimum_static_elements is not None
            and self.maximum_static_elements is not None
        ):
            return self.minimum_static_elements, self.maximum_static_elements
        return None

    @classmethod
    def buffer(cls) -> Self:
        return cls(kind="buffer")

    @classmethod
    def scalar(cls, element: ScalarElementPattern) -> Self:
        return cls(kind="scalar", elements=_normalize_elements(element))

    @classmethod
    def vector(
        cls,
        element: ScalarElementPattern,
        *,
        lanes: int | None = None,
        dims: Sequence[int] | None = None,
        minimum_lanes: CTypeExpression | None = None,
        maximum_lanes: CTypeExpression | None = None,
        minimum_static_elements: CTypeExpression | None = None,
        maximum_static_elements: CTypeExpression | None = None,
    ) -> Self:
        return cls(
            kind="vector",
            elements=_normalize_elements(element),
            lanes=lanes,
            dims=() if dims is None else tuple(dims),
            minimum_lanes=minimum_lanes,
            maximum_lanes=maximum_lanes,
            minimum_static_elements=minimum_static_elements,
            maximum_static_elements=maximum_static_elements,
        )

    @classmethod
    def view(
        cls,
        element: ScalarElementPattern,
        *,
        dims: Sequence[int] | None = None,
    ) -> Self:
        return cls(
            kind="view",
            elements=_normalize_elements(element),
            dims=() if dims is None else tuple(dims),
        )

    def __post_init__(self) -> None:
        elements = tuple(self.elements)
        if self.element is not None:
            if elements and elements != (self.element,):
                raise ValueError("type pattern element and elements disagree")
            elements = (self.element,)
        object.__setattr__(self, "elements", elements)
        dims = tuple(self.dims)
        object.__setattr__(self, "dims", dims)
        if len(elements) == 1:
            object.__setattr__(self, "element", elements[0])
        if self.kind not in {"buffer", "scalar", "vector", "view"}:
            raise ValueError(f"unknown type pattern kind '{self.kind}'")
        if self.kind == "buffer":
            if (
                elements
                or self.lanes is not None
                or dims
                or self.minimum_lanes is not None
                or self.maximum_lanes is not None
                or self.minimum_static_elements is not None
                or self.maximum_static_elements is not None
            ):
                raise ValueError(
                    "buffer type patterns cannot constrain elements or shape"
                )
            return
        if not elements:
            raise ValueError(f"{self.kind} type pattern requires an element")
        if len(set(elements)) != len(elements):
            raise ValueError(f"{self.kind} type pattern elements must be unique")
        for element in elements:
            if not isinstance(element, str):
                raise ValueError(f"{self.kind} type pattern element must be a string")
            if not element:
                raise ValueError(f"{self.kind} type pattern element must be non-empty")
        if self.kind == "scalar":
            if (
                self.lanes is not None
                or dims
                or self.minimum_lanes is not None
                or self.maximum_lanes is not None
                or self.minimum_static_elements is not None
                or self.maximum_static_elements is not None
            ):
                raise ValueError("scalar type patterns cannot constrain shape")
            return
        if self.kind == "view":
            if (
                self.lanes is not None
                or self.minimum_lanes is not None
                or self.maximum_lanes is not None
                or self.minimum_static_elements is not None
                or self.maximum_static_elements is not None
            ):
                raise ValueError(
                    "view type patterns support only exact dimension constraints"
                )
            _validate_static_dims(dims, "view")
            return
        has_static_element_range = (
            self.minimum_static_elements is not None
            or self.maximum_static_elements is not None
        )
        if dims:
            if (
                self.lanes is not None
                or self.minimum_lanes is not None
                or self.maximum_lanes is not None
                or has_static_element_range
            ):
                raise ValueError(
                    "vector type pattern cannot mix exact dims with other "
                    "shape constraints"
                )
            _validate_static_dims(dims, "vector")
            return
        if self.lanes is not None:
            if (
                self.minimum_lanes is not None
                or self.maximum_lanes is not None
                or has_static_element_range
            ):
                raise ValueError(
                    "vector type pattern cannot mix exact lanes with other "
                    "shape constraints"
                )
            if self.lanes < 0:
                raise ValueError("vector lane count must be non-negative")
        elif self.minimum_lanes is not None or self.maximum_lanes is not None:
            if has_static_element_range:
                raise ValueError(
                    "vector type pattern cannot mix dim0 and static element ranges"
                )
            if self.minimum_lanes is None or self.maximum_lanes is None:
                raise ValueError("vector lane range requires minimum and maximum")
            _validate_count_bound(self.minimum_lanes, "minimum vector lane count")
            _validate_count_bound(self.maximum_lanes, "maximum vector lane count")
            _validate_count_bound_order(
                self.minimum_lanes,
                self.maximum_lanes,
                "vector lane range",
            )
        elif has_static_element_range:
            if (
                self.minimum_static_elements is None
                or self.maximum_static_elements is None
            ):
                raise ValueError(
                    "vector static element range requires minimum and maximum"
                )
            _validate_count_bound(
                self.minimum_static_elements,
                "minimum vector static element count",
            )
            _validate_count_bound(
                self.maximum_static_elements,
                "maximum vector static element count",
            )
            _validate_count_bound_order(
                self.minimum_static_elements,
                self.maximum_static_elements,
                "vector static element range",
            )


def Buffer() -> TypePattern:
    """Returns a buffer reference type pattern."""

    return TypePattern.buffer()


def Scalar(element: ScalarElementPattern) -> TypePattern:
    """Returns a scalar type pattern."""

    return TypePattern.scalar(element)


def Vector(
    element: ScalarElementPattern,
    *,
    lanes: int | None = None,
    dims: Sequence[int] | None = None,
    minimum_lanes: CTypeExpression | None = None,
    maximum_lanes: CTypeExpression | None = None,
    minimum_static_elements: CTypeExpression | None = None,
    maximum_static_elements: CTypeExpression | None = None,
) -> TypePattern:
    """Returns a vector type pattern."""

    return TypePattern.vector(
        element,
        lanes=lanes,
        dims=dims,
        minimum_lanes=minimum_lanes,
        maximum_lanes=maximum_lanes,
        minimum_static_elements=minimum_static_elements,
        maximum_static_elements=maximum_static_elements,
    )


def View(
    element: ScalarElementPattern,
    *,
    dims: Sequence[int] | None = None,
) -> TypePattern:
    """Returns a view type pattern."""

    return TypePattern.view(element, dims=dims)


def _normalize_elements(element: ScalarElementPattern) -> tuple[str, ...]:
    if isinstance(element, str):
        return (element,)
    return tuple(element)


def _validate_static_dims(dims: tuple[int, ...], kind: str) -> None:
    if len(dims) > 2:
        raise ValueError(f"generated {kind} type patterns support at most two dims")
    for dim in dims:
        if dim < 0:
            raise ValueError(f"{kind} static dims must be non-negative")


def _validate_count_bound(value: CTypeExpression, subject: str) -> None:
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{subject} must be non-negative")
        return
    if not value:
        raise ValueError(f"{subject} C expression must be non-empty")


def _validate_count_bound_order(
    minimum: CTypeExpression,
    maximum: CTypeExpression,
    subject: str,
) -> None:
    if isinstance(minimum, int) and isinstance(maximum, int) and minimum > maximum:
        raise ValueError(f"{subject} minimum exceeds maximum")
