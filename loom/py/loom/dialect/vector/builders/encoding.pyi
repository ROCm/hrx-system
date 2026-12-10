# GENERATED FILE: DO NOT EDIT.
# Generator: loom.gen.python.builders_pyi.
# Regenerate: python3 loom/py/loom/gen/run.py builders_pyi --in-place

from __future__ import annotations

from collections.abc import Sequence

from loom.builder import TiedResultSpec, ValueRef
from loom.ir import Predicate, Type

class VectorEncodingMixin:
    def symmetric_quantize(
        self,
        *,
        input: ValueRef,
        maximum: ValueRef,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> list[ValueRef]: ...
    def decode(
        self,
        *,
        payload: ValueRef,
        schema: ValueRef,
        auxiliary: dict[str, ValueRef] = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def encode(
        self,
        *,
        source: ValueRef,
        schema: ValueRef,
        auxiliary: dict[str, ValueRef] = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def fragment(
        self,
        *,
        role: str,
        data: ValueRef,
        blocks: ValueRef | None = ...,
        rows: ValueRef,
        columns: ValueRef,
        params: dict[str, ValueRef] = ...,
        predicates: list[Predicate] = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def distributed(
        self,
        *,
        role: str,
        data: ValueRef,
        blocks: ValueRef | None = ...,
        rows: ValueRef,
        columns: ValueRef,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def repack(
        self,
        *,
        role: str,
        source: ValueRef,
        blocks: ValueRef | None = ...,
        rows: ValueRef,
        columns: ValueRef,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
