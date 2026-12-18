# GENERATED FILE: DO NOT EDIT.
# Generator: loom.gen.python.builders_pyi.
# Regenerate: python3 loom/py/loom/gen/run.py builders_pyi --in-place

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from loom.builder import TiedResultSpec, ValueRef
from loom.builders import DialectBuilder
from loom.ir import Predicate, Region, Type

class FuncBuilder(DialectBuilder):
    def def_(
        self,
        *,
        visibility: str | None = ...,
        linkage: str | None = ...,
        retain: str | None = ...,
        cc: str | None = ...,
        effect_contract: str | None = ...,
        raise_contract: str | None = ...,
        temperature: str | None = ...,
        inline_policy: str | None = ...,
        target: str | None = ...,
        source_signature: Any | None = ...,
        abi: str | None = ...,
        abi_attrs: Mapping[str, Any] | None = ...,
        export_symbol: str | None = ...,
        export_attrs: Mapping[str, Any] | None = ...,
        callee: str,
        args: list[ValueRef] = ...,
        results: list[Type | TiedResultSpec],
        requires: Any | None = ...,
        predicates: list[Predicate] = ...,
        body: Region | None = ...,
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> list[ValueRef]: ...
    def decl(
        self,
        *,
        visibility: str | None = ...,
        retain: str | None = ...,
        import_module: str | None = ...,
        import_symbol: str | None = ...,
        cc: str | None = ...,
        effect_contract: str | None = ...,
        raise_contract: str | None = ...,
        temperature: str | None = ...,
        inline_policy: str | None = ...,
        target: str | None = ...,
        source_signature: Any | None = ...,
        abi: str | None = ...,
        abi_attrs: Mapping[str, Any] | None = ...,
        export_symbol: str | None = ...,
        export_attrs: Mapping[str, Any] | None = ...,
        callee: str,
        args: list[ValueRef] = ...,
        results: list[Type | TiedResultSpec],
        requires: Any | None = ...,
        predicates: list[Predicate] = ...,
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> list[ValueRef]: ...
    def call(
        self,
        *,
        effect_contract: str | None = ...,
        temperature: str | None = ...,
        inline_policy: str | None = ...,
        callee: str,
        operands: list[ValueRef] = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> list[ValueRef]: ...
    def return_(
        self,
        *,
        operands: list[ValueRef] = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def location(
        self,
        *,
        nodes: Any,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def exit(
        self,
        *,
        condition: ValueRef,
        body: Region | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def unreachable(
        self,
        *,
        location_id: int | None = ...,
    ) -> None: ...
