# GENERATED FILE: DO NOT EDIT.
# Generator: loom.gen.python.builders_pyi.
# Regenerate: python3 loom/py/loom/gen/run.py builders_pyi --in-place

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from loom.builder import TiedResultSpec, ValueRef
from loom.builders import DialectBuilder
from loom.ir import Region, Type

class CheckBuilder(DialectBuilder):
    def case(
        self,
        *,
        visibility: str | None = ...,
        case_symbol: str,
        body: Region | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def return_(
        self,
        *,
        location_id: int | None = ...,
    ) -> None: ...
    def requires(
        self,
        *,
        provider: str,
        attrs: Mapping[str, Any],
        location_id: int | None = ...,
    ) -> None: ...
    def skip_if(
        self,
        *,
        provider: str,
        attrs: Mapping[str, Any],
        reason: str | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def range(
        self,
        *,
        policy: str,
        lower: Any,
        upper: Any,
        step: Any | None = ...,
        param_name: str | None = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def choice(
        self,
        *,
        values: list[int],
        param_name: str | None = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def seed(
        self,
        *,
        base: int,
        count: int,
        param_name: str | None = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def literal(
        self,
        *,
        value: Any,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def iota(
        self,
        *,
        offset: Any,
        step: Any,
        period: int | None = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def fill(
        self,
        *,
        value: Any,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def uniform(
        self,
        *,
        seed: ValueRef,
        lower: Any,
        upper: Any,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def file_read_npy(
        self,
        *,
        path: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def file_write_npy(
        self,
        *,
        value: ValueRef,
        path: str,
        mode: str | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def call(
        self,
        *,
        provider: str,
        attrs: Mapping[str, Any] | None = ...,
        callee: str,
        inputs: list[ValueRef] = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> list[ValueRef]: ...
    def equal(
        self,
        *,
        actual: ValueRef,
        expected: ValueRef,
        location_id: int | None = ...,
    ) -> None: ...
    def bitwise(
        self,
        *,
        actual: ValueRef,
        expected: ValueRef,
        location_id: int | None = ...,
    ) -> None: ...
    def approximate(
        self,
        *,
        actual: ValueRef,
        expected: ValueRef,
        atol: float,
        rtol: float,
        nan: str,
        subnormal: str | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def shape(
        self,
        *,
        value: ValueRef,
        dims: list[int | ValueRef],
        location_id: int | None = ...,
    ) -> None: ...
    def event(
        self,
        *,
        provider: str,
        attrs: Mapping[str, Any] | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def benchmark(
        self,
        *,
        case_ref: str,
        benchmark: str,
        attrs: Mapping[str, Any] | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def view(
        self,
        *,
        source: ValueRef,
        byte_offset: int,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def scenario(
        self,
        *,
        visibility: str | None = ...,
        scenario_symbol: str,
        configuration_count: int | None = ...,
        configuration_args: Sequence[tuple[str, Type]] = ...,
        body: Region | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def trial(
        self,
        *,
        trial_count: int,
        trial_args: Sequence[tuple[str, Type]] = ...,
        body: Region | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def compare(
        self,
        *,
        callee: str,
        oracle_callee: str | None = ...,
        call_parameters: list[ValueRef] = ...,
        arguments: list[ValueRef] = ...,
        actual_args: Sequence[tuple[str, Type]] = ...,
        expected_args: Sequence[tuple[str, Type]] = ...,
        comparison: Region | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def invoke(
        self,
        *,
        callee: str,
        call_parameters: list[ValueRef] = ...,
        arguments: list[ValueRef] = ...,
        results: list[Type | TiedResultSpec],
        location_id: int | None = ...,
    ) -> None: ...
    def fork(
        self,
        *,
        entropy: ValueRef,
        fork_name: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def read(
        self,
        *,
        entropy: ValueRef,
        ordinals: list[int | ValueRef],
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def generate(
        self,
        *,
        callee: str,
        arguments: list[ValueRef] = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> list[ValueRef]: ...
    def signed(
        self,
        *,
        actual: ValueRef,
        expected: ValueRef,
        max_distance: int,
        location_id: int | None = ...,
    ) -> None: ...
    def unsigned(
        self,
        *,
        actual: ValueRef,
        expected: ValueRef,
        max_distance: int,
        location_id: int | None = ...,
    ) -> None: ...
    def bank(
        self,
        *,
        root: int,
        sources: Sequence[str],
        policy: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
