# GENERATED FILE: DO NOT EDIT.
# Generator: loom.gen.python.builders_pyi.
# Regenerate: python3 loom/py/loom/gen/run.py builders_pyi --in-place

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from loom.builder import TiedResultSpec, ValueRef
from loom.builders import DialectBuilder
from loom.ir import Predicate, Region, Type

class KernelBuilder(DialectBuilder):
    def def_(
        self,
        *,
        linkage: str | None = ...,
        retain: str | None = ...,
        target: str | None = ...,
        export_symbol: str | None = ...,
        export_linkage: str | None = ...,
        callee: str,
        config_args: Sequence[tuple[str, Type]] = ...,
        requires: Any | None = ...,
        config: Region | None = ...,
        args: list[ValueRef] = ...,
        predicates: list[Predicate] = ...,
        body: Region | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def config(
        self,
        *,
        workgroup_count_x: ValueRef,
        workgroup_count_y: ValueRef,
        workgroup_count_z: ValueRef,
        workgroup_size_x: ValueRef,
        workgroup_size_y: ValueRef,
        workgroup_size_z: ValueRef,
        workgroup_cluster_size_x: ValueRef | None = ...,
        workgroup_cluster_size_y: ValueRef | None = ...,
        workgroup_cluster_size_z: ValueRef | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def return_(
        self,
        *,
        location_id: int | None = ...,
    ) -> None: ...
    def exit(
        self,
        *,
        condition: ValueRef,
        body: Region | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def barrier(
        self,
        *,
        memory_space: str,
        scope: str,
        ordering: str,
        location_id: int | None = ...,
    ) -> None: ...
    def copy(
        self,
        *,
        source: ValueRef,
        dest: ValueRef,
        cache_scope: str,
        cache_temporal: str,
        direction: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def async_copy_mask(
        self,
        *,
        source: ValueRef,
        dest: ValueRef,
        predicate: ValueRef,
        cache_scope: str,
        cache_temporal: str,
        direction: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def async_gather(
        self,
        *,
        source: ValueRef,
        dest: ValueRef,
        cache_scope: str,
        cache_temporal: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def async_gather_mask(
        self,
        *,
        source: ValueRef,
        dest: ValueRef,
        predicate: ValueRef,
        cache_scope: str,
        cache_temporal: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def group(
        self,
        *,
        tokens: list[ValueRef] = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def wait(
        self,
        *,
        group: ValueRef,
        newer_groups: int,
        location_id: int | None = ...,
    ) -> None: ...
    def descriptor(
        self,
        *,
        dgroups: list[ValueRef] = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def async_tensor_load_to_lds(
        self,
        *,
        source: ValueRef,
        dest: ValueRef,
        descriptor: ValueRef,
        cache_scope: str,
        cache_temporal: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def async_tensor_store_from_lds(
        self,
        *,
        source: ValueRef,
        dest: ValueRef,
        descriptor: ValueRef,
        cache_scope: str,
        cache_temporal: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def async_cluster_gather(
        self,
        *,
        source: ValueRef,
        dest: ValueRef,
        cluster_mask: ValueRef,
        cache_scope: str,
        cache_temporal: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def async_cluster_gather_mask(
        self,
        *,
        source: ValueRef,
        dest: ValueRef,
        cluster_mask: ValueRef,
        predicate: ValueRef,
        cache_scope: str,
        cache_temporal: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def workitem_id(
        self,
        *,
        dimension: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def workgroup_id(
        self,
        *,
        dimension: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def workgroup_size(
        self,
        *,
        dimension: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def workgroup_count(
        self,
        *,
        dimension: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def workitem_dispatch_id(
        self,
        *,
        dimension: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def subgroup_id(
        self,
        *,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def subgroup_count(
        self,
        *,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def subgroup_size(
        self,
        *,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def subgroup_lane_id(
        self,
        *,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def shuffle(
        self,
        *,
        mode: str,
        value: ValueRef,
        offset: ValueRef,
        width: ValueRef,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> list[ValueRef]: ...
    def broadcast(
        self,
        *,
        value: ValueRef,
        lane: ValueRef,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def first(
        self,
        *,
        value: ValueRef,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def subgroup_reduce(
        self,
        *,
        kind: str,
        math: str = ...,
        value: ValueRef,
        cluster_size: int | None = ...,
        cluster_stride: int | None = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def subgroup_scan(
        self,
        *,
        kind: str,
        math: str = ...,
        value: ValueRef,
        cluster_size: int | None = ...,
        cluster_stride: int | None = ...,
        mode: str,
        direction: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def subgroup_vote_any(
        self,
        *,
        predicate: ValueRef,
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def subgroup_vote_all(
        self,
        *,
        predicate: ValueRef,
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def ballot(
        self,
        *,
        predicate: ValueRef,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def subgroup_active_mask(
        self,
        *,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def subgroup_match_any(
        self,
        *,
        value: ValueRef,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def subgroup_match_all(
        self,
        *,
        value: ValueRef,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> list[ValueRef]: ...
    def workgroup_reduce(
        self,
        *,
        kind: str,
        math: str = ...,
        values: list[ValueRef] = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> list[ValueRef]: ...
    def workgroup_scan(
        self,
        *,
        kind: str,
        math: str = ...,
        value: ValueRef,
        mode: str,
        direction: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def workgroup_vote_any(
        self,
        *,
        predicate: ValueRef,
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def workgroup_vote_all(
        self,
        *,
        predicate: ValueRef,
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def workgroup_vote_count(
        self,
        *,
        predicate: ValueRef,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def assert_(
        self,
        *,
        condition: ValueRef,
        message: str | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def cluster_id(
        self,
        *,
        dimension: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def cluster_workgroup_id(
        self,
        *,
        dimension: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def cluster_workgroup_flat_id(
        self,
        *,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def cluster_size(
        self,
        *,
        dimension: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def cluster_count(
        self,
        *,
        dimension: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def decl(
        self,
        *,
        retain: str | None = ...,
        target: str | None = ...,
        export_symbol: str | None = ...,
        export_linkage: str | None = ...,
        callee: str,
        workloads: list[ValueRef] = ...,
        requires: Any | None = ...,
        args: list[ValueRef] = ...,
        predicates: list[Predicate] = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def entry_decl(
        self,
        *,
        retain: str | None = ...,
        target: str | None = ...,
        callee: str,
        args: list[ValueRef] = ...,
        requires: Any | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def launch(
        self,
        *,
        callee: str,
        workloads: list[ValueRef] = ...,
        arguments: list[ValueRef] = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def dispatch(
        self,
        *,
        callee: str,
        workgroup_counts: list[ValueRef] = ...,
        arguments: list[ValueRef] = ...,
        workgroup_size: list[ValueRef] = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def yield_(
        self,
        *,
        location_id: int | None = ...,
    ) -> None: ...
    def serial(
        self,
        *,
        body: Region | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def concurrent(
        self,
        *,
        body: Region | None = ...,
        location_id: int | None = ...,
    ) -> None: ...
    def barrier_arrive(
        self,
        *,
        memory_space: str,
        scope: str,
        ordering: str,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def barrier_wait(
        self,
        *,
        phase: ValueRef,
        location_id: int | None = ...,
    ) -> None: ...
    def bvh_intersect_ray(
        self,
        *,
        bvh: ValueRef,
        node_ptr: ValueRef,
        ray_extent: ValueRef,
        ray_origin: ValueRef,
        ray_dir: ValueRef,
        ray_inv_dir: ValueRef,
        box_sort: str | None = ...,
        pointer_flags: bool | None = ...,
        triangle_return_mode: bool | None = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def bvh8_intersect_ray(
        self,
        *,
        bvh: ValueRef,
        node_ptr: ValueRef,
        ray_extent: ValueRef,
        instance_mask: ValueRef,
        ray_origin: ValueRef,
        ray_dir: ValueRef,
        box_sort: str | None = ...,
        sort_triangles_first: bool | None = ...,
        wide_sort: bool | None = ...,
        compressed_format: bool | None = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def bvh_dual_intersect_ray(
        self,
        *,
        bvh: ValueRef,
        node_ptrs: ValueRef,
        ray_extent: ValueRef,
        instance_mask: ValueRef,
        ray_origin: ValueRef,
        ray_dir: ValueRef,
        box_sort: str | None = ...,
        sort_triangles_first: bool | None = ...,
        wide_sort: bool | None = ...,
        compressed_format: bool | None = ...,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> ValueRef: ...
    def pop(
        self,
        *,
        stack: ValueRef,
        stack_ptr: ValueRef,
        node_offset: ValueRef,
        children: ValueRef,
        stack_limit: int,
        results: list[Type | TiedResultSpec],
        name: str | None = ...,
        names: Sequence[str] | None = ...,
        result_names: Sequence[str] | None = ...,
        location_id: int | None = ...,
    ) -> list[ValueRef]: ...
