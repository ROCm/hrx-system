# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Interface vtable emission for generated C op metadata."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from loom.dsl import (
    ATTR_TYPE_BYTES,
    ATTR_TYPE_FLAGS,
    ATTR_TYPE_I64,
    ATTR_TYPE_I64_ARRAY,
    ATTR_TYPE_PARAMETERIZED,
    ATTR_TYPE_PARAMETERIZED_ARRAY,
    ATTR_TYPE_STRING,
    CachePolicyInterface,
    CallLikeInterface,
    CallLikeKind,
    DirectBranchInterface,
    EffectKind,
    FuncLikeInterface,
    LoopLikeInterface,
    MemoryAccessInterface,
    MemoryAccessOperationKind,
    Op,
    RegionBranchInterface,
    TargetFactSpecialization,
    TargetLikeInterface,
    TiedResult,
    ValueDuplicationInterface,
)
from loom.fields import compute_layout
from loom.gen.ops import c_queries, c_symbols, c_traits
from loom.gen.ops.c_enums import CALL_LIKE_KIND_MAP
from loom.gen.ops.c_names import c_enum_name, c_prefix

_MEMORY_ACCESS_OPERATION_KIND_MAP: dict[MemoryAccessOperationKind, str] = {
    MemoryAccessOperationKind.LOAD: "LOOM_MEMORY_ACCESS_OPERATION_LOAD",
    MemoryAccessOperationKind.STORE: "LOOM_MEMORY_ACCESS_OPERATION_STORE",
    MemoryAccessOperationKind.PREFETCH: "LOOM_MEMORY_ACCESS_OPERATION_PREFETCH",
    MemoryAccessOperationKind.ATOMIC_REDUCE: "LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_REDUCE",
    MemoryAccessOperationKind.ATOMIC_RMW: "LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_RMW",
    MemoryAccessOperationKind.ATOMIC_CMPXCHG: "LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_CMPXCHG",
    MemoryAccessOperationKind.ATOMIC_LOAD: "LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_LOAD",
    MemoryAccessOperationKind.ATOMIC_STORE: "LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_STORE",
}

# Interfaces declared in the Python DSL are emitted as per-op metadata on the C
# side. Most have a separate .rodata struct and a pointer on loom_op_vtable_t;
# small bindings can be stored inline in that vtable.
#
# Adding a new interface is four steps:
#   1. Declare the Python NamedTuple in dsl.py.
#   2. Add the C struct, fat reference, cast function, and inline accessors to
#      ir.h / op_defs.{h,c}.
#   3. Add the interface storage to loom_op_vtable_t in ir.h.
#   4. Add an InterfaceSpec entry to INTERFACES below.
#
# The generator code is entirely table-driven off INTERFACES. Adding an
# interface does not require any changes to the emission loops.
#
# DirectBranchInterface and ValueDuplicationInterface are compact structural
# interfaces. Their declarations are validated here and membership is emitted
# as vtable flags. Their constrained shapes need no per-kind interface vtable.


@dataclass(frozen=True, slots=True)
class InterfaceFieldSpec:
    """Describes one field in an interface's C vtable struct.

    py_field: Attribute name on the Python NamedTuple, such as "body",
        "callee", or "iv". The generator reads this via getattr.
    c_field: Field name in the C struct, such as "body_region_index" or
        "callee_attr_index". Emitted as the designated initializer key.
    kind: How to resolve the Python value to a C integer index or literal.
        One of "attr", "region", "operand", "result", "block_arg", "bool",
        "call_kind", "op_kind", or "c_ptr".
    region_field: For kind="block_arg", the name of the interface field that
        names the region the block arg belongs to. Unused for other kinds.
    required: True when a soft default is still semantically required and must
        resolve to a declared op field.
    c_pointee_type: For kind="c_ptr", the const pointee type used to emit an
        extern declaration for the referenced C symbol.
    expected_attr_type: For kind="attr", the required AttrDef type. Empty when
        the interface field accepts any non-flags attribute.
    """

    py_field: str
    c_field: str
    kind: str
    region_field: str = ""
    required: bool = False
    c_pointee_type: str = ""
    expected_attr_type: str = ""


@dataclass(frozen=True, slots=True)
class InterfaceSpec:
    """Generator metadata for one interface type.

    python_class: The Python NamedTuple class declared in dsl.py.
    name: Human-readable interface name used in error messages.
    c_struct: Name of the C vtable struct type.
    vtable_field: Field name on loom_op_vtable_t and the per-op .rodata
        constant suffix. These share a name by convention so the generator
        only needs one identifier per interface.
    fields: Ordered tuple of InterfaceFieldSpec for every field on the C
        struct. Order matches the desired .rodata emission order.
    inline: Store the binding directly in loom_op_vtable_t. Inline structs
        include an available byte so zero initialization denotes nonmembership.
    """

    python_class: type
    name: str
    c_struct: str
    vtable_field: str
    fields: tuple[InterfaceFieldSpec, ...]
    inline: bool = False


# Registry of all interfaces known to the generator. Adding a new interface is
# a single entry here plus the C-side struct/cast code.
INTERFACES: tuple[InterfaceSpec, ...] = (
    InterfaceSpec(
        python_class=CachePolicyInterface,
        name="CachePolicyInterface",
        c_struct="loom_cache_policy_vtable_t",
        vtable_field="cache_policy",
        inline=True,
        fields=(
            InterfaceFieldSpec("cache_scope", "scope_attr_index", "attr", expected_attr_type="enum"),
            InterfaceFieldSpec("cache_temporal", "temporal_attr_index", "attr", expected_attr_type="enum"),
        ),
    ),
    InterfaceSpec(
        python_class=CallLikeInterface,
        name="CallLikeInterface",
        c_struct="loom_call_like_vtable_t",
        vtable_field="call_like",
        fields=(
            InterfaceFieldSpec("callee", "callee_attr_index", "attr"),
            InterfaceFieldSpec("effect_contract", "effect_contract_attr_index", "attr"),
            InterfaceFieldSpec("temperature", "temperature_attr_index", "attr"),
            InterfaceFieldSpec("inline_policy", "inline_policy_attr_index", "attr"),
            InterfaceFieldSpec("result_flags", "result_flags_attr_index", "attr", expected_attr_type="bytes"),
            InterfaceFieldSpec("operands", "operand_field_index", "operand"),
            InterfaceFieldSpec("results", "result_offset", "result"),
            InterfaceFieldSpec("kind", "kind", "call_kind"),
        ),
    ),
    InterfaceSpec(
        python_class=FuncLikeInterface,
        name="FuncLikeInterface",
        c_struct="loom_func_like_vtable_t",
        vtable_field="func_like",
        fields=(
            InterfaceFieldSpec("callee", "callee_attr_index", "attr"),
            InterfaceFieldSpec("import_module", "import_module_attr_index", "attr"),
            InterfaceFieldSpec("import_symbol", "import_symbol_attr_index", "attr"),
            InterfaceFieldSpec("target", "target_attr_index", "attr"),
            InterfaceFieldSpec(
                "repr_contract",
                "repr_contract_attr_index",
                "attr",
                expected_attr_type=ATTR_TYPE_STRING,
            ),
            InterfaceFieldSpec("abi", "abi_attr_index", "attr"),
            InterfaceFieldSpec(
                "source_signature",
                "source_signature_attr_index",
                "attr",
                expected_attr_type=ATTR_TYPE_PARAMETERIZED,
            ),
            InterfaceFieldSpec("abi_attrs", "abi_attrs_attr_index", "attr"),
            InterfaceFieldSpec("export_symbol", "export_symbol_attr_index", "attr"),
            InterfaceFieldSpec("export_attrs", "export_attrs_attr_index", "attr"),
            InterfaceFieldSpec("export_linkage", "export_linkage_attr_index", "attr"),
            InterfaceFieldSpec("visibility", "visibility_attr_index", "attr"),
            InterfaceFieldSpec("cc", "cc_attr_index", "attr"),
            InterfaceFieldSpec("effect_contract", "effect_contract_attr_index", "attr"),
            InterfaceFieldSpec("raise_contract", "raise_contract_attr_index", "attr"),
            InterfaceFieldSpec(
                "signature_flags",
                "signature_flags_attr_index",
                "attr",
                expected_attr_type=ATTR_TYPE_BYTES,
            ),
            InterfaceFieldSpec("temperature", "temperature_attr_index", "attr"),
            InterfaceFieldSpec("inline_policy", "inline_policy_attr_index", "attr"),
            InterfaceFieldSpec("predicates", "predicates_attr_index", "attr"),
            InterfaceFieldSpec(
                "requires",
                "requires_attr_index",
                "attr",
                expected_attr_type=ATTR_TYPE_PARAMETERIZED_ARRAY,
            ),
            InterfaceFieldSpec(
                "specialization_count",
                "specialization_count_attr_index",
                "attr",
                expected_attr_type=ATTR_TYPE_I64,
            ),
            InterfaceFieldSpec("body", "body_region_index", "region"),
            InterfaceFieldSpec("unreachable", "unreachable_terminator", "op_kind"),
            InterfaceFieldSpec("template_family", "template_family_attr_index", "attr"),
            InterfaceFieldSpec("priority", "priority_attr_index", "attr"),
            InterfaceFieldSpec("args", "args_operand_field_index", "operand"),
        ),
    ),
    InterfaceSpec(
        python_class=TargetLikeInterface,
        name="TargetLikeInterface",
        c_struct="loom_target_like_vtable_t",
        vtable_field="target_like",
        fields=(
            InterfaceFieldSpec("symbol", "symbol_attr_index", "attr"),
            InterfaceFieldSpec("selector", "selector_attr_index", "attr"),
            InterfaceFieldSpec("extensions", "extension_attrs_attr_index", "attr"),
            InterfaceFieldSpec(
                "descriptor",
                "descriptor",
                "c_ptr",
                c_pointee_type="loom_target_like_descriptor_t",
            ),
        ),
    ),
    InterfaceSpec(
        python_class=LoopLikeInterface,
        name="LoopLikeInterface",
        c_struct="loom_loop_like_vtable_t",
        vtable_field="loop_like",
        fields=(
            InterfaceFieldSpec("body", "body_region_index", "region"),
            InterfaceFieldSpec("condition_region", "condition_region_index", "region"),
            InterfaceFieldSpec("iv", "iv_block_arg_index", "block_arg", region_field="body"),
            InterfaceFieldSpec("iter_args", "iter_args_operand_field_index", "operand"),
            InterfaceFieldSpec("lower_bound", "lower_bound_operand_index", "operand"),
            InterfaceFieldSpec("upper_bound", "upper_bound_operand_index", "operand"),
            InterfaceFieldSpec("step", "step_operand_index", "operand"),
        ),
    ),
    InterfaceSpec(
        python_class=RegionBranchInterface,
        name="RegionBranchInterface",
        c_struct="loom_region_branch_vtable_t",
        vtable_field="region_branch",
        fields=(
            InterfaceFieldSpec("selector", "selector_operand_index", "operand"),
            InterfaceFieldSpec("true_region", "true_region_index", "region"),
            InterfaceFieldSpec("false_region", "false_region_index", "region"),
            InterfaceFieldSpec("case_keys", "case_keys_attr_index", "attr", expected_attr_type=ATTR_TYPE_I64_ARRAY),
        ),
    ),
    InterfaceSpec(
        python_class=MemoryAccessInterface,
        name="MemoryAccessInterface",
        c_struct="loom_memory_access_vtable_t",
        vtable_field="memory_access",
        fields=(
            InterfaceFieldSpec("operation_kind", "operation_kind", "memory_access_operation"),
            InterfaceFieldSpec("view", "view_operand_index", "operand", required=True),
            InterfaceFieldSpec("byte_offset", "byte_offset_operand_index", "operand"),
            InterfaceFieldSpec("value", "value_operand_index", "operand"),
            InterfaceFieldSpec("expected", "expected_operand_index", "operand"),
            InterfaceFieldSpec("replacement", "replacement_operand_index", "operand"),
            InterfaceFieldSpec("mask", "mask_operand_index", "operand"),
            InterfaceFieldSpec("passthrough", "passthrough_operand_index", "operand"),
            InterfaceFieldSpec("offsets", "offsets_operand_index", "operand"),
            InterfaceFieldSpec("indices", "indices_operand_field_index", "operand"),
            InterfaceFieldSpec("static_indices", "static_indices_attr_index", "attr"),
            InterfaceFieldSpec("atomic_kind", "atomic_kind_attr_index", "attr"),
            InterfaceFieldSpec("atomic_ordering", "atomic_ordering_attr_index", "attr"),
            InterfaceFieldSpec("atomic_success_ordering", "atomic_success_ordering_attr_index", "attr"),
            InterfaceFieldSpec("atomic_failure_ordering", "atomic_failure_ordering_attr_index", "attr"),
            InterfaceFieldSpec("atomic_scope", "atomic_scope_attr_index", "attr"),
        ),
    ),
)


_TARGET_PROJECTION_FIELDS: dict[str, tuple[str, str]] = {
    "codegen_format": ("LOOM_TARGET_PROJECTION_VALUE_ENUM_U8", "snapshot.codegen_format"),
    "artifact_format": ("LOOM_TARGET_PROJECTION_VALUE_ENUM_U8", "snapshot.artifact_format"),
    "default_pointer_bitwidth": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.default_pointer_bitwidth"),
    "index_bitwidth": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.index_bitwidth"),
    "offset_bitwidth": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.offset_bitwidth"),
    "max_workgroup_size_x": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.max_workgroup_size.x"),
    "max_workgroup_size_y": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.max_workgroup_size.y"),
    "max_workgroup_size_z": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.max_workgroup_size.z"),
    "max_flat_workgroup_size": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.max_flat_workgroup_size"),
    "max_workgroup_storage_bytes": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U64", "snapshot.max_workgroup_storage_bytes"),
    "subgroup_size": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.subgroup_size"),
    "execution_unit_count": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.execution_unit_count"),
    "max_grid_size_x": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.max_grid_size.x"),
    "max_grid_size_y": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.max_grid_size.y"),
    "max_grid_size_z": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.max_grid_size.z"),
    "max_flat_grid_size": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U64", "snapshot.max_flat_grid_size"),
    "max_workgroup_count_x": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.max_workgroup_count.x"),
    "max_workgroup_count_y": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.max_workgroup_count.y"),
    "max_workgroup_count_z": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.max_workgroup_count.z"),
    "memory_space_generic": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.memory_spaces.generic"),
    "memory_space_global": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.memory_spaces.global"),
    "memory_space_workgroup": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.memory_spaces.workgroup"),
    "memory_space_constant": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.memory_spaces.constant"),
    "memory_space_private": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.memory_spaces.private_memory"),
    "memory_space_host": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.memory_spaces.host"),
    "memory_space_descriptor": ("LOOM_TARGET_PROJECTION_VALUE_I64_TO_U32", "snapshot.memory_spaces.descriptor"),
    "abi": ("LOOM_TARGET_PROJECTION_VALUE_ENUM_U8", "export_plan.abi_kind"),
    "export_symbol": ("LOOM_TARGET_PROJECTION_VALUE_STRING_VIEW", "export_plan.export_symbol"),
    "linkage": ("LOOM_TARGET_PROJECTION_VALUE_ENUM_U8", "export_plan.linkage"),
    "contract_set_key": ("LOOM_TARGET_PROJECTION_VALUE_CONTRACT_SET", "config.contract_set"),
    "contract_feature_bits": ("LOOM_TARGET_PROJECTION_VALUE_BITS64", "config.contract_feature_bits"),
}


def _interface_field_is_explicit(iface: Any, field_name: str) -> bool:
    """Returns true when the declaration explicitly supplied an interface field."""
    explicit_fields = getattr(iface, "_explicit_fields", None)
    return explicit_fields is None or field_name in explicit_fields


def _interface_reference_exists(
    op: Op,
    iface: Any,
    field_spec: InterfaceFieldSpec,
    py_value: Any,
) -> bool:
    """Returns true if an implicitly defaulted interface reference exists."""
    if py_value is None:
        return True
    if field_spec.kind == "attr":
        return any(attr_def.name == py_value and attr_def.attr_type != ATTR_TYPE_FLAGS for attr_def in op.attrs)
    if field_spec.kind == "region":
        return any(region_def.name == py_value for region_def in op.regions)
    if field_spec.kind == "operand":
        return any(operand.name == py_value for operand in op.operands)
    if field_spec.kind == "result":
        return any(result.name == py_value for result in op.results)
    if field_spec.kind == "block_arg":
        region_value = getattr(iface, field_spec.region_field)
        region_def = next(
            (region for region in op.regions if region.name == region_value),
            None,
        )
        if region_def is None:
            return False
        return any(name == py_value for name, _type in region_def.implicit_args)
    return True


def _interface_soft_default_is_absent(
    op: Op,
    iface: Any,
    field_spec: InterfaceFieldSpec,
    py_value: Any,
) -> bool:
    """Returns true when a non-required soft default should emit none."""
    if field_spec.required:
        return False
    if _interface_field_is_explicit(iface, field_spec.py_field):
        return False
    return not _interface_reference_exists(op, iface, field_spec, py_value)


def _resolve_interface_field(
    op: Op,
    iface: Any,
    field_spec: InterfaceFieldSpec,
    interface_name: str,
    ops_by_name: dict[str, Op],
) -> str:
    """Resolves one interface field to its emitted C initializer value."""
    py_value = getattr(iface, field_spec.py_field)
    if isinstance(iface, CallLikeInterface) and field_spec.py_field == "results" and py_value is None:
        return "0"
    if _interface_soft_default_is_absent(op, iface, field_spec, py_value):
        return "255"
    if field_spec.kind == "attr":
        attr_index = c_queries.resolve_attr_index(op, py_value, interface_name)
        if attr_index != 0xFF and field_spec.expected_attr_type:
            attr_def = c_queries.non_flags_attrs(op)[attr_index]
            if attr_def.attr_type != field_spec.expected_attr_type:
                raise ValueError(
                    f"{interface_name} on {op.name!r}: attr {py_value!r} referenced by {field_spec.py_field!r} must have type {field_spec.expected_attr_type!r}, got {attr_def.attr_type!r}"
                )
        return str(attr_index)
    if field_spec.kind == "region":
        return str(c_queries.resolve_region_index(op, py_value, interface_name))
    if field_spec.kind == "operand":
        return str(c_queries.resolve_operand_index(op, py_value, interface_name))
    if field_spec.kind == "result":
        return str(c_queries.resolve_result_index(op, py_value, interface_name))
    if field_spec.kind == "block_arg":
        if not field_spec.region_field:
            raise ValueError(f"{interface_name} field {field_spec.py_field!r}: kind='block_arg' requires region_field to name the region this block arg belongs to")
        region_value = getattr(iface, field_spec.region_field)
        return str(c_queries.resolve_block_arg_index(op, region_value, py_value, interface_name))
    if field_spec.kind == "bool":
        return "true" if py_value else "false"
    if field_spec.kind == "call_kind":
        if not isinstance(py_value, CallLikeKind):
            raise ValueError(f"{interface_name} field {field_spec.py_field!r}: expected CallLikeKind, got {py_value!r}")
        return CALL_LIKE_KIND_MAP[py_value]
    if field_spec.kind == "op_kind":
        if py_value is None:
            return "LOOM_OP_KIND_UNKNOWN"
        referenced_op = ops_by_name.get(py_value)
        if referenced_op is None:
            raise ValueError(f"{interface_name} on {op.name!r}: op kind {py_value!r} must name a registered op")
        if not referenced_op.has_trait("Terminator"):
            raise ValueError(f"{interface_name} on {op.name!r}: op kind {py_value!r} must be a terminator")
        if referenced_op.operands or referenced_op.results or referenced_op.attrs or referenced_op.regions or referenced_op.successors:
            raise ValueError(f"{interface_name} on {op.name!r}: op kind {py_value!r} must have no operands, results, attrs, regions, or successors")
        return c_enum_name(referenced_op)
    if field_spec.kind == "c_ptr":
        if isinstance(iface, TargetLikeInterface) and field_spec.py_field == "descriptor" and iface.bundle_table is not None:
            descriptor = iface.descriptor or f"{c_prefix(op)}_target_like_descriptor"
            return f"&{c_symbols.normalize_c_symbol_reference(descriptor)}"
        if py_value is None:
            return "NULL"
        if not isinstance(py_value, str) or not py_value:
            raise ValueError(f"{interface_name} field {field_spec.py_field!r}: expected C symbol name or None, got {py_value!r}")
        return f"&{c_symbols.normalize_c_symbol_reference(py_value)}"
    if field_spec.kind == "memory_access_operation":
        operation_kind = _memory_access_operation_kind(op, iface, interface_name)
        return _MEMORY_ACCESS_OPERATION_KIND_MAP[operation_kind]
    raise ValueError(f"{interface_name} field {field_spec.py_field!r}: unknown kind {field_spec.kind!r}")


def _resolve_soft_memory_field(
    op: Op,
    iface: MemoryAccessInterface,
    field_name: str,
    field_kind: str,
    interface_name: str,
) -> int | None:
    """Resolves a MemoryAccessInterface field, returning None for absent defaults."""
    field_spec = InterfaceFieldSpec(field_name, "", field_kind)
    py_value = getattr(iface, field_name)
    if _interface_soft_default_is_absent(op, iface, field_spec, py_value):
        return None
    if field_kind == "attr":
        index = c_queries.resolve_attr_index(op, py_value, interface_name)
    elif field_kind == "operand":
        index = c_queries.resolve_operand_index(op, py_value, interface_name)
    else:
        raise ValueError(f"unsupported MemoryAccessInterface field kind {field_kind!r}")
    return None if index == 0xFF else index


def _memory_access_operation_kind(op: Op, iface: MemoryAccessInterface, interface_name: str) -> MemoryAccessOperationKind:
    """Infers and validates the operation family represented by MemoryAccess."""
    value_index = _resolve_soft_memory_field(op, iface, "value", "operand", interface_name)
    expected_index = _resolve_soft_memory_field(op, iface, "expected", "operand", interface_name)
    replacement_index = _resolve_soft_memory_field(op, iface, "replacement", "operand", interface_name)
    atomic_indices = (
        _resolve_soft_memory_field(op, iface, "atomic_kind", "attr", interface_name),
        _resolve_soft_memory_field(op, iface, "atomic_ordering", "attr", interface_name),
        _resolve_soft_memory_field(op, iface, "atomic_success_ordering", "attr", interface_name),
        _resolve_soft_memory_field(op, iface, "atomic_failure_ordering", "attr", interface_name),
        _resolve_soft_memory_field(op, iface, "atomic_scope", "attr", interface_name),
    )
    has_atomic_attrs = any(index is not None for index in atomic_indices)
    has_hint_trait = any(trait.name == "Hint" for trait in op.traits)
    reads = any(effect.kind in (EffectKind.READ, EffectKind.READWRITE) for effect in op.effects)
    writes = any(effect.kind in (EffectKind.WRITE, EffectKind.READWRITE) for effect in op.effects)

    inferred_kind: MemoryAccessOperationKind | None = None
    if expected_index is not None or replacement_index is not None:
        if expected_index is None or replacement_index is None:
            raise ValueError(f"{interface_name} on {op.name!r}: compare-exchange requires both expected and replacement operands")
        if not reads or not writes or not has_atomic_attrs:
            raise ValueError(f"{interface_name} on {op.name!r}: compare-exchange requires read/write effects and atomic attrs")
        inferred_kind = MemoryAccessOperationKind.ATOMIC_CMPXCHG
    elif has_atomic_attrs:
        if reads and not writes and value_index is None and len(op.results) == 1:
            inferred_kind = MemoryAccessOperationKind.ATOMIC_LOAD
        elif writes and not reads and value_index is not None and not op.results:
            inferred_kind = MemoryAccessOperationKind.ATOMIC_STORE
        elif reads and writes and value_index is not None:
            inferred_kind = MemoryAccessOperationKind.ATOMIC_REDUCE if not op.results else MemoryAccessOperationKind.ATOMIC_RMW
        else:
            raise ValueError(f"{interface_name} on {op.name!r}: atomic update requires read/write effects and a value operand")
    elif reads and not writes:
        inferred_kind = MemoryAccessOperationKind.LOAD
    elif writes and not reads:
        if value_index is None:
            raise ValueError(f"{interface_name} on {op.name!r}: write access requires a value operand")
        inferred_kind = MemoryAccessOperationKind.STORE
    elif not reads and not writes and has_hint_trait:
        inferred_kind = MemoryAccessOperationKind.PREFETCH

    if inferred_kind is None:
        raise ValueError(f"{interface_name} on {op.name!r}: unable to infer memory access operation kind from effects and roles")
    if iface.operation_kind is not None and iface.operation_kind != inferred_kind:
        raise ValueError(f"{interface_name} on {op.name!r}: explicit operation kind {iface.operation_kind.value!r} does not match inferred kind {inferred_kind.value!r}")
    return inferred_kind


def _validate_call_like_interface(op: Op, iface: CallLikeInterface, interface_name: str) -> None:
    """Validates CallLikeInterface's trailing argument-slice contract."""
    operand_index = c_queries.resolve_operand_index(op, iface.operands, interface_name)
    operand = op.operands[operand_index]
    if not operand.variadic:
        raise ValueError(f"{interface_name} on {op.name!r}: operand {iface.operands!r} must be variadic")
    if iface.results is None:
        if op.results:
            raise ValueError(f"{interface_name} on {op.name!r}: results=None requires the operation to declare no results")
        return

    result_index = c_queries.resolve_result_index(op, iface.results, interface_name)
    result = op.results[result_index]
    if not result.variadic:
        raise ValueError(f"{interface_name} on {op.name!r}: result {iface.results!r} must be variadic")
    if result_index + 1 != len(op.results):
        raise ValueError(f"{interface_name} on {op.name!r}: result {iface.results!r} must be the trailing result field")


def _validate_loop_like_interface(op: Op, iface: LoopLikeInterface, interface_name: str) -> None:
    """Validates LoopLikeInterface's carried-state boundary contract."""
    iter_args_index = c_queries.resolve_operand_index(op, iface.iter_args, interface_name)
    if not op.operands[iter_args_index].variadic:
        raise ValueError(f"{interface_name} on {op.name!r}: operand {iface.iter_args!r} must be variadic")

    results_index = c_queries.resolve_result_index(op, iface.results, interface_name)
    if len(op.results) != 1 or results_index != 0 or not op.results[results_index].variadic:
        raise ValueError(f"{interface_name} on {op.name!r}: carried results {iface.results!r} must be the only variadic result field")

    body_index = c_queries.resolve_region_index(op, iface.body, interface_name)
    body = op.regions[body_index]
    if body.variadic or body.optional or not body.single_block or body.terminator is None:
        raise ValueError(f"{interface_name} on {op.name!r}: body {iface.body!r} must be a required single-block region with a terminator")

    bound_names = (iface.lower_bound, iface.upper_bound, iface.step)
    present_bound_count = sum(name is not None for name in bound_names)
    if present_bound_count not in (0, len(bound_names)):
        raise ValueError(f"{interface_name} on {op.name!r}: lower_bound, upper_bound, and step must be declared together")
    has_counted_range = present_bound_count == len(bound_names)
    has_condition_region = iface.condition_region is not None
    if has_counted_range == has_condition_region:
        raise ValueError(f"{interface_name} on {op.name!r}: requires exactly one of a counted range or condition region")

    expected_region_count = 1 if has_counted_range else 2
    if len(op.regions) != expected_region_count:
        control = "counted" if has_counted_range else "condition-controlled"
        raise ValueError(f"{interface_name} on {op.name!r}: {control} loops require exactly {expected_region_count} region(s), got {len(op.regions)}")

    if has_counted_range:
        if body.arg_source != iface.iter_args:
            raise ValueError(f"{interface_name} on {op.name!r}: counted body {iface.body!r} must source carried arguments from {iface.iter_args!r}")
        result_constraints = [constraint for constraint in op.constraints if constraint.name == "IterArgsMatchResults" and constraint.args == (iface.iter_args, iface.results)]
        if len(result_constraints) != 1:
            raise ValueError(f"{interface_name} on {op.name!r}: counted loops require one IterArgsMatchResults{(iface.iter_args, iface.results)!r}")
        required_constraints = (
            ("YieldCountMatches", (iface.body, iface.results)),
            ("YieldTypesMatch", (iface.body, iface.results)),
        )
        for constraint_name, constraint_args in required_constraints:
            if not any(constraint.name == constraint_name and constraint.args == constraint_args for constraint in op.constraints):
                raise ValueError(f"{interface_name} on {op.name!r}: requires {constraint_name}{constraint_args!r}")
        if iface.iv is None:
            raise ValueError(f"{interface_name} on {op.name!r}: counted loops require an induction variable")
        for bound_name in bound_names:
            bound = op.operands[c_queries.resolve_operand_index(op, bound_name, interface_name)]
            if bound.optional or bound.variadic:
                raise ValueError(f"{interface_name} on {op.name!r}: range operand {bound_name!r} must be a single required value")
        iv_index = c_queries.resolve_block_arg_index(op, iface.body, iface.iv, interface_name)
        expected_iv_type = f"type_of:{iface.lower_bound}"
        if body.implicit_args[iv_index][1] != expected_iv_type:
            raise ValueError(f"{interface_name} on {op.name!r}: induction variable {iface.iv!r} must use {expected_iv_type!r}")
        if iv_index != 0 or len(body.implicit_args) != 1:
            raise ValueError(f"{interface_name} on {op.name!r}: induction variable must be the only implicit body argument")
    else:
        if body.arg_source != iface.results:
            raise ValueError(f"{interface_name} on {op.name!r}: condition body {iface.body!r} must source carried arguments from {iface.results!r}")
        if iface.iv is not None:
            raise ValueError(f"{interface_name} on {op.name!r}: condition loops cannot declare an induction variable")
        condition_index = c_queries.resolve_region_index(op, iface.condition_region, interface_name)
        if condition_index == body_index:
            raise ValueError(f"{interface_name} on {op.name!r}: condition and body must be distinct regions")
        condition = op.regions[condition_index]
        if condition.variadic or condition.optional or not condition.single_block or condition.terminator is None:
            raise ValueError(f"{interface_name} on {op.name!r}: condition region {iface.condition_region!r} must be a required single-block region with a terminator")
        if body.implicit_args:
            raise ValueError(f"{interface_name} on {op.name!r}: condition-loop carried body arguments must begin at block argument zero")
        condition_constraints = (
            (
                "ConditionForwardedCountMatchesBlockArgs",
                (iface.condition_region, iface.body, iface.results),
            ),
            (
                "ConditionForwardedTypesMatchBlockArgs",
                (iface.condition_region, iface.body, iface.results),
            ),
            ("YieldCountMatches", (iface.body, iface.condition_region)),
            ("YieldTypesMatch", (iface.body, iface.condition_region)),
        )
        for constraint_name, constraint_args in condition_constraints:
            if not any(constraint.name == constraint_name and constraint.args == constraint_args for constraint in op.constraints):
                raise ValueError(f"{interface_name} on {op.name!r}: requires {constraint_name}{constraint_args!r}")


def _validate_memory_access_interface(op: Op, iface: MemoryAccessInterface, interface_name: str) -> None:
    """Validates MemoryAccessInterface's optional role coherence."""
    for attr_def in op.attrs:
        if attr_def.attr_type == ATTR_TYPE_FLAGS and (attr_def.enum_def is None or attr_def.enum_def.c_type != "loom_memory_access_flags_t"):
            raise ValueError(f"{interface_name} on {op.name!r}: instance flags must use the shared memory-access flag vocabulary")
    if iface.view is None:
        raise ValueError(f"{interface_name} on {op.name!r}: view operand is required")
    c_queries.resolve_operand_index(op, iface.view, interface_name)
    indices_index = _resolve_soft_memory_field(op, iface, "indices", "operand", interface_name)
    if indices_index is not None:
        indices_operand = op.operands[indices_index]
        if not indices_operand.variadic:
            raise ValueError(f"{interface_name} on {op.name!r}: operand {iface.indices!r} must be variadic")

    byte_offset_index = _resolve_soft_memory_field(op, iface, "byte_offset", "operand", interface_name)
    offsets_index = _resolve_soft_memory_field(op, iface, "offsets", "operand", interface_name)
    static_indices_index = _resolve_soft_memory_field(op, iface, "static_indices", "attr", interface_name)
    if byte_offset_index is not None and (offsets_index is not None or indices_index is not None or static_indices_index is not None):
        raise ValueError(f"{interface_name} on {op.name!r}: byte_offset is mutually exclusive with logical indices and per-lane offsets")

    atomic_ordering_index = _resolve_soft_memory_field(op, iface, "atomic_ordering", "attr", interface_name)
    atomic_success_ordering_index = _resolve_soft_memory_field(op, iface, "atomic_success_ordering", "attr", interface_name)
    atomic_failure_ordering_index = _resolve_soft_memory_field(op, iface, "atomic_failure_ordering", "attr", interface_name)
    if (atomic_success_ordering_index is None) != (atomic_failure_ordering_index is None):
        raise ValueError(f"{interface_name} on {op.name!r}: atomic_success_ordering and atomic_failure_ordering must be declared together")
    if atomic_ordering_index is not None and atomic_success_ordering_index is not None:
        raise ValueError(f"{interface_name} on {op.name!r}: use either atomic_ordering or success/failure orderings, not both")
    _memory_access_operation_kind(op, iface, interface_name)


def _target_like_projection_entries(op: Op) -> list[tuple[int, str, str, str]]:
    entries: list[tuple[int, str, str, str]] = []
    for attr_def in op.attrs:
        projection = _TARGET_PROJECTION_FIELDS.get(attr_def.name)
        if projection is None:
            continue
        value_kind, storage_field = projection
        attr_index = c_queries.resolve_attr_index(op, attr_def.name, "TargetLikeInterface")
        fact_field = f"LOOM_TARGET_FACT_FIELD_{attr_def.name.upper()}"
        entries.append((attr_index, fact_field, value_kind, storage_field))
    return entries


def emit_target_like_descriptor(op: Op, iface: TargetLikeInterface, lines: list[str]) -> None:
    if iface.bundle_table is None:
        return
    if iface.fact_type is not None and iface.fact_specialization != TargetFactSpecialization.EXACT:
        raise ValueError(f"TargetLikeInterface on {op.name!r}: an external fact type owns its specialization relation")
    if iface.fact_projector is not None and iface.fact_type is None:
        raise ValueError(f"TargetLikeInterface on {op.name!r}: a family fact projector requires an external fact type")
    descriptor = c_symbols.normalize_c_symbol_reference(iface.descriptor or f"{c_prefix(op)}_target_like_descriptor")
    bundle_table = c_symbols.normalize_c_symbol_reference(iface.bundle_table)
    prefix = c_prefix(op)
    if iface.fact_type is None:
        fact_type = f"{prefix}_fact_type"
        lines.append(f"const loom_target_fact_type_t {fact_type} = {{")
        lines.append(f'    .name = IREE_SVL("{op.group.name}"),')
        lines.append("    .storage_size = sizeof(loom_target_facts_t),")
        lines.append("    .satisfies_identity_requirement = loom_target_facts_selector_satisfies_identity_requirement,")
        if iface.fact_specialization == TargetFactSpecialization.STRUCTURAL:
            lines.append("    .satisfies_specialization_requirement = loom_target_facts_structural_satisfy_specialization_requirement,")
        lines.append("};")
    else:
        fact_type = c_symbols.normalize_c_symbol_reference(iface.fact_type)
    projections = _target_like_projection_entries(op)
    projection_array = "NULL"
    if projections:
        projection_array = f"{prefix}_target_projections"
        lines.append(f"static const loom_target_projection_t {projection_array}[] = {{")
        for attr_index, fact_field, value_kind, storage_field in projections:
            lines.append(f"    {{offsetof(loom_target_bundle_storage_t, {storage_field}), {attr_index}, {fact_field}, {value_kind}}},")
        lines.append("};")
    lines.append(f"static const loom_target_like_descriptor_t {descriptor} = {{")
    lines.append(f"    .bundle_table = &{bundle_table},")
    if projection_array != "NULL":
        lines.append(f"    .projections = {projection_array},")
        lines.append(f"    .projection_count = IREE_ARRAYSIZE({projection_array}),")
    lines.append(f"    .fact_type = &{fact_type},")
    if iface.fact_projector is not None:
        fact_projector = c_symbols.normalize_c_symbol_reference(iface.fact_projector)
        lines.append(f"    .fact_projector = &{fact_projector},")
    lines.append("};")
    lines.append("")


def _validate_cache_policy_interface(op: Op, iface: CachePolicyInterface, interface_name: str) -> None:
    if (iface.cache_scope is None) != (iface.cache_temporal is None):
        raise ValueError(f"{interface_name} on {op.name!r}: cache_scope and cache_temporal must be declared together")
    for name, c_type in ((iface.cache_scope, "loom_cache_scope_t"), (iface.cache_temporal, "loom_cache_temporal_t")):
        index = c_queries.resolve_attr_index(op, name, interface_name)
        if index == 0xFF:
            continue
        attr_def = c_queries.non_flags_attrs(op)[index]
        if attr_def.attr_type != "enum" or attr_def.enum_def is None or attr_def.enum_def.c_type != c_type:
            raise ValueError(f"{interface_name} on {op.name!r}: attr {name!r} must use the shared {c_type} enum")


def _validate_region_branch_interface(op: Op, iface: RegionBranchInterface, interface_name: str) -> None:
    """Validates Boolean or explicitly keyed branch roles."""
    if (iface.true_region is None) != (iface.false_region is None):
        raise ValueError(f"{interface_name} on {op.name!r}: true_region and false_region must be declared together")
    if iface.true_region is not None and iface.true_region == iface.false_region:
        raise ValueError(f"{interface_name} on {op.name!r}: true_region and false_region must be distinct")
    if iface.true_region is not None:
        if iface.case_keys is not None:
            raise ValueError(f"{interface_name} on {op.name!r}: Boolean regions and case_keys are mutually exclusive")
        if len(op.regions) != 2 or op.regions[0].optional or any(region.variadic for region in op.regions):
            raise ValueError(f"{interface_name} on {op.name!r}: a Boolean branch requires two fixed regions with the first always present")
    if iface.case_keys is not None:
        if len(op.regions) != 2 or op.regions[0].optional or op.regions[0].variadic or not op.regions[1].variadic:
            raise ValueError(f"{interface_name} on {op.name!r}: case_keys requires a default region followed by variadic cases")
        keys = c_queries.non_flags_attrs(op)[c_queries.resolve_attr_index(op, iface.case_keys, interface_name)]
        if keys.optional:
            raise ValueError(f"{interface_name} on {op.name!r}: case_keys must be a required attribute")


def direct_branch_initializer(op: Op) -> str | None:
    """Validates a direct branch and resolves its optional storage identity range."""
    iface = c_queries.find_interface(op, DirectBranchInterface)
    if iface is None:
        return None
    interface_name = "DirectBranchInterface"
    if not op.has_trait("Terminator"):
        raise ValueError(f"{interface_name} on {op.name!r}: operation must be a terminator")
    if op.successor_selector is not None:
        raise ValueError(f"{interface_name} on {op.name!r}: operation cannot declare a successor selector")
    if len(op.successors) != 1 or op.successors[0].name != iface.dest:
        raise ValueError(f"{interface_name} on {op.name!r}: dest {iface.dest!r} must name the sole successor")
    if op.results or op.regions:
        raise ValueError(f"{interface_name} on {op.name!r}: operation cannot have results or regions")
    if iface.args is None:
        if op.operands:
            raise ValueError(f"{interface_name} on {op.name!r}: args=None requires an operandless operation")
    elif len(op.operands) != 1 or op.operands[0].name != iface.args or not op.operands[0].variadic:
        raise ValueError(f"{interface_name} on {op.name!r}: args {iface.args!r} must name the sole variadic operand field")
    if iface.identity_range is None:
        return "{.start_attr_index = LOOM_ATTR_INDEX_NONE, .count_attr_index = LOOM_ATTR_INDEX_NONE}"
    if iface.args is None or not op.has_trait("StorageRelation"):
        raise ValueError(f"{interface_name} on {op.name!r}: identity_range requires a payload and StorageRelation")
    start, count = (c_queries.resolve_attr_index(op, name, interface_name) for name in iface.identity_range)
    attrs = c_queries.non_flags_attrs(op)
    if start == count or any(attrs[i].optional or attrs[i].attr_type != ATTR_TYPE_I64 for i in (start, count)):
        raise ValueError(f"{interface_name} on {op.name!r}: identity_range requires two distinct required i64 attributes")
    return f"{{.start_attr_index = {start}, .count_attr_index = {count}}}"


def op_implements_value_duplication(op: Op) -> bool:
    """Validates and returns ValueDuplicationInterface membership for ``op``."""
    iface = c_queries.find_interface(op, ValueDuplicationInterface)
    if iface is None:
        return False
    interface_name = "ValueDuplicationInterface"
    if len(op.operands) != 1 or op.operands[0].name != iface.sources or not op.operands[0].variadic:
        raise ValueError(f"{interface_name} on {op.name!r}: sources {iface.sources!r} must name the sole variadic operand field")
    if len(op.results) != 1 or op.results[0].name != iface.duplicates or not op.results[0].variadic:
        raise ValueError(f"{interface_name} on {op.name!r}: duplicates {iface.duplicates!r} must name the sole variadic result field")
    if isinstance(op.results[0], TiedResult):
        raise ValueError(f"{interface_name} on {op.name!r}: duplicate results cannot be tied")
    if op.results[0].allocates:
        raise ValueError(f"{interface_name} on {op.name!r}: duplicate results cannot declare fresh resource allocation")
    if op.regions or op.successors:
        raise ValueError(f"{interface_name} on {op.name!r}: operation cannot have regions or successors")
    if not op.has_trait("UniqueIdentity"):
        raise ValueError(f"{interface_name} on {op.name!r}: operation must declare UniqueIdentity")
    if op.has_trait("FactIdentity") or op.has_trait("ValueAlias"):
        raise ValueError(f"{interface_name} on {op.name!r}: duplicate ownership cannot be a FactIdentity or ValueAlias")
    expected_constraint = (iface.duplicates, iface.sources)
    if not any(constraint.name == "VariadicValuesMatch" and constraint.args == expected_constraint for constraint in op.constraints):
        raise ValueError(f"{interface_name} on {op.name!r}: operation must declare VariadicValuesMatch{expected_constraint!r}")
    for field in (iface.sources, iface.duplicates):
        if not any(constraint.name == "ClosedValueTuple" and constraint.args == (field,) and constraint.data == iface.carrier for constraint in op.constraints):
            raise ValueError(f"{interface_name} on {op.name!r}: operation must declare ClosedValueTuple({field!r}, {iface.carrier!r})")
    if op.facts is None:
        raise ValueError(f"{interface_name} on {op.name!r}: operation must provide fact inference")
    return True


def _interface_field_initializers(op: Op, spec: InterfaceSpec, iface: Any, ops_by_name: dict[str, Op]) -> list[str]:
    """Resolves and validates the fields of an implemented interface."""
    if isinstance(iface, CachePolicyInterface):
        _validate_cache_policy_interface(op, iface, spec.name)
    if isinstance(iface, CallLikeInterface):
        _validate_call_like_interface(op, iface, spec.name)
    if isinstance(iface, LoopLikeInterface):
        _validate_loop_like_interface(op, iface, spec.name)
    if isinstance(iface, RegionBranchInterface):
        _validate_region_branch_interface(op, iface, spec.name)
    if isinstance(iface, MemoryAccessInterface):
        _validate_memory_access_interface(op, iface, spec.name)
    lines = ["    .available = true,"] if spec.inline else []
    for field_spec in spec.fields:
        value_str = _resolve_interface_field(op, iface, field_spec, spec.name, ops_by_name)
        lines.append(f"    .{field_spec.c_field} = {value_str},")
    if isinstance(iface, FuncLikeInterface):
        symbol_interfaces = op.symbol_def.interfaces if op.symbol_def is not None else []
        flags = []
        if "kernel_entry" in symbol_interfaces:
            flags.append("LOOM_FUNC_LIKE_FLAG_KERNEL_ENTRY")
        if "kernel" in symbol_interfaces:
            flags.append("LOOM_FUNC_LIKE_FLAG_KERNEL")
        func_like_flags = " | ".join(flags) or "0"
        lines.append(f"    .flags = {func_like_flags},")
        layout = compute_layout(op)
        if layout.func_body_region_index is not None:
            body = op.regions[layout.func_body_region_index]
            return_kind = c_traits.region_terminator_kind(op, body, ops_by_name)
            lines.append(f"    .return_terminator = {return_kind},")
        segment_count = len(op.operands) if iface.args is not None and layout.segmented_operands else 0
        lines.append(f"    .args_operand_segment_count = {segment_count},")
    if isinstance(iface, CallLikeInterface):
        layout = compute_layout(op)
        segment_count = len(op.operands) if layout.segmented_operands else 0
        lines.append(f"    .operand_segment_count = {segment_count},")
    if isinstance(iface, LoopLikeInterface):
        layout = compute_layout(op)
        lines.append(f"    .operand_field_count = {len(op.operands)},")
        lines.append(f"    .segmented_operands = {'true' if layout.segmented_operands else 'false'},")
    return lines


def emit_interface_vtable(op: Op, spec: InterfaceSpec, lines: list[str], ops_by_name: dict[str, Op]) -> None:
    """Appends a separate metadata declaration for pointer-based interfaces."""
    iface = c_queries.find_interface(op, spec.python_class)
    if iface is None or spec.inline:
        return
    lines.append(f"static const {spec.c_struct} {c_prefix(op)}_{spec.vtable_field} = {{")
    lines.extend(_interface_field_initializers(op, spec, iface, ops_by_name))
    lines.append("};")
    lines.append("")


def interface_vtable_initializer(op: Op, spec: InterfaceSpec, ops_by_name: dict[str, Op]) -> str | None:
    """Returns the binding initializer, or None when the interface is absent."""
    iface = c_queries.find_interface(op, spec.python_class)
    if iface is None:
        return None
    if spec.inline:
        fields = " ".join(line.strip() for line in _interface_field_initializers(op, spec, iface, ops_by_name))
        return f"{{ {fields} }}"
    return f"&{c_prefix(op)}_{spec.vtable_field}"


def interface_c_ptr_symbols(ops: Sequence[Op]) -> list[tuple[str, str]]:
    """Returns sorted (type, symbol) extern declarations for interface C pointers."""
    declarations: set[tuple[str, str]] = set()
    for op in ops:
        for spec in INTERFACES:
            iface = c_queries.find_interface(op, spec.python_class)
            if iface is None:
                continue
            for field_spec in spec.fields:
                if field_spec.kind != "c_ptr":
                    continue
                if isinstance(iface, TargetLikeInterface) and field_spec.py_field == "descriptor" and iface.bundle_table is not None:
                    continue
                if not field_spec.c_pointee_type:
                    raise ValueError(f"{spec.name} field {field_spec.py_field!r}: kind='c_ptr' requires c_pointee_type")
                py_value = getattr(iface, field_spec.py_field)
                if py_value is None:
                    continue
                if not isinstance(py_value, str) or not py_value:
                    raise ValueError(f"{spec.name} field {field_spec.py_field!r}: expected C symbol name or None, got {py_value!r}")
                declarations.add((field_spec.c_pointee_type, c_symbols.normalize_c_symbol_reference(py_value)))
    return sorted(declarations)


def target_like_bundle_table_symbols(ops: Sequence[Op]) -> list[str]:
    symbols: set[str] = set()
    for op in ops:
        iface = c_queries.find_interface(op, TargetLikeInterface)
        if iface is None or iface.bundle_table is None:
            continue
        symbols.add(c_symbols.normalize_c_symbol_reference(iface.bundle_table))
    return sorted(symbols)


def target_like_fact_type_symbols(ops: Sequence[Op]) -> list[str]:
    symbols: set[str] = set()
    for op in ops:
        iface = c_queries.find_interface(op, TargetLikeInterface)
        if iface is None or iface.fact_type is None:
            continue
        symbols.add(c_symbols.normalize_c_symbol_reference(iface.fact_type))
    return sorted(symbols)


def target_like_generated_fact_type_symbols(ops: Sequence[Op]) -> list[str]:
    symbols: set[str] = set()
    for op in ops:
        iface = c_queries.find_interface(op, TargetLikeInterface)
        if iface is None or iface.bundle_table is None or iface.fact_type is not None:
            continue
        symbols.add(f"{c_prefix(op)}_fact_type")
    return sorted(symbols)


def target_like_fact_projector_symbols(ops: Sequence[Op]) -> list[str]:
    symbols: set[str] = set()
    for op in ops:
        iface = c_queries.find_interface(op, TargetLikeInterface)
        if iface is None or iface.fact_projector is None:
            continue
        symbols.add(c_symbols.normalize_c_symbol_reference(iface.fact_projector))
    return sorted(symbols)
