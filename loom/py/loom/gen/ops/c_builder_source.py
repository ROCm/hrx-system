# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""C builders.c source generation for Loom ops."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from loom.assembly import BINDING_TYPE_BLOCK_ARG, StableKeyRef
from loom.builder_model import FIXED_RESULT_TYPES, fixed_result_type_constraints
from loom.dsl import (
    EncodingFamilyDef,
    LoopLikeInterface,
    Op,
    ParameterizedAttrDef,
    TypeConstraint,
)
from loom.fields import FieldKind, compute_layout
from loom.gen.ops import c_builder_model, c_queries
from loom.gen.ops.c_enum_attrs import SharedEnumMap
from loom.gen.ops.c_enum_attrs import (
    collect_encoding_enum_types as _collect_encoding_enum_types,
)
from loom.gen.ops.c_enum_attrs import collect_shared_enums as _collect_shared_enums
from loom.gen.ops.c_names import COPYRIGHT
from loom.gen.ops.c_names import c_enum_name as _c_enum_name
from loom.gen.ops.c_names import c_prefix as _c_prefix
from loom.gen.ops.c_parameterized_attrs import (
    generate_parameterized_attr_source_lines as _generate_parameterized_attr_source_lines,
)
from loom.gen.support.generated_file import line_comment_header
from loom.ir import ErrorType, ScalarType


def _emit_builder_count_check(
    lines: list[str],
    *,
    count: str,
    max_value: str,
    label: str,
) -> None:
    """Emits a C range check before narrowing a host-size builder count."""
    lines.append("  IREE_RETURN_IF_ERROR(loom_builder_check_count_range(")
    lines.append(f'      {count}, {max_value}, IREE_SV("{label}")));')


def _emit_builder_i64_array_storage(
    lines: list[str],
    *,
    source: str,
    count: str,
    storage: str,
    op_name: str,
    field_name: str,
    indent: str = "",
) -> None:
    """Emits C code that copies an i64-array attr payload into the builder."""
    lines.append(f"{indent}int64_t* {storage} = NULL;")
    lines.append(f"{indent}IREE_RETURN_IF_ERROR(")
    lines.append(f"{indent}    loom_builder_copy_i64_array_attr_storage(")
    lines.append(f'{indent}        builder, {source}, {count}, IREE_SV("{op_name} {field_name}"),')
    lines.append(f"{indent}        &{storage}));")


def _emit_builder_f64_array_storage(
    lines: list[str],
    *,
    source: str,
    count: str,
    storage: str,
    indent: str = "",
) -> None:
    """Emits C code that copies an f64-array attr payload into the builder."""
    lines.append(f"{indent}const double* {storage} = NULL;")
    lines.append(f"{indent}IREE_RETURN_IF_ERROR(")
    lines.append(f"{indent}    loom_builder_copy_f64_array_attr_storage(")
    lines.append(f"{indent}        builder, {source}, {count}, &{storage}));")


def _emit_builder_enum_array_storage(
    lines: list[str],
    *,
    source: str,
    storage: str,
    op_name: str,
    field_name: str,
    indent: str = "",
) -> None:
    """Emits C code that copies an enum-array attr payload into the builder."""
    lines.append(f"{indent}const uint8_t* {storage} = NULL;")
    lines.append(f"{indent}IREE_RETURN_IF_ERROR(loom_builder_copy_enum_array_attr_storage(")
    lines.append(f'{indent}    builder, {source}, IREE_SV("{op_name} {field_name}"),')
    lines.append(f"{indent}    &{storage}));")


def _emit_builder_string_array_storage(
    lines: list[str],
    *,
    source: str,
    storage: str,
    op_name: str,
    field_name: str,
    indent: str = "",
) -> None:
    """Emits C code that copies a string-array attr payload into the builder."""
    lines.append(f"{indent}const loom_string_id_t* {storage} = NULL;")
    lines.append(f"{indent}IREE_RETURN_IF_ERROR(loom_builder_copy_string_array_attr_storage(")
    lines.append(f'{indent}    builder, {source}, IREE_SV("{op_name} {field_name}"),')
    lines.append(f"{indent}    &{storage}));")


def _emit_builder_signed_enum_set_storage(
    lines: list[str],
    *,
    source: str,
    storage: str,
    word_count: str,
    op_name: str,
    field_name: str,
    indent: str = "",
) -> None:
    """Emits C code that canonicalizes a signed enum-set into the builder."""
    lines.append(f"{indent}const uint64_t* {storage} = NULL;")
    lines.append(f"{indent}uint16_t {word_count} = 0;")
    lines.append(f"{indent}IREE_RETURN_IF_ERROR(")
    lines.append(f"{indent}    loom_builder_copy_signed_enum_set_attr_storage(")
    lines.append(f'{indent}        builder, {source}, IREE_SV("{op_name} {field_name}"),')
    lines.append(f"{indent}        &{storage}, &{word_count}));")


def _emit_builder_symbol_array_storage(
    lines: list[str],
    *,
    source: str,
    storage: str,
    op_name: str,
    field_name: str,
    indent: str = "",
) -> None:
    """Emits C code that copies a symbol-array attr payload into the builder."""
    lines.append(f"{indent}const loom_symbol_ref_t* {storage} = NULL;")
    lines.append(f"{indent}IREE_RETURN_IF_ERROR(loom_builder_copy_symbol_array_attr_storage(")
    lines.append(f'{indent}    builder, {source}, IREE_SV("{op_name} {field_name}"),')
    lines.append(f"{indent}    &{storage}));")


def _emit_builder_symbol_set(
    lines: list[str],
    *,
    source: str,
    storage: str,
    op_name: str,
    field_name: str,
    indent: str = "",
) -> None:
    """Emits pre-allocation symbol-set construction."""
    duplicate = f"{storage}_duplicate"
    lines.append(f"{indent}loom_symbol_ref_t {duplicate} = loom_symbol_ref_null();")
    lines.append(f"{indent}IREE_RETURN_IF_ERROR(")
    lines.append(f"{indent}    loom_module_try_make_symbol_set(")
    lines.append(f"{indent}        builder->module, {source}, &{duplicate}, &{storage}));")
    lines.append(f"{indent}if (loom_symbol_ref_is_valid({duplicate})) {{")
    lines.append(f"{indent}  return iree_make_status(")
    lines.append(f"{indent}      IREE_STATUS_INVALID_ARGUMENT,")
    lines.append(f'{indent}      "{op_name} {field_name} contains duplicate symbol id %u",')
    lines.append(f"{indent}      (unsigned){duplicate}.symbol_id);")
    lines.append(f"{indent}}}")


def _emit_builder_predicate_list_storage(
    lines: list[str],
    *,
    source: str,
    count: str,
    storage: str,
    op_name: str,
    field_name: str,
    indent: str = "",
) -> None:
    """Emits C code that copies a predicate-list attr payload into the builder."""
    lines.append(f"{indent}loom_predicate_t* {storage} = NULL;")
    lines.append(f"{indent}IREE_RETURN_IF_ERROR(")
    lines.append(f"{indent}    loom_builder_copy_predicate_list_attr_storage(")
    lines.append(f'{indent}        builder, {source}, {count}, IREE_SV("{op_name} {field_name}"),')
    lines.append(f"{indent}        &{storage}));")


def _emit_builder_bytes_storage(
    lines: list[str],
    *,
    source: str,
    storage: str,
    op_name: str,
    field_name: str,
    indent: str = "",
) -> None:
    """Emits C code that copies a byte attr payload into the builder."""
    lines.append(f"{indent}const uint8_t* {storage} = NULL;")
    lines.append(f"{indent}IREE_RETURN_IF_ERROR(")
    lines.append(f"{indent}    loom_builder_copy_bytes_attr_storage(")
    lines.append(f'{indent}        builder, {source}, IREE_SV("{op_name} {field_name}"),')
    lines.append(f"{indent}        &{storage}));")


def _fixed_result_type_c_expr(result_constraint: TypeConstraint) -> str | None:
    """Returns a C expression for a result type fixed by the op declaration."""
    match FIXED_RESULT_TYPES.get(result_constraint):
        case None:
            return None
        case ScalarType(kind=kind):
            return f"loom_type_scalar(LOOM_SCALAR_TYPE_{kind.name})"
        case ErrorType():
            return "loom_type_error()"
        case result_type:
            raise ValueError(f"no C builder expression for fixed type {result_type}")


def _c_parameter_name(name: object) -> str:
    """Returns the C/C++ parameter spelling for a semantic field name."""
    return c_builder_model.c_parameter_name(name)


def _condition_loop_result_fallback_source(op: Op) -> str | None:
    """Returns the initial-state field used for optional result inference."""
    loop_like = c_queries.find_interface(op, LoopLikeInterface)
    if loop_like is None or loop_like.condition_region is None:
        return None
    return loop_like.iter_args


def _has_result_backed_region(op: Op) -> bool:
    """Returns whether a region entry tuple is sourced from op results."""
    result_names = {result.name for result in op.results}
    return any(region.arg_source in result_names for region in op.regions)


def _single_builder_type_result_exprs(op: Op) -> list[str]:
    """Returns fixed result type expressions for a compact result_type builder."""
    result_exprs: list[str] = []
    dynamic_result_count = 0
    for result in op.results:
        expr = _fixed_result_type_c_expr(result.type_constraint)
        if expr is None:
            dynamic_result_count += 1
            expr = "result_type"
        result_exprs.append(expr)
    if dynamic_result_count > 1:
        raise ValueError(f"Op '{op.name}': fixed-result builder needs {dynamic_result_count} dynamic result types; use a result_types parameter instead")
    return result_exprs


def _format_builder_definition(prefix: str, c_params: list[str]) -> list[str]:
    """Formats the opening lines of one generated builder definition."""
    lines = [f"iree_status_t {prefix}_build("]
    for i, param in enumerate(c_params):
        terminator = "," if i < len(c_params) - 1 else ") {"
        lines.append(f"    {param}{terminator}")
    return lines


def _generate_pattern_builder_implementation(
    prefix: str,
    enum_name: str,
    pattern: str,
) -> list[str]:
    """Generates a typed wrapper around a shared fixed-shape builder."""
    lines = _format_builder_definition(prefix, c_builder_model.build_pattern_c_param_list(pattern))
    instance_flags = "instance_flags" if pattern.endswith("_WITH_FLAGS") else "0"
    shape = pattern.removesuffix("_WITH_FLAGS")

    if shape == "BINARY":
        lines.append("  return loom_builder_build_binary_op(")
        lines.append(f"      builder, {enum_name}, {instance_flags}, lhs, rhs, result_type,")
        lines.append("      location, out_op);")
    elif shape == "UNARY":
        lines.append("  return loom_builder_build_unary_op(")
        lines.append(f"      builder, {enum_name}, {instance_flags}, input, result_type,")
        lines.append("      location, out_op);")
    elif shape == "CAST":
        lines.append("  (void)input_type;")
        lines.append("  return loom_builder_build_unary_op(")
        lines.append(f"      builder, {enum_name}, {instance_flags}, input, result_type,")
        lines.append("      location, out_op);")
    elif shape == "COMPARISON":
        lines.append("  (void)operand_type;")
        lines.append("  return loom_builder_build_comparison_op(")
        lines.append(f"      builder, {enum_name}, {instance_flags}, predicate, lhs, rhs,")
        lines.append("      result_type, location, out_op);")
    else:
        raise ValueError(f"unknown compact builder pattern '{pattern}'")

    lines.append("}")
    return lines


def _fixed_shape_builder_parts(
    op: Op,
    params: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str, str] | None:
    """Returns operands, flags, and result type for a shared fixed-shape builder."""
    layout = compute_layout(op)
    if (
        layout.segmented_operands
        or layout.variadic_operand is not None
        or layout.fixed_operand_count > 2
        or layout.variadic_result is not None
        or layout.fixed_result_count != 1
        or op.successors
        or op.regions
        or c_queries.non_flags_attrs(op)
        or c_builder_model.static_tied_results(op)
        or c_builder_model.build_flag_params(params)
    ):
        return None

    allowed_param_kinds = {
        "instance_flags",
        "operand",
        "result_type",
        "result_types",
    }
    if any(param["kind"] not in allowed_param_kinds for param in params):
        return None

    operand_params = sorted(
        (param for param in params if param["kind"] == "operand"),
        key=lambda param: int(param["index"]),
    )
    if len(operand_params) != layout.fixed_operand_count or any(param.get("optional") for param in operand_params):
        return None

    result_params = [param for param in params if param["kind"] in ("result_type", "result_types")]
    if len(result_params) > 1:
        return None
    if result_params:
        result_param = result_params[0]
        result_type = _c_parameter_name(result_param["name"]) if result_param["kind"] == "result_type" else "result_type"
    else:
        fixed_constraints = fixed_result_type_constraints(op)
        if fixed_constraints is None or len(fixed_constraints) != 1:
            return None
        result_type = _fixed_result_type_c_expr(fixed_constraints[0])
        if result_type is None:
            return None

    instance_flag_params = [param for param in params if param["kind"] == "instance_flags"]
    if len(instance_flag_params) > 1:
        return None
    instance_flags = _c_parameter_name(instance_flag_params[0]["name"]) if instance_flag_params else "0"
    return operand_params, instance_flags, result_type


def _generate_fixed_shape_builder_implementation(
    op: Op,
    prefix: str,
    enum_name: str,
    shared_enums: SharedEnumMap,
) -> list[str] | None:
    """Generates a typed wrapper when an op has a shared fixed shape."""
    params = c_builder_model.extract_c_params(op, shared_enums)
    parts = _fixed_shape_builder_parts(op, params)
    if parts is None:
        return None
    operand_params, instance_flags, result_type = parts
    layout = compute_layout(op)
    lines = _format_builder_definition(
        prefix,
        c_builder_model.build_c_param_list(op, params, layout, prefix),
    )
    operands = [_c_parameter_name(param["name"]) for param in operand_params]

    if not operands:
        lines.append("  return loom_builder_build_nullary_op(")
        lines.append(f"      builder, {enum_name}, {instance_flags}, {result_type}, location, out_op);")
    elif len(operands) == 1:
        lines.append("  return loom_builder_build_unary_op(")
        lines.append(f"      builder, {enum_name}, {instance_flags}, {operands[0]}, {result_type},")
        lines.append("      location, out_op);")
    else:
        lines.append("  return loom_builder_build_binary_op(")
        lines.append(f"      builder, {enum_name}, {instance_flags}, {operands[0]}, {operands[1]},")
        lines.append(f"      {result_type}, location, out_op);")
    lines.append("}")
    return lines


def _generate_builder_implementation(
    op: Op,
    prefix: str,
    enum_name: str,
    shared_enums: SharedEnumMap,
) -> list[str]:
    """Generates the C builder function implementation for a complex op."""
    params = c_builder_model.extract_c_params(op, shared_enums)
    layout = compute_layout(op)
    result_count_source = c_builder_model.variadic_result_count_source(op)
    condition_result_fallback_source = _condition_loop_result_fallback_source(op)
    condition_result_fallback_name = _c_parameter_name(condition_result_fallback_source) if condition_result_fallback_source is not None else None
    params_by_field: dict[str, list[dict[str, Any]]] = {}
    for param in params:
        if "name" not in param:
            continue
        field = str(param.get("field", param["name"]))
        params_by_field.setdefault(field, []).append(param)
    params_by_name = {field: field_params[0] for field, field_params in params_by_field.items()}
    lines: list[str] = []

    # Compute counts for op_alloc.
    # Operands: fixed + variadic. For variadic, the count comes from a parameter.
    has_variadic_result = layout.variadic_result is not None

    # Figure out how to compute operand_count at runtime.
    fixed_operand_count = layout.fixed_operand_count
    variadic_operand_params: list[dict[str, Any]] = []
    for operand in op.operands:
        if operand.variadic:
            variadic_operand_params = params_by_field.get(operand.name, [])
            break

    def operand_count_name(param: dict[str, Any]) -> str:
        field_name = param["dynamic_field"] if param["kind"] == "index_list" else param["name"]
        return _c_parameter_name(str(field_name))

    c_params = c_builder_model.build_c_param_list(op, params, layout, prefix)

    lines.append(f"iree_status_t {prefix}_build(")
    for i, p in enumerate(c_params):
        comma = "," if i < len(c_params) - 1 else ") {"
        lines.append(f"    {p}{comma}")

    # Validate all host-size counts before narrowing to the op storage width.
    if layout.segmented_operands:
        for param in params:
            if param["kind"] in (
                "operand_variadic",
                "binding_list",
                "operand_dict",
                "index_list",
            ) or (param["kind"] == "func_args" and param.get("operand_field")):
                field_name = param["dynamic_field"] if param["kind"] == "index_list" else param["name"]
                count_name = _c_parameter_name(field_name)
                _emit_builder_count_check(
                    lines,
                    count=f"{count_name}_count",
                    max_value="UINT16_MAX",
                    label=f"{op.name} {field_name} operand segment",
                )
    elif len(variadic_operand_params) == 1:
        max_variadic_operand_count = "UINT16_MAX"
        if fixed_operand_count:
            max_variadic_operand_count = f"UINT16_MAX - {fixed_operand_count}"
        variadic_operand_param = variadic_operand_params[0]
        variadic_operand_name = operand_count_name(variadic_operand_param)
        _emit_builder_count_check(
            lines,
            count=f"{variadic_operand_name}_count",
            max_value=max_variadic_operand_count,
            label=f"{op.name} operand",
        )
    elif variadic_operand_params:
        lines.append("  uint32_t variadic_operand_count_32 = 0;")
        for param in variadic_operand_params:
            name = operand_count_name(param)
            _emit_builder_count_check(
                lines,
                count=f"{name}_count",
                max_value="UINT16_MAX",
                label=f"{op.name} {name} operand group",
            )
            lines.append(f"  variadic_operand_count_32 += (uint32_t){name}_count;")
        max_variadic_operand_count = "UINT16_MAX"
        if fixed_operand_count:
            max_variadic_operand_count = f"UINT16_MAX - {fixed_operand_count}"
        _emit_builder_count_check(
            lines,
            count="variadic_operand_count_32",
            max_value=max_variadic_operand_count,
            label=f"{op.name} operand",
        )
    if has_variadic_result and result_count_source is None:
        _emit_builder_count_check(
            lines,
            count="result_count",
            max_value="UINT16_MAX",
            label=f"{op.name} result",
        )
        has_result_backed_region = any(
            param["kind"] == "auto_region" and not param.get("binding") and param.get("arg_source") and layout.fields[param["arg_source"]].kind == FieldKind.RESULT for param in params
        )
        if has_result_backed_region:
            lines.append("  if (result_count > 0 && !result_types) {")
            if condition_result_fallback_name is not None:
                lines.append(f"    if (result_count != {condition_result_fallback_name}_count) {{")
                lines.append("      return iree_make_status(")
                lines.append("          IREE_STATUS_INVALID_ARGUMENT,")
                lines.append(f'          "{op.name} requires explicit result types when initial and result counts differ");')
                lines.append("    }")
            else:
                lines.append("    return iree_make_status(")
                lines.append("        IREE_STATUS_INVALID_ARGUMENT,")
                lines.append(f'        "{op.name} result type storage is NULL for non-zero result count");')
            lines.append("  }")
    for param in params:
        if param["kind"] == "auto_region_table":
            _emit_builder_count_check(
                lines,
                count=f"{_c_parameter_name(param['keys_field'])}_count",
                max_value=f"UINT8_MAX - {layout.fixed_region_count}",
                label=f"{op.name} region",
            )
    if any(param["kind"] == "tied_results" for param in params):
        _emit_builder_count_check(
            lines,
            count="tied_result_count",
            max_value="UINT16_MAX",
            label=f"{op.name} tied result",
        )
    for param in params:
        if param["kind"] == "index_list":
            _emit_builder_count_check(
                lines,
                count=f"{_c_parameter_name(param['static_field'])}_count",
                max_value="UINT16_MAX",
                label=f"{op.name} static index",
            )
        elif param["kind"] == "predicate_list":
            _emit_builder_count_check(
                lines,
                count=f"{_c_parameter_name(param['name'])}_count",
                max_value="UINT16_MAX",
                label=f"{op.name} predicate",
            )
        elif param["kind"] == "block_args":
            _emit_builder_count_check(
                lines,
                count=f"{_c_parameter_name(param['name'])}_count",
                max_value="UINT16_MAX",
                label=f"{op.name} block argument",
            )
        elif param["kind"] == "attr" and param["attr_type"] in (
            "f64_array",
            "i64_array",
        ):
            element_type = param["attr_type"].removesuffix("_array")
            _emit_builder_count_check(
                lines,
                count=f"{_c_parameter_name(param['name'])}_count",
                max_value="UINT16_MAX",
                label=f"{op.name} {element_type} array attribute",
            )

    block_arg_params_by_region: dict[str, list[dict[str, Any]]] = {}
    for param in params:
        if param["kind"] == "block_args":
            block_arg_params_by_region.setdefault(str(param["region"]), []).append(param)
    for region, block_arg_params in block_arg_params_by_region.items():
        if len(block_arg_params) < 2:
            continue
        total_count = " + ".join(f"{_c_parameter_name(param['name'])}_count" for param in block_arg_params)
        _emit_builder_count_check(
            lines,
            count=total_count,
            max_value="UINT16_MAX",
            label=f"{op.name} {region} block arguments",
        )

    symbol_sets = [param for param in params if param["kind"] == "attr" and param["attr_type"] == "symbol_set"]
    for param in symbol_sets:
        field_name = param["name"]
        name = _c_parameter_name(field_name)
        storage = f"_{field_name}_set"
        lines.append(f"  loom_attribute_t {storage} = loom_attr_absent();")
        optional_flag = c_builder_model.build_flag_bit_name(prefix, param) if c_builder_model.optional_param_uses_build_flag(param) else ""
        if optional_flag:
            lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
            _emit_builder_symbol_set(
                lines,
                source=name,
                storage=storage,
                op_name=op.name,
                field_name=field_name,
                indent="    ",
            )
            lines.append("  }")
        else:
            _emit_builder_symbol_set(
                lines,
                source=name,
                storage=storage,
                op_name=op.name,
                field_name=field_name,
                indent="  ",
            )

    optional_operand_params = [param for param in params if param["kind"] == "operand" and param.get("optional")]
    if layout.segmented_operands:
        lines.append(f"  uint16_t operand_segment_counts[{len(op.operands)}] = {{0}};")
        lines.append("  uint32_t operand_count_32 = 0;")
        for operand in op.operands:
            desc = layout.fields[operand.name]
            operand_params = params_by_field.get(operand.name, [])
            operand_param = operand_params[0] if operand_params else None
            if operand.variadic:
                if operand_param is None:
                    raise ValueError(f"Op '{op.name}': variadic operand '{operand.name}' has no builder parameter")
                count_names = [operand_count_name(param) for param in operand_params]
                if len(count_names) == 1:
                    count_name = count_names[0]
                    lines.append(f"  operand_segment_counts[{desc.index}] = (uint16_t){count_name}_count;")
                    lines.append(f"  operand_count_32 += (uint32_t){count_name}_count;")
                else:
                    count_expr = " + ".join(f"(uint32_t){name}_count" for name in count_names)
                    count_variable = f"{_c_parameter_name(operand.name)}_count_32"
                    lines.append(f"  uint32_t {count_variable} = {count_expr};")
                    lines.append("  IREE_RETURN_IF_ERROR(loom_builder_check_count_range(")
                    lines.append(f'      {count_variable}, UINT16_MAX, IREE_SV("{op.name} {operand.name} operand segment")));')
                    lines.append(f"  operand_segment_counts[{desc.index}] = (uint16_t){count_variable};")
                    lines.append(f"  operand_count_32 += {count_variable};")
            elif operand.optional:
                if operand_param is None:
                    raise ValueError(f"Op '{op.name}': optional operand '{operand.name}' has no builder parameter")
                optional_flag = c_builder_model.build_flag_bit_name(prefix, operand_param)
                lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                lines.append(f"    operand_segment_counts[{desc.index}] = 1;")
                lines.append("    operand_count_32 += 1;")
                lines.append("  }")
            else:
                lines.append(f"  operand_segment_counts[{desc.index}] = 1;")
                lines.append("  operand_count_32 += 1;")
        lines.append("  IREE_RETURN_IF_ERROR(loom_builder_check_count_range(")
        lines.append(f'      operand_count_32, UINT16_MAX, IREE_SV("{op.name} operand")));')
        lines.append("  uint16_t operand_count = (uint16_t)operand_count_32;")
        operand_count_expr = "operand_count"
    elif optional_operand_params:
        optional_operand_params.sort(key=lambda param: param["index"])
        lines.append(f"  uint16_t operand_count = {fixed_operand_count};")
        previous_optional_flag = ""
        for param in optional_operand_params:
            optional_flag = c_builder_model.build_flag_bit_name(prefix, param)
            if previous_optional_flag:
                lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag}) &&")
                lines.append(f"      !iree_any_bit_set(build_flags, {previous_optional_flag})) {{")
                lines.append("    return iree_make_status(")
                lines.append("        IREE_STATUS_INVALID_ARGUMENT,")
                lines.append(f'        "{op.name} optional operand {param["name"]} requires preceding optional operand");')
                lines.append("  }")
            lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
            lines.append(f"    operand_count = {param['index'] + 1};")
            lines.append("  }")
            previous_optional_flag = optional_flag
        operand_count_expr = "operand_count"
    elif len(variadic_operand_params) == 1:
        variadic_operand_name = operand_count_name(variadic_operand_params[0])
        operand_count_expr = f"{fixed_operand_count} + (uint16_t){variadic_operand_name}_count"
    elif variadic_operand_params:
        operand_count_expr = f"{fixed_operand_count} + (uint16_t)variadic_operand_count_32"
    else:
        operand_count_expr = str(fixed_operand_count)

    # Compute result count expression.
    if result_count_source is not None:
        result_count_expr = f"(uint16_t){_c_parameter_name(result_count_source)}_count"
    elif has_variadic_result:
        result_count_expr = "(uint16_t)result_count"
    else:
        result_count_expr = str(layout.fixed_result_count)

    successor_count_expr = str(len(op.successors))

    region_count_expr = str(len(op.regions))
    for param in params:
        if param["kind"] == "auto_region_table":
            region_count_expr = f"{layout.fixed_region_count} + (uint8_t){_c_parameter_name(param['keys_field'])}_count"
            break
    optional_auto_regions = [param for param in params if param["kind"] == "auto_region" and param.get("optional")]
    if optional_auto_regions:
        optional_auto_regions.sort(key=lambda param: param["region_index"])
        lines.append(f"  uint8_t region_count = {layout.required_region_count};")
        previous_optional_flag = ""
        for param in optional_auto_regions:
            optional_flag = c_builder_model.build_flag_bit_name(prefix, param)
            if previous_optional_flag:
                lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag}) &&")
                lines.append(f"      !iree_any_bit_set(build_flags, {previous_optional_flag})) {{")
                lines.append("    return iree_make_status(")
                lines.append("        IREE_STATUS_INVALID_ARGUMENT,")
                lines.append(f'        "{op.name} optional region {param["name"]} requires preceding optional region");')
                lines.append("  }")
            lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
            lines.append(f"    region_count = {param['region_index'] + 1};")
            lines.append("  }")
            previous_optional_flag = optional_flag
        region_count_expr = "region_count"
    attr_count = len(c_queries.non_flags_attrs(op))

    # Compute tied result count expression.
    static_ties = c_builder_model.static_tied_results(op)
    has_tied_param = any(p["kind"] == "tied_results" for p in params)
    if static_ties:
        tied_count_expr = str(len(static_ties))
    elif has_tied_param:
        tied_count_expr = "(uint16_t)tied_result_count"
    else:
        tied_count_expr = "0"

    if layout.segmented_operands:
        allocate_fn = "loom_builder_allocate_segmented_op_with_successors" if op.successors else "loom_builder_allocate_segmented_op"
    else:
        allocate_fn = "loom_builder_allocate_op_with_successors" if op.successors else "loom_builder_allocate_op"
    lines.append(f"  IREE_RETURN_IF_ERROR({allocate_fn}(")
    lines.append(f"      builder, {enum_name}, {operand_count_expr},")
    if layout.segmented_operands:
        lines.append("      operand_segment_counts, IREE_ARRAYSIZE(operand_segment_counts),")
    if op.successors:
        lines.append(f"      {result_count_expr}, {successor_count_expr}, {region_count_expr}, {tied_count_expr},")
    else:
        lines.append(f"      {result_count_expr}, {region_count_expr}, {tied_count_expr},")
    lines.append(f"      {attr_count}, location, out_op));")
    lines.extend(f"  (*out_op)->instance_flags = {_c_parameter_name(param['name'])};" for param in params if param["kind"] == "instance_flags")

    if layout.segmented_operands:
        lines.append("  uint16_t operand_offset = 0;")
        for operand in op.operands:
            operand_params = params_by_field.get(operand.name, [])
            operand_param = operand_params[0] if operand_params else None
            if operand.variadic:
                if operand_param is None:
                    raise ValueError(f"Op '{op.name}': variadic operand '{operand.name}' has no builder parameter")
                for operand_param in operand_params:
                    if operand_param["kind"] in ("operand_variadic", "binding_list"):
                        name = _c_parameter_name(operand_param["name"])
                        lines.append(f"  if ({name}_count > 0) {{")
                        lines.append("    memcpy(loom_op_operands(*out_op) + operand_offset,")
                        lines.append(f"           {name}, {name}_count * sizeof(loom_value_id_t));")
                        lines.append("  }")
                        lines.append(f"  operand_offset += (uint16_t){name}_count;")
                    elif operand_param["kind"] == "operand_dict":
                        name = _c_parameter_name(operand_param["name"])
                        attr_index = operand_param["names_attr_index"]
                        lines.append("  IREE_RETURN_IF_ERROR(loom_builder_set_operand_dict(")
                        lines.append(f"      builder, loom_make_named_value_slice({name}, {name}_count),")
                        lines.append("      loom_op_operands(*out_op) + operand_offset,")
                        lines.append(f"      &loom_op_attrs(*out_op)[{attr_index}]));")
                        lines.append(f"  operand_offset += (uint16_t){name}_count;")
                    elif operand_param["kind"] == "index_list":
                        dyn = _c_parameter_name(operand_param["dynamic_field"])
                        lines.append(f"  if ({dyn}_count > 0) {{")
                        lines.append("    memcpy(loom_op_operands(*out_op) + operand_offset,")
                        lines.append(f"           {dyn}, {dyn}_count * sizeof(loom_value_id_t));")
                        lines.append("  }")
                        lines.append(f"  operand_offset += (uint16_t){dyn}_count;")
                    elif operand_param["kind"] == "func_args" and operand_param.get("operand_field"):
                        name = _c_parameter_name(operand_param["name"])
                        lines.append(f"  for (iree_host_size_t _i = 0; _i < {name}_count; ++_i) {{")
                        lines.append("    loom_value_id_t _arg_id = LOOM_VALUE_ID_INVALID;")
                        lines.append("    IREE_RETURN_IF_ERROR(")
                        lines.append(f"        loom_builder_define_value(builder, {name}[_i], &_arg_id));")
                        lines.append("    loom_op_operands(*out_op)[operand_offset + _i] = _arg_id;")
                        lines.append("  }")
                        lines.append(f"  operand_offset += (uint16_t){name}_count;")
            elif operand.optional:
                if operand_param is None:
                    raise ValueError(f"Op '{op.name}': optional operand '{operand.name}' has no builder parameter")
                optional_flag = c_builder_model.build_flag_bit_name(prefix, operand_param)
                lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                lines.append(f"    loom_op_operands(*out_op)[operand_offset++] = {_c_parameter_name(operand.name)};")
                lines.append("  }")
            else:
                lines.append(f"  loom_op_operands(*out_op)[operand_offset++] = {_c_parameter_name(operand.name)};")
    else:
        # Fill in fixed operands.
        for param in params:
            if param["kind"] != "operand":
                continue
            if param.get("optional"):
                optional_flag = c_builder_model.build_flag_bit_name(prefix, param)
                lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                lines.append(f"    loom_op_operands(*out_op)[{param['index']}] = {_c_parameter_name(param['name'])};")
                lines.append("  }")
            else:
                lines.append(f"  loom_op_operands(*out_op)[{param['index']}] = {_c_parameter_name(param['name'])};")

        # Fill in variadic operands (memcpy from the array parameter).
        if len(variadic_operand_params) > 1:
            lines.append(f"  uint16_t variadic_operand_offset = {fixed_operand_count};")
        for param in params:
            if param["kind"] in ("operand_variadic", "binding_list"):
                name = _c_parameter_name(param["name"])
                lines.append(f"  if ({name}_count > 0) {{")
                lines.append(f"    memcpy(loom_op_operands(*out_op) + {fixed_operand_count},")
                lines.append(f"           {name}, {name}_count * sizeof(loom_value_id_t));")
                lines.append("  }")
            elif param["kind"] == "operand_dict":
                name = _c_parameter_name(param["name"])
                operand_index = param["operand_index"]
                attr_index = param["names_attr_index"]
                lines.append("  IREE_RETURN_IF_ERROR(loom_builder_set_operand_dict(")
                lines.append(f"      builder, loom_make_named_value_slice({name}, {name}_count),")
                lines.append(f"      loom_op_operands(*out_op) + {operand_index},")
                lines.append(f"      &loom_op_attrs(*out_op)[{attr_index}]));")
            elif param["kind"] == "index_list":
                dyn = _c_parameter_name(param["dynamic_field"])
                lines.append(f"  if ({dyn}_count > 0) {{")
                lines.append(f"    memcpy(loom_op_operands(*out_op) + {fixed_operand_count},")
                lines.append(f"           {dyn}, {dyn}_count * sizeof(loom_value_id_t));")
                lines.append("  }")
            elif param["kind"] == "func_args" and param.get("operand_field"):
                name = _c_parameter_name(param["name"])
                lines.append(f"  for (iree_host_size_t _i = 0; _i < {name}_count; ++_i) {{")
                lines.append("    loom_value_id_t _arg_id = LOOM_VALUE_ID_INVALID;")
                lines.append("    IREE_RETURN_IF_ERROR(")
                lines.append(f"        loom_builder_define_value(builder, {name}[_i], &_arg_id));")
                operand_offset = "variadic_operand_offset" if len(variadic_operand_params) > 1 else str(fixed_operand_count)
                lines.append(f"    loom_op_operands(*out_op)[{operand_offset} + _i] = _arg_id;")
                lines.append("  }")
                if len(variadic_operand_params) > 1:
                    lines.append(f"  variadic_operand_offset += (uint16_t){name}_count;")

    # Fill in fixed successors.
    lines.extend(f"  loom_op_successors(*out_op)[{param['index']}] = {_c_parameter_name(param['name'])};" for param in params if param["kind"] == "successor")

    def implicit_block_arg_type_expr(arg_type_kw: str) -> str:
        scalar_type = c_builder_model.IMPLICIT_ARG_TYPE_MAP.get(arg_type_kw)
        if scalar_type is not None:
            return f"loom_type_scalar({scalar_type})"
        if arg_type_kw.startswith("type_of:"):
            source_field = arg_type_kw.removeprefix("type_of:")
            source_desc = layout.fields.get(source_field)
            if source_desc is None or source_desc.kind != FieldKind.OPERAND:
                raise ValueError(f"Op '{op.name}': implicit arg type source '{source_field}' must be an operand field")
            if source_desc.variadic or source_desc.optional:
                raise ValueError(f"Op '{op.name}': implicit arg type source '{source_field}' must be a required fixed operand")
            source_param = params_by_name.get(source_field)
            if source_param is None or source_param.get("kind") != "operand":
                raise ValueError(f"Op '{op.name}': implicit arg type source '{source_field}' must be a fixed operand")
            return f"loom_module_value_type(builder->module, {_c_parameter_name(source_field)})"
        raise ValueError(f"Unknown implicit arg type: {arg_type_kw}")

    def emit_define_implicit_block_arg(indent: str, arg_type_kw: str) -> None:
        scalar_type = c_builder_model.IMPLICIT_ARG_TYPE_MAP.get(arg_type_kw)
        lines.append(f"{indent}{{")
        lines.append(f"{indent}  loom_value_id_t _arg_id = LOOM_VALUE_ID_INVALID;")
        lines.append(f"{indent}  IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(")
        lines.append(f"{indent}      builder, _block,")
        if scalar_type is not None:
            lines.append(f"{indent}      loom_type_scalar({scalar_type}), &_arg_id));")
        else:
            lines.append(f"{indent}      {implicit_block_arg_type_expr(arg_type_kw)}, &_arg_id));")
        lines.append(f"{indent}}}")

    def emit_auto_region(slot_expr: str, name: str, implicit_args: tuple[tuple[str, str], ...]) -> None:
        has_block_args = bool(implicit_args)
        lines.append(f"  // Auto-create {name} region with entry block.")
        lines.append("  {")
        if has_block_args:
            lines.append("    loom_block_t* _block = NULL;")
        lines.append("    IREE_RETURN_IF_ERROR(loom_builder_create_region(")
        lines.append(f"        builder, *out_op, {slot_expr}, {'&_block' if has_block_args else 'NULL'}));")
        for _arg_name, arg_type_kw in implicit_args:
            emit_define_implicit_block_arg("    ", arg_type_kw)
        lines.append("  }")

    # Auto-create regions with typed entry block args.
    for param in params:
        if param["kind"] != "auto_region":
            continue
        idx = param["region_index"]
        name = param["name"]
        optional_region = bool(param.get("optional"))
        region_indent = "    " if optional_region else "  "
        inner_indent = region_indent + "  "
        if optional_region:
            optional_flag = c_builder_model.build_flag_bit_name(prefix, param)
            lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
        has_block_args = bool(param.get("implicit_args")) or bool(param.get("binding")) or bool(param.get("arg_source")) or bool(param.get("block_args")) or bool(param.get("func_args"))
        lines.append(f"{region_indent}// Auto-create {name} region with entry block.")
        lines.append(f"{region_indent}{{")
        if has_block_args:
            lines.append(f"{inner_indent}loom_block_t* _block = NULL;")
        lines.append(f"{inner_indent}IREE_RETURN_IF_ERROR(loom_builder_create_region(")
        lines.append(f"{inner_indent}    builder, *out_op, {idx}, {'&_block' if has_block_args else 'NULL'}));")

        # Implicit args (e.g., loop IV).
        for _arg_name, arg_type_kw in param.get("implicit_args", ()):
            emit_define_implicit_block_arg(inner_indent, arg_type_kw)

        # Binding list args (capture or element).
        binding = param.get("binding")
        block_args = param.get("block_args")
        if block_args:
            # Explicit BlockArgs are caller-typed region signatures. Consume
            # their reserved identities so dependent types can refer to peer
            # arguments before the operation is built.
            for block_args_param in block_args:
                block_args_name = _c_parameter_name(block_args_param["name"])
                lines.append(f"{inner_indent}for (iree_host_size_t _i = 0; _i < {block_args_name}_count; ++_i) {{")
                lines.append(f"{inner_indent}  loom_value_id_t _arg_id = LOOM_VALUE_ID_INVALID;")
                lines.append(f"{inner_indent}  IREE_RETURN_IF_ERROR(loom_builder_define_value(")
                lines.append(f"{inner_indent}      builder, {block_args_name}[_i], &_arg_id));")
                lines.append(f"{inner_indent}  IREE_RETURN_IF_ERROR(loom_block_add_arg(")
                lines.append(f"{inner_indent}      builder->module, _block, _arg_id));")
                lines.append(f"{inner_indent}}}")
        elif binding:
            binding_name = _c_parameter_name(binding["name"])
            binding_kind = binding["binding_kind"]
            binding_type_source = binding["type_source"]
            if binding_kind == "capture":
                lines.append(f"{inner_indent}for (iree_host_size_t _i = 0; _i < {binding_name}_count; ++_i) {{")
                lines.append(f"{inner_indent}  loom_type_t _arg_type =")
                if binding_type_source == BINDING_TYPE_BLOCK_ARG:
                    lines.append(f"{inner_indent}      {binding_name}_types ? {binding_name}_types[_i] :")
                    lines.append(f"{inner_indent}      loom_module_value_type(builder->module, {binding_name}[_i]);")
                else:
                    lines.append(f"{inner_indent}      loom_module_value_type(builder->module, {binding_name}[_i]);")
                lines.append(f"{inner_indent}  loom_value_id_t _arg_id = LOOM_VALUE_ID_INVALID;")
                if binding_type_source == BINDING_TYPE_BLOCK_ARG:
                    lines.append(f"{inner_indent}  IREE_RETURN_IF_ERROR(")
                    lines.append(f"{inner_indent}      loom_builder_define_value(builder, _arg_type, &_arg_id));")
                    lines.append(f"{inner_indent}  IREE_RETURN_IF_ERROR(")
                    lines.append(f"{inner_indent}      loom_block_add_arg(builder->module, _block, _arg_id));")
                else:
                    lines.append(f"{inner_indent}  IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(")
                    lines.append(f"{inner_indent}      builder, _block, _arg_type, &_arg_id));")
                lines.append(f"{inner_indent}}}")
            elif binding_kind == "element":
                lines.append(f"{inner_indent}for (iree_host_size_t _i = 0; _i < {binding_name}_count; ++_i) {{")
                lines.append(f"{inner_indent}  loom_type_t _operand_type =")
                lines.append(f"{inner_indent}      loom_module_value_type(builder->module, {binding_name}[_i]);")
                lines.append(f"{inner_indent}  loom_type_t _arg_type =")
                lines.append(f"{inner_indent}      loom_type_scalar(loom_type_element_type(_operand_type));")
                lines.append(f"{inner_indent}  loom_value_id_t _arg_id = LOOM_VALUE_ID_INVALID;")
                lines.append(f"{inner_indent}  IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(")
                lines.append(f"{inner_indent}      builder, _block, _arg_type, &_arg_id));")
                lines.append(f"{inner_indent}}}")

        # Region args sourced from an existing value field. This is used for
        # regions whose entry args are semantically linked to a terminator or
        # loop edge, while the builder can still seed them from the op's input
        # values before the body is populated.
        arg_source = param.get("arg_source")
        if arg_source and not binding:
            arg_source_name = _c_parameter_name(arg_source)
            arg_source_desc = layout.fields[arg_source]
            if arg_source_desc.kind == FieldKind.RESULT:
                if not arg_source_desc.variadic:
                    raise ValueError(f"Op '{op.name}': result-backed region arguments require a variadic result field")
                arg_count = "result_count"
                if condition_result_fallback_name is not None:
                    arg_type = f"result_types ? result_types[_i] : loom_module_value_type(builder->module, {condition_result_fallback_name}[_i])"
                else:
                    arg_type = "result_types[_i]"
            else:
                arg_count = f"{arg_source_name}_count"
                arg_type = f"loom_module_value_type(builder->module, {arg_source_name}[_i])"
            lines.append(f"{inner_indent}for (iree_host_size_t _i = 0; _i < {arg_count}; ++_i) {{")
            lines.append(f"{inner_indent}  loom_type_t _arg_type =")
            lines.append(f"{inner_indent}      {arg_type};")
            lines.append(f"{inner_indent}  loom_value_id_t _arg_id = LOOM_VALUE_ID_INVALID;")
            lines.append(f"{inner_indent}  IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(")
            lines.append(f"{inner_indent}      builder, _block, _arg_type, &_arg_id));")
            lines.append(f"{inner_indent}}}")

        # FuncArgs: concatenate authored signature groups in body argument
        # order. Unlike captured region inputs, these definitions are part of
        # the signature and consume its reserved identities before results.
        if param.get("func_args") and not binding:
            for func_args_param in param["func_args"]:
                func_args_name = func_args_param["name"]
                lines.append(f"{inner_indent}for (iree_host_size_t _i = 0; _i < {func_args_name}_count; ++_i) {{")
                lines.append(f"{inner_indent}  loom_value_id_t _arg_id = LOOM_VALUE_ID_INVALID;")
                lines.append(f"{inner_indent}  IREE_RETURN_IF_ERROR(loom_builder_define_value(")
                lines.append(f"{inner_indent}      builder, {func_args_name}[_i], &_arg_id));")
                lines.append(f"{inner_indent}  IREE_RETURN_IF_ERROR(loom_block_add_arg(")
                lines.append(f"{inner_indent}      builder->module, _block, _arg_id));")
                lines.append(f"{inner_indent}}}")

        lines.append(f"{region_indent}}}")
        if optional_region:
            lines.append("  }")

    for param in params:
        if param["kind"] != "auto_region_table":
            continue
        emit_auto_region(
            str(param["default_region_index"]),
            param["default_region_name"],
            param["default_implicit_args"],
        )
        lines.append(f"  for (iree_host_size_t _case = 0; _case < {_c_parameter_name(param['keys_field'])}_count; ++_case) {{")
        if param["case_implicit_args"]:
            lines.append("    loom_block_t* _block = NULL;")
        lines.append("    IREE_RETURN_IF_ERROR(loom_builder_create_region(")
        lines.append(f"        builder, *out_op, {param['case_region_index']} + _case,")
        lines.append(f"        {'&_block' if param['case_implicit_args'] else 'NULL'}));")
        if param["case_implicit_args"]:
            for _arg_name, arg_type_kw in param["case_implicit_args"]:
                emit_define_implicit_block_arg("    ", arg_type_kw)
        lines.append("  }")

    # Fill in attributes.
    for param in params:
        if param["kind"] == "predicate_list":
            idx = param["attr_index"]
            field_name = param["name"]
            name = _c_parameter_name(field_name)
            storage = f"_{field_name}_storage"
            optional_flag = c_builder_model.build_flag_bit_name(prefix, param) if c_builder_model.optional_param_uses_build_flag(param) else ""
            if optional_flag:
                lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                _emit_builder_predicate_list_storage(
                    lines,
                    source=name,
                    count=f"{name}_count",
                    storage=storage,
                    op_name=op.name,
                    field_name=field_name,
                    indent="    ",
                )
                lines.append(f"    loom_op_attrs(*out_op)[{idx}] = loom_attr_predicate_list({storage}, (uint16_t){name}_count);")
                lines.append("  }")
            else:
                _emit_builder_predicate_list_storage(
                    lines,
                    source=name,
                    count=f"{name}_count",
                    storage=storage,
                    op_name=op.name,
                    field_name=field_name,
                )
                lines.append(f"  loom_op_attrs(*out_op)[{idx}] = loom_attr_predicate_list({storage}, (uint16_t){name}_count);")
        elif param["kind"] == "index_list":
            static_field = param["static_field"]
            static_name = _c_parameter_name(static_field)
            idx = param["static_attr_index"]
            storage = f"_{static_field}_storage"
            _emit_builder_i64_array_storage(
                lines,
                source=static_name,
                count=f"{static_name}_count",
                storage=storage,
                op_name=op.name,
                field_name=static_field,
            )
            lines.append(f"  loom_op_attrs(*out_op)[{idx}] = loom_attr_i64_array({storage}, (uint16_t){static_name}_count);")
        elif param["kind"] == "symbol":
            idx = param["attr_index"]
            name = _c_parameter_name(param["name"])
            optional_flag = c_builder_model.build_flag_bit_name(prefix, param) if c_builder_model.optional_param_uses_build_flag(param) else ""
            if optional_flag:
                lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                lines.append(f"    loom_op_attrs(*out_op)[{idx}] = loom_attr_symbol({name});")
                lines.append("  }")
            else:
                lines.append(f"  loom_op_attrs(*out_op)[{idx}] = loom_attr_symbol({name});")
        elif param["kind"] == "attr":
            idx = param["attr_index"]
            attr_type = param["attr_type"]
            field_name = param["name"]
            name = _c_parameter_name(field_name)
            constructor_map = {
                "i64": f"loom_attr_i64({name})",
                "f64": f"loom_attr_f64({name})",
                "string": f"loom_attr_string({name})",
                "string_array": f"loom_attr_string_array(_{field_name}_storage, (uint16_t){name}.count)",
                "bool": f"loom_attr_bool({name})",
                "enum": f"loom_attr_enum({name})",
                "enum_array": f"loom_attr_enum_array(_{field_name}_storage, (uint16_t){name}.count)",
                "signed_enum_set": f"loom_attr_signed_enum_set(_{field_name}_storage, _{field_name}_word_count)",
                "symbol": f"loom_attr_symbol({name})",
                "symbol_array": f"loom_attr_symbol_array(_{field_name}_storage, (uint16_t){name}.count)",
                "symbol_set": f"_{field_name}_set",
                "type": f"loom_attr_type({name})",
                "encoding": f"loom_attr_encoding({name})",
                "bytes": f"loom_attr_bytes(_{field_name}_storage, (uint32_t){name}.data_length)",
                "parameterized": name,
                "parameterized_array": name,
                "any": name,
            }
            constructor = constructor_map.get(attr_type, name)
            optional_flag = c_builder_model.build_flag_bit_name(prefix, param) if c_builder_model.optional_param_uses_build_flag(param) else ""
            if attr_type == "f64_array":
                storage = f"_{field_name}_storage"
                if optional_flag:
                    lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                    _emit_builder_f64_array_storage(
                        lines,
                        source=name,
                        count=f"{name}_count",
                        storage=storage,
                        indent="    ",
                    )
                    lines.append(f"    loom_op_attrs(*out_op)[{idx}] = loom_attr_f64_array({storage}, (uint16_t){name}_count);")
                    lines.append("  }")
                else:
                    _emit_builder_f64_array_storage(
                        lines,
                        source=name,
                        count=f"{name}_count",
                        storage=storage,
                    )
                    lines.append(f"  loom_op_attrs(*out_op)[{idx}] = loom_attr_f64_array({storage}, (uint16_t){name}_count);")
            elif attr_type == "i64_array":
                storage = f"_{field_name}_storage"
                if optional_flag:
                    lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                    _emit_builder_i64_array_storage(
                        lines,
                        source=name,
                        count=f"{name}_count",
                        storage=storage,
                        op_name=op.name,
                        field_name=field_name,
                        indent="    ",
                    )
                    lines.append(f"    loom_op_attrs(*out_op)[{idx}] = loom_attr_i64_array({storage}, (uint16_t){name}_count);")
                    lines.append("  }")
                else:
                    _emit_builder_i64_array_storage(
                        lines,
                        source=name,
                        count=f"{name}_count",
                        storage=storage,
                        op_name=op.name,
                        field_name=field_name,
                    )
                    lines.append(f"  loom_op_attrs(*out_op)[{idx}] = loom_attr_i64_array({storage}, (uint16_t){name}_count);")
            elif attr_type == "string_array":
                storage = f"_{field_name}_storage"
                if optional_flag:
                    lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                    _emit_builder_string_array_storage(
                        lines,
                        source=name,
                        storage=storage,
                        op_name=op.name,
                        field_name=field_name,
                        indent="    ",
                    )
                    lines.append(f"    loom_op_attrs(*out_op)[{idx}] = {constructor};")
                    lines.append("  }")
                else:
                    _emit_builder_string_array_storage(
                        lines,
                        source=name,
                        storage=storage,
                        op_name=op.name,
                        field_name=field_name,
                    )
                    lines.append(f"  loom_op_attrs(*out_op)[{idx}] = {constructor};")
            elif attr_type == "enum_array":
                storage = f"_{field_name}_storage"
                if optional_flag:
                    lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                    _emit_builder_enum_array_storage(
                        lines,
                        source=name,
                        storage=storage,
                        op_name=op.name,
                        field_name=field_name,
                        indent="    ",
                    )
                    lines.append(f"    loom_op_attrs(*out_op)[{idx}] = {constructor};")
                    lines.append("  }")
                else:
                    _emit_builder_enum_array_storage(
                        lines,
                        source=name,
                        storage=storage,
                        op_name=op.name,
                        field_name=field_name,
                    )
                    lines.append(f"  loom_op_attrs(*out_op)[{idx}] = {constructor};")
            elif attr_type == "signed_enum_set":
                storage = f"_{field_name}_storage"
                word_count = f"_{field_name}_word_count"
                if optional_flag:
                    lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                    _emit_builder_signed_enum_set_storage(
                        lines,
                        source=name,
                        storage=storage,
                        word_count=word_count,
                        op_name=op.name,
                        field_name=field_name,
                        indent="    ",
                    )
                    lines.append(f"    loom_op_attrs(*out_op)[{idx}] = {constructor};")
                    lines.append("  }")
                else:
                    _emit_builder_signed_enum_set_storage(
                        lines,
                        source=name,
                        storage=storage,
                        word_count=word_count,
                        op_name=op.name,
                        field_name=field_name,
                    )
                    lines.append(f"  loom_op_attrs(*out_op)[{idx}] = {constructor};")
            elif attr_type == "symbol_set":
                if optional_flag:
                    lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                    lines.append(f"    loom_op_attrs(*out_op)[{idx}] = {constructor};")
                    lines.append("  }")
                else:
                    lines.append(f"  loom_op_attrs(*out_op)[{idx}] = {constructor};")
            elif attr_type == "symbol_array":
                storage = f"_{field_name}_storage"
                if optional_flag:
                    lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                    _emit_builder_symbol_array_storage(
                        lines,
                        source=name,
                        storage=storage,
                        op_name=op.name,
                        field_name=field_name,
                        indent="    ",
                    )
                    lines.append(f"    loom_op_attrs(*out_op)[{idx}] = {constructor};")
                    lines.append("  }")
                else:
                    _emit_builder_symbol_array_storage(
                        lines,
                        source=name,
                        storage=storage,
                        op_name=op.name,
                        field_name=field_name,
                    )
                    lines.append(f"  loom_op_attrs(*out_op)[{idx}] = {constructor};")
            elif attr_type == "dict":
                if optional_flag:
                    lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                    lines.append("    IREE_RETURN_IF_ERROR(")
                    lines.append("        loom_module_make_canonical_attr_dict(")
                    lines.append(f"            builder->module, {name},")
                    lines.append(f"            &loom_op_attrs(*out_op)[{idx}]));")
                    lines.append("  }")
                else:
                    lines.append("  IREE_RETURN_IF_ERROR(")
                    lines.append("      loom_module_make_canonical_attr_dict(")
                    lines.append(f"          builder->module, {name},")
                    lines.append(f"          &loom_op_attrs(*out_op)[{idx}]));")
            elif attr_type == "parameterized_array":
                if optional_flag:
                    lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                    lines.append("    IREE_RETURN_IF_ERROR(")
                    lines.append("        loom_module_make_parameterized_attr_array(")
                    lines.append(f"            builder->module, {name},")
                    lines.append(f"            &loom_op_attrs(*out_op)[{idx}]));")
                    lines.append("  }")
                else:
                    lines.append("  IREE_RETURN_IF_ERROR(")
                    lines.append("      loom_module_make_parameterized_attr_array(")
                    lines.append(f"          builder->module, {name},")
                    lines.append(f"          &loom_op_attrs(*out_op)[{idx}]));")
            elif attr_type == "bytes":
                storage = f"_{field_name}_storage"
                if optional_flag:
                    lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                    _emit_builder_bytes_storage(
                        lines,
                        source=name,
                        storage=storage,
                        op_name=op.name,
                        field_name=field_name,
                        indent="    ",
                    )
                    lines.append(f"    loom_op_attrs(*out_op)[{idx}] = {constructor};")
                    lines.append("  }")
                else:
                    _emit_builder_bytes_storage(
                        lines,
                        source=name,
                        storage=storage,
                        op_name=op.name,
                        field_name=field_name,
                    )
                    lines.append(f"  loom_op_attrs(*out_op)[{idx}] = {constructor};")
            elif optional_flag:
                lines.append(f"  if (iree_any_bit_set(build_flags, {optional_flag})) {{")
                lines.append(f"    loom_op_attrs(*out_op)[{idx}] = {constructor};")
                lines.append("  }")
            else:
                lines.append(f"  loom_op_attrs(*out_op)[{idx}] = {constructor};")
        elif param["kind"] == "stable_key_ref":
            idx = param["attr_index"]
            stable_id_idx = param["stable_id_attr_index"]
            name = _c_parameter_name(param["name"])
            lines.append(f"  loom_op_attrs(*out_op)[{idx}] = loom_attr_string({name});")
            lines.append(f"  loom_op_attrs(*out_op)[{stable_id_idx}] = loom_attr_i64((int64_t)")
            lines.append("      loom_stable_id_from_string(")
            lines.append(f"          loom_string_table_get(&builder->module->strings, {name})));")

    # FuncArgs boundary attributes are derived from each concatenated signature
    # field rather than exposed as redundant builder parameters.
    func_arg_count_terms_by_field: dict[str, list[str]] = {}
    for param in params:
        if param["kind"] != "func_args":
            continue
        field = str(param["field"])
        func_arg_count_terms = func_arg_count_terms_by_field.setdefault(field, [])
        func_arg_count_terms.append(f"{param['name']}_count")
        end_attr_index = param["end_attr_index"]
        if end_attr_index == 0xFF:
            continue
        cumulative_count = " + ".join(func_arg_count_terms)
        end_attr = op.attrs[end_attr_index]
        if end_attr.optional:
            lines.append(f"  if (({cumulative_count}) != 0) {{")
            lines.append(f"    loom_op_attrs(*out_op)[{end_attr_index}] = loom_attr_i64((int64_t)({cumulative_count}));")
            lines.append("  }")
        else:
            lines.append(f"  loom_op_attrs(*out_op)[{end_attr_index}] = loom_attr_i64((int64_t)({cumulative_count}));")

    # BlockArgs boundary attributes are derived from each concatenated region
    # entry group rather than exposed as redundant builder parameters.
    block_arg_count_terms_by_region: dict[str, list[str]] = {}
    for param in params:
        if param["kind"] != "block_args":
            continue
        region = str(param["region"])
        block_arg_count_terms = block_arg_count_terms_by_region.setdefault(region, [])
        block_arg_count_terms.append(f"{param['name']}_count")
        end_attr_index = param["end_attr_index"]
        if end_attr_index == 0xFF:
            continue
        cumulative_count = " + ".join(block_arg_count_terms)
        end_attr = op.attrs[end_attr_index]
        if end_attr.optional:
            lines.append(f"  if (({cumulative_count}) != 0) {{")
            lines.append(f"    loom_op_attrs(*out_op)[{end_attr_index}] = loom_attr_i64((int64_t)({cumulative_count}));")
            lines.append("  }")
        else:
            lines.append(f"  loom_op_attrs(*out_op)[{end_attr_index}] = loom_attr_i64((int64_t)({cumulative_count}));")

    # Define result values in the module's value table.
    for param in params:
        if param["kind"] == "result_type":
            lines.append("  IREE_RETURN_IF_ERROR(loom_builder_define_result(")
            lines.append(f"      builder, {_c_parameter_name(param['name'])}, &loom_op_results(*out_op)[{param['result_index']}]));")
        elif param["kind"] == "result_types" and result_count_source is None:
            if has_variadic_result:
                if condition_result_fallback_name is not None:
                    lines.append("  for (iree_host_size_t _i = 0; _i < result_count; ++_i) {")
                    lines.append("    loom_type_t _result_type = result_types ? result_types[_i] :")
                    lines.append("        loom_module_value_type(builder->module,")
                    lines.append(f"                               {condition_result_fallback_name}[_i]);")
                    lines.append("    IREE_RETURN_IF_ERROR(loom_builder_define_result(")
                    lines.append("        builder, _result_type, &loom_op_results(*out_op)[_i]));")
                    lines.append("  }")
                else:
                    lines.append("  IREE_RETURN_IF_ERROR(loom_builder_define_results(")
                    lines.append("      builder, result_types, result_count, loom_op_results(*out_op)));")
            elif layout.fixed_result_count == 1:
                lines.append("  IREE_RETURN_IF_ERROR(loom_builder_define_result(")
                lines.append("      builder, result_type, &loom_op_results(*out_op)[0]));")
            elif c_builder_model.fixed_result_types_fit_single_builder_type(op):
                result_exprs = _single_builder_type_result_exprs(op)
                lines.append(f"  loom_type_t result_types_storage[{layout.fixed_result_count}] = {{")
                lines.extend(f"      {expr}," for expr in result_exprs)
                lines.append("  };")
                lines.append("  IREE_RETURN_IF_ERROR(loom_builder_define_results(")
                lines.append(f"      builder, result_types_storage, {layout.fixed_result_count},")
                lines.append("      loom_op_results(*out_op)));")
            else:
                lines.append("  IREE_RETURN_IF_ERROR(loom_builder_define_results(")
                lines.append(f"      builder, result_types, {layout.fixed_result_count},")
                lines.append("      loom_op_results(*out_op)));")

    fixed_result_constraints = fixed_result_type_constraints(op)
    has_result_type_param = any(param["kind"] in ("result_type", "result_types") for param in params)
    if fixed_result_constraints and not has_result_type_param and result_count_source is None:
        fixed_result_exprs = [_fixed_result_type_c_expr(constraint) for constraint in fixed_result_constraints]
        if len(fixed_result_exprs) == 1:
            lines.append("  IREE_RETURN_IF_ERROR(loom_builder_define_result(")
            lines.append(f"      builder, {fixed_result_exprs[0]}, &loom_op_results(*out_op)[0]));")
        else:
            lines.append(f"  loom_type_t result_types_storage[{len(fixed_result_exprs)}] = {{")
            lines.extend(f"      {expr}," for expr in fixed_result_exprs)
            lines.append("  };")
            lines.append("  IREE_RETURN_IF_ERROR(loom_builder_define_results(")
            lines.append(f"      builder, result_types_storage, {len(fixed_result_exprs)},")
            lines.append("      loom_op_results(*out_op)));")

    if result_count_source is not None:
        inferred_result_name = _c_parameter_name(result_count_source)
        lines.append(f"  for (iree_host_size_t _i = 0; _i < {inferred_result_name}_count; ++_i) {{")
        lines.append("    IREE_RETURN_IF_ERROR(loom_builder_define_result(")
        lines.append("        builder,")
        lines.append("        result_types ? result_types[_i]")
        lines.append(f"                     : loom_module_value_type(builder->module, {inferred_result_name}[_i]),")
        lines.append("        &loom_op_results(*out_op)[_i]));")
        lines.append("  }")
        for param in params:
            if param["kind"] != "auto_region":
                continue
            binding = param.get("binding")
            source = binding["name"] if binding else param.get("arg_source")
            if source != result_count_source:
                continue
            index = param["region_index"]
            offset = len(param.get("implicit_args", ()))
            lines.append(f"  if (result_types && {inferred_result_name}_count > 0) {{")
            lines.append(f"    loom_block_t* entry = loom_region_entry_block(loom_op_regions(*out_op)[{index}]);")
            lines.append("    IREE_RETURN_IF_ERROR(loom_module_assign_value_types(")
            lines.append("        builder->module, loom_op_results(*out_op),")
            lines.append(f"        entry->arg_ids + {offset}, {inferred_result_name}_count));")
            lines.append("  }")

    # Result-backed region entries instantiate the result scheme with their
    # own SSA identities. They are created before op results are defined, so
    # remap the completed result tuple onto them here.
    for param in params:
        if param["kind"] != "auto_region" or param.get("binding"):
            continue
        arg_source = param.get("arg_source")
        if not arg_source:
            continue
        arg_source_desc = layout.fields[arg_source]
        if arg_source_desc.kind != FieldKind.RESULT:
            continue
        index = param["region_index"]
        offset = len(param.get("implicit_args", ()))
        lines.append("  if (result_count > 0) {")
        lines.append(f"    loom_block_t* entry = loom_region_entry_block(loom_op_regions(*out_op)[{index}]);")
        lines.append("    IREE_RETURN_IF_ERROR(loom_module_assign_value_types(")
        lines.append("        builder->module, loom_op_results(*out_op),")
        lines.append(f"        entry->arg_ids + {offset}, result_count));")
        lines.append("  }")

    # Populate tied result metadata.
    if static_ties:
        for tie_index, (result_idx, operand_idx) in enumerate(static_ties):
            lines.append(f"  loom_op_tied_results(*out_op)[{tie_index}] = (loom_tied_result_t){{.result_index = {result_idx}, .operand_index = {operand_idx}, .has_type_change = true}};")
    elif has_tied_param:
        lines.append("  IREE_RETURN_IF_ERROR(loom_builder_copy_tied_results(")
        lines.append("      tied_results, tied_result_count, *out_op));")

    lines.append("  return loom_builder_finalize_op(builder, *out_op);")
    lines.append("}")

    return lines


# ============================================================================
# builders.c generation
# ============================================================================


def generate_builders_c(
    dialect_name: str,
    ops: Sequence[Op],
    parameterized_attrs: Sequence[ParameterizedAttrDef] = (),
    *,
    encoding_families: Sequence[EncodingFamilyDef] = (),
    include_path: str | None = None,
) -> str:
    """Generates the builders.c file for a dialect."""
    lines: list[str] = []
    shared_enums = _collect_shared_enums(dialect_name, ops)

    lines.append(COPYRIGHT)
    lines.extend(line_comment_header("//", generator="loom.gen.ops.c_tables"))
    lines.append("// clang-format off")
    lines.append("")
    include_path = include_path or f"loom/ops/{dialect_name}"
    lines.append(f'#include "{include_path}/ops.h"')
    lines.append("")
    lines.append("#include <string.h>")
    lines.append("")
    lines.append('#include "loom/ir/module.h"')
    if any(c_builder_model.variadic_result_count_source(op) is not None or _has_result_backed_region(op) for op in ops):
        lines.append('#include "loom/ir/value_replacement.h"')
    if any(isinstance(element, StableKeyRef) for op in ops for element in c_builder_model.flatten_format(op.format)):
        lines.append('#include "loom/util/stable_id.h"')
    lines.append("")

    lines.extend(
        _generate_parameterized_attr_source_lines(
            parameterized_attrs,
            _collect_encoding_enum_types(dialect_name, encoding_families),
        )
    )

    for op in ops:
        if not op.generate_c_builder:
            continue
        prefix = _c_prefix(op)
        enum_name = _c_enum_name(op)
        pattern = c_builder_model.detect_builder_pattern(op)

        if pattern is not None:
            lines.extend(_generate_pattern_builder_implementation(prefix, enum_name, pattern))
        else:
            fixed_shape_lines = _generate_fixed_shape_builder_implementation(op, prefix, enum_name, shared_enums)
            lines.extend(fixed_shape_lines if fixed_shape_lines is not None else _generate_builder_implementation(op, prefix, enum_name, shared_enums))

        lines.append("")

    return "\n".join(lines)
