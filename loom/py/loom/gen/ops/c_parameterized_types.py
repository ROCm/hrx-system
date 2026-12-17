# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Generated C APIs and metadata for descriptor-backed generic types."""

from __future__ import annotations

from collections.abc import Sequence

from loom.dsl import AttrDef, TypeDef
from loom.gen.ops import c_symbols
from loom.gen.ops.c_enum_attrs import enum_case_c_ident
from loom.gen.ops.c_enums import ATTR_KIND_MAP
from loom.gen.ops.c_names import c_parameterized_attr_enum_name
from loom.gen.ops.c_parameter_values import (
    append_parameter_build_flag_declarations,
    append_parameter_slot_initializers,
    optional_parameters,
    parameter_constructor_declarations,
    parameter_value_accessor_expr,
    parameter_value_c_type,
)

TYPE_IR_KIND_MAP: dict[str, str] = {
    "tile": "LOOM_TYPE_TILE",
    "tensor": "LOOM_TYPE_TENSOR",
    "vector": "LOOM_TYPE_VECTOR",
    "view": "LOOM_TYPE_VIEW",
    "buffer": "LOOM_TYPE_BUFFER",
    "error": "LOOM_TYPE_ERROR",
    "encoding": "LOOM_TYPE_ENCODING",
    "storage": "LOOM_TYPE_STORAGE",
    "pool": "LOOM_TYPE_POOL",
    "group": "LOOM_TYPE_GROUP",
    "reference": "LOOM_TYPE_REFERENCE",
    "dialect": "LOOM_TYPE_DIALECT",
}

_INLINE_TYPE_FLAGS: dict[str, str] = {
    "encoding": "LOOM_TYPE_FLAG_INLINE_DIMS",
    "storage": "LOOM_TYPE_FLAG_INLINE_DIMS | LOOM_TYPE_FLAG_ALL_STATIC",
}


def parameterized_type_defs(types: Sequence[TypeDef]) -> tuple[TypeDef, ...]:
    """Returns descriptor-backed type declarations in source order."""

    return tuple(type_def for type_def in types if type_def.uses_attribute_parameters)


def indirect_parameterized_type_defs(
    types: Sequence[TypeDef],
) -> tuple[TypeDef, ...]:
    """Returns descriptor-backed types stored in immutable parameter slots."""

    return tuple(type_def for type_def in parameterized_type_defs(types) if type_def.ir_kind == "dialect")


def type_ir_kind_c_name(type_def: TypeDef) -> str:
    """Returns the runtime type-kind constant for a declaration."""

    if type_def.uses_inline_enum_parameter or type_def.ir_kind == "reference":
        try:
            return TYPE_IR_KIND_MAP[type_def.ir_kind]
        except KeyError as error:
            raise ValueError(f"TypeDef {type_def.name!r}: compact enum representation does not support ir_kind {type_def.ir_kind!r}") from error
    return "LOOM_TYPE_PARAMETERIZED"


def inline_type_flags_c_expr(type_def: TypeDef) -> str | None:
    """Returns the packed type flags for a compact enum declaration."""

    if not type_def.uses_inline_enum_parameter:
        return None
    try:
        return _INLINE_TYPE_FLAGS[type_def.ir_kind]
    except KeyError as error:
        raise ValueError(f"TypeDef {type_def.name!r}: compact enum representation does not define type flags for ir_kind {type_def.ir_kind!r}") from error


def type_api_prefix(type_def: TypeDef) -> str:
    return f"loom_{type_def.name.replace('.', '_')}_type"


def type_descriptor_symbol(type_def: TypeDef) -> str:
    return f"{type_api_prefix(type_def)}_parameterized_descriptor"


def type_kind_c_name(type_def: TypeDef) -> str:
    """Returns the generated indirect family identity constant."""

    return "LOOM_PARAMETERIZED_TYPE_" + type_def.name.replace(".", "_").upper()


def _parameter_prefix(type_def: TypeDef, parameter: AttrDef) -> str:
    return f"{type_api_prefix(type_def)}_{parameter.name}"


def _parameter_enum_type(type_def: TypeDef, parameter: AttrDef) -> str:
    assert parameter.enum_def is not None
    if parameter.enum_def.c_type is not None:
        return parameter.enum_def.c_type
    return f"{_parameter_prefix(type_def, parameter)}_t"


def _parameter_c_type(type_def: TypeDef, parameter: AttrDef) -> str:
    return parameter_value_c_type(parameter, lambda value: _parameter_enum_type(type_def, value))


def _function_parameters(type_def: TypeDef) -> list[str]:
    return parameter_constructor_declarations(
        type_def.params,
        type_api_prefix(type_def),
        lambda parameter: _parameter_c_type(type_def, parameter),
        "loom_type_t* out_type",
    )


def generate_header_lines(types: Sequence[TypeDef], namespace: str = "LOOM_PARAMETERIZED_TYPE_COMMON_NAMESPACE") -> list[str]:
    """Generates typed constructors and fixed-slot accessors."""

    lines: list[str] = []
    families = indirect_parameterized_type_defs(types)
    if len(families) > 255:
        raise ValueError("an indirect type namespace supports at most 255 families")
    if families:
        lines.append("// Exact-build family keys; serialized types use their public names.")
        lines.append("enum {")
        for index, type_def in enumerate(families):
            lines.append(f"  {type_kind_c_name(type_def)} = LOOM_PARAMETERIZED_TYPE_KIND({namespace}, {index}),")
        lines.append("};")
        lines.append("")
    for type_def in parameterized_type_defs(types):
        prefix = type_api_prefix(type_def)
        if type_def.ir_kind == "reference":
            mode = "OWNED" if type_def.reference_ownership == 0 else "BORROWED"
            lines.append(f"static inline bool {prefix}_isa(loom_type_t type) {{")
            lines.append(f"  return loom_type_is_reference(type) && loom_type_reference_ownership(type) == LOOM_REFERENCE_OWNERSHIP_{mode};")
            lines.append("}")
            lines.append(f"iree_status_t {prefix}_make(loom_module_t* module, loom_symbol_ref_t declaration, loom_type_t* out_type);")
            lines.append("")
            continue
        for parameter in type_def.params:
            enum_def = parameter.enum_def
            if parameter.attr_type not in ("enum", "enum_array", "signed_enum_set") or enum_def is None or enum_def.c_type is not None:
                continue
            enum_prefix = _parameter_prefix(type_def, parameter)
            enum_tag = f"{enum_prefix}_e"
            const_prefix = enum_prefix.upper()
            max_value = max(case.value for case in enum_def.cases)
            if enum_def.doc:
                lines.append(f"// {enum_def.doc}")
            if parameter.open_enum:
                lines.append(f"typedef uint8_t {enum_prefix}_t;")
                lines.append(f"typedef enum {enum_tag} {{")
            else:
                lines.append(f"typedef enum {enum_tag} {{")
            lines.extend(f"  {const_prefix}_{enum_case_c_ident(case.keyword)} = {case.value}," for case in enum_def.cases)
            lines.append(f"  {const_prefix}_COUNT_ = {max_value + 1},")
            suffix = enum_tag if parameter.open_enum else f"{enum_prefix}_t"
            lines.append(f"}} {suffix};")
            lines.append("")

        optional = optional_parameters(type_def.params)
        if type_def.uses_inline_enum_parameter:
            parameter = type_def.params[0]
            assert isinstance(parameter, AttrDef)
            c_type = _parameter_c_type(type_def, parameter)
            parameter_prefix = _parameter_prefix(type_def, parameter)
            assert parameter.enum_def is not None
            case_count = max(case.value for case in parameter.enum_def.cases) + 1
            enum_names = f"{parameter_prefix}_enum_names"
            lines.append(f"extern const loom_bstring_t {enum_names}[{case_count}];")
            lines.append(f"static inline iree_string_view_t {parameter_prefix}_name({c_type} value) {{")
            lines.append("  uint8_t index = (uint8_t)value;")
            lines.append(f"  loom_bstring_t name = index < IREE_ARRAYSIZE({enum_names}) ? {enum_names}[index] : NULL;")
            lines.append("  return name ? loom_bstring_view(name) : iree_string_view_empty();")
            lines.append("}")
            lines.append(f"static inline bool {parameter_prefix}_parse(iree_string_view_t name, {c_type}* out_value) {{")
            lines.append("  iree_host_size_t value = 0;")
            lines.append("  if (!loom_bstring_table_find(")
            lines.append(f"          {enum_names}, IREE_ARRAYSIZE({enum_names}), name, &value)) {{")
            lines.append("    return false;")
            lines.append("  }")
            lines.append(f"  *out_value = ({c_type})value;")
            lines.append("  return true;")
            lines.append("}")
            lines.append("")
            continue

        if optional:
            append_parameter_build_flag_declarations(lines, prefix, type_def.params)
            lines.append("")

        lines.append(f"static inline bool {prefix}_isa(loom_type_t type) {{")
        lines.append(f"  return loom_type_is_parameterized(type) && loom_type_parameterized_kind(type) == {type_kind_c_name(type_def)};")
        lines.append("}")
        for index, parameter in enumerate(type_def.params):
            parameter_prefix = _parameter_prefix(type_def, parameter)
            parameter_index = f"{parameter_prefix.upper()}_PARAMETER_INDEX"
            lines.append(f"enum {{ {parameter_index} = {index} }};")
            slot_expr = f"loom_type_parameterized_parameters(type)[{parameter_index}]"
            if parameter.optional:
                lines.append(f"static inline bool {prefix}_has_{parameter.name}(loom_type_t type) {{")
                lines.append(f"  return !loom_attr_is_absent({slot_expr});")
                lines.append("}")
            c_type = _parameter_c_type(type_def, parameter)
            accessor_expr = parameter_value_accessor_expr(parameter, slot_expr, c_type)
            lines.append(f"static inline {c_type} {parameter_prefix}(loom_type_t type) {{")
            lines.append(f"  return {accessor_expr};")
            lines.append("}")
        lines.append(f"iree_status_t {prefix}_make(")
        function_parameters = _function_parameters(type_def)
        for index, declaration in enumerate(function_parameters):
            suffix = "," if index + 1 < len(function_parameters) else ");"
            lines.append(f"{declaration}{suffix}")
        lines.append("")
    return lines


def generate_source_lines(types: Sequence[TypeDef]) -> list[str]:
    """Generates typed constructors and context-free enum spelling tables."""

    lines: list[str] = []
    for type_def in parameterized_type_defs(types):
        if type_def.uses_inline_enum_parameter:
            lines.extend(_enum_names_lines(type_def, type_def.params[0], linkage=""))
            lines.append("")
        elif type_def.ir_kind == "reference":
            prefix = type_api_prefix(type_def)
            mode = "OWNED" if type_def.reference_ownership == 0 else "BORROWED"
            lines.append(f"iree_status_t {prefix}_make(loom_module_t* module, loom_symbol_ref_t declaration, loom_type_t* out_type) {{")
            lines.append(f"  return loom_reference_type_make(module, LOOM_REFERENCE_OWNERSHIP_{mode}, declaration, out_type);")
            lines.append("}")
            lines.append("")
    for type_def in indirect_parameterized_type_defs(types):
        prefix = type_api_prefix(type_def)
        lines.append(f"iree_status_t {prefix}_make(")
        function_parameters = _function_parameters(type_def)
        for index, declaration in enumerate(function_parameters):
            suffix = "," if index + 1 < len(function_parameters) else ") {"
            lines.append(f"{declaration}{suffix}")
        append_parameter_slot_initializers(lines, type_def.name, prefix, type_def.params)
        lines.append("  return loom_module_make_parameterized_type_by_kind(")
        lines.append(f"      module, {type_kind_c_name(type_def)}, slots, {len(type_def.params)}, out_type, /*out_type_id=*/NULL);")
        lines.append("}")
        lines.append("")
    return lines


def _bstring(value: str) -> str:
    value_length = len(value.encode())
    if value_length > 255:
        raise ValueError(f"B-string {value!r} exceeds 255 bytes")
    return f'LOOM_BSTRING_REF({value_length}, "{value}")'


def _enum_names_lines(type_def: TypeDef, parameter: AttrDef, *, linkage: str) -> list[str]:
    assert parameter.enum_def is not None
    cases_by_value = {case.value: case.keyword for case in parameter.enum_def.cases}
    lines = [f"{linkage}const loom_bstring_t {_parameter_prefix(type_def, parameter)}_enum_names[] = {{"]
    lines.extend(f"    {_bstring(keyword) if (keyword := cases_by_value.get(value)) is not None else 'NULL'}," for value in range(max(cases_by_value) + 1))
    lines.append("};")
    return lines


def generate_metadata_header_lines(types: Sequence[TypeDef]) -> list[str]:
    """Declares the canonical schemas independently of construction APIs."""
    return [f"extern const loom_parameterized_type_descriptor_t {type_descriptor_symbol(type_def)};" for type_def in parameterized_type_defs(types)]


def generate_metadata_lines(types: Sequence[TypeDef]) -> list[str]:
    """Generates static parameter schemas and family descriptors."""

    lines: list[str] = []
    for type_def in parameterized_type_defs(types):
        prefix = type_api_prefix(type_def)
        for parameter in type_def.params:
            if parameter.attr_type in ("enum", "enum_array", "signed_enum_set") and not type_def.uses_inline_enum_parameter:
                lines.extend(_enum_names_lines(type_def, parameter, linkage="static "))
            if parameter.symbol_ref is not None:
                c_symbols.append_symbol_reference_descriptor(
                    lines,
                    f"{prefix}_{parameter.name}_symbol_ref",
                    parameter.symbol_ref,
                    _bstring(parameter.symbol_ref.name),
                )

        lines.append(f"static const loom_attr_descriptor_t {prefix}_parameter_desc[] = {{")
        for parameter in type_def.params:
            flags: list[str] = []
            if parameter.optional:
                flags.append("LOOM_ATTR_OPTIONAL")
            if parameter.elide_default:
                flags.append("LOOM_ATTR_ELIDE_DEFAULT")
            if parameter.open_enum:
                flags.append("LOOM_ATTR_OPEN_ENUM")
            lines.append("    {")
            lines.append(f"        .name = {_bstring(parameter.name)},")
            lines.append(f"        .attr_kind = {ATTR_KIND_MAP[parameter.attr_type]},")
            if flags:
                lines.append(f"        .flags = {' | '.join(flags)},")
            if parameter.attr_type in ("enum", "enum_array", "signed_enum_set"):
                enum_names = f"{prefix}_{parameter.name}_enum_names"
                lines.append(f"        .enum_max_value = (uint8_t)(IREE_ARRAYSIZE({enum_names}) - 1),")
                lines.append(f"        .enum_case_names = {enum_names},")
            if parameter.symbol_ref is not None:
                lines.append(f"        .reference.symbol_ref = &{prefix}_{parameter.name}_symbol_ref,")
            if parameter.attr_type in ("parameterized", "parameterized_array"):
                expected_family = c_parameterized_attr_enum_name(parameter.parameterized_attr) if parameter.parameterized_attr is not None else "LOOM_PARAMETERIZED_ATTR_KIND_ANY"
                lines.append(f"        .reference.parameterized_attr_kind = {expected_family},")
            lines.append("    },")
        lines.append("};")
        if type_def.fact_domain:
            lines.append(f"extern const struct loom_value_fact_domain_t {type_def.fact_domain};")
        lines.append(f"const loom_parameterized_type_descriptor_t {type_descriptor_symbol(type_def)} = {{")
        type_ident = type_def.name.replace(".", "_")
        lines.append(f"    .type_descriptor = &loom_type_{type_ident}_descriptor,")
        lines.append(f"    .ir_kind = {type_ir_kind_c_name(type_def)},")
        if type_def.ir_kind == "dialect":
            lines.append(f"    .kind = {type_kind_c_name(type_def)},")
        if type_def.ir_kind == "reference":
            mode = "OWNED" if type_def.reference_ownership == 0 else "BORROWED"
            lines.append(f"    .reference_ownership = LOOM_REFERENCE_OWNERSHIP_{mode},")
        type_flags = inline_type_flags_c_expr(type_def)
        if type_flags is not None:
            lines.append(f"    .type_flags = {type_flags},")
        lines.append(f"    .parameter_count = IREE_ARRAYSIZE({prefix}_parameter_desc),")
        if type_def.omits_empty_parameter_list:
            lines.append("    .flags = LOOM_PARAMETERIZED_TYPE_OMIT_EMPTY_PARAMETER_LIST,")
        lines.append(f"    .parameter_descriptors = {prefix}_parameter_desc,")
        if type_def.fact_domain:
            lines.append(f"    .fact_domain = &{type_def.fact_domain},")
        lines.append("};")
        lines.append("")
    return lines
