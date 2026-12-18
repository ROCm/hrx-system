# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Bytecode reader: deserializes .loombc bytes to ir.py Module.

Mirror of the writer. Reads the file header, section directory,
and each section in order, constructing the in-memory IR.

All data is validated: offsets, lengths, counts, varints. A
malformed .loombc file produces a clear error, never a crash.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable
from dataclasses import replace
from typing import Any, ClassVar, Literal, cast

from loom.dsl import FuncLikeInterface
from loom.fields import compute_layout
from loom.format.bytecode.encoding import decode_signed_varint, decode_varint
from loom.format.bytecode.op_decls import (
    attr_def_for_op,
    build_instance_flags_descriptor_map,
    build_op_decl_map,
    build_parameterized_attr_def_map,
    build_parameterized_type_def_map,
    decode_instance_flags,
    func_like_interface_for_op,
    symbol_def_for_op,
)
from loom.format.bytecode.symbol_references import (
    symbol_reference_dependency_contract_parts,
)
from loom.format.bytecode.writer import (
    BYTECODE_IR_KIND_BY_TYPE_KIND,
    FORMAT_VERSION,
    LOCATION_MODE_FULL_LOCATIONS,
    LOCATION_MODE_NO_LOCATIONS,
    LOCATION_MODE_SOURCE_LOCATIONS,
    MAGIC,
    MAX_SOURCE_COMMENT_COUNT,
    SECTION_ENCODINGS,
    SECTION_IR,
    SECTION_LOCATIONS,
    SECTION_OPS,
    SECTION_SOURCE_TRIVIA,
    SECTION_SOURCES,
    SECTION_STRINGS,
    SECTION_SYMBOL_REFERENCES,
    SECTION_SYMBOLS,
    SECTION_TYPES,
    SOURCE_TRIVIA_COMMENT_COUNT_SHIFT,
    SOURCE_TRIVIA_LEADING_BLANK_LINE,
    SYMBOL_FLAG_EXPORT,
    SYMBOL_INTERFACE_FLAG_MASK,
)
from loom.ir import (
    ATTR_AGGREGATE_MAX_NESTING_DEPTH,
    BUFFER_TYPE,
    ENCODING_TYPE,
    ERROR_TYPE,
    LOCATION_FLAG_SYNTHETIC,
    NONE_TYPE,
    PREDICATE_KINDS,
    REGION_SOURCE_FLAG_MASK,
    SYMBOL_FLAG_DECLARATION,
    SYMBOL_FLAG_IMPORT,
    SYMBOL_FLAG_PUBLIC,
    SYMBOL_FLAG_RETAIN,
    SYMBOL_FLAG_TEST_ONLY,
    Block,
    CanonicalAttrDict,
    DialectType,
    DynamicDim,
    DynamicEncoding,
    EncodingInstance,
    EncodingRole,
    EncodingType,
    EnumArrayAttr,
    FileLocation,
    FloatArrayAttr,
    FunctionType,
    FusedLocation,
    GroupType,
    Module,
    OpaqueLocation,
    Operation,
    ParameterizedAttr,
    ParameterizedAttrArray,
    ParameterizedType,
    PoolType,
    Predicate,
    PredicateArg,
    PredicateListAttr,
    ReferenceOwnership,
    ReferenceType,
    Region,
    RegisterType,
    ScalarType,
    ScalarTypeKind,
    ShapedType,
    SignedEnumSetAttr,
    StaticDim,
    StorageSpace,
    StorageType,
    StringArrayAttr,
    Symbol,
    SymbolKind,
    SymbolName,
    SymbolNameArray,
    SymbolNameSet,
    TaggedLocation,
    TiedResult,
    Type,
    TypeKind,
    Utf8Attr,
    Value,
    rebuild_value_metadata,
    replace_canonical_attr_dict,
)
from loom.stable_id import stable_id_from_string
from loom.target.descriptor_sets import DESCRIPTOR_SET_REGISTRATIONS
from loom.type_identity import TypeIdentity

__all__ = [
    "BytecodeReader",
    "read_module",
]

# Maps the cc byte to a cc attribute string.
_FUNC_CC_BYTES: list[str | None] = [
    None,
    "host",
    "device",
    "initializer",
    "deinitializer",
]

# Maps the callable effect-contract byte to its attribute spelling.
_FUNC_EFFECT_CONTRACT_BYTES: list[str | None] = [None, "pure", "readonly"]

# Bytecode-only flag bit recording whether an import explicitly wrote its
# source symbol, even when the source name matches the local symbol name.
_SYMBOL_FLAG_IMPORT_SYMBOL = 0x0004
_SYMBOL_FLAG_PREDICATES = 0x0040
_SYMBOL_IR_FLAGS = (
    SYMBOL_FLAG_PUBLIC
    | SYMBOL_FLAG_IMPORT
    | SYMBOL_FLAG_RETAIN
    | SYMBOL_FLAG_DECLARATION
    | SYMBOL_FLAG_TEST_ONLY
)
_SYMBOL_SUPPORTED_FLAGS = (
    _SYMBOL_IR_FLAGS
    | _SYMBOL_FLAG_IMPORT_SYMBOL
    | _SYMBOL_FLAG_PREDICATES
    | SYMBOL_FLAG_EXPORT
)
_SYMBOL_DEFINITION_FLAGS = SYMBOL_FLAG_DECLARATION | SYMBOL_FLAG_TEST_ONLY


class BytecodeError(Exception):
    """Error reading bytecode."""


def _register_name_for_payload(
    descriptor_set_stable_id: int, register_class_id: int
) -> str | None:
    for registration in DESCRIPTOR_SET_REGISTRATIONS:
        if stable_id_from_string(registration.key) != descriptor_set_stable_id:
            continue
        descriptor_set = registration.load()
        register_class = descriptor_set.reg_class_by_id(register_class_id)
        if register_class is None:
            raise BytecodeError(
                f"register class {register_class_id} in '{descriptor_set.key}' "
                "is unavailable"
            )
        return register_class.name
    return None


class _ValueMap(list[int]):
    """Module identities and completed types for one independent SSA scope."""

    def __init__(self) -> None:
        super().__init__()
        # Final types in scoped record order; released when the scope completes.
        self.types: list[Type] = []


class BytecodeReader:
    """Reads .loombc bytes and constructs an ir.py Module."""

    def __init__(
        self,
        data: bytes,
        *,
        op_decls: Iterable[Any] | None = None,
        parameterized_attrs: Iterable[Any] | None = None,
        type_defs: Iterable[Any] | None = None,
    ) -> None:
        self._data = data
        self._offset = 0
        self._op_decls_by_name = build_op_decl_map(op_decls)
        self._instance_flags_by_op = build_instance_flags_descriptor_map(
            self._op_decls_by_name
        )
        self._parameterized_attrs_by_name = build_parameterized_attr_def_map(
            self._op_decls_by_name, parameterized_attrs
        )
        self._parameterized_types_by_name = build_parameterized_type_def_map(type_defs)
        self._strings: list[str] = []
        self._sources: list[str] = []
        self._types: list[Type] = []
        # Exact keys expected by TYPES, validated against decoded declarations.
        self._reference_bindings: dict[str, tuple[str, str]] = {}
        # Temporary equality facts for repeated signature/body definitions.
        self._type_identity = TypeIdentity()
        self._ops: list[str] = []
        self._encodings: list[EncodingInstance] = []
        self._encoding_families: list[str] = []
        self._location_mode = LOCATION_MODE_SOURCE_LOCATIONS
        self._module_value_count = 0
        self._module_region_count = 0
        self._module_block_count = 0
        self._module_op_count = 0
        self._wire_symbol_names: list[str] = []
        self._wire_symbol_kinds: list[int] = []
        self._wire_symbol_root_region_counts: list[int] = []

    def read(self) -> Module:
        """Read and return the module."""
        self._read_file_header()
        module_offset, module_length = self._read_module_directory()
        self._read_file_string_pool()

        # Read module sections.
        self._offset = module_offset
        sections = self._read_section_directory(module_length)

        # Read sections in dependency order.
        if SECTION_STRINGS in sections:
            self._read_strings_section(sections[SECTION_STRINGS])
        if SECTION_SOURCES in sections:
            self._read_sources_section(sections[SECTION_SOURCES])
        for kind, name in ((SECTION_TYPES, "TYPES"), (SECTION_ENCODINGS, "ENCODINGS")):
            if kind not in sections:
                raise BytecodeError(f"missing {name} section")
        self._read_types_and_encodings(
            sections[SECTION_TYPES], sections[SECTION_ENCODINGS]
        )
        if SECTION_OPS in sections:
            self._read_ops_section(sections[SECTION_OPS])

        # Build module.
        module = Module()
        module.encodings = list(self._encodings)
        module.sources = list(self._sources)
        if SECTION_SOURCE_TRIVIA in sections:
            module.file_header = self._read_source_trivia_section(
                sections[SECTION_SOURCE_TRIVIA]
            )

        if self._location_mode == LOCATION_MODE_NO_LOCATIONS:
            if SECTION_LOCATIONS in sections:
                raise BytecodeError(
                    "NO_LOCATIONS bytecode must not contain a LOCATIONS section"
                )
        elif SECTION_LOCATIONS not in sections:
            raise BytecodeError("bytecode with source locations must have LOCATIONS")

        # Read locations.
        if SECTION_LOCATIONS in sections:
            self._read_locations_section(sections[SECTION_LOCATIONS], module)

        # Read IR and symbols.
        ir_data = sections.get(SECTION_IR, (0, b""))
        symbols_data = sections.get(SECTION_SYMBOLS, (0, b""))
        if isinstance(symbols_data, tuple):
            self._read_symbols_section(symbols_data, ir_data, module)
        for declaration, key in self._reference_bindings.items():
            if module.type_declarations.get(declaration) != key:
                raise BytecodeError(
                    f"managed type key disagrees with declaration {declaration!r}"
                )
        symbol_references_data = sections.get(SECTION_SYMBOL_REFERENCES)
        if symbol_references_data is None:
            raise BytecodeError("bytecode must have a SYMBOL_REFERENCES section")
        self._read_symbol_references_section(symbol_references_data)

        allocation_counts = self._module_allocation_counts(module)
        if allocation_counts != (
            self._module_value_count,
            self._module_region_count,
            self._module_block_count,
            self._module_op_count,
        ):
            raise BytecodeError("module allocation summary does not match IR")

        rebuild_value_metadata(module)
        return module

    def _module_allocation_counts(self, module: Module) -> tuple[int, int, int, int]:
        """Return module value, serialized region, block, and op counts."""
        value_count = len(module.values)
        region_count = 0
        block_count = 0
        op_count = 0
        for symbol in module.symbols:
            if symbol.op is None or not symbol.op.regions:
                continue
            counts = self._count_region_forest(symbol.op.regions)
            region_count += counts[1]
            block_count += counts[2]
            op_count += counts[3]
        return value_count, region_count, block_count, op_count

    # --- Low-level reads ---

    def _read_u8(self) -> int:
        if self._offset >= len(self._data):
            raise BytecodeError("unexpected end of data")
        value = self._data[self._offset]
        self._offset += 1
        return value

    def _read_u16_le(self) -> int:
        if self._offset + 2 > len(self._data):
            raise BytecodeError("unexpected end of data")
        value: int = struct.unpack_from("<H", self._data, self._offset)[0]
        self._offset += 2
        return value

    def _read_u32_le(self) -> int:
        if self._offset + 4 > len(self._data):
            raise BytecodeError("unexpected end of data")
        value: int = struct.unpack_from("<I", self._data, self._offset)[0]
        self._offset += 4
        return value

    def _read_u64_le(self) -> int:
        if self._offset + 8 > len(self._data):
            raise BytecodeError("unexpected end of data")
        value: int = struct.unpack_from("<Q", self._data, self._offset)[0]
        self._offset += 8
        return value

    def _read_varint(self) -> int:
        value, self._offset = decode_varint(self._data, self._offset)
        return value

    def _read_signed_varint(self) -> int:
        value, self._offset = decode_signed_varint(self._data, self._offset)
        return value

    def _read_bytes(self, length: int) -> bytes:
        if self._offset + length > len(self._data):
            raise BytecodeError("unexpected end of data")
        data = self._data[self._offset : self._offset + length]
        self._offset += length
        return data

    def _read_string(self) -> str:
        length = self._read_varint()
        data = self._read_bytes(length)
        return data.decode("utf-8")

    def _skip_to_alignment(self, alignment: int) -> None:
        remainder = self._offset % alignment
        if remainder != 0:
            self._offset += alignment - remainder

    # --- File structure ---

    def _read_file_header(self) -> None:
        magic = self._read_bytes(4)
        if magic != MAGIC:
            raise BytecodeError(f"invalid magic: expected {MAGIC!r}, got {magic!r}")
        version = self._read_u8()
        if version != FORMAT_VERSION:
            raise BytecodeError(f"unsupported format version: {version}")
        self._location_mode = self._read_u8()
        if self._location_mode not in (
            LOCATION_MODE_SOURCE_LOCATIONS,
            LOCATION_MODE_NO_LOCATIONS,
            LOCATION_MODE_FULL_LOCATIONS,
        ):
            raise BytecodeError(f"unsupported location mode: {self._location_mode}")
        if self._location_mode == LOCATION_MODE_FULL_LOCATIONS:
            raise BytecodeError("FULL_LOCATIONS bytecode is not implemented")
        self._module_count = self._read_u16_le()
        self._string_pool_length = self._read_u32_le()
        self._reserved = self._read_u32_le()
        # Producer string (null-terminated).
        producer_start = self._offset
        while self._offset < len(self._data) and self._data[self._offset] != 0:
            self._offset += 1
        self._producer = self._data[producer_start : self._offset].decode("utf-8")
        self._offset += 1  # skip null
        self._skip_to_alignment(8)

    def _read_module_directory(self) -> tuple[int, int]:
        """Read module directory, return (offset, length) of first module."""
        self._read_u32_le()
        self._read_u16_le()
        self._read_u16_le()
        module_offset = self._read_u64_le()
        module_length = self._read_u64_le()
        return module_offset, module_length

    def _read_file_string_pool(self) -> None:
        """Read the file string pool (module names)."""
        if self._string_pool_length > 0:
            pool_data = self._read_bytes(self._string_pool_length)
            self._module_name = pool_data.decode("utf-8")
        else:
            self._module_name = ""
        self._skip_to_alignment(8)

    def _read_section_directory(
        self, module_length: int
    ) -> dict[int, tuple[int, bytes]]:
        """Read section directory, return {kind: (offset, data)}."""
        sections: dict[int, tuple[int, bytes]] = {}
        module_start = self._offset
        module_end = module_start + module_length
        if module_end > len(self._data):
            raise BytecodeError("module extends past end of file")

        section_count = self._read_varint()
        self._module_value_count = self._read_varint()
        self._module_region_count = self._read_varint()
        self._module_block_count = self._read_varint()
        self._module_op_count = self._read_varint()

        entries: list[tuple[int, int, int]] = []
        seen_kinds: set[int] = set()
        for _ in range(section_count):
            if self._offset + 32 > module_end:
                raise BytecodeError("section directory extends past module")
            kind = struct.unpack_from("<H", self._data, self._offset)[0]
            flags = struct.unpack_from("<H", self._data, self._offset + 2)[0]
            reserved = struct.unpack_from("<I", self._data, self._offset + 4)[0]
            offset = struct.unpack_from("<Q", self._data, self._offset + 8)[0]
            length = struct.unpack_from("<Q", self._data, self._offset + 16)[0]
            uncompressed_length = struct.unpack_from(
                "<Q", self._data, self._offset + 24
            )[0]
            if kind in seen_kinds:
                raise BytecodeError(f"duplicate section kind: {kind}")
            if reserved != 0:
                raise BytecodeError(f"section {kind} reserved field must be zero")
            if flags != 0:
                raise BytecodeError(f"section {kind} has unsupported flags {flags}")
            if uncompressed_length != 0:
                raise BytecodeError(f"section {kind} uncompressed length must be zero")
            seen_kinds.add(kind)
            entries.append((kind, offset, length))
            self._offset += 32

        minimum_section_offset = self._offset - module_start
        previous_end = minimum_section_offset
        for kind, offset, length in entries:
            if offset < previous_end:
                raise BytecodeError("section directory is not sorted by offset")
            section_end = offset + length
            if section_end > module_length:
                raise BytecodeError(f"section {kind} extends past module")
            abs_offset = module_start + offset
            section_data = self._data[abs_offset : abs_offset + length]
            sections[kind] = (abs_offset, section_data)
            previous_end = section_end

        return sections

    # --- Section readers ---

    def _read_strings_section(self, section: tuple[int, bytes]) -> None:
        _, data = section
        offset = 0
        count, offset = decode_varint(data, offset)
        self._strings = []
        for _ in range(count):
            length, offset = decode_varint(data, offset)
            text = data[offset : offset + length].decode("utf-8")
            offset += length
            self._strings.append(text)

    def _read_sources_section(self, section: tuple[int, bytes]) -> None:
        _, data = section
        offset = 0
        count, offset = decode_varint(data, offset)
        self._sources = []
        for _ in range(count):
            length, offset = decode_varint(data, offset)
            text = data[offset : offset + length].decode("utf-8")
            offset += length
            self._sources.append(text)

    def _read_types_and_encodings(
        self, type_section: tuple[int, bytes], encoding_section: tuple[int, bytes]
    ) -> None:
        """Merge static tables using the writer's completed-type prefixes."""
        _, type_data = type_section
        type_count, type_offset = decode_varint(type_data, 0)
        self._types = []
        _, data = encoding_section
        offset = 0

        # Encoding family registry.
        family_count, offset = decode_varint(data, offset)
        self._encoding_families = []
        for _ in range(family_count):
            name_id, offset = decode_varint(data, offset)
            self._encoding_families.append(self._strings[name_id])

        # Encoding instances with structured attribute parameters.
        instance_count, offset = decode_varint(data, offset)
        self._encodings = []
        for _ in range(instance_count):
            type_prefix_count, offset = decode_varint(data, offset)
            if not len(self._types) <= type_prefix_count <= type_count:
                raise BytecodeError(
                    "encoding type prefix must advance within the declared type table"
                )
            type_offset = self._read_type_prefix(
                type_data, type_offset, type_prefix_count
            )
            family_index, offset = decode_varint(data, offset)
            if family_index >= len(self._encoding_families):
                raise BytecodeError(
                    f"encoding family index {family_index} out of range "
                    f"(family table has {len(self._encoding_families)} entries)"
                )
            alias_string_id_plus1, offset = decode_varint(data, offset)
            if alias_string_id_plus1 > len(self._strings):
                alias_string_id = alias_string_id_plus1 - 1
                raise BytecodeError(
                    f"encoding alias string_id {alias_string_id} out of range "
                    f"(string table has {len(self._strings)} entries)"
                )
            param_count, offset = decode_varint(data, offset)

            name = self._encoding_families[family_index]
            alias = (
                self._strings[alias_string_id_plus1 - 1]
                if alias_string_id_plus1 > 0
                else ""
            )
            param_list: list[tuple[str, Any]] = []
            for _ in range(param_count):
                param_name_id, offset = decode_varint(data, offset)
                param_name = self._strings[param_name_id]
                param_value, offset = self._read_attr_value(data, offset)
                param_list.append((param_name, param_value))

            self._encodings.append(
                EncodingInstance(name=name, alias=alias, params=tuple(param_list))
            )
        if offset != len(data):
            raise BytecodeError("ENCODINGS section has trailing bytes")
        type_offset = self._read_type_prefix(type_data, type_offset, type_count)
        if type_offset != len(type_data):
            raise BytecodeError("TYPES section has trailing bytes")

    def _resolve_prior_type(
        self, type_index: int, field_name: str, values: _ValueMap | None = None
    ) -> Type:
        if values is not None:
            if type_index & 1:
                ordinal = type_index >> 1
                if ordinal >= len(values.types):
                    raise BytecodeError(
                        f"{field_name} must refer to a completed scoped type"
                    )
                return values.types[ordinal]
            type_index >>= 1
        if type_index >= len(self._types):
            raise BytecodeError(
                f"{field_name} index {type_index} must refer to a prior type "
                f"(available: {len(self._types)})"
            )
        return self._types[type_index]

    def _read_register_type(
        self, data: bytes, offset: int, values: _ValueMap | None = None
    ) -> tuple[RegisterType, int]:
        try:
            descriptor_set_stable_id, offset = decode_varint(data, offset)
            payload1, offset = decode_varint(data, offset)
        except ValueError as err:
            raise BytecodeError(f"malformed register carrier payload: {err}") from err
        has_value_type = 1
        if values is None:
            if offset >= len(data):
                raise BytecodeError("register value type presence is truncated")
            has_value_type = data[offset]
            offset += 1
        register_class_id = payload1 & 0xFFFF
        unit_count = (payload1 >> 16) & 0xFFFFFFFF
        if descriptor_set_stable_id == 0:
            raise BytecodeError("register descriptor set stable ID must be non-zero")
        if unit_count == 0:
            raise BytecodeError("register unit count must be non-zero")
        if payload1 >> 48:
            raise BytecodeError("register payload reserved bits must be zero")
        if has_value_type not in (0, 1):
            raise BytecodeError(
                f"register has_value_type must be 0 or 1, got {has_value_type}"
            )
        value_type = None
        if has_value_type:
            try:
                value_type_index, offset = decode_varint(data, offset)
            except ValueError as err:
                raise BytecodeError(
                    f"malformed register value type reference: {err}"
                ) from err
            value_type = self._resolve_prior_type(
                value_type_index, "register value type", values
            )
        name = _register_name_for_payload(descriptor_set_stable_id, register_class_id)
        try:
            ir_type = RegisterType(
                descriptor_set_stable_id,
                register_class_id,
                unit_count,
                name,
                value_type,
            )
        except ValueError as err:
            raise BytecodeError(str(err)) from err
        return ir_type, offset

    def _read_parameterized_type(
        self, data: bytes, offset: int, values: _ValueMap | None = None
    ) -> tuple[ParameterizedType, int]:
        family_id, offset = decode_varint(data, offset)
        if family_id >= len(self._strings):
            raise BytecodeError(
                f"parameterized type family string_id {family_id} out of range "
                f"(string table has {len(self._strings)} entries)"
            )
        family_name = self._strings[family_id]
        definition = self._parameterized_types_by_name.get(family_name)
        if definition is None:
            raise BytecodeError(
                f"parameterized type family {family_name!r} is not registered"
            )

        present_count, offset = decode_varint(data, offset)
        if present_count > len(definition.params):
            raise BytecodeError(
                f"parameterized type {family_name!r} has {present_count} present "
                f"parameters but declares only {len(definition.params)}"
            )
        parameter_by_name = {
            parameter.name: (index, parameter)
            for index, parameter in enumerate(definition.params)
        }
        parameters: dict[str, Any] = {}
        previous_index = -1
        for _ in range(present_count):
            parameter_name_id, offset = decode_varint(data, offset)
            if parameter_name_id >= len(self._strings):
                raise BytecodeError(
                    "parameterized type parameter string_id "
                    f"{parameter_name_id} out of range (string table has "
                    f"{len(self._strings)} entries)"
                )
            parameter_name = self._strings[parameter_name_id]
            parameter_entry = parameter_by_name.get(parameter_name)
            if parameter_entry is None:
                raise BytecodeError(
                    f"parameterized type {family_name!r} has unknown parameter "
                    f"{parameter_name!r}"
                )
            parameter_index, parameter_def = parameter_entry
            if parameter_index <= previous_index:
                raise BytecodeError(
                    f"parameterized type {family_name!r} parameters are not in "
                    "declaration order"
                )
            parameter_value, offset = self._read_attr_value(
                data,
                offset,
                value_map=values,
                attr_def=parameter_def,
                completed_types=values is not None,
            )
            parameters[parameter_name] = parameter_value
            previous_index = parameter_index

        try:
            return ParameterizedType(definition, parameters), offset
        except (TypeError, ValueError) as err:
            raise BytecodeError(str(err)) from err

    def _read_type_prefix(self, data: bytes, offset: int, count: int) -> int:
        """Complete each newly available type once before publishing an encoding."""
        for _ in range(len(self._types), count):
            ir_type, offset = self._read_one_type(data, offset)
            self._types.append(ir_type)
        return offset

    @staticmethod
    def _read_type_field(
        data: bytes, offset: int, values: _ValueMap | None
    ) -> tuple[int, int]:
        if values is not None:
            return decode_varint(data, offset)
        if offset >= len(data):
            raise BytecodeError("truncated type field")
        return data[offset], offset + 1

    def _read_shaped_type(
        self,
        data: bytes,
        offset: int,
        type_kind: TypeKind,
        values: _ValueMap | None,
    ) -> tuple[ShapedType, int]:
        element, offset = self._read_type_field(data, offset, values)
        if type_kind == TypeKind.VIEW and element == 0:
            element_id, offset = decode_varint(data, offset)
            if element_id >= len(self._types) or not isinstance(
                self._types[element_id], ReferenceType
            ):
                raise BytecodeError("view element must name a prior ref/ptr type")
            element_type = self._types[element_id]
        else:
            element_type = ScalarType(ScalarTypeKind(element))
        rank, offset = self._read_type_field(data, offset, values)
        if rank > 15:
            raise BytecodeError(f"shaped type rank exceeds 15: {rank}")
        encoding_attachment, offset = self._read_type_field(data, offset, values)
        enc_instance, offset = decode_varint(data, offset)
        alignment = 0
        if type_kind == TypeKind.VIEW:
            alignment, offset = self._read_type_field(data, offset, values)

        dims: list[StaticDim | DynamicDim] = []
        for _ in range(rank):
            is_dynamic, offset = self._read_type_field(data, offset, values)
            if is_dynamic not in (0, 1):
                raise BytecodeError(f"invalid dimension kind: {is_dynamic}")
            if is_dynamic:
                value_id = None
                if values is not None:
                    reference, offset = decode_varint(data, offset)
                    if reference:
                        value_id = self._map_value_ref(reference - 1, values)
                dims.append(DynamicDim(value_id))
            else:
                size, offset = decode_varint(data, offset)
                dims.append(StaticDim(size))

        encoding: EncodingInstance | DynamicEncoding | None = None
        match encoding_attachment:
            case 0:
                if enc_instance != 0:
                    raise BytecodeError("none encoding attachment must have id 0")
            case 1:
                if enc_instance == 0 or enc_instance > len(self._encodings):
                    raise BytecodeError(
                        f"static encoding id out of range: {enc_instance}"
                    )
                encoding = self._encodings[enc_instance - 1]
            case 2:
                if values is None:
                    raise BytecodeError("SSA encoding requires a scoped type")
                encoding = DynamicEncoding(self._map_value_ref(enc_instance, values))
            case _:
                raise BytecodeError(
                    f"unknown encoding attachment: {encoding_attachment}"
                )
        if type_kind == TypeKind.VECTOR and encoding is not None:
            raise BytecodeError("vector types must not carry encoding/layout suffixes")

        try:
            ir_type = ShapedType(
                type_kind=type_kind,
                element_type=element_type,
                dims=tuple(dims),
                encoding=encoding,
                alignment=alignment or None,
            )
        except ValueError as err:
            raise BytecodeError(str(err)) from err
        return ir_type, offset

    def _read_one_type(
        self, data: bytes, offset: int, values: _ValueMap | None = None
    ) -> tuple[Type, int]:
        kind, offset = self._read_type_field(data, offset, None)
        try:
            type_kind = BYTECODE_IR_KIND_BY_TYPE_KIND[kind]
        except KeyError as err:
            raise BytecodeError(f"unknown type kind: {kind}") from err
        if values is not None and type_kind not in (
            TypeKind.TILE,
            TypeKind.TENSOR,
            TypeKind.VECTOR,
            TypeKind.VIEW,
            TypeKind.POOL,
            TypeKind.GROUP,
            TypeKind.FUNCTION,
            TypeKind.DIALECT,
            TypeKind.REGISTER,
            TypeKind.PARAMETERIZED,
        ):
            raise BytecodeError(f"unsupported scoped type kind: {type_kind.name}")
        ir_type: Type
        match type_kind:
            case TypeKind.NONE:
                ir_type = NONE_TYPE
            case TypeKind.SCALAR:
                scalar_kind = ScalarTypeKind(data[offset])
                offset += 1
                ir_type = ScalarType(scalar_kind)
            case TypeKind.TILE | TypeKind.TENSOR | TypeKind.VECTOR | TypeKind.VIEW:
                return self._read_shaped_type(data, offset, type_kind, values)
            case TypeKind.REFERENCE:
                ownership, offset = self._read_type_field(data, offset, None)
                string_ids = []
                for _ in range(3):
                    string_id, offset = decode_varint(data, offset)
                    if string_id >= len(self._strings):
                        raise BytecodeError(
                            "managed type string reference out of range"
                        )
                    string_ids.append(string_id)
                namespace, name, declaration = (self._strings[i] for i in string_ids)
                key = (namespace, name)
                if self._reference_bindings.setdefault(declaration, key) != key:
                    raise BytecodeError("managed type declaration has conflicting keys")
                try:
                    ir_type = ReferenceType(
                        ReferenceOwnership(ownership),
                        namespace,
                        name,
                        SymbolName(declaration),
                    )
                except ValueError as exc:
                    raise BytecodeError(str(exc)) from exc
            case TypeKind.FUNCTION:
                arg_count, offset = decode_varint(data, offset)
                result_count, offset = decode_varint(data, offset)
                if max(arg_count, result_count) > 0xFFFF:
                    raise BytecodeError("function type arity exceeds UINT16_MAX")
                arg_types = []
                for _ in range(arg_count):
                    type_idx, offset = decode_varint(data, offset)
                    arg_types.append(
                        self._resolve_prior_type(
                            type_idx, "function argument type", values
                        )
                    )
                result_types = []
                for _ in range(result_count):
                    type_idx, offset = decode_varint(data, offset)
                    result_types.append(
                        self._resolve_prior_type(
                            type_idx, "function result type", values
                        )
                    )
                ir_type = FunctionType(tuple(arg_types), tuple(result_types))
            case TypeKind.DIALECT:
                name_id, offset = decode_varint(data, offset)
                param_count, offset = decode_varint(data, offset)
                if name_id >= len(self._strings) or param_count > 0xFFFF:
                    raise BytecodeError(
                        "dialect type name or parameter count out of range"
                    )
                params = []
                for _ in range(param_count):
                    type_idx, offset = decode_varint(data, offset)
                    params.append(
                        self._resolve_prior_type(
                            type_idx, "dialect parameter type", values
                        )
                    )
                ir_type = DialectType(self._strings[name_id], tuple(params))
            case TypeKind.REGISTER:
                ir_type, offset = self._read_register_type(data, offset, values)
            case TypeKind.PARAMETERIZED:
                ir_type, offset = self._read_parameterized_type(data, offset, values)
            case TypeKind.STORAGE:
                space_byte = data[offset]
                offset += 1
                try:
                    ir_type = StorageType(StorageSpace(space_byte))
                except ValueError as err:
                    raise BytecodeError(
                        f"unknown storage space byte: {space_byte}"
                    ) from err
            case TypeKind.ENCODING:
                role_byte = data[offset]
                offset += 1
                try:
                    role = EncodingRole(role_byte)
                except ValueError as e:
                    raise BytecodeError(
                        f"unsupported encoding role byte: {role_byte}"
                    ) from e
                ir_type = (
                    ENCODING_TYPE
                    if role == EncodingRole.UNKNOWN
                    else EncodingType(role)
                )
            case TypeKind.POOL:
                ir_type = PoolType()
            case TypeKind.ERROR:
                ir_type = ERROR_TYPE
            case TypeKind.GROUP:
                rank, offset = self._read_type_field(data, offset, values)
                if rank == 0 or rank > 15:
                    raise BytecodeError(f"group type rank must be in [1, 15]: {rank}")
                dimensions: list[StaticDim | DynamicDim] = []
                for _ in range(rank):
                    is_dynamic, offset = self._read_type_field(data, offset, values)
                    if is_dynamic not in (0, 1):
                        raise BytecodeError(
                            f"invalid group dimension kind: {is_dynamic}"
                        )
                    if is_dynamic:
                        value_id = None
                        if values is not None:
                            reference, offset = decode_varint(data, offset)
                            if reference:
                                value_id = self._map_value_ref(reference - 1, values)
                        dimensions.append(DynamicDim(value_id))
                    else:
                        size, offset = decode_varint(data, offset)
                        dimensions.append(StaticDim(size))
                ir_type = GroupType(tuple(dimensions))
            case TypeKind.BUFFER:
                ir_type = BUFFER_TYPE
            case _:
                raise BytecodeError(f"unsupported type kind: {type_kind.name}")
        return ir_type, offset

    def _read_ops_section(self, section: tuple[int, bytes]) -> None:
        _, data = section
        offset = 0
        count, offset = decode_varint(data, offset)
        self._ops = []
        for _ in range(count):
            name_id, offset = decode_varint(data, offset)
            self._ops.append(self._strings[name_id])

    def _read_locations_section(
        self, section: tuple[int, bytes], module: Module
    ) -> None:
        _, data = section
        offset = 0
        count, offset = decode_varint(data, offset)
        for index in range(count):
            kind = data[offset]
            offset += 1
            flags = data[offset]
            offset += 1
            if flags & ~LOCATION_FLAG_SYNTHETIC:
                raise BytecodeError("location has unsupported flag bits")
            if index == 0 and (kind != 0 or flags != 0):
                raise BytecodeError("location 0 must be the unflagged none location")
            if index != 0 and kind == 0:
                raise BytecodeError("only location 0 may be the none location")
            match kind:
                case 0:  # NONE
                    continue
                case 1:  # FILE
                    source_id, offset = decode_varint(data, offset)
                    start_line, offset = decode_varint(data, offset)
                    start_col, offset = decode_varint(data, offset)
                    end_line, offset = decode_varint(data, offset)
                    end_col, offset = decode_varint(data, offset)
                    location = FileLocation(
                        source_id, start_line, start_col, end_line, end_col, flags
                    )
                case 2:  # FUSED
                    child_count, offset = decode_varint(data, offset)
                    children = []
                    for _ in range(child_count):
                        child, offset = decode_varint(data, offset)
                        children.append(child)
                    location = FusedLocation(tuple(children), flags)
                case 3:  # OPAQUE
                    source_id, offset = decode_varint(data, offset)
                    data_length, offset = decode_varint(data, offset)
                    opaque_data = data[offset : offset + data_length]
                    offset += data_length
                    location = OpaqueLocation(source_id, opaque_data, flags)
                case 4:  # TAGGED
                    tag, offset = decode_varint(data, offset)
                    child, offset = decode_varint(data, offset)
                    data_length, offset = decode_varint(data, offset)
                    tagged_data = data[offset : offset + data_length]
                    offset += data_length
                    location = TaggedLocation(
                        tag=tag, child=child, data=tagged_data, flags=flags
                    )
                case _:
                    raise BytecodeError(f"unsupported location kind: {kind}")
            module.locations.append(location)
        if offset != len(data):
            raise BytecodeError("LOCATIONS section has trailing bytes")

    def _read_source_trivia(
        self, data: bytes, offset: int
    ) -> tuple[bool, tuple[str, ...], int]:
        """Read a leading-blank bit and normalized UTF-8 comment payloads."""
        source_trivia, offset = decode_varint(data, offset)
        leading_blank_line = (source_trivia & SOURCE_TRIVIA_LEADING_BLANK_LINE) != 0
        count = source_trivia >> SOURCE_TRIVIA_COMMENT_COUNT_SHIFT
        if count > MAX_SOURCE_COMMENT_COUNT:
            raise BytecodeError("comment count exceeds UINT16_MAX")
        comments: list[str] = []
        for _ in range(count):
            length, offset = decode_varint(data, offset)
            comment_bytes = data[offset : offset + length]
            if len(comment_bytes) != length:
                raise BytecodeError("comment extends past end of data")
            offset += length
            try:
                comment = comment_bytes.decode("utf-8")
            except UnicodeDecodeError as error:
                raise BytecodeError("comment is not valid UTF-8") from error
            if comment.startswith(" "):
                comment = comment[1:]
            comments.append(comment)
        return leading_blank_line, tuple(comments), offset

    def _read_source_trivia_section(
        self, section: tuple[int, bytes]
    ) -> tuple[str, ...]:
        """Read module-owned source presentation."""
        _, data = section
        leading_blank_line, file_header, offset = self._read_source_trivia(data, 0)
        if leading_blank_line:
            raise BytecodeError("file header must not have a leading blank line")
        if offset != len(data):
            raise BytecodeError("SOURCE_TRIVIA section has trailing bytes")
        return file_header

    def _map_value_ref(self, value_ref: int, value_map: _ValueMap) -> int:
        """Translate an available function-local value number to a module value id."""
        if 0 <= value_ref < len(value_map):
            return value_map[value_ref]
        raise BytecodeError(
            "value reference must target an available value: "
            f"{value_ref} with {len(value_map)} value(s) available"
        )

    def _reserve_value_defs(
        self,
        module: Module,
        value_map: _ValueMap,
        count: int,
        predefined_values: list[int] | None = None,
    ) -> list[int]:
        """Reserve a definition group before decoding its value definitions.

        Value definitions carry shape and encoding bindings that may reference
        co-results in the same group. Reserving the group first gives those
        bindings stable module value IDs while the definitions are decoded.
        """
        reserved: list[int] = []
        predefined_values = predefined_values or []
        for definition_index in range(count):
            if definition_index < len(predefined_values):
                value_id = predefined_values[definition_index]
            else:
                value_id = module.add_value(Value(name="", type=NONE_TYPE))
            value_map.append(value_id)
            reserved.append(value_id)
        return reserved

    def _read_type_use(
        self, data: bytes, offset: int, values: _ValueMap | None
    ) -> tuple[Type, int]:
        reference, offset = decode_varint(data, offset)
        if values is None:
            return self._resolve_prior_type(reference, "attribute type"), offset
        length, offset = decode_varint(data, offset)
        if not length:
            if reference & 1:
                raise BytecodeError("scoped type requires a complete record payload")
            return self._resolve_prior_type(reference, "value type", values), offset
        if reference != 1:
            raise BytecodeError("static type has an unexpected scoped record payload")
        end = offset + length
        if end > len(data):
            raise BytecodeError("scoped type payload exceeds its enclosing record")
        payload = data[offset:end]
        try:
            count, position = decode_varint(payload, 0)
            for _ in range(count):
                value_type, position = self._read_one_type(payload, position, values)
                values.types.append(value_type)
            root, position = decode_varint(payload, position)
        except ValueError as error:
            raise BytecodeError(f"malformed scoped type record: {error}") from error
        if position != length:
            raise BytecodeError("scoped type payload has trailing bytes")
        if not 1 <= root <= len(values.types):
            raise BytecodeError("scoped type root must name a completed type")
        return values.types[root - 1], end

    def _read_value_def(
        self,
        data: bytes,
        offset: int,
        module: Module,
        value_map: _ValueMap,
        target_value_id: int | None = None,
    ) -> tuple[int, int]:
        """Read one SSA value definition and return its module value id."""
        name_id, offset = decode_varint(data, offset)
        if name_id != 0 and name_id >= len(self._strings):
            raise BytecodeError(
                f"value name string_id {name_id} out of range "
                f"(string table has {len(self._strings)} entries)"
            )
        value_type, offset = self._read_type_use(data, offset, value_map)

        value = Value(
            name="" if name_id == 0 else self._strings[name_id],
            type=value_type,
        )
        if target_value_id is not None:
            existing = module.values[target_value_id]
            is_placeholder = existing.name == "" and existing.type == NONE_TYPE
            if is_placeholder:
                existing.name = value.name
                existing.type = value.type
            elif existing.name != value.name or not self._type_identity.equal(
                existing.type, value.type
            ):
                raise BytecodeError(
                    "predefined function signature value does not match body value"
                )
            return target_value_id, offset
        return module.add_value(value), offset

    def _read_value_def_range(
        self,
        data: bytes,
        offset: int,
        module: Module,
        value_map: _ValueMap,
        target_value_ids: list[int],
        start_index: int,
        count: int,
    ) -> tuple[list[int], int]:
        """Read a contiguous range of pre-reserved value definitions."""
        value_ids: list[int] = []
        for definition_index in range(start_index, start_index + count):
            value_id, offset = self._read_value_def(
                data,
                offset,
                module,
                value_map,
                target_value_ids[definition_index],
            )
            value_ids.append(value_id)
        return value_ids, offset

    def _read_function_implementation_metadata(
        self,
        data: bytes,
        offset: int,
        func_like: FuncLikeInterface,
        symbol_count: int,
    ) -> tuple[int | None, int, int]:
        """Read the fixed implementation metadata declared by a FuncLike op."""
        if func_like.template_family is None:
            return None, 0, offset
        template_family_symbol_ordinal, offset = decode_varint(data, offset)
        if template_family_symbol_ordinal >= symbol_count:
            raise BytecodeError(
                "template family symbol ordinal "
                f"{template_family_symbol_ordinal} out of range "
                f"(symbol table has {symbol_count} entries)"
            )
        priority, offset = decode_varint(data, offset)
        return template_family_symbol_ordinal, priority, offset

    def _read_symbols_section(
        self,
        symbols_section: tuple[int, bytes],
        ir_section: tuple[int, bytes],
        module: Module,
    ) -> None:
        _, sym_data = symbols_section
        _, ir_data = ir_section
        offset = 0
        count, offset = decode_varint(sym_data, offset)

        # Import/export offset tables.
        import_count, offset = decode_varint(sym_data, offset)
        export_count, offset = decode_varint(sym_data, offset)
        declared_region_payload_count, offset = decode_varint(sym_data, offset)
        decoded_region_payload_count = 0
        # Skip the offset tables (uint64 each).
        offset += import_count * 8
        offset += export_count * 8

        pending_template_families: list[tuple[Symbol, int, str, int]] = []

        for _ in range(count):
            name_id, offset = decode_varint(sym_data, offset)
            kind = sym_data[offset]
            offset += 1
            visibility = sym_data[offset]
            offset += 1
            flags = struct.unpack_from("<H", sym_data, offset)[0]
            offset += 2
            location_id, offset = decode_varint(sym_data, offset)
            if location_id >= len(module.locations):
                raise BytecodeError("symbol location_id is out of range")

            name = self._strings[name_id]
            self._validate_symbol_header(flags, kind, visibility)
            self._wire_symbol_names.append(name)
            self._wire_symbol_kinds.append(kind)

            # Import metadata: source module and symbol for cross-module refs.
            is_import = (flags & SYMBOL_FLAG_IMPORT) != 0
            source_module = ""
            source_symbol = ""
            if is_import:
                source_module_id, offset = decode_varint(sym_data, offset)
                source_symbol_id, offset = decode_varint(sym_data, offset)
                source_module = self._strings[source_module_id]
                source_symbol = self._strings[source_symbol_id]

            root_region_count = 0
            if kind <= 4:  # Function and template signature symbol kinds.
                op_table_index_plus1, offset = decode_varint(sym_data, offset)
                if op_table_index_plus1 == 0:
                    raise BytecodeError(
                        "function symbol op_table_index_plus1 must be nonzero"
                    )
                op_table_index = op_table_index_plus1 - 1
                if op_table_index >= len(self._ops):
                    raise BytecodeError(
                        "function symbol op_table_index_plus1 references OPS "
                        f"entry {op_table_index} but only {len(self._ops)} exist"
                    )
                op_name = self._ops[op_table_index]
                self._validate_symbol_definition_flags(flags, op_name)
                func_like = func_like_interface_for_op(self._op_decls_by_name, op_name)
                if func_like is None:
                    raise BytecodeError(
                        f"function symbol defining op {op_name!r} is not FuncLike"
                    )
                op_leading_blank_line, op_comments, offset = self._read_source_trivia(
                    sym_data, offset
                )

                cc_byte = sym_data[offset]
                offset += 1
                effect_contract_byte = sym_data[offset]
                offset += 1
                workload_arg_count, offset = decode_varint(sym_data, offset)
                arg_count, offset = decode_varint(sym_data, offset)
                result_count, offset = decode_varint(sym_data, offset)

                signature_value_map = _ValueMap()
                signature_value_ids = self._reserve_value_defs(
                    module,
                    signature_value_map,
                    workload_arg_count + arg_count + result_count,
                )
                workload_arg_ids, offset = self._read_value_def_range(
                    sym_data,
                    offset,
                    module,
                    signature_value_map,
                    signature_value_ids,
                    start_index=0,
                    count=workload_arg_count,
                )
                arg_ids, offset = self._read_value_def_range(
                    sym_data,
                    offset,
                    module,
                    signature_value_map,
                    signature_value_ids,
                    start_index=workload_arg_count,
                    count=arg_count,
                )

                result_ids: list[int] = []
                tied_results: list[TiedResult] = []
                for i in range(result_count):
                    is_tied = sym_data[offset]
                    offset += 1
                    value_id, offset = self._read_value_def(
                        sym_data,
                        offset,
                        module,
                        signature_value_map,
                        signature_value_ids[workload_arg_count + arg_count + i],
                    )
                    result_ids.append(value_id)
                    if is_tied:
                        tied_op_idx, offset = decode_varint(sym_data, offset)
                        tied_results.append(
                            TiedResult(result_index=i, operand_index=tied_op_idx)
                        )

                _tied_count, offset = decode_varint(sym_data, offset)
                predicates, offset = self._read_predicate_list(
                    sym_data, offset, signature_value_map
                )
                predicates_attr_name = self._function_predicates_attr_name(
                    op_name, flags, predicates
                )

                template_family_symbol_ordinal, priority, offset = (
                    self._read_function_implementation_metadata(
                        sym_data, offset, func_like, count
                    )
                )

                payload_attr_count, offset = decode_varint(sym_data, offset)
                payload_attrs, offset = self._read_op_attr_entries(
                    sym_data,
                    offset,
                    payload_attr_count,
                    module,
                    signature_value_map,
                    op_name,
                )

                body_region_index = self._func_body_region_index(op_name)
                predefined_region_values: dict[int, list[int]] = {}
                if body_region_index is not None:
                    predefined_region_values[body_region_index] = arg_ids
                workload_region_index, _ = self._kernel_workload_contract(op_name)
                if workload_region_index is not None:
                    predefined_region_values[workload_region_index] = workload_arg_ids
                regions, region_payload_count, offset = (
                    self._read_root_region_payload_references(
                        sym_data,
                        offset,
                        ir_data,
                        module,
                        op_name,
                        predefined_region_values,
                    )
                )
                decoded_region_payload_count += region_payload_count
                root_region_count = len(regions)

                # Build the attributes dict for this func-like op.
                symbol_field = self._symbol_field_for_op(op_name)
                op_attrs: dict[str, Any] = {symbol_field: name}
                if flags & SYMBOL_FLAG_PUBLIC:
                    op_attrs["visibility"] = "public"
                if flags & SYMBOL_FLAG_RETAIN:
                    op_attrs["retain"] = "retain"
                cc_str = (
                    _FUNC_CC_BYTES[cc_byte] if cc_byte < len(_FUNC_CC_BYTES) else None
                )
                if cc_str is not None:
                    op_attrs["cc"] = cc_str
                effect_contract_str = (
                    _FUNC_EFFECT_CONTRACT_BYTES[effect_contract_byte]
                    if effect_contract_byte < len(_FUNC_EFFECT_CONTRACT_BYTES)
                    else None
                )
                if effect_contract_str is not None:
                    op_attrs["effect_contract"] = effect_contract_str
                if predicates_attr_name is not None:
                    op_attrs[predicates_attr_name] = predicates
                if source_module:
                    op_attrs["import_module"] = source_module
                    if flags & _SYMBOL_FLAG_IMPORT_SYMBOL:
                        op_attrs["import_symbol"] = source_symbol
                if priority != 0:
                    op_attrs["priority"] = priority
                shared_attr_keys = self._shared_func_metadata_attr_keys(op_name)
                for key, value in payload_attrs.items():
                    if key in shared_attr_keys:
                        raise BytecodeError(
                            f"function payload attr duplicates shared metadata: {key!r}"
                        )
                    op_attrs[key] = value

                # Declarations materialize explicitly designated signature
                # operand fields. Definitions bind signatures to entry blocks.
                operand_ids: list[int] = []
                operand_segment_counts: tuple[int, ...] = ()
                if not regions:
                    operand_ids, operand_segment_counts = (
                        self._build_signature_operands(
                            op_name, workload_arg_ids, arg_ids
                        )
                    )

                op = Operation(
                    name=op_name,
                    operands=operand_ids,
                    operand_segment_counts=operand_segment_counts,
                    results=result_ids,
                    tied_results=tied_results,
                    attributes=op_attrs,
                    regions=regions,
                    location_id=location_id,
                    comments=op_comments,
                    leading_blank_line=op_leading_blank_line,
                )
                symbol = Symbol(
                    name=name,
                    kind=SymbolKind(kind),
                    flags=flags & _SYMBOL_IR_FLAGS,
                    op=op,
                    source_module=source_module,
                    source_symbol=source_symbol,
                )
                body_operation_index = len(module.body.ops)
                module.add_symbol(symbol)
                if template_family_symbol_ordinal is not None:
                    assert func_like.template_family is not None
                    pending_template_families.append(
                        (
                            symbol,
                            body_operation_index,
                            func_like.template_family,
                            template_family_symbol_ordinal,
                        )
                    )
            elif kind == SymbolKind.GLOBAL.value:
                op_table_index_plus1, offset = decode_varint(sym_data, offset)
                if op_table_index_plus1 == 0:
                    raise BytecodeError(
                        "global symbol op_table_index_plus1 must be nonzero"
                    )
                op_table_index = op_table_index_plus1 - 1
                if op_table_index >= len(self._ops):
                    raise BytecodeError(
                        "global symbol op_table_index_plus1 references OPS "
                        f"entry {op_table_index} but only {len(self._ops)} exist"
                    )
                op_name = self._ops[op_table_index]
                self._validate_symbol_definition_flags(flags, op_name)
                op_leading_blank_line, op_comments, offset = self._read_source_trivia(
                    sym_data, offset
                )

                result_count, offset = decode_varint(sym_data, offset)
                if result_count == 0:
                    raise BytecodeError("global symbol result_count must be nonzero")
                local_value_count, offset = decode_varint(sym_data, offset)
                if local_value_count < result_count:
                    raise BytecodeError(
                        "global symbol local_value_count must cover all results"
                    )
                local_value_map = _ValueMap()
                local_value_ids = self._reserve_value_defs(
                    module, local_value_map, local_value_count
                )
                for i in range(local_value_count):
                    value_id, offset = self._read_value_def(
                        sym_data,
                        offset,
                        module,
                        local_value_map,
                        local_value_ids[i],
                    )
                    local_value_ids[i] = value_id
                result_ids = local_value_ids[:result_count]

                attr_count, offset = decode_varint(sym_data, offset)
                op_attrs, offset = self._read_op_attr_entries(
                    sym_data, offset, attr_count, module, local_value_map, op_name
                )
                symbol_field = self._symbol_field_for_op(op_name)
                op_attrs = {symbol_field: name, **op_attrs}

                op = Operation(
                    name=op_name,
                    operands=[],
                    results=result_ids,
                    attributes=op_attrs,
                    location_id=location_id,
                    comments=op_comments,
                    leading_blank_line=op_leading_blank_line,
                )
                symbol = Symbol(
                    name=name,
                    kind=SymbolKind.GLOBAL,
                    flags=flags & _SYMBOL_IR_FLAGS,
                    op=op,
                    source_module=source_module,
                    source_symbol=source_symbol,
                )
                module.add_symbol(symbol)
            elif kind == SymbolKind.RECORD.value:
                offset, region_payload_count, root_region_count = (
                    self._read_record_symbol_payload(
                        sym_data,
                        offset,
                        ir_data,
                        module,
                        name,
                        flags,
                        source_module,
                        source_symbol,
                        location_id,
                    )
                )
                decoded_region_payload_count += region_payload_count
            else:
                raise BytecodeError(f"unsupported symbol kind: {kind}")
            self._wire_symbol_root_region_counts.append(root_region_count)

        for (
            symbol,
            body_operation_index,
            attr_name,
            source_symbol_ordinal,
        ) in pending_template_families:
            assert symbol.op is not None
            replacement = replace(
                symbol.op,
                attributes=replace_canonical_attr_dict(
                    symbol.op.attributes,
                    {attr_name: self._wire_symbol_names[source_symbol_ordinal]},
                ),
            )
            symbol.op = replacement
            module.body.ops[body_operation_index] = replacement

        if decoded_region_payload_count != declared_region_payload_count:
            raise BytecodeError(
                "root region payload records do not match declared total"
            )
        if offset != len(sym_data):
            raise BytecodeError("SYMBOLS section has trailing bytes")

    def _read_symbol_references_section(self, section: tuple[int, bytes]) -> None:
        """Validate metadata-only dependency and abstract-provider rows."""
        _, data = section
        offset = 0
        symbol_count, offset = decode_varint(data, offset)
        total_dependency_count, offset = decode_varint(data, offset)
        total_template_demand_count, offset = decode_varint(data, offset)
        if symbol_count != len(self._wire_symbol_names):
            raise BytecodeError("SYMBOL_REFERENCES row count does not match SYMBOLS")
        minimum_encoded_bytes = (
            1
            + symbol_count * 2
            + total_dependency_count * 3
            + total_template_demand_count * 2
        )
        if minimum_encoded_bytes > len(data) - offset:
            raise BytecodeError(
                "SYMBOL_REFERENCES declared records exceed section length"
            )

        decoded_dependency_count = 0
        module_dependency_count, offset = decode_varint(data, offset)
        if module_dependency_count > total_dependency_count:
            raise BytecodeError("module dependency count exceeds declared total")

        def read_dependencies(
            count: int, offset: int, source_root_region_count: int
        ) -> int:
            nonlocal decoded_dependency_count
            for _ in range(count):
                source_root_region_index_plus_one, offset = decode_varint(data, offset)
                if source_root_region_index_plus_one > source_root_region_count:
                    raise BytecodeError(
                        "dependency source root region index is out of range"
                    )
                dependency, offset = decode_varint(data, offset)
                if dependency >= symbol_count:
                    raise BytecodeError("dependency symbol index is out of range")
                dependency_contract, offset = decode_varint(data, offset)
                try:
                    target_interfaces, _ = symbol_reference_dependency_contract_parts(
                        dependency_contract
                    )
                except ValueError as exc:
                    raise BytecodeError("dependency contract is invalid") from exc
                if target_interfaces & ~SYMBOL_INTERFACE_FLAG_MASK:
                    raise BytecodeError("dependency contract is invalid")
                decoded_dependency_count += 1
            return offset

        offset = read_dependencies(module_dependency_count, offset, 0)
        decoded_template_demand_count = 0
        for symbol_index in range(symbol_count):
            source_root_region_count = self._wire_symbol_root_region_counts[
                symbol_index
            ]
            dependency_count, offset = decode_varint(data, offset)
            if dependency_count > total_dependency_count - decoded_dependency_count:
                raise BytecodeError("symbol dependency count exceeds declared total")
            offset = read_dependencies(
                dependency_count, offset, source_root_region_count
            )

            template_demand_count, offset = decode_varint(data, offset)
            if (
                template_demand_count
                > total_template_demand_count - decoded_template_demand_count
            ):
                raise BytecodeError(
                    "symbol contract demand count exceeds declared total"
                )
            for _ in range(template_demand_count):
                source_root_region_index_plus_one, offset = decode_varint(data, offset)
                if source_root_region_index_plus_one > source_root_region_count:
                    raise BytecodeError(
                        "template demand source root region index is out of range"
                    )
                family_symbol_ordinal, offset = decode_varint(data, offset)
                if family_symbol_ordinal >= symbol_count:
                    raise BytecodeError(
                        "template family symbol ordinal is out of range"
                    )
                decoded_template_demand_count += 1

        if decoded_dependency_count != total_dependency_count:
            raise BytecodeError("dependency records do not match declared total")
        if decoded_template_demand_count != total_template_demand_count:
            raise BytecodeError("template demand records do not match declared total")
        if offset != len(data):
            raise BytecodeError("SYMBOL_REFERENCES section has trailing bytes")

    def _read_record_symbol_payload(
        self,
        sym_data: bytes,
        offset: int,
        ir_data: bytes,
        module: Module,
        name: str,
        flags: int,
        source_module: str,
        source_symbol: str,
        location_id: int,
    ) -> tuple[int, int, int]:
        """Read one RECORD symbol payload and append it to ``module``."""
        op_table_index_plus1, offset = decode_varint(sym_data, offset)
        if op_table_index_plus1 == 0:
            raise BytecodeError("record symbol op_table_index_plus1 must be nonzero")
        op_table_index = op_table_index_plus1 - 1
        if op_table_index >= len(self._ops):
            raise BytecodeError(
                "record symbol op_table_index_plus1 references OPS "
                f"entry {op_table_index} but only {len(self._ops)} exist"
            )
        op_name = self._ops[op_table_index]
        self._validate_symbol_definition_flags(flags, op_name)
        op_leading_blank_line, op_comments, offset = self._read_source_trivia(
            sym_data, offset
        )

        attr_count, offset = decode_varint(sym_data, offset)
        op_attrs, offset = self._read_op_attr_entries(
            sym_data, offset, attr_count, module, None, op_name
        )
        symbol_field = self._symbol_field_for_op(op_name)
        op_attrs = {symbol_field: name, **op_attrs}

        record_regions, region_payload_count, offset = (
            self._read_root_region_payload_references(
                sym_data, offset, ir_data, module, op_name, {}
            )
        )

        op = Operation(
            name=op_name,
            operands=[],
            results=[],
            attributes=op_attrs,
            regions=record_regions,
            location_id=location_id,
            comments=op_comments,
            leading_blank_line=op_leading_blank_line,
        )
        type_key = None
        type_contract = symbol_def_for_op(self._op_decls_by_name, op_name).type_contract
        if type_contract is not None:
            namespace = op_attrs.get(type_contract.namespace)
            payload_name = op_attrs.get(type_contract.name)
            if any(
                not isinstance(value, str) or not value or "\x00" in value
                for value in (namespace, payload_name)
            ):
                raise BytecodeError(
                    "managed type key requires nonempty NUL-free strings"
                )
            type_key = (namespace, payload_name)
        symbol = Symbol(
            name=name,
            kind=SymbolKind.RECORD,
            type_key=type_key,
            flags=flags & _SYMBOL_IR_FLAGS,
            op=op,
            source_module=source_module,
            source_symbol=source_symbol,
        )
        module.add_symbol(symbol)
        return offset, region_payload_count, len(record_regions)

    def _validate_symbol_header(self, flags: int, kind: int, visibility: int) -> None:
        """Validate the common symbol record header."""
        if kind > SymbolKind.RECORD.value:
            raise BytecodeError(f"unsupported symbol kind: {kind}")
        if visibility not in (0, 1):
            raise BytecodeError(f"unsupported symbol visibility byte: {visibility}")
        if flags & ~_SYMBOL_SUPPORTED_FLAGS:
            raise BytecodeError("symbol has unsupported flag bits")
        if flags & _SYMBOL_FLAG_PREDICATES and kind > 4:
            raise BytecodeError(
                "symbol predicates flag requires a function symbol kind"
            )
        is_import = bool(flags & SYMBOL_FLAG_IMPORT)
        is_export = bool(flags & SYMBOL_FLAG_EXPORT)
        if is_import and is_export:
            raise BytecodeError("symbol cannot be both imported and exported")
        if not is_import and flags & SYMBOL_FLAG_PUBLIC and not is_export:
            raise BytecodeError("public definition requires export flag")
        if (visibility == 0) != ((flags & SYMBOL_FLAG_PUBLIC) != 0):
            raise BytecodeError("symbol visibility byte does not match flags")

    def _function_predicates_attr_name(
        self, op_name: str, flags: int, predicates: PredicateListAttr
    ) -> str | None:
        """Resolve and validate function predicate attribute presence."""
        has_predicates = bool(flags & _SYMBOL_FLAG_PREDICATES)
        if predicates and not has_predicates:
            raise BytecodeError(
                "nonempty function predicate list requires the predicates flag"
            )
        func_like = func_like_interface_for_op(self._op_decls_by_name, op_name)
        predicates_attr_name = (
            getattr(func_like, "predicates", None) if func_like is not None else None
        )
        if has_predicates and predicates_attr_name is None:
            raise BytecodeError(
                "function predicates flag requires a FuncLike predicates attribute"
            )
        return predicates_attr_name if has_predicates else None

    def _validate_symbol_definition_flags(self, flags: int, op_name: str) -> None:
        """Validate encoded roles against the defining op declaration."""

        symbol_def = symbol_def_for_op(self._op_decls_by_name, op_name)
        expected_flags = 0
        if symbol_def.is_declaration:
            expected_flags |= SYMBOL_FLAG_DECLARATION
        if symbol_def.is_test_only:
            expected_flags |= SYMBOL_FLAG_TEST_ONLY
        if flags & _SYMBOL_DEFINITION_FLAGS != expected_flags:
            raise BytecodeError(
                "symbol definition flags do not match defining op contract"
            )

    def _shared_func_metadata_attr_keys(self, op_name: str) -> frozenset[str]:
        """Return func-like attrs encoded by fixed symbol metadata fields."""
        symbol_def = symbol_def_for_op(self._op_decls_by_name, op_name)
        keys = {
            cast(str, symbol_def.field),
            "import_module",
            "import_symbol",
        }
        func_like = func_like_interface_for_op(self._op_decls_by_name, op_name)
        if func_like is not None:
            for field_name in ("visibility", "cc", "effect_contract", "predicates"):
                attr_name = getattr(func_like, field_name, None)
                if attr_name is not None:
                    keys.add(attr_name)
            for field_name in ("template_family", "priority"):
                attr_name = getattr(func_like, field_name, None)
                if attr_name is not None:
                    keys.add(attr_name)
        return frozenset(keys)

    def _func_body_region_index(self, op_name: str) -> int | None:
        """Return op_name's FuncLike body region index, if it has one."""
        func_like = func_like_interface_for_op(self._op_decls_by_name, op_name)
        if func_like is None or func_like.body is None:
            return None
        op_decl = self._op_decls_by_name.get(op_name)
        if op_decl is None:
            return None
        for region_index, region_def in enumerate(getattr(op_decl, "regions", ())):
            if region_def.name == func_like.body:
                return region_index
        return None

    def _kernel_workload_contract(self, op_name: str) -> tuple[int | None, int | None]:
        """Return workload region and operand field indices for a kernel."""
        op_decl = self._op_decls_by_name.get(op_name)
        symbol_def = symbol_def_for_op(self._op_decls_by_name, op_name)
        if op_decl is None or symbol_def is None or symbol_def.kernel_contract is None:
            return None, None
        contract = symbol_def.kernel_contract
        layout = compute_layout(op_decl)
        region_index = (
            layout.fields[contract.workload_region].index
            if contract.workload_region is not None
            else None
        )
        operand_field_index = (
            layout.fields[contract.workload_operands].index
            if contract.workload_operands is not None
            else None
        )
        return region_index, operand_field_index

    def _build_signature_operands(
        self, op_name: str, workload_arg_ids: list[int], arg_ids: list[int]
    ) -> tuple[list[int], tuple[int, ...]]:
        """Build declaration operands from workload and FuncLike signatures."""
        op_decl = self._op_decls_by_name.get(op_name)
        if op_decl is None:
            return [], ()
        layout = compute_layout(op_decl)
        fields: dict[int, list[int]] = {}
        _, workload_operand_field = self._kernel_workload_contract(op_name)
        if workload_operand_field is not None:
            fields[workload_operand_field] = workload_arg_ids
        func_like = func_like_interface_for_op(self._op_decls_by_name, op_name)
        if func_like is not None and func_like.args is not None:
            arg_field_index = layout.fields[func_like.args].index
            if arg_field_index in fields:
                raise BytecodeError("kernel signatures share one operand field")
            fields[arg_field_index] = arg_ids
        if not fields:
            return [], ()

        operand_ids: list[int] = []
        if layout.segmented_operands:
            segment_counts = [0] * len(op_decl.operands)
            for field_index in range(len(op_decl.operands)):
                values = fields.get(field_index, [])
                segment_counts[field_index] = len(values)
                operand_ids.extend(values)
            return operand_ids, tuple(segment_counts)

        for field_index in sorted(fields):
            operand_ids.extend(fields[field_index])
        return operand_ids, ()

    def _op_region_count(self, op_name: str) -> int:
        """Return the declared root region slot count for op_name."""
        op_decl = self._op_decls_by_name.get(op_name)
        if op_decl is None:
            return 0
        return len(getattr(op_decl, "regions", ()))

    def _read_root_region_payload_references(
        self,
        symbol_data: bytes,
        offset: int,
        ir_data: bytes,
        module: Module,
        op_name: str,
        predefined_region_values: dict[int, list[int]],
    ) -> tuple[list[Region], int, int]:
        """Read one symbol's bounded root-region reference list."""
        payload_count, offset = decode_varint(symbol_data, offset)
        declared_region_count = self._op_region_count(op_name)
        if payload_count > declared_region_count:
            raise BytecodeError("root region payload count exceeds op region slots")
        regions: list[Region] = []
        for expected_region_index in range(payload_count):
            region_index = symbol_data[offset]
            offset += 1
            if region_index != expected_region_index:
                raise BytecodeError(
                    "root region payload indices must be contiguous and ordered"
                )
            ir_offset = struct.unpack_from("<Q", symbol_data, offset)[0]
            offset += 8
            ir_length = struct.unpack_from("<I", symbol_data, offset)[0]
            offset += 4
            if ir_length == 0 or ir_offset + ir_length > len(ir_data):
                raise BytecodeError("root region payload range is invalid")
            regions.append(
                self._read_root_region_payload(
                    ir_data[ir_offset : ir_offset + ir_length],
                    module,
                    predefined_region_values.get(region_index),
                )
            )
        for region_index in predefined_region_values:
            if region_index >= payload_count:
                raise BytecodeError("root region payload is missing a signature region")
        return regions, payload_count, offset

    def _read_root_region_payload(
        self,
        data: bytes,
        module: Module,
        predefined_values: list[int] | None = None,
    ) -> Region:
        """Read one independently numbered root-region payload.

        The bytecode uses region-local sequential value numbers (0, 1, 2, ...)
        for all SSA references within the region. The value_map
        translates these numbers to module-level value IDs as block args and op
        results are created during reading. Signature values may be rebound to
        the root entry arguments.
        """
        offset = 0
        value_map = _ValueMap()
        _value_count, offset = decode_varint(data, offset)
        _region_count, offset = decode_varint(data, offset)
        _block_count, offset = decode_varint(data, offset)
        _op_count, offset = decode_varint(data, offset)
        region, offset = self._read_region(
            data,
            offset,
            module,
            value_map,
            predefined_values=predefined_values,
        )
        if offset != len(data):
            raise BytecodeError("root region payload has trailing bytes")
        parsed_counts = self._count_region_tree(region)
        if parsed_counts != (_value_count, _region_count, _block_count, _op_count):
            raise BytecodeError("root region allocation summary does not match IR")
        return region

    def _count_region_tree(self, region: Region) -> tuple[int, int, int, int]:
        """Return value, region, block, and op counts for a parsed region tree."""
        value_count = 0
        region_count = 1
        block_count = len(region.blocks)
        op_count = 0
        for block in region.blocks:
            value_count += len(block.arg_ids)
            for op in block.ops:
                value_count += len(op.results)
                op_count += 1
                for nested_region in op.regions:
                    if not nested_region.blocks:
                        continue
                    nested_counts = self._count_region_tree(nested_region)
                    value_count += nested_counts[0]
                    region_count += nested_counts[1]
                    block_count += nested_counts[2]
                    op_count += nested_counts[3]
        return value_count, region_count, block_count, op_count

    def _count_region_forest(
        self, regions: list[Region] | tuple[Region, ...]
    ) -> tuple[int, int, int, int]:
        """Return value, region, block, and op counts for root regions."""
        value_count = 0
        region_count = 0
        block_count = 0
        op_count = 0
        for region in regions:
            counts = self._count_region_tree(region)
            value_count += counts[0]
            region_count += counts[1]
            block_count += counts[2]
            op_count += counts[3]
        return value_count, region_count, block_count, op_count

    def _read_region(
        self,
        data: bytes,
        offset: int,
        module: Module,
        value_map: _ValueMap,
        predefined_values: list[int] | None,
    ) -> tuple[Region, int]:
        source_flags, offset = decode_varint(data, offset)
        if source_flags > 0xFFFF:
            raise BytecodeError("region source flags exceed UINT16_MAX")
        if source_flags & ~REGION_SOURCE_FLAG_MASK:
            raise BytecodeError(
                f"region has unsupported source flag bits: {source_flags:#x}"
            )
        block_count, offset = decode_varint(data, offset)
        if not block_count and source_flags:
            raise BytecodeError("absent region cannot carry source flags")
        blocks = [Block() for _ in range(block_count)]
        for block_index, block in enumerate(blocks):
            offset = self._read_block(
                data,
                offset,
                module,
                value_map,
                predefined_values if block_index == 0 else None,
                block,
                blocks,
            )
        return Region(blocks=blocks, source_flags=source_flags), offset

    def _read_block(
        self,
        data: bytes,
        offset: int,
        module: Module,
        value_map: _ValueMap,
        predefined_values: list[int] | None,
        block: Block,
        region_blocks: list[Block],
    ) -> int:
        has_label = data[offset]
        offset += 1
        label = ""
        if has_label:
            label_id, offset = decode_varint(data, offset)
            label = self._strings[label_id]
        leading_blank_line, comments, offset = self._read_source_trivia(data, offset)

        # Block args.
        arg_count, offset = decode_varint(data, offset)
        if predefined_values is not None and arg_count != len(predefined_values):
            raise BytecodeError(
                "signature argument count does not match region entry block"
            )
        arg_ids = self._reserve_value_defs(
            module, value_map, arg_count, predefined_values
        )
        for i, arg_id in enumerate(arg_ids):
            vid, offset = self._read_value_def(data, offset, module, value_map, arg_id)
            arg_ids[i] = vid
        # Operations.
        op_count, offset = decode_varint(data, offset)
        ops = []
        for _ in range(op_count):
            op, offset = self._read_operation(
                data, offset, module, value_map, region_blocks
            )
            ops.append(op)

        block.label = label
        block.arg_ids = arg_ids
        block.ops = ops
        block.comments = comments
        block.leading_blank_line = leading_blank_line
        return offset

    def _read_operation(
        self,
        data: bytes,
        offset: int,
        module: Module,
        value_map: _ValueMap,
        region_blocks: list[Block],
    ) -> tuple[Operation, int]:
        op_table_index_plus1, offset = decode_varint(data, offset)
        if op_table_index_plus1 == 0:
            raise BytecodeError("operation op_table_index_plus1 must be nonzero")
        instance_flags = data[offset]
        offset += 1
        location_id, offset = decode_varint(data, offset)
        if self._location_mode == LOCATION_MODE_NO_LOCATIONS and location_id != 0:
            raise BytecodeError("NO_LOCATIONS bytecode op location must be 0")
        leading_blank_line, comments, offset = self._read_source_trivia(data, offset)

        kind_id = op_table_index_plus1 - 1
        op_name = self._ops[kind_id] if kind_id < len(self._ops) else ""

        # Operands: map function-local value numbers to module value IDs.
        operand_count, offset = decode_varint(data, offset)
        operands = []
        for _ in range(operand_count):
            value_ref, offset = decode_varint(data, offset)
            operands.append(self._map_value_ref(value_ref, value_map))
        operand_segment_counts: tuple[int, ...] = ()
        op_decl = self._op_decls_by_name.get(op_name)
        if op_decl is not None:
            layout = compute_layout(op_decl)
            if layout.segmented_operands:
                counts: list[int] = []
                for operand in op_decl.operands:
                    count, offset = decode_varint(data, offset)
                    if not operand.variadic:
                        if operand.optional:
                            if count > 1:
                                raise BytecodeError(
                                    "optional operand segment count exceeds one"
                                )
                        elif count != 1:
                            raise BytecodeError(
                                "required operand segment count is not one"
                            )
                    counts.append(count)
                if sum(counts) != operand_count:
                    raise BytecodeError(
                        "operand segment counts do not sum to operand count"
                    )
                operand_segment_counts = tuple(counts)

        # Successors are region-local block ordinals. Region blocks are
        # preallocated before block bodies are decoded so forward edges can
        # resolve directly to their target Block objects.
        successor_count, offset = decode_varint(data, offset)
        successors = []
        for _ in range(successor_count):
            block_index, offset = decode_varint(data, offset)
            try:
                successors.append(region_blocks[block_index])
            except IndexError as exc:
                raise BytecodeError("successor block index is out of range") from exc

        # Results.
        result_count, offset = decode_varint(data, offset)
        result_ids = self._reserve_value_defs(module, value_map, result_count)
        for i, result_id in enumerate(result_ids):
            vid, offset = self._read_value_def(
                data, offset, module, value_map, result_id
            )
            result_ids[i] = vid

        # Tied results.
        tied_count, offset = decode_varint(data, offset)
        tied_results = []
        for _ in range(tied_count):
            result_idx, offset = decode_varint(data, offset)
            operand_idx, offset = decode_varint(data, offset)
            tied_results.append(
                TiedResult(result_index=result_idx, operand_index=operand_idx)
            )

        # Attributes.
        attr_count, offset = decode_varint(data, offset)
        attributes, offset = self._read_op_attr_entries(
            data, offset, attr_count, module, value_map, op_name
        )
        flags_descriptor = self._instance_flags_by_op.get(op_name)
        if flags_descriptor is None:
            if instance_flags:
                raise BytecodeError(
                    f"operation {op_name!r} has instance flags 0x{instance_flags:02x} "
                    "but declares no instance-flags field"
                )
        else:
            attr_name = flags_descriptor.attr_def.name
            if attr_name in attributes:
                raise BytecodeError(
                    f"operation {op_name!r} encodes instance-flags field "
                    f"{attr_name!r} as an ordinary attribute"
                )
            try:
                flag_value = decode_instance_flags(flags_descriptor, instance_flags)
            except ValueError as exc:
                raise BytecodeError(f"operation {op_name!r} {exc}") from exc
            if flag_value is not None:
                attributes[attr_name] = flag_value

        # Regions.
        region_count, offset = decode_varint(data, offset)
        regions = []
        for _ in range(region_count):
            region, offset = self._read_region(
                data,
                offset,
                module,
                value_map,
                predefined_values=None,
            )
            regions.append(region)

        op = Operation(
            name=op_name,
            operands=operands,
            operand_segment_counts=operand_segment_counts,
            results=result_ids,
            tied_results=tied_results,
            successors=successors,
            attributes=attributes,
            regions=regions,
            location_id=location_id,
            comments=comments,
            leading_blank_line=leading_blank_line,
        )
        return op, offset

    def _read_parameterized_attr_payload(
        self,
        data: bytes,
        offset: int,
        module: Module | None,
        value_map: _ValueMap | None,
        expected_definition: Any | None,
        aggregate_nesting_depth: int,
        completed_types: bool,
    ) -> tuple[ParameterizedAttr, int]:
        """Read a parameterized attribute payload without a kind byte."""
        if aggregate_nesting_depth >= ATTR_AGGREGATE_MAX_NESTING_DEPTH:
            raise BytecodeError(
                "aggregate attribute nesting exceeds maximum depth "
                f"{ATTR_AGGREGATE_MAX_NESTING_DEPTH}"
            )
        family_id, offset = decode_varint(data, offset)
        if family_id >= len(self._strings):
            raise BytecodeError(
                f"parameterized attr family string_id {family_id} out of "
                f"range (string table has {len(self._strings)} entries)"
            )
        family_name = self._strings[family_id]
        definition = self._parameterized_attrs_by_name.get(family_name)
        if definition is None:
            raise BytecodeError(
                f"parameterized attr family {family_name!r} is not registered"
            )
        if expected_definition is not None and expected_definition.name != family_name:
            raise BytecodeError(
                f"parameterized attr family {family_name!r} does not match "
                f"field contract {expected_definition.name!r}"
            )
        present_count, offset = decode_varint(data, offset)
        if present_count > len(definition.parameters):
            raise BytecodeError(
                f"parameterized attr {family_name!r} has {present_count} "
                f"present parameters but declares only "
                f"{len(definition.parameters)}"
            )
        parameter_by_name = {
            parameter.name: (index, parameter)
            for index, parameter in enumerate(definition.parameters)
        }
        parameters: dict[str, Any] = {}
        previous_index = -1
        for _ in range(present_count):
            parameter_name_id, offset = decode_varint(data, offset)
            if parameter_name_id >= len(self._strings):
                raise BytecodeError(
                    "parameterized attr parameter string_id "
                    f"{parameter_name_id} out of range (string table has "
                    f"{len(self._strings)} entries)"
                )
            parameter_name = self._strings[parameter_name_id]
            parameter_entry = parameter_by_name.get(parameter_name)
            if parameter_entry is None:
                raise BytecodeError(
                    f"parameterized attr {family_name!r} has unknown "
                    f"parameter {parameter_name!r}"
                )
            parameter_index, parameter_def = parameter_entry
            if parameter_index <= previous_index:
                raise BytecodeError(
                    f"parameterized attr {family_name!r} parameters are "
                    "not in declaration order"
                )
            parameter_value, offset = self._read_attr_value(
                data,
                offset,
                module,
                value_map,
                parameter_def,
                aggregate_nesting_depth + 1,
                completed_types=completed_types,
            )
            parameters[parameter_name] = parameter_value
            previous_index = parameter_index
        try:
            return ParameterizedAttr(definition, parameters), offset
        except (TypeError, ValueError) as err:
            raise BytecodeError(str(err)) from err

    def _read_attr_value(
        self,
        data: bytes,
        offset: int,
        module: Module | None = None,
        value_map: _ValueMap | None = None,
        attr_def: Any | None = None,
        aggregate_nesting_depth: int = 0,
        *,
        completed_types: bool = False,
    ) -> tuple[Any, int]:
        kind = data[offset]
        offset += 1
        match kind:
            case 0:  # I64
                value, offset = decode_signed_varint(data, offset)
                return value, offset
            case 1:  # F64
                value = struct.unpack_from("<d", data, offset)[0]
                return value, offset + 8
            case 2:  # STRING
                string_id, offset = decode_varint(data, offset)
                return self._strings[string_id], offset
            case 3:  # BOOL
                return bool(data[offset]), offset + 1
            case 4:  # ENUM
                return data[offset], offset + 1
            case 5:  # I64_ARRAY
                count, offset = decode_varint(data, offset)
                values = []
                for _ in range(count):
                    v, offset = decode_signed_varint(data, offset)
                    values.append(v)
                return values, offset
            case 6:  # SYMBOL
                string_id, offset = decode_varint(data, offset)
                return SymbolName(self._strings[string_id]), offset
            case 7:  # TYPE
                if completed_types:
                    reference, offset = decode_varint(data, offset)
                    return self._resolve_prior_type(
                        reference, "attribute type", value_map
                    ), offset
                return self._read_type_use(data, offset, value_map)
            case 8:  # PREDICATE_LIST
                predicates, offset = self._read_predicate_list(data, offset, value_map)
                return predicates, offset
            case 9:  # DICT
                if aggregate_nesting_depth >= ATTR_AGGREGATE_MAX_NESTING_DEPTH:
                    raise BytecodeError(
                        "aggregate attribute nesting exceeds maximum depth "
                        f"{ATTR_AGGREGATE_MAX_NESTING_DEPTH}"
                    )
                count, offset = decode_varint(data, offset)
                return self._read_attr_dict_entries(
                    data,
                    offset,
                    count,
                    module,
                    value_map,
                    aggregate_nesting_depth + 1,
                    completed_types=completed_types,
                )
            case 10:  # ENCODING
                encoding_id, offset = decode_varint(data, offset)
                if encoding_id == 0 or encoding_id > len(self._encodings):
                    raise BytecodeError(
                        f"encoding attr id {encoding_id} out of range "
                        f"(encoding table has {len(self._encodings)} entries)"
                    )
                return self._encodings[encoding_id - 1], offset
            case 11 | 20:  # BYTES / UTF8
                return self._read_bytes_attr_value(data, offset, is_utf8=kind == 20)
            case 12:  # SCOPED_ENUM
                string_id, offset = decode_varint(data, offset)
                return self._strings[string_id], offset
            case 13:  # ENUM_ARRAY
                if getattr(attr_def, "attr_type", None) != "enum_array":
                    raise BytecodeError(
                        "enum-array attributes require a descriptor-backed field"
                    )
                count, offset = decode_varint(data, offset)
                end_offset = offset + count
                if count > 0xFFFF:
                    raise BytecodeError(f"enum-array length {count} exceeds UINT16_MAX")
                if end_offset > len(data):
                    raise BytecodeError(
                        f"enum-array length {count} exceeds payload size"
                    )
                return EnumArrayAttr(data[offset:end_offset]), end_offset
            case 14:  # PARAMETERIZED
                if attr_def is not None and (
                    getattr(attr_def, "attr_type", None) != "parameterized"
                ):
                    raise BytecodeError(
                        "parameterized attr does not match the field contract"
                    )
                return self._read_parameterized_attr_payload(
                    data,
                    offset,
                    module,
                    value_map,
                    getattr(attr_def, "parameterized_attr", None),
                    aggregate_nesting_depth,
                    completed_types,
                )
            case 15:  # PARAMETERIZED_ARRAY
                if getattr(attr_def, "attr_type", None) != "parameterized_array":
                    raise BytecodeError(
                        "parameterized attribute arrays require a "
                        "descriptor-backed field"
                    )
                if aggregate_nesting_depth >= ATTR_AGGREGATE_MAX_NESTING_DEPTH:
                    raise BytecodeError(
                        "aggregate attribute nesting exceeds maximum depth "
                        f"{ATTR_AGGREGATE_MAX_NESTING_DEPTH}"
                    )
                count, offset = decode_varint(data, offset)
                if count > 0xFFFF:
                    raise BytecodeError(
                        "parameterized attribute array length "
                        f"{count} exceeds UINT16_MAX"
                    )
                values: list[ParameterizedAttr] = []
                expected_definition = getattr(attr_def, "parameterized_attr", None)
                for _ in range(count):
                    value, offset = self._read_parameterized_attr_payload(
                        data,
                        offset,
                        module,
                        value_map,
                        expected_definition,
                        aggregate_nesting_depth + 1,
                        completed_types,
                    )
                    values.append(value)
                return ParameterizedAttrArray(values), offset
            case 16:  # SIGNED_ENUM_SET
                return self._read_signed_enum_set_attr(data, offset, attr_def)
            case 17:  # SYMBOL_ARRAY
                return self._read_symbol_collection(
                    data, offset, attr_def, "symbol_array"
                )
            case 18:  # SYMBOL_SET
                return self._read_symbol_collection(
                    data, offset, attr_def, "symbol_set"
                )
            case 19:  # STRING_ARRAY
                return self._read_string_array_attr(data, offset, attr_def)
            case 21:  # F64_ARRAY
                return self._read_f64_array_attr(data, offset, attr_def)
            case _:
                raise BytecodeError(f"unknown attr value kind: {kind}")

    @staticmethod
    def _read_bytes_attr_value(
        data: bytes, offset: int, *, is_utf8: bool
    ) -> tuple[bytes | Utf8Attr, int]:
        byte_length, offset = decode_varint(data, offset)
        end_offset = offset + byte_length
        if byte_length > 0xFFFFFFFF or end_offset > len(data):
            raise BytecodeError(f"bytes attr length {byte_length} exceeds payload size")
        payload = data[offset:end_offset]
        if is_utf8:
            try:
                return Utf8Attr(payload.decode("utf-8")), end_offset
            except UnicodeDecodeError as exc:
                raise BytecodeError(
                    "utf8 attribute payload is not valid UTF-8"
                ) from exc
        return payload, end_offset

    def _read_string_array_attr(
        self, data: bytes, offset: int, attr_def: Any | None
    ) -> tuple[StringArrayAttr, int]:
        if getattr(attr_def, "attr_type", None) not in (
            None,
            "any",
            "string_array",
        ):
            raise BytecodeError(
                "string-array attribute does not match the field contract"
            )
        count, offset = decode_varint(data, offset)
        if count > 0xFFFF:
            raise BytecodeError(f"string-array length {count} exceeds UINT16_MAX")
        values: list[str] = []
        for index in range(count):
            string_id, offset = decode_varint(data, offset)
            if string_id >= len(self._strings):
                raise BytecodeError(
                    f"string-array element {index} string_id {string_id} out of "
                    f"range (string table has {len(self._strings)} entries)"
                )
            values.append(self._strings[string_id])
        return StringArrayAttr(values), offset

    @staticmethod
    def _read_f64_array_attr(
        data: bytes, offset: int, attr_def: Any | None
    ) -> tuple[FloatArrayAttr, int]:
        if getattr(attr_def, "attr_type", None) not in (None, "any", "f64_array"):
            raise BytecodeError("f64-array attribute does not match the field contract")
        count, offset = decode_varint(data, offset)
        if count > 0xFFFF:
            raise BytecodeError(f"f64-array length {count} exceeds UINT16_MAX")
        byte_length = count * 8
        end_offset = offset + byte_length
        if end_offset > len(data):
            raise BytecodeError(f"f64-array length {count} exceeds payload size")
        values = struct.unpack_from(f"<{count}d", data, offset) if count else ()
        return FloatArrayAttr(values), end_offset

    def _read_signed_enum_set_attr(
        self, data: bytes, offset: int, attr_def: Any | None
    ) -> tuple[SignedEnumSetAttr, int]:
        if getattr(attr_def, "attr_type", None) != "signed_enum_set" or getattr(
            attr_def, "open_enum", False
        ):
            raise BytecodeError(
                "signed enum sets require a closed descriptor-backed field"
            )
        enum_def = getattr(attr_def, "enum_def", None)
        if enum_def is None:
            raise BytecodeError("signed enum sets require an enum descriptor")
        if offset >= len(data):
            raise BytecodeError("signed enum-set payload is missing its word count")
        word_count = data[offset]
        offset += 1
        if word_count > 4:
            raise BytecodeError(
                f"signed enum-set word count {word_count} exceeds maximum 4"
            )
        payload_end = offset + word_count * 2 * 8
        if payload_end > len(data):
            raise BytecodeError("signed enum-set words exceed payload size")

        positive_words = [
            struct.unpack_from("<Q", data, offset + word_index * 8)[0]
            for word_index in range(word_count)
        ]
        negative_offset = offset + word_count * 8
        negative_words = [
            struct.unpack_from("<Q", data, negative_offset + word_index * 8)[0]
            for word_index in range(word_count)
        ]
        for positive_word, negative_word in zip(
            positive_words, negative_words, strict=True
        ):
            if positive_word & negative_word:
                raise BytecodeError("signed enum set contains contradictory assertions")
        if word_count and positive_words[-1] == 0 and negative_words[-1] == 0:
            raise BytecodeError("signed enum set is not canonically trimmed")

        positive_values: list[int] = []
        negative_values: list[int] = []
        for stable_value in range(word_count * 64):
            bit = 1 << (stable_value % 64)
            word_index = stable_value // 64
            if positive_words[word_index] & bit:
                positive_values.append(stable_value)
            if negative_words[word_index] & bit:
                negative_values.append(stable_value)
        declared_values = {enum_case.value for enum_case in enum_def.cases}
        undeclared_values = sorted(
            (set(positive_values) | set(negative_values)) - declared_values
        )
        if undeclared_values:
            raise BytecodeError(
                "signed enum set contains undeclared stable value(s) "
                f"{undeclared_values}"
            )
        return SignedEnumSetAttr(positive_values, negative_values), payload_end

    def _read_symbol_collection(
        self,
        data: bytes,
        offset: int,
        attr_def: Any | None,
        collection_type: Literal["symbol_array", "symbol_set"],
    ) -> tuple[SymbolNameArray | SymbolNameSet, int]:
        collection_name = collection_type.replace("_", "-")
        if getattr(attr_def, "attr_type", None) != collection_type:
            raise BytecodeError(
                f"{collection_name} attributes require a descriptor-backed field"
            )
        count, offset = decode_varint(data, offset)
        if count > 0xFFFF:
            raise BytecodeError(f"{collection_name} length {count} exceeds UINT16_MAX")
        values: list[SymbolName] = []
        previous_name_bytes: bytes | None = None
        for index in range(count):
            name_id, offset = decode_varint(data, offset)
            if name_id >= len(self._strings):
                raise BytecodeError(
                    f"{collection_name} element {index} string_id {name_id} "
                    "out of range "
                    f"(string table has {len(self._strings)} entries)"
                )
            name = SymbolName(self._strings[name_id])
            if collection_type == "symbol_set":
                name_bytes = name.encode("utf-8")
                if (
                    previous_name_bytes is not None
                    and previous_name_bytes >= name_bytes
                ):
                    raise BytecodeError("symbol-set elements are not sorted and unique")
                previous_name_bytes = name_bytes
            values.append(name)
        if collection_type == "symbol_set":
            return SymbolNameSet(values), offset
        return SymbolNameArray(values), offset

    def _read_attr_dict_entries(
        self,
        data: bytes,
        offset: int,
        count: int,
        module: Module | None = None,
        value_map: _ValueMap | None = None,
        aggregate_nesting_depth: int = 0,
        *,
        completed_types: bool = False,
    ) -> tuple[CanonicalAttrDict, int]:
        """Read canonical dict attr entries and verify sorted/deduped order."""
        entries: list[tuple[str, Any]] = []
        previous_key: str | None = None
        for _ in range(count):
            key_id, offset = decode_varint(data, offset)
            if key_id >= len(self._strings):
                raise BytecodeError(
                    f"dict attr key string_id {key_id} out of range "
                    f"(string table has {len(self._strings)} entries)"
                )
            key = self._strings[key_id]
            if previous_key is not None and key <= previous_key:
                if key == previous_key:
                    raise BytecodeError(f"duplicate dict attr key: {key!r}")
                raise BytecodeError(
                    "dict attr keys are not in canonical order: "
                    f"{previous_key!r} appears before {key!r}"
                )
            value, offset = self._read_attr_value(
                data,
                offset,
                module,
                value_map,
                aggregate_nesting_depth=aggregate_nesting_depth,
                completed_types=completed_types,
            )
            entries.append((key, value))
            previous_key = key
        return CanonicalAttrDict.from_sorted_items(entries), offset

    def _read_op_attr_entries(
        self,
        data: bytes,
        offset: int,
        count: int,
        module: Module | None = None,
        value_map: _ValueMap | None = None,
        op_name: str | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Read op attribute entries, preserving payload order."""
        attributes: dict[str, Any] = {}
        for _ in range(count):
            key_id, offset = decode_varint(data, offset)
            if key_id >= len(self._strings):
                raise BytecodeError(
                    f"op attr key string_id {key_id} out of range "
                    f"(string table has {len(self._strings)} entries)"
                )
            key = self._strings[key_id]
            if key in attributes:
                raise BytecodeError(f"duplicate op attr key: {key!r}")
            attr_def = self._attr_def_for_op_attr(op_name, key) if op_name else None
            value, offset = self._read_attr_value(
                data, offset, module, value_map, attr_def
            )
            if getattr(attr_def, "attr_type", None) == "enum":
                value = self._enum_value_for_attr(attr_def, value)
            attributes[key] = value
        return attributes, offset

    def _attr_def_for_op_attr(self, op_name: str, attr_name: str) -> Any | None:
        """Return generated attr metadata when the reader knows the op."""
        return attr_def_for_op(self._op_decls_by_name, op_name, attr_name)

    def _enum_value_for_attr(self, attr_def: Any, value: int) -> str | int:
        """Map known enum ordinals back to keywords and preserve future ordinals."""
        enum_def = getattr(attr_def, "enum_def", None)
        for enum_case in getattr(enum_def, "cases", ()):
            if enum_case.value == value:
                return cast(str, enum_case.keyword)
        return value

    # Predicate kind byte → name mapping (inverse of writer).
    _PRED_KIND_NAMES: ClassVar[list[str]] = list(PREDICATE_KINDS)

    def _read_predicate_list(
        self,
        data: bytes,
        offset: int,
        value_map: _ValueMap | None = None,
    ) -> tuple[PredicateListAttr, int]:
        """Read a predicate list: count + per-predicate data."""
        count, offset = decode_varint(data, offset)
        predicates: list[Predicate] = []
        for _ in range(count):
            kind_byte = data[offset]
            offset += 1
            arg_count = data[offset]
            offset += 1
            if kind_byte >= len(self._PRED_KIND_NAMES):
                raise BytecodeError(f"unknown predicate kind byte: {kind_byte}")
            kind = self._PRED_KIND_NAMES[kind_byte]
            args: list[PredicateArg] = []
            for _ in range(arg_count):
                arg, offset = self._read_predicate_arg(data, offset, value_map)
                args.append(arg)
            predicates.append(Predicate(kind=kind, args=tuple(args)))
        return PredicateListAttr(predicates), offset

    def _read_predicate_arg(
        self,
        data: bytes,
        offset: int,
        value_map: _ValueMap | None = None,
    ) -> tuple[PredicateArg, int]:
        """Read a single predicate argument: tag + value."""
        tag_byte = data[offset]
        offset += 1
        match tag_byte:
            case 1:  # VALUE
                encoded_value, offset = decode_varint(data, offset)
                if value_map is None:
                    raise BytecodeError(
                        "predicate value reference requires a value scope"
                    )
                if encoded_value >= len(value_map):
                    raise BytecodeError(
                        "predicate value number "
                        f"{encoded_value} out of range "
                        f"(function has {len(value_map)} values so far)"
                    )
                return (
                    PredicateArg(tag="value", value=value_map[encoded_value]),
                    offset,
                )
            case 2:  # CONST
                value, offset = decode_signed_varint(data, offset)
                return PredicateArg(tag="const", value=value), offset
            case 3:  # F64
                if offset + 8 > len(data):
                    raise BytecodeError("truncated binary64 predicate literal")
                bits = struct.unpack_from("<Q", data, offset)[0]
                return PredicateArg("f64", bits), offset + 8
            case _:
                raise BytecodeError(f"unknown predicate arg tag: {tag_byte}")

    def _symbol_field_for_op(self, op_name: str) -> str:
        """Return the generated symbol identity attr field for ``op_name``."""
        try:
            return cast(str, symbol_def_for_op(self._op_decls_by_name, op_name).field)
        except ValueError as err:
            raise BytecodeError(str(err)) from err


def read_module(
    data: bytes,
    *,
    op_decls: Iterable[Any] | None = None,
    parameterized_attrs: Iterable[Any] | None = None,
    type_defs: Iterable[Any] | None = None,
    verify: bool = False,
) -> Module:
    """Read a module from .loombc bytes."""
    op_decl_tuple = tuple(op_decls) if op_decls is not None else None
    try:
        module = BytecodeReader(
            data,
            op_decls=op_decl_tuple,
            parameterized_attrs=parameterized_attrs,
            type_defs=type_defs,
        ).read()
    except ValueError as err:
        raise BytecodeError(str(err)) from err
    if verify:
        from loom.verify import verify_module

        diagnostics = verify_module(module, ops=op_decl_tuple)
        diagnostics.raise_if_errors()
    return module
