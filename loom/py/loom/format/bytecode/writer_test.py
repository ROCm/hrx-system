# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Comprehensive tests for the bytecode writer.

Every construct that can produce bytes in a .loombc file is tested:
file structure, every section type, every type variant, every
attribute kind, value numbering, and tied results. The Python writer
is the oracle for the C reader — these tests must be exhaustive.
"""

import struct
from dataclasses import replace

import pytest

from loom.assembly import FuncArgs
from loom.builtin_types import ALL_BUILTIN_TYPES
from loom.dialect.buffer import ALL_BUFFER_OPS
from loom.dialect.cfg import ALL_CFG_OPS
from loom.dialect.check import ALL_CHECK_OPS, ALL_CHECK_TYPES
from loom.dialect.encoding import ALL_ENCODING_OPS
from loom.dialect.func import ALL_FUNC_OPS
from loom.dialect.globals import ALL_GLOBAL_OPS
from loom.dialect.index import ALL_INDEX_OPS
from loom.dialect.kernel import ALL_KERNEL_OPS, ALL_KERNEL_TYPES
from loom.dialect.low import ALL_LOW_OPS
from loom.dialect.pass_ import ALL_PASS_OPS
from loom.dialect.scalar import ALL_SCALAR_OPS
from loom.dialect.target import ALL_TARGET_PARAMETERIZED_ATTRS
from loom.dialect.template import ALL_TEMPLATE_OPS
from loom.dialect.test import (
    ALL_TEST_OPS,
    ALL_TEST_PARAMETERIZED_ATTRS,
    ALL_TEST_TYPES,
    test_array_type,
    test_matrix_type,
    test_options_attr,
    test_scope_type,
    test_tile_attr,
    test_variant_set_type,
)
from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dsl import (
    ANY,
    SYMBOL_DEFINE,
    AttrDef,
    FuncLikeInterface,
    Op,
    Operand,
    Result,
    SymbolDefinition,
    SymbolDefinitionFlag,
    SymbolReference,
)
from loom.format.bytecode.encoding import decode_varint
from loom.format.bytecode.reader import read_module
from loom.format.bytecode.symbol_references import (
    SYMBOL_INTERFACE_BITS,
    symbol_reference_dependency_contract_parts,
)
from loom.format.bytecode.writer import (
    FORMAT_VERSION,
    LOCATION_MODE_FULL_LOCATIONS,
    LOCATION_MODE_NO_LOCATIONS,
    LOCATION_MODE_SOURCE_LOCATIONS,
    SECTION_LOCATIONS,
    SECTION_SYMBOL_REFERENCES,
    SECTION_SYMBOLS,
    NumberingContext,
    write_module,
)
from loom.format.text.parser import Parser
from loom.format.text.printer import Printer
from loom.ir import (
    BF16,
    BUFFER_TYPE,
    ENCODING_LAYOUT_TYPE,
    ENCODING_SCHEMA_TYPE,
    ENCODING_STORAGE_TYPE,
    ENCODING_TRANSFORM_TYPE,
    F32,
    I8,
    I32,
    I64,
    INDEX,
    LOCATION_UNKNOWN,
    SYMBOL_FLAG_DECLARATION,
    SYMBOL_FLAG_IMPORT,
    SYMBOL_FLAG_PUBLIC,
    SYMBOL_FLAG_TEST_ONLY,
    Block,
    CanonicalAttrDict,
    DialectType,
    DynamicDim,
    DynamicEncoding,
    EncodingInstance,
    EnumArrayAttr,
    FileLocation,
    FloatArrayAttr,
    FunctionType,
    GroupType,
    LocationTable,
    Module,
    Operation,
    ParameterizedAttr,
    ParameterizedAttrArray,
    PlaceholderType,
    PoolType,
    PredicateListAttr,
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
    Value,
)
from loom.stable_id import stable_id_from_string
from loom.target.test.descriptors import TEST_LOW_CORE_DESCRIPTOR_SET

_TEST_LOW_CORE_STABLE_ID = stable_id_from_string(TEST_LOW_CORE_DESCRIPTOR_SET.key)
_TEST_PTR_REGISTER_CLASS_ID = next(
    i
    for i, register_class in enumerate(TEST_LOW_CORE_DESCRIPTOR_SET.reg_classes)
    if register_class.name == "test.ptr"
)

# ============================================================================
# Helpers
# ============================================================================


def _append_unique[T](items: list[T], additions: tuple[T, ...]) -> None:
    seen_ids = {id(item) for item in items}
    for item in additions:
        item_id = id(item)
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        items.append(item)


def _module_range(data: bytes | bytearray) -> tuple[int, int]:
    producer_end = data.index(0, 16)
    directory_offset = (producer_end + 1 + 7) & ~7
    module_offset = struct.unpack_from("<Q", data, directory_offset + 8)[0]
    module_length = struct.unpack_from("<Q", data, directory_offset + 16)[0]
    return module_offset, module_length


def _section_kinds(data: bytes | bytearray) -> list[int]:
    module_offset, _module_length = _module_range(data)
    offset = module_offset
    section_count, offset = decode_varint(data, offset)
    for _ in range(4):
        _count, offset = decode_varint(data, offset)
    section_kinds = []
    for _ in range(section_count):
        section_kinds.append(struct.unpack_from("<H", data, offset)[0])
        offset += 32
    return section_kinds


def _section_payload(data: bytes, section_kind: int) -> bytes:
    module_offset, _module_length = _module_range(data)
    offset = module_offset
    section_count, offset = decode_varint(data, offset)
    for _ in range(4):
        _count, offset = decode_varint(data, offset)
    for _ in range(section_count):
        kind = struct.unpack_from("<H", data, offset)[0]
        section_offset = struct.unpack_from("<Q", data, offset + 8)[0]
        section_length = struct.unpack_from("<Q", data, offset + 16)[0]
        if kind == section_kind:
            absolute_offset = module_offset + section_offset
            return data[absolute_offset : absolute_offset + section_length]
        offset += 32
    raise AssertionError(f"missing section kind {section_kind}")


def _test_ptr_register_type(
    unit_count: int = 1, value_type: Type | None = None
) -> RegisterType:
    return RegisterType(
        _TEST_LOW_CORE_STABLE_ID,
        _TEST_PTR_REGISTER_CLASS_ID,
        unit_count,
        "test.ptr",
        value_type,
    )


def _text_parser(
    *,
    include_encoding: bool = False,
    include_global: bool = False,
    include_vector: bool = False,
    include_kernel: bool = False,
    include_low: bool = False,
    include_pass: bool = False,
    include_check: bool = False,
) -> Parser:
    parser = Parser()
    ops = (
        list(ALL_FUNC_OPS)
        + list(ALL_TEMPLATE_OPS)
        + list(ALL_CFG_OPS)
        + list(ALL_TEST_OPS)
    )
    if include_encoding:
        _append_unique(ops, ALL_ENCODING_OPS)
    if include_global:
        _append_unique(ops, ALL_GLOBAL_OPS)
    if include_vector:
        _append_unique(ops, ALL_VECTOR_OPS)
    if include_kernel:
        _append_unique(
            ops,
            ALL_SCALAR_OPS
            + ALL_INDEX_OPS
            + ALL_ENCODING_OPS
            + ALL_BUFFER_OPS
            + ALL_VECTOR_OPS
            + ALL_KERNEL_OPS,
        )
    if include_low:
        _append_unique(ops, ALL_LOW_OPS)
    if include_pass:
        _append_unique(ops, ALL_PASS_OPS)
    if include_check:
        _append_unique(ops, ALL_CHECK_OPS)
    parser.register_ops(ops)
    parser.register_parameterized_attrs(
        (*ALL_TEST_PARAMETERIZED_ATTRS, *ALL_TARGET_PARAMETERIZED_ATTRS)
    )
    types = list(ALL_BUILTIN_TYPES)
    if include_kernel:
        _append_unique(types, ALL_KERNEL_TYPES)
    if include_check:
        _append_unique(types, ALL_CHECK_TYPES)
    parser.register_types(types)
    return parser


def _text_printer(
    *,
    include_encoding: bool = False,
    include_global: bool = False,
    include_vector: bool = False,
    include_kernel: bool = False,
    include_low: bool = False,
    include_pass: bool = False,
) -> Printer:
    printer = Printer()
    ops = (
        list(ALL_FUNC_OPS)
        + list(ALL_TEMPLATE_OPS)
        + list(ALL_CFG_OPS)
        + list(ALL_TEST_OPS)
    )
    if include_encoding:
        _append_unique(ops, ALL_ENCODING_OPS)
    if include_global:
        _append_unique(ops, ALL_GLOBAL_OPS)
    if include_vector:
        _append_unique(ops, ALL_VECTOR_OPS)
    if include_kernel:
        _append_unique(
            ops,
            ALL_SCALAR_OPS
            + ALL_INDEX_OPS
            + ALL_ENCODING_OPS
            + ALL_BUFFER_OPS
            + ALL_VECTOR_OPS
            + ALL_KERNEL_OPS,
        )
    if include_low:
        _append_unique(ops, ALL_LOW_OPS)
    if include_pass:
        _append_unique(ops, ALL_PASS_OPS)
    printer.register_ops(ops)
    types = list(ALL_BUILTIN_TYPES)
    if include_kernel:
        _append_unique(types, ALL_KERNEL_TYPES)
    printer.register_types(types)
    return printer


def _parse_write_read(
    text: str,
    *,
    include_encoding: bool = False,
    include_global: bool = False,
    include_vector: bool = False,
    include_kernel: bool = False,
    include_low: bool = False,
) -> Module:
    module = _text_parser(
        include_encoding=include_encoding,
        include_global=include_global,
        include_vector=include_vector,
        include_kernel=include_kernel,
        include_low=include_low,
    ).parse(text)
    return read_module(
        write_module(module),
        parameterized_attrs=(
            *ALL_TEST_PARAMETERIZED_ATTRS,
            *ALL_TARGET_PARAMETERIZED_ATTRS,
        ),
    )


def _roundtrip_text_through_bytecode(
    text: str,
    *,
    include_encoding: bool = False,
    include_global: bool = False,
    include_vector: bool = False,
    include_kernel: bool = False,
    include_low: bool = False,
) -> str:
    loaded = _parse_write_read(
        text,
        include_encoding=include_encoding,
        include_global=include_global,
        include_vector=include_vector,
        include_kernel=include_kernel,
        include_low=include_low,
    )
    return _text_printer(
        include_encoding=include_encoding,
        include_global=include_global,
        include_vector=include_vector,
        include_kernel=include_kernel,
        include_low=include_low,
    ).print_module(loaded)


def _make_func_op(
    module: Module,
    func_name: str,
    arg_types: list[Type],
    result_types: list[Type],
    body_ops: list[Operation] | None = None,
    is_public: bool = False,
    is_declaration: bool = False,
) -> tuple[Operation, int]:
    """Build a func.def or func.decl Operation and add it to the module.

    Returns (func_op, sym_flags) for use with Symbol construction.
    """
    op_attrs: dict[str, object] = {"callee": func_name}
    if is_public:
        op_attrs["visibility"] = "public"

    result_ids = [module.add_value(Value(name="", type=rt)) for rt in result_types]
    sym_flags = SYMBOL_FLAG_PUBLIC if is_public else 0

    if is_declaration:
        operand_ids = [
            module.add_value(Value(name=f"arg{i}", type=at))
            for i, at in enumerate(arg_types)
        ]
        func_op = Operation(
            name="func.decl",
            operands=operand_ids,
            results=result_ids,
            attributes=op_attrs,
        )
    else:
        arg_ids = [
            module.add_value(Value(name=f"arg{i}", type=at))
            for i, at in enumerate(arg_types)
        ]
        ops = body_ops or []
        if not ops:
            # Default: yield the first arg.
            ops = [
                Operation(name="test.yield", operands=[arg_ids[0]] if arg_ids else [])
            ]
        block = Block(arg_ids=arg_ids, ops=ops)
        func_op = Operation(
            name="func.def",
            results=result_ids,
            attributes=op_attrs,
            regions=[Region(blocks=[block])],
        )

    return func_op, sym_flags


def _make_func_module(
    name: str = "test",
    func_name: str = "f",
    arg_types: list[Type] | None = None,
    result_types: list[Type] | None = None,
    body_ops: list[Operation] | None = None,
    attributes: dict[str, object] | None = None,
    is_public: bool = False,
    is_declaration: bool = False,
) -> Module:
    """Build a module with one function. Convenience for tests."""
    module = Module(name=name)
    arg_types = arg_types or [F32]
    result_types = result_types or []
    func_op, sym_flags = _make_func_op(
        module,
        func_name,
        arg_types,
        result_types,
        body_ops=body_ops,
        is_public=is_public,
        is_declaration=is_declaration,
    )
    sym_kind = SymbolKind.FUNC_DECL if is_declaration else SymbolKind.FUNC_DEF
    module.add_symbol(
        Symbol(name=func_name, kind=sym_kind, flags=sym_flags, op=func_op)
    )
    return module


def _make_attrs_module(dict_attr: dict[str, object]) -> Module:
    """Build a func.def containing one test.attrs op with dict_attr."""
    module = Module()
    x = module.add_value(Value(name="x", type=F32))
    r = module.add_value(Value(name="r", type=F32))
    attrs_op = Operation(
        name="test.attrs",
        operands=[x],
        results=[r],
        attributes={"dict": dict_attr},
    )
    yield_op = Operation(name="test.yield", operands=[r])
    block = Block(arg_ids=[x], ops=[attrs_op, yield_op])
    body = Region(blocks=[block])
    func_result = module.add_value(Value(name="", type=F32))
    func_op = Operation(
        name="func.def",
        results=[func_result],
        attributes={"callee": "f"},
        regions=[body],
    )
    module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
    return module


def _strip_locations(module: Module) -> None:
    """Drop parser-produced locations so byte comparisons only test IR shape."""
    module.sources = []
    module.locations = LocationTable()

    def clear_op(op: Operation) -> None:
        op.location_id = LOCATION_UNKNOWN
        for region in op.regions:
            for block in region.blocks:
                for child_op in block.ops:
                    clear_op(child_op)

    for symbol in module.symbols:
        if symbol.op is not None:
            clear_op(symbol.op)


def _first_attrs_dict(module: Module) -> CanonicalAttrDict:
    func_op = module.symbols[0].op
    assert func_op is not None
    attrs_op = func_op.regions[0].blocks[0].ops[0]
    dict_attr = attrs_op.attributes["dict"]
    assert isinstance(dict_attr, CanonicalAttrDict)
    return dict_attr


# ============================================================================
# File structure
# ============================================================================


class TestFileHeader:
    def test_magic_bytes(self) -> None:
        data = write_module(Module(name="test"))
        assert data[0:4] == b"LOOM"

    def test_format_version(self) -> None:
        data = write_module(Module(name="test"))
        assert data[4] == FORMAT_VERSION

    def test_location_mode_source(self) -> None:
        data = write_module(Module(name="test"))
        assert data[5] == LOCATION_MODE_SOURCE_LOCATIONS

    def test_location_mode_no_locations(self) -> None:
        data = write_module(
            Module(name="test"), location_mode=LOCATION_MODE_NO_LOCATIONS
        )
        assert data[5] == LOCATION_MODE_NO_LOCATIONS
        assert SECTION_LOCATIONS not in _section_kinds(data)
        read_module(data)

    def test_strip_debug_preserves_symbols_and_omits_source_presentation(self) -> None:
        module = Module(name="library", file_header=("header marker",))
        module.sources.append("private-source.loom")
        value = module.add_value(Value(name="argument_marker", type=F32))
        block = Block(
            label="block_marker",
            comments=("block comment",),
            arg_ids=[value],
            ops=[
                Operation(name="test.yield", operands=[value], comments=("op comment",))
            ],
        )
        module.add_symbol(
            Symbol(
                name="entry",
                kind=SymbolKind.FUNC_DEF,
                op=Operation(
                    name="func.def",
                    attributes={"callee": "entry"},
                    regions=[Region(blocks=[block])],
                ),
            )
        )
        payload = write_module(module, strip_debug=True)
        loaded = read_module(payload)
        assert loaded.symbols[0].name == "entry"
        assert loaded.sources == [] and loaded.file_header == ()
        assert loaded.symbols[0].op is not None
        body = loaded.symbols[0].op.regions[0].blocks[0]
        assert body.label == "" and body.comments == ()
        assert body.ops[0].comments == () and body.ops[0].operands == body.arg_ids
        for marker in (
            b"argument_marker",
            b"block_marker",
            b"header marker",
            b"private-source.loom",
            b"op comment",
            b"block comment",
        ):
            assert marker not in payload

    def test_location_mode_no_locations_strips_op_locations(self) -> None:
        module = Module(name="test")
        module.sources.append("model.loom")
        loc_id = module.locations.add(
            FileLocation(
                source_id=0, start_line=42, start_col=3, end_line=42, end_col=58
            )
        )
        value_id = module.add_value(Value(name="x", type=F32))
        block = Block(
            arg_ids=[value_id],
            ops=[Operation(name="test.yield", operands=[value_id], location_id=loc_id)],
        )
        body = Region(blocks=[block])
        module.add_symbol(
            Symbol(
                name="f",
                kind=SymbolKind.FUNC_DEF,
                op=Operation(
                    name="func.def",
                    attributes={"callee": "f"},
                    regions=[body],
                    location_id=loc_id,
                ),
            )
        )

        loaded = read_module(
            write_module(module, location_mode=LOCATION_MODE_NO_LOCATIONS)
        )
        loaded_sym_op = loaded.symbols[0].op
        assert loaded_sym_op is not None
        assert loaded_sym_op.location_id == 0
        loaded_op = loaded_sym_op.regions[0].blocks[0].ops[0]
        assert loaded_op.location_id == 0

    def test_location_mode_full_rejected_until_field_spans_exist(self) -> None:
        with pytest.raises(NotImplementedError, match="FULL_LOCATIONS"):
            write_module(
                Module(name="test"), location_mode=LOCATION_MODE_FULL_LOCATIONS
            )

    def test_tagged_location_invalid_tag_rejected(self) -> None:
        module = Module(name="test")
        module.locations.add(TaggedLocation(tag=0, data=b""))
        with pytest.raises(ValueError, match="tagged location tag"):
            write_module(module)

    def test_module_count_one(self) -> None:
        data = write_module(Module(name="test"))
        assert struct.unpack_from("<H", data, 6)[0] == 1

    def test_producer_string(self) -> None:
        data = write_module(Module(name="test"))
        # Producer starts at offset 16, null-terminated.
        producer_start = 16
        producer_end = data.index(0, producer_start)
        producer = data[producer_start:producer_end].decode("utf-8")
        assert "loom" in producer.lower()

    def test_header_aligned_to_8(self) -> None:
        data = write_module(Module(name="test"))
        # After the header (including padding), the next structure starts
        # at an 8-byte aligned offset.
        # Header: 16 fixed + producer + null + padding.
        producer_start = 16
        producer_end = data.index(0, producer_start)
        header_end = producer_end + 1
        aligned = (header_end + 7) & ~7
        # Check padding is zeros.
        for i in range(header_end, aligned):
            assert data[i] == 0, f"non-zero padding at offset {i}"

    def test_deterministic_output(self) -> None:
        m1 = _make_func_module()
        m2 = _make_func_module()
        assert write_module(m1) == write_module(m2)


class TestSymbolReferencesSection:
    def test_support_dependency_roles_survive_projection(self) -> None:
        module = _text_parser(include_check=True).parse(
            "func.def @subject(%x: i32) -> (i32) {\n"
            "  func.return %x : i32\n"
            "}\n"
            "func.def @oracle(%x: i32) -> (i32) {\n"
            "  func.return %x : i32\n"
            "}\n"
            "func.def @generator(%seed: i32) -> (i32) {\n"
            "  func.return %seed : i32\n"
            "}\n"
            "check.scenario @scenario {\n"
            "  check.trial[1](%trial: index, %entropy: check.entropy) {\n"
            "    %seed = check.literal value(1) : i32\n"
            "    %input = check.generate<@generator>(%seed) : (i32) -> (i32)\n"
            "    %shared = check.generate<@subject>(%input) : (i32) -> (i32)\n"
            "    check.compare<@subject, @oracle>(%shared) : (i32) -> "
            "[actual(%actual: i32), expected(%expected: i32)] {\n"
            "      check.expect.equal actual(%actual) expected(%expected) : i32\n"
            "    }\n"
            "  }\n"
            "  check.return\n"
            "}\n"
        )
        data = _section_payload(
            write_module(module, op_decls=(*ALL_FUNC_OPS, *ALL_CHECK_OPS)),
            SECTION_SYMBOL_REFERENCES,
        )
        offset = 0
        symbol_count, offset = decode_varint(data, offset)
        dependency_count, offset = decode_varint(data, offset)
        template_demand_count, offset = decode_varint(data, offset)
        module_dependency_count, offset = decode_varint(data, offset)
        assert (symbol_count, dependency_count, template_demand_count) == (4, 4, 0)
        assert module_dependency_count == 0

        roles_by_target: set[tuple[int, int]] = set()
        for _ in range(symbol_count):
            row_dependency_count, offset = decode_varint(data, offset)
            for _ in range(row_dependency_count):
                _source_root, offset = decode_varint(data, offset)
                target_symbol, offset = decode_varint(data, offset)
                contract, offset = decode_varint(data, offset)
                _interfaces, role = symbol_reference_dependency_contract_parts(contract)
                roles_by_target.add((target_symbol, role))
            row_template_demand_count, offset = decode_varint(data, offset)
            assert row_template_demand_count == 0

        assert roles_by_target == {(0, 0), (0, 2), (1, 2), (2, 2)}
        assert offset == len(data)

    def test_records_retain_contract_and_root_region_origins(self) -> None:
        module = _text_parser().parse(
            "test.record @config_dependency\n"
            "test.record @implementation_dependency\n"
            "template.decl @demo.contract() -> (index)\n"
            "test.split_func @split_root() {\n"
            "  test.symbol_array_attrs [@config_dependency] using []\n"
            "  test.yield\n"
            "} launch {\n"
            "  test.symbol_array_attrs [@implementation_dependency] using []\n"
            "  %result = template.apply<@demo.contract>() : () -> (index)\n"
            "  test.yield\n"
            "}\n"
        )
        data = _section_payload(write_module(module), SECTION_SYMBOL_REFERENCES)
        offset = 0
        symbol_count, offset = decode_varint(data, offset)
        dependency_count, offset = decode_varint(data, offset)
        template_demand_count, offset = decode_varint(data, offset)
        module_dependency_count, offset = decode_varint(data, offset)
        assert (symbol_count, dependency_count, template_demand_count) == (4, 3, 1)
        assert module_dependency_count == 0

        rows: list[tuple[list[tuple[int, int, int]], list[tuple[int, int]]]] = []
        for _ in range(symbol_count):
            row_dependency_count, offset = decode_varint(data, offset)
            dependencies = []
            for _ in range(row_dependency_count):
                source_root, offset = decode_varint(data, offset)
                target_symbol, offset = decode_varint(data, offset)
                target_interfaces, offset = decode_varint(data, offset)
                dependencies.append((source_root, target_symbol, target_interfaces))
            row_template_demand_count, offset = decode_varint(data, offset)
            template_demands = []
            for _ in range(row_template_demand_count):
                source_root, offset = decode_varint(data, offset)
                family_symbol, offset = decode_varint(data, offset)
                template_demands.append((source_root, family_symbol))
            rows.append((dependencies, template_demands))

        assert rows[:3] == [([], []), ([], []), ([], [])]
        assert rows[3] == (
            [
                (2, 2, SYMBOL_INTERFACE_BITS["template_family"]),
                (2, 1, SYMBOL_INTERFACE_BITS["record"]),
                (1, 0, SYMBOL_INTERFACE_BITS["record"]),
            ],
            [(2, 2)],
        )
        assert offset == len(data)


class TestModuleDirectory:
    def test_module_offset_valid(self) -> None:
        data = write_module(Module(name="test"))
        # Module directory is after the aligned header.
        # Read module_offset from directory entry.
        # Find the directory: it's right after the aligned header.
        producer_start = 16
        producer_end = data.index(0, producer_start)
        dir_start = (producer_end + 1 + 7) & ~7
        module_offset = struct.unpack_from("<Q", data, dir_start + 8)[0]
        assert module_offset > 0
        assert module_offset < len(data)

    def test_module_length_valid(self) -> None:
        data = write_module(Module(name="test"))
        producer_start = 16
        producer_end = data.index(0, producer_start)
        dir_start = (producer_end + 1 + 7) & ~7
        module_offset = struct.unpack_from("<Q", data, dir_start + 8)[0]
        module_length = struct.unpack_from("<Q", data, dir_start + 16)[0]
        assert module_offset + module_length == len(data)


# ============================================================================
# STRINGS section
# ============================================================================


class TestStringsSection:
    def test_empty_module_has_strings(self) -> None:
        """Even an empty module interns at least the module name."""
        data = write_module(Module(name="mymodule"))
        assert b"mymodule" in data

    def test_function_names_interned(self) -> None:
        module = _make_func_module(func_name="compute")
        data = write_module(module)
        assert b"compute" in data

    def test_op_names_interned(self) -> None:
        module = _make_func_module()
        data = write_module(module)
        assert b"test.yield" in data

    def test_value_names_interned(self) -> None:
        module = _make_func_module()
        data = write_module(module)
        assert b"arg0" in data


# ============================================================================
# TYPES section — every type variant
# ============================================================================


class TestTypesSection:
    def test_catalog_deduplicates_independent_shared_graphs(self) -> None:
        first = ShapedType(TypeKind.VECTOR, F32, (StaticDim(4),))
        second = ShapedType(TypeKind.VECTOR, F32, (StaticDim(4),))
        for _ in range(2048):
            first = FunctionType((first, first), (first,))
            second = FunctionType((second, second), (second,))
        context = NumberingContext()
        assert context.intern_type(first) == context.intern_type(second)
        assert len(context.type_list) == 1

    def _roundtrip_type(
        self,
        ir_type: Type,
        *,
        bindings: tuple[Type, ...] = (),
        type_defs: tuple[object, ...] | None = None,
        parameterized_attrs: tuple[object, ...] | None = None,
    ) -> None:
        """Round-trip a complete type with its declared leading SSA arguments."""
        from loom.format.bytecode.reader import read_module as read

        module = Module(name="test")
        all_arg_ids = [
            module.add_value(Value(name=f"binding{index}", type=binding))
            for index, binding in enumerate(bindings)
        ]
        vid = module.add_value(Value(name="v", type=ir_type))
        all_arg_ids.append(vid)
        yield_op = Operation(name="test.yield", operands=[vid])
        block = Block(arg_ids=all_arg_ids, ops=[yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))

        data = write_module(module)
        loaded = read(
            data,
            type_defs=type_defs,
            parameterized_attrs=parameterized_attrs,
        )
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        # The value under test is the last block arg.
        arg_id = loaded_op.regions[0].blocks[0].arg_ids[-1]
        loaded_type = loaded.values[arg_id].type
        assert loaded_type == ir_type, f"Type mismatch: {loaded_type} != {ir_type}"

    def test_scalar_f32(self) -> None:
        self._roundtrip_type(F32)

    def test_scalar_i32(self) -> None:
        self._roundtrip_type(I32)

    def test_scalar_i64(self) -> None:
        self._roundtrip_type(I64)

    def test_scalar_i8(self) -> None:
        self._roundtrip_type(I8)

    def test_scalar_index(self) -> None:
        self._roundtrip_type(INDEX)

    def test_scalar_bf16(self) -> None:
        self._roundtrip_type(BF16)

    def test_scalar_f8e4m3(self) -> None:
        self._roundtrip_type(ScalarType(ScalarTypeKind.F8E4M3))

    def test_scalar_f8e5m2(self) -> None:
        self._roundtrip_type(ScalarType(ScalarTypeKind.F8E5M2))

    def test_tile_0d(self) -> None:
        self._roundtrip_type(ShapedType(TypeKind.TILE, F32, ()))

    def test_tile_1d(self) -> None:
        self._roundtrip_type(ShapedType(TypeKind.TILE, F32, (StaticDim(4),)))

    def test_tile_2d(self) -> None:
        self._roundtrip_type(
            ShapedType(TypeKind.TILE, F32, (StaticDim(4), StaticDim(8)))
        )

    def test_tile_3d(self) -> None:
        self._roundtrip_type(
            ShapedType(TypeKind.TILE, I32, (StaticDim(2), StaticDim(3), StaticDim(4)))
        )

    def test_tile_dynamic(self) -> None:
        self._roundtrip_type(
            ShapedType(TypeKind.TILE, F32, (DynamicDim(0), StaticDim(4))),
            bindings=(INDEX,),
        )

    def test_tile_all_dynamic(self) -> None:
        self._roundtrip_type(
            ShapedType(TypeKind.TILE, F32, (DynamicDim(0), DynamicDim(1))),
            bindings=(INDEX, INDEX),
        )

    def test_dynamic_dim_missing_binding_raises(self) -> None:
        """A dynamic dimension must identify its defining SSA value."""
        module = Module(name="test")
        vid = module.add_value(
            Value(name="v", type=ShapedType(TypeKind.TILE, F32, (DynamicDim(),)))
        )
        yield_op = Operation(name="test.yield", operands=[vid])
        block = Block(arg_ids=[vid], ops=[yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        with pytest.raises(ValueError, match="dynamic dimension has no SSA binding"):
            write_module(module)

    def test_placeholder_type_fails_loudly(self) -> None:
        """Placeholder types are parser-internal and must not reach bytecode."""
        module = Module(name="test")
        vid = module.add_value(Value(name="v", type=PlaceholderType()))
        yield_op = Operation(name="test.yield", operands=[vid])
        block = Block(arg_ids=[vid], ops=[yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        with pytest.raises(ValueError, match="unsupported bytecode type"):
            write_module(module)

    def test_unavailable_operand_fails_loudly(self) -> None:
        """Function-local operands must reference values defined in scope."""
        module = Module(name="test")
        stray_id = module.add_value(Value(name="stray", type=F32))
        yield_op = Operation(name="test.yield", operands=[stray_id])
        block = Block(ops=[yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        with pytest.raises(ValueError, match="operation operand references value"):
            write_module(module)

    def test_tensor_1d(self) -> None:
        self._roundtrip_type(ShapedType(TypeKind.TENSOR, I8, (StaticDim(256),)))

    def test_vector_1d(self) -> None:
        self._roundtrip_type(ShapedType(TypeKind.VECTOR, F32, (StaticDim(16),)))

    def test_vector_zero_extent(self) -> None:
        self._roundtrip_type(ShapedType(TypeKind.VECTOR, F32, (StaticDim(0),)))

    def test_vector_dynamic(self) -> None:
        self._roundtrip_type(
            ShapedType(TypeKind.VECTOR, I32, (DynamicDim(0),)), bindings=(INDEX,)
        )

    def test_view_1d(self) -> None:
        self._roundtrip_type(ShapedType(TypeKind.VIEW, I8, (StaticDim(256),)))

    def test_view_with_layout(self) -> None:
        layout = EncodingInstance(name="strided", params=(("stride", 64),))
        self._roundtrip_type(
            ShapedType(TypeKind.VIEW, F32, (StaticDim(256),), encoding=layout)
        )

    def test_view_with_dynamic_layout(self) -> None:
        self._roundtrip_type(
            ShapedType(
                TypeKind.VIEW,
                F32,
                (StaticDim(256),),
                encoding=DynamicEncoding(0),
            ),
            bindings=(ENCODING_LAYOUT_TYPE,),
        )

    def test_storage_workgroup(self) -> None:
        self._roundtrip_type(StorageType(StorageSpace.WORKGROUP))

    def test_tensor_large_dim(self) -> None:
        self._roundtrip_type(ShapedType(TypeKind.TENSOR, F32, (StaticDim(1048576),)))

    def test_tile_with_encoding(self) -> None:
        enc = EncodingInstance(name="q8_0", params=(("block", 32),))
        self._roundtrip_type(
            ShapedType(TypeKind.TILE, I8, (StaticDim(256),), encoding=enc)
        )

    def test_tile_with_encoding_no_params(self) -> None:
        enc = EncodingInstance(name="dense")
        self._roundtrip_type(
            ShapedType(TypeKind.TILE, F32, (StaticDim(4),), encoding=enc)
        )

    def test_function_type(self) -> None:
        self._roundtrip_type(FunctionType((F32, I32), (F32,)))

    def test_function_type_empty(self) -> None:
        self._roundtrip_type(FunctionType((), ()))

    def test_dialect_type_opaque(self) -> None:
        self._roundtrip_type(DialectType("hal.buffer"))

    def test_dialect_type_parameterized(self) -> None:
        self._roundtrip_type(DialectType("test.ref", (DialectType("hal.buffer"),)))

    def test_dialect_type_nested(self) -> None:
        inner = DialectType("test.list", (I32,))
        self._roundtrip_type(DialectType("test.ref", (inner,)))

    def test_descriptor_backed_types(self) -> None:
        types = (
            test_scope_type(scope="subgroup"),
            test_matrix_type(element_type=BF16, scope="workgroup", rows=16),
            test_array_type(element_type=BF16),
            test_array_type(element_type=BF16, alignment=32),
        )
        for ir_type in types:
            self._roundtrip_type(ir_type, type_defs=ALL_TEST_TYPES)

        tile = test_tile_attr(width=8)
        self._roundtrip_type(
            test_variant_set_type(
                values=[tile, test_options_attr(mode="fast"), tile],
                alternatives=[],
            ),
            type_defs=ALL_TEST_TYPES,
            parameterized_attrs=ALL_TEST_PARAMETERIZED_ATTRS,
        )

    def test_register_type(self) -> None:
        self._roundtrip_type(_test_ptr_register_type(4))

    def test_register_scalar_value_type(self) -> None:
        self._roundtrip_type(_test_ptr_register_type(value_type=I32))

    def test_register_vector_value_type(self) -> None:
        vector_type = ShapedType(TypeKind.VECTOR, I32, (StaticDim(4),))
        self._roundtrip_type(_test_ptr_register_type(4, vector_type))

    def test_register_dialect_value_type(self) -> None:
        dialect_type = DialectType("test.ref", (I32,))
        self._roundtrip_type(_test_ptr_register_type(value_type=dialect_type))

    def test_pool(self) -> None:
        self._roundtrip_type(PoolType())

    def test_group_static(self) -> None:
        self._roundtrip_type(GroupType((StaticDim(8),)))

    def test_group_static_overflow_dimensions(self) -> None:
        self._roundtrip_type(GroupType((StaticDim(2), StaticDim(2), StaticDim(2))))

    def test_group_dynamic(self) -> None:
        self._roundtrip_type(
            GroupType((DynamicDim(0), StaticDim(4))), bindings=(INDEX,)
        )

    def test_buffer_type(self) -> None:
        self._roundtrip_type(BUFFER_TYPE)

    def test_encoding_type(self) -> None:
        from loom.ir import ENCODING_TYPE

        self._roundtrip_type(ENCODING_TYPE)

    def test_encoding_role_types(self) -> None:
        self._roundtrip_type(ENCODING_LAYOUT_TYPE)
        self._roundtrip_type(ENCODING_SCHEMA_TYPE)
        self._roundtrip_type(ENCODING_STORAGE_TYPE)
        self._roundtrip_type(ENCODING_TRANSFORM_TYPE)


# ============================================================================
# ENCODINGS section
# ============================================================================


class TestEncodingsSection:
    def test_empty_encodings(self) -> None:
        from loom.format.bytecode.reader import read_module as read

        module = _make_func_module()
        data = write_module(module)
        loaded = read(data)
        assert len(loaded.encodings) == 0

    def test_single_encoding(self) -> None:
        from loom.format.bytecode.reader import read_module as read

        enc = EncodingInstance(name="q8_0", params=(("block", 32),))
        module = Module(name="test")
        module.add_encoding(enc)
        enc_type = ShapedType(TypeKind.TILE, I8, (StaticDim(256),), encoding=enc)
        vid = module.add_value(Value(name="v", type=enc_type))
        yield_op = Operation(name="test.yield", operands=[vid])
        block = Block(arg_ids=[vid], ops=[yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        data = write_module(module)
        loaded = read(data)
        assert len(loaded.encodings) >= 1
        assert loaded.encodings[0].name == "q8_0"
        assert loaded.encodings[0].params == (("block", 32),)

    def test_multiple_encoding_families(self) -> None:
        from loom.format.bytecode.reader import read_module as read

        enc1 = EncodingInstance(name="q8_0")
        enc2 = EncodingInstance(name="q6_k")
        module = Module(name="test")
        module.add_encoding(enc1)
        module.add_encoding(enc2)
        t1 = ShapedType(TypeKind.TILE, I8, (StaticDim(256),), encoding=enc1)
        t2 = ShapedType(TypeKind.TILE, I8, (StaticDim(256),), encoding=enc2)
        v1 = module.add_value(Value(name="a", type=t1))
        v2 = module.add_value(Value(name="b", type=t2))
        yield_op = Operation(name="test.yield", operands=[v1, v2])
        block = Block(arg_ids=[v1, v2], ops=[yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        data = write_module(module)
        loaded = read(data)
        names = {e.name for e in loaded.encodings}
        assert "q8_0" in names
        assert "q6_k" in names

    def test_encoding_integer_param_roundtrip(self) -> None:
        """Integer params (block=32) round-trip through structured I64 encoding."""
        from loom.format.bytecode.reader import read_module as read

        enc = EncodingInstance(name="q8_0", params=(("block", 32),))
        module = Module(name="test")
        module.add_encoding(enc)
        t = ShapedType(TypeKind.TILE, I8, (StaticDim(256),), encoding=enc)
        v = module.add_value(Value(name="v", type=t))
        block = Block(arg_ids=[v], ops=[Operation(name="test.yield", operands=[v])])
        module.add_symbol(
            Symbol(
                name="f",
                kind=SymbolKind.FUNC_DEF,
                op=Operation(
                    name="func.def",
                    attributes={"callee": "f"},
                    regions=[Region(blocks=[block])],
                ),
            )
        )
        data = write_module(module)
        loaded = read(data)
        assert loaded.encodings[0].params == (("block", 32),)

    def test_encoding_string_param_roundtrip(self) -> None:
        """String params (layout=nchw) round-trip through structured STRING encoding."""
        from loom.format.bytecode.reader import read_module as read

        enc = EncodingInstance(name="dense", params=(("layout", "nchw"),))
        module = Module(name="test")
        module.add_encoding(enc)
        t = ShapedType(TypeKind.TILE, F32, (StaticDim(4), StaticDim(4)), encoding=enc)
        v = module.add_value(Value(name="v", type=t))
        block = Block(arg_ids=[v], ops=[Operation(name="test.yield", operands=[v])])
        module.add_symbol(
            Symbol(
                name="f",
                kind=SymbolKind.FUNC_DEF,
                op=Operation(
                    name="func.def",
                    attributes={"callee": "f"},
                    regions=[Region(blocks=[block])],
                ),
            )
        )
        data = write_module(module)
        loaded = read(data)
        assert loaded.encodings[0].params == (("layout", "nchw"),)

    def test_encoding_multiple_params_roundtrip(self) -> None:
        """Multiple params round-trip with correct names and values."""
        from loom.format.bytecode.reader import read_module as read

        enc = EncodingInstance(
            name="q4_k",
            params=(("block", 32), ("group_size", 128)),
        )
        module = Module(name="test")
        module.add_encoding(enc)
        t = ShapedType(TypeKind.TILE, I8, (StaticDim(512),), encoding=enc)
        v = module.add_value(Value(name="v", type=t))
        block = Block(arg_ids=[v], ops=[Operation(name="test.yield", operands=[v])])
        module.add_symbol(
            Symbol(
                name="f",
                kind=SymbolKind.FUNC_DEF,
                op=Operation(
                    name="func.def",
                    attributes={"callee": "f"},
                    regions=[Region(blocks=[block])],
                ),
            )
        )
        data = write_module(module)
        loaded = read(data)
        assert loaded.encodings[0].params == (("block", 32), ("group_size", 128))

    def test_encoding_with_alias_roundtrip(self) -> None:
        """Encoding alias round-trips correctly."""
        from loom.format.bytecode.reader import read_module as read

        enc = EncodingInstance(
            name="q8_0",
            alias="enc",
            params=(("block", 32),),
        )
        module = Module(name="test")
        module.add_encoding(enc)
        t = ShapedType(TypeKind.TILE, I8, (StaticDim(128),), encoding=enc)
        v = module.add_value(Value(name="v", type=t))
        block = Block(arg_ids=[v], ops=[Operation(name="test.yield", operands=[v])])
        module.add_symbol(
            Symbol(
                name="f",
                kind=SymbolKind.FUNC_DEF,
                op=Operation(
                    name="func.def",
                    attributes={"callee": "f"},
                    regions=[Region(blocks=[block])],
                ),
            )
        )
        data = write_module(module)
        loaded = read(data)
        assert loaded.encodings[0].alias == "enc"
        assert loaded.encodings[0].name == "q8_0"
        assert loaded.encodings[0].params == (("block", 32),)

    def test_encoding_no_params_roundtrip(self) -> None:
        """Encoding with zero params round-trips correctly."""
        from loom.format.bytecode.reader import read_module as read

        enc = EncodingInstance(name="dense")
        module = Module(name="test")
        module.add_encoding(enc)
        t = ShapedType(TypeKind.TILE, F32, (StaticDim(4),), encoding=enc)
        v = module.add_value(Value(name="v", type=t))
        block = Block(arg_ids=[v], ops=[Operation(name="test.yield", operands=[v])])
        module.add_symbol(
            Symbol(
                name="f",
                kind=SymbolKind.FUNC_DEF,
                op=Operation(
                    name="func.def",
                    attributes={"callee": "f"},
                    regions=[Region(blocks=[block])],
                ),
            )
        )
        data = write_module(module)
        loaded = read(data)
        assert loaded.encodings[0].name == "dense"
        assert loaded.encodings[0].params == ()


# ============================================================================
# OPS section
# ============================================================================


class TestOpsSection:
    def test_op_names_in_bytecode(self) -> None:
        module = _make_func_module()
        data = write_module(module)
        assert b"test.yield" in data

    def test_multiple_op_kinds(self) -> None:
        module = Module(name="test")
        x = module.add_value(Value(name="x", type=F32))
        r = module.add_value(Value(name="r", type=F32))
        neg = Operation(name="test.neg", operands=[x], results=[r])
        yield_op = Operation(name="test.yield", operands=[r])
        block = Block(arg_ids=[x], ops=[neg, yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        data = write_module(module)
        assert b"test.neg" in data
        assert b"test.yield" in data


# ============================================================================
# IR section — attribute values
# ============================================================================


class TestAttributeValues:
    def _roundtrip_attr(self, key: str, value: object) -> object:
        """Write an op with an attribute, read back, verify."""
        from loom.format.bytecode.reader import read_module as read

        module = Module(name="test")
        x = module.add_value(Value(name="x", type=F32))
        op = Operation(name="test.constant", results=[], attributes={key: value})
        yield_op = Operation(name="test.yield", operands=[x])
        block = Block(arg_ids=[x], ops=[op, yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        data = write_module(module)
        loaded = read(data)
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        assert loaded_op.regions
        target_op = loaded_op.regions[0].blocks[0].ops[0]
        return target_op.attributes.get(key)

    def test_i64_positive(self) -> None:
        assert self._roundtrip_attr("val", 42) == 42

    def test_i64_negative(self) -> None:
        assert self._roundtrip_attr("val", -7) == -7

    def test_i64_zero(self) -> None:
        assert self._roundtrip_attr("val", 0) == 0

    def test_i64_large(self) -> None:
        assert self._roundtrip_attr("val", 2**40) == 2**40

    def test_f64(self) -> None:
        result = self._roundtrip_attr("val", 3.14)
        assert isinstance(result, float)
        assert abs(result - 3.14) < 1e-15

    def test_f64_negative(self) -> None:
        result = self._roundtrip_attr("val", -2.718)
        assert isinstance(result, float)
        assert abs(result - (-2.718)) < 1e-15

    def test_f64_zero(self) -> None:
        assert self._roundtrip_attr("val", 0.0) == 0.0

    def test_string_ascii(self) -> None:
        assert self._roundtrip_attr("label", "hello") == "hello"

    def test_string_empty(self) -> None:
        assert self._roundtrip_attr("label", "") == ""

    def test_bytes_empty(self) -> None:
        assert self._roundtrip_attr("payload", b"") == b""

    def test_bytes_payload(self) -> None:
        assert (
            self._roundtrip_attr("payload", b"\x00\x11\xfe\xff") == b"\x00\x11\xfe\xff"
        )

    def test_bool_true(self) -> None:
        assert self._roundtrip_attr("flag", True) is True

    def test_bool_false(self) -> None:
        assert self._roundtrip_attr("flag", False) is False

    def test_i64_array(self) -> None:
        assert self._roundtrip_attr("offsets", [0, 1, 2]) == [0, 1, 2]

    def test_i64_array_empty(self) -> None:
        assert self._roundtrip_attr("offsets", []) == []

    def test_i64_array_with_sentinel(self) -> None:
        sentinel = -(2**63)
        assert self._roundtrip_attr("offsets", [0, sentinel]) == [0, sentinel]

    def test_i64_array_negative(self) -> None:
        assert self._roundtrip_attr("vals", [-1, -2, -3]) == [-1, -2, -3]


# ============================================================================
# IR section — op patterns (round-trip)
# ============================================================================


class TestOpPatterns:
    """Round-trip every op pattern through bytecode."""

    def _roundtrip_ops(self, module: Module) -> Module:
        from loom.format.bytecode.reader import read_module as read

        data = write_module(module)
        return read(data)

    def test_unsupported_region_source_flags_are_rejected(self) -> None:
        module = _make_func_module()
        func_op = module.symbols[0].op
        assert func_op is not None
        func_op.regions[0].source_flags = 1 << 1

        with pytest.raises(ValueError, match="unsupported source flag bits"):
            write_module(module)

    def test_binary_op(self) -> None:
        module = Module(name="test")
        a = module.add_value(Value(name="a", type=I32))
        b = module.add_value(Value(name="b", type=I32))
        r = module.add_value(Value(name="r", type=I32))
        add = Operation(name="test.addi", operands=[a, b], results=[r])
        yield_op = Operation(name="test.yield", operands=[r])
        block = Block(arg_ids=[a, b], ops=[add, yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        loaded = self._roundtrip_ops(module)
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        assert loaded_op.regions
        add_op = loaded_op.regions[0].blocks[0].ops[0]
        assert add_op.name == "test.addi"
        assert len(add_op.operands) == 2
        assert len(add_op.results) == 1

    def test_segmented_operands(self) -> None:
        module = Module(name="test")
        root = module.add_value(Value(name="root", type=I32))
        guard = module.add_value(Value(name="guard", type=I32))
        lhs = module.add_value(Value(name="lhs", type=I32))
        rhs = module.add_value(Value(name="rhs", type=I32))
        result = module.add_value(Value(name="result", type=I32))
        segmented = Operation(
            name="test.segmented",
            operands=[root, guard, lhs, rhs],
            operand_segment_counts=(1, 1, 1, 1),
            results=[result],
        )
        yield_op = Operation(name="test.yield", operands=[result])
        block = Block(arg_ids=[root, guard, lhs, rhs], ops=[segmented, yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))

        loaded = self._roundtrip_ops(module)
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        segmented_op = loaded_op.regions[0].blocks[0].ops[0]
        assert segmented_op.name == "test.segmented"
        assert segmented_op.operand_segment_counts == (1, 1, 1, 1)
        assert len(segmented_op.operands) == 4

    def test_tied_result(self) -> None:
        tile_t = ShapedType(TypeKind.TILE, F32, (StaticDim(4),))
        tensor_t = ShapedType(TypeKind.TENSOR, F32, (StaticDim(4),))
        module = Module(name="test")
        tile = module.add_value(Value(name="tile", type=tile_t))
        tensor = module.add_value(Value(name="tensor", type=tensor_t))
        result = module.add_value(Value(name="r", type=tensor_t))
        update = Operation(
            name="test.update",
            operands=[tile, tensor],
            results=[result],
            tied_results=[TiedResult(result_index=0, operand_index=1)],
        )
        yield_op = Operation(name="test.yield", operands=[result])
        block = Block(arg_ids=[tile, tensor], ops=[update, yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        loaded = self._roundtrip_ops(module)
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        assert loaded_op.regions
        update_op = loaded_op.regions[0].blocks[0].ops[0]
        assert len(update_op.tied_results) == 1
        assert update_op.tied_results[0].result_index == 0
        assert update_op.tied_results[0].operand_index == 1

    def test_result_dim_reference_roundtrip(self) -> None:
        """Result dim referencing another result survives bytecode round-trip."""
        module = Module(name="test")
        width_id = module.add_value(Value(name="width", type=INDEX))
        input_id = module.add_value(
            Value(
                name="input",
                type=ShapedType(TypeKind.TENSOR, F32, (DynamicDim(width_id),)),
            )
        )
        # Create length first so we can reference it in output's dim.
        length_id = module.add_value(Value(name="length", type=INDEX))
        # Result 0: tensor<[%length]xf32> — dim references length directly.
        output_id = module.add_value(
            Value(
                name="output",
                type=ShapedType(TypeKind.TENSOR, F32, (DynamicDim(length_id),)),
            )
        )
        deflate_op = Operation(
            name="test.deflate",
            operands=[input_id],
            results=[output_id, length_id],
        )
        yield_op = Operation(name="test.yield", operands=[output_id])
        block = Block(arg_ids=[width_id, input_id], ops=[deflate_op, yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        loaded = self._roundtrip_ops(module)
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        assert loaded_op.regions
        deflate = loaded_op.regions[0].blocks[0].ops[0]
        assert deflate.name == "test.deflate"
        assert len(deflate.results) == 2
        # Check the output value's dim binding references the loaded length.
        output_value = loaded.values[deflate.results[0]]
        length_value_id = deflate.results[1]
        assert output_value.type.dims == (DynamicDim(length_value_id),)

    def test_nested_region(self) -> None:
        module = Module(name="test")
        x = module.add_value(Value(name="x", type=F32))
        e = module.add_value(Value(name="e", type=F32))
        neg = Operation(name="test.neg", operands=[e], results=[e])
        inner_yield = Operation(name="test.yield", operands=[e])
        inner_block = Block(arg_ids=[e], ops=[neg, inner_yield])
        inner_region = Region(blocks=[inner_block])
        map_result = module.add_value(Value(name="r", type=F32))
        map_op = Operation(
            name="test.map", operands=[x], results=[map_result], regions=[inner_region]
        )
        yield_op = Operation(name="test.yield", operands=[map_result])
        block = Block(arg_ids=[x], ops=[map_op, yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        loaded = self._roundtrip_ops(module)
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        assert loaded_op.regions
        map_loaded = loaded_op.regions[0].blocks[0].ops[0]
        assert map_loaded.name == "test.map"
        assert len(map_loaded.regions) == 1
        assert len(map_loaded.regions[0].blocks) == 1
        assert len(map_loaded.regions[0].blocks[0].ops) == 2

    def test_successor_reference(self) -> None:
        module = Module(name="test")
        exit_block = Block(label="exit", ops=[Operation(name="test.yield")])
        entry_block = Block(
            label="entry",
            ops=[Operation(name="test.br", successors=[exit_block])],
        )
        body = Region(blocks=[entry_block, exit_block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        loaded = self._roundtrip_ops(module)
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        assert loaded_op.regions
        loaded_body = loaded_op.regions[0]
        assert len(loaded_body.blocks) == 2
        branch = loaded_body.blocks[0].ops[0]
        assert branch.name == "test.br"
        assert branch.successors == [loaded_body.blocks[1]]
        assert branch.successors[0].label == "exit"

    def test_no_results_op(self) -> None:
        module = Module(name="test")
        a = module.add_value(Value(name="a", type=F32))
        b = module.add_value(Value(name="b", type=I32))
        yield_op = Operation(name="test.yield", operands=[a, b])
        block = Block(arg_ids=[a, b], ops=[yield_op])
        body = Region(blocks=[block])
        func_op = Operation(name="func.def", attributes={"callee": "f"}, regions=[body])
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))
        loaded = self._roundtrip_ops(module)
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        assert loaded_op.regions
        yield_loaded = loaded_op.regions[0].blocks[0].ops[0]
        assert yield_loaded.name == "test.yield"
        assert len(yield_loaded.operands) == 2
        assert len(yield_loaded.results) == 0

    def test_declaration_no_body(self) -> None:
        module = _make_func_module(is_declaration=True)
        from loom.format.bytecode.reader import read_module as read

        loaded = read(write_module(module))
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        assert not loaded_op.regions

    def test_public_function(self) -> None:
        module = _make_func_module(is_public=True)
        from loom.format.bytecode.reader import read_module as read

        loaded = read(write_module(module))
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        assert loaded_op.attributes.get("visibility") == "public"

    def test_multiple_functions(self) -> None:
        from loom.format.bytecode.reader import read_module as read

        module = Module(name="test")
        for fn_name in ["f1", "f2", "f3"]:
            vid = module.add_value(Value(name=f"x_{fn_name}", type=F32))
            yield_op = Operation(name="test.yield", operands=[vid])
            block = Block(arg_ids=[vid], ops=[yield_op])
            body = Region(blocks=[block])
            func_op = Operation(
                name="func.def",
                attributes={"callee": fn_name},
                regions=[body],
            )
            module.add_symbol(
                Symbol(name=fn_name, kind=SymbolKind.FUNC_DEF, op=func_op)
            )
        loaded = read(write_module(module))
        assert len(loaded.symbols) == 3
        names = {s.name for s in loaded.symbols}
        assert names == {"f1", "f2", "f3"}


# ============================================================================
# Cross-format round-trip
# ============================================================================


class TestCrossFormatRoundTrip:
    """text → parse → IR → write bytecode → read bytecode → IR → print text."""

    def test_instance_flags_use_wire_byte_and_canonical_spellings(self) -> None:
        source = (
            "test.func @flagged() {\n"
            "  test.template_param_symbol_flags<@target, all|debug>\n"
            "  test.template_param_symbol_flags<@target, high|none>\n"
            "  test.template_param_symbol_flags<@target, none>\n"
            "  test.yield\n"
            "}\n"
            "test.record @target\n"
        )
        expected = (
            "test.func @flagged() {\n"
            "  test.template_param_symbol_flags<@target, debug|trace|high>\n"
            "  test.template_param_symbol_flags<@target, high>\n"
            "  test.template_param_symbol_flags<@target>\n"
            "  test.yield\n"
            "}\n"
            "\n"
            "test.record @target\n"
        )

        actual = _roundtrip_text_through_bytecode(source)
        assert actual == expected, actual

    def test_simple_function(self) -> None:
        text = (
            "func.def @negate(%input: f32) -> (f32) {\n"
            "  %neg0 = test.neg %input : f32\n"
            "  test.yield %neg0 : f32\n"
            "}\n"
        )

        loaded = _parse_write_read(text)
        assert len(loaded.symbols) == 1
        func_op = loaded.symbols[0].op
        assert func_op is not None
        assert func_op.attributes.get("callee") == "negate"
        assert func_op.regions
        assert len(func_op.regions[0].blocks[0].ops) == 2

    def test_retained_function_survives_bytecode(self) -> None:
        text = (
            "func.def retain @retained(%input: f32) -> (f32) {\n"
            "  func.return %input : f32\n"
            "}\n"
        )

        assert _roundtrip_text_through_bytecode(text) == text

    def test_optional_region_count_survives_bytecode(self) -> None:
        text = (
            "func.def @optional_region(%cond: i1) {\n"
            "  test.optional_region %cond {\n"
            "    test.yield\n"
            "  }\n"
            "  test.optional_region %cond {\n"
            "    test.yield\n"
            "  } else {\n"
            "    test.yield\n"
            "  }\n"
            "  func.return\n"
            "}\n"
        )
        assert _roundtrip_text_through_bytecode(text) == text

    def test_projected_func_regions_survive_bytecode(self) -> None:
        text = (
            "test.split_func @projected(%arg: i32, %other: index) {\n"
            "  test.use %arg : i32\n"
            "  test.use %other : index\n"
            "  test.yield\n"
            "} launch {\n"
            "  test.use %arg : i32\n"
            "  test.use %other : index\n"
            "  test.yield\n"
            "}\n"
        )
        loaded = _parse_write_read(text)
        op = loaded.symbols[0].op
        assert op is not None
        assert len(op.regions) == 2
        workload_arg_ids = op.regions[0].blocks[0].arg_ids
        body_arg_ids = op.regions[1].blocks[0].arg_ids
        assert len(body_arg_ids) == len(workload_arg_ids) == 2
        assert body_arg_ids[0] != workload_arg_ids[0]
        assert loaded.values[body_arg_ids[0]].name == "arg"
        assert loaded.values[workload_arg_ids[0]].name == "arg"
        assert _roundtrip_text_through_bytecode(text) == text

    def test_enum_arrays_survive_bytecode_with_presence_and_order(self) -> None:
        text = (
            "test.func @enum_arrays() {\n"
            "  test.enum_array_attrs [low, high, low] "
            "using [middle, <42>, middle]\n"
            "  test.enum_array_attrs [] using []\n"
            "  test.enum_array_attrs []\n"
            "  test.yield\n"
            "}\n"
        )
        loaded = _parse_write_read(text)
        func_op = loaded.symbols[0].op
        assert func_op is not None
        body_ops = func_op.regions[0].blocks[0].ops
        assert body_ops[0].attributes["required_values"] == EnumArrayAttr([1, 255, 1])
        assert body_ops[0].attributes["optional_values"] == EnumArrayAttr([7, 42, 7])
        assert body_ops[1].attributes["optional_values"] == EnumArrayAttr()
        assert "optional_values" not in body_ops[2].attributes
        assert _roundtrip_text_through_bytecode(text) == text

    def test_string_arrays_survive_bytecode_with_presence_and_order(self) -> None:
        text = (
            "test.func @string_arrays() {\n"
            '  test.string_array_attrs ["gfx12-generic", "gfx1250", '
            '"gfx12-generic"] using [] '
            '{fallbacks = ["gfx11-generic", "gfx12-generic"]}\n'
            '  test.string_array_attrs ["gfx1250"]\n'
            "  test.yield\n"
            "}\n"
        )
        loaded = _parse_write_read(text)
        function = loaded.symbols[0].op
        assert function is not None
        first, second, _yield = function.regions[0].blocks[0].ops
        assert first.attributes["required_values"] == StringArrayAttr(
            ["gfx12-generic", "gfx1250", "gfx12-generic"]
        )
        assert first.attributes["optional_values"] == StringArrayAttr()
        assert first.attributes["dict"]["fallbacks"] == StringArrayAttr(
            ["gfx11-generic", "gfx12-generic"]
        )
        assert "optional_values" not in second.attributes
        assert _roundtrip_text_through_bytecode(text) == text

    def test_f64_arrays_survive_bytecode_with_exact_bits_and_presence(self) -> None:
        text = (
            "test.func @f64_arrays() {\n"
            "  test.f64_array_attrs [1.0, -0.0, 1.0] using [] "
            "{fallbacks = [2.0, 3.0]}\n"
            "  test.f64_array_attrs [2.0]\n"
            "  test.yield\n"
            "}\n"
        )
        loaded = _parse_write_read(text)
        function = loaded.symbols[0].op
        assert function is not None
        first, second, _yield = function.regions[0].blocks[0].ops
        assert first.attributes["required_values"] == FloatArrayAttr([1.0, -0.0, 1.0])
        assert first.attributes["optional_values"] == FloatArrayAttr()
        assert first.attributes["dict"]["fallbacks"] == FloatArrayAttr([2.0, 3.0])
        assert "optional_values" not in second.attributes
        assert _roundtrip_text_through_bytecode(text) == text

    def test_signed_enum_sets_survive_bytecode_with_presence(self) -> None:
        text = (
            "test.func @signed_enum_sets() {\n"
            "  test.signed_enum_set_attrs [low, -middle, high] using []\n"
            "  test.signed_enum_set_attrs [] using [-high]\n"
            "  test.signed_enum_set_attrs []\n"
            "  test.yield\n"
            "}\n"
        )
        loaded = _parse_write_read(text)
        func_op = loaded.symbols[0].op
        assert func_op is not None
        body_ops = func_op.regions[0].blocks[0].ops
        assert body_ops[0].attributes["required_features"] == SignedEnumSetAttr(
            [1, 255], [7]
        )
        assert body_ops[0].attributes["optional_features"] == SignedEnumSetAttr()
        assert body_ops[1].attributes["required_features"] == SignedEnumSetAttr()
        assert body_ops[1].attributes["optional_features"] == SignedEnumSetAttr(
            [], [255]
        )
        assert "optional_features" not in body_ops[2].attributes
        assert _roundtrip_text_through_bytecode(text) == text

    def test_symbol_arrays_survive_bytecode_with_presence_and_order(self) -> None:
        text = (
            "test.func @symbol_arrays() {\n"
            "  test.symbol_array_attrs [@b, @a, @b] using [@a]\n"
            "  test.symbol_array_attrs [] using []\n"
            "  test.symbol_array_attrs []\n"
            "  test.yield\n"
            "}\n"
            "\n"
            "test.record @a\n"
            "\n"
            "test.record @b\n"
        )

        loaded = _parse_write_read(text)
        function = next(
            symbol.op for symbol in loaded.symbols if symbol.name == "symbol_arrays"
        )
        assert function is not None
        body_ops = function.regions[0].blocks[0].ops
        assert body_ops[0].attributes["dependencies"] == SymbolNameArray(
            [SymbolName("b"), SymbolName("a"), SymbolName("b")]
        )
        assert body_ops[0].attributes["available"] == SymbolNameArray([SymbolName("a")])
        assert body_ops[1].attributes["available"] == SymbolNameArray()
        assert "available" not in body_ops[2].attributes
        roundtrip_text = _roundtrip_text_through_bytecode(text)
        assert roundtrip_text == text, roundtrip_text

    def test_symbol_sets_survive_bytecode_in_canonical_order(self) -> None:
        text = (
            "test.func @symbol_sets() {\n"
            "  test.symbol_set_attrs [@zeta, @alpha]\n"
            "  test.symbol_set_attrs []\n"
            "  test.yield\n"
            "}\n"
            "\n"
            "test.record @alpha\n"
            "\n"
            "test.record @zeta\n"
        )
        expected = text.replace("[@zeta, @alpha]", "[@alpha, @zeta]")

        loaded = _parse_write_read(text)
        function = next(
            symbol.op for symbol in loaded.symbols if symbol.name == "symbol_sets"
        )
        assert function is not None
        body_ops = function.regions[0].blocks[0].ops
        assert body_ops[0].attributes["symbols"] == SymbolNameSet(
            [SymbolName("alpha"), SymbolName("zeta")]
        )
        assert body_ops[1].attributes["symbols"] == SymbolNameSet()
        assert _roundtrip_text_through_bytecode(text) == expected

    def test_parameterized_attrs_survive_bytecode_with_named_slots(self) -> None:
        text = (
            "test.func @parameterized() {\n"
            "  test.parameterized_attr "
            "#test.options<mode = fast, scopes = [subgroup, <254>], "
            "element_type = bf16, tile = #test.tile<width = 16>>\n"
            "  test.parameterized_attr "
            "#test.options<mode = precise, scopes = []>\n"
            "  test.parameterized_attr #test.options<mode = fast>\n"
            "  test.yield\n"
            "}\n"
        )
        loaded = _parse_write_read(text)
        function = next(
            symbol.op for symbol in loaded.symbols if symbol.name == "parameterized"
        )
        assert function is not None
        body_ops = function.regions[0].blocks[0].ops
        first = body_ops[0].attributes["options"]
        present_empty = body_ops[1].attributes["options"]
        absent = body_ops[2].attributes["options"]
        assert isinstance(first, ParameterizedAttr)
        assert first.family_name == "test.options"
        assert first.get("mode") == 1
        assert first.get("scopes") == EnumArrayAttr([2, 254])
        assert first.get("element_type") == BF16
        assert isinstance(first.get("tile"), ParameterizedAttr)
        assert first.get("tile").get("width") == 16
        assert present_empty.has("scopes")
        assert present_empty.get("scopes") == EnumArrayAttr()
        assert not absent.has("scopes")
        assert _roundtrip_text_through_bytecode(text) == text

    def test_parameterized_attr_arrays_survive_bytecode(self) -> None:
        text = (
            "test.func @parameterized_arrays() {\n"
            "  test.parameterized_attr_array "
            "[#test.tile<width = 8>, #test.options<mode = fast>, "
            "#test.tile<width = 8>, "
            "#test.feature_set<[low, -middle, high]>] "
            "using [#test.tile<width = 4>]\n"
            "  test.parameterized_attr_array [] using []\n"
            "  test.parameterized_attr_array []\n"
            "  test.parameterized_attr "
            "#test.options<mode = precise, "
            "tiles = [#test.tile<width = 16>]>\n"
            "  test.yield\n"
            "}\n"
        )

        loaded = _parse_write_read(text)
        function = next(
            symbol.op
            for symbol in loaded.symbols
            if symbol.name == "parameterized_arrays"
        )
        assert function is not None
        body_ops = function.regions[0].blocks[0].ops
        values = body_ops[0].attributes["values"]
        assert isinstance(values, ParameterizedAttrArray)
        assert tuple(value.family_name for value in values) == (
            "test.tile",
            "test.options",
            "test.tile",
            "test.feature_set",
        )
        assert values.values[0] == values.values[2]
        assert values.values[3].get("features") == SignedEnumSetAttr([1, 255], [7])
        assert body_ops[0].attributes["tiles"] == ParameterizedAttrArray(
            [test_tile_attr(width=4)]
        )
        assert body_ops[1].attributes["tiles"] == ParameterizedAttrArray()
        assert "tiles" not in body_ops[2].attributes
        nested = body_ops[3].attributes["options"]
        assert nested.get("tiles") == ParameterizedAttrArray([test_tile_attr(width=16)])
        assert _roundtrip_text_through_bytecode(text) == text

    def test_compact_parameterized_attr_survives_named_slot_bytecode(self) -> None:
        text = (
            "test.func @compact() {\n"
            "  test.compact_parameterized_attr "
            '#test.compact<64, label = "wave">\n'
            "  test.yield\n"
            "}\n"
        )
        loaded = _parse_write_read(text)
        function = next(
            symbol.op for symbol in loaded.symbols if symbol.name == "compact"
        )
        assert function is not None
        compact = function.regions[0].blocks[0].ops[0].attributes["value"]
        assert isinstance(compact, ParameterizedAttr)
        assert compact.slots == ("wave", 64)
        assert _roundtrip_text_through_bytecode(text) == text

    def test_empty_optional_aggregates_survive_bytecode(self) -> None:
        text = (
            "test.func @empty_predicates() where [] {\n"
            "  test.enum_array_attrs [] {}\n"
            "  test.yield\n"
            "}\n"
        )

        loaded = _parse_write_read(text)
        function = loaded.symbols[0].op
        assert function is not None
        assert loaded.symbols[0].flags == 0
        assert function.attributes["predicates"] == PredicateListAttr()
        enum_op = function.regions[0].blocks[0].ops[0]
        assert len(enum_op.attributes["dict"]) == 0
        assert _roundtrip_text_through_bytecode(text) == text

    def test_enum_array_in_generic_dict_is_rejected(self) -> None:
        module = Module(name="test")
        operation = Operation(
            name="test.attrs",
            attributes={"dict": {"modes": EnumArrayAttr([1, 7])}},
        )
        body = Region(blocks=[Block(ops=[operation, Operation(name="test.yield")])])
        function = Operation(
            name="test.func",
            attributes={"callee": "f"},
            regions=[body],
        )
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=function))

        with pytest.raises(ValueError, match="descriptor-backed field"):
            write_module(module)

    def test_symbol_array_in_generic_dict_is_rejected(self) -> None:
        module = Module(name="test")
        operation = Operation(
            name="test.attrs",
            attributes={"dict": {"symbols": SymbolNameArray([SymbolName("record")])}},
        )
        body = Region(blocks=[Block(ops=[operation, Operation(name="test.yield")])])
        function = Operation(
            name="test.func",
            attributes={"callee": "f"},
            regions=[body],
        )
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=function))

        with pytest.raises(ValueError, match="descriptor-backed field"):
            write_module(module)

    def test_symbol_set_in_generic_dict_is_rejected(self) -> None:
        module = Module(name="test")
        operation = Operation(
            name="test.attrs",
            attributes={"dict": {"symbols": SymbolNameSet([SymbolName("record")])}},
        )
        body = Region(blocks=[Block(ops=[operation, Operation(name="test.yield")])])
        function = Operation(
            name="test.func",
            attributes={"callee": "f"},
            regions=[body],
        )
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=function))

        with pytest.raises(ValueError, match="descriptor-backed field"):
            write_module(module)

    def test_parameterized_attr_array_in_generic_dict_is_rejected(self) -> None:
        module = Module(name="test")
        operation = Operation(
            name="test.attrs",
            attributes={
                "dict": {"values": ParameterizedAttrArray([test_tile_attr(width=8)])}
            },
        )
        body = Region(blocks=[Block(ops=[operation, Operation(name="test.yield")])])
        function = Operation(
            name="test.func",
            attributes={"callee": "f"},
            regions=[body],
        )
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=function))

        with pytest.raises(ValueError, match="descriptor-backed field"):
            write_module(module)

    def test_record_symbol_survives_bytecode(self) -> None:
        text = 'test.record @target {arch = "gfx1100", lanes = 64}\n'
        loaded = _parse_write_read(text)
        assert len(loaded.symbols) == 1
        symbol = loaded.symbols[0]
        assert symbol.kind == SymbolKind.RECORD
        assert symbol.op is not None
        assert symbol.op.attributes["symbol"] == "target"
        assert dict(symbol.op.attributes["dict"]) == {
            "arch": "gfx1100",
            "lanes": 64,
        }
        assert _roundtrip_text_through_bytecode(text) == text

    def test_record_symbol_uses_generated_symbol_field(self) -> None:
        custom_record = Op(
            "bytecode.record",
            traits=[SYMBOL_DEFINE],
            symbol_def=SymbolDefinition(
                field="name",
                name="record",
                interfaces=["record"],
                bytecode_kind="LOOM_SYMBOL_RECORD",
            ),
            attrs=[
                AttrDef("name", "symbol"),
                AttrDef(
                    "parent",
                    "symbol",
                    optional=True,
                    symbol_ref=SymbolReference("record", ["record"]),
                ),
                AttrDef("payload", "dict", optional=True),
            ],
        )
        module = Module()
        parent_op = Operation(
            name="bytecode.record",
            attributes={
                "name": "target",
                "payload": {"arch": "gfx1100", "lanes": 64},
            },
        )
        child_op = Operation(
            name="bytecode.record",
            attributes={
                "name": "child",
                "parent": "target",
                "payload": {"arch": "gfx1200", "lanes": 32},
            },
        )
        module.add_symbol(Symbol(name="target", kind=SymbolKind.RECORD, op=parent_op))
        module.add_symbol(Symbol(name="child", kind=SymbolKind.RECORD, op=child_op))

        loaded = read_module(
            write_module(module, op_decls=[custom_record]),
            op_decls=[custom_record],
        )

        assert len(loaded.symbols) == 2
        symbol = loaded.symbols[0]
        assert symbol.op is not None
        assert symbol.op.attributes["name"] == "target"
        assert "symbol" not in symbol.op.attributes
        assert dict(symbol.op.attributes["payload"]) == {
            "arch": "gfx1100",
            "lanes": 64,
        }
        child = loaded.symbols[1]
        assert child.op is not None
        assert child.op.attributes["name"] == "child"
        assert child.op.attributes["parent"] == "target"
        assert dict(child.op.attributes["payload"]) == {
            "arch": "gfx1200",
            "lanes": 32,
        }

    def test_func_like_payload_attrs_survive_bytecode(self) -> None:
        custom_func = Op(
            "bytecode.func",
            traits=[SYMBOL_DEFINE],
            operands=[Operand("args", ANY, variadic=True)],
            symbol_def=SymbolDefinition(
                field="callee",
                name="function",
                interfaces=["func_like"],
                bytecode_kind="LOOM_SYMBOL_FUNC_DECL",
                flags=[
                    SymbolDefinitionFlag.DECLARATION,
                    SymbolDefinitionFlag.TEST_ONLY,
                ],
            ),
            interfaces=[FuncLikeInterface(callee="callee", args="args")],
            attrs=[
                AttrDef("callee", "symbol"),
                AttrDef(
                    "target",
                    "symbol",
                    optional=True,
                    symbol_ref=SymbolReference("function", ["func_like"]),
                ),
                AttrDef("tag", "string", optional=True),
                AttrDef("priority", "i64", optional=True),
            ],
            results=[Result("results", ANY, variadic=True)],
            format=[FuncArgs("args")],
        )
        module = Module()
        input_id = module.add_value(Value(name="input", type=F32))
        result_id = module.add_value(Value(name="result", type=F32))
        func_op = Operation(
            name="bytecode.func",
            operands=[input_id],
            results=[result_id],
            attributes={
                "callee": "entry",
                "target": "entry",
                "tag": "amdgpu",
                "priority": 3,
            },
        )
        module.add_symbol(Symbol(name="entry", kind=SymbolKind.FUNC_DECL, op=func_op))

        loaded = read_module(
            write_module(module, op_decls=[custom_func]),
            op_decls=[custom_func],
        )

        assert len(loaded.symbols) == 1
        symbol = loaded.symbols[0]
        assert symbol.flags & SYMBOL_FLAG_DECLARATION
        assert symbol.flags & SYMBOL_FLAG_TEST_ONLY
        assert symbol.op is not None
        assert symbol.op.attributes == {
            "callee": "entry",
            "target": "entry",
            "tag": "amdgpu",
            "priority": 3,
        }

    def test_template_metadata_survives_bytecode(self) -> None:
        text = (
            "template.decl @tile.contract(%input: f32) -> (f32)\n"
            "\n"
            "template.def<@tile.contract> device "
            "requires [#target.subgroup.size<64>] "
            "priority(7) @kernel(%input: f32) -> (f32) {\n"
            "  template.return %input : f32\n"
            "}\n"
        )

        loaded = _parse_write_read(text)
        assert len(loaded.symbols) == 2
        symbol = loaded.symbols[1]
        assert symbol.kind == SymbolKind.TEMPLATE_DEF
        assert symbol.op is not None
        assert symbol.op.attributes["family"] == "tile.contract"
        assert symbol.op.attributes["priority"] == 7
        assert symbol.op.attributes["cc"] == "device"
        requirements = symbol.op.attributes["requires"]
        assert isinstance(requirements, ParameterizedAttrArray)
        assert requirements.values[0].family_name == "target.subgroup.size"
        assert _roundtrip_text_through_bytecode(text) == text

    def test_low_func_target_and_register_body_survive_bytecode(self) -> None:
        text = (
            "test.target<low_core> @test_target\n\n"
            "low.func.def target<test.low.core>(@test_target) "
            "@add(%lhs: reg<test.ptr>, %rhs: reg<test.ptr>) "
            "-> (reg<test.ptr>) {\n"
            "  %sum = low.op<test.add.i32>(%lhs, %rhs) : "
            "(reg<test.ptr>, reg<test.ptr>) -> reg<test.ptr>\n"
            "  low.return %sum : reg<test.ptr>\n"
            "}\n"
        )

        loaded = _parse_write_read(text, include_low=True)
        assert len(loaded.symbols) == 2
        symbol = loaded.symbols[1]
        assert symbol.kind == SymbolKind.FUNC_DEF
        assert symbol.op is not None
        assert symbol.op.attributes["callee"] == "add"
        assert symbol.op.attributes["target"] == "test_target"
        assert symbol.op.attributes["descriptor_set"] == "test.low.core"
        assert _roundtrip_text_through_bytecode(text, include_low=True) == text

    def test_targetless_low_func_contract_survives_bytecode(self) -> None:
        text = "low.func.def target<test.low.core> @targetless() {\n  low.return\n}\n"

        loaded = _parse_write_read(text, include_low=True)
        assert len(loaded.symbols) == 1
        symbol = loaded.symbols[0]
        assert symbol.op is not None
        assert symbol.op.attributes["descriptor_set"] == "test.low.core"
        assert "target" not in symbol.op.attributes
        assert _roundtrip_text_through_bytecode(text, include_low=True) == text

    def test_low_invoke_and_low_function_survive_bytecode(self) -> None:
        text = (
            "test.target<low_core> @test_target\n\n"
            "func.def @caller(%lhs: i32, %rhs: i32) -> (i32) {\n"
            "  %sum = low.invoke @test_add(%lhs, %rhs) : "
            "(i32, i32) -> (i32)\n"
            "  func.return %sum : i32\n"
            "}\n\n"
            "low.func.decl target<test.low.core>(@test_target) "
            "@test_add(%lhs: reg<test.ptr>, %rhs: reg<test.ptr>) "
            "-> (reg<test.ptr>)\n"
        )

        loaded = _parse_write_read(text, include_low=True)
        assert len(loaded.symbols) == 3
        low_symbol = loaded.symbols[2]
        assert low_symbol.op is not None
        assert "source" not in low_symbol.op.attributes
        assert low_symbol.op.attributes["descriptor_set"] == "test.low.core"
        assert _roundtrip_text_through_bytecode(text, include_low=True) == text

    def test_enum_future_ordinal_survives_bytecode(self) -> None:
        text = (
            "test.target<low_core> @future_target "
            "{artifact_format = elf, codegen_format = low_native}\n"
        )
        parser = Parser()
        parser.register_ops(ALL_TEST_OPS)
        module = parser.parse(text)
        target_op = module.symbols[0].op
        assert target_op is not None
        module.symbols[0].op = replace(
            target_op,
            attributes={
                **target_op.attributes,
                "artifact_format": 250,
                "codegen_format": 251,
            },
        )

        loaded = read_module(write_module(module))
        loaded_target = loaded.symbols[0].op
        assert loaded_target is not None
        assert loaded_target.attributes["artifact_format"] == 250
        assert loaded_target.attributes["codegen_format"] == 251

    def test_closed_enum_future_ordinal_fails_loudly(self) -> None:
        module = Module(name="closed_enum")
        lhs = module.add_value(Value(name="lhs", type=I32))
        rhs = module.add_value(Value(name="rhs", type=I32))
        cmp_result = module.add_value(Value(name="cmp", type=I32))
        cmp_op = Operation(
            name="test.cmp",
            operands=[lhs, rhs],
            results=[cmp_result],
            attributes={"predicate": 250},
        )
        yield_op = Operation(name="test.yield", operands=[cmp_result])
        func_op = Operation(
            name="test.func",
            attributes={"callee": "f"},
            regions=[
                Region(blocks=[Block(arg_ids=[lhs, rhs], ops=[cmp_op, yield_op])])
            ],
        )
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))

        with pytest.raises(ValueError, match="enum attribute ordinal 250"):
            write_module(module)

    def test_enum_bool_ordinal_fails_loudly(self) -> None:
        module = Module(name="enum_bool")
        lhs = module.add_value(Value(name="lhs", type=I32))
        rhs = module.add_value(Value(name="rhs", type=I32))
        cmp_result = module.add_value(Value(name="cmp", type=I32))
        cmp_op = Operation(
            name="test.cmp",
            operands=[lhs, rhs],
            results=[cmp_result],
            attributes={"predicate": True},
        )
        yield_op = Operation(name="test.yield", operands=[cmp_result])
        func_op = Operation(
            name="test.func",
            attributes={"callee": "f"},
            regions=[
                Region(blocks=[Block(arg_ids=[lhs, rhs], ops=[cmp_op, yield_op])])
            ],
        )
        module.add_symbol(Symbol(name="f", kind=SymbolKind.FUNC_DEF, op=func_op))

        with pytest.raises(TypeError, match="uint8 ordinal"):
            write_module(module)

    def test_symbol_without_serializable_kind_fails_loud(self) -> None:
        module = Module()
        module.add_symbol(Symbol(name="opaque", kind=SymbolKind.NONE))

        with pytest.raises(ValueError, match="has no serializable symbol kind"):
            write_module(module)

    def test_operand_dict_survives_bytecode(self) -> None:
        text = (
            "func.def @operand_dict(%input: f32, %beta: f32, %alpha: i32) "
            "-> (f32) {\n"
            "  %result = test.operand_dict %input "
            "{beta = %beta : f32, alpha = %alpha : i32} : f32\n"
            "  test.yield %result : f32\n"
            "}\n"
        )
        expected = (
            "func.def @operand_dict(%input: f32, %beta: f32, %alpha: i32) "
            "-> (f32) {\n"
            "  %result = test.operand_dict %input "
            "{alpha = %alpha : i32, beta = %beta : f32} : f32\n"
            "  test.yield %result : f32\n"
            "}\n"
        )

        assert _roundtrip_text_through_bytecode(text) == expected

    def test_encoding_define_dynamic_params_survive_bytecode(self) -> None:
        text = (
            "func.def @encoding_params(%group_size: index, %scale: f32) -> () {\n"
            "  %enc = encoding.define #q8_0<block=32> "
            "{scale = %scale : f32, group_size = %group_size : index} : "
            "encoding<schema>\n"
            "  test.yield\n"
            "}\n"
        )
        expected = (
            "func.def @encoding_params(%group_size: index, %scale: f32) {\n"
            "  %enc = encoding.define #q8_0<block=32> "
            "{group_size = %group_size : index, scale = %scale : f32} : "
            "encoding<schema>\n"
            "  test.yield\n"
            "}\n"
        )

        assert _roundtrip_text_through_bytecode(text, include_encoding=True) == expected

    def test_vector_encode_decode_auxiliary_operands_survive_bytecode(self) -> None:
        text = (
            "func.def @vector_schema_aux(%payload: vector<4xi32>, "
            "%scale: vector<1xf16>, %values: vector<32xf32>, "
            "%amax: vector<1xf32>) -> (vector<32xf32>, vector<4xi32>) {\n"
            "  %schema = encoding.define #ggml.q4_0 : encoding<schema>\n"
            "  %decoded = vector.decode %payload using %schema "
            "{scale = %scale : vector<1xf16>} : vector<4xi32>, "
            "encoding<schema> -> vector<32xf32>\n"
            "  %encoded = vector.encode %values using %schema "
            "{scale = %scale : vector<1xf16>, amax = %amax : vector<1xf32>} "
            ": vector<32xf32>, encoding<schema> -> vector<4xi32>\n"
            "  func.return %decoded, %encoded : vector<32xf32>, vector<4xi32>\n"
            "}\n"
        )
        expected = (
            "func.def @vector_schema_aux(%payload: vector<4xi32>, "
            "%scale: vector<1xf16>, %values: vector<32xf32>, "
            "%amax: vector<1xf32>) -> (vector<32xf32>, vector<4xi32>) {\n"
            "  %schema = encoding.define #ggml.q4_0 : encoding<schema>\n"
            "  %decoded = vector.decode %payload using %schema "
            "{scale = %scale : vector<1xf16>} : vector<4xi32>, "
            "encoding<schema> -> vector<32xf32>\n"
            "  %encoded = vector.encode %values using %schema "
            "{amax = %amax : vector<1xf32>, scale = %scale : vector<1xf16>} "
            ": vector<32xf32>, encoding<schema> -> vector<4xi32>\n"
            "  func.return %decoded, %encoded : vector<32xf32>, vector<4xi32>\n"
            "}\n"
        )

        assert (
            _roundtrip_text_through_bytecode(
                text,
                include_encoding=True,
                include_vector=True,
            )
            == expected
        )

    def test_global_symbols_survive_bytecode(self) -> None:
        text = (
            "global.constant @answer : index = 42\n"
            "\n"
            "func.def @load_answer() -> (index) {\n"
            "  %value = global.load @answer : index\n"
            "  func.return %value : index\n"
            "}\n"
        )

        assert _roundtrip_text_through_bytecode(text, include_global=True) == text

    def test_dynamic_global_symbol_values_survive_bytecode(self) -> None:
        text = (
            "global.constant @weights : tile<[%n]xf32> where [multiple_of(%n, 16)]\n"
            "\n"
            "func.def @load_weights() -> (index) {\n"
            "  %tile, %m = global.load @weights : tile<[%m]xf32>\n"
            "  test.use %tile : tile<[%m]xf32>\n"
            "  func.return %m : index\n"
            "}\n"
        )

        assert _roundtrip_text_through_bytecode(text, include_global=True) == text

    def test_static_encoding_global_symbols_survive_bytecode(self) -> None:
        text = (
            "global.constant @weights : tile<[%m]x[%k]xi8, #q8_0<block=32>> "
            "where [multiple_of(%m, 16)]\n"
            "\n"
            "func.def @load_weights() {\n"
            "  %tile, %m, %k = global.load @weights : "
            "tile<[%m]x[%k]xi8, #q8_0<block=32>>\n"
            "  test.use %tile, %m, %k : "
            "tile<[%m]x[%k]xi8, #q8_0<block=32>>, index, index\n"
            "  func.return\n"
            "}\n"
        )

        assert _roundtrip_text_through_bytecode(text, include_global=True) == text

    def test_global_variable_store_survives_bytecode(self) -> None:
        text = (
            "global.variable @state : f32 = 0.0\n"
            "\n"
            "func.def @set_state(%value: f32) {\n"
            "  global.store %value, @state : f32\n"
            "  func.return\n"
            "}\n"
            "\n"
            "func.def @load_state() -> (f32) {\n"
            "  %value = global.load @state : f32\n"
            "  func.return %value : f32\n"
            "}\n"
        )

        assert _roundtrip_text_through_bytecode(text, include_global=True) == text

    def test_ssa_encoding_global_symbols_survive_bytecode(self) -> None:
        text = (
            "global.variable @scratch_view : view<[%n]xf32, %layout> "
            "where [multiple_of(%n, 16)]\n"
            "\n"
            "func.def @roundtrip_scratch_view() {\n"
            "  %view, %n, %layout = global.load @scratch_view : "
            "view<[%n]xf32, %layout>\n"
            "  test.use %view, %n, %layout : view<[%n]xf32, %layout>, index, "
            "encoding\n"
            "  global.store %view, @scratch_view : view<[%n]xf32, %layout>\n"
            "  func.return\n"
            "}\n"
        )

        assert _roundtrip_text_through_bytecode(text, include_global=True) == text

    def test_vector_iota_and_range_mask_survive_bytecode(self) -> None:
        text = (
            "func.def @vector_coords(%lo: index, %hi: index, %step: index, "
            "%base: i32, %stride: i32) {\n"
            "  %lanes = vector.iota %lo step %step : vector<16xindex>\n"
            "  %mask = vector.mask.range [%lo to %hi step %step] : index -> "
            "vector<16xi1>\n"
            "  %ints = vector.iota %base step %stride : vector<[%hi]xi32>\n"
            "  test.use %lanes, %mask, %ints : vector<16xindex>, "
            "vector<16xi1>, vector<[%hi]xi32>\n"
            "  func.return\n"
            "}\n"
        )

        assert _roundtrip_text_through_bytecode(text, include_vector=True) == text

    def test_kernel_cluster_gather_ops_survive_bytecode(self) -> None:
        text = (
            "func.def @async_cluster_gather_bytecode(%source_buffer: buffer, "
            "%source_offset: offset, %in_bounds: i1) {\n"
            "  %zero = index.constant 0 : offset\n"
            "  %bytes = index.constant 1024 : offset\n"
            "  %layout = encoding.layout.dense : encoding<layout>\n"
            "  %cluster_mask = scalar.constant 15 : i32\n"
            "  %source_global = buffer.assume.memory_space<global> "
            "%source_buffer : buffer\n"
            "  %source = buffer.view %source_global[%source_offset] : buffer -> "
            "view<16xi8, %layout>\n"
            "  %scratch = buffer.alloca<workgroup> align(64) %bytes : buffer\n"
            "  %dest = buffer.view %scratch[%zero] : buffer -> view<16xi8, %layout>\n"
            "  %copy = kernel.async.cluster.gather %source to %dest using "
            "%cluster_mask {cache_scope = cluster, cache_temporal = high_temporal} : "
            "view<16xi8, %layout> to view<16xi8, %layout>, i32 -> "
            "kernel.async.token\n"
            "  %masked = kernel.async.cluster.gather.mask %source to %dest using "
            "%cluster_mask, %in_bounds {cache_scope = workgroup, cache_temporal = regular} "
            ": view<16xi8, %layout> to view<16xi8, %layout>, i32, i1 -> "
            "kernel.async.token\n"
            "  %group = kernel.async.group %copy, %masked : kernel.async.token, "
            "kernel.async.token -> kernel.async.group\n"
            "  kernel.async.wait %group {newer_groups = 0} : kernel.async.group\n"
            "  func.return\n"
            "}\n"
        )

        assert _roundtrip_text_through_bytecode(text, include_kernel=True) == text

    def test_kernel_tensor_lds_ops_survive_bytecode(self) -> None:
        text = (
            "func.def @async_tensor_lds_bytecode(%source_buffer: buffer, "
            "%dest_buffer: buffer, %source_offset: offset, %dest_offset: offset) {\n"
            "  %zero = index.constant 0 : offset\n"
            "  %bytes = index.constant 16384 : offset\n"
            "  %layout = encoding.layout.dense : encoding<layout>\n"
            "  %i32_zero = scalar.constant 0 : i32\n"
            "  %d0 = vector.splat %i32_zero : vector<4xi32>\n"
            "  %d1 = vector.splat %i32_zero : vector<8xi32>\n"
            "  %d2 = vector.splat %i32_zero : vector<4xi32>\n"
            "  %d3 = vector.splat %i32_zero : vector<4xi32>\n"
            "  %desc = kernel.tensor.lds.descriptor dgroups(%d0, %d1, %d2, %d3) "
            ": vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32> -> "
            "kernel.tensor.lds.descriptor\n"
            "  %source_global = buffer.assume.memory_space<global> "
            "%source_buffer : buffer\n"
            "  %source = buffer.view %source_global[%source_offset] : buffer -> "
            "view<64x64xf32, %layout>\n"
            "  %scratch = buffer.alloca<workgroup> align(256) %bytes : buffer\n"
            "  %lds = buffer.view %scratch[%zero] : buffer -> "
            "view<64x64xf32, %layout>\n"
            "  %load = kernel.async.tensor.load.to.lds %source to %lds using "
            "%desc {cache_scope = workgroup, cache_temporal = regular} : "
            "view<64x64xf32, %layout> to view<64x64xf32, %layout>, "
            "kernel.tensor.lds.descriptor -> kernel.async.token\n"
            "  %load_group = kernel.async.group %load : kernel.async.token -> "
            "kernel.async.group\n"
            "  kernel.async.wait %load_group {newer_groups = 0} : "
            "kernel.async.group\n"
            "  %dest_global = buffer.assume.memory_space<global> "
            "%dest_buffer : buffer\n"
            "  %dest = buffer.view %dest_global[%dest_offset] : buffer -> "
            "view<64x64xf32, %layout>\n"
            "  %store = kernel.async.tensor.store.from.lds %lds to %dest using "
            "%desc {cache_scope = device, cache_temporal = non_temporal_writeback} "
            ": view<64x64xf32, %layout> to view<64x64xf32, %layout>, "
            "kernel.tensor.lds.descriptor -> kernel.async.token\n"
            "  %store_group = kernel.async.group %store : kernel.async.token -> "
            "kernel.async.group\n"
            "  kernel.async.wait %store_group {newer_groups = 0} : "
            "kernel.async.group\n"
            "  func.return\n"
            "}\n"
        )

        assert _roundtrip_text_through_bytecode(text, include_kernel=True) == text

    def test_attr_dict_parser_programmatic_and_readback_converge(self) -> None:
        from loom.builtin_types import ALL_BUILTIN_TYPES
        from loom.dialect.func import ALL_FUNC_OPS
        from loom.dialect.test import ALL_TEST_OPS
        from loom.format.bytecode.reader import read_module as read
        from loom.format.text.parser import Parser

        text = (
            "func.def @f(%x: f32) -> (f32) {\n"
            '  %r = test.attrs %x {meta = {phase = "link", opt = 3}, axis = 0}'
            " : f32\n"
            "  test.yield %r : f32\n"
            "}\n"
        )

        parser = Parser()
        parser.register_ops(list(ALL_FUNC_OPS) + list(ALL_TEST_OPS))
        parser.register_types(ALL_BUILTIN_TYPES)
        parsed_module = parser.parse(text)
        _strip_locations(parsed_module)

        programmatic_module = _make_attrs_module(
            {"meta": {"phase": "link", "opt": 3}, "axis": 0}
        )

        parsed_bytes = write_module(parsed_module)
        programmatic_bytes = write_module(programmatic_module)
        assert parsed_bytes == programmatic_bytes

        parsed_attrs = _first_attrs_dict(parsed_module)
        programmatic_attrs = _first_attrs_dict(programmatic_module)
        loaded_module = read(parsed_bytes)
        loaded_attrs = _first_attrs_dict(loaded_module)

        assert parsed_attrs == programmatic_attrs == loaded_attrs
        assert hash(parsed_attrs) == hash(programmatic_attrs) == hash(loaded_attrs)
        assert list(loaded_attrs.items()) == [
            ("axis", 0),
            ("meta", CanonicalAttrDict([("opt", 3), ("phase", "link")])),
        ]

    def test_attr_dict_symbol_ref_survives_bytecode(self) -> None:
        from loom.builtin_types import ALL_BUILTIN_TYPES
        from loom.dialect.func import ALL_FUNC_OPS
        from loom.dialect.test import ALL_TEST_OPS
        from loom.format.bytecode.reader import read_module as read
        from loom.format.text.parser import Parser

        text = (
            "func.def @f(%x: f32) -> (f32) {\n"
            "  %r = test.attrs %x {target = @target} : f32\n"
            "  test.yield %r : f32\n"
            "}\n"
            "func.decl @target()\n"
        )

        parser = Parser()
        parser.register_ops(list(ALL_FUNC_OPS) + list(ALL_TEST_OPS))
        parser.register_types(ALL_BUILTIN_TYPES)
        parsed_module = parser.parse(text)
        loaded_module = read(write_module(parsed_module))
        loaded_attrs = _first_attrs_dict(loaded_module)

        assert loaded_attrs["target"] == SymbolName("target")
        assert isinstance(loaded_attrs["target"], SymbolName)


class TestPredicateBytecodeRoundTrip:
    """Predicate serialization: write → read → verify."""

    def test_unnamed_predicate_value_roundtrip(self) -> None:
        parser = Parser()
        parser.register_ops(ALL_FUNC_OPS)
        module = parser.parse(
            "func.decl @first(%extent: index) where [ge(%extent, 1)]\n"
            "func.decl @second(%extent: index) where [ge(%extent, 2)]\n"
        )
        for value in module.values:
            value.name = ""
        loaded = read_module(write_module(module))
        first, second = loaded.body.ops
        assert first.operands[0] != second.operands[0]
        for operation in loaded.body.ops:
            argument_id = operation.operands[0]
            assert loaded.values[argument_id].name == ""
            assert operation.attributes["predicates"][0].args[0].value == argument_id

    def test_predicate_reference_outside_function_is_rejected(self) -> None:
        from loom.ir import Predicate, PredicateArg

        parser = Parser()
        parser.register_ops(ALL_FUNC_OPS)
        module = parser.parse("func.decl @f(%extent: index)\n")
        foreign_id = module.add_value(Value(name="extent", type=INDEX))
        operation = module.body.ops[0]
        operation = replace(
            operation,
            attributes={
                **operation.attributes,
                "predicates": [
                    Predicate("power_of_two", (PredicateArg("value", foreign_id),))
                ],
            },
        )
        module.body.ops[0] = operation
        module.symbols[0].op = operation
        with pytest.raises(
            ValueError, match=r"predicate argument.*no local bytecode number"
        ):
            write_module(module)

    def test_function_predicates_roundtrip(self) -> None:
        """Function predicates survive bytecode round-trip."""
        from loom.format.bytecode.reader import read_module as read
        from loom.ir import (
            Module,
            Operation,
            Predicate,
            PredicateArg,
            Symbol,
            SymbolKind,
            Value,
        )

        module = Module(name="test")
        m_id = module.add_value(Value(name="M", type=INDEX))
        k_id = module.add_value(Value(name="K", type=INDEX))
        n_id = module.add_value(Value(name="N", type=INDEX))
        arg_id = module.add_value(Value(name="A", type=F32))
        result_id = module.add_value(Value(name="", type=F32))
        predicates = [
            Predicate(
                kind="multiple_of",
                args=(
                    PredicateArg(tag="value", value=m_id),
                    PredicateArg(tag="const", value=16),
                ),
            ),
            Predicate(
                kind="lt",
                args=(
                    PredicateArg(tag="value", value=k_id),
                    PredicateArg(tag="const", value=1024),
                ),
            ),
            Predicate(
                kind="ne",
                args=(
                    PredicateArg(tag="value", value=n_id),
                    PredicateArg(tag="const", value=0),
                ),
            ),
            Predicate(
                kind="power_of_two",
                args=(PredicateArg(tag="value", value=n_id),),
            ),
            Predicate(
                kind="range",
                args=(
                    PredicateArg(tag="value", value=m_id),
                    PredicateArg(tag="const", value=32),
                    PredicateArg(tag="const", value=512),
                ),
            ),
            Predicate(
                kind="not_nan",
                args=(PredicateArg(tag="value", value=arg_id),),
            ),
            Predicate(
                kind="not_inf",
                args=(PredicateArg(tag="value", value=arg_id),),
            ),
            Predicate(
                kind="finite",
                args=(PredicateArg(tag="value", value=arg_id),),
            ),
            *(
                Predicate(
                    kind=kind,
                    args=(
                        PredicateArg(tag="value", value=m_id),
                        PredicateArg(tag="value", value=k_id),
                    ),
                )
                for kind in ("ult", "ule", "ugt", "uge")
            ),
        ]
        func_op = Operation(
            name="func.decl",
            operands=[m_id, k_id, n_id, arg_id],
            results=[result_id],
            attributes={"callee": "test", "predicates": predicates},
        )
        module.add_symbol(Symbol(name="test", kind=SymbolKind.FUNC_DECL, op=func_op))

        bc_data = write_module(module)
        loaded = read(bc_data)

        assert len(loaded.symbols) == 1
        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        loaded_preds = loaded_op.attributes.get("predicates", [])
        assert len(loaded_preds) == 12

        # Verify each predicate survived.
        assert loaded_preds[0].kind == "multiple_of"
        assert len(loaded_preds[0].args) == 2
        assert loaded_preds[0].args[0].tag == "value"
        assert loaded_preds[0].args[0].value == loaded_op.operands[0]
        assert loaded_preds[0].args[1].tag == "const"
        assert loaded_preds[0].args[1].value == 16

        assert loaded_preds[1].kind == "lt"
        assert loaded_preds[1].args[1].value == 1024

        assert loaded_preds[2].kind == "ne"
        assert loaded_preds[2].args[1].value == 0

        assert loaded_preds[3].kind == "power_of_two"
        assert len(loaded_preds[3].args) == 1

        assert loaded_preds[4].kind == "range"
        assert len(loaded_preds[4].args) == 3

        assert loaded_preds[5].kind == "not_nan"
        assert len(loaded_preds[5].args) == 1
        assert loaded_preds[5].args[0].value == loaded_op.operands[3]

        assert loaded_preds[6].kind == "not_inf"
        assert len(loaded_preds[6].args) == 1
        assert loaded_preds[6].args[0].value == loaded_op.operands[3]

        assert loaded_preds[7].kind == "finite"
        assert len(loaded_preds[7].args) == 1
        assert loaded_preds[7].args[0].value == loaded_op.operands[3]

        for predicate, kind in zip(
            loaded_preds[8:], ("ult", "ule", "ugt", "uge"), strict=True
        ):
            assert predicate.kind == kind
            assert len(predicate.args) == 2
            assert predicate.args[0].value == loaded_op.operands[0]
            assert predicate.args[1].value == loaded_op.operands[1]

    def test_empty_predicates_roundtrip(self) -> None:
        """Function with no predicates survives bytecode round-trip."""
        from loom.format.bytecode.reader import read_module as read
        from loom.ir import (
            Module,
            Operation,
            Symbol,
            SymbolKind,
            Value,
        )

        module = Module(name="test")
        arg_id = module.add_value(Value(name="", type=F32))
        result_id = module.add_value(Value(name="", type=F32))
        func_op = Operation(
            name="func.decl",
            operands=[arg_id],
            results=[result_id],
            attributes={"callee": "no_preds"},
        )
        module.add_symbol(
            Symbol(name="no_preds", kind=SymbolKind.FUNC_DECL, op=func_op)
        )

        bc_data = write_module(module)
        loaded = read(bc_data)

        loaded_op = loaded.symbols[0].op
        assert loaded_op is not None
        assert loaded_op.attributes.get("predicates", []) == []


# ============================================================================
# Import/export bytecode round-trips
# ============================================================================


class TestImportExportBytecodeRoundTrip:
    """Import/export metadata survives bytecode serialization."""

    def test_import_declaration_roundtrip(self) -> None:
        """Import declaration with source module survives round-trip."""
        from loom.format.bytecode.reader import read_module as read

        module = Module(name="test")
        operand_ids = [module.add_value(Value(name="", type=at)) for at in [F32, F32]]
        result_id = module.add_value(Value(name="", type=F32))
        func_op = Operation(
            name="func.decl",
            operands=operand_ids,
            results=[result_id],
            attributes={"callee": "matmul"},
        )
        module.add_symbol(
            Symbol(
                name="matmul",
                kind=SymbolKind.FUNC_DECL,
                flags=SYMBOL_FLAG_IMPORT,
                op=func_op,
                source_module="linalg_lib",
            )
        )
        loaded = read(write_module(module))
        sym = loaded.symbols[0]
        assert sym.is_import
        assert sym.source_module == "linalg_lib"
        # source_symbol defaults to name when empty.
        assert sym.source_symbol == "matmul"

    def test_import_with_alias_roundtrip(self) -> None:
        """Import with aliasing: local name differs from source symbol."""
        from loom.format.bytecode.reader import read_module as read

        module = Module(name="test")
        arg_id = module.add_value(Value(name="", type=F32))
        result_id = module.add_value(Value(name="", type=F32))
        func_op = Operation(
            name="func.decl",
            operands=[arg_id],
            results=[result_id],
            attributes={"callee": "my_matmul"},
        )
        module.add_symbol(
            Symbol(
                name="my_matmul",
                kind=SymbolKind.FUNC_DECL,
                flags=SYMBOL_FLAG_IMPORT,
                op=func_op,
                source_module="linalg_lib",
                source_symbol="matmul",
            )
        )
        loaded = read(write_module(module))
        sym = loaded.symbols[0]
        assert sym.name == "my_matmul"
        assert sym.is_import
        assert sym.source_module == "linalg_lib"
        assert sym.source_symbol == "matmul"

    def test_public_import_roundtrip(self) -> None:
        """Import can also be public (re-export)."""
        from loom.format.bytecode.reader import read_module as read

        module = Module(name="test")
        arg_id = module.add_value(Value(name="", type=F32))
        result_id = module.add_value(Value(name="", type=F32))
        func_op = Operation(
            name="func.decl",
            operands=[arg_id],
            results=[result_id],
            attributes={"callee": "relu", "visibility": "public"},
        )
        module.add_symbol(
            Symbol(
                name="relu",
                kind=SymbolKind.FUNC_DECL,
                flags=SYMBOL_FLAG_PUBLIC | SYMBOL_FLAG_IMPORT,
                op=func_op,
                source_module="activations",
            )
        )
        loaded = read(write_module(module))
        sym = loaded.symbols[0]
        assert sym.is_import
        assert sym.is_public
        assert sym.source_module == "activations"

    def test_export_offset_table(self) -> None:
        """Public symbols appear in the export offset table."""
        from loom.format.bytecode.reader import read_module as read

        module = Module(name="test")
        # Private function.
        vid = module.add_value(Value(name="x", type=F32))
        body = Region(
            blocks=[
                Block(arg_ids=[vid], ops=[Operation(name="test.yield", operands=[vid])])
            ]
        )
        helper_op = Operation(
            name="func.def", attributes={"callee": "helper"}, regions=[body]
        )
        module.add_symbol(
            Symbol(name="helper", kind=SymbolKind.FUNC_DEF, flags=0, op=helper_op)
        )
        # Public function.
        vid2 = module.add_value(Value(name="y", type=F32))
        body2 = Region(
            blocks=[
                Block(
                    arg_ids=[vid2], ops=[Operation(name="test.yield", operands=[vid2])]
                )
            ]
        )
        entry_op = Operation(
            name="func.def",
            attributes={"callee": "entry", "visibility": "public"},
            regions=[body2],
        )
        module.add_symbol(
            Symbol(
                name="entry",
                kind=SymbolKind.FUNC_DEF,
                flags=SYMBOL_FLAG_PUBLIC,
                op=entry_op,
            )
        )
        # Round-trip: both survive, visibility preserved.
        loaded = read(write_module(module))
        assert len(loaded.symbols) == 2
        names = {s.name: s for s in loaded.symbols}
        assert not names["helper"].is_public
        assert names["entry"].is_public

    @pytest.mark.parametrize("role", ["private", "public", "kernel", "kernel_decl"])
    @pytest.mark.parametrize("alias", [None, "artifact_entry"])
    def test_export_index_uses_role_not_alias(self, role, alias) -> None:
        """Aliases survive round trips without changing export eligibility."""
        parser = Parser()
        parser.register_ops([*ALL_FUNC_OPS, *ALL_KERNEL_OPS, *ALL_INDEX_OPS])
        parser.register_types(ALL_BUILTIN_TYPES)
        override = f'export("{alias}") ' if alias else ""
        if role == "kernel":
            text = (
                f"kernel.def {override}@entry() {{\n"
                "  %one = index.constant 1 : index\n"
                "  kernel.launch.config workgroups(%one, %one, %one) "
                "workgroup_size(%one, %one, %one) : index\n"
                "} launch() {\n  kernel.return\n}\n"
            )
        elif role == "kernel_decl":
            text = f"kernel.decl {override}@entry() launch()\n"
        else:
            visibility = "public " if role == "public" else ""
            text = f"func.def {visibility}{override}@entry() {{\n  func.return\n}}\n"
        data = write_module(parser.parse(text))
        symbols = _section_payload(data, SECTION_SYMBOLS)
        symbol_count, offset = decode_varint(symbols, 0)
        import_count, offset = decode_varint(symbols, offset)
        export_count, offset = decode_varint(symbols, offset)
        assert symbol_count == 1
        assert import_count == 0
        assert export_count == (role != "private")

        loaded = read_module(data)
        loaded_symbol = loaded.symbols[0]
        assert loaded_symbol.is_public == (role == "public")
        assert loaded_symbol.op is not None
        assert loaded_symbol.op.attributes.get("export_symbol") == alias

    def test_mixed_import_export_private(self) -> None:
        """Module with imports, exports, and private symbols."""
        from loom.format.bytecode.reader import read_module as read

        module = Module(name="test")
        # Import.
        import_operands = [
            module.add_value(Value(name="", type=at)) for at in [F32, F32]
        ]
        import_result = module.add_value(Value(name="", type=F32))
        import_op = Operation(
            name="func.decl",
            operands=import_operands,
            results=[import_result],
            attributes={"callee": "extern_add"},
        )
        module.add_symbol(
            Symbol(
                name="extern_add",
                kind=SymbolKind.FUNC_DECL,
                flags=SYMBOL_FLAG_IMPORT,
                op=import_op,
                source_module="math_lib",
            )
        )
        # Private.
        vid = module.add_value(Value(name="x", type=F32))
        helper_op = Operation(
            name="func.def",
            attributes={"callee": "helper"},
            regions=[
                Region(
                    blocks=[
                        Block(
                            arg_ids=[vid],
                            ops=[Operation(name="test.yield", operands=[vid])],
                        )
                    ]
                )
            ],
        )
        module.add_symbol(
            Symbol(name="helper", kind=SymbolKind.FUNC_DEF, flags=0, op=helper_op)
        )
        # Export.
        vid2 = module.add_value(Value(name="y", type=F32))
        entry_op = Operation(
            name="func.def",
            attributes={"callee": "entry", "visibility": "public"},
            regions=[
                Region(
                    blocks=[
                        Block(
                            arg_ids=[vid2],
                            ops=[Operation(name="test.yield", operands=[vid2])],
                        )
                    ]
                )
            ],
        )
        module.add_symbol(
            Symbol(
                name="entry",
                kind=SymbolKind.FUNC_DEF,
                flags=SYMBOL_FLAG_PUBLIC,
                op=entry_op,
            )
        )
        loaded = read(write_module(module))
        assert len(loaded.symbols) == 3
        syms = {s.name: s for s in loaded.symbols}
        assert syms["extern_add"].is_import
        assert syms["extern_add"].source_module == "math_lib"
        assert not syms["helper"].is_import
        assert not syms["helper"].is_public
        assert syms["entry"].is_public
        assert not syms["entry"].is_import

    def test_no_imports_no_exports(self) -> None:
        """Module with only private symbols has empty offset tables."""
        from loom.format.bytecode.reader import read_module as read

        module = _make_func_module()
        loaded = read(write_module(module))
        for sym in loaded.symbols:
            assert not sym.is_import
            assert not sym.is_public
