# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""View dialect op definitions."""

from loom.assembly import (
    ARROW,
    COLON,
    COMMA,
    Attr,
    AttrDict,
    Clause,
    Flags,
    IndexList,
    OptionalGroup,
    Ref,
    Refs,
    ResultType,
    TemplateParam,
    TemplateParamFlags,
    TypeOf,
    TypesOf,
)
from loom.dialect.atomic import AtomicAccessFlags, AtomicKind, AtomicLoadOrdering, AtomicMemoryFlags, AtomicOrdering, AtomicScope, AtomicStoreOrdering
from loom.dialect.cache import CacheScope, CacheTemporal
from loom.dialect.memory import MemoryAccessFlags, MemorySpace
from loom.dsl import (
    ANY,
    ATTR_TYPE_ENUM,
    ATTR_TYPE_FLAGS,
    ATTR_TYPE_I64,
    ATTR_TYPE_I64_ARRAY,
    BYTE_PATTERN_SCALAR,
    FACT_IDENTITY,
    HINT,
    INDEX,
    OBSERVABLE_EFFECT,
    POOL,
    PURE,
    REFINABLE_RESULT_TYPE_REFS,
    SCALAR,
    VALUE_ALIAS,
    VIEW,
    AttrDef,
    Borrow,
    BorrowedResult,
    CachePolicyInterface,
    ContractFamily,
    Copy,
    Dialect,
    EnumCase,
    EnumDef,
    MemoryAccessInterface,
    Op,
    Operand,
    OperandRole,
    OpPhase,
    RanksMatch,
    Reads,
    ReadWrites,
    Result,
    SameElementType,
    SameType,
    TotalBitCountEqual,
    VariadicValuesMatch,
    Writes,
    value_duplication_op,
    value_refinement_op,
)

# ============================================================================
# Group
# ============================================================================

view_ops = Dialect(
    "view",
    dialect_id=0x0D,
    doc="Logical view operations.",
    default_phase=OpPhase.EXECUTABLE,
)

PrefetchIntent = EnumDef(
    "PrefetchIntent",
    [
        EnumCase("read", 0, doc="Prefetch for an expected future read."),
        EnumCase("write", 1, doc="Prefetch for an expected future write."),
    ],
    doc="Intended future access kind for a prefetch hint.",
)

PrefetchLocality = EnumDef(
    "PrefetchLocality",
    [
        EnumCase("none", 0, doc="No temporal locality expected."),
        EnumCase("l1", 1, doc="Prefer L1 or the nearest target cache."),
        EnumCase("l2", 2, doc="Prefer L2 or the nearest mid-level target cache."),
        EnumCase("l3", 3, doc="Prefer L3 or the nearest outer target cache."),
    ],
    doc="Target-independent prefetch locality hint.",
)


def _cache_policy_attrs() -> list[AttrDef]:
    return [
        AttrDef(
            "cache_scope",
            ATTR_TYPE_ENUM,
            optional=True,
            enum_def=CacheScope,
            doc="Advisory locality scope paired with cache_temporal. It adds no synchronization.",
        ),
        AttrDef(
            "cache_temporal",
            ATTR_TYPE_ENUM,
            optional=True,
            enum_def=CacheTemporal,
            doc="Reuse preference paired with cache_scope. Targets can omit an unsupported pair.",
        ),
    ]


def _indexed_memory_attrs() -> list[AttrDef]:
    return [
        *_cache_policy_attrs(),
        AttrDef(
            "static_indices",
            ATTR_TYPE_I64_ARRAY,
            doc="Static logical element indices with INT64_MIN sentinels for dynamics.",
        ),
    ]


def _memory_access_interface(
    *,
    value: str | None = None,
    expected: str | None = None,
    replacement: str | None = None,
    atomic_kind: str | None = None,
    atomic_ordering: str | None = None,
    atomic_success_ordering: str | None = None,
    atomic_failure_ordering: str | None = None,
    atomic_scope: str | None = None,
) -> MemoryAccessInterface:
    return MemoryAccessInterface(
        value=value,
        expected=expected,
        replacement=replacement,
        atomic_kind=atomic_kind,
        atomic_ordering=atomic_ordering,
        atomic_success_ordering=atomic_success_ordering,
        atomic_failure_ordering=atomic_failure_ordering,
        atomic_scope=atomic_scope,
    )


def _atomic_memory_access_interface(*, value: str) -> MemoryAccessInterface:
    return _memory_access_interface(
        value=value,
        atomic_kind="kind",
        atomic_ordering="ordering",
        atomic_scope="scope",
    )


# ============================================================================
# view.subview — logical subview with explicit offsets
# ============================================================================

view_subview = Op(
    name="view.subview",
    group=view_ops,
    doc=(
        "Form a logical subview from an existing view. Offsets select the "
        "logical origin; result type dimensions provide the subview extents. "
        "When those extents cannot independently preserve the source address "
        "function, a trailing encoding co-result captures the source physical "
        "layout and the result view type references it. The element-access "
        "alignment requirement is preserved; forming a subview makes no "
        "memory access or address-alignment promise."
    ),
    operands=[
        Operand("source", VIEW, doc="Source view.", role=OperandRole.ACCESS_PATH),
        Operand(
            "offsets",
            INDEX,
            doc="Dynamic logical offsets.",
            variadic=True,
            role=OperandRole.ACCESS_PATH,
        ),
    ],
    results=[
        Result(
            "result",
            VIEW,
            doc="Subview over the same storage root.",
            reference_source="source",
        ),
        Result(
            "physical_encoding",
            ANY,
            doc="Captured source address layout and storage schema.",
            variadic=True,
        ),
    ],
    attrs=[
        AttrDef(
            "static_offsets",
            ATTR_TYPE_I64_ARRAY,
            doc="Static logical offsets with INT64_MIN sentinels for dynamics.",
        ),
    ],
    constraints=[
        SameElementType("source", "result"),
        RanksMatch("source", "result"),
    ],
    traits=[PURE, REFINABLE_RESULT_TYPE_REFS],
    verify="loom_view_subview_verify",
    facts="loom_view_subview_facts",
    type_transfer="loom_view_subview_type_transfer",
    format=[
        Ref("source"),
        IndexList("offsets", "static_offsets"),
        COLON,
        TypeOf("source"),
        ARROW,
        ResultType("result"),
    ],
    examples=[
        "%rows = view.subview %source[%row, 0] : view<[%M]x[%N]xf32> -> view<16x[%N]xf32>",
        "%crop, %layout = view.subview %source[%row, 2] : view<[%M]x[%N]xf32> -> view<16x3xf32, %layout>",
    ],
)

# ============================================================================
# view.refine — type/fact refinement for an existing view
# ============================================================================

view_refine = value_refinement_op(
    name="view.refine",
    group=view_ops,
    doc=(
        "Refine the static type information attached to an existing view while "
        "preserving the same storage root and byte base. This is an explicit "
        "SSA assertion point for layout, shape, encoding, and element-access "
        "requirements. An alignment qualifier changes the requirement of "
        "subsequent executed accesses, not an unconditional address fact."
    ),
    carrier=VIEW,
    facts="loom_view_reinterpret_facts",
    examples=[
        "%refined = view.refine %view : view<[%M]xf32, %layout> -> view<16xf32>",
    ],
)

# ============================================================================
# view.load/view.store — single-element logical memory access
# ============================================================================

view_load = Op(
    name="view.load",
    group=view_ops,
    doc=(
        "Load one element from a typed view at a full-rank logical index. The index list is expressed in view coordinates and must name one position per view axis. Reference elements copy the complete handle state into an independent result; owning references acquire an owner and pointers preserve borrowing or its necessary protection."
    ),
    operands=[
        Operand("view", VIEW, role=OperandRole.ACCESS_PATH, doc="Typed source view."),
        Operand("indices", INDEX, role=OperandRole.ACCESS_PATH, doc="Dynamic logical element indices.", variadic=True),
    ],
    results=[Result("result", ANY, doc="Loaded element with its exact reference or scalar type.")],
    attrs=[
        AttrDef(
            "memory_flags",
            ATTR_TYPE_FLAGS,
            optional=True,
            enum_def=MemoryAccessFlags,
        ),
        *_indexed_memory_attrs(),
    ],
    constraints=[SameElementType("view", "result")],
    effects=[Reads("view")],
    interfaces=[CachePolicyInterface(), _memory_access_interface()],
    effective_traits="loom_view_element_access_effective_traits",
    verify="loom_view_load_verify",
    facts="loom_view_load_facts",
    format=[
        Flags("memory_flags"),
        Ref("view"),
        IndexList("indices", "static_indices"),
        AttrDict(),
        COLON,
        TypeOf("view"),
        ARROW,
        ResultType("result"),
    ],
    examples=[
        "%x = view.load %view[%row, %col] : view<[%M]x[%N]xf32, %layout> -> f32",
        "%flag = view.load<volatile> %mailbox[%index] : view<16xi32> -> i32",
    ],
    eager_execution_cost=0,
)

view_store = Op(
    name="view.store",
    group=view_ops,
    doc=(
        "Store one element into a typed view at a full-rank logical index. The index list is expressed in view coordinates and must name one position per view axis. Reference elements copy the complete handle state without consuming the source and release any replaced owner. Stored pointers preserve borrowing or its necessary protection."
    ),
    operands=[
        Operand("value", ANY, doc="Element to copy into storage."),
        Operand("view", VIEW, role=OperandRole.ACCESS_PATH, doc="Typed destination view."),
        Operand("indices", INDEX, role=OperandRole.ACCESS_PATH, doc="Dynamic logical element indices.", variadic=True),
    ],
    attrs=[
        AttrDef(
            "memory_flags",
            ATTR_TYPE_FLAGS,
            optional=True,
            enum_def=MemoryAccessFlags,
        ),
        *_indexed_memory_attrs(),
    ],
    constraints=[SameElementType("value", "view")],
    effects=[Writes("view")],
    ownership_effects=[Copy("value")],
    interfaces=[CachePolicyInterface(), _memory_access_interface(value="value")],
    effective_traits="loom_view_element_access_effective_traits",
    verify="loom_view_store_verify",
    format=[
        Flags("memory_flags"),
        Ref("value"),
        COMMA,
        Ref("view"),
        IndexList("indices", "static_indices"),
        AttrDict(),
        COLON,
        TypeOf("value"),
        COMMA,
        TypeOf("view"),
    ],
    examples=[
        "view.store %x, %view[%row, %col] : f32, view<[%M]x[%N]xf32, %layout>",
        "view.store<volatile> %flag, %mailbox[%index] : i32, view<16xi32>",
    ],
    eager_execution_cost=0,
)

# ============================================================================
# view.atomic.* — scalar logical atomic memory access
# ============================================================================


def _atomic_memory_attrs() -> list[AttrDef]:
    return [
        AttrDef("kind", ATTR_TYPE_ENUM, enum_def=AtomicKind),
        AttrDef("memory_flags", ATTR_TYPE_FLAGS, optional=True, enum_def=AtomicMemoryFlags),
        AttrDef(
            "ordering",
            ATTR_TYPE_ENUM,
            enum_def=AtomicOrdering,
            doc="Required atomic memory ordering.",
        ),
        AttrDef(
            "scope",
            ATTR_TYPE_ENUM,
            enum_def=AtomicScope,
            doc="Required atomic synchronization scope.",
        ),
        *_cache_policy_attrs(),
        AttrDef(
            "static_indices",
            ATTR_TYPE_I64_ARRAY,
            doc="Static logical element indices with INT64_MIN sentinels for dynamics.",
        ),
    ]


def _atomic_cmpxchg_memory_attrs() -> list[AttrDef]:
    return [
        AttrDef("memory_flags", ATTR_TYPE_FLAGS, optional=True, enum_def=AtomicAccessFlags),
        AttrDef(
            "success_ordering",
            ATTR_TYPE_ENUM,
            enum_def=AtomicOrdering,
            doc="Memory ordering used when the compare-exchange succeeds.",
        ),
        AttrDef(
            "failure_ordering",
            ATTR_TYPE_ENUM,
            enum_def=AtomicOrdering,
            doc="Memory ordering used when the compare-exchange fails.",
        ),
        AttrDef(
            "scope",
            ATTR_TYPE_ENUM,
            enum_def=AtomicScope,
            doc="Required atomic synchronization scope.",
        ),
        *_cache_policy_attrs(),
        AttrDef(
            "static_indices",
            ATTR_TYPE_I64_ARRAY,
            doc="Static logical element indices with INT64_MIN sentinels for dynamics.",
        ),
    ]


view_atomic_reduce = Op(
    name="view.atomic.reduce",
    group=view_ops,
    doc=(
        "Atomically combine one scalar value into a typed view element at a "
        "full-rank logical index. Atomic ordering and scope are required so "
        "the synchronization contract remains explicit after vector-to-scalar "
        "lowering."
    ),
    operands=[
        Operand("value", BYTE_PATTERN_SCALAR, doc="Fixed-width byte-addressable scalar contribution."),
        Operand("view", VIEW, role=OperandRole.ACCESS_PATH, doc="Typed destination view."),
        Operand("indices", INDEX, role=OperandRole.ACCESS_PATH, doc="Dynamic logical element indices.", variadic=True),
    ],
    attrs=_atomic_memory_attrs(),
    constraints=[SameElementType("value", "view")],
    effects=[ReadWrites("view")],
    contracts=[ContractFamily.MEMORY_ATOMIC],
    interfaces=[CachePolicyInterface(), _atomic_memory_access_interface(value="value")],
    verify="loom_view_atomic_reduce_verify",
    format=[
        TemplateParamFlags("kind", "memory_flags"),
        Ref("value"),
        COMMA,
        Ref("view"),
        IndexList("indices", "static_indices"),
        AttrDict(),
        COLON,
        TypeOf("value"),
        COMMA,
        TypeOf("view"),
    ],
    examples=[
        "view.atomic.reduce<addi> %value, %view[%row, %col] {ordering = relaxed, scope = workgroup} : i32, view<[%M]x[%N]xi32, %layout>",
    ],
)

view_atomic_rmw = Op(
    name="view.atomic.rmw",
    group=view_ops,
    doc=("Atomically read one scalar view element, combine it with a scalar update value, write the combined value back, and return the old value observed by that atomic operation."),
    operands=[
        Operand("value", BYTE_PATTERN_SCALAR, doc="Fixed-width byte-addressable scalar update value."),
        Operand("view", VIEW, role=OperandRole.ACCESS_PATH, doc="Typed destination view."),
        Operand("indices", INDEX, role=OperandRole.ACCESS_PATH, doc="Dynamic logical element indices.", variadic=True),
    ],
    results=[Result("result", SCALAR, doc="Old memory value read by the atomic operation.")],
    attrs=_atomic_memory_attrs(),
    constraints=[
        SameElementType("value", "view", "result"),
        SameType("value", "result"),
    ],
    effects=[ReadWrites("view")],
    contracts=[ContractFamily.MEMORY_ATOMIC],
    interfaces=[CachePolicyInterface(), _atomic_memory_access_interface(value="value")],
    verify="loom_view_atomic_rmw_verify",
    facts="loom_view_atomic_observation_facts",
    format=[
        TemplateParamFlags("kind", "memory_flags"),
        Ref("value"),
        COMMA,
        Ref("view"),
        IndexList("indices", "static_indices"),
        AttrDict(),
        COLON,
        TypeOf("value"),
        COMMA,
        TypeOf("view"),
        ARROW,
        ResultType("result"),
    ],
    examples=[
        "%old = view.atomic.rmw<addi> %value, %view[%row, %col] {ordering = relaxed, scope = workgroup} : i32, view<[%M]x[%N]xi32, %layout> -> i32",
    ],
)

view_atomic_cmpxchg = Op(
    name="view.atomic.cmpxchg",
    group=view_ops,
    doc=(
        "Atomically compare the bits of one scalar view element with an "
        "expected payload, write a replacement payload when they match, and "
        "return the old observed payload. Comparison is bitwise for every "
        "accepted element type."
    ),
    operands=[
        Operand("expected", BYTE_PATTERN_SCALAR, doc="Fixed-width byte-addressable scalar compared against memory."),
        Operand("replacement", SCALAR, doc="Matching scalar value written on success."),
        Operand("view", VIEW, role=OperandRole.ACCESS_PATH, doc="Typed destination view."),
        Operand("indices", INDEX, role=OperandRole.ACCESS_PATH, doc="Dynamic logical element indices.", variadic=True),
    ],
    results=[Result("old", SCALAR, doc="Old memory value observed by the atomic operation.")],
    attrs=_atomic_cmpxchg_memory_attrs(),
    constraints=[
        SameElementType("expected", "replacement", "view", "old"),
        SameType("expected", "replacement", "old"),
    ],
    effects=[ReadWrites("view")],
    contracts=[ContractFamily.MEMORY_ATOMIC],
    interfaces=[
        CachePolicyInterface(),
        _memory_access_interface(
            expected="expected",
            replacement="replacement",
            atomic_success_ordering="success_ordering",
            atomic_failure_ordering="failure_ordering",
            atomic_scope="scope",
        ),
    ],
    verify="loom_view_atomic_cmpxchg_verify",
    facts="loom_view_atomic_observation_facts",
    format=[
        Flags("memory_flags"),
        Ref("expected"),
        COMMA,
        Ref("replacement"),
        COMMA,
        Ref("view"),
        IndexList("indices", "static_indices"),
        AttrDict(),
        COLON,
        TypeOf("expected"),
        COMMA,
        TypeOf("view"),
        ARROW,
        ResultType("old"),
    ],
    examples=[
        "%old = view.atomic.cmpxchg %expected, %replacement, %view[%row, %col] {success_ordering = acq_rel, failure_ordering = acquire, scope = workgroup} : i32, view<[%M]x[%N]xi32, %layout> -> i32",
    ],
)

# ============================================================================
# view.prefetch — discardable compiler hint for a future view access
# ============================================================================

view_prefetch = Op(
    name="view.prefetch",
    group=view_ops,
    doc=(
        "Compiler hint for a future access to a logical view origin. Prefetch "
        "has no semantic memory effects and may not fault semantically, but it "
        "is intentionally preserved by ordinary canonicalization/DCE until an "
        "explicit hint-stripping pass removes it."
    ),
    operands=[
        Operand("view", VIEW, role=OperandRole.ACCESS_PATH, doc="Typed view whose address should be prefetched.", observes_reference=True),
        Operand("indices", INDEX, role=OperandRole.ACCESS_PATH, doc="Dynamic logical origin indices.", variadic=True),
    ],
    attrs=[
        AttrDef("intent", ATTR_TYPE_ENUM, enum_def=PrefetchIntent, doc="Required expected future access kind."),
        AttrDef("locality", ATTR_TYPE_ENUM, enum_def=PrefetchLocality, doc="Required target-independent locality hint."),
        AttrDef(
            "static_indices",
            ATTR_TYPE_I64_ARRAY,
            doc="Static logical origin indices with INT64_MIN sentinels for dynamics.",
        ),
    ],
    traits=[HINT],
    interfaces=[CachePolicyInterface(None, None), _memory_access_interface()],
    verify="loom_view_prefetch_verify",
    format=[
        Ref("view"),
        IndexList("indices", "static_indices"),
        AttrDict(),
        COLON,
        TypeOf("view"),
    ],
    examples=[
        "view.prefetch %view[%row, %col] {intent = read, locality = l2} : view<[%M]x[%N]xf32, %layout>",
    ],
)

# ============================================================================
# view.atomic.load/view.atomic.store — scalar observation and publication
# ============================================================================


def _atomic_load_store_attrs(ordering: EnumDef) -> list[AttrDef]:
    return [
        AttrDef("memory_flags", ATTR_TYPE_FLAGS, optional=True, enum_def=AtomicAccessFlags),
        AttrDef("ordering", ATTR_TYPE_ENUM, enum_def=ordering, doc="Required atomic memory ordering."),
        AttrDef("scope", ATTR_TYPE_ENUM, enum_def=AtomicScope, doc="Required atomic synchronization scope."),
        *_indexed_memory_attrs(),
    ]


view_atomic_load = Op(
    name="view.atomic.load",
    group=view_ops,
    doc=(
        "Atomically read one scalar view element at a full-rank logical index. "
        "Each execution is a distinct observation. Ordering is relaxed, acquire, "
        "or sequentially consistent. Target lowering must preserve the element "
        "width and atomicity at the requested scope without a read-modify-write."
    ),
    operands=[
        Operand("view", VIEW, role=OperandRole.ACCESS_PATH, doc="Typed source view."),
        Operand("indices", INDEX, role=OperandRole.ACCESS_PATH, doc="Dynamic logical element indices.", variadic=True),
    ],
    results=[Result("result", BYTE_PATTERN_SCALAR, doc="Fixed-width byte-addressable scalar observed by the atomic load.")],
    attrs=_atomic_load_store_attrs(AtomicLoadOrdering),
    constraints=[SameElementType("view", "result")],
    traits=[OBSERVABLE_EFFECT],
    effects=[Reads("view")],
    contracts=[ContractFamily.MEMORY_ATOMIC],
    interfaces=[CachePolicyInterface(), _memory_access_interface(atomic_ordering="ordering", atomic_scope="scope")],
    effective_traits="loom_view_atomic_load_effective_traits",
    verify="loom_view_atomic_load_verify",
    facts="loom_view_atomic_observation_facts",
    format=[Flags("memory_flags"), Ref("view"), IndexList("indices", "static_indices"), AttrDict(), COLON, TypeOf("view"), ARROW, ResultType("result")],
    examples=[
        "%generation = view.atomic.load %progress[0] {ordering = acquire, scope = system} : view<1xi32> -> i32",
    ],
    eager_execution_cost=0,
)

view_atomic_store = Op(
    name="view.atomic.store",
    group=view_ops,
    doc=(
        "Atomically write one scalar view element at a full-rank logical index. "
        "Each execution is a distinct publication. Ordering is relaxed, release, "
        "or sequentially consistent. Target lowering must preserve the element "
        "width and atomicity at the requested scope without an exchange."
    ),
    operands=[
        Operand("value", BYTE_PATTERN_SCALAR, doc="Fixed-width byte-addressable scalar to publish."),
        Operand("view", VIEW, role=OperandRole.ACCESS_PATH, doc="Typed destination view."),
        Operand("indices", INDEX, role=OperandRole.ACCESS_PATH, doc="Dynamic logical element indices.", variadic=True),
    ],
    attrs=_atomic_load_store_attrs(AtomicStoreOrdering),
    constraints=[SameElementType("value", "view")],
    traits=[OBSERVABLE_EFFECT],
    effects=[Writes("view")],
    contracts=[ContractFamily.MEMORY_ATOMIC],
    interfaces=[CachePolicyInterface(), _memory_access_interface(value="value", atomic_ordering="ordering", atomic_scope="scope")],
    effective_traits="loom_view_atomic_store_effective_traits",
    verify="loom_view_atomic_store_verify",
    format=[Flags("memory_flags"), Ref("value"), COMMA, Ref("view"), IndexList("indices", "static_indices"), AttrDict(), COLON, TypeOf("value"), COMMA, TypeOf("view")],
    examples=[
        "view.atomic.store %generation, %progress[0] {ordering = release, scope = system} : i32, view<1xi32>",
    ],
    eager_execution_cost=0,
)

# ============================================================================
# view.bitcast — zero-copy storage reinterpretation
# ============================================================================

view_bitcast = Op(
    name="view.bitcast",
    group=view_ops,
    doc=(
        "Reinterpret a dense contiguous byte span with another view type. "
        "Source and result must have no encoding, byte-addressable scalar "
        "elements, and provably equal total bit counts. Shapes may differ, "
        "including common SSA dimension factors. The storage root, byte "
        "origin, memory space, access rights, and borrowed lifetime are "
        "unchanged; this operation allocates, copies, and synchronizes nothing. "
        "Element accesses use the target's memory byte order. Result alignment "
        "qualifiers govern executed accesses and establish no address facts."
    ),
    operands=[Operand("source", VIEW, doc="Dense source view to reinterpret.")],
    results=[Result("result", VIEW, doc="Reinterpreted alias of the same byte span.")],
    constraints=[TotalBitCountEqual("source", "result")],
    traits=[PURE, REFINABLE_RESULT_TYPE_REFS, VALUE_ALIAS],
    verify="loom_view_bitcast_verify",
    facts="loom_view_reinterpret_facts",
    format=[Ref("source"), COLON, TypeOf("source"), ARROW, ResultType("result")],
    examples=[
        "%bytes = view.bitcast %words : view<7168xi32> -> view<28672xi8>",
        "%bytes = view.bitcast %words : view<[%count]xi32> -> view<[%count]x4xi8>",
    ],
)

# ============================================================================
# Registry
# ============================================================================

view_duplicate = value_duplication_op(
    "view.duplicate",
    group=view_ops,
    carrier=VIEW,
    doc=(
        "Create another local owner of a view and the dynamic dimensions and "
        "encoding referenced by its type. The duplicate addresses the same "
        "storage while retaining a distinct SSA ownership identity."
    ),
    examples=[
        "%copy = view.duplicate %source : view<4xf32>",
        "%copy_n, %copy_layout, %copy = view.duplicate %n, %layout, %source : index, encoding<layout>, view<[%copy_n]xf32, %copy_layout>",
    ],
)

view_alloca = Op(
    "view.alloca",
    group=view_ops,
    doc=(
        "Allocate frame-owned typed storage and return a view of its elements. "
        "The result type supplies the shape and layout. The allocation and all "
        "derived views borrow the current invocation and cannot escape it. "
        "Reference elements occupy opaque reference cells, never byte-addressable "
        "buffer storage. Scalar contents are unspecified; reference cells start "
        "null. The allocation shares the backing-resource and lifetime contract "
        "of buffer.alloca."
    ),
    operands=[
        Operand(
            "pool",
            POOL,
            optional=True,
            doc="Borrowed resource providing the allocation's backing storage.",
        ),
    ],
    results=[
        Result("result", VIEW, allocates=True, frame_owned=True, doc="Borrowed view of fresh frame-owned storage."),
    ],
    attrs=[
        AttrDef("base_alignment", ATTR_TYPE_I64, optional=True, doc="Minimum byte alignment of the storage base, defaulting to one."),
        AttrDef("memory_space", ATTR_TYPE_ENUM, enum_def=MemorySpace, doc="Allocatable scratch memory space for the root."),
    ],
    ownership_effects=[Borrow("pool"), BorrowedResult("result")],
    verify="loom_view_alloca_verify",
    facts="loom_view_alloca_facts",
    format=[
        TemplateParam("memory_space"),
        OptionalGroup([Clause("pool", Ref("pool"))], anchor="pool"),
        OptionalGroup([Clause("align", Attr("base_alignment"))], anchor="base_alignment"),
        COLON,
        ResultType("result"),
    ],
    examples=[
        "%values = view.alloca<private> : view<16xi64>",
        "%objects = view.alloca<private> : view<16xptr<@Object>>",
        "%tile = view.alloca<workgroup> pool(%memory) align(64) : view<16x32xf32>",
    ],
)

view_assume_alignment = Op(
    "view.assume.alignment",
    group=view_ops,
    doc=(
        "Promise a minimum byte alignment at the first byte of each view, "
        "after its displacement from the storage base. Each result preserves "
        "the corresponding view's type, storage, and byte range. The promise "
        "does not change the alignment required by element accesses."
    ),
    operands=[Operand("views", VIEW, variadic=True, doc="Views whose first byte has the stated alignment.")],
    results=[Result("results", VIEW, variadic=True, doc="Same views with refined address alignment.")],
    attrs=[AttrDef("minimum_alignment", ATTR_TYPE_I64, doc="Positive power-of-two alignment in bytes.")],
    constraints=[VariadicValuesMatch("views", "results")],
    traits=[PURE, FACT_IDENTITY],
    verify="loom_view_assume_alignment_verify",
    facts="loom_view_assume_alignment_facts",
    format=[Refs("views"), AttrDict(), COLON, TypesOf("results")],
    examples=["%aligned = view.assume.alignment %payload {minimum_alignment = 16} : view<16xi8>"],
)

ALL_VIEW_OPS: tuple[Op, ...] = (
    view_subview,
    view_refine,
    view_load,
    view_store,
    view_atomic_reduce,
    view_atomic_rmw,
    view_atomic_cmpxchg,
    view_prefetch,
    view_atomic_load,
    view_atomic_store,
    view_bitcast,
    view_duplicate,
    view_alloca,
    view_assume_alignment,
)
