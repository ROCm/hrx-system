# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Finite controller-v1 array instructions.

Coordinates name logical rows. Addresses and lengths are in bytes. A binding
index selects an invocation argument. A standalone dma.load or dma.store
moves one record and completes before the next instruction.

The optional word dimensions describe the binding side of each record. D0
visits consecutive 32-bit words. Each additional dimension supplies a wrap
count for its inner dimension and a step in words for its own coordinates.
The final count follows from the record length. SRAM records are contiguous.

An optional window moves the binding base by window_stride bytes after
window_periods visits to the address period. After window_count windows
the base returns to its starting address. The FIFO contains complete
traversals. The three window fields are present together.

dma.group N declares that the next N transfers are independent. They may
share reads. A written range must be disjoint from every other access in
the group. All members complete before the next instruction.

A program.run completes on one tile. Its optional storage_bytes field reserves
a leading byte range of tile SRAM for resident data. The core's local
reservations must fit outside that range. program.group N declares that the next
N runs are independent and use distinct tiles. Every core starts at its entry
point after all required programs are installed. The group joins before the
next instruction. Within an invocation, each tile retains its program until
a run replaces it. Every invocation installs its first program on each tile.

Between program.run and its FIFOs, program.address specifies an eight-byte
slot in the core's reserved SRAM. After any DMA task writer finishes, each
run initializes the slot with the original binding address, low word first.
No bytes of the binding are read or written.

column.begin through column.end declares independent column sequences. Within
the region, each controller finishes its own transfers and workers in order.
A column may start its next group while another column is still running.
Accesses ordered only by the region's closing join must be independent across
columns. Shared circuits and cascades still synchronize their endpoints.

fifo.load and fifo.store extend the immediately preceding run. Each connects
its own shim engine to a ring on the worker's tile. Both endpoints execute
concurrently with the core. A record is length bytes. The binding address
restarts every period records and the local address every capacity records.
The core and DMA exchange credits on free_lock and free_lock + 1. The group
joins all cores and both ends of every stream before reusing the placement.

fifo.load.chain and fifo.store.chain give the record's local start, number
of pieces (at least two) and ring parameters. That many fifo.piece commands follow
in byte order. Each names a binding, origin, length and word traversal. Its
origin advances by binding_stride bytes and restarts after period records.
Each piece occupies one shim descriptor. The core DMA takes and returns
one credit for their concatenation.

fifo.limit precedes a direct load, store, chain or interleaved output.
An aligned selector word in tile (value_column, value_row) gives the
live number of records in units of value_unit. Zero transfers nothing.
The value must be divisible by value_unit and describe at most records.
value_program prepares one queue write for the entire traversal.

fifo.load.indexed and fifo.store.indexed add one unsigned byte displacement
to the relocated binding address before enabling the shim. Its source is
the aligned word at value_offset in tile (value_column, value_row). The
binding must cover the full traversal even at value_maximum. The program
must supply a word-aligned displacement in that range before the run.

fifo.load.segments and fifo.store.segments stream records / period
segments. Each starts at its own displacement, advancing
value_stride bytes between displacement fields. Optional words_offset and
words_stride select the count of 32-bit words in each segment on the same
tile. Every count must describe one to period whole records. The core must
consume or produce their sum. value_extent bounds the displacement plus
the actual byte extent of every segment, relative to binding_offset. All
fields remain immutable through the run.

fifo.load.list and fifo.store.list select up to records / period segments
from one compute tile. value_count bounds the outer loop in units of
value_step. An absent bound selects all segments. value_width is zero for
a fixed origin, four or eight for an unsigned byte displacement.
value_limit and value_limit_stride can supply a second bound in units of
value_unit per record. Empty selections transfer no records. value_program
executes on the selector tile before the group and emits an ordered task
list to the private column range at via_offset. It receives a 64-byte
argument record above all resident data. Only the selected tasks use the
shim ring. The group joins their completion before releasing either range.
A pitched list uses window_count rows at window_stride bytes. The selected
length of each row is an exact multiple of window_group FIFO records.
The writer derives both the total length and the row wrap in the same task.

fifo.transpose visits precedes a list whose selected segments fill one
column panel. A segment supplies period pieces of length bytes, one
per band. Each local FIFO record concatenates the selected pieces of
one band. The list is nonempty and has no per-segment length or window.
The panel immediately follows the completion word in column SRAM.
On input the core receives all bands visits times. On output it
publishes them once. With a live count the writer returns the core
length, column length and band stride in its first three argument words.

fifo.replay.indexed and fifo.drain.indexed use one selected segment in
column SRAM at via_offset. The shim transfers the segment once. An
optional words_offset shortens it to a positive number of whole
records. Replay sends that same prefix records / period times. A drain
has records = period and writes only the selected prefix after the
worker finishes. The displacement and length remain borrowed through
the last transfer.

Each selected segment can retain the record's word dimensions and the
binding stride between records. The dimensions are set once on each shim
descriptor. Changing the displacement or shortening the segment selects
whole records in that layout. value_extent includes the gaps up to the
last addressed word. This traversal must fit one descriptor execution.

With a directly loaded word count, window_count and window_stride split the
segment into equal contiguous prefixes at a fixed byte pitch. Both the
period and the live word count cover all rows. Each row contains whole
records. The count of rows divides 4096 and the word count is a positive
multiple of 4096 below 2^24. Column SRAM holds just the packed prefixes.

fifo.replay gathers one binding period into column SRAM at via_offset,
disjoint from other live storage. A fixed period is loaded before the
group starts. An advancing window keeps both circuits live. The next
window replaces the panel only after the column sender finishes all its
visits. A zero binding stride needs only one scratch record.

fifo.preload gathers every distinct window before the cores start. Its
scratch at via_offset holds window_count packed periods in binding order.
The column sender repeats a period window_periods times, advances to the
next, and wraps to the first on subsequent traversals. The binding must
remain stable throughout the group. No live shim sender is required.

fifo.drain holds all records published by a worker in the same kind of
column scratch. After the cores and their streams finish, the shim scatters
the packed records to the binding. The group joins these writes. The binding
bytes must be private to the writer until the group completes.

fifo.receive branches an earlier binding input to a different core
of the same group. A cross-column circuit turns on the receiving core's row.
The source index counts FIFO instructions from zero in the enclosing program
group. Each receiver supplies its own ring and locks.

fifo.link connects two workers of the same program.group. It follows the
last program.run and its binding FIFOs. Source and sink are zero-based
indices of program.run in the group. Each end has its own local offset,
slot stride, capacity and free/ready lock pair. The DMA carries records
in order from the source ring to the sink ring.

fifo.interleave and a later fifo.send combine two outputs in one column.
Each producer publishes records of length bytes. The shim stores pairs, with
the binding word dimensions applying to the entire 2 * length bytes. via_part
chooses the first producer's half (0 or 1) and sink in fifo.send names the
fifo.interleave by its FIFO index. Each half has two credited slots in the
4 * length bytes of column scratch at via_offset. A producer may wait for its
peer to finish an earlier record. The group joins the last shim write.
"""

from pathlib import Path

from loom.target.low_descriptors import (
    AsmForm,
    AsmImmediate,
    Descriptor,
    DescriptorFlag,
    DescriptorSet,
    Effect,
    EffectKind,
    Immediate,
    ImmediateFlag,
    ImmediateKind,
    IssueUse,
    LatencyKind,
    ModelQuality,
    Resource,
    ResourceKind,
    ScheduleClass,
)

_KEY = "amd.xdna.aie4.array"
_FIELD_BITS = {
    "binding_offset": 57,
    "records": 64,
    "value_extent": 57,
    "via_part": 1,
    "window_count": 64,
    "window_periods": 64,
    "window_stride": 57,
}
_SCHEDULE = f"{_KEY}.schedule"
_CONTROL = f"{_KEY}.control"

# Trailing pairs in canonical dictionary order. A record uses a prefix.
_WORD_DIMENSIONS = tuple(
    field
    for axis in range(3)
    for field in (f"word_d{axis}_wrap", f"word_d{axis + 1}_step")
)
_WINDOW = ("window_count", "window_periods", "window_stride")
_TRAVERSAL = _WINDOW + _WORD_DIMENSIONS
_WORD_COUNT = ("words_offset", "words_stride")
_SELECTED_ROWS = ("window_count", "window_stride")

# Both an SRAM offset of zero and reusing one length word (zero stride)
# are meaningful. Use an unaligned value for absence so printing a
# counted transfer preserves both fields.
_DEFAULTS = {
    **dict.fromkeys(("storage_bytes", "window_group", *_TRAVERSAL), 0),
    **dict.fromkeys(_WORD_COUNT, 2**32 - 1),
}


def _operation(
    name: str, fields: tuple[str, ...], attributes: tuple[str, ...] = ()
) -> Descriptor:
    return Descriptor(
        key=f"{_KEY}.{name}",
        mnemonic=name,
        semantic_tag=f"array.{name}",
        operands=(),
        immediates=tuple(
            Immediate(
                field,
                ImmediateKind.ORDINAL,
                bit_width=32,
                unsigned_max=2**32 - 1,
                flags=(ImmediateFlag.SYMBOLIC,),
            )
            if field in ("entry", "value_program")
            else Immediate(
                field,
                ImmediateKind.UNSIGNED,
                bit_width=64,
                flags=(ImmediateFlag.DEFAULT_VALUE,) if field in _DEFAULTS else (),
                default_value=_DEFAULTS.get(field, 0),
                unsigned_max=(1 << _FIELD_BITS.get(field, 32)) - 1,
            )
            for field in fields + attributes
        ),
        asm_forms=(
            AsmForm(
                mnemonic=name,
                immediates=tuple(AsmImmediate(field) for field in fields),
            ),
        ),
        effects=(Effect(EffectKind.CALL),),
        flags=(DescriptorFlag.SIDE_EFFECTING,),
        schedule_class=_SCHEDULE,
    )


_TRANSFER = ("binding", "binding_offset", "column", "row", "tile_offset", "length")
_RECORD = ("binding", "binding_offset", "tile_offset", "length")
_SLOTS = ("capacity", "tile_stride", "free_lock")
_RING = ("records", "period", "binding_stride", *_SLOTS)
_VIA_COLUMN = (*_RING, "via_offset", *_TRAVERSAL)
_DISPLACEMENT = (
    *_RING,
    "value_column",
    "value_row",
    "value_offset",
)
_INDEXED = (*_DISPLACEMENT, "value_maximum", *_TRAVERSAL)
_SEGMENTS = (
    *_DISPLACEMENT,
    "value_extent",
    "value_stride",
    *_WORD_COUNT,
    *_SELECTED_ROWS,
    *_WORD_DIMENSIONS,
)
_SELECTED = (
    *_DISPLACEMENT,
    "value_extent",
    "via_offset",
    "words_offset",
    *_SELECTED_ROWS,
    *_WORD_DIMENSIONS,
)
_LIST = (
    *_DISPLACEMENT,
    "value_extent",
    "value_stride",
    "value_width",
    "value_count",
    "value_step",
    "value_program",
    "via_offset",
    "value_unit",
    "value_limit",
    "value_limit_stride",
    "window_count",
    "window_group",
    "window_stride",
    *_WORD_DIMENSIONS,
)

AIE4_ARRAY_DESCRIPTOR_SET = DescriptorSet(
    key=_KEY,
    inline_schedule_model_key=_KEY,
    target_key="amd.xdna.aie4",
    feature_key=f"{_KEY}.v1",
    c_header_path=Path("loom/src/loom/target/arch/amd/xdna/aie4/array_descriptors.h"),
    c_source_path=Path("loom/src/loom/target/arch/amd/xdna/aie4/array_descriptors.c"),
    header_guard="LOOM_TARGET_ARCH_AMD_XDNA_AIE4_ARRAY_DESCRIPTORS_H_",
    public_header="loom/target/arch/amd/xdna/aie4/array_descriptors.h",
    function_name="loom_aie4_array_descriptor_set",
    c_table_prefix="Aie4Array",
    c_enum_prefix="AIE4_ARRAY",
    generator_version=1,
    reg_classes=(),
    resources=(Resource(_CONTROL, capacity_per_cycle=1, kind=ResourceKind.CONTROL),),
    schedule_classes=(
        ScheduleClass(
            _SCHEDULE,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_CONTROL, cycles=1, units=1),),
            model_quality=ModelQuality.EXACT,
        ),
    ),
    descriptors=(
        _operation("dma.load", _TRANSFER, _WORD_DIMENSIONS),
        _operation("dma.store", _TRANSFER, _WORD_DIMENSIONS),
        _operation("program.run", ("entry", "column", "row"), ("storage_bytes",)),
        _operation("program.group", ("count",)),
        _operation("dma.group", ("count",)),
        _operation("fifo.load", _RECORD, _RING + _TRAVERSAL),
        _operation("fifo.store", _RECORD, _RING + _TRAVERSAL),
        _operation("fifo.replay", _RECORD, _VIA_COLUMN),
        _operation("fifo.receive", ("source", "tile_offset"), _SLOTS),
        _operation("fifo.drain", _RECORD, _VIA_COLUMN),
        _operation(
            "fifo.interleave",
            _RECORD,
            (*_RING, "via_offset", "via_part", *_TRAVERSAL),
        ),
        _operation("fifo.send", ("sink", "tile_offset"), _SLOTS),
        _operation("fifo.load.indexed", _RECORD, _INDEXED),
        _operation("fifo.store.indexed", _RECORD, _INDEXED),
        _operation("fifo.load.segments", _RECORD, _SEGMENTS),
        _operation("fifo.store.segments", _RECORD, _SEGMENTS),
        _operation("fifo.load.list", _RECORD, _LIST),
        _operation("fifo.store.list", _RECORD, _LIST),
        _operation(
            "fifo.link",
            ("source", "sink", "length"),
            (
                "records",
                "source_offset",
                "source_capacity",
                "source_stride",
                "source_lock",
                "sink_offset",
                "sink_capacity",
                "sink_stride",
                "sink_lock",
            ),
        ),
        _operation("fifo.preload", _RECORD, _VIA_COLUMN),
        _operation("fifo.replay.indexed", _RECORD, _SELECTED),
        _operation("fifo.drain.indexed", _RECORD, _SELECTED),
        _operation("column.begin", ()),
        _operation("column.end", ()),
        _operation("program.address", ("binding", "tile_offset")),
        _operation("fifo.load.chain", ("tile_offset", "pieces"), ("records", *_SLOTS)),
        _operation("fifo.store.chain", ("tile_offset", "pieces"), ("records", *_SLOTS)),
        _operation(
            "fifo.piece",
            ("binding", "binding_offset", "length"),
            ("period", "binding_stride", *_WORD_DIMENSIONS),
        ),
        _operation(
            "fifo.limit",
            ("value_column", "value_row", "value_limit", "value_unit", "value_program"),
        ),
        _operation("fifo.transpose", ("visits",)),
    ),
    requires_explicit_asm_surface=True,
)
