# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Scalar lane rewrites and alignment-limited memory plans in compile reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from loom.reporting.compile_report import (
    CompileReportDocument,
    CompileReportError,
    compile_report_entry_identity,
)
from loom.reporting.compile_report_suggestions import (
    CompileReportSuggestion,
    CompileReportSuggestionEvidence,
)

_PATH = "target_legalization"

_ACTION_COUNT_FIELDS = {
    "legal": "legal_op_count",
    "rewritten": "rewritten_op_count",
    "deferred": "deferred_op_count",
    "reject-invalid-ir": "invalid_ir_op_count",
    "reject-unsupported-final": "unsupported_op_count",
    "unhandled": "unhandled_op_count",
}

_LEGALIZER_STRATEGIES = frozenset(("none", "target", "reference"))
_ADDRESS_SOURCES = frozenset(("buffer", "view", "index", "layout"))
_ALIGNMENT_SUGGESTION = "vector.transfer_alignment"


@dataclass(frozen=True, slots=True)
class CompileReportScalarizationEvent:
    """One source operation expanded through scalar legalization."""

    row_index: int
    function: str
    source_op: str
    legalizer: str
    legalizer_strategy: str
    created_op_count: int
    erased_op_count: int
    transfer_alignment: dict[str, object] | None

    @property
    def net_op_growth(self) -> int:
        """Returns the operation-count delta across the source rewrite lineage."""
        return self.created_op_count - self.erased_op_count


@dataclass(frozen=True, slots=True)
class CompileReportScalarizationInventory:
    """Validated scalarization summary plus detailed source events."""

    legalization_op_count: int
    rewritten_op_count: int
    scalarized_op_count: int
    alignment_limited_op_count: int
    events: tuple[CompileReportScalarizationEvent, ...]


def parse_compile_report_scalarization(
    report: dict[str, object], mode: str, source: str
) -> CompileReportScalarizationInventory | None:
    """Validates and indexes scalarization facts at the report boundary."""
    value = report.get(_PATH)
    if value is None:
        return None
    path = f"{source}.{_PATH}"
    section = _object(value, path)
    action_counts = {
        action: _count(section.get(field), f"{path}.{field}")
        for action, field in _ACTION_COUNT_FIELDS.items()
    }
    legalization_op_count = sum(action_counts.values())
    rewritten_op_count = action_counts["rewritten"]
    scalarized_op_count = _count(
        section.get("scalarized_op_count"), f"{path}.scalarized_op_count"
    )
    if scalarized_op_count > rewritten_op_count:
        raise CompileReportError(
            f"{path}.scalarized_op_count: exceeds rewritten operation count"
        )
    alignment_count = _count(
        section.get("alignment_limited_op_count", 0),
        f"{path}.alignment_limited_op_count",
    )
    if alignment_count > scalarized_op_count:
        raise CompileReportError(
            f"{path}.alignment_limited_op_count: exceeds scalarized operation count"
        )
    target_rewritten_op_count = _count(
        section.get("target_rewritten_op_count"),
        f"{path}.target_rewritten_op_count",
    )
    reference_rewritten_op_count = _count(
        section.get("reference_rewritten_op_count"),
        f"{path}.reference_rewritten_op_count",
    )
    if target_rewritten_op_count + reference_rewritten_op_count != rewritten_op_count:
        raise CompileReportError(
            f"{path}: target and reference rewrite counts do not sum to "
            "rewritten_op_count"
        )

    row_count = _count(section.get("count"), f"{path}.count")
    rows_value = section.get("rows")
    if mode == "summary":
        if rows_value is not None:
            raise CompileReportError(f"{path}.rows: unexpected in summary report")
        return CompileReportScalarizationInventory(
            legalization_op_count=legalization_op_count,
            rewritten_op_count=rewritten_op_count,
            scalarized_op_count=scalarized_op_count,
            alignment_limited_op_count=alignment_count,
            events=(),
        )
    if rows_value is None:
        raise CompileReportError(f"{path}.rows: detailed report is missing rows")
    rows = _array(rows_value, f"{path}.rows")
    if row_count != len(rows):
        raise CompileReportError(f"{path}.count: does not match legalization rows")
    if row_count != legalization_op_count:
        raise CompileReportError(f"{path}.count: does not match action counts")

    events = []
    actual_action_counts = {action: 0 for action in _ACTION_COUNT_FIELDS}
    actual_rewrite_strategy_counts = {"target": 0, "reference": 0}
    actual_alignment_count = 0
    for position, value in enumerate(rows):
        row_path = f"{path}.rows[{position}]"
        row = _object(value, row_path)
        index = _count(row.get("index"), f"{row_path}.index")
        if index != position:
            raise CompileReportError(f"{row_path}.index: expected {position}")
        function = _optional_string(row.get("function"), f"{row_path}.function")
        source_op = _optional_string(row.get("source_op"), f"{row_path}.source_op")
        legalizer = _optional_string(row.get("legalizer"), f"{row_path}.legalizer")
        legalizer_strategy = _choice(
            row.get("legalizer_strategy"),
            f"{row_path}.legalizer_strategy",
            _LEGALIZER_STRATEGIES,
        )
        action = _choice(
            row.get("action"),
            f"{row_path}.action",
            frozenset(_ACTION_COUNT_FIELDS),
        )
        scalarized = _boolean(row.get("scalarized"), f"{row_path}.scalarized")
        created_op_count = _count(
            row.get("created_op_count"), f"{row_path}.created_op_count"
        )
        erased_op_count = _count(
            row.get("erased_op_count"), f"{row_path}.erased_op_count"
        )
        actual_action_counts[action] += 1
        if (
            action == "rewritten"
            and legalizer_strategy in actual_rewrite_strategy_counts
        ):
            actual_rewrite_strategy_counts[legalizer_strategy] += 1

        transfer = None
        if "transfer_alignment" in row:
            if not scalarized:
                raise CompileReportError(
                    f"{row_path}.transfer_alignment: expected a scalarized transfer"
                )
            transfer = parse_transfer_alignment(
                row["transfer_alignment"], f"{row_path}.transfer_alignment"
            )
            actual_alignment_count += 1
        if not scalarized:
            continue
        if action != "rewritten":
            raise CompileReportError(
                f"{row_path}.scalarized: scalarization must be a rewrite"
            )
        if function is None or source_op is None or legalizer is None:
            raise CompileReportError(
                f"{row_path}.scalarized: missing source or legalizer identity"
            )
        events.append(
            CompileReportScalarizationEvent(
                row_index=position,
                function=function,
                source_op=source_op,
                legalizer=legalizer,
                legalizer_strategy=legalizer_strategy,
                created_op_count=created_op_count,
                erased_op_count=erased_op_count,
                transfer_alignment=transfer,
            )
        )

    for action, expected_count in action_counts.items():
        if actual_action_counts[action] != expected_count:
            field = _ACTION_COUNT_FIELDS[action]
            raise CompileReportError(f"{path}.{field}: does not match rows")
    for strategy, expected_count in (
        ("target", target_rewritten_op_count),
        ("reference", reference_rewritten_op_count),
    ):
        if actual_rewrite_strategy_counts[strategy] != expected_count:
            raise CompileReportError(
                f"{path}.{strategy}_rewritten_op_count: does not match rows"
            )
    if len(events) != scalarized_op_count:
        raise CompileReportError(
            f"{path}.scalarized_op_count: does not match scalarized rows"
        )
    if actual_alignment_count != alignment_count:
        raise CompileReportError(
            f"{path}.alignment_limited_op_count: does not match transfer rows"
        )
    return CompileReportScalarizationInventory(
        legalization_op_count=legalization_op_count,
        rewritten_op_count=rewritten_op_count,
        scalarized_op_count=scalarized_op_count,
        alignment_limited_op_count=alignment_count,
        events=tuple(events),
    )


def parse_transfer_alignment(
    value: object, path: str, *, scalar_plan: bool = False
) -> dict[str, object]:
    """Validates an eligible vector rule or the limit of a selected scalar plan."""
    fact = _object(value, path)
    proven = _count(fact.get("proven_bytes"), f"{path}.proven_bytes")
    required = _count(fact.get("required_bytes"), f"{path}.required_bytes")
    if not 0 < proven < required or proven & (proven - 1) or required & (required - 1):
        raise CompileReportError(f"{path}: expected increasing power-of-two alignments")
    if scalar_plan:
        if (
            "lane_count" in fact
            or _count(fact.get("payload_bytes"), f"{path}.payload_bytes") < required
        ):
            raise CompileReportError(f"{path}: expected a vector-sized scalar payload")
    elif (
        "payload_bytes" in fact
        or _count(fact.get("lane_count"), f"{path}.lane_count") < 2
    ):
        raise CompileReportError(f"{path}.lane_count: expected a vector transfer")
    _choice(fact.get("address_source"), f"{path}.address_source", _ADDRESS_SOURCES)
    _count(fact.get("value_id"), f"{path}.value_id")
    _optional_string(fact.get("value_name"), f"{path}.value_name")
    if "argument_index" in fact:
        _count(fact["argument_index"], f"{path}.argument_index")
    if _optional_string(fact.get("filename"), f"{path}.filename"):
        _count(fact.get("line"), f"{path}.line")
        _count(fact.get("column"), f"{path}.column")
    elif "line" in fact or "column" in fact:
        raise CompileReportError(f"{path}.filename: missing for source coordinates")
    return fact


def _event_order(event: CompileReportScalarizationEvent) -> tuple[bool, int, int]:
    # Prefer specific interventions even for short scalarizations.
    return event.transfer_alignment is None, -event.net_op_growth, event.row_index


def _transfer_site(fact: dict[str, object]) -> str:
    name = fact.get("value_name")
    argument = fact.get("argument_index")
    if name:
        address = f"%{name}"
        if argument is not None:
            address += f" (argument {argument})"
    elif argument is not None:
        address = f"argument {argument}"
    else:
        address = f"value ID {fact['value_id']}"
    if fact.get("filename"):
        address += f" at {fact['filename']}"
        if fact["line"]:
            address += f":{fact['line']}"
            if fact["column"]:
                address += f":{fact['column']}"
    return address


def describe_transfer_alignment(fact: dict[str, object]) -> str:
    """Distinguishes a plan's minimum alignment from an eligible rule's width."""
    required = fact["required_bytes"]
    if "payload_bytes" in fact:
        limit = (
            f"{fact['payload_bytes']} B via scalar accesses, "
            f"at least {required} B required for vector access"
        )
    else:
        limit = f"{required} B required for {fact['lane_count']} lanes"
    return (
        f"{_transfer_site(fact)} — {fact['proven_bytes']} B proven, "
        f"{limit} ({fact['address_source']})"
    )


def build_scalarization_show(
    document: CompileReportDocument,
) -> dict[str, object] | None:
    """Builds a prominent view of source operations expanded to scalars."""
    inventory = document.scalarization_inventory
    if inventory is None or inventory.scalarized_op_count == 0:
        return None
    view: dict[str, object] = {
        "legalization_op_count": inventory.legalization_op_count,
        "rewritten_op_count": inventory.rewritten_op_count,
        "scalarized_op_count": inventory.scalarized_op_count,
    }
    if inventory.alignment_limited_op_count:
        view["alignment_limited_op_count"] = inventory.alignment_limited_op_count
    if inventory.events:
        view["rows"] = [
            _event_json(event) for event in sorted(inventory.events, key=_event_order)
        ]
    return view


def append_scalarization_show_text(lines: list[str], view: dict[str, object]) -> None:
    """Appends scalar legalization warnings to a report show view."""
    lines.extend(
        (
            "",
            "Scalar lane expansion",
            (
                f"  scalarized={view['scalarized_op_count']} "
                f"rewritten={view['rewritten_op_count']} "
                f"legalization_ops={view['legalization_op_count']}"
            ),
        )
    )
    if "alignment_limited_op_count" in view:
        lines.append(f"  alignment_limited={view['alignment_limited_op_count']}")
    for row in _rows(view.get("rows", [])):
        lines.append(
            f"  {row['function']} {row['source_op']}: "
            f"{row['created_op_count']} created, {row['erased_op_count']} erased "
            f"({int(row['net_op_growth']):+d} net), rooted at "
            f"{row['legalizer']}/{row['legalizer_strategy']}"
        )
        if "transfer_alignment" in row:
            fact = cast(dict[str, object], row["transfer_alignment"])
            lines.append(f"    {describe_transfer_alignment(fact)}")


def _evidence(
    path: str, **facts: object
) -> tuple[CompileReportSuggestionEvidence, ...]:
    return tuple(
        CompileReportSuggestionEvidence(f"{path}.{field}", value)
        for field, value in facts.items()
    )


def _suggest_transfer_alignment(
    function: str,
    source_op: str,
    path: str,
    fact: dict[str, object],
    *,
    emitted_low_op_count: int | None = None,
) -> CompileReportSuggestion:
    source = fact["address_source"]
    required = fact["required_bytes"]
    proven = fact["proven_bytes"]
    if source in ("buffer", "view"):
        condition = (
            "every caller guarantees it at the buffer start, including suballocations"
            if source == "buffer"
            else "every slice start satisfies it after all offsets and record strides"
        )
        change = (
            f"Offsets from this {source} preserve {required} B. Carry the proof "
            f"from the caller or allocation. The unchecked {source}.assume.alignment "
            f"promise {{minimum_alignment = {required}}} is valid only if {condition}."
        )
    elif source == "index":
        change = (
            "Aligning the view alone is insufficient. Check the byte offset "
            "from the indices and strides. Prove alignment for the full address "
            "or separate aligned accesses from the scalar remainder."
        )
    else:
        change = (
            "The layout guarantees a misaligned address. Change the offset "
            "or packing, or retain the scalar transfer."
        )
    argument = f" argument {fact['argument_index']}" if "argument_index" in fact else ""
    site = f"{source_op} through {_transfer_site(fact)}"
    if emitted_low_op_count is None:
        lanes = cast(int, fact["lane_count"])
        variant = f"{source}{argument} {proven} → {required} B"
        effect = f"{site} scalarized. A {lanes}-lane transfer needs {required} B"
        evidence = _evidence(path, scalarized=True)
        width = {"lane_count": lanes}
        magnitude = lanes
    else:
        payload = cast(int, fact["payload_bytes"])
        variant = f"scalar plan, {source}{argument} {proven} → ≥{required} B"
        effect = (
            f"{site} used scalar accesses for {payload} B "
            f"({emitted_low_op_count} Low operations). "
            f"Vector access requires at least {required} B"
        )
        evidence = _evidence(path, emitted_low_op_count=emitted_low_op_count)
        width = {"payload_bytes": payload}
        magnitude = emitted_low_op_count
    return CompileReportSuggestion(
        suggestion_id=_ALIGNMENT_SUGGESTION,
        entry_name=function,
        variant=variant,
        example_magnitude=magnitude,
        action=(
            f"{effect} alignment at the effective address ({proven} B proven). "
            f"{change} Recompile, inspect the native transfers, and measure runtime."
        ),
        evidence=evidence
        + _evidence(
            f"{path}.transfer_alignment",
            address_source=source,
            proven_bytes=proven,
            required_bytes=required,
            **width,
        ),
    )


def _suggest_summary(
    document: CompileReportDocument, inventory: CompileReportScalarizationInventory
) -> CompileReportSuggestion:
    count = inventory.scalarized_op_count
    limited = inventory.alignment_limited_op_count
    if limited:
        suggestion_id = _ALIGNMENT_SUGGESTION
        action = (
            "Alignment blocked an otherwise eligible vector transfer for "
            f"{limited} of {count} scalarized operations. Recompile with "
            "--compile-report=details to see the addresses, proven alignments, "
            "and target requirements."
        )
        evidence = _evidence(
            _PATH, scalarized_op_count=count, alignment_limited_op_count=limited
        )
    else:
        suggestion_id = "vector.inspect_scalarization"
        action = (
            f"{count} source {'operation' if count == 1 else 'operations'} "
            "expanded into scalar lanes. Recompile with --compile-report=details "
            "to identify each source operation and inspect the final instructions."
        )
        evidence = _evidence(
            _PATH,
            scalarized_op_count=count,
            rewritten_op_count=inventory.rewritten_op_count,
        )
    return CompileReportSuggestion(
        suggestion_id=suggestion_id,
        entry_name=_summary_entry_name(document),
        action=action,
        evidence=evidence,
    )


def _suggest_scalar_plans(
    document: CompileReportDocument,
) -> list[CompileReportSuggestion]:
    inventory = document.expansion_inventory
    count = inventory.alignment_limited_op_count
    if count and not inventory.scalar_transfer_rows:
        return [
            CompileReportSuggestion(
                suggestion_id=_ALIGNMENT_SUGGESTION,
                entry_name=_summary_entry_name(document),
                variant="scalar plans",
                action=(
                    f"{count} vector {'transfer' if count == 1 else 'transfers'} "
                    "used scalar accesses below the minimum vector alignment. "
                    "Recompile with --compile-report=details to see each address, "
                    "alignment requirement, and Low operation count."
                ),
                evidence=_evidence("source_low", alignment_limited_op_count=count),
            )
        ]
    return [
        _suggest_transfer_alignment(
            str(row["function"]),
            str(row["source_op"]),
            f"source_low.rows[{row['index']}]",
            cast(dict[str, object], row["transfer_alignment"]),
            emitted_low_op_count=cast(int, row["emitted_low_op_count"]),
        )
        for row in inventory.scalar_transfer_rows
    ]


def suggest_scalarization(
    document: CompileReportDocument,
) -> tuple[CompileReportSuggestion, ...]:
    """Prioritizes concrete transfer findings from either stage."""
    suggestions = _suggest_scalar_plans(document)
    inventory = document.scalarization_inventory
    if inventory is None or inventory.scalarized_op_count == 0:
        return tuple(suggestions)
    if not inventory.events:
        return (*suggestions, _suggest_summary(document, inventory))

    for event in sorted(inventory.events, key=_event_order):
        path = f"{_PATH}.rows[{event.row_index}]"
        if event.transfer_alignment is not None:
            suggestions.append(
                _suggest_transfer_alignment(
                    event.function, event.source_op, path, event.transfer_alignment
                )
            )
            continue
        suggestions.append(
            CompileReportSuggestion(
                suggestion_id="vector.eliminate_scalarization",
                entry_name=event.function,
                variant=event.source_op,
                action=(
                    f"The rewrite rooted at {event.source_op} in "
                    f"{event.function} created {event.created_op_count} "
                    f"operations and erased {event.erased_op_count} "
                    f"({event.net_op_growth:+d} net) while expanding vector "
                    "semantics into scalar lanes. Check whether the final "
                    "instructions still operate on individual lanes. Compare "
                    "vector alternatives at fixed workload, including code size, "
                    "register pressure, spills, and measured runtime."
                ),
                evidence=_evidence(
                    path,
                    scalarized=True,
                    source_op=event.source_op,
                    legalizer=event.legalizer,
                    legalizer_strategy=event.legalizer_strategy,
                    created_op_count=event.created_op_count,
                    erased_op_count=event.erased_op_count,
                ),
            )
        )
    return tuple(suggestions)


def _summary_entry_name(document: CompileReportDocument) -> str:
    for field in ("target_export", "function", "module"):
        value = document.report.get(field)
        if isinstance(value, str) and value:
            return value
    if len(document.entries) == 1:
        return compile_report_entry_identity(document.entries[0]).display_name()
    return "<report>"


def _event_json(event: CompileReportScalarizationEvent) -> dict[str, object]:
    row: dict[str, object] = {
        "index": event.row_index,
        "function": event.function,
        "source_op": event.source_op,
        "legalizer": event.legalizer,
        "legalizer_strategy": event.legalizer_strategy,
        "created_op_count": event.created_op_count,
        "erased_op_count": event.erased_op_count,
        "net_op_growth": event.net_op_growth,
    }
    if event.transfer_alignment is not None:
        row["transfer_alignment"] = event.transfer_alignment
    return row


def _object(value: object, path: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise CompileReportError(f"{path}: expected object")
    return value


def _array(value: object, path: str) -> list[object]:
    if not isinstance(value, list):
        raise CompileReportError(f"{path}: expected array")
    return value


def _count(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CompileReportError(f"{path}: expected nonnegative integer")
    return value


def _boolean(value: object, path: str) -> bool:
    if not isinstance(value, bool):
        raise CompileReportError(f"{path}: expected boolean")
    return value


def _optional_string(value: object, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise CompileReportError(f"{path}: expected nonempty string or null")
    return value


def _choice(value: object, path: str, choices: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise CompileReportError(f"{path}: unsupported value")
    return value


def _rows(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise TypeError("invalid internal scalarization row array")
    return value
