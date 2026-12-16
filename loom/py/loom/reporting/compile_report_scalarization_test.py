# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import pytest

from loom.reporting.compile_report import CompileReportError, parse_compile_report
from loom.reporting.compile_report_expansions import suggest_expansions
from loom.reporting.compile_report_scalarization import suggest_scalarization
from loom.reporting.compile_report_suggestions import (
    CompileReportSuggestionResult,
    build_compile_report_suggestions,
)
from loom.reporting.compile_report_view import (
    build_compile_report_show,
    format_compile_report_show_text,
)


def _row(
    index: int,
    source_op: str,
    *,
    scalarized: bool,
    strategy: str,
    created: int,
) -> dict[str, object]:
    return {
        "index": index,
        "function": "gather_decode_dot",
        "source_op": source_op,
        "source_op_kind": 3611 + index,
        "target_bundle": "core_target",
        "target_config": "core_target",
        "legalizer": "vector" if strategy == "reference" else "aie2p",
        "legalizer_strategy": strategy,
        "mode": "eager",
        "policy": "prefer-native",
        "action": "rewritten",
        "scalarized": scalarized,
        "legalization_outcome": (
            "reference-fallback" if strategy == "reference" else "target-rewrite"
        ),
        "contract_outcome": "unhandled",
        "descriptor_key": None,
        "source_rejection_bits": 0,
        "source_rejection_detail": 0,
        "target_rejection_bits": 0,
        "missing_feature_bits": 0,
        "missing_fact_bits": 0,
        "created_op_count": created,
        "erased_op_count": 1,
    }


def _report(*, details: bool = True) -> dict[str, object]:
    legalization: dict[str, object] = {
        "legal_op_count": 0,
        "rewritten_op_count": 2,
        "scalarized_op_count": 1,
        "target_rewritten_op_count": 1,
        "reference_rewritten_op_count": 1,
        "deferred_op_count": 0,
        "invalid_ir_op_count": 0,
        "unsupported_op_count": 0,
        "unhandled_op_count": 0,
        "count": 2 if details else 0,
    }
    if details:
        legalization["rows"] = [
            _row(
                0,
                "vector.gather",
                scalarized=True,
                strategy="reference",
                created=81,
            ),
            _row(
                1,
                "vector.splat",
                scalarized=False,
                strategy="target",
                created=3,
            ),
        ]
    return {
        "kind": "loom.compile_report",
        "schema_version": 0,
        "mode": "details" if details else "summary",
        "status": {"code": 0, "name": "OK"},
        "entries": {
            "count": 1,
            "rows": [
                {
                    "index": 0,
                    "function": "gather_decode_dot",
                    "source_function": "gather_decode_dot",
                }
            ],
        },
        "target_legalization": legalization,
    }


def test_show_and_suggest_expose_only_explicit_scalarization() -> None:
    document = parse_compile_report(_report(), source="report.json")

    show = build_compile_report_show(document)
    scalarization = show["scalarization"]
    assert scalarization["scalarized_op_count"] == 1
    assert scalarization["rows"] == [
        {
            "index": 0,
            "function": "gather_decode_dot",
            "source_op": "vector.gather",
            "legalizer": "vector",
            "legalizer_strategy": "reference",
            "created_op_count": 81,
            "erased_op_count": 1,
            "net_op_growth": 80,
        }
    ]
    text = format_compile_report_show_text(show)
    assert "Scalar lane expansion" in text
    assert "vector.gather: 81 created, 1 erased (+80 net)" in text
    assert "rooted at vector/reference" in text

    (suggestion,) = suggest_scalarization(document)
    assert suggestion.suggestion_id == "vector.eliminate_scalarization"
    assert suggestion.entry_name == "gather_decode_dot"
    assert "rewrite rooted at vector.gather" in suggestion.action
    assert "created 81 operations" in suggestion.action
    evidence = {fact.path: fact.value for fact in suggestion.evidence}
    assert evidence["target_legalization.rows[0].scalarized"] is True
    assert evidence["target_legalization.rows[0].created_op_count"] == 81


def test_summary_makes_scalarization_visible_and_requests_details() -> None:
    document = parse_compile_report(_report(details=False))

    scalarization = build_compile_report_show(document)["scalarization"]
    assert scalarization == {
        "legalization_op_count": 2,
        "rewritten_op_count": 2,
        "scalarized_op_count": 1,
    }
    (suggestion,) = suggest_scalarization(document)
    assert suggestion.suggestion_id == "vector.inspect_scalarization"
    assert suggestion.entry_name == "gather_decode_dot"
    assert "--compile-report=details" in suggestion.action


def test_large_rewrite_without_scalarization_does_not_trigger_a_finding() -> None:
    report = _report()
    legalization = report["target_legalization"]
    legalization["scalarized_op_count"] = 0
    legalization["rows"][0]["scalarized"] = False
    document = parse_compile_report(report)

    assert "scalarization" not in build_compile_report_show(document)
    assert suggest_scalarization(document) == ()


def test_rejects_scalarization_count_that_disagrees_with_rows() -> None:
    report = _report()
    report["target_legalization"]["scalarized_op_count"] = 2

    with pytest.raises(CompileReportError, match="scalarized_op_count"):
        parse_compile_report(report)


def _transfer(source: str, **details: object) -> dict[str, object]:
    return {
        "proven_bytes": 2,
        "required_bytes": 4,
        "lane_count": 4,
        "address_source": source,
        "value_id": 50,
        **details,
    }


def _transfer_report(*transfers: dict[str, object]) -> dict[str, object]:
    report = _report()
    section = report["target_legalization"]
    section["alignment_limited_op_count"] = len(transfers)
    for field in (
        "count",
        "rewritten_op_count",
        "scalarized_op_count",
        "target_rewritten_op_count",
    ):
        section[field] += len(transfers)
    for i, fact in enumerate(transfers, start=2):
        row = _row(i, "vector.load", scalarized=True, strategy="target", created=5)
        row["legalizer"] = "spirv"
        row["contract_outcome"] = "unsupported"
        row["transfer_alignment"] = fact
        section["rows"].append(row)
    return report


def test_alignment_advice_groups_repeated_sites_and_keeps_arguments_separate() -> None:
    first = _transfer(
        "buffer",
        value_name="arena",
        argument_index=0,
        filename="model.loom",
        line=42,
        column=7,
    )
    document = parse_compile_report(
        _transfer_report(
            first,
            _transfer("buffer", lane_count=2, argument_index=0),
            _transfer("buffer", value_id=55, value_name="output", argument_index=1),
            _transfer("view", value_id=88, value_name="slice"),
        )
    )
    show = build_compile_report_show(document)
    assert show["scalarization"]["alignment_limited_op_count"] == 4
    assert show["scalarization"]["rows"][0]["transfer_alignment"] == first
    text = format_compile_report_show_text(show)
    assert "%arena (argument 0) at model.loom:42:7" in text
    assert "2 B proven, 4 B required for 4 lanes" in text

    result = CompileReportSuggestionResult(
        "source", None, suggest_scalarization(document)
    )
    buffer, output, view, gather = build_compile_report_suggestions(document, result)[
        "findings"
    ]
    assert buffer["id"] == view["id"] == "vector.transfer_alignment"
    assert buffer["match_count"] == 2
    assert "%output (argument 1)" in output["action"]
    assert "%arena (argument 0) at model.loom:42:7" in buffer["action"]
    assert "unchecked buffer.assume.alignment" in buffer["action"]
    assert "{minimum_alignment = 4} is valid only if every caller" in buffer["action"]
    evidence = buffer["evidence"]
    assert (
        evidence["target_legalization.rows[2].transfer_alignment.required_bytes"] == 4
    )
    assert "view.assume.alignment" in view["action"]
    assert "every slice start" in view["action"]
    assert gather["id"] == "vector.eliminate_scalarization"
    expanded = build_compile_report_suggestions(
        document, result, expand="vector.transfer_alignment"
    )
    assert expanded["match_count"] == 4
    assert "through argument 0" in expanded["findings"][1]["action"]


def test_index_and_layout_do_not_suggest_an_alignment_promise() -> None:
    document = parse_compile_report(
        _transfer_report(_transfer("index"), _transfer("layout"))
    )
    index, layout, _ = suggest_scalarization(document)
    assert "indices and strides" in index.action
    assert "value ID 50" in index.action
    assert "misaligned address" in layout.action
    assert ".assume" not in index.action + layout.action


def test_summary_identifies_alignment_as_actionable_without_inventing_a_proof() -> None:
    report = _report(details=False)
    report["target_legalization"]["alignment_limited_op_count"] = 1
    document = parse_compile_report(report)
    show = build_compile_report_show(document)
    assert "alignment_limited=1" in format_compile_report_show_text(show)
    (suggestion,) = suggest_scalarization(document)
    assert suggestion.suggestion_id == "vector.transfer_alignment"
    assert "--compile-report=details" in suggestion.action
    assert "minimum_alignment" not in suggestion.action


def test_invalid_or_inconsistent_transfer_evidence_is_rejected() -> None:
    for change in (
        {"proven_bytes": 0},
        {"required_bytes": 2},
        {"required_bytes": 7},
        {"lane_count": 1},
        {"address_source": "unknown"},
        {"value_id": None},
    ):
        report = _transfer_report(_transfer("buffer", **change))
        with pytest.raises(CompileReportError, match="transfer_alignment"):
            parse_compile_report(report)
    report = _transfer_report(_transfer("buffer"))
    report["target_legalization"]["alignment_limited_op_count"] = 0
    with pytest.raises(CompileReportError, match="alignment_limited_op_count"):
        parse_compile_report(report)
    report["target_legalization"]["rows"][2]["scalarized"] = False
    with pytest.raises(CompileReportError, match="transfer_alignment"):
        parse_compile_report(report)


def _scalar_plan(index: int, payload: int, emitted: int) -> dict[str, object]:
    return {
        "index": index,
        "function": "worker",
        "selection": "plan",
        "source_op": "vector.load",
        "emitted_low_op_count": emitted,
        "transfer_alignment": {
            "value_id": 14,
            "value_name": "tile",
            "filename": "tile.loom",
            "line": index + 7,
            "column": 3,
            "address_source": "layout",
            "proven_bytes": 8,
            "required_bytes": 16,
            "payload_bytes": payload,
        },
    }


def test_plan_minimum_does_not_hide_or_overstate_a_matched_rule() -> None:
    report = _transfer_report(_transfer("layout", proven_bytes=8, required_bytes=16))
    report["target_legalization"]["rows"][2]["created_op_count"] = 9
    report["source_low"] = {
        "selected_op_count": 2,
        "alignment_limited_op_count": 2,
        "count": 2,
        "rows": [_scalar_plan(0, 16, 5), _scalar_plan(1, 64, 19)],
    }
    document = parse_compile_report(report)
    show = build_compile_report_show(document)
    assert show["scalarization"]["alignment_limited_op_count"] == 1
    assert show["expansions"]["alignment_limited_op_count"] == 2
    text = format_compile_report_show_text(show)
    assert text.index("tile.loom:8:3") < text.index("tile.loom:7:3")
    assert "16 B via scalar accesses" in text
    result = CompileReportSuggestionResult(
        "source", None, suggest_scalarization(document)
    )
    plan, rule, _ = build_compile_report_suggestions(document, result)["findings"]
    assert plan["id"] == rule["id"] == "vector.transfer_alignment"
    assert plan["match_count"] == 2
    assert "scalar accesses for 64 B (19 Low operations)" in plan["action"]
    assert "at least 16 B" in plan["action"]
    assert ".assume" not in plan["action"]
    assert "4-lane" in rule["action"]
    assert plan["evidence"]["source_low.rows[1].emitted_low_op_count"] == 19
    expanded = build_compile_report_suggestions(document, result, expand=plan["id"])
    assert expanded["match_count"] == 3
    # The unrelated gather still deserves an expansion warning.
    (expansion,) = suggest_expansions(document)
    assert "vector.gather" in expansion.action


def test_plan_summary_requires_no_legalization_section() -> None:
    report = _report(details=False)
    del report["target_legalization"]
    report["source_low"] = {"selected_op_count": 3, "alignment_limited_op_count": 2}
    document = parse_compile_report(report)
    (finding,) = suggest_scalarization(document)
    assert finding.suggestion_id == "vector.transfer_alignment"
    assert "2 vector transfers" in finding.action
    assert "--compile-report=details" in finding.action
    assert "minimum_alignment" not in finding.action
    assert "scalarization" not in build_compile_report_show(document)


def test_rejects_inconsistent_scalar_plan_evidence() -> None:
    report = _report()
    row = _scalar_plan(0, 64, 19)
    report["source_low"] = {"selected_op_count": 1, "count": 1, "rows": [row]}
    with pytest.raises(CompileReportError, match="alignment_limited_op_count"):
        parse_compile_report(report)
    report["source_low"]["alignment_limited_op_count"] = 1
    row["selection"] = "rule"
    with pytest.raises(CompileReportError, match="emitted memory plan"):
        parse_compile_report(report)
    row["selection"] = "plan"
    row["transfer_alignment"]["lane_count"] = 16
    with pytest.raises(CompileReportError, match="transfer_alignment"):
        parse_compile_report(report)
