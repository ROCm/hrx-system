# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Select AIE2 machine itineraries from the registers each operand encodes."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import product

from loom.target.arch.amd.xdna.aie.itineraries import RegisterBanks
from loom.target.arch.amd.xdna.aie.schedule import (
    NO_ITINERARY,
    Itinerary,
    RegisterSchedule,
)
from loom.target.arch.amd.xdna.aie2.core_machine_data import CORE_MACHINE_TABLE
from loom.target.arch.amd.xdna.aie2.core_schedule_data import CORE_SCHEDULE_TABLE

_FORMS = {row.name: row for row in CORE_MACHINE_TABLE.forms}
_CLASSES = {row.name: row for row in CORE_MACHINE_TABLE.register_classes}
_ITINERARIES = {row.name: row for row in CORE_SCHEDULE_TABLE.itineraries}
_ITINERARIES[NO_ITINERARY.name] = NO_ITINERARY


def _leftover(domain_class: str, *partition_classes: str) -> tuple[str, ...]:
    """Returns registers outside the explicitly partitioned bank classes."""
    covered = set().union(*(_CLASSES[name].candidates for name in partition_classes))
    return tuple(sorted(set(_CLASSES[domain_class].candidates) - covered))


# AIE2's scalar register domains contain fixed special registers that the
# ItinRegClassPair tables do not name. They select the base (unsuffixed)
# itinerary. Explicit banks keep those registers distinct from the
# register-class banks without adding synthetic classes to the machine table.
_MV_SCL_SPECIAL = _leftover("mMvSclDst", "eDC", "eDJ", "eDN", "eM", "eP", "eR", "eS")
_LDA_SPECIAL = _leftover("mLdaScl", "eDC", "eDJ", "eDN", "eM", "eP", "eR")
_LDA_CG_SPECIAL = _leftover("mLdaCg", "eDC", "eDJ", "eDN", "eM", "eP", "eR")
_EXPLICIT_BANKS = {
    "mMvSclSpecial": _MV_SCL_SPECIAL,
    "mLdaSpecial": _LDA_SPECIAL,
    "mLdaCgSpecial": _LDA_CG_SPECIAL,
}

# Operand adapter types whose ItinRegClassPair rules partition the domain.
_BANKS = {
    "OP_mMvSclDst": (
        "eDC",
        "eDJ",
        "eDN",
        "eM",
        "eP",
        "eR",
        "eS",
        "mMvSclSpecial",
    ),
    "OP_mMvSclDstCg": (
        "eDC",
        "eDJ",
        "eDN",
        "eM",
        "eP",
        "eR",
        "eS",
        "mMvSclSpecial",
    ),
    "OP_mLdaScl": ("eDC", "eDJ", "eDN", "eM", "eP", "eR", "mLdaSpecial"),
    "OP_mLdaCg": ("eDC", "eDJ", "eDN", "eM", "eP", "eR", "mLdaCgSpecial"),
    "OP_mMvAMWQDst": ("mAMm", "eWH", "eWL", "mQQm"),
    "OP_mMvAMWQSrc": ("mAMm", "eWH", "eWL", "mQQm"),
    "OP_mMvBMXDst": ("mBMm", "mXm"),
    "OP_mMvBMXSrc": ("mBMm", "mXm"),
    "OP_mWm_1": ("eWH", "eWL"),
}
_REGISTERS = RegisterBanks(CORE_MACHINE_TABLE, _BANKS, _EXPLICIT_BANKS)

_SCALAR_MOVE_SUFFIXES = {
    "eR": "RS",
    "eS": "RS",
    "eP": "P",
    "eM": "M",
    "eDC": "DC",
    "eDJ": "DJ",
    "eDN": "DN",
    "mMvSclSpecial": None,
}
_SCALAR_ADDRESS_SUFFIXES = {
    "eR": "R",
    "eP": "P",
    "eM": "M",
    "eDC": "DC",
    "eDJ": "DJ",
    "eDN": "DN",
    "mLdaSpecial": None,
    "mLdaCgSpecial": None,
}
_VMOV_W_SUFFIXES = {
    "mAMm": "CM",
    "eWH": "WMH",
    "eWL": "WML",
    "mQQm": "Q",
}
_VMOV_X_SUFFIXES = {
    "mBMm": "BM",
    "mXm": "XM",
}
_VCONV_SUFFIXES = {
    "eWH": None,
    "eWL": "WL",
}


@dataclass(frozen=True, slots=True)
class _ItineraryRule:
    """Selects a specialized itinerary from the register banks of operands."""

    suffixes: dict[str, str | None]
    pairs: dict[tuple[str, ...], str] | None = None


_RULES = {
    "II_ADD_NC": _ItineraryRule(_SCALAR_MOVE_SUFFIXES),
    "II_LDA": _ItineraryRule(_SCALAR_ADDRESS_SUFFIXES),
    "II_LDA_POST_1D": _ItineraryRule(_SCALAR_ADDRESS_SUFFIXES),
    "II_LDA_POST_2D": _ItineraryRule(_SCALAR_ADDRESS_SUFFIXES),
    "II_LDA_POST_3D": _ItineraryRule(_SCALAR_ADDRESS_SUFFIXES),
    "II_MOVA": _ItineraryRule(_SCALAR_ADDRESS_SUFFIXES),
    "II_MOV": _ItineraryRule(_SCALAR_MOVE_SUFFIXES),
    "II_MOV_SCL": _ItineraryRule(_SCALAR_MOVE_SUFFIXES),
    "II_VEXTRACT": _ItineraryRule(_SCALAR_MOVE_SUFFIXES),
    "II_VCONVfp32bf16": _ItineraryRule(_VCONV_SUFFIXES),
    "II_VMOV_W": _ItineraryRule(
        _VMOV_W_SUFFIXES,
        {
            ("CM", "CM"): "II_VMOV_W_CM_CM",
            ("CM", "WMH"): "II_VMOV_W_CM_WMH",
            ("CM", "WML"): "II_VMOV_W_CM_WML",
            ("WMH", "CM"): "II_VMOV_W_WMH_CM",
            ("WML", "CM"): "II_VMOV_W_WML_CM",
            ("WMH", "WMH"): "II_VMOV_W_WMH_WMH",
            ("WML", "WML"): "II_VMOV_W_WML_WML",
            ("WMH", "WML"): "II_VMOV_W_WMH_WML",
            ("WML", "WMH"): "II_VMOV_W_WML_WMH",
            ("WML", "Q"): "II_VMOV_W_WML_Q",
            ("WMH", "Q"): "II_VMOV_W_WMH_Q",
            ("Q", "WML"): "II_VMOV_W_Q_WML",
            ("Q", "WMH"): "II_VMOV_W_Q_WMH",
        },
    ),
    "II_VMOV_X": _ItineraryRule(
        _VMOV_X_SUFFIXES,
        {
            ("BM", "BM"): "II_VMOV_X_BM_BM",
            ("XM", "BM"): "II_VMOV_X_XM_BM",
            ("BM", "XM"): "II_VMOV_X_BM_XM",
            ("XM", "XM"): "II_VMOV_X_XM_XM",
        },
    ),
}


@cache
def _choices(form_name: str) -> tuple[tuple[int, ...], tuple[Itinerary, ...]]:
    form = _FORMS[form_name]
    rule = _RULES.get(form.itinerary)
    if rule is None:
        return (), (_ITINERARIES[form.itinerary],)
    operands = (*form.outputs, *form.inputs)
    indices = tuple(i for i, op in enumerate(operands) if op.type_name in _BANKS)
    if not indices:
        return (), (_ITINERARIES[form.itinerary],)
    choices = product(*(_BANKS[operands[i].type_name] for i in indices))
    rows = []
    for selected in choices:
        suffixes = tuple(rule.suffixes[bank] for bank in selected)
        if rule.pairs is not None:
            if any(suffix is None for suffix in suffixes):
                name = form.itinerary
            else:
                name = rule.pairs.get(suffixes, form.itinerary)
        else:
            if len(suffixes) != 1:
                raise ValueError(
                    f"{form_name}: expected one banked operand for {form.itinerary}"
                )
            suffix = suffixes[0]
            name = form.itinerary if suffix is None else f"{form.itinerary}_{suffix}"
        try:
            rows.append(_ITINERARIES[name])
        except KeyError as exc:
            raise ValueError(
                f"{form_name}: missing AIE2 itinerary {name} for {selected}"
            ) from exc
    return indices, tuple(rows)


def register_schedule(
    form_name: str,
    storage_overrides: tuple[tuple[str, str], ...] = (),
    encoding_adapter_overrides: tuple[tuple[str, str], ...] = (),
) -> RegisterSchedule:
    """Returns the timing choices remaining in the allowed storage domain."""
    indices, itineraries = _choices(form_name)
    return _REGISTERS.schedule(
        _FORMS[form_name],
        indices,
        itineraries,
        storage_overrides,
        encoding_adapter_overrides,
    )


@cache
def schedule_variants(
    form_name: str,
) -> tuple[tuple[tuple[tuple[int, str], ...], Itinerary], ...]:
    """Returns each register-bank selection and its exact machine itinerary.

    Static forms yield one empty selection. Register-bank-partitioned forms
    yield the ordered product of native bank names on the operand indices that
    schedule from each register's encoding.
    """

    indices, itineraries = _choices(form_name)
    if not indices:
        return (((), itineraries[0]),)
    operands = (*_FORMS[form_name].outputs, *_FORMS[form_name].inputs)
    choices = product(*(_BANKS[operands[index].type_name] for index in indices))
    return tuple(
        (
            tuple(zip(indices, selection, strict=True)),
            itinerary,
        )
        for selection, itinerary in zip(choices, itineraries, strict=True)
    )


@cache
def static_itinerary(
    form_name: str,
    storage_overrides: tuple[tuple[str, str], ...],
    encoding_adapter_overrides: tuple[tuple[str, str], ...],
) -> Itinerary:
    """Resolves a semantic descriptor whose legal placements cost the same."""

    schedule = register_schedule(
        form_name, storage_overrides, encoding_adapter_overrides
    )
    if schedule.partitions:
        operands = (*_FORMS[form_name].outputs, *_FORMS[form_name].inputs)
        names = ", ".join(operands[p.operand_index].name for p in schedule.partitions)
        raise ValueError(
            f"{form_name}: schedule depends on allocated registers for {names}"
        )
    return schedule.itineraries[0]
