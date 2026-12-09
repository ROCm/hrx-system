# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Select AIE2P machine itineraries from the registers each operand encodes."""

from __future__ import annotations

from functools import cache
from itertools import product

from loom.target.arch.amd.xdna.aie.itineraries import RegisterBanks
from loom.target.arch.amd.xdna.aie.schedule import (
    NO_ITINERARY,
    Itinerary,
    RegisterSchedule,
)
from loom.target.arch.amd.xdna.aie2p.core_machine_data import CORE_MACHINE_TABLE
from loom.target.arch.amd.xdna.aie2p.core_schedule_data import CORE_SCHEDULE_TABLE

_FORMS = {row.name: row for row in CORE_MACHINE_TABLE.forms}
_CLASSES = {row.name: row for row in CORE_MACHINE_TABLE.register_classes}
_ITINERARIES = {row.name: row for row in CORE_SCHEDULE_TABLE.itineraries}
_ITINERARIES[NO_ITINERARY.name] = NO_ITINERARY

# AIE2P's ItinRegClassPair rules partition each of these native operands
# into the same banks on every form that uses it. The specialized itinerary
# suffix lists the selected classes in machine operand order.
_AGU = ("eDC", "eDJ", "eDN", "eM", "eP")
_SCALAR = (*_AGU, "eR")
_EXPONENT = ("eEhe", "eEho", "eEle", "eElo")
_CONTROL = (
    "ePackSign",
    "eSRSSign",
    "eUPSSign",
    "eUnpackSign",
    "eVaddSign",
    "mCRF2BMask",
    "mCRF2FMask",
    "mCRF2IMask",
    "mCRFPMask",
    "mCRMCDEn",
    "mCRPackSize",
    "mCRRnd",
    "mCRSCDEn",
    "mCRSRSMode",
    "mCRSat",
    "mCRUPSMode",
    "mCRUnpackSize",
)
_MOVE = (
    *_SCALAR,
    *_CONTROL,
    "eS",
    "mCRFPCnvFl2FxMask",
    "mCRFPCnvFx2FlMask",
    "mCRFPNlfMask",
    "mLEm",
    "mLRm",
    "mLSm",
    "mSPm",
    "mSRCarry",
    "mSRF2BFlags",
    "mSRF2FFlags",
    "mSRF2IFlags",
    "mSRFPCnvFl2Fx",
    "mSRFPCnvFx2Fl",
    "mSRFPFlags",
    "mSRFPNlf",
    "mSRFifo_of",
    "mSRFifo_uf",
    "mSRMS0",
    "mSRSRS_of",
    "mSRSS0",
    "mSRSparse_of",
    "mSRUPS_of",
)
_FIFO = ("eLdFifoHReg", "eLdFifoLReg", "mFifoExtra", "mStFifoh", "mStFifol")
_VECTOR_MOVE = (*_FIFO, "eBMHH", "eBMHL", "eBMLH", "eBMLL", "eXe", "eXo")
_BANK_CLASSES = {
    "OP_mAguDst": _AGU,
    "OP_mAguSrc": _SCALAR,
    "OP_mSclMS": _SCALAR,
    "OP_mLdaCg": (*_SCALAR, "mLCaCg"),
    "OP_mLdaScl": (*_SCALAR, *_EXPONENT, "mLRa"),
    "OP_mSclSt": (*_SCALAR, *_EXPONENT, "mLRs"),
    "OP_mCRm": _CONTROL,
    "OP_mMvSclDst": (*_MOVE, "mLCm"),
    "OP_mMvSclDstCg": (*_MOVE, "mLCmCg"),
    "OP_mMvSclSrc": (*_MOVE, "mLCm", "mCoreID"),
    "OP_mFifoHLReg": _FIFO,
    "OP_mMvBMXDst": _VECTOR_MOVE,
    "OP_mMvBMXSrc": _VECTOR_MOVE,
}


# CORE_ID is the only unrefined scalar source. Keep the generic row last
# so the other rows can share per-source and per-destination resources.
_BANKS = {
    operand_type: tuple(
        sorted(banks, key=lambda b: (b == "mCoreID", sorted(_CLASSES[b].candidates)))
    )
    for operand_type, banks in _BANK_CLASSES.items()
}
_REGISTERS = RegisterBanks(CORE_MACHINE_TABLE, _BANKS)


@cache
def _choices(form_name: str) -> tuple[tuple[int, ...], tuple[Itinerary, ...]]:
    form = _FORMS[form_name]
    operands = (*form.outputs, *form.inputs)
    indices = tuple(i for i, op in enumerate(operands) if op.type_name in _BANKS)
    choices = product(*(_BANKS[operands[i].type_name] for i in indices))
    return indices, tuple(
        _ITINERARIES[
            form.itinerary if "mCoreID" in banks else "_".join((form.itinerary, *banks))
        ]
        for banks in choices
    )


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
