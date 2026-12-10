# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 worker and primary controller deployment requirements."""

from loom.assembly import AttrDict, SymbolRef, TemplateParam
from loom.dsl import (
    ATTR_TYPE_ENUM,
    ATTR_TYPE_STRING,
    SYMBOL_DEFINE,
    AttrDef,
    Dialect,
    EnumCase,
    EnumDef,
    Op,
    OpPhase,
    SymbolDefinition,
    TargetLikeInterface,
)

aie4_ops = Dialect(
    "aie4",
    dialect_id=0x27,
    doc="AMD XDNA AIE4 target records.",
    default_phase=OpPhase.MODULE_METADATA,
    c_path="target/arch/amd/xdna/aie4",
    register_by_default=False,
    checked_in_headers=False,
)

Aie4TargetKind = EnumDef(
    "Aie4TargetKind",
    [
        EnumCase("core", 1, doc="One compute core using the common AIE4 ISA."),
        EnumCase("array", 2, doc="One primary controller and its tile programs."),
    ],
    doc="Program contract selected by aie4.target.",
)

aie4_target = Op(
    "aie4.target",
    group=aie4_ops,
    doc="Selects the common core ISA or a controller-v1 array program.",
    traits=[SYMBOL_DEFINE],
    interfaces=[
        TargetLikeInterface(
            symbol="symbol",
            selector="kind",
            bundle_table="loom_aie4_target_bundles",
            fact_type="loom_aie4_target_fact_type",
            fact_projector="loom_aie4_target_fact_projector",
        )
    ],
    symbol_def=SymbolDefinition(
        field="symbol",
        name="target",
        interfaces=["target", "record"],
        bytecode_kind="LOOM_SYMBOL_RECORD",
        fact_domain="loom_target_symbol_fact_domain",
    ),
    attrs=[
        AttrDef("symbol", "symbol"),
        AttrDef("kind", ATTR_TYPE_ENUM, enum_def=Aie4TargetKind),
        AttrDef(
            "device_profile",
            ATTR_TYPE_STRING,
            optional=True,
            doc="Exact admitted partition, e.g. amd.xdna.aie4:2x6.",
        ),
    ],
    verify="loom_aie4_target_record_verify",
    format=[TemplateParam("kind"), SymbolRef("symbol"), AttrDict()],
    examples=["aie4.target<core> @tile", "aie4.target<array> @array"],
)

ALL_AIE4_OPS: tuple[Op, ...] = (aie4_target,)
