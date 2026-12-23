# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AMD XDNA AIE2 (Phoenix/NPU1) target records."""

from loom.assembly import AttrDict, SymbolRef, TemplateParam
from loom.dialect.target import target_record_attrs
from loom.dsl import (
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

aie2_ops = Dialect(
    "aie2",
    dialect_id=0x29,
    doc="AMD XDNA AIE2 target records.",
    default_phase=OpPhase.MODULE_METADATA,
    c_path="target/arch/amd/xdna/aie2/ops",
    register_by_default=False,
    checked_in_headers=False,
)

Aie2TargetKind = EnumDef(
    "Aie2TargetKind",
    [
        EnumCase("core", 1, doc="One AIE2 compute-tile core target row."),
        EnumCase("array", 2, doc="One AIE2 logical-array program target row."),
    ],
    doc="AIE2 target row selected by aie2.target.",
    c_type="loom_aie2_target_kind_t",
    c_const_prefix="LOOM_AIE2_TARGET_KIND",
    c_include="loom/target/arch/amd/xdna/aie2/records/target_records.h",
)

aie2_target = Op(
    "aie2.target",
    group=aie2_ops,
    doc=(
        "AMD XDNA AIE2 target record. The selector chooses the owned core "
        "ISA or logical-array program contract."
    ),
    traits=[SYMBOL_DEFINE],
    interfaces=[
        TargetLikeInterface(
            symbol="symbol",
            selector="kind",
            bundle_table="loom_aie2_target_bundles",
            fact_type="loom_aie2_target_fact_type",
            fact_projector="loom_aie2_target_fact_projector",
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
        *target_record_attrs(Aie2TargetKind),
        AttrDef(
            "device_profile",
            ATTR_TYPE_STRING,
            optional=True,
            doc=(
                "Exact admitted Phoenix deployment key, such as "
                "amd.xdna.phoenix.1502_00:2x6."
            ),
        ),
    ],
    verify="loom_aie2_target_record_verify",
    format=[TemplateParam("kind"), SymbolRef("symbol"), AttrDict()],
    examples=["aie2.target<core> @tile", "aie2.target<array> @array"],
)

ALL_AIE2_OPS: tuple[Op, ...] = (aie2_target,)
# AIE2 uses the shared scalar, vector, and Low source types. AIE2P-only FIFO,
# BFP, and sparse-expansion source types are intentionally absent.
ALL_AIE2_TYPES: tuple[object, ...] = ()
