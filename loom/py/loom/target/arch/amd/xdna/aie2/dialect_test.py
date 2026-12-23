# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from loom.target.arch.amd.xdna.aie2.dialect import (
    ALL_AIE2_OPS,
    ALL_AIE2_TYPES,
    Aie2TargetKind,
    aie2_ops,
    aie2_target,
)


def test_aie2_dialect_owns_only_target_record_surface() -> None:
    assert aie2_ops.name == "aie2"
    assert aie2_ops.dialect_id == 0x29
    assert tuple(op.name for op in ALL_AIE2_OPS) == ("aie2.target",)
    assert ALL_AIE2_TYPES == ()
    assert tuple(case.keyword for case in Aie2TargetKind.cases) == ("core", "array")
    assert tuple(case.value for case in Aie2TargetKind.cases) == (1, 2)


def test_aie2_target_record_supports_shared_overrides() -> None:
    attrs = {attr.name: attr for attr in aie2_target.attrs}
    assert set(attrs) == {
        "symbol",
        "kind",
        "codegen_format",
        "artifact_format",
        "default_pointer_bitwidth",
        "index_bitwidth",
        "offset_bitwidth",
        "max_workgroup_size_x",
        "max_workgroup_size_y",
        "max_workgroup_size_z",
        "max_flat_workgroup_size",
        "max_workgroup_storage_bytes",
        "subgroup_size",
        "execution_unit_count",
        "max_grid_size_x",
        "max_grid_size_y",
        "max_grid_size_z",
        "max_flat_grid_size",
        "max_workgroup_count_x",
        "max_workgroup_count_y",
        "max_workgroup_count_z",
        "memory_space_generic",
        "memory_space_global",
        "memory_space_workgroup",
        "memory_space_constant",
        "memory_space_private",
        "memory_space_host",
        "memory_space_descriptor",
        "abi",
        "export_symbol",
        "linkage",
        "contract_set_key",
        "contract_feature_bits",
        "device_profile",
    }


def test_aie2_dialect_excludes_aie2p_only_source_features() -> None:
    names = {
        aie2_ops.name,
        *(op.name for op in ALL_AIE2_OPS),
        *(attr.name for attr in aie2_target.attrs),
        *(type_def.name for type_def in ALL_AIE2_TYPES),
    }
    for forbidden in ("fifo", "bfp", "fp8", "sparse_expand", "configuration"):
        assert not any(forbidden in name for name in names)
