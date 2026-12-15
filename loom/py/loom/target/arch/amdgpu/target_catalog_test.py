# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from loom.target.arch.amdgpu.target_catalog import (
    AMDGPU_GENERIC_CODE_OBJECT_INFOS,
    AMDGPU_PHYSICAL_TARGET_INFOS,
    ELF_MACHINES,
    TARGET_ID_FEATURE_SRAMECC,
    TARGET_ID_FEATURE_XNACK,
    generic_code_object_current_version,
    target_id_features_for_processor,
    target_processor,
)


def test_canonical_catalog_is_closed_and_versioned() -> None:
    assert {
        info.processor: generic_code_object_current_version(info.processor)
        for info in AMDGPU_GENERIC_CODE_OBJECT_INFOS
    } == {
        info.processor: info.current_version
        for info in AMDGPU_GENERIC_CODE_OBJECT_INFOS
    }


def test_target_id_features_cover_exact_and_generic_processors() -> None:
    assert target_id_features_for_processor("gfx942") == (
        TARGET_ID_FEATURE_SRAMECC,
        TARGET_ID_FEATURE_XNACK,
    )
    assert target_id_features_for_processor("gfx9-4-generic") == (
        TARGET_ID_FEATURE_SRAMECC,
        TARGET_ID_FEATURE_XNACK,
    )
    assert target_id_features_for_processor("gfx1151") == ()


def test_exact_targets_select_their_native_backend_processor() -> None:
    assert target_processor("gfx1250-strict") == "gfx1250-strict"
    assert target_processor("gfx1250") == "gfx1250"
    assert target_processor("gfx12-5-generic") == "gfx12-5-generic"
    assert target_processor("gfx-future") is None


def test_revision_and_machine_identity_are_independent_of_numeric_ip() -> None:
    targets = {
        info.asic_revision: (info.target, ELF_MACHINES[info.target])
        for info in AMDGPU_PHYSICAL_TARGET_INFOS
        if info.processor == "gfx1250"
    }
    assert targets == {0: ("gfx1250-strict", 0x0EB), 1: ("gfx1250", 0x049)}


def test_elf_recognition_does_not_enable_a_target() -> None:
    assert ELF_MACHINES["gfx1310"] == 0x050
    assert target_processor("gfx1310") is None
