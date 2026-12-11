# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Target planning record dialect."""

from loom.dialect.target.defs import (
    ALL_TARGET_OPS,
    ALL_TARGET_PARAMETERIZED_ATTRS,
    TARGET_COMMON_OVERRIDE_ATTRS,
    TARGET_REQUIREMENTS_FORMAT,
    ArtifactFormatAttr,
    ExportAbiKind,
    ExportLinkage,
    GenericTargetKind,
    SnapshotCodegenFormat,
    target_generic,
    target_ops,
    target_record_attrs,
    target_requirements_attr,
    target_subgroup_size_attr,
)

__all__ = [
    "ALL_TARGET_OPS",
    "ALL_TARGET_PARAMETERIZED_ATTRS",
    "ArtifactFormatAttr",
    "ExportAbiKind",
    "ExportLinkage",
    "GenericTargetKind",
    "SnapshotCodegenFormat",
    "TARGET_REQUIREMENTS_FORMAT",
    "TARGET_COMMON_OVERRIDE_ATTRS",
    "target_generic",
    "target_ops",
    "target_record_attrs",
    "target_requirements_attr",
    "target_subgroup_size_attr",
]
