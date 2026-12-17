# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE2P register-table lane broadcasts."""

from loom.target.arch.amd.xdna.aie.lanes import table_broadcast_rule
from loom.target.arch.amd.xdna.aie2p.core_descriptors import (
    AIE2P_CORE_DESCRIPTOR_SET,
)
from loom.target.contracts import descriptor_by_key

AIE2P_TABLE_RULES = tuple(
    table_broadcast_rule(
        descriptor_by_key(AIE2P_CORE_DESCRIPTOR_SET, descriptor_key),
        elements,
        lane_count,
    )
    for elements, lane_count, descriptor_key in (
        (("i8", "f8E4M3", "f8E5M2"), 64, "amd.xdna.aie2p.broadcast.i8x64.from-vector"),
        (("i16", "f16", "bf16"), 32, "amd.xdna.aie2p.broadcast.i16x32.from-vector"),
        (
            ("i32", "f32", "index", "offset"),
            16,
            "amd.xdna.aie2p.broadcast.i32x16.from-vector",
        ),
        (("i64", "f64"), 8, "amd.xdna.aie2p.broadcast.i64x8.from-vector"),
    )
)
