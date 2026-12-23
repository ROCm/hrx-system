# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE2 core operation contracts and lowering rules.

The fragment owns AIE2-specific source-to-low contracts. Legalization families
are added by the scalar, vector, and floating-point contract tasks; this
baseline keeps the fragment and generated lookup tables linked for structural
and adapter lowering.
"""

from loom.dialect.buffer import ALL_BUFFER_OPS
from loom.dialect.globals import ALL_GLOBAL_OPS
from loom.dialect.index import ALL_INDEX_OPS
from loom.dialect.scalar import ALL_SCALAR_OPS
from loom.dialect.scf import ALL_SCF_OPS
from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.view import ALL_VIEW_OPS
from loom.target.arch.amd.xdna.aie2.core_descriptors import AIE2_CORE_DESCRIPTOR_SET
from loom.target.contracts import ContractFragment

AIE2_CORE_CONTRACT_DIALECT_OPS = {
    "buffer": ALL_BUFFER_OPS,
    "global": ALL_GLOBAL_OPS,
    "index": ALL_INDEX_OPS,
    "scalar": ALL_SCALAR_OPS,
    "scf": ALL_SCF_OPS,
    "vector": ALL_VECTOR_OPS,
    "view": ALL_VIEW_OPS,
}

AIE2_CORE_CONTRACT_FRAGMENT = ContractFragment(
    name="amd.xdna.aie2.core",
    descriptor_set=AIE2_CORE_DESCRIPTOR_SET,
    public_header="loom/target/arch/amd/xdna/aie2/core_contract.h",
    cases=(),
)
