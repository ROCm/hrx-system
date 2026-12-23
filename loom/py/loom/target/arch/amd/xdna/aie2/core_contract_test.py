# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE2 core contract fragment registration and baseline validation."""

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie2.core_contract import (
    AIE2_CORE_CONTRACT_DIALECT_OPS,
    AIE2_CORE_CONTRACT_FRAGMENT,
)
from loom.target.arch.amd.xdna.aie2.core_descriptors import AIE2_CORE_DESCRIPTOR_SET
from loom.target.contract_fragments import resolve_contract_fragment
from loom.target.contracts import (
    DescriptorRule,
    UnsupportedRule,
    compile_contract_fragment,
)
from loom.target.contracts.compile import CompiledDescriptorRule


def test_fragment_owns_aie2_core_representation() -> None:
    fragment = AIE2_CORE_CONTRACT_FRAGMENT
    assert fragment.name == "amd.xdna.aie2.core"
    assert fragment.descriptor_set is AIE2_CORE_DESCRIPTOR_SET
    assert fragment.public_header == "loom/target/arch/amd/xdna/aie2/core_contract.h"
    assert len(fragment.cases) > 0
    assert set(AIE2_CORE_CONTRACT_DIALECT_OPS) == {
        "buffer",
        "global",
        "index",
        "scalar",
        "scf",
        "vector",
        "view",
    }
    registration = resolve_contract_fragment("amd.xdna.aie2.core")
    assert registration.load() is fragment
    assert registration.load_dialect_ops() is AIE2_CORE_CONTRACT_DIALECT_OPS
    descriptor_rule_rows = {
        index: CompiledDescriptorRule(index)
        for index, case in enumerate(fragment.cases)
        if isinstance(case, DescriptorRule)
    }
    lower_rule_indices = {index: index for index in range(len(fragment.cases))}
    compiled = compile_contract_fragment(
        fragment,
        dialect_ops=AIE2_CORE_CONTRACT_DIALECT_OPS,
        descriptor_rule_rows=descriptor_rule_rows,
        lower_rule_indices=lower_rule_indices,
    )
    assert compiled.name == "amd.xdna.aie2.core"
    assert len(compiled.cases) == len(fragment.cases)
    unsupported = {
        case.source_op for case in fragment.cases if isinstance(case, UnsupportedRule)
    }
    assert vector.vector_shuffle in unsupported
    assert vector.vector_reduce in unsupported
