# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Bidirectional transport of native buffer addresses in target contracts."""

from collections.abc import Iterator

from loom.dialect.buffer import buffer_from_address, buffer_to_address
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    TypePattern,
    ValueAliasRule,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor


def buffer_address_rules(
    spaces: tuple[str, ...],
    bits: TypePattern,
    transfers: tuple[Descriptor, Descriptor] | None = None,
) -> Iterator[ValueAliasRule | DescriptorRule]:
    """Reuse the native register or transfer its bits on import and export."""
    to_buffer, to_bits = transfers or (None, None)
    for op, source, address, storage, transfer in (
        (buffer_from_address, "address", "address", "result", to_buffer),
        (buffer_to_address, "buffer", "result", "buffer", to_bits),
    ):
        guards = (
            Guard.value_memory_space(storage, spaces),
            Guard.value_type(address, bits),
        )
        operand = ValueRef.operand(source)
        result = ValueRef.result("result")
        if transfer is None:
            yield ValueAliasRule(
                source_op=op, source=operand, result=result, guards=guards
            )
        else:
            yield DescriptorRule(
                source_op=op,
                guards=(*guards, Guard.descriptor_available(transfer)),
                emit=(
                    EmitDescriptorOp(
                        descriptor=transfer,
                        operands={"input": operand},
                        results={"dst": result},
                        form=DescriptorEmitForm.OP,
                    ),
                ),
            )
