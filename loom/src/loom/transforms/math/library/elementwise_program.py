# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Packs straight-line scalar Loom into shape-independent math instructions."""

import argparse
from pathlib import Path

from fma import fma_module
from loom.format.source import load_module
from loom.ir import Block, Module

# These operations have identical scalar and vector semantics on every lane.
_ELEMENTWISE_OPS = frozenset(
    "addi subi muli minui maxui minsi maxsi andi ori xori shli shrui shrsi ctlzi "
    "bitcast extui trunci extf fptrunc addf subf mulf fmaf".split()
)


def lower_program(
    module: Module, entry: str, literals: dict[int, int], descriptors: dict[tuple, int]
) -> tuple[int, list[tuple[int, tuple]]]:
    functions = {}
    for symbol in module.symbols:
        if symbol.op is None or symbol.op.name != "func.def":
            raise ValueError(f"expected a function definition at @{symbol.name}")
        (region,) = symbol.op.regions
        (block,) = region.blocks
        functions[symbol.name] = block
    input_count = len(functions[entry].arg_ids)
    instructions: dict[tuple[int, tuple], int] = {}

    def lower(block: Block, arguments: tuple[int, ...]) -> int:
        values = dict(zip(block.arg_ids, arguments, strict=True))
        for op in block.ops:
            operands = tuple(values[v] for v in op.operands)
            if op.name == "func.return":
                (value,) = operands
                return value
            (result,) = op.results
            if op.name == "func.call":
                values[result] = lower(functions[op.attributes["callee"]], operands)
                continue
            name = op.name.removeprefix("scalar.")
            attribute = "NONE"
            payload = operands
            if name == "constant":
                scalar, vector = "SCALAR_CONSTANT", "VECTOR_SPLATI"
                literal = op.attributes["value"]
                if not isinstance(literal, int):
                    raise ValueError(f"expected an integer literal, got {literal}")
                attribute = "INTEGER_LITERAL"
                payload = (literals.setdefault(literal, len(literals)),)
            elif name in ("cmpi", "cmpf") and op.attributes.keys() == {"predicate"}:
                scalar, vector = "SCALAR_" + name.upper(), "VECTOR_" + name.upper()
                attribute = "ENUM"
                payload += (
                    f"LOOM_{scalar}_PREDICATE_{op.attributes['predicate'].upper()}",
                )
            elif name == "scf.select":
                scalar, vector = "SCF_SELECT", "VECTOR_SELECT"
            elif name in _ELEMENTWISE_OPS and not op.attributes and not op.regions:
                scalar, vector = "SCALAR_" + name.upper(), "VECTOR_" + name.upper()
            else:
                raise ValueError(f"unsupported elementwise operation {op.name}")
            element = module.values[result].type.kind.name
            descriptor = (scalar, vector, len(operands), element, attribute)
            opcode = descriptors.setdefault(descriptor, len(descriptors))
            instruction = (opcode, payload)
            values[result] = instructions.setdefault(
                instruction, input_count + len(instructions)
            )
        raise ValueError("missing scalar return in elementwise program")

    result = lower(functions[entry], tuple(range(input_count)))
    # Each recipe returns its final slot. Pure instructions after the return
    # value (and trailing arguments for an identity) can be omitted.
    input_count = min(input_count, result + 1)
    return input_count, list(instructions)[: result + 1 - input_count]


def programs(sources: list[Path]):
    for source in sources:
        yield source.stem, load_module(source.read_bytes(), filename=str(source))
    module = fma_module()
    for symbol in module.symbols:
        yield symbol.name, module


def encode(sources: list[Path]) -> str:
    literals: dict[int, int] = {}
    descriptors: dict[tuple, int] = {}
    instructions = []
    spans = []
    capacity = 0
    for entry, module in programs(sources):
        inputs, body = lower_program(module, entry, literals, descriptors)
        capacity = max(capacity, inputs + len(body))
        if (
            max(capacity, len(literals), len(descriptors)) > 256
            or max(inputs, len(body)) > 255
        ):
            raise ValueError(f"@{entry} exceeds the byte-sized program indices")
        if len(instructions) > 65535:
            raise ValueError(f"@{entry} exceeds the 16-bit instruction offset")
        name = "k" + "".join(word[0].upper() + word[1:] for word in entry.split("_"))
        spans.append(
            f"static const loom_math_program_t {name} = "
            f"{{{len(instructions)}, {len(body)}, {inputs}}};"
        )
        instructions.extend(body)
    lines = [
        f"enum {{ kElementwiseValueCapacity = {capacity} }};",
        *spans,
        "static const int64_t kElementwiseLiterals[] = {",
        *(
            f"    {'INT64_MIN' if value == -(1 << 63) else value},"
            for value in literals
        ),
        "};",
        "static const loom_math_program_descriptor_t kElementwiseDescriptors[] = {",
    ]
    for scalar, vector, arity, element, attribute in descriptors:
        lines.append(
            f"    {{LOOM_OP_{scalar}, LOOM_OP_{vector}, {arity}, LOOM_SCALAR_TYPE_{element}, LOOM_MATH_PROGRAM_ATTRIBUTE_{attribute}, 0}},"
        )
    lines += [
        "};",
        "static const loom_math_program_instruction_t kElementwiseInstructions[] = {",
    ]
    for opcode, payload in instructions:
        args = ", ".join(map(str, (*payload, *((0,) * (3 - len(payload))))))
        lines.append(f"    {{{opcode}, {{{args}}}}},")
    return "\n".join([*lines, "};", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(encode(args.sources), encoding="utf-8")


if __name__ == "__main__":
    main()
