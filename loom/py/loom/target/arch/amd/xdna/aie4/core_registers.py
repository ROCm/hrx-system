# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 register storage and its direct, indexed and composite views."""

from loom.target.arch.amd.xdna.aie.machine import PhysicalRegister
from loom.target.arch.amd.xdna.aie.machine_records import subregisters_from_record
from loom.target.arch.amd.xdna.aie4.core_operand_data import REGISTER_RECORDS


class _RegisterFile:
    def __init__(self) -> None:
        self.registers: dict[str, PhysicalRegister] = {}
        self.atoms: dict[str, int] = {}

    def atom(self, name: str) -> int:
        return self.atoms.setdefault(name, len(self.atoms))

    def cover(self, *names: str) -> tuple[int, ...]:
        return tuple(
            sorted(unit for name in names for unit in self.registers[name].atomic_units)
        )

    def add(
        self,
        name: str,
        encoding: int = 0,
        *,
        spelling: str = "",
        parts: tuple[tuple[str, str], ...] = (),
        indexed: tuple[str, ...] = (),
        units: tuple[int, ...] = (),
    ) -> None:
        if name in self.registers:
            raise ValueError(f"duplicate AIE4 register {name}")
        subregisters = tuple(part for part, _ in parts)
        if not units:
            members = indexed or subregisters
            units = self.cover(*members) if members else (self.atom(name),)
        self.registers[name] = PhysicalRegister(
            name=name,
            assembly_name=spelling or name,
            hardware_encoding=encoding,
            atomic_units=units,
            subregisters=subregisters,
            subregister_indices=tuple(index for _, index in parts),
            indexed_members=indexed,
        )


def _add_accumulators(registers: _RegisterFile) -> None:
    # The low bit selects the bank. The next bits select a quarter (BM)
    # or half (CM) within the 2048-bit DM. An indexed operand omits the
    # element bits and reads the element number from an index register.
    for bank, letter in enumerate("ab"):
        for width, slices, prefix, child in (
            (512, ("ll", "lh", "hl", "hh"), "bm", ""),
            (1024, ("l", "h"), "cm", "bm"),
            (2048, ("",), "dm", "cm"),
        ):
            for slice_index, suffix in enumerate(slices):
                name = prefix + letter + suffix
                selector = 2 * slice_index + bank
                children = (
                    tuple(
                        (child + letter + suffix + side[0], side)
                        for side in ("lo", "hi")
                    )
                    if child
                    else ()
                )
                members = tuple(f"{name}{i}" for i in range(32))
                for i, member in enumerate(members):
                    parts = tuple(
                        (f"{part}{i}", f"sub_{width // 2}_acc_{side}")
                        for part, side in children
                    )
                    registers.add(member, 2 * len(slices) * i + selector, parts=parts)
                registers.add(
                    name,
                    selector,
                    parts=tuple(
                        (part, f"sub_{child}{side[0]}") for part, side in children
                    ),
                    indexed=members,
                )


def _add_matrix_registers(registers: _RegisterFile) -> None:
    # A staging bank exposes 32 independently writable slices. A copy
    # replaces the corresponding active B planes and leaves staging intact.
    for plane in ("z", "zs", "zt", "ze", "zg"):
        members = tuple(f"{plane}a{i}" for i in range(32))
        for i, name in enumerate(members):
            registers.add(name, i)
        registers.add(plane + "a", indexed=members)
        registers.add(plane + "b")

    # F_Z aliases data and sign bits. ZEG covers both exponent fields.
    # Arithmetic may read the component names even when a copy defines
    # only the composite name.
    for i in range(32):
        registers.add(
            f"f_za{i}", i, parts=((f"za{i}", "sub_fza_z"), (f"zsa{i}", "sub_fza_zs"))
        )
        registers.add(f"zega{i}", i, units=registers.cover(f"zea{i}", f"zga{i}"))
    for plane in ("f_za", "zega"):
        registers.add(plane, indexed=tuple(f"{plane}{i}" for i in range(32)))
    registers.add("f_zb", units=registers.cover("zb", "zsb"))
    registers.add("zegb", units=registers.cover("zeb", "zgb"))

    # Sparsity can be written in 192-bit slices or 1024-bit rows. A row
    # may overlap any slice. Intersections track hazards without making
    # assumptions about the bit permutation within a row.
    grid = tuple(
        tuple(registers.atom(f"zqa{i}.r{row}") for row in range(6)) for i in range(32)
    )
    for i, units in enumerate(grid):
        registers.add(f"zqa{i}", i, units=units)
    for row, units in enumerate(zip(*grid, strict=True)):
        registers.add(f"zqa_r{row}", row, spelling=f"zqa.r{row}", units=units)
    registers.add("zqa", indexed=tuple(f"zqa{i}" for i in range(32)))
    registers.add("zqb")

    for bank in "ab":
        registers.add("n" + bank)
        registers.add("q_z" + bank, units=registers.cover("z" + bank, "zq" + bank))
        registers.add("qf_z" + bank, units=registers.cover("f_z" + bank, "zq" + bank))
        registers.add(
            "mxi_z" + bank,
            parts=(("z" + bank, "sub_mxi_z_z"), ("zeg" + bank, "sub_mxi_z_e")),
        )
        registers.add(
            "mxf_z" + bank,
            parts=(("f_z" + bank, "sub_mxf_z_z"), ("ze" + bank, "sub_mxf_z_e")),
        )


def register_file() -> tuple[tuple[str, ...], tuple[PhysicalRegister, ...]]:
    """Number the storage units once, then bind every physical spelling."""
    registers = _RegisterFile()
    for record in REGISTER_RECORDS.splitlines():
        name, spelling, encoding, parts = record.split("|")
        registers.add(
            name,
            int(encoding),
            spelling=spelling,
            parts=subregisters_from_record(parts),
        )
    _add_accumulators(registers)
    _add_matrix_registers(registers)
    return tuple(registers.atoms), tuple(registers.registers.values())
