# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE2P register geometry, operand ownership, and encoding contracts."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import pytest

from loom.target.arch.amd.xdna.aie.machine import MachineOperandKind
from loom.target.arch.amd.xdna.aie2p.core_descriptor_constraints import (
    descriptor_constraints,
    descriptor_register_outputs,
)
from loom.target.arch.amd.xdna.aie2p.core_descriptor_specs import (
    _DESCRIPTOR_SPECS,
    _LOCK_EFFECT,
    _MACHINE_FORMS,
    _STATE_FREE_SCALAR_REMATERIALIZABLE_KEYS,
)
from loom.target.arch.amd.xdna.aie2p.core_descriptors import (
    AIE2P_CORE_DESCRIPTOR_SET,
    _descriptor,
    _low_register_class_name,
    _register_packing_members,
)
from loom.target.arch.amd.xdna.aie2p.core_machine_data import (
    CORE_MACHINE_TABLE,
    CORE_REGISTER_ENCODINGS,
)
from loom.target.arch.amd.xdna.aie2p.core_stack_descriptors import (
    STACK_SPILLABLE_CLASSES,
)
from loom.target.low_descriptors import (
    Constraint,
    ConstraintKind,
    DescriptorFlag,
    DescriptorOpKind,
    EffectKind,
    ImmediateFlag,
    ImmediateKind,
    InstructionClass,
    OperandFlag,
    OperandRole,
    RegClassAltFlag,
    RegClassFlag,
)


def test_native_immediates_match_canonical_attribute_positions() -> None:
    for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors:
        names = tuple(immediate.field_name for immediate in descriptor.immediates)
        assert names == tuple(sorted(names))
        for immediate in descriptor.immediates:
            assert immediate.kind in (
                ImmediateKind.SIGNED,
                ImmediateKind.UNSIGNED,
                ImmediateKind.ORDINAL,
            )
            assert set(immediate.flags) <= {
                ImmediateFlag.SYMBOLIC,
                ImmediateFlag.READ_ONLY_DATA,
            }
            assert (
                ImmediateFlag.READ_ONLY_DATA not in immediate.flags
                or ImmediateFlag.SYMBOLIC in immediate.flags
            )

    symbolic_immediates = {
        (descriptor.key, immediate.field_name): immediate.flags
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
        for immediate in descriptor.immediates
        if ImmediateFlag.SYMBOLIC in immediate.flags
    }
    assert symbolic_immediates == {
        (
            "amd.xdna.aie2p.materialize.local-address.i32",
            "i",
        ): (ImmediateFlag.SYMBOLIC, ImmediateFlag.READ_ONLY_DATA),
    }


def test_core_descriptor_closure_is_complete() -> None:
    descriptor_set = AIE2P_CORE_DESCRIPTOR_SET
    machine_register_count = len(CORE_MACHINE_TABLE.physical_registers)
    assert tuple(
        row.name for row in descriptor_set.physical_registers[:machine_register_count]
    ) == tuple(row.name for row in CORE_MACHINE_TABLE.physical_registers)
    assert tuple(
        row.atomic_units
        for row in descriptor_set.physical_registers[:machine_register_count]
    ) == tuple(row.atomic_units for row in CORE_MACHINE_TABLE.physical_registers)
    assert {
        row.name: row.atomic_units
        for row in descriptor_set.physical_registers[machine_register_count:]
    } == {
        "predicate_pair0": (128, 129, 130, 131),
        "predicate_pair1": (133, 134, 135, 136),
        "predicate_pair2": (137, 138, 139, 140),
        "predicate_pair3": (141, 142, 144, 145),
    }
    assert {
        (view.physical_register, view.reg_class): view.units
        for view in descriptor_set.physical_register_views
    } == {
        **{
            (f"l{index}", "aie2p.er"): (
                f"r{index * 2}",
                f"r{index * 2 + 1}",
            )
            for index in range(16)
        },
        **{
            (f"x{index}", "aie2p.vec256"): (f"wl{index}", f"wh{index}")
            for index in range(12)
        },
        **{
            (f"dm{index}", "aie2p.mbms"): (
                f"bmll{index}",
                f"bmlh{index}",
                f"bmhl{index}",
                f"bmhh{index}",
            )
            for index in range(5)
        },
        **{
            (f"cml{index}", "aie2p.mbms"): (
                f"bmll{index}",
                f"bmlh{index}",
            )
            for index in range(5)
        },
        **{
            (f"cmh{index}", "aie2p.mbms"): (
                f"bmhl{index}",
                f"bmhh{index}",
            )
            for index in range(5)
        },
        **{
            (f"ey{index}", "aie2p.mexa"): (
                f"ex{index * 2}",
                f"ex{index * 2 + 1}",
            )
            for index in range(6)
        },
        **{
            (f"y{index}", "aie2p.vec256"): (
                f"wl{index * 2}",
                f"wh{index * 2}",
                f"wl{index * 2 + 1}",
                f"wh{index * 2 + 1}",
            )
            for index in range(6)
        },
        **{
            (f"predicate_pair{pair_index}", "aie2p.elpredicate"): (
                f"l{register_index}",
                f"l{register_index + 1}",
            )
            for pair_index, register_index in enumerate(range(8, 16, 2))
        },
    }

    assert [
        (
            resource.name,
            resource.capacity_register_class,
            tuple(
                (
                    member.register_class,
                    member.register_unit_count,
                    member.resource_unit_count,
                )
                for member in resource.members
            ),
        )
        for resource in descriptor_set.register_packing_resources
    ] == [
        (
            "amd.xdna.aie2p.register.x.pairs",
            "aie2p.vec256",
            (("aie2p.vec256", 2, 1), ("aie2p.mexa", 1, 1)),
        ),
        (
            "amd.xdna.aie2p.register.scalar.units",
            "aie2p.er",
            (
                ("aie2p.elpredicate", 1, 2),
                ("aie2p.er", 1, 1),
                ("aie2p.erf2", 1, 1),
                ("aie2p.ers16", 1, 1),
                ("aie2p.ml8m", 1, 2),
                ("aie2p.mr16_vcompare", 1, 1),
                ("aie2p.mr26_fifo_st", 1, 1),
                ("aie2p.mr26_lock", 1, 1),
                ("aie2p.mr27_select", 1, 1),
                ("aie2p.mr28_tlast", 1, 1),
                ("aie2p.mr29_insert", 1, 1),
                ("aie2p.mr31_divs", 1, 1),
                ("aie2p.mr31_scd", 1, 1),
            ),
        ),
        (
            "amd.xdna.aie2p.register.pointer.units",
            "aie2p.ep",
            (("aie2p.ep", 1, 1), ("aie2p.eps", 1, 1), ("aie2p.mpfs", 1, 1)),
        ),
    ]


@pytest.mark.parametrize(
    ("resource_name", "pool_class", "resource_unit_atom_count"),
    [
        ("register.x.pairs", "mXm", 2),
        ("register.scalar.units", "eR", 1),
        ("register.pointer.units", "eP", 1),
    ],
)
def test_register_packing_covers_physical_aliases(
    resource_name: str, pool_class: str, resource_unit_atom_count: int
) -> None:
    descriptor_set = AIE2P_CORE_DESCRIPTOR_SET
    registers = {
        register.name: set(register.atomic_units)
        for register in CORE_MACHINE_TABLE.physical_registers
    }
    classes = {
        register_class.name: register_class
        for register_class in CORE_MACHINE_TABLE.register_classes
    }
    pool = set().union(*(registers[name] for name in classes[pool_class].candidates))
    resource = next(
        resource
        for resource in descriptor_set.register_packing_resources
        if resource.name == f"amd.xdna.aie2p.{resource_name}"
    )
    members = {member.register_class: member for member in resource.members}
    expected_members = set()
    for register_class in descriptor_set.reg_classes:
        overlap_counts = {
            len(registers[name] & pool) for name in register_class.physical_registers
        }
        if not any(overlap_counts):
            continue
        expected_members.add(register_class.name)
        member = members[register_class.name]
        assert {count * member.register_unit_count for count in overlap_counts} == {
            member.resource_unit_count * resource_unit_atom_count
        }
    assert members.keys() == expected_members
    capacity_class = next(
        register_class
        for register_class in descriptor_set.reg_classes
        if register_class.name == resource.capacity_register_class
    )
    capacity_member = members[resource.capacity_register_class]
    capacity_units = len(capacity_class.physical_registers)
    assert capacity_units % capacity_member.register_unit_count == 0
    capacity = (
        capacity_units // capacity_member.register_unit_count
    ) * capacity_member.resource_unit_count
    assert capacity * resource_unit_atom_count == len(pool)


def test_register_packing_rejects_nonuniform_candidate_costs() -> None:
    vector_unit = next(
        register
        for register in CORE_MACHINE_TABLE.physical_registers
        if register.name == "wl0"
    )
    with pytest.raises(ValueError, match="overlap must be uniform"):
        _register_packing_members(
            frozenset(vector_unit.atomic_units), resource_unit_atom_count=1
        )


def test_native_numeric_descriptors_have_report_semantic_categories() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    expected_categories = {
        "amd.xdna.aie2p.dot4i.i8x64.configured": "dot",
        "amd.xdna.aie2p.unpack.s4x64.to.s8x64.configured": "convert",
        "amd.xdna.aie2p.widen.2x.w-to-b.signed.configured": "convert",
        "amd.xdna.aie2p.pack.w.trunc.configured": "convert",
        "amd.xdna.aie2p.convert.signed.i32.to.f32": "convert",
        "amd.xdna.aie2p.convert.f32x32.to.bf16x32": "convert",
    }

    for key, expected_category in expected_categories.items():
        semantic_tag = descriptors[key].semantic_tag
        assert semantic_tag is not None
        assert semantic_tag.startswith(f"{expected_category}.")


@pytest.mark.parametrize(
    ("key", "register_class"),
    [
        ("accumulator512", "aie2p.mbms"),
        ("vec256", "aie2p.vec256"),
        ("bfp576", "aie2p.mexa"),
    ],
)
def test_vector_allocation_move_routes_reuse_typed_descriptors(
    key: str, register_class: str
) -> None:
    descriptor_set = AIE2P_CORE_DESCRIPTOR_SET
    classes = {row.name: row for row in descriptor_set.reg_classes}
    routes = [
        (
            move.key,
            classes[move.operands[0].reg_alts[0].reg_class].physical_registers,
            classes[move.operands[1].reg_alts[0].reg_class].physical_registers,
        )
        for move in descriptor_set.descriptors
        if DescriptorFlag.ALLOCATION_MOVE in move.flags
    ]
    # Generated route masks consume these same class memberships and descriptor
    # ordinals; every concrete pair has exactly the typed move above.
    for destination, source in product(
        classes[register_class].physical_registers, repeat=2
    ):
        assert [
            move_key
            for move_key, destinations, sources in routes
            if destination in destinations and source in sources
        ] == [f"amd.xdna.aie2p.move.{key}"]


def test_native_pointer_uses_preserve_fifo_pointer_subsets() -> None:
    descriptor_set = AIE2P_CORE_DESCRIPTOR_SET
    classes = {row.name: row for row in descriptor_set.reg_classes}
    assert set(classes["aie2p.eps"].physical_registers) < set(
        classes["aie2p.ep"].physical_registers
    )
    for descriptor in descriptor_set.descriptors:
        tied_results = {
            constraint.lhs_operand_index
            for constraint in descriptor.constraints
            if constraint.kind is ConstraintKind.TIED
        }
        for ordinal, operand in enumerate(descriptor.operands):
            if operand.write_event is not None:
                assert len({row.register_part for row in operand.reg_alts}) == 1
            alternatives = tuple(row.reg_class for row in operand.reg_alts)
            if "aie2p.ep" not in alternatives:
                continue
            if DescriptorFlag.ALLOCATION_MOVE in descriptor.flags:
                assert alternatives == ("aie2p.ep",)
            elif operand.role is OperandRole.OPERAND or ordinal in tied_results:
                assert alternatives == ("aie2p.ep", "aie2p.eps")
            else:
                assert alternatives == ("aie2p.ep",)


def test_lock_forms_retain_counting_semaphore_contracts() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    expected = {
        "amd.xdna.aie2p.lock.acquire.immediate": ("acq", 1, 1),
        "amd.xdna.aie2p.lock.acquire.register": ("acq.reg", 2, 0),
        "amd.xdna.aie2p.lock.acquire.conditional.immediate": (
            "acq.cond",
            2,
            1,
        ),
        "amd.xdna.aie2p.lock.acquire.conditional.register": (
            "acq.cond.reg",
            3,
            0,
        ),
        "amd.xdna.aie2p.lock.release.immediate": ("rel", 1, 1),
        "amd.xdna.aie2p.lock.release.register": ("rel.reg", 2, 0),
        "amd.xdna.aie2p.lock.release.conditional.immediate": (
            "rel.cond",
            2,
            1,
        ),
        "amd.xdna.aie2p.lock.release.conditional.register": (
            "rel.cond.reg",
            3,
            0,
        ),
    }
    for key, (mnemonic, operand_count, immediate_count) in expected.items():
        descriptor = descriptors[key]
        assert descriptor.asm_forms[0].mnemonic == mnemonic
        assert len(descriptor.operands) == operand_count
        assert len(descriptor.immediates) == immediate_count
        assert descriptor.effects == (_LOCK_EFFECT,)
        assert DescriptorFlag.SIDE_EFFECTING in descriptor.flags
        assert DescriptorFlag.DEAD_REMOVABLE not in descriptor.flags
        assert (DescriptorFlag.BARRIER in descriptor.flags) == (".acquire." in key)
        if immediate_count:
            lock_id = descriptor.immediates[0]
            assert lock_id.field_name == "id"
            assert lock_id.kind is ImmediateKind.UNSIGNED
            assert lock_id.bit_width == 6
            assert lock_id.signed_min == 0
            assert lock_id.unsigned_max == 63


def test_scalar_stream_family_covers_native_forms_and_register_domains() -> None:
    native_forms = {
        form.name: form
        for form in CORE_MACHINE_TABLE.forms
        if {"srMS0", "srSS0"} & set(form.implicit_defs)
    }
    stream_specs = [
        spec for spec in _DESCRIPTOR_SPECS if spec.form_name in native_forms
    ]
    assert {spec.form_name for spec in stream_specs} == native_forms.keys()
    classes = {row.name: row for row in CORE_MACHINE_TABLE.register_classes}
    adapters = {row.name: row for row in CORE_MACHINE_TABLE.register_adapters}
    for form in native_forms.values():
        for operand in (*form.outputs, *form.inputs):
            if operand.kind is MachineOperandKind.IMMEDIATE:
                continue
            native_class = (
                adapters[operand.type_name].register_class
                if operand.kind is MachineOperandKind.REGISTER_ADAPTER
                else operand.type_name
            )
            covered_registers = {
                register
                for spec in stream_specs
                if spec.form_name == form.name
                for register in classes[
                    dict(spec.storage_overrides).get(operand.name, native_class)
                ].candidates
            }
            assert covered_registers == set(classes[native_class].candidates), (
                form.name,
                operand.name,
            )


def test_cascade_expansion_retains_complete_results_and_selector_updates() -> None:
    descriptors = {row.key: row for row in AIE2P_CORE_DESCRIPTOR_SET.descriptors}
    classes = {row.name: row for row in AIE2P_CORE_DESCRIPTOR_SET.reg_classes}
    for suffix, units in (
        ("1024.0", 2),
        ("1024.1", 2),
        ("2048.0", 4),
        ("2048.1", 4),
        ("2048.2", 4),
        ("2048.3", 4),
        ("2048", 4),
        ("2048.increment", 4),
    ):
        descriptor = descriptors[f"amd.xdna.aie2p.cascade.read.expand.{suffix}"]
        assert [effect.kind for effect in descriptor.effects] == [EffectKind.BARRIER]
        assert DescriptorFlag.SIDE_EFFECTING in descriptor.flags
        assert DescriptorFlag.DEAD_REMOVABLE not in descriptor.flags
        accumulator = descriptor.operands[0]
        assert accumulator.unit_count == units
        assert accumulator.reg_alts[0].reg_class == "aie2p.mbms"
        assert accumulator.role is OperandRole.RESULT
        # A fresh complete result has no old-accumulator input or storage tie.
        assert all(tie.lhs_operand_index != 0 for tie in descriptor.constraints)
        state = descriptor.operands[-1]
        assert state.flags == (OperandFlag.IMPLICIT, OperandFlag.STATE_READ)
        assert classes[state.reg_alts[0].reg_class].physical_registers == ("crSCDEn",)
        if suffix == "2048.increment":
            result, source = descriptor.operands[1:3]
            assert result.reg_alts == source.reg_alts
            assert Constraint(ConstraintKind.TIED, 1, 2) in descriptor.constraints
            assert result.role is OperandRole.RESULT
            assert source.role is OperandRole.OPERAND
        elif suffix == "2048":
            source = descriptor.operands[1]
            assert source.role is OperandRole.OPERAND
            assert not descriptor.constraints
        else:
            assert len(descriptor.operands) == 2
            continue
        assert classes[source.reg_alts[0].reg_class].physical_registers == ("r31",)


def test_fused_cascade_arithmetic_preserves_accumulator_and_selector_state() -> None:
    descriptors = {row.key: row for row in AIE2P_CORE_DESCRIPTOR_SET.descriptors}
    classes = {row.name: row for row in AIE2P_CORE_DESCRIPTOR_SET.reg_classes}
    for operation in ("add", "sub"):
        for payload in ("integer", "floating"):
            for increment in (False, True):
                suffix = ".increment" if increment else ""
                descriptor = descriptors[
                    f"amd.xdna.aie2p.cascade.{operation}.{payload}.configured{suffix}"
                ]
                assert DescriptorFlag.SIDE_EFFECTING in descriptor.flags
                assert DescriptorFlag.DEAD_REMOVABLE not in descriptor.flags
                assert [effect.kind for effect in descriptor.effects] == [
                    EffectKind.BARRIER
                ]
                source_index = 2 if increment else 1
                for index in (0, source_index):
                    operand = descriptor.operands[index]
                    assert operand.reg_alts[0].reg_class == "aie2p.mbms"
                    assert operand.unit_count == 4
                # The input remains available after producing a fresh result.
                assert all(tie.lhs_operand_index != 0 for tie in descriptor.constraints)
                selector_index = source_index + 1
                selector = descriptor.operands[selector_index]
                assert selector.role is OperandRole.OPERAND
                assert classes[selector.reg_alts[0].reg_class].physical_registers == (
                    "r31",
                )
                if increment:
                    assert descriptor.operands[1].role is OperandRole.RESULT
                    assert Constraint(ConstraintKind.TIED, 1, selector_index) in (
                        descriptor.constraints
                    )
                states = {
                    classes[operand.reg_alts[0].reg_class].physical_registers[0]: (
                        operand.flags
                    )
                    for operand in descriptor.operands
                    if OperandFlag.IMPLICIT in operand.flags
                }
                expected = {"crSCDEn": (OperandFlag.IMPLICIT, OperandFlag.STATE_READ)}
                if payload == "floating":
                    expected.update(
                        crFPMask=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
                        srFPFlags=(
                            OperandFlag.IMPLICIT,
                            OperandFlag.STATE_WRITE,
                            OperandFlag.COMMUTATIVE_STATE_UPDATE,
                        ),
                    )
                assert states == expected


def test_cascade_matrix_preserves_native_operand_ownership() -> None:
    descriptors = {row.key: row for row in AIE2P_CORE_DESCRIPTOR_SET.descriptors}
    classes = {row.name: row for row in AIE2P_CORE_DESCRIPTOR_SET.reg_classes}
    for kind, shapes in (
        ("integer", ("x-x", "x-y", "y-x", "y-y")),
        ("bf16", ("x-x", "y-y")),
        ("bfp", ("ex-ex", "ex-ey")),
    ):
        for shape in shapes:
            for operation in ("add-accumulate", "add-subtract-product"):
                key = f"matrix.{operation}.{kind}.{shape}.configured"
                base = descriptors[f"amd.xdna.aie2p.{key}"]
                base_operands = {
                    operand.field_name: operand for operand in base.operands
                }
                for increment in (False, True):
                    suffix = ".increment" if increment else ""
                    descriptor = descriptors[f"amd.xdna.aie2p.cascade.{key}{suffix}"]
                    operands = {
                        operand.field_name: operand for operand in descriptor.operands
                    }
                    assert "acc2" not in operands
                    for name in ("dst", "acc1", "s1", "s2", "acc"):
                        assert operands[name] == base_operands[name]
                    names = tuple(operands)
                    ties = {
                        (names[tie.lhs_operand_index], names[tie.rhs_operand_index])
                        for tie in descriptor.constraints
                        if tie.kind is ConstraintKind.TIED
                    }
                    assert ties == (
                        {("dst", "acc1"), ("r_out", "r")}
                        if increment
                        else {("dst", "acc1")}
                    )
                    selector = operands["r" if increment else "c"]
                    assert selector.role is OperandRole.OPERAND
                    assert classes[
                        selector.reg_alts[0].reg_class
                    ].physical_registers == ("r31",)
                    if increment:
                        assert operands["r_out"].role is OperandRole.RESULT
                        assert operands["r_out"].reg_alts == selector.reg_alts
                    assert DescriptorFlag.SIDE_EFFECTING in descriptor.flags
                    assert DescriptorFlag.DEAD_REMOVABLE not in descriptor.flags
                    assert [effect.kind for effect in descriptor.effects] == [
                        EffectKind.BARRIER
                    ]
                    state = operands["implicit_use_crscden"]
                    assert state.flags == (OperandFlag.IMPLICIT, OperandFlag.STATE_READ)
                    assert classes[state.reg_alts[0].reg_class].physical_registers == (
                        "crSCDEn",
                    )
                    for name, operand in base_operands.items():
                        if OperandFlag.IMPLICIT in operand.flags:
                            assert operands[name] == operand


def test_loop_counter_unification_preserves_serialized_fifo_classes() -> None:
    # Compiled FIFO providers use these class IDs in signatures and results.
    spec = AIE2P_CORE_DESCRIPTOR_SET
    assert spec.reg_class_ids["aie2p.mpfs"] == 36
    assert spec.reg_class_ids["aie2p.mr26_fifo_st"] == 38
    assert spec.reg_class_ids["aie2p.mstfifo"] == 51
    assert spec.reg_class_slots[31:33] == (None, None)
    assert spec.reg_class_ids["aie2p.mlcm"] == 81


def test_low_register_classes_retain_machine_candidate_order() -> None:
    machine_classes = {
        _low_register_class_name(row.name): row
        for row in CORE_MACHINE_TABLE.register_classes
    }
    assert len(machine_classes) == len(CORE_MACHINE_TABLE.register_classes)
    for register_class in AIE2P_CORE_DESCRIPTOR_SET.reg_classes:
        if register_class.name.startswith("aie2p.state."):
            assert len(register_class.physical_registers) == 1
        else:
            assert (
                register_class.physical_registers
                == machine_classes[register_class.name].candidates
            )
            layout = machine_classes[register_class.name].layout
            assert register_class.spill_unit_bits == layout.spill_size_bits
            assert (
                register_class.spill_min_alignment
                == (layout.spill_alignment_bits + 7) // 8
            )
            assert register_class.spill_max_alignment == (
                64
                if register_class.name == "aie2p.vec256"
                else register_class.spill_min_alignment
            )
        assert RegClassFlag.PHYSICAL in register_class.flags
        assert RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS in register_class.flags
        assert (RegClassFlag.UNSPILLABLE in register_class.flags) == (
            register_class.name
            not in {f"aie2p.{name.lower()}" for name in STACK_SPILLABLE_CLASSES}
        )

    el_class = next(
        register_class
        for register_class in AIE2P_CORE_DESCRIPTOR_SET.reg_classes
        if register_class.name == "aie2p.elpredicate"
    )
    assert el_class.full_register_part_mask == 0x3
    vec256_class = next(
        register_class
        for register_class in AIE2P_CORE_DESCRIPTOR_SET.reg_classes
        if register_class.name == "aie2p.vec256"
    )
    assert vec256_class.alloc_unit_bits == 256
    assert vec256_class.full_register_part_mask == 0x3
    parts = {
        (part.name, part.reg_class, part.mask)
        for part in AIE2P_CORE_DESCRIPTOR_SET.register_parts
    }
    assert {
        ("aie2p.elpredicate.low32", "aie2p.elpredicate", 0x1),
        ("aie2p.elpredicate.high32", "aie2p.elpredicate", 0x2),
        ("aie2p.vec256.low128", "aie2p.vec256", 0x1),
        ("aie2p.vec256.high128", "aie2p.vec256", 0x2),
        ("aie2p.eldfiforeg.low512", "aie2p.eldfiforeg", 0x1),
        ("aie2p.eldfiforeg.high512", "aie2p.eldfiforeg", 0x2),
        ("aie2p.mstfifo.low512", "aie2p.mstfifo", 0x1),
        ("aie2p.mstfifo.high512", "aie2p.mstfifo", 0x2),
    } <= parts


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (("fifo_reg", "fifo_reg"), "overwritten input names must be unique"),
        (("missing",), "must be an unencoded explicit tied register input"),
        (("src",), "must be an unencoded explicit tied register input"),
    ],
)
def test_overwritten_inputs_require_fixed_tied_storage(inputs, message) -> None:
    spec = next(
        spec
        for spec in _DESCRIPTOR_SPECS
        if spec.key == "amd.xdna.aie2p.store.bfp16ebs8.fifo.push"
    )
    with pytest.raises(ValueError, match=message):
        _descriptor(replace(spec, overwritten_inputs=inputs))


def test_aggregate_updates_require_coindexed_unencoded_components() -> None:
    spec = next(
        spec
        for spec in _DESCRIPTOR_SPECS
        if spec.key == "amd.xdna.aie2p.load.scalar.i32.3d"
    )
    form = _MACHINE_FORMS[spec.form_name]
    for outputs, message in (
        (("dcl", "dcl"), "must be unique and unencoded"),
        (("dcl", "dst"), "must be unique and unencoded"),
        (("dcl", "ptr_out"), "must own each co-indexed native output"),
    ):
        with pytest.raises(ValueError, match=message):
            descriptor_register_outputs(
                replace(spec, aggregate_updates=(("mod", outputs),)), form
            )


def test_bfp_construction_preserves_each_already_defined_storage_part() -> None:
    classes = {row.name: row for row in AIE2P_CORE_DESCRIPTOR_SET.reg_classes}
    parts = {row.name: row for row in AIE2P_CORE_DESCRIPTOR_SET.register_parts}
    descriptors = {row.key: row for row in AIE2P_CORE_DESCRIPTOR_SET.descriptors}
    assert classes["aie2p.mexa"].full_register_part_mask == 0x7
    defined = 0
    for suffix in (
        "mantissas.from.vector512",
        "exponents.low32.from.scalar",
        "exponents.high32.from.scalar",
    ):
        descriptor = descriptors[f"amd.xdna.aie2p.bfp.{suffix}"]
        result = descriptor.operands[0]
        assert result.role is OperandRole.RESULT
        assert result.reg_alts[0].reg_class == "aie2p.mexa"
        written = parts[result.reg_alts[0].register_part].mask
        continuations = [
            operand
            for operand in descriptor.operands
            if OperandFlag.STORAGE_CONTINUATION in operand.flags
        ]
        assert len(continuations) == bool(defined)
        if continuations:
            assert parts[continuations[0].reg_alts[0].register_part].mask == defined
        assert not written & defined
        defined |= written
    assert defined == classes["aie2p.mexa"].full_register_part_mask


def test_descriptor_updates_require_unique_known_operands() -> None:
    spec = next(
        spec
        for spec in _DESCRIPTOR_SPECS
        if spec.key == "amd.xdna.aie2p.predicate.and.low32.rhs_tied"
    )
    form = _MACHINE_FORMS[spec.form_name]
    operand_names = tuple(operand.name for operand in (*form.outputs, *form.inputs))
    with pytest.raises(ValueError, match="tied update names unknown operands"):
        descriptor_constraints(
            replace(
                spec,
                destructive_updates=(),
                tied_updates=(("d0", "unknown"),),
            ),
            form,
            operand_names,
        )
    with pytest.raises(ValueError, match="destructive update names unknown operands"):
        descriptor_constraints(
            replace(spec, destructive_updates=(("unknown", "s1"),)),
            form,
            operand_names,
        )
    with pytest.raises(ValueError, match="update pairs must be unique"):
        descriptor_constraints(
            replace(
                spec,
                destructive_updates=(("d0", "s1"), ("d0", "s1")),
            ),
            form,
            operand_names,
        )
    with pytest.raises(ValueError, match="already imply same-storage ties"):
        descriptor_constraints(
            replace(spec, tied_updates=(("d0", "s1"),)),
            form,
            operand_names,
        )


def test_vector_encoding_roles_share_one_low_storage_class() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    vector_keys = (
        "amd.xdna.aie2p.load.a.i8x64.indexed.immediate",
        "amd.xdna.aie2p.load.b.i8x64.indexed.immediate",
        "amd.xdna.aie2p.add.i8x64",
        "amd.xdna.aie2p.store.i8x64.indexed.immediate",
    )
    vector_register_classes = [
        alternative.reg_class
        for key in vector_keys
        for operand in descriptors[key].operands
        if operand.encoding_adapter_id != 0
        for alternative in operand.reg_alts
    ]
    assert vector_register_classes
    assert set(vector_register_classes) == {"aie2p.vec256"}
    assert {
        operand.unit_count
        for key in vector_keys
        for operand in descriptors[key].operands
        if operand.reg_alts[0].reg_class == "aie2p.vec256"
    } == {2}
    # X0 and X1 have the same raw hardware encoding. The operand supplies
    # the low bit that distinguishes the two whole 512-bit registers.
    register_ids = {
        row.name: index
        for index, row in enumerate(AIE2P_CORE_DESCRIPTOR_SET.physical_registers)
    }
    for key in vector_keys:
        for operand in descriptors[key].operands:
            if operand.reg_alts[0].reg_class != "aie2p.vec256":
                continue
            for index in (0, 1):
                cell = operand.encoding_adapter_id + register_ids[f"x{index}"]
                assert CORE_REGISTER_ENCODINGS.values[cell] == index


def test_every_allocatable_operand_encodes_its_physical_register() -> None:
    descriptors = AIE2P_CORE_DESCRIPTOR_SET
    register_ids = {
        row.name: index for index, row in enumerate(descriptors.physical_registers)
    }
    candidates = {
        (row.name, 1): list(row.physical_registers) for row in descriptors.reg_classes
    }
    for view in descriptors.physical_register_views:
        candidates.setdefault((view.reg_class, len(view.units)), []).append(
            view.physical_register
        )
    direct = {
        row.name: row.hardware_encoding for row in CORE_MACHINE_TABLE.physical_registers
    }
    adapters = {
        row.name: dict(row.effective_register_encodings)
        for row in CORE_MACHINE_TABLE.register_adapters
    }
    for spec, descriptor in zip(
        _DESCRIPTOR_SPECS, descriptors.descriptors, strict=True
    ):
        form = _MACHINE_FORMS[spec.form_name]
        types = {row.name: row.type_name for row in (*form.outputs, *form.inputs)}
        types.update(spec.encoding_adapter_overrides)
        for operand in descriptor.operands:
            if not operand.encoding_field_id:
                continue
            expected = adapters.get(types[operand.field_name], direct)
            for alternative in operand.reg_alts:
                registers = candidates[alternative.reg_class, operand.unit_count]
                assert registers
                for name in registers:
                    cell = operand.encoding_adapter_id + register_ids[name]
                    assert CORE_REGISTER_ENCODINGS.values[cell] == expected[name]


def test_floating_packet_descriptors_retain_complete_destination_clobbers() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    for operation in ("add", "sub"):
        packet = descriptors[f"amd.xdna.aie2p.{operation}.f32x16.configured"]
        complete = descriptors[f"amd.xdna.aie2p.{operation}.f32x64.configured"]
        assert [operand.field_name for operand in packet.operands[:4]] == [
            "dst",
            "acc1",
            "acc2",
            "acc",
        ]
        assert [operand.reg_alts[0].reg_class for operand in packet.operands[:4]] == [
            "aie2p.mbms",
            "aie2p.ebmll",
            "aie2p.ebmll",
            "aie2p.er",
        ]
        assert [operand.unit_count for operand in packet.operands[:4]] == [4, 1, 1, 1]
        assert packet.operands[0] == complete.operands[0]
        assert all(operand.encoding_adapter_id != 0 for operand in packet.operands[1:3])

    packet = descriptors["amd.xdna.aie2p.accumulate.bf16x16.configured"]
    complete = descriptors["amd.xdna.aie2p.accumulate.bf16x32.configured"]
    assert packet.operands[0] == complete.operands[0]
    assert packet.operands[0].unit_count == 4
    assert packet.operands[1].reg_alts[0].reg_class == "aie2p.ebmll"
    assert packet.operands[1].unit_count == 1
    assert packet.operands[1].encoding_adapter_id != 0
    assert packet.operands[1].read_event == complete.operands[1].read_event
    assert packet.operands[2:] == complete.operands[2:]

    low_move = descriptors["amd.xdna.aie2p.move.vector512.to.accumulator512.low"]
    assert [operand.reg_alts[0].reg_class for operand in low_move.operands] == [
        "aie2p.ebmll",
        "aie2p.vec256",
    ]
    assert [operand.unit_count for operand in low_move.operands] == [1, 2]

    low_widen = descriptors["amd.xdna.aie2p.convert.bf16x16.to.f32x16.low"]
    assert low_widen.operands[0].reg_alts[0].reg_class == "aie2p.ebmll"
    assert low_widen.operands[0].unit_count == 1
    assert low_widen.operands[0].encoding_adapter_id != 0
    low_narrow = descriptors["amd.xdna.aie2p.convert.f32x16.to.bf16x16.low"]
    assert low_narrow.operands[1].reg_alts[0].reg_class == "aie2p.ebmll"
    assert low_narrow.operands[1].unit_count == 1
    assert low_narrow.operands[1].encoding_adapter_id != 0

    classes = {row.name: row for row in CORE_MACHINE_TABLE.register_classes}
    registers = {row.name: row for row in CORE_MACHINE_TABLE.physical_registers}
    adapters = {row.name: row for row in CORE_MACHINE_TABLE.register_adapters}
    quarter_adapter = adapters["LOOM_eBMLL_eDM"]
    assert quarter_adapter.register_class == "eBMLL"
    assert quarter_adapter.effective_register_encodings == tuple(
        (
            quarter_name,
            registers[complete_name].hardware_encoding,
        )
        for quarter_name, complete_name in zip(
            classes["eBMLL"].candidates,
            classes["eDM"].candidates,
            strict=True,
        )
    )
    conversion_adapter = adapters["LOOM_eBMLL_OP_mBMm"]
    conversion_encodings = dict(adapters["OP_mBMm"].effective_register_encodings)
    assert conversion_adapter.register_class == "eBMLL"
    assert conversion_adapter.effective_register_encodings == tuple(
        (quarter_name, conversion_encodings[quarter_name])
        for quarter_name in classes["eBMLL"].candidates
    )
    narrow_adapter = adapters["LOOM_eBMLL_OP_mBMs"]
    narrow_encodings = dict(adapters["OP_mBMs"].effective_register_encodings)
    assert narrow_adapter.register_class == "eBMLL"
    assert narrow_adapter.effective_register_encodings == tuple(
        (quarter_name, narrow_encodings[quarter_name])
        for quarter_name in classes["eBMLL"].candidates
    )


def test_descriptor_encoding_ids_and_adapters_are_materialized() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    vector_add = descriptors["amd.xdna.aie2p.add.i32x16"]
    assert vector_add.encoding_id != 0
    assert [operand.field_name for operand in vector_add.operands] == [
        "d",
        "s1",
        "s2",
    ]
    assert all(operand.encoding_field_id != 0 for operand in vector_add.operands)
    assert all(operand.encoding_adapter_id != 0 for operand in vector_add.operands)
    assert all(operand.unit_count == 2 for operand in vector_add.operands)
    assert vector_add.operands[0].ready_stage == 2
    assert vector_add.operands[1].read_stage == 1

    vector_load = descriptors["amd.xdna.aie2p.load.a.i8x64.indexed.immediate"]
    assert vector_load.operands[0].ready_stage == 7
    assert vector_load.effects[0].width_bits == 512
    assert vector_load.schedule_alternatives == (
        "amd.xdna.aie2p.load.b.i8x64.indexed.immediate",
    )

    vector_store = descriptors["amd.xdna.aie2p.store.i8x64.indexed.immediate"]
    assert vector_store.effects[0].width_bits == 512

    vector_register_load = descriptors["amd.xdna.aie2p.load.a.i8x64.indexed.register"]
    vector_register_store = descriptors["amd.xdna.aie2p.store.i8x64.indexed.register"]
    assert [
        operand.reg_alts[0].reg_class for operand in vector_register_load.operands
    ] == ["aie2p.vec256", "aie2p.ep", "aie2p.edj"]
    assert [
        operand.reg_alts[0].reg_class for operand in vector_register_store.operands
    ] == ["aie2p.vec256", "aie2p.ep", "aie2p.edj"]
    assert vector_register_load.operands[0].unit_count == 2
    assert vector_register_store.operands[0].unit_count == 2
    assert vector_register_load.schedule_alternatives == (
        "amd.xdna.aie2p.load.b.i8x64.indexed.register",
    )
    assert vector_register_load.asm_forms[0].mnemonic == "vlda.512.i8x64.index"
    assert vector_register_store.asm_forms[0].mnemonic == "vst.512.i8x64.index"

    for element_type, memory_width_bits in (("i8", 8), ("i16", 16), ("i32", 32)):
        scalar_load = descriptors[
            f"amd.xdna.aie2p.load.scalar.{element_type}.indexed.immediate"
        ]
        scalar_store = descriptors[
            f"amd.xdna.aie2p.store.scalar.{element_type}.indexed.immediate"
        ]
        assert scalar_load.effects[0].width_bits == memory_width_bits
        assert scalar_store.effects[0].width_bits == memory_width_bits

        scalar_register_load = descriptors[
            f"amd.xdna.aie2p.load.scalar.{element_type}.indexed.register"
        ]
        scalar_register_store = descriptors[
            f"amd.xdna.aie2p.store.scalar.{element_type}.indexed.register"
        ]
        assert [
            operand.reg_alts[0].reg_class
            for operand in scalar_register_load.operands
            if OperandFlag.IMPLICIT not in operand.flags
        ] == ["aie2p.er", "aie2p.ep", "aie2p.edj"]
        assert [
            operand.reg_alts[0].reg_class
            for operand in scalar_register_store.operands
            if OperandFlag.IMPLICIT not in operand.flags
        ] == ["aie2p.er", "aie2p.ep", "aie2p.edj"]
        assert [
            operand.field_name
            for operand in scalar_register_store.operands
            if OperandFlag.IMPLICIT in operand.flags
        ] == (
            ["implicit_def_pe2_ads", "implicit_use_pe2_ads"]
            if element_type in ("i8", "i16")
            else []
        )
        assert scalar_register_load.asm_forms[0].mnemonic == (
            f"lda.{element_type}.index"
        )
        assert scalar_register_store.asm_forms[0].mnemonic == (
            f"st.{element_type}.index"
        )

    address_index_move = descriptors["amd.xdna.aie2p.move.to.address-index"]
    assert [
        operand.reg_alts[0].reg_class for operand in address_index_move.operands
    ] == ["aie2p.edj", "aie2p.er"]
    assert address_index_move.asm_forms[0].mnemonic == "mov.address-index"
    assert Constraint(ConstraintKind.REMATERIALIZABLE, 0) in (
        address_index_move.constraints
    )

    for name, register_class, mnemonic in (
        ("static-byte-offset.i32", "aie2p.er", "mov.static-byte-offset"),
        ("static-address-index.i20", "aie2p.edj", "mov.static-address-index"),
    ):
        static_offset = descriptors[f"amd.xdna.aie2p.materialize.{name}"]
        assert static_offset.asm_forms[0].mnemonic == mnemonic
        assert len(static_offset.operands) == 1
        assert static_offset.operands[0].reg_alts[0].reg_class == register_class
        assert static_offset.operands[0].encoding_adapter_id != 0
        assert static_offset.immediates[0].field_name == "i"
        assert static_offset.immediates[0].bit_width == 32
        assert static_offset.immediates[0].signed_min == -(2**31)
        assert static_offset.immediates[0].unsigned_max == 2**31 - 1
        assert static_offset.immediates[0].kind is ImmediateKind.SIGNED
        assert static_offset.effects == ()
        assert Constraint(ConstraintKind.REMATERIALIZABLE, 0) in (
            static_offset.constraints
        )

    for name in (
        "accumulator.clear.i32x64",
        "accumulator.clear.f32x64",
        "move.vector512.to.accumulator512",
    ):
        descriptor = descriptors[f"amd.xdna.aie2p.{name}"]
        assert Constraint(ConstraintKind.REMATERIALIZABLE, 0) in descriptor.constraints

    local_address = descriptors["amd.xdna.aie2p.materialize.local-address.i32"]
    assert local_address.semantic_tag == "memory.materialize.local-address.i32"
    assert local_address.asm_forms[0].mnemonic == "mov.local-address"
    assert len(local_address.operands) == 1
    assert local_address.operands[0].reg_alts[0].reg_class == "aie2p.ep"
    assert local_address.operands[0].unit_count == 1
    assert local_address.operands[0].encoding_field_id != 0
    assert local_address.operands[0].encoding_adapter_id != 0
    assert local_address.immediates[0].field_name == "i"
    assert local_address.immediates[0].bit_width == 32
    assert local_address.immediates[0].kind is ImmediateKind.ORDINAL
    assert local_address.immediates[0].flags == (
        ImmediateFlag.SYMBOLIC,
        ImmediateFlag.READ_ONLY_DATA,
    )
    assert local_address.effects == ()
    assert Constraint(ConstraintKind.REMATERIALIZABLE, 0) in local_address.constraints

    short_constant = descriptors["amd.xdna.aie2p.constant.i32.short"]
    full_constant = descriptors["amd.xdna.aie2p.constant.i32"]
    for descriptor in (short_constant, full_constant):
        assert descriptor.operands[0].reg_alts[0].reg_class == "aie2p.er"
        assert descriptor.operands[0].encoding_adapter_id != 0
        assert descriptor.operands[0].ready_stage == 1
        assert Constraint(ConstraintKind.REMATERIALIZABLE, 0) in descriptor.constraints

    scalar_move = descriptors["amd.xdna.aie2p.move.scalar"]
    assert [operand.field_name for operand in scalar_move.operands] == [
        "dst",
        "src",
    ]
    assert all(
        operand.reg_alts[0].reg_class == "aie2p.er" for operand in scalar_move.operands
    )
    assert all(operand.encoding_adapter_id != 0 for operand in scalar_move.operands)
    assert scalar_move.operands[0].ready_stage == 1
    assert scalar_move.operands[1].read_stage == 1

    address_move = descriptors["amd.xdna.aie2p.move.local-address"]
    assert address_move.semantic_tag == "register.move.local-address"
    assert address_move.asm_forms[0].mnemonic == "movs"
    assert all(
        operand.reg_alts[0].reg_class == "aie2p.ep" for operand in address_move.operands
    )
    assert DescriptorFlag.ALLOCATION_MOVE in address_move.flags

    link_to_scalar = descriptors["amd.xdna.aie2p.move.link-to-scalar"]
    scalar_to_link = descriptors["amd.xdna.aie2p.move.scalar-to-link"]
    assert [operand.reg_alts[0].reg_class for operand in link_to_scalar.operands] == [
        "aie2p.er",
        "aie2p.mlrm",
    ]
    assert [operand.reg_alts[0].reg_class for operand in scalar_to_link.operands] == [
        "aie2p.mlrm",
        "aie2p.er",
    ]
    assert link_to_scalar.asm_forms[0].mnemonic == "mov.link-to-scalar"
    assert scalar_to_link.asm_forms[0].mnemonic == "mov.scalar-to-link"
    assert DescriptorFlag.ALLOCATION_MOVE in link_to_scalar.flags
    assert DescriptorFlag.ALLOCATION_MOVE in scalar_to_link.flags

    address_to_scalar = descriptors["amd.xdna.aie2p.move.local-address-to-scalar"]
    scalar_to_address = descriptors["amd.xdna.aie2p.move.scalar-to-local-address"]
    assert [
        operand.reg_alts[0].reg_class for operand in address_to_scalar.operands
    ] == ["aie2p.er", "aie2p.ep"]
    assert [
        operand.reg_alts[0].reg_class for operand in scalar_to_address.operands
    ] == ["aie2p.ep", "aie2p.er"]
    assert address_to_scalar.asm_forms[0].mnemonic == "mov.address-to-scalar"
    assert scalar_to_address.asm_forms[0].mnemonic == "mov.scalar-to-address"

    predicate_compare = descriptors["amd.xdna.aie2p.cmp.eqz.i8x64"]
    assert [operand.field_name for operand in predicate_compare.operands] == [
        "cmp",
        "s2",
    ]
    assert predicate_compare.operands[0].reg_alts[0].reg_class == "aie2p.elpredicate"
    assert predicate_compare.operands[1].reg_alts[0].reg_class == "aie2p.vec256"
    assert predicate_compare.operands[1].unit_count == 2

    predicate_extract = descriptors["amd.xdna.aie2p.extract.predicate64.immediate"]
    assert [operand.field_name for operand in predicate_extract.operands] == [
        "dst",
        "s1",
        "implicit_use_vaddsign1",
    ]
    assert [
        operand.reg_alts[0].reg_class for operand in predicate_extract.operands
    ] == ["aie2p.elpredicate", "aie2p.vec256", "aie2p.state.vaddsign1"]
    assert [operand.unit_count for operand in predicate_extract.operands] == [1, 2, 1]
    assert predicate_extract.asm_forms[0].mnemonic == "vextract.predicate64"

    byte_select = descriptors["amd.xdna.aie2p.select.i8x64"]
    word_select = descriptors["amd.xdna.aie2p.select.i32x16"]
    assert [operand.field_name for operand in byte_select.operands] == [
        "d",
        "s1",
        "s2",
        "sel",
    ]
    assert [operand.reg_alts[0].reg_class for operand in byte_select.operands] == [
        "aie2p.vec256",
        "aie2p.vec256",
        "aie2p.vec256",
        "aie2p.elpredicate",
    ]
    assert all(operand.unit_count == 2 for operand in byte_select.operands[:3])
    assert word_select.operands[-1].reg_alts[0].reg_class == "aie2p.ers16"

    byte_shift = descriptors["amd.xdna.aie2p.shift.bytes.x.configured"]
    assert [operand.field_name for operand in byte_shift.operands] == [
        "d",
        "s1",
        "s2",
        "shift",
    ]
    assert [operand.reg_alts[0].reg_class for operand in byte_shift.operands] == [
        "aie2p.vec256",
        "aie2p.vec256",
        "aie2p.vec256",
        "aie2p.er",
    ]
    assert [operand.unit_count for operand in byte_shift.operands] == [2, 2, 2, 1]
    assert byte_shift.asm_forms[0].mnemonic == "vshift"

    select_constant = descriptors["amd.xdna.aie2p.constant.i32.select"]
    assert select_constant.op_kind is DescriptorOpKind.CONST
    assert select_constant.operands[0].field_name == "dst"
    assert select_constant.operands[0].reg_alts[0].reg_class == "aie2p.ers16"
    assert select_constant.asm_forms[0].mnemonic == "mov.select"

    scalar_selector = descriptors["amd.xdna.aie2p.select.mask.i32"]
    assert scalar_selector.operands[0].field_name == "d0"
    assert scalar_selector.operands[0].reg_alts[0].reg_class == "aie2p.ers16"
    assert scalar_selector.operands[1].field_name == "s0"
    assert scalar_selector.operands[1].reg_alts[0].reg_class == "aie2p.er"

    for width in (8, 16, 32):
        for operation, signedness, sign_register in (
            ("min", "signed", "vaddsign1"),
            ("max", "signed", "vaddsign1"),
            ("min", "unsigned", "vaddsign0"),
            ("max", "unsigned", "vaddsign0"),
        ):
            key = f"amd.xdna.aie2p.{operation}.{signedness}.i{width}x{512 // width}"
            descriptor = descriptors[key]
            assert [operand.field_name for operand in descriptor.operands[:3]] == [
                "d",
                "s1",
                "s2",
            ]
            assert [
                operand.reg_alts[0].reg_class for operand in descriptor.operands[:3]
            ] == [
                "aie2p.vec256",
                "aie2p.vec256",
                "aie2p.vec256",
            ]
            assert all(operand.unit_count == 2 for operand in descriptor.operands[:3])
            hardwired_compare = descriptor.operands[3]
            assert hardwired_compare.field_name == "implicit_output_cmp"
            assert hardwired_compare.role is OperandRole.IMPLICIT
            assert hardwired_compare.reg_alts[0].reg_class == (
                "aie2p.ml8m" if width == 8 else "aie2p.mr16_vcompare"
            )
            assert hardwired_compare.reg_alts[0].flags == (
                RegClassAltFlag.PHYSICAL_ONLY,
            )
            assert set(hardwired_compare.flags) == {
                OperandFlag.IMPLICIT,
                OperandFlag.STATE_WRITE,
            }
            assert hardwired_compare.encoding_field_id == 0
            assert descriptor.asm_forms[0].results == ("d",)
            assert descriptor.operands[-1].field_name == (
                f"implicit_use_{sign_register}"
            )
            assert descriptor.operands[-1].reg_alts[0].reg_class == (
                f"aie2p.state.{sign_register}"
            )


def test_state_free_vector_broadcasts_can_rematerialize() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    integer_shapes = ((8, 64), (16, 32), (32, 16), (64, 8))
    keys = (
        *(f"amd.xdna.aie2p.splat.i{width}x{lanes}" for width, lanes in integer_shapes),
        *(
            f"amd.xdna.aie2p.broadcast.i{width}x{lanes}.from-vector"
            for width, lanes in integer_shapes
        ),
        "amd.xdna.aie2p.broadcast.bf16x8.to.bf16x32",
    )
    rematerializable = Constraint(ConstraintKind.REMATERIALIZABLE, 0)
    for key in keys:
        descriptor = descriptors[key]
        assert descriptor.op_kind is DescriptorOpKind.OP
        assert descriptor.effects == ()
        assert DescriptorFlag.DEAD_REMOVABLE in descriptor.flags
        assert [operand.role for operand in descriptor.operands] == [
            OperandRole.RESULT,
            OperandRole.OPERAND,
        ]
        assert all(
            OperandFlag.IMPLICIT not in operand.flags for operand in descriptor.operands
        )
        assert rematerializable in descriptor.constraints
        if ".splat." in descriptor.semantic_tag:
            assert InstructionClass.REGISTER_MOVE in descriptor.instruction_classes


def test_state_free_vector_bitwise_results_can_rematerialize() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    rematerializable = Constraint(ConstraintKind.REMATERIALIZABLE, 0)
    for operation in ("and", "or"):
        descriptor = descriptors[f"amd.xdna.aie2p.{operation}.bits512"]
        assert descriptor.op_kind is DescriptorOpKind.OP
        assert descriptor.effects == ()
        assert DescriptorFlag.DEAD_REMOVABLE in descriptor.flags
        assert [operand.role for operand in descriptor.operands] == [
            OperandRole.RESULT,
            OperandRole.OPERAND,
            OperandRole.OPERAND,
        ]
        assert all(
            OperandFlag.IMPLICIT not in operand.flags for operand in descriptor.operands
        )
        assert rematerializable in descriptor.constraints


def test_scalar_address_descriptors_expose_fixed_register_state() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }

    move_to_state = descriptors["amd.xdna.aie2p.move.to.division-state"]
    move_from_state = descriptors["amd.xdna.aie2p.move.from.division-state"]
    assert [operand.reg_alts[0].reg_class for operand in move_to_state.operands] == [
        "aie2p.mr31_divs",
        "aie2p.er",
    ]
    assert [operand.reg_alts[0].reg_class for operand in move_from_state.operands] == [
        "aie2p.er",
        "aie2p.mr31_divs",
    ]
    assert move_to_state.asm_forms[0].mnemonic == "mov.dividend"
    assert move_from_state.asm_forms[0].mnemonic == "mov.quotient"
    assert move_to_state.operands[0].flags == (OperandFlag.STATE_WRITE,)
    assert move_from_state.operands[1].flags == (OperandFlag.STATE_READ,)

    divide_step = descriptors["amd.xdna.aie2p.divide.step.unsigned.i32"]
    assert [operand.field_name for operand in divide_step.operands] == [
        "d0",
        "sd_out",
        "sd",
        "s0",
        "s1",
    ]
    assert [operand.reg_alts[0].reg_class for operand in divide_step.operands] == [
        "aie2p.er",
        "aie2p.mr31_divs",
        "aie2p.mr31_divs",
        "aie2p.er",
        "aie2p.er",
    ]
    assert len(divide_step.constraints) == 1
    assert divide_step.constraints[0].kind is ConstraintKind.TIED
    assert divide_step.constraints[0].lhs_operand_index == 1
    assert divide_step.constraints[0].rhs_operand_index == 2
    assert divide_step.asm_forms[0].results == ("d0", "sd_out")
    assert divide_step.asm_forms[0].operands == ("sd", "s0", "s1")
    assert divide_step.operands[1].flags == (OperandFlag.STATE_WRITE,)
    assert divide_step.operands[2].flags == (OperandFlag.STATE_READ,)

    multiply_add = descriptors["amd.xdna.aie2p.madd.i32"]
    assert [operand.field_name for operand in multiply_add.operands] == [
        "d0",
        "a0",
        "s0",
        "s1",
    ]
    assert len(multiply_add.constraints) == 1
    assert multiply_add.constraints[0].kind is ConstraintKind.TIED
    assert multiply_add.constraints[0].lhs_operand_index == 0
    assert multiply_add.constraints[0].rhs_operand_index == 1

    for key in (
        "amd.xdna.aie2p.select.zero.i32",
        "amd.xdna.aie2p.select.nonzero.i32",
    ):
        select = descriptors[key]
        assert select.operands[-1].field_name == "s2"
        assert select.operands[-1].reg_alts[0].reg_class == "aie2p.mr27_select"
        assert select.operands[-1].encoding_field_id == 0

    for key in (
        "amd.xdna.aie2p.cmp.slt.i32.select",
        "amd.xdna.aie2p.cmp.ult.i32.select",
    ):
        compare = descriptors[key]
        assert compare.operands[0].reg_alts[0].reg_class == "aie2p.mr27_select"

    fixed_classes = {
        register_class.name: register_class
        for register_class in AIE2P_CORE_DESCRIPTOR_SET.reg_classes
        if register_class.name in ("aie2p.mr27_select", "aie2p.mr31_divs")
    }
    assert fixed_classes["aie2p.mr27_select"].physical_registers == ("r27",)
    assert fixed_classes["aie2p.mr31_divs"].physical_registers == ("r31",)


def test_vector_predicates_use_one_partially_addressable_el_value() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    rematerializable = Constraint(ConstraintKind.REMATERIALIZABLE, 0)
    low_constant = descriptors["amd.xdna.aie2p.constant.i32.predicate.low32"]
    assert low_constant.op_kind is DescriptorOpKind.CONST
    assert low_constant.operands[0].reg_alts[0].reg_class == "aie2p.elpredicate"
    assert (
        low_constant.operands[0].reg_alts[0].register_part == "aie2p.elpredicate.low32"
    )
    assert low_constant.operands[0].encoding_adapter_id != 0
    assert low_constant.immediates[0].field_name == "i"
    assert low_constant.immediates[0].signed_min == -(1 << 31)
    assert low_constant.immediates[0].unsigned_max == (1 << 31) - 1

    high_constant = descriptors["amd.xdna.aie2p.predicate.complete.constant.high32"]
    assert [operand.field_name for operand in high_constant.operands] == [
        "dst",
        "storage",
    ]
    assert (
        high_constant.operands[0].reg_alts[0].register_part
        == "aie2p.elpredicate.high32"
    )
    assert high_constant.operands[0].encoding_adapter_id != 0
    assert (
        high_constant.operands[1].reg_alts[0].register_part == "aie2p.elpredicate.low32"
    )
    assert set(high_constant.operands[1].flags) == {
        OperandFlag.IMPLICIT,
        OperandFlag.STORAGE_CONTINUATION,
    }
    assert high_constant.constraints == (
        Constraint(ConstraintKind.REMATERIALIZABLE, 0),
        Constraint(ConstraintKind.TIED, 0, 1),
    )
    assert high_constant.asm_forms[0].operands == ("storage",)
    assert high_constant.immediates[0].signed_min == -(1 << 31)
    assert high_constant.immediates[0].unsigned_max == (1 << 31) - 1

    for width in (16, 32):
        compare = descriptors[
            f"amd.xdna.aie2p.cmp.lt.signed.i{width}x{512 // width}.el.low32"
        ]
        assert compare.operands[0].reg_alts[0].reg_class == "aie2p.elpredicate"
        assert (
            compare.operands[0].reg_alts[0].register_part == "aie2p.elpredicate.low32"
        )
        assert compare.operands[0].encoding_adapter_id != 0

        select = descriptors[f"amd.xdna.aie2p.select.i{width}x{512 // width}.mask64"]
        assert select.operands[-1].field_name == "sel"
        assert select.operands[-1].reg_alts[0].reg_class == "aie2p.elpredicate"
        assert (
            select.operands[-1].reg_alts[0].register_part == "aie2p.elpredicate.low32"
        )
        assert select.operands[-1].encoding_adapter_id != 0

    for width in (8, 16, 32):
        suffix = ".el.low32" if width != 8 else ""
        for relation in ("lt", "ge"):
            for signedness in ("signed", "unsigned"):
                compare = descriptors[
                    f"amd.xdna.aie2p.cmp.{relation}.{signedness}."
                    f"i{width}x{512 // width}{suffix}"
                ]
                assert rematerializable in compare.constraints

    for word, register_part in (
        ("low32", "aie2p.elpredicate.low32"),
        ("high32", "aie2p.elpredicate.high32"),
    ):
        mask = descriptors[f"amd.xdna.aie2p.predicate.mask.{word}.to.low32"]
        assert [operand.field_name for operand in mask.operands] == [
            "d0",
            "s0",
            "s1",
        ]
        assert mask.operands[0].reg_alts[0].reg_class == "aie2p.elpredicate"
        assert mask.operands[0].reg_alts[0].register_part == "aie2p.elpredicate.low32"
        assert mask.operands[1].reg_alts[0].reg_class == "aie2p.elpredicate"
        assert mask.operands[1].reg_alts[0].register_part == register_part
        assert all(operand.encoding_adapter_id != 0 for operand in mask.operands[:2])
        assert mask.operands[2].reg_alts[0].reg_class == "aie2p.er"
        assert mask.constraints == ()
        assert mask.asm_forms[0].operands == ("s0", "s1")

    high_or = descriptors["amd.xdna.aie2p.predicate.or.low32.to.high32"]
    assert [operand.field_name for operand in high_or.operands] == [
        "d0",
        "s0",
        "s1",
        "storage",
    ]
    assert [operand.reg_alts[0].register_part for operand in high_or.operands] == [
        "aie2p.elpredicate.high32",
        "aie2p.elpredicate.low32",
        "aie2p.elpredicate.low32",
        "aie2p.elpredicate.low32",
    ]
    assert high_or.constraints == (Constraint(ConstraintKind.TIED, 0, 3),)
    assert high_or.asm_forms[0].operands == ("s0", "s1", "storage")

    low_copy = descriptors["amd.xdna.aie2p.predicate.copy.scalar.to.low32"]
    assert [operand.field_name for operand in low_copy.operands] == [
        "d0",
        "s0",
        "s1",
    ]
    assert low_copy.operands[0].reg_alts[0].reg_class == "aie2p.elpredicate"
    assert low_copy.operands[0].reg_alts[0].register_part == "aie2p.elpredicate.low32"
    assert low_copy.operands[0].encoding_adapter_id != 0
    assert all(
        operand.reg_alts[0].reg_class == "aie2p.er" for operand in low_copy.operands[1:]
    )
    assert low_copy.constraints == ()
    assert low_copy.asm_forms[0].operands == ("s0", "s1")

    high_copy = descriptors["amd.xdna.aie2p.predicate.copy.scalar.to.high32"]
    assert [operand.field_name for operand in high_copy.operands] == [
        "d0",
        "s0",
        "s1",
        "storage",
    ]
    assert high_copy.operands[0].reg_alts[0].reg_class == "aie2p.elpredicate"
    assert high_copy.operands[0].reg_alts[0].register_part == "aie2p.elpredicate.high32"
    assert high_copy.operands[0].encoding_adapter_id != 0
    assert all(
        operand.reg_alts[0].reg_class == "aie2p.er"
        for operand in high_copy.operands[1:3]
    )
    high_copy_storage = high_copy.operands[3]
    assert high_copy_storage.reg_alts[0].register_part == "aie2p.elpredicate.low32"
    assert set(high_copy_storage.flags) == {
        OperandFlag.IMPLICIT,
        OperandFlag.STORAGE_CONTINUATION,
    }
    assert high_copy.constraints == (Constraint(ConstraintKind.TIED, 0, 3),)
    assert high_copy.asm_forms[0].operands == ("s0", "s1", "storage")

    for width in (8, 16, 32):
        suffix = ".el.low32" if width != 8 else ""
        equality = descriptors[
            f"amd.xdna.aie2p.cmp.eqz.i{width}x{512 // width}{suffix}"
        ]
        assert rematerializable in equality.constraints

    for operation in ("and", "or", "xor"):
        low = descriptors[f"amd.xdna.aie2p.predicate.{operation}.low32"]
        tied_low = descriptors[f"amd.xdna.aie2p.predicate.{operation}.low32.rhs_tied"]
        high = descriptors[f"amd.xdna.aie2p.predicate.{operation}.high32"]
        tied_high = descriptors[f"amd.xdna.aie2p.predicate.{operation}.high32.rhs_tied"]
        assert all(
            operand.reg_alts[0].register_part == "aie2p.elpredicate.low32"
            for operand in low.operands
        )
        assert all(
            operand.reg_alts[0].register_part == "aie2p.elpredicate.low32"
            for operand in tied_low.operands
        )
        assert tied_low.constraints == (
            Constraint(ConstraintKind.TIED, 0, 2),
            Constraint(ConstraintKind.DESTRUCTIVE, 0, 2),
        )
        assert tied_low.asm_forms[0].operands == ("s0", "s1")
        assert all(
            operand.reg_alts[0].register_part == "aie2p.elpredicate.high32"
            for operand in tied_high.operands
        )
        assert tied_high.constraints == (Constraint(ConstraintKind.TIED, 0, 2),)
        assert tied_high.asm_forms[0].operands == ("s0", "s1")
        assert all(
            operand.reg_alts[0].register_part == "aie2p.elpredicate.high32"
            for operand in high.operands[:3]
        )
        continuation = high.operands[3]
        assert continuation.field_name == "storage"
        assert continuation.reg_alts[0].register_part == "aie2p.elpredicate.low32"
        assert set(continuation.flags) == {
            OperandFlag.IMPLICIT,
            OperandFlag.STORAGE_CONTINUATION,
        }
        assert len(high.constraints) == 1
        assert high.constraints[0].kind is ConstraintKind.TIED
        assert high.constraints[0].lhs_operand_index == 0
        assert high.constraints[0].rhs_operand_index == 3
        assert high.asm_forms[0].operands == ("s0", "s1", "storage")

    for word, source_part in (
        ("low32", "aie2p.elpredicate.low32"),
        ("high32", "aie2p.elpredicate.high32"),
    ):
        shift = descriptors[f"amd.xdna.aie2p.predicate.shift.{word}"]
        assert [operand.field_name for operand in shift.operands] == [
            "d0",
            "s0",
            "s1",
        ]
        assert shift.operands[0].reg_alts[0].reg_class == "aie2p.elpredicate"
        assert shift.operands[0].reg_alts[0].register_part == "aie2p.elpredicate.low32"
        assert shift.operands[0].encoding_adapter_id != 0
        assert shift.operands[1].reg_alts[0].reg_class == "aie2p.elpredicate"
        assert shift.operands[1].reg_alts[0].register_part == source_part
        assert shift.operands[1].encoding_adapter_id != 0
        assert shift.operands[2].reg_alts[0].reg_class == "aie2p.er"
        assert shift.asm_forms[0].mnemonic == f"predicate.shift.{word}"

        high_shift = descriptors[f"amd.xdna.aie2p.predicate.shift.{word}.to.high32"]
        assert [operand.field_name for operand in high_shift.operands] == [
            "d0",
            "s0",
            "s1",
            "storage",
        ]
        assert high_shift.operands[0].reg_alts[0].reg_class == "aie2p.elpredicate"
        assert (
            high_shift.operands[0].reg_alts[0].register_part
            == "aie2p.elpredicate.high32"
        )
        assert high_shift.operands[0].encoding_adapter_id != 0
        assert high_shift.operands[1].reg_alts[0].reg_class == "aie2p.elpredicate"
        assert high_shift.operands[1].reg_alts[0].register_part == source_part
        assert high_shift.operands[1].encoding_adapter_id != 0
        assert high_shift.operands[2].reg_alts[0].reg_class == "aie2p.er"
        continuation = high_shift.operands[3]
        assert continuation.reg_alts[0].register_part == "aie2p.elpredicate.low32"
        assert set(continuation.flags) == {
            OperandFlag.IMPLICIT,
            OperandFlag.STORAGE_CONTINUATION,
        }
        assert high_shift.constraints == (Constraint(ConstraintKind.TIED, 0, 3),)
        assert high_shift.asm_forms[0].mnemonic == (f"predicate.shift.{word}.to.high32")
        assert high_shift.asm_forms[0].operands == ("s0", "s1", "storage")

    complete = descriptors["amd.xdna.aie2p.predicate.complete.zero.high32"]
    assert complete.operands[0].reg_alts[0].register_part == "aie2p.elpredicate.high32"
    assert complete.operands[1].reg_alts[0].register_part == "aie2p.elpredicate.low32"
    assert OperandFlag.STORAGE_CONTINUATION in complete.operands[1].flags
    assert rematerializable in complete.constraints
    complete_ties = [
        constraint
        for constraint in complete.constraints
        if constraint.kind is ConstraintKind.TIED
    ]
    assert complete_ties == [Constraint(ConstraintKind.TIED, 0, 1)]
    assert complete.asm_forms[0].operands == ("storage",)


def test_vector_multiply_descriptors_own_configuration_state() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }

    config_constant = descriptors["amd.xdna.aie2p.constant.i32.mova"]
    shift_constant = descriptors["amd.xdna.aie2p.constant.i32.shift"]
    assert config_constant.operands[0].reg_alts[0].reg_class == "aie2p.er"
    assert shift_constant.operands[0].reg_alts[0].reg_class == "aie2p.es"

    multiply = descriptors["amd.xdna.aie2p.multiply.i16x32.configured"]
    assert [operand.field_name for operand in multiply.operands] == [
        "dst",
        "s1",
        "s2",
        "acc",
    ]
    assert [operand.reg_alts[0].reg_class for operand in multiply.operands] == [
        "aie2p.edm",
        "aie2p.vec256",
        "aie2p.vec256",
        "aie2p.er",
    ]
    assert [operand.unit_count for operand in multiply.operands] == [1, 2, 2, 1]
    bf16_multiply = descriptors["amd.xdna.aie2p.multiply.bf16x32.configured"]
    assert [operand.field_name for operand in bf16_multiply.operands] == [
        "dst",
        "s1",
        "s2",
        "acc",
        "implicit_def_srfpflags",
        "implicit_use_crfpmask",
    ]
    assert [operand.reg_alts[0].reg_class for operand in bf16_multiply.operands] == [
        "aie2p.mbms",
        "aie2p.vec256",
        "aie2p.vec256",
        "aie2p.er",
        "aie2p.state.srfpflags",
        "aie2p.state.crfpmask",
    ]
    assert [operand.unit_count for operand in bf16_multiply.operands] == [
        4,
        2,
        2,
        1,
        1,
        1,
    ]

    bf16_accumulate = descriptors["amd.xdna.aie2p.accumulate.bf16x32.configured"]
    assert [operand.field_name for operand in bf16_accumulate.operands] == [
        "dst",
        "acc1",
        "s1",
        "s2",
        "acc",
        "implicit_def_srfpflags",
        "implicit_use_crfpmask",
    ]
    assert [operand.reg_alts[0].reg_class for operand in bf16_accumulate.operands] == [
        "aie2p.mbms",
        "aie2p.mbms",
        "aie2p.vec256",
        "aie2p.vec256",
        "aie2p.er",
        "aie2p.state.srfpflags",
        "aie2p.state.crfpmask",
    ]
    assert [operand.unit_count for operand in bf16_accumulate.operands] == [
        4,
        4,
        2,
        2,
        1,
        1,
        1,
    ]

    bf16_convert = descriptors["amd.xdna.aie2p.convert.f32x32.to.bf16x32"]
    assert [operand.field_name for operand in bf16_convert.operands] == [
        "dst",
        "src",
        "implicit_def_srf2fflags",
        "implicit_use_crf2fmask",
        "implicit_use_crrnd",
    ]
    assert [operand.reg_alts[0].reg_class for operand in bf16_convert.operands] == [
        "aie2p.vec256",
        "aie2p.mbms",
        "aie2p.state.srf2fflags",
        "aie2p.state.crf2fmask",
        "aie2p.mcrrnd",
    ]
    assert [operand.unit_count for operand in bf16_convert.operands] == [2, 2, 1, 1, 1]

    bf16_widen = descriptors["amd.xdna.aie2p.convert.bf16x32.to.f32x32"]
    assert [operand.field_name for operand in bf16_widen.operands] == ["dst", "src"]
    assert [operand.reg_alts[0].reg_class for operand in bf16_widen.operands] == [
        "aie2p.mbms",
        "aie2p.vec256",
    ]
    assert [operand.unit_count for operand in bf16_widen.operands] == [2, 2]

    bf16_floor = descriptors["amd.xdna.aie2p.convert.floor.bf16x16.to.i32x16"]
    assert [operand.field_name for operand in bf16_floor.operands] == [
        "dst",
        "src",
        "shft",
        "implicit_def_srf2iflags",
        "implicit_use_crf2imask",
    ]
    assert [operand.reg_alts[0].reg_class for operand in bf16_floor.operands] == [
        "aie2p.vec256",
        "aie2p.vec256",
        "aie2p.es",
        "aie2p.state.srf2iflags",
        "aie2p.state.crf2imask",
    ]
    assert [operand.unit_count for operand in bf16_floor.operands] == [2, 1, 1, 1, 1]
    assert [
        (operand.read_stage, operand.ready_stage) for operand in bf16_floor.operands
    ] == [(0, 2), (1, 0), (1, 0), (0, 3), (2, 0)]

    for numeric_kind in ("s8s8", "u8s8", "s8u8", "u8u8"):
        matrix_multiply = descriptors[
            f"amd.xdna.aie2p.matrix.multiply.{numeric_kind}.m8n8k8.configured"
        ]
        assert [operand.field_name for operand in matrix_multiply.operands] == [
            "dst",
            "s1",
            "s2",
            "acc",
        ]
        assert [
            operand.reg_alts[0].reg_class for operand in matrix_multiply.operands
        ] == [
            "aie2p.mbms",
            "aie2p.vec256",
            "aie2p.vec256",
            "aie2p.er",
        ]
        assert [operand.unit_count for operand in matrix_multiply.operands] == [
            4,
            2,
            2,
            1,
        ]

        matrix_accumulate = descriptors[
            f"amd.xdna.aie2p.matrix.accumulate.{numeric_kind}.m8n8k8.configured"
        ]
        assert [operand.field_name for operand in matrix_accumulate.operands] == [
            "dst",
            "acc1",
            "s1",
            "s2",
            "acc",
        ]
        assert [
            operand.reg_alts[0].reg_class for operand in matrix_accumulate.operands
        ] == [
            "aie2p.mbms",
            "aie2p.mbms",
            "aie2p.vec256",
            "aie2p.vec256",
            "aie2p.er",
        ]
        assert [operand.unit_count for operand in matrix_accumulate.operands] == [
            4,
            4,
            2,
            2,
            1,
        ]

    packed_dot = descriptors["amd.xdna.aie2p.dot4i.i8x64.configured"]
    assert [operand.field_name for operand in packed_dot.operands] == [
        "dst",
        "s1",
        "s2",
        "acc",
    ]
    assert [operand.reg_alts[0].reg_class for operand in packed_dot.operands] == [
        "aie2p.mbms",
        "aie2p.vec256",
        "aie2p.vec256",
        "aie2p.er",
    ]
    assert [operand.unit_count for operand in packed_dot.operands] == [4, 4, 2, 1]

    for source_lane_count in (32, 64):
        result_lane_count = source_lane_count * 2
        for source_kind, sign_bit in (("u", 0), ("s", 1)):
            unpack = descriptors[
                f"amd.xdna.aie2p.unpack.{source_kind}4x{result_lane_count}.to."
                f"{source_kind}8x{result_lane_count}.configured"
            ]
            assert [operand.field_name for operand in unpack.operands] == [
                "dst",
                "src",
                "implicit_use_crunpacksize",
                f"implicit_use_unpacksign{sign_bit}",
            ]
            assert [operand.reg_alts[0].reg_class for operand in unpack.operands] == [
                "aie2p.vec256",
                "aie2p.vec256",
                "aie2p.mcrunpacksize",
                f"aie2p.state.unpacksign{sign_bit}",
            ]
            assert [operand.unit_count for operand in unpack.operands] == [
                result_lane_count // 32,
                source_lane_count // 32,
                1,
                1,
            ]

    for shape, result_units, source_units in (
        ("2x.w-to-b", 1, 1),
        ("4x.w-to-c", 2, 1),
        ("2x.x-to-c", 2, 2),
        ("4x.x-to-d", 4, 2),
    ):
        for signedness, sign_bit in (("unsigned", 0), ("signed", 1)):
            widen = descriptors[f"amd.xdna.aie2p.widen.{shape}.{signedness}.configured"]
            assert [operand.field_name for operand in widen.operands] == [
                "dst",
                "src",
                "su",
                "implicit_def_srups_of",
                "implicit_use_crsat",
                "implicit_use_crupsmode",
                f"implicit_use_upssign{sign_bit}",
            ]
            assert [
                operand.reg_alts[0].reg_class for operand in widen.operands[:3]
            ] == ["aie2p.mbms", "aie2p.vec256", "aie2p.es"]
            assert [operand.unit_count for operand in widen.operands[:3]] == [
                result_units,
                source_units,
                1,
            ]

    for width, result_units, source_units in (("w", 1, 2), ("x", 2, 4)):
        pack = descriptors[f"amd.xdna.aie2p.pack.{width}.trunc.configured"]
        assert [operand.field_name for operand in pack.operands] == [
            "dst",
            "src",
            "implicit_use_crpacksize",
            "implicit_use_crsat",
            "implicit_use_packsign0",
        ]
        assert [operand.reg_alts[0].reg_class for operand in pack.operands[:2]] == [
            "aie2p.vec256",
            "aie2p.vec256",
        ]
        assert [operand.unit_count for operand in pack.operands[:2]] == [
            result_units,
            source_units,
        ]

    bf16_outer_product = descriptors[
        "amd.xdna.aie2p.matrix.accumulate.bf16bf16.m8n8k1.configured"
    ]
    assert [
        operand.reg_alts[0].reg_class for operand in bf16_outer_product.operands[:5]
    ] == [
        "aie2p.mbms",
        "aie2p.mbms",
        "aie2p.vec256",
        "aie2p.vec256",
        "aie2p.er",
    ]
    assert [operand.unit_count for operand in bf16_outer_product.operands[:5]] == [
        4,
        4,
        4,
        4,
        1,
    ]

    f32_add = descriptors["amd.xdna.aie2p.add.f32x64.configured"]
    assert [operand.field_name for operand in f32_add.operands[:4]] == [
        "dst",
        "acc1",
        "acc2",
        "acc",
    ]
    assert [operand.reg_alts[0].reg_class for operand in f32_add.operands[:4]] == [
        "aie2p.mbms",
        "aie2p.mbms",
        "aie2p.mbms",
        "aie2p.er",
    ]
    assert [operand.unit_count for operand in f32_add.operands[:4]] == [4, 4, 4, 1]

    accumulator_shuffle = descriptors[
        "amd.xdna.aie2p.shuffle.x.to.accumulator512.configured"
    ]
    assert [operand.field_name for operand in accumulator_shuffle.operands[:4]] == [
        "dst",
        "s1",
        "s2",
        "mod",
    ]
    assert [
        operand.reg_alts[0].reg_class for operand in accumulator_shuffle.operands[:4]
    ] == ["aie2p.mbmsm", "aie2p.vec256", "aie2p.vec256", "aie2p.er"]
    assert [operand.unit_count for operand in accumulator_shuffle.operands[:4]] == [
        1,
        2,
        2,
        1,
    ]

    bf16_broadcast = descriptors["amd.xdna.aie2p.broadcast.bf16x8.to.bf16x32"]
    assert [operand.reg_alts[0].reg_class for operand in bf16_broadcast.operands] == [
        "aie2p.vec256",
        "aie2p.vec256",
    ]
    assert [operand.unit_count for operand in bf16_broadcast.operands] == [2, 2]

    vector512_move = descriptors["amd.xdna.aie2p.move.vector512"]
    assert [operand.reg_alts[0].reg_class for operand in vector512_move.operands] == [
        "aie2p.vec256",
        "aie2p.vec256",
    ]
    assert [operand.unit_count for operand in vector512_move.operands] == [2, 2]

    vec256_move = descriptors["amd.xdna.aie2p.move.vec256"]
    assert [operand.reg_alts[0].reg_class for operand in vec256_move.operands] == [
        "aie2p.vec256",
        "aie2p.vec256",
    ]
    assert [operand.unit_count for operand in vec256_move.operands] == [1, 1]

    vector_to_accumulator_move = descriptors[
        "amd.xdna.aie2p.move.vector512.to.accumulator512"
    ]
    assert [
        operand.reg_alts[0].reg_class for operand in vector_to_accumulator_move.operands
    ] == ["aie2p.mbms", "aie2p.vec256"]
    assert [operand.unit_count for operand in vector_to_accumulator_move.operands] == [
        1,
        2,
    ]

    accumulator_to_vector_move = descriptors[
        "amd.xdna.aie2p.move.accumulator512.to.vector512"
    ]
    assert [
        operand.reg_alts[0].reg_class for operand in accumulator_to_vector_move.operands
    ] == ["aie2p.vec256", "aie2p.mbms"]
    assert [operand.unit_count for operand in accumulator_to_vector_move.operands] == [
        2,
        1,
    ]

    accumulator_move = descriptors["amd.xdna.aie2p.move.accumulator512"]
    assert [operand.reg_alts[0].reg_class for operand in accumulator_move.operands] == [
        "aie2p.mbms",
        "aie2p.mbms",
    ]
    assert [operand.unit_count for operand in accumulator_move.operands] == [1, 1]

    f32_subtract = descriptors["amd.xdna.aie2p.sub.f32x64.configured"]
    assert [operand.reg_alts[0].reg_class for operand in f32_subtract.operands[:4]] == [
        "aie2p.mbms",
        "aie2p.mbms",
        "aie2p.mbms",
        "aie2p.er",
    ]
    assert [operand.unit_count for operand in f32_subtract.operands[:4]] == [
        4,
        4,
        4,
        1,
    ]

    accumulator_clear = descriptors["amd.xdna.aie2p.accumulator.clear.i32x64"]
    assert accumulator_clear.operands[0].reg_alts[0].reg_class == "aie2p.mbms"
    assert accumulator_clear.operands[0].unit_count == 4

    float_accumulator_clear = descriptors["amd.xdna.aie2p.accumulator.clear.f32x64"]
    assert float_accumulator_clear.operands[0].reg_alts[0].reg_class == ("aie2p.mbms")
    assert float_accumulator_clear.operands[0].unit_count == 4

    accumulator_store = descriptors[
        "amd.xdna.aie2p.store.accumulator.indexed.immediate"
    ]
    assert [
        operand.reg_alts[0].reg_class for operand in accumulator_store.operands
    ] == [
        "aie2p.mbms",
        "aie2p.ep",
    ]
    assert accumulator_store.effects[0].width_bits == 512

    accumulator_load = descriptors["amd.xdna.aie2p.load.accumulator.indexed.register"]
    assert [operand.reg_alts[0].reg_class for operand in accumulator_load.operands] == [
        "aie2p.mbms",
        "aie2p.ep",
        "aie2p.edj",
    ]
    assert [operand.unit_count for operand in accumulator_load.operands] == [
        1,
        1,
        1,
    ]
    assert accumulator_load.effects[0].width_bits == 512

    accumulator_store = descriptors["amd.xdna.aie2p.store.accumulator.indexed.register"]
    assert [
        operand.reg_alts[0].reg_class for operand in accumulator_store.operands
    ] == ["aie2p.mbms", "aie2p.ep", "aie2p.edj"]
    assert accumulator_store.effects[0].width_bits == 512

    narrow = descriptors["amd.xdna.aie2p.narrow.trunc.signed.i16x32"]
    assert [operand.reg_alts[0].reg_class for operand in narrow.operands[:3]] == [
        "aie2p.vec256",
        "aie2p.edm",
        "aie2p.es",
    ]
    assert narrow.operands[0].unit_count == 2
    narrow_state_classes = {
        operand.field_name: operand.reg_alts[0].reg_class
        for operand in narrow.operands[3:]
    }

    for key, state_field, register_class, encoded_register in (
        (
            "amd.xdna.aie2p.state.rounding.immediate",
            "implicit_use_crrnd",
            "aie2p.mcrrnd",
            123,
        ),
        (
            "amd.xdna.aie2p.state.srs-mode.immediate",
            "implicit_use_crsrsmode",
            "aie2p.mcrsrsmode",
            71,
        ),
        (
            "amd.xdna.aie2p.state.saturation.immediate",
            "implicit_use_crsat",
            "aie2p.mcrsat",
            39,
        ),
    ):
        setter = descriptors[key]
        assert setter.asm_forms[0].results == ()
        assert len(setter.operands) == 1
        state_write = setter.operands[0]
        assert state_write.role is OperandRole.IMPLICIT
        assert state_write.reg_alts[0].reg_class == register_class
        assert set(state_write.flags) == {
            OperandFlag.IMPLICIT,
            OperandFlag.STATE_WRITE,
        }
        assert state_write.encoding_field_id == 0
        assert len(setter.encoding_field_values) == 1
        assert setter.encoding_field_values[0].value == encoded_register
        assert DescriptorFlag.SIDE_EFFECTING in setter.flags
        assert DescriptorFlag.STATE_ASSIGNMENT in setter.flags
        assert DescriptorFlag.DEAD_REMOVABLE not in setter.flags
        assert narrow_state_classes[state_field] == register_class

    for key, register_class, encoded_register in (
        ("state.unpack-size.immediate", "aie2p.mcrunpacksize", 23),
        ("state.ups-mode.immediate", "aie2p.mcrupsmode", 103),
        ("state.pack-size.immediate", "aie2p.mcrpacksize", 59),
    ):
        setter = descriptors[f"amd.xdna.aie2p.{key}"]
        assert setter.asm_forms[0].results == ()
        assert len(setter.operands) == 1
        state_write = setter.operands[0]
        assert state_write.role is OperandRole.IMPLICIT
        assert state_write.reg_alts[0].reg_class == register_class
        assert set(state_write.flags) == {
            OperandFlag.IMPLICIT,
            OperandFlag.STATE_WRITE,
        }
        assert state_write.encoding_field_id == 0
        assert len(setter.encoding_field_values) == 1
        assert setter.encoding_field_values[0].value == encoded_register
        assert DescriptorFlag.STATE_ASSIGNMENT in setter.flags
        assert DescriptorFlag.SIDE_EFFECTING in setter.flags
        assert DescriptorFlag.DEAD_REMOVABLE not in setter.flags
    unsigned_unpack = descriptors["amd.xdna.aie2p.unpack.u4x64.to.u8x64.configured"]
    unsigned_unpack_state = {
        operand.field_name: operand.reg_alts[0].reg_class
        for operand in unsigned_unpack.operands[2:]
    }
    assert unsigned_unpack_state["implicit_use_crunpacksize"] == ("aie2p.mcrunpacksize")


def test_shift_distance_adjustment_defines_the_shift_register() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }

    adjustment = descriptors["amd.xdna.aie2p.add.i32.immediate.shift"]
    assert adjustment.semantic_tag == "integer.add.i32"
    assert [operand.field_name for operand in adjustment.operands] == ["dst", "s0"]
    assert [operand.reg_alts[0].reg_class for operand in adjustment.operands] == [
        "aie2p.es",
        "aie2p.er",
    ]
    assert adjustment.asm_forms[0].mnemonic == "add.shift"
    assert DescriptorFlag.SAFE_TO_SPECULATE in adjustment.flags


def test_native_sticky_updates_are_distinct_from_replacement_writes() -> None:
    sticky_registers = {
        "srSparse_of",
        "srF2FFlags",
        "srF2BFlags",
        "srF2IFlags",
        "srFPFlags",
        "srSRS_of",
        "srUPS_of",
        "srFifo_of",
        "srFifo_uf",
    }
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    seen_registers = set()
    idempotent_descriptors = set()
    for spec in _DESCRIPTOR_SPECS:
        native_updates = (
            set(_MACHINE_FORMS[spec.form_name].implicit_defs) & sticky_registers
        )
        expected_fields = {
            f"implicit_def_{register.lower()}" for register in native_updates
        }
        actual_fields = set()
        for operand in descriptors[spec.key].operands:
            if OperandFlag.COMMUTATIVE_STATE_UPDATE not in operand.flags:
                continue
            actual_fields.add(operand.field_name)
            assert operand.role is OperandRole.IMPLICIT
            assert OperandFlag.STATE_WRITE in operand.flags
            assert OperandFlag.STATE_READ not in operand.flags
            assert operand.write_event is not None
            assert ".operand.sticky_update." in operand.write_event
        assert actual_fields == expected_fields
        seen_registers.update(native_updates)
        descriptor = descriptors[spec.key]
        state_writes = tuple(
            operand
            for operand in descriptor.operands
            if OperandFlag.STATE_WRITE in operand.flags
        )
        written_classes = {operand.reg_alts[0].reg_class for operand in state_writes}
        forbidden_flags = {
            DescriptorFlag.SIDE_EFFECTING,
            DescriptorFlag.TERMINATOR,
            DescriptorFlag.BARRIER,
            DescriptorFlag.PSEUDO,
            DescriptorFlag.UNIQUE_IDENTITY,
            DescriptorFlag.VARIADIC_OPERANDS,
            DescriptorFlag.ALLOCATION_MOVE,
            DescriptorFlag.SAFE_TO_SPECULATE,
            DescriptorFlag.STATE_ASSIGNMENT,
        }
        eligible = (
            DescriptorFlag.DEAD_REMOVABLE in descriptor.flags
            and not forbidden_flags.intersection(descriptor.flags)
            and not descriptor.effects
            and not descriptor.storage_leases
            and any(
                operand.role is OperandRole.RESULT for operand in descriptor.operands
            )
            and bool(state_writes)
            and all(
                operand.role is OperandRole.IMPLICIT
                and OperandFlag.COMMUTATIVE_STATE_UPDATE in operand.flags
                for operand in state_writes
            )
            and not any(
                constraint.kind in (ConstraintKind.TIED, ConstraintKind.DESTRUCTIVE)
                for constraint in descriptor.constraints
            )
            and not any(
                OperandFlag.STATE_READ in operand.flags
                and operand.reg_alts[0].reg_class in written_classes
                for operand in descriptor.operands
            )
        )
        assert (DescriptorFlag.IDEMPOTENT_STATE_UPDATE in descriptor.flags) == eligible
        if eligible:
            idempotent_descriptors.add(descriptor.key)
    assert {"srF2BFlags", "srFPFlags"} <= seen_registers
    assert {
        "amd.xdna.aie2p.convert.f32x16.to.bf16x16.low",
        "amd.xdna.aie2p.multiply.bf16x32.configured",
        "amd.xdna.aie2p.accumulate.bf16x16.configured",
        "amd.xdna.aie2p.sub.f32x16.configured",
    } <= idempotent_descriptors


def test_implicit_registers_and_machine_ties_reach_low() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    for key in (
        "amd.xdna.aie2p.add.i32.immediate",
        "amd.xdna.aie2p.add.i32",
        "amd.xdna.aie2p.sub.i32",
    ):
        carry = next(
            operand
            for operand in descriptors[key].operands
            if operand.field_name == "implicit_def_srcarry"
        )
        assert carry.role is OperandRole.IMPLICIT
        assert set(carry.flags) == {
            OperandFlag.IMPLICIT,
            OperandFlag.STATE_WRITE,
        }
        assert carry.reg_alts[0].reg_class == "aie2p.msrcarry"
        assert carry.reg_alts[0].flags == (RegClassAltFlag.PHYSICAL_ONLY,)
        assert carry.ready_stage == 1

    for ordinary_key, carry_key in (
        ("add.i32", "add.carry_out.i32"),
        ("add.i32.immediate", "add.carry_out.i32.immediate"),
        ("sub.i32", "sub.borrow_out.i32"),
    ):
        ordinary = descriptors[f"amd.xdna.aie2p.{ordinary_key}"]
        explicit = descriptors[f"amd.xdna.aie2p.{carry_key}"]
        assert explicit.encoding_id == ordinary.encoding_id
        assert explicit.schedule_class == ordinary.schedule_class
        assert explicit.flags == ordinary.flags
        assert explicit.operands[0] == ordinary.operands[0]
        carry = explicit.operands[1]
        implicit = next(
            operand
            for operand in ordinary.operands
            if operand.field_name == "implicit_def_srcarry"
        )
        assert carry == replace(
            implicit, field_name="carry_out", role=OperandRole.RESULT
        )

    for key in (
        "amd.xdna.aie2p.add.carry.i32",
        "amd.xdna.aie2p.sub.borrow.i32",
    ):
        carry_operands = {
            operand.field_name: operand for operand in descriptors[key].operands
        }
        carry_definition = carry_operands["carry_out"]
        carry_use = carry_operands["carry_in"]
        assert carry_definition.role is OperandRole.RESULT
        assert carry_use.role is OperandRole.OPERAND
        assert set(carry_definition.flags) == {
            OperandFlag.IMPLICIT,
            OperandFlag.STATE_WRITE,
        }
        assert set(carry_use.flags) == {
            OperandFlag.IMPLICIT,
            OperandFlag.STATE_READ,
        }
        assert carry_definition.reg_alts == carry_use.reg_alts
        assert carry_definition.reg_alts[0].reg_class == "aie2p.msrcarry"
        assert carry_definition.ready_stage == 1
        assert carry_use.read_stage == 1

    carry_move = descriptors["amd.xdna.aie2p.move.carry-to-scalar"]
    assert [operand.field_name for operand in carry_move.operands] == [
        "dst",
        "implicit_input_src",
    ]
    assert [operand.reg_alts[0].reg_class for operand in carry_move.operands] == [
        "aie2p.er",
        "aie2p.msrcarry",
    ]
    assert carry_move.operands[1].flags == (
        OperandFlag.IMPLICIT,
        OperandFlag.STATE_READ,
    )
    assert carry_move.asm_forms[0].mnemonic == "mov.carry"

    link_register = descriptors["amd.xdna.aie2p.return"].operands[0]
    assert link_register.field_name == "implicit_use_lr"
    assert set(link_register.flags) == {
        OperandFlag.IMPLICIT,
        OperandFlag.STATE_READ,
    }
    assert link_register.reg_alts[0].reg_class == "aie2p.mlrm"

    vector_extract = descriptors["amd.xdna.aie2p.extract.i8.immediate"]
    vector_add_sign = next(
        operand
        for operand in vector_extract.operands
        if operand.field_name == "implicit_use_vaddsign0"
    )
    assert vector_add_sign.reg_alts[0].reg_class == "aie2p.state.vaddsign0"
    assert vector_add_sign.reg_alts[0].flags == (RegClassAltFlag.PHYSICAL_ONLY,)
    vector_add_sign_class = next(
        register_class
        for register_class in AIE2P_CORE_DESCRIPTOR_SET.reg_classes
        if register_class.name == "aie2p.state.vaddsign0"
    )
    assert vector_add_sign_class.alloc_unit_bits == 32
    assert vector_add_sign_class.physical_registers == ("vaddSign0",)

    vector_insert = descriptors["amd.xdna.aie2p.insert.i32.register"]
    insert_index = next(
        operand for operand in vector_insert.operands if operand.field_name == "idx"
    )
    assert insert_index.reg_alts[0].reg_class == "aie2p.mr29_insert"
    insert_index_class = next(
        register_class
        for register_class in AIE2P_CORE_DESCRIPTOR_SET.reg_classes
        if register_class.name == "aie2p.mr29_insert"
    )
    assert insert_index_class.physical_registers == ("r29",)

    divs = next(form for form in CORE_MACHINE_TABLE.forms if form.name == "DIVS")
    spec = next(spec for spec in _DESCRIPTOR_SPECS if spec.form_name == "DIVS")
    constraints = descriptor_constraints(
        spec, divs, tuple(operand.name for operand in (*divs.outputs, *divs.inputs))
    )
    assert len(constraints) == 1
    assert constraints[0].kind is ConstraintKind.TIED
    assert constraints[0].lhs_operand_index == 1
    assert constraints[0].rhs_operand_index == 2


def test_no_carry_additions_avoid_sticky_state() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    for key, operand_names, has_immediate in (
        ("add.no-carry.i32", ("dst", "s0", "s1"), False),
        ("add.no-carry.i32.immediate", ("dst", "s0"), True),
    ):
        descriptor = descriptors[f"amd.xdna.aie2p.{key}"]
        assert (
            tuple(operand.field_name for operand in descriptor.operands)
            == operand_names
        )
        assert all(
            OperandFlag.IMPLICIT not in operand.flags for operand in descriptor.operands
        )
        assert descriptor.operands[0].role is OperandRole.RESULT
        assert descriptor.operands[0].reg_alts[0].reg_class == "aie2p.er"
        assert Constraint(ConstraintKind.REMATERIALIZABLE, 0) in (
            descriptor.constraints
        )
        assert DescriptorFlag.SAFE_TO_SPECULATE in descriptor.flags
        assert bool(descriptor.immediates) is has_immediate


def test_state_free_scalar_leaf_family_can_rematerialize() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    specifications = {spec.key: spec for spec in _DESCRIPTOR_SPECS}
    rematerializable = Constraint(ConstraintKind.REMATERIALIZABLE, 0)
    for key in _STATE_FREE_SCALAR_REMATERIALIZABLE_KEYS:
        descriptor = descriptors[key]
        specification = specifications[key]
        form = _MACHINE_FORMS[specification.form_name]
        assert not form.implicit_defs
        assert not form.implicit_uses
        assert not form.ties
        assert not specification.implicit_outputs
        assert not specification.implicit_inputs
        assert not specification.effects
        assert rematerializable in descriptor.constraints
        assert DescriptorFlag.SAFE_TO_SPECULATE in descriptor.flags

    # Native add, subtract, and absolute-value forms overwrite sticky carry;
    # multiply-accumulate and division update tied architectural state.
    for suffix in (
        "add.i32",
        "sub.i32",
        "abs.i32",
        "madd.i32",
        "divide.step.unsigned.i32",
    ):
        descriptor = descriptors[f"amd.xdna.aie2p.{suffix}"]
        assert rematerializable not in descriptor.constraints
        assert DescriptorFlag.SAFE_TO_SPECULATE not in descriptor.flags


def test_packed_scalar_conversion_producers_are_rematerializable() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2P_CORE_DESCRIPTOR_SET.descriptors
    }
    for key in ("extract.i8.immediate", "extend.unsigned.i8"):
        assert Constraint(ConstraintKind.REMATERIALIZABLE, 0) in (
            descriptors[f"amd.xdna.aie2p.{key}"].constraints
        )
