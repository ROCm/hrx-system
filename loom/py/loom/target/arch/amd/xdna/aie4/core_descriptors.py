# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 core instructions shared by Low selection and physical issue.

Each allocated operand supplies both the native field bits and the issue
port. Matrix accumulators and wide vectors are pairs of storage registers.
Implicit matrix and arithmetic state are ordinary Low defs and uses.
"""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

from loom.target import low_descriptors as d
from loom.target.arch.amd.xdna.aie import schedule
from loom.target.arch.amd.xdna.aie.descriptor import (
    RegisterEvent,
    event_separations,
    immediate_descriptor,
    lock_issue_separation,
    pipeline_issue_uses,
    schedule_latency,
    validate_jump_predicates,
)
from loom.target.arch.amd.xdna.aie.machine import (
    MachineOperandKind,
    aggregate_register_units,
    has_property,
    storage_unit_count,
)
from loom.target.arch.amd.xdna.aie4.core_encoding_data import CORE_ENCODING_TABLE
from loom.target.arch.amd.xdna.aie4.core_machine_data import (
    CORE_MACHINE_TABLE,
    CORE_REGISTER_ENCODINGS,
)
from loom.target.arch.amd.xdna.aie4.core_schedule_data import register_schedule

_KEY = "amd.xdna.aie4.core"
_REGISTERS = {r.name: r for r in CORE_MACHINE_TABLE.physical_registers}
_CLASSES = {c.name: c for c in CORE_MACHINE_TABLE.register_classes}
_IMMEDIATES = {
    i.name: (ordinal, i) for ordinal, i in enumerate(CORE_MACHINE_TABLE.immediates, 1)
}
_FORMS = {f.name: f for f in CORE_MACHINE_TABLE.forms}
_ENCODINGS = {i.name: i for i in CORE_ENCODING_TABLE.instructions}


# Prefer alternating ports when assigning independent whole accumulators.
def _candidates(name: str) -> tuple[str, ...]:
    return tuple(
        sorted(_CLASSES[name].candidates, key=lambda n: _REGISTERS[n].hardware_encoding)
    )


# A native pair starts at any even ordinal in its storage class.
def _pairs(whole: str, half: str) -> dict[str, tuple[str, ...]]:
    source, target = _CLASSES[whole], _CLASSES[half]
    views = {
        name: aggregate_register_units(_REGISTERS, source, target, name)
        for name in _candidates(whole)
    }
    halves = [name for parts in views.values() for name in parts]
    if storage_unit_count(source, target) != 2 or sorted(halves) != sorted(
        target.candidates
    ):
        raise ValueError(f"{whole} pairs must partition the {half} register file")
    return views


_PAIRS = {
    "dm": ("cm", _pairs("eDM", "eCM")),
    "y": ("x", _pairs("eY", "mXv")),
    "l": ("r", _pairs("eL", "eR")),
}
_PHYSICAL_PAIRS = {
    name: parts for _, views in _PAIRS.values() for name, parts in views.items()
}
# Extrema write L8 for a 64-lane comparison. Restrict the candidates while
# retaining the same physical register and the same two underlying R units.
_PAIRS["l8"] = ("rmask64", {n: _PHYSICAL_PAIRS[n] for n in _candidates("mL8m")})
_HALVES = {
    bank: tuple(name for parts in views.values() for name in parts)
    for bank, views in _PAIRS.values()
}

AIE4_ADDRESS_INDEX_BITS = _CLASSES["eDJ"].layout.register_size_bits


@dataclass(frozen=True)
class _RegisterBank:
    # Permanent Low class number shared by text and bytecode.
    class_id: int
    # Width of one allocation unit in bits.
    unit_bits: int
    # Physical registers in allocation order.
    candidates: tuple[str, ...]
    # Native memory width when it differs from the allocated value width.
    spill_bits: int | None = None


# Arithmetic and control fields name overlapping subsets of the R and S
# files. Address and loop values can still use the full R bank.
_SCALAR_BANKS = {
    "r": _RegisterBank(0, 32, _candidates("eR")),
    "rv8": _RegisterBank(1, 32, _candidates("mRv8")),
    "rs8": _RegisterBank(2, 32, _candidates("mRS8a")),
    "rcmp": _RegisterBank(3, 32, _candidates("mRS16m")),
    "rmask32": _RegisterBank(4, 32, _candidates("mR16m")),
    "rmask64": _RegisterBank(5, 32, _HALVES["rmask64"]),
    "rsel": _RegisterBank(6, 32, _candidates("mR27_select")),
    "rinsert": _RegisterBank(7, 32, _candidates("mR29_insert")),
    "rdiv": _RegisterBank(8, 32, _candidates("mR31_divs")),
    "racq": _RegisterBank(9, 32, _candidates("mR_acq")),
    "rrel": _RegisterBank(10, 32, _candidates("mR_rel")),
    "s": _RegisterBank(11, 32, _candidates("eS")),
    "s2": _RegisterBank(12, 32, _candidates("mS2")),
    "s3": _RegisterBank(31, 32, _candidates("mS3")),
    "rlast": _RegisterBank(35, 32, _candidates("mR28_tlast")),
}

_CONTROL_REGISTERS = {
    "rnd": _RegisterBank(21, 32, ("crRnd",)),
    "ups": _RegisterBank(22, 32, ("crUPSMode",)),
    "srs": _RegisterBank(23, 32, ("crSRSMode",)),
    "sat": _RegisterBank(24, 32, ("crSat",)),
    "fpconv": _RegisterBank(25, 32, ("crFPConvSat",)),
    "vecsat": _RegisterBank(26, 32, ("crVecSat",)),
    "intmode": _RegisterBank(27, 32, ("crIntMMode",)),
    "unpack": _RegisterBank(28, 32, ("crUnpackSize",)),
    "pack": _RegisterBank(32, 32, ("crPackSize",)),
    "scden": _RegisterBank(33, 32, ("crSCDEn",)),
    "mcden": _RegisterBank(34, 32, ("crMCDEn",)),
}

_BANKS = {
    **_SCALAR_BANKS,
    "p": _RegisterBank(13, 32, _candidates("eP")),
    "x": _RegisterBank(14, 512, _HALVES["x"]),
    "x0": _RegisterBank(15, 512, _candidates("mX0")),
    "cm": _RegisterBank(16, 1024, _HALVES["cm"]),
    "za": _RegisterBank(17, 32768, ("za",)),
    "zb": _RegisterBank(18, 32768, ("zb",)),
    "dj": _RegisterBank(
        19,
        AIE4_ADDRESS_INDEX_BITS,
        _candidates("eDJ"),
        _CLASSES["eDJ"].layout.spill_size_bits,
    ),
    "i": _RegisterBank(20, 32, _candidates("eI")),
    **_CONTROL_REGISTERS,
    "carry": _RegisterBank(29, 32, _candidates("mSRCarry")),
    "lr": _RegisterBank(30, 32, ("lr",)),
}

# A state class names one physical register. R31 is also an ordinary
# scalar candidate. Other state registers occupy disjoint named units.
_STATE_BANKS = {"za", "zb", "rdiv", "carry", *_CONTROL_REGISTERS}

# Restricted operands and fixed state share the explicit unit namespace.
# Giving a singleton its own linear bank would reserve storage a second
# time and consume one scheduler resource for every mode or status bit.
_EXPLICIT_BANKS = {*_SCALAR_BANKS, "x", "x0", "lr", *_STATE_BANKS}


# Indexed by descriptor register class. Physical fields and callable ABI
# boundaries use the same hardware order, including the linear banks.
AIE4_CORE_REGISTER_BANKS = {
    layout.class_id: layout.candidates for layout in _BANKS.values()
}

# Ordinary data and restricted views of the same registers share transfers.
# A singleton like the select input is a fixed physical constraint. Spilling
# it would need that very same location to reload the value.
_SPILL_VIEWS = {
    "r": ("r.32", "r.64"),
    "x": ("x", "y"),
    "cm": ("cm",),
    "p": ("p",),
    "dj": ("dj",),
}
_TRANSFER_BANKS = {
    layout.class_id: carrier
    for bank, layout in _BANKS.items()
    for carrier in _SPILL_VIEWS
    if bank not in _STATE_BANKS
    and len(layout.candidates) > 1
    and layout.unit_bits == _BANKS[carrier].unit_bits
    and set(layout.candidates) <= set(_BANKS[carrier].candidates)
}
AIE4_CORE_SPILL_VIEWS = {
    class_id: _SPILL_VIEWS[carrier] for class_id, carrier in _TRANSFER_BANKS.items()
}


@dataclass(frozen=True)
class Register:
    field: str
    bank: str
    # A native field may address one half of a two-unit Low operand.
    part: int | None = None
    # A gather reads or defines one 256-bit W half of an allocated X.
    subregister: int | None = None

    @property
    def candidates(self) -> tuple[str, ...]:
        if self.bank in _PAIRS:
            return tuple(_PAIRS[self.bank][1])
        return _BANKS[self.bank].candidates


@dataclass(frozen=True)
class Operation:
    name: str
    form: str
    results: tuple[Register, ...]
    sources: tuple[Register, ...] = ()
    # Fields with no independent value, such as the ignored accumulator when
    # the multiply control selects zero. They still consume a physical port.
    mirrors: tuple[tuple[str, str], ...] = ()
    # Storage touched by a memory instruction, independently of register width.
    access_bits: int = 0
    # Synchronization event shared by the encodings of one lock operation.
    lock: str = ""
    # Transfers a complete register value or replicates it across lanes.
    register_transfer: bool = False
    # Ordered transfer on the slave, master, or either cascade port.
    stream: str = ""
    # Reads a changing hardware value at this position in the effect sequence.
    observation: bool = False
    # The immediate is resolved against the linked worker's immutable data.
    read_only_address: bool = False
    # Native work class when register and memory effects alone are ambiguous.
    instruction_class: d.InstructionClass | None = None


def _locks() -> Iterator[Operation]:
    for name, verb in (("acq", "acquire"), ("rel", "release")):
        # Conditional requests encode a unit delta or choose one of two
        # physical registers for the delta. The predicate uses the full bank.
        predicate = Register("s2", "r")
        for suffix, form, operands in (
            ("", "", (Register("s1", "r"),)),
            (".cond", f"COND_{verb}_cond_", (Register("s1", f"r{name}"), predicate)),
            (".cond.one", f"COND_{verb}_cond_imm_", (predicate,)),
        ):
            for mode, extension, selector in (
                ("imm", "", ()),
                ("reg", ".reg", (Register("s0", "r"),)),
            ):
                yield Operation(
                    f"{name}{suffix}{extension}",
                    f"{name.upper()}_{form}mLockId_{mode}",
                    (),
                    selector + operands,
                    lock=name,
                )


def _stream_reads() -> Iterator[Operation]:
    """Plain blocking reads in the LDA, LDB, and ALU issue slots."""
    for form, bank in (
        ("VMOVA_mv_wssa2v", "x"),
        ("VMOVB_mv_wssb2v", "x"),
        ("VMOVX_mv_wssm2v", "x"),
        ("VMOVA_mv_ssa2scl", "y"),
        ("VMOVB_mv_ssb2scl", "y"),
        ("VMOVX_mv_ss2y", "y"),
    ):
        yield Operation(
            f"{form.split('_', 1)[0].lower()}.ss.{bank}",
            form,
            (Register("dst", bank),),
            (Register("bss", "p"),),
            stream="ss",
        )

    # The same 1024-bit records can enter ZA directly. The cursor forms
    # either retain the index or return the post-incremented I register.
    for slot, tag in (("b", ""), ("x", "_b")):
        for suffix, index, result, source in (
            ("", tag, (), ()),
            (".i", f"_idx{tag}_mI_idx_raw_E5", (), (Register("dst", "i"),)),
            (
                ".next",
                f"_idx{tag}_mI_idx_pm_E5",
                (Register("dst_out", "i"),),
                (Register("dst", "i"),),
            ),
        ):
            yield Operation(
                f"vmov{slot}.ss.za{suffix}",
                f"VMOV{slot.upper()}_mv_ss2z_int{index}",
                (*result, Register("za", "za")),
                (*source, Register("bss", "p"), Register("crIntMMode", "intmode")),
                stream="ss",
                instruction_class=d.InstructionClass.REGISTER_STAGE,
            )


_FLOAT_FORMATS = (("bf16", "bf16"), ("f16", "fp16"))
_ROUND_FLOAT = (Register("crRnd", "rnd"), Register("crFPConvSat", "fpconv"))


def _cascade() -> Iterator[Operation]:
    """512-bit transfers, optionally widening or narrowing at the port."""
    receive = Register("crSCDEn", "scden")
    send = Register("crMCDEn", "mcden")
    yield Operation(
        "vmov.scd", "VMOV_alu_mv_alu", (Register("dst", "x"),), (receive,), stream="scd"
    )
    yield Operation(
        "vmov.mcd", "VMOV_st_mv_mcd_x", (), (Register("src", "x"), send), stream="mcd"
    )
    for element, native in _FLOAT_FORMATS:
        yield Operation(
            f"vextf.scd.{element}",
            f"VCONV_fp32_{native}_mv_scd_bf_y_slotX",
            (Register("dst", "y"),),
            (receive,),
            stream="scd",
        )
        yield Operation(
            f"vfptrunc.mcd.{element}",
            f"VCONV_{native}_fp32_mv_mcd_{native}_y",
            (),
            (Register("src", "y"), send, *_ROUND_FLOAT),
            stream="mcd",
        )
    for bit, sign in enumerate(("unsigned", "signed")):
        yield Operation(
            f"vsrs.mcd.2x.{sign}",
            f"VMOV_SRS_2x_mv_mcd_srs_y_srsSign{bit}",
            (),
            (
                Register("src", "y"),
                Register("base", "s"),
                send,
                Register("crRnd", "rnd"),
                Register("crSRSMode", "srs"),
                Register("crSat", "sat"),
            ),
            stream="mcd",
        )


def _stream_writes() -> Iterator[Operation]:
    """Plain and floating-point stream writes with static or per-record TLAST."""
    for name, prefix, body, source, state in (
        ("mov.ms", "MOV", "", Register("src", "r"), ()),
        ("vmov.ms", "VMOV", "_mv_vec2ms", Register("src", "x"), ()),
        *(
            (
                f"vmov.ms.{half}",
                "VMOV",
                "_mv_vec256b2ms",
                Register("src", "x", subregister=i),
                (),
            )
            for i, half in enumerate(("low", "high"))
        ),
        *(
            (
                f"vfptrunc.ms.{element}.{bank}",
                f"VMOV_CONV_{native}_fp32",
                f"_mv_vec2ms_{native}_{bank}",
                Register("src", bank),
                _ROUND_FLOAT,
            )
            for element, native in _FLOAT_FORMATS
            for bank in ("x", "y")
        ),
    ):
        normal = prefix + ("" if state else "_st") + body
        for suffix, form, predicate in (
            ("", f"{normal}_mMStream_tlast_imm", ()),
            (".last", f"{prefix}_tlast{body}", ()),
            (
                ".last.reg",
                f"{normal}_mMStream_tlast_reg",
                (Register("tlast", "rlast"),),
            ),
        ):
            yield Operation(
                name + suffix, form, (), (source, *predicate, *state), stream="ms"
            )


# eL names an even/odd pair in the same R file used by narrower lanes.
_SCALAR_TRANSFERS = (
    (8, "r", "LDA_u8", "ST_s8"),
    (16, "r", "LDA_u16", "ST_s16"),
    (32, "r", "LDA_dms_lda_scalar_ld", "ST_dms_sts_scalar_st"),
    (64, "l", "LDA_dml_lda_scalar_L_ld", "ST_dml_sts_scalar_st"),
)


_VECTOR_TRANSFERS = (
    (128, "VLDB_128", "VST_128_st"),
    (256, "VLDB_dmw_ldb", "VST_dmw_sts_w_st"),
    (512, "VLDB_dmx_ldb_x", "VST_dmx_sts_x_st"),
    (1024, "VLDB_dmy_ldb_y", "VST_dmy_sts_y_st"),
)


AIE4_X_BYTES = _BANKS["x"].unit_bits // 8
AIE4_VECTOR_TRANSFER_BYTES = tuple(bits // 8 for bits, _, _ in _VECTOR_TRANSFERS)


def vector_transfer_view(bits: int, *, pair: bool) -> str:
    """Names an exact transfer into or out of the low end of an X or Y."""
    bank, capacity = ("y", 1024) if pair else ("x", 512)
    return bank if bits == capacity else f"{bank}.{bits}"


# The widening load and register routes share the same arithmetic ports.
_UPS_PORTS = (
    (2, "w", "b", "x"),
    (2, "x", "c", "y"),
    (2, "y", "d", "dm"),
    (4, "w", "c", "y"),
    (4, "x", "d", "dm"),
)


def _widening_loads(
    suffix: str,
    form: str,
    address: tuple[Register, ...],
    updated: tuple[Register, ...] = (),
) -> Iterator[Operation]:
    for factor, port, up, bank in _UPS_PORTS:
        bits = {"w": 256, "x": 512, "y": 1024}[port]
        result = (Register("dst", bank), *updated)
        mode = form + ("_mDM_imm" if bank == "dm" else "")
        for bit, sign in enumerate(("unsigned", "signed")):
            yield Operation(
                f"load.ups.{factor}x.{sign}.{bank}{suffix}",
                f"VLDA_UPS_{factor}x_dm{port}_lda_ups_{port}2{up}_{mode}_upsSign{bit}",
                result,
                (
                    *address,
                    Register("base", "s"),
                    Register("crUPSMode", "ups"),
                    Register("crSat", "sat"),
                ),
                access_bits=bits,
            )
        if factor == 2 and bank != "x":
            for element, native in (("bf16", "bf16"), ("f16", "fp16")):
                yield Operation(
                    f"load.extf.{element}.{bank}{suffix}",
                    f"VLDA_CONV_fp32_{native}_dm{port}_lda_ups_f16_{mode}",
                    result,
                    address,
                    access_bits=bits,
                )


# Expansion ratio, bits read, result bank, and native addressing family.
AIE4_UNPACK_PORTS = (
    (2, 256, "x", "dmw_ldb_unpack"),
    (2, 512, "y", "dmx_ldb_unpack"),
    (4, 256, "y", "dmw_ldb_unpack_4x"),
    (8, 128, "y", "dmv_ldb_unpack_8x"),
)


def _unpack_loads(
    suffix: str,
    addressing: str,
    address: tuple[Register, ...],
    updated: tuple[Register, ...] = (),
) -> Iterator[Operation]:
    for ratio, bits, bank, form in AIE4_UNPACK_PORTS:
        controls = (Register("crUnpackSize", "unpack"),) if ratio < 8 else ()
        for mode, sign in enumerate(("unsigned", "signed")):
            yield Operation(
                f"load.unpack.{ratio}x.{sign}.{bank}{suffix}",
                f"VLDB_UNPACK_{ratio}x_{form}_{addressing}_unpackSign{mode}",
                (Register("dst", bank), *updated),
                (*address, *controls),
                access_bits=bits,
            )


def _transfers(*, register_offset: bool) -> tuple[Operation, ...]:
    suffix = ".dj" if register_offset else ""
    form = "idx" if register_offset else "idx_imm"
    address = (Register("ptr", "p"),)
    if register_offset:
        address += (Register("dj", "dj"),)
    vectors = []
    for bits, load, store in _VECTOR_TRANSFERS:
        for pair in (False, True) if bits <= 512 else (True,):
            view = vector_transfer_view(bits, pair=pair) + suffix
            bank = "x" if bits <= 512 else "y"
            part = 0 if pair and bank == "x" else None
            vectors.append(
                Operation(
                    f"load.{view}",
                    f"{load}_{form}",
                    (Register("dst", bank, part),),
                    address,
                    access_bits=bits,
                )
            )
            vectors.append(
                Operation(
                    f"store.{view}",
                    f"{store}_{form}",
                    (),
                    (Register("src", bank, part), *address),
                    access_bits=bits,
                )
            )
        if bits == 512:
            vectors.append(
                Operation(
                    f"load.y.high{suffix}",
                    f"{load}_{form}",
                    (Register("dst", "x", 1),),
                    address,
                    access_bits=bits,
                )
            )
    return (
        *(
            Operation(
                f"load.r.{bits}{suffix}",
                f"{load}_{form}",
                (Register("dst", bank),),
                address,
                access_bits=bits,
            )
            for bits, bank, load, _ in _SCALAR_TRANSFERS
        ),
        *(
            Operation(
                f"store.r.{bits}{suffix}",
                f"{store}_{form}",
                (),
                (Register("src", bank), *address),
                access_bits=bits,
            )
            for bits, bank, _, store in _SCALAR_TRANSFERS
        ),
        *vectors,
        *_widening_loads(suffix, form, address),
        *_unpack_loads(suffix, form, address),
        Operation(
            f"load.cm{suffix}",
            f"VLDA_dmy_lda_cm_ld_{form}_mCM_imm",
            (Register("dst", "cm"),),
            address,
            access_bits=1024,
        ),
        *(
            Operation(
                f"store.dm.{half}{suffix}",
                f"VST_dmy_sts_cm_st_{form}_mCM_imm",
                (),
                (Register("src", "cm", part), *address),
                access_bits=1024,
            )
            for part, half in enumerate(("low", "high"))
        ),
    )


def _cursor_transfers() -> Iterator[Operation]:
    pointer = Register("ptr", "p")
    advanced = Register("ptr_out", "p")
    yield from _widening_loads(".post", "pstm_nrm_imm", (pointer,), (advanced,))
    # The scalar and vector A-port forms advance the same pointer class.
    for bits, form in (
        (128, "VLDA_128_dmv_lda_w"),
        (256, "VLDA_dmw_lda_w_ld"),
        (512, "VLDA_dmx_lda_x_ld"),
        (1024, "VLDA_dmy_lda_y_ld"),
    ):
        yield Operation(
            f"load.a.{vector_transfer_view(bits, pair=bits > 512)}.post",
            f"{form}_pstm_nrm_imm",
            (Register("dst", "y" if bits > 512 else "x"), advanced),
            (pointer,),
            access_bits=bits,
        )
    yield from _unpack_loads(".post", "pstm_nrm_imm", (pointer,), (advanced,))
    for bits, bank, load, store in _SCALAR_TRANSFERS:
        yield Operation(
            f"load.r.{bits}.post",
            f"{load}_pstm_nrm_imm",
            (Register("dst", bank), advanced),
            (pointer,),
            access_bits=bits,
        )
        yield Operation(
            f"store.r.{bits}.post",
            f"{store}_pstm_nrm_imm",
            (advanced,),
            (Register("src", bank), pointer),
            access_bits=bits,
        )


_MMAC = {
    "i": "MMAC_i_mmac_i_X_Z_mDM_imm",
    "f": "MMAC_f_mmac_bf_X_Z_mDM_imm",
}
_PRODUCT = (Register("acc_dst", "dm"),)
_FACTORS = (Register("src1", "x"), Register("c", "rv8"), Register("zb", "zb"))
_R_SOURCES = (Register("s0", "r"), Register("s1", "r"))
_CARRY_OUT = Register("carry_out", "carry")
_CARRY_IN = Register("carry_in", "carry")
_R_RESULT = (Register("d0", "r"),)


def _vector_logic() -> Iterator[Operation]:
    # The accumulator ALU selects its integer lane width via the control
    # operand and takes the saturation mode from crVecSat.
    for name in ("vadd", "vsub"):
        yield Operation(
            f"{name}.int.y",
            f"{name.upper()}_{name}_int_Y_Y",
            (Register("dst", "y"),),
            (
                Register("src0", "y"),
                Register("src1", "y"),
                Register("c", "rv8"),
                Register("crVecSat", "vecsat"),
            ),
        )
    fixed_masks = {"mR16m": "rmask32", "mL8m": "l8", "mX0": "x0"}
    for bank, suffix, destination in (("x", "", "d"), ("y", "_y", "i")):
        payload = (Register("s1", bank), Register("s2", bank))
        result = (Register(destination, bank),)
        for name in ("vband", "vbor", "vbxor"):
            yield Operation(
                f"{name}.{bank}", f"{name.upper()}_vec_log{suffix}", result, payload
            )
        for width in (8, 16, 32):
            for name in ("vadd", "vsub"):
                yield Operation(
                    f"{name}.{width}.{bank}",
                    f"{name.upper()}_{width}_vec_add{suffix}",
                    result,
                    payload,
                )
            lanes = (512 if bank == "x" else 1024) // width
            storage = {16: "rcmp", 32: "rcmp", 64: "l", 128: "x"}[lanes]
            mask = (Register("cmp", storage),)
            yield Operation(
                f"veqz.{width}.{bank}",
                f"VEQZ_{width}_vec_eqz{suffix}",
                mask,
                payload[1:],
            )
            yield Operation(
                f"vsel.{width}.{bank}",
                f"VSEL_{width}_vec_add_select{suffix}",
                result,
                (*payload, Register("sel", "x0" if lanes == 128 else storage)),
            )
            for order, mode in (("u", 0), ("s", 1)):
                for name, predicate in (("max", "LT"), ("min", "GE")):
                    form = (
                        f"V{name.upper()}_{predicate}_{width}"
                        f"_vec_sub_min_max{suffix}_vaddSign{mode}"
                    )
                    comparison = _FORMS[form].outputs[1]
                    destination_mask = Register(
                        comparison.name, fixed_masks[comparison.type_name]
                    )
                    yield Operation(
                        f"v{name}.{order}{width}.{bank}",
                        form,
                        (*result, destination_mask),
                        payload,
                    )
                for relation in ("lt", "ge"):
                    yield Operation(
                        f"v{relation}.{order}{width}.{bank}",
                        f"V{relation.upper()}_{width}_vec_compare{suffix}_vaddSign{mode}",
                        mask,
                        payload,
                    )


def _integer_shifts() -> Iterator[Operation]:
    # UPS and SRS have matching ports. Low owns the enclosing X for W
    # subregisters. DM uses the directly addressed accumulator pair.
    for factor, port, up, accumulator in _UPS_PORTS:
        vector = "x" if port == "w" else port
        suffix = "" if accumulator == "y" else f".{accumulator}"
        direct = "_mDM_imm" if accumulator == "dm" else ""
        up += direct
        down = accumulator + direct
        for bit, sign in enumerate(("unsigned", "signed")):
            yield Operation(
                f"vups.{factor}x.{sign}{suffix}",
                f"VUPS_{factor}x_mv_ups_{port}2{up}_upsSign{bit}",
                (Register("dst", accumulator),),
                (
                    Register("src", vector),
                    Register("base", "s"),
                    Register("crUPSMode", "ups"),
                    Register("crSat", "sat"),
                ),
            )
        yield Operation(
            f"vsrs.{factor}x{suffix}",
            f"VSRS_{factor}x_mv_{port}_srs_{down}_srsSign1",
            (Register("dst", vector),),
            (
                Register("src", accumulator),
                Register("base", "s"),
                Register("crRnd", "rnd"),
                Register("crSRSMode", "srs"),
                Register("crSat", "sat"),
            ),
        )


# Source element, source width, integer width, and native conversion form.
# The byte forms consume a Y. All others have both X and Y input ports.
AIE4_FLOAT_TO_INTEGER = (
    ("f32", 32, 32, "VCONV_i32_fp32_mv_fp32_to_int32"),
    ("f32", 32, 16, "VCONV_i16_fp32_mv_fp32_to_int16"),
    ("f32", 32, 8, "VCONV_i8_fp32"),
    ("f16", 16, 16, "VCONV_i16_fp16_mv_fp16_to_int16"),
    ("f16", 16, 8, "VCONV_i8_fp16"),
    ("bf16", 16, 16, "VCONV_i16_bf16_mv_bf16_to_int16"),
    ("bf16", 16, 8, "VCONV_i8_bf16"),
)


_OPERATIONS = (
    Operation("mov.r.long", "MOVXM_lng_cg", (Register("dst", "r"),)),
    Operation("mov.rs8.long", "MOVXM_lng_cg", (Register("dst", "rs8"),)),
    Operation(
        "mov.dj.r",
        "MOV_alu_mv_mv_mv_scl",
        (Register("dst", "dj"),),
        (Register("src", "r"),),
        register_transfer=True,
    ),
    Operation(
        "mov.r.p",
        "MOV_alu_mv_mv_mv_scl",
        (Register("dst", "r"),),
        (Register("src", "p"),),
        register_transfer=True,
    ),
    *(
        Operation(
            f"add.{bank}", "ADDM_NC_mv_add_rr", (Register("dst", bank),), _R_SOURCES
        )
        for bank in ("r", "dj", "p")
    ),
    Operation(
        "mov.dividend",
        "MOV_alu_mv_mv_mv_scl",
        (Register("dst", "rdiv"),),
        (Register("src", "r"),),
    ),
    Operation(
        "mov.quotient",
        "MOV_alu_mv_mv_mv_scl",
        (Register("dst", "r"),),
        (Register("src", "rdiv"),),
    ),
    Operation(
        "divs",
        "DIVS",
        (*_R_RESULT, Register("r31_out", "rdiv")),
        (Register("r31", "rdiv"), *_R_SOURCES),
    ),
    Operation(
        "mov.carry",
        "MOV_alu_mv_mv_mv_r_sc",
        (Register("dst", "r"),),
        (Register("src", "carry"),),
    ),
    *(
        Operation(
            name,
            form,
            (*_R_RESULT, _CARRY_OUT),
            (*_R_SOURCES, _CARRY_IN)
            if "srCarry" in _FORMS[form].implicit_uses
            else _R_SOURCES,
        )
        for name, form in (
            ("add.carry", "ADD_alu_r_rr"),
            ("adc", "ADC"),
            ("sub.borrow", "SUB"),
            ("sbc", "SBC"),
        )
    ),
    Operation("sel.nez", "SEL_NEZ", _R_RESULT, (*_R_SOURCES, Register("r27", "rsel"))),
    *(
        Operation(
            f"{name.lower()}.f",
            f"{name}_f",
            (Register("dst", "rs8"),),
            tuple(Register(field, "rs8") for field in sources),
        )
        for name, sources in (
            ("ADD", ("src0", "src1")),
            ("SUB", ("src0", "src1")),
            ("MUL", ("srcx", "srcy")),
            ("MAC", ("srca", "srcx", "srcy")),
        )
    ),
    *(
        Operation(
            f"{name}.f",
            f"{name.upper()}_nlf_{name}",
            (Register("d0", "r"),),
            (Register("s0", "r"),),
        )
        for name in ("inv", "invsqrt", "sqrt")
    ),
    Operation("mac.r", "MAC", _R_RESULT, (Register("a0", "r"), *_R_SOURCES)),
    *(
        Operation(f"{form.lower()}.r", form, _R_RESULT, _R_SOURCES)
        for form in (
            "SUB",
            "MUL",
            "LSHL",
            "ASHL",
            "AND",
            "OR",
            "XOR",
            "MIN",
            "MAX",
            "MINU",
            "MAXU",
        )
    ),
    *(
        Operation(f"{form.lower()}.r", form, _R_RESULT, _R_SOURCES[:1])
        for form in ("CLZ", "POPCOUNT")
    ),
    *(
        Operation(f"cmp.{name}", form, _R_RESULT, _R_SOURCES[:count])
        for name, form, count in (
            ("eqz", "EQZ", 1),
            ("nez", "NEZ", 1),
            ("eq", "EQ", 2),
            ("ne", "NE", 2),
            ("slt", "LT", 2),
            ("sge", "GE", 2),
            ("ult", "LTU", 2),
            ("uge", "GEU", 2),
        )
    ),
    *(
        Operation(f"extend.{element}", f"EXTEND_{element}", _R_RESULT, _R_SOURCES[:1])
        for element in ("s8", "u8", "s16", "u16")
    ),
    Operation("mov.r", "MOVA", (Register("dst", "r"),)),
    *(
        Operation(
            f"add.{bank}.imm",
            "ADDM_NC_mv_add_ri",
            (Register("dst", bank),),
            (Register("s0", "r"),),
        )
        for bank in ("r", "s")
    ),
    Operation("jump.link", "JL_lng_jump_link_imm", (Register("lr", "lr"),)),
    *(
        op
        for name, bank in (("link", "lr"), ("p", "p"), ("dj", "dj"))
        for op in (
            Operation(
                f"load.{name}",
                "LDA_dms_lda_scalar_ld_idx_imm",
                (Register("dst", bank),),
                (Register("ptr", "p"),),
                access_bits=32,
            ),
            Operation(
                f"store.{name}",
                "ST_dms_sts_scalar_st_idx_imm",
                (),
                (Register("src", bank), Register("ptr", "p")),
                access_bits=32,
            ),
        )
    ),
    Operation("jump", "J_lng_jump_imm", ()),
    Operation("jz", "JZ_lng_jumpc_imm", (), (Register("s0", "r"),)),
    Operation("jnz", "JNZ_lng_jumpc_imm", (), (Register("s0", "r"),)),
    *(
        Operation(
            f"copy.{bank}",
            form,
            (Register("dst", bank),),
            (Register("src", bank),),
            register_transfer=True,
        )
        for bank, form in (
            ("r", "MOV_alu_mv_mv_mv_scl"),
            ("dj", "MOV_alu_mv_mv_mv_scl"),
            ("p", "MOV_alu_mv_mv_mv_scl"),
            ("x", "VMOV_alu_mv_mv_mv_512_mv_512_x_x"),
            ("cm", "VMOV_alu_mv_mv_mv_1024_mv_1024_cm_cm_imm_mCM_imm"),
        )
    ),
    Operation("mov.p", "MOVXM_lng_cg", (Register("dst", "p"),)),
    Operation(
        "mov.local-address",
        "MOVXM_lng_cg",
        (Register("dst", "p"),),
        read_only_address=True,
    ),
    Operation("mov.rv8", "MOVA", (Register("dst", "rv8"),)),
    Operation("mov.dj", "MOVXM_lng_cg", (Register("dst", "dj"),)),
    *_transfers(register_offset=False),
    *_transfers(register_offset=True),
    *_cursor_transfers(),
    *(
        Operation(
            f"vpush.hi.{bits}",
            f"VPUSH_hi_{bits}",
            (Register("d", "x"),),
            (Register("s2", bank), Register("s1", "x")),
        )
        for bits, bank, _, _ in _SCALAR_TRANSFERS
    ),
    Operation(
        "vmov.y.low",
        "VMOV_alu_mv_mv_mv_512_mv_512_x_x",
        (Register("dst", "x", 0),),
        (Register("src", "x"),),
    ),
    *(
        Operation(
            f"vshift.{target}",
            "VSHIFT",
            (Register("d", "x", part),),
            (Register("s1", "x"), Register("s2", "x"), Register("shift", "r")),
        )
        for target, part in (("x", None), ("y.low", 0))
    ),
    *(
        Operation(
            f"vshuffle.{target}",
            "VSHUFFLE_vec_shuffle_x",
            (Register("dst", "x", part),),
            (Register("s1", "x"), Register("s2", "x"), Register("mod", "rv8")),
        )
        for target, part in (("x", None), ("y.low", 0), ("y.high", 1))
    ),
    *(
        Operation(
            f"vbroadcast.{width}.{bank}",
            f"VBCST_{width}_vec_broadcast_{bank}",
            (Register("dst", bank),),
            (Register("src", scalar_bank),),
            register_transfer=True,
        )
        for width, scalar_bank, _, _ in _SCALAR_TRANSFERS
        for bank in ("x", "y")
    ),
    *(
        Operation(
            f"vinsert.{width}{suffix}",
            f"VINSERT_{width}_{form}",
            (Register("dst", "x"),),
            (Register("s1", "x"), *index, Register("src", scalar_bank)),
        )
        for width, scalar_bank, _, _ in _SCALAR_TRANSFERS
        for suffix, form, index in (
            (".zero", "mIdxImm0", ()),
            (".r", "mR29_insert", (Register("r29", "rinsert"),)),
        )
    ),
    *(
        Operation(
            f"vextbcst.{width}{suffix}",
            f"VEXTBCST_{width}_vec_extract_broadcast_imm",
            (Register("dst", "x", part),),
            (Register("s1", "x", part),),
            register_transfer=True,
        )
        for width in (8, 16, 32, 64, 128)
        for suffix, part in (("", None), (".y.low", 0))
        if part is None or width == 32
    ),
    *(
        Operation(
            f"vextract.{width}{suffix}",
            f"VEXTRACT_{width}_vec_extract_{kind}_vaddSign0",
            (Register("dst", scalar_bank),),
            (Register("s1", "x"), *index),
        )
        for width, scalar_bank, _, _ in _SCALAR_TRANSFERS
        for suffix, kind, index in (
            ("", "imm", ()),
            (".r", "r", (Register("idx", "r"),)),
        )
    ),
    *(
        Operation(f"mov.{bank}", "MOVX_mvx_cr_imm", (Register("dst", bank),))
        for bank in _CONTROL_REGISTERS
    ),
    Operation("mov.s", "MOV_alu_mv_mv_mv_cg_or", (Register("dst", "s"),)),
    Operation("mov.s2", "MOV_alu_mv_mv_mv_cg_or", (Register("dst", "s2"),)),
    Operation("mov.s3", "MOV_alu_mv_mv_mv_cg_or", (Register("dst", "s3"),)),
    Operation(
        "mov.s2.r",
        "MOV_alu_mv_mv_mv_scl",
        (Register("dst", "s2"),),
        (Register("src", "r"),),
        register_transfer=True,
    ),
    Operation(
        "fx2flt",
        "MOV_alu_mv_alu_fx2flt",
        _R_RESULT,
        (Register("s0", "r"), Register("s2", "s2")),
    ),
    *_integer_shifts(),
    *(
        Operation(
            f"vpack.{dst}.{sign}",
            f"VPACK_mv_pack_{dst}_packSign{bit}",
            (Register("dst", "x"),),
            (
                Register("src", src),
                Register("crPackSize", "pack"),
                Register("crSat", "sat"),
            ),
        )
        for src, dst in (("x", "w"), ("y", "x"))
        for bit, sign in enumerate(("unsigned", "signed"))
    ),
    *(
        Operation(
            f"vunpack.2x.{sign}{suffix}",
            f"VUNPACK_2x_ldb_or1_mv_unpack_{src}_unpackSign{bit}",
            (Register("dst", dst),),
            (Register("src", "x"), Register("crUnpackSize", "unpack")),
        )
        for src, dst, suffix in (("x", "y", ""), ("w", "x", ".x"))
        for bit, sign in enumerate(("unsigned", "signed"))
    ),
    *(
        Operation(
            f"vunpack.{ratio}x.{sign}",
            f"VUNPACK_{ratio}x_mv_unpack_{ratio}x_unpackSign{bit}",
            (Register("dst", "y"),),
            (Register("src", "x"), *controls),
        )
        for ratio, controls in ((4, (Register("crUnpackSize", "unpack"),)), (8, ()))
        for bit, sign in enumerate(("unsigned", "signed"))
    ),
    Operation(
        "vadd.i32.r",
        "VADD_vadd_int_Y_R",
        (Register("dst", "y"),),
        (Register("src0", "y"), Register("src1", "rs8"), Register("c", "rv8")),
    ),
    Operation(
        "vsub.f32.r",
        "VSUB_f_vsub_f32_Y_R",
        (Register("dst", "y"),),
        (Register("src0", "y"), Register("src1", "rs8"), Register("c", "rv8")),
    ),
    *(
        Operation(
            f"vfptoi.{element}.i{width}.{sign}.{bank}",
            f"{form}{suffix}_srsSign{bit}",
            (Register("dst", bank if width == source_width else "x"),),
            (
                Register("src", bank),
                Register("s3", "s3"),
                Register("crRnd", "rnd"),
                Register("crSat", "sat"),
            ),
        )
        for element, source_width, width, form in AIE4_FLOAT_TO_INTEGER
        for bank, suffix in (("x", "_X"), ("y", ""))
        if width != 8 or bank == "y"
        for bit, sign in enumerate(("unsigned", "signed"))
    ),
    *(
        operation
        for element, native in _FLOAT_FORMATS
        for operation in (
            Operation(
                f"vextf.{element}",
                f"VCONV_fp32_{native}_mv_x_ups_f16",
                (Register("dst", "y"),),
                (Register("src", "x"),),
            ),
            Operation(
                f"vextf.{element}.dm",
                f"VCONV_fp32_{native}_mv_y_ups_f16_mDM_imm",
                (Register("dst", "dm"),),
                (Register("src", "y"),),
            ),
            Operation(
                f"vfptrunc.{element}.dm",
                f"VCONV_{native}_fp32_mv_y_srs_{native}_mDM_imm",
                (Register("dst", "y"),),
                (
                    Register("src", "dm"),
                    Register("crRnd", "rnd"),
                    Register("crFPConvSat", "fpconv"),
                ),
            ),
            *(
                Operation(
                    f"vfptrunc.{element}{suffix}",
                    f"VCONV_{native}_fp32_mv_x_srs_{native}_y",
                    (Register("dst", "x", part),),
                    (
                        Register("src", "y"),
                        Register("crRnd", "rnd"),
                        Register("crFPConvSat", "fpconv"),
                    ),
                )
                for suffix, part in (("", None), (".y0", 0), (".y1", 1))
            ),
        )
    ),
    *(
        Operation(
            f"vfptrunc.fp8.{element}",
            form,
            (Register("dst", "x"),),
            (
                Register("src", "y"),
                *((Register("i", "s"),) if element != "f16" else ()),
                Register("crRnd", "rnd"),
                Register("crFPConvSat", "fpconv"),
            ),
        )
        for element, form in (
            ("bf16", "VCONV_fp8_bf16"),
            ("f16", "VCONV_fp8_fp16"),
            ("f32", "VCONV_fp8_fp32_mv_w_srs_fp8_y"),
        )
    ),
    *(
        Operation(
            f"{name}.i",
            f"{name.upper()}_{name}_X_X_Y",
            (Register("dst", "y"),),
            (
                *seed,
                Register("srcx", "x"),
                Register("srcy", "x"),
                Register("c", "rv8"),
                Register("crVecSat", "vecsat"),
            ),
        )
        for name, seed in (("vmul", ()), ("vmac", (Register("srca", "y"),)))
    ),
    *(
        Operation(
            f"{name}.f",
            f"{name.upper()}_f_{name}_f16_X_X_Y",
            (Register("dst", "y"),),
            (*seed, Register("srcx", "x"), Register("srcy", "x"), Register("c", "rv8")),
        )
        for name, seed in (("vmul", ()), ("vmac", (Register("srca", "y"),)))
    ),
    Operation(
        "vmul.f16.r",
        "VMUL_f_vmul_f16_X_R_Y",
        (Register("dst", "y"),),
        (Register("srcx", "x"), Register("srcy", "rs8"), Register("c", "rv8")),
    ),
    Operation(
        "broadcast.za",
        "VMOV_8x8_mv_exp_x2iz",
        (Register("za", "za"),),
        (Register("src", "x"),),
    ),
    Operation(
        "activate.zb",
        "VMOV_alu_mv_mv_swapm_mv_z",
        (Register("zb", "zb"),),
        (Register("za", "za"),),
    ),
    Operation(
        "activate.zb.i4",
        "VMOV_alu_mv_mv_swapm_mv_i4_z",
        (Register("zb", "zb"),),
        (Register("za", "za"),),
    ),
    Operation("mov.i", "MOV_alu_mv_mv_mv_idx_cg", (Register("dst", "i"),)),
    Operation(
        "stage.za",
        "VMOV_alu_mv_mv_mv_y_to_zz_idx_mI_idx_pm_E2",
        (Register("dst_out", "i"), Register("za", "za")),
        (Register("dst", "i"), Register("src", "y"), Register("crIntMMode", "intmode")),
        instruction_class=d.InstructionClass.REGISTER_STAGE,
    ),
    Operation(
        "load.za",
        "VLDB_dmy_ldb_zz_idx_int_pstm_nrm_imm_mI_idx_pm_E5",
        (Register("dst_out", "i"), Register("ptr_out", "p"), Register("za", "za")),
        (Register("dst", "i"), Register("ptr", "p"), Register("crIntMMode", "intmode")),
        access_bits=1024,
    ),
    *(
        Operation(
            f"v{name.lower()}.f32",
            f"V{name}_f_v{name.lower()}_f32_{lanes}",
            (Register("dst", "y"),),
            (*tuple(Register(field, "y") for field in sources), Register("c", "rv8")),
        )
        for name, sources, lanes in (
            ("ADD", ("src0", "src1"), "Y_Y"),
            ("SUB", ("src0", "src1"), "Y_Y"),
            ("MUL", ("srcx", "srcy"), "Y_Y_Y"),
            ("MAC", ("srca", "srcx", "srcy"), "Y_Y_Y"),
        )
    ),
    *(
        Operation(
            f"v{name}.f32{suffix}",
            f"V{name.upper()}_f_v{name}_f32_{form}",
            (Register("dst", "y"),),
            (
                *seed,
                Register("srcx", left),
                Register("srcy", right),
                Register("c", "rv8"),
            ),
        )
        for name, seed in (("mul", ()), ("mac", (Register("srca", "y"),)))
        for suffix, form, left, right in (
            (".r", "Y_R_Y", "y", "rs8"),
            (".cm", "C_Y_Y_mCM_imm", "cm", "y"),
            (".cm.r", "C_R_Y_mCM_imm", "cm", "rs8"),
        )
    ),
    *(
        Operation(
            f"vmac.f32{suffix}.seed.r",
            f"VMAC_f_vmac_f32_{form}",
            (Register("dst", "y"),),
            (
                Register("srca", "rs8"),
                Register("srcx", bank),
                Register("srcy", "y"),
                Register("c", "rv8"),
            ),
        )
        for suffix, form, bank in (
            ("", "Y_Y_R", "y"),
            (".cm", "C_Y_R_mCM_imm", "cm"),
        )
    ),
    *(
        Operation(name, form, (Register("dst", bank),), (Register("src", "y"),))
        for name, form, bank in (
            ("vexp2.f32", "VEXP2_fp32", "y"),
            ("vexp2.bf16", "VEXP2_bf16", "x"),
            ("vtanh.bf16", "VTANH", "x"),
        )
    ),
    *(
        Operation(
            f"vaddr.{element}{suffix}",
            f"VADDR{kind}_add_red_{stem}{lane}",
            (Register("dst", "r"),),
            (Register("src", "y"), *seed),
        )
        for element, kind, lane in (("f32", "_f", "fp32"), ("i32", "", "int"))
        for suffix, stem, seed in (
            ("", "", ()),
            (".r", "scalar_", (Register("scalar", "r"),)),
        )
    ),
    *(
        Operation(
            f"v{relation}r.i32{suffix}",
            f"V{relation.upper()}R_max_reduce{stem}",
            (Register("dst", "r"),),
            (Register("src", "y"), *seed),
        )
        for relation in ("min", "max")
        for suffix, stem, seed in (
            ("", "", ()),
            (".r", "_scalar", (Register("scalar", "r"),)),
        )
    ),
    *(
        op
        for kind, form in _MMAC.items()
        for op in (
            Operation(
                f"mmul.{kind}",
                form,
                _PRODUCT,
                _FACTORS,
                (("acc_src", "acc_dst"),),
                instruction_class=d.InstructionClass.MATRIX,
            ),
            Operation(
                f"mmac.{kind}",
                form,
                _PRODUCT,
                (Register("acc_src", "dm"), *_FACTORS),
                instruction_class=d.InstructionClass.MATRIX,
            ),
        )
    ),
    *(
        Operation(
            f"vmov.dm.{half}",
            "VMOV_alu_mv_mv_mv_1024_mv_1024_y_cm_imm_mCM_imm",
            (Register("dst", "y"),),
            (Register("src", "cm", part),),
        )
        for part, half in enumerate(("low", "high"))
    ),
    *(
        Operation(
            f"vadd.dm.{half}",
            "VADD_vadd_int_C_Y_mCM_imm",
            (Register("dst", "y"),),
            (
                Register("src0", "cm", part),
                Register("src1", "y"),
                Register("c", "rv8"),
                Register("crVecSat", "vecsat"),
            ),
        )
        for part, half in enumerate(("low", "high"))
    ),
    Operation(
        "vmov.y",
        "VMOV_alu_mv_mv_mv_1024_mv_1024_cm_fy_imm_mCM_imm",
        (Register("dst", "cm"),),
        (Register("src", "y"),),
        register_transfer=True,
    ),
    Operation(
        "mov.cycles",
        "MOV_alu_mv_mv_mv_cntr2l",
        (Register("dst", "l"),),
        observation=True,
    ),
    *_locks(),
    *_stream_reads(),
    *_cascade(),
    *_stream_writes(),
    *_vector_logic(),
    # Two four-pointer loads build one X from either W in the address
    # vector. The second load preserves the first four 64-bit windows.
    *(
        Operation(
            f"vldb.4x{width}.{half}{suffix}",
            f"VLDB_4x{width}_load_4x_pointer_{half}",
            (Register("dst", "x", subregister=result),),
            (Register("src", "x", subregister=source),),
            access_bits=256,
        )
        for width in (16, 32, 64)
        for source, suffix in enumerate(("", ".wh"))
        for result, half in enumerate(("lo", "hi"))
    ),
    # The four writes consume sixteen pointers from one X. Each
    # consecutive pair of results fills one X of the same Y.
    *(
        Operation(
            f"vldb.4x{width}.y{2 * part + half}",
            f"VLDB_4x{width}_load_4x_pointer_{name}",
            (Register("dst", "x", part, half),),
            (Register("src", "x", subregister=part),),
            access_bits=256,
        )
        for width in (16, 32, 64)
        for part in range(2)
        for half, name in enumerate(("lo", "hi"))
    ),
    Operation(
        "store.cm",
        "VST_dmy_sts_cm_st_idx_imm_mCM_imm",
        (),
        (Register("src", "cm"), Register("ptr", "p")),
        access_bits=1024,
    ),
)


@dataclass(frozen=True)
class Field:
    placement: int
    operand: int
    first_register: str
    # Per-register hardware encoding and contribution to the port choice.
    cells: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Instruction:
    form: str
    # Physical stream port consumed by the encoded instruction, if any.
    stream: str
    # First native register and ordinal shift for each Low operand.
    registers: tuple[tuple[str, int], ...]
    fields: tuple[Field, ...]
    choices: tuple[str, ...]


def _project(op: Operation):
    """Factor the native schedule index over the encoded register fields."""
    form = _FORMS[op.form]
    operands = form.outputs + form.inputs
    # ADC and SBC both read and write srCarry. Preserve the distinct
    # itinerary indices of its incoming and outgoing values.
    order = (
        *(arg.name for arg in operands),
        *(
            _CARRY_OUT.field if name == "srCarry" else name
            for name in form.implicit_defs
        ),
        *(
            _CARRY_IN.field if name == "srCarry" else name
            for name in form.implicit_uses
        ),
    )
    registers = op.results + op.sources
    owners = {r.field: i for i, r in enumerate(registers)}
    for field, source in op.mirrors:
        owners[field] = owners[source]
    ports = register_schedule(op.form)
    port_values = {}
    stride = 1
    for partition in reversed(ports.partitions):
        port_values[order[partition.operand_index]] = {
            name: stride * i
            for i, group in enumerate(partition.groups)
            for name in group
        }
        stride *= len(partition.groups)
    fields = []
    immediates = []
    for field in _ENCODINGS[op.form].fields:
        argument = operands[order.index(field.name)]
        if argument.kind is MachineOperandKind.IMMEDIATE:
            ordinal, immediate = _IMMEDIATES[argument.type_name]
            immediates.append(
                immediate_descriptor(
                    op.form,
                    field,
                    immediate,
                    ordinal,
                    source_symbolic=op.read_only_address,
                    read_only_data=op.read_only_address,
                )
            )
            continue
        owner = owners[field.name]
        reg = registers[owner]
        names = reg.candidates
        ports_for_field = port_values.pop(field.name, None)
        cells = []
        mask = field.value_mask
        for physical in names:
            # Narrow transfers and shifts encode the low W subregister.
            # Low owns the enclosing X, preventing independent aliases.
            if reg.bank == "x" and argument.type_name.startswith("OP_mW"):
                physical = _REGISTERS[physical].subregisters[reg.subregister or 0]
            if argument.kind is MachineOperandKind.REGISTER_ADAPTER:
                code = CORE_REGISTER_ENCODINGS.adapter_value(
                    argument.type_name, physical
                )
            else:
                if physical not in _CLASSES[argument.type_name].candidates:
                    raise ValueError(f"{op.form}.{field.name} cannot encode {physical}")
                code = _REGISTERS[physical].hardware_encoding
            port = ports_for_field[physical] if ports_for_field else 0
            cells.append((code & mask, port))
        fields.append(Field(field.placement, owner, names[0], tuple(cells)))
    if port_values:
        raise ValueError(f"{op.form} has unprojected ports: {port_values.keys()}")
    # Eliminate itineraries outside the selected banks. Mirrored fields are
    # correlated; sum their contributions for each single register assignment.
    indices = {0}
    for operand in range(len(registers)):
        maps = [f.cells for f in fields if f.operand == operand]
        if maps:
            contributions = {
                sum(port for _, port in row) for row in zip(*maps, strict=True)
            }
            indices = {a + b for a, b in product(indices, contributions)}
    choices = {i: ports.itineraries[i] for i in sorted(indices)}
    if len({(v.operand_cycles, v.bypasses, v.memory) for v in choices.values()}) != 1:
        raise ValueError(f"{op.form} requires register-dependent operand timing")
    return order, tuple(immediates), tuple(fields), choices


def _schedule_class(
    itinerary: schedule.Itinerary, memory_flags: tuple
) -> d.ScheduleClass:
    uses = pipeline_issue_uses(itinerary, str.lower)
    return d.ScheduleClass(
        itinerary.name.lower(),
        d.LatencyKind.EXACT,
        d.ModelQuality.EXACT,
        latency_cycles=schedule_latency(itinerary, uses),
        issue_uses=uses,
        flags=memory_flags,
    )


def _lock_separations(
    memories: dict[str, tuple[bool, schedule.MemoryCycles]],
    itineraries: list[schedule.Itinerary],
    ports: dict[str, schedule.MemoryCycles],
) -> Iterator[d.EventSeparation]:
    """Data-memory distances from LLVM-AIE's AIE4InstrInfo lock model."""
    distance = lock_issue_separation(itineraries)
    for before, after in product(("acq", "rel"), repeat=2):
        yield d.EventSeparation(before, after, distance, d.ModelQuality.EXACT)
    for event, (load, memory) in memories.items():
        # A part-word store first reads the containing word and retains its
        # lock resource through writeback. Ordinary stores release it two
        # cycles before writeback and meet a lock request in stage three.
        rmw = memory.first_cycle != memory.last_cycle
        before_lock = memory.last_cycle if rmw else memory.last_cycle - 4
        for lock, resume, stall in (
            (
                "acq",
                7 if load or rmw else 8,
                memory.last_cycle + 1 if load else before_lock,
            ),
            ("rel", 4 if load else 5, 1 if load else before_lock),
        ):
            yield d.EventSeparation(
                lock, event, resume - memory.first_cycle + 1, d.ModelQuality.EXACT
            )
            yield d.EventSeparation(event, lock, stall, d.ModelQuality.EXACT)
    # A port can block. Keep its transfer outside the lock request window
    # and allow an acquire to finish stalling before another port is used.
    for event, transfer in ports.items():
        for lock, resume in (("acq", 8), ("rel", 5)):
            yield d.EventSeparation(
                lock, event, resume - transfer.first_cycle + 1, d.ModelQuality.ESTIMATED
            )
            yield d.EventSeparation(
                event, lock, transfer.last_cycle + 1, d.ModelQuality.ESTIMATED
            )


def _port_cycles(port: str, timing: schedule.Itinerary) -> schedule.MemoryCycles:
    """Order blocking transfers where the record actually crosses the port."""
    resource = {"scd": "SCD_R", "mcd": "MCD_W", "ms": "MSTREAM0__MS_DATA"}[port]
    (use,) = (u for u in schedule.pipeline_uses(timing) if resource in u.resources)
    return schedule.MemoryCycles(
        tuple(range(use.start_cycle, use.start_cycle + use.cycles))
    )


def _reg_class(bank: str, layout: _RegisterBank) -> d.RegClass:
    views = AIE4_CORE_SPILL_VIEWS.get(layout.class_id)
    # XOR and VBXOR cover a whole R or X without changing other state.
    can_exchange = _TRANSFER_BANKS.get(layout.class_id) in ("r", "x")
    spill_bits = layout.spill_bits or layout.unit_bits
    unit_bytes = spill_bits // 8
    return d.RegClass(
        f"aie4.{bank}",
        layout.unit_bits,
        d.SpillSlotSpace.PRIVATE,
        class_id=layout.class_id,
        spill_unit_bits=spill_bits,
        spill_min_alignment=unit_bytes if views else 1,
        spill_max_alignment=unit_bytes * len(views) if views else 16,
        flags=(
            d.RegClassFlag.PHYSICAL,
            d.RegClassFlag.DEFERRED_SPILL if views else d.RegClassFlag.UNSPILLABLE,
            *((d.RegClassFlag.COMPOSED_EXCHANGE,) if can_exchange else ()),
            *(
                (
                    d.RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
                    d.RegClassFlag.CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES,
                )
                if bank in _EXPLICIT_BANKS
                else ()
            ),
            *((d.RegClassFlag.EVEN_ALIGNED_TUPLES,) if bank in _HALVES else ()),
        ),
        target_bank_id=layout.class_id + 1,
        allocatable_count=0 if bank in _EXPLICIT_BANKS else len(layout.candidates),
        physical_registers=layout.candidates if bank in _EXPLICIT_BANKS else (),
        full_register_part_mask=3 if bank == "x" else 1,
    )


_X_PARTS = tuple(
    d.RegisterPart(f"aie4.x.{half}", "aie4.x", 1 << index)
    for index, half in enumerate(("low", "high"))
)


def _descriptors():
    instructions = []
    descriptors = []
    classes = {}
    events: dict[str, RegisterEvent | schedule.MemoryCycles] = {}
    memories = {}
    ports = {}
    locks = []
    for op in _OPERATIONS:
        order, immediates, fields, choices = _project(op)
        timing = next(iter(choices.values()))
        # Y byte comparisons forward their mask to VSEL's X0 predicate,
        # just like the mask from an extremum. The native itinerary omits
        # this bypass. X payload readers still need an extra cycle.
        if op.results == (Register("cmp", "x"),):
            timing = replace(
                timing, bypasses=("MV_Scalar_Bypass", *timing.bypasses[1:])
            )
        operands = []
        registers = op.results + op.sources
        explicit_count = len(registers)
        # An ordinary word SUB still overwrites carry. Record the clobber
        # after the explicit operands so no Low value is needed for it.
        if _CARRY_OUT.field in order and _CARRY_OUT not in op.results:
            registers += (_CARRY_OUT,)
        for ordinal, reg in enumerate(registers):
            implicit = ordinal >= explicit_count
            result = implicit or ordinal < len(op.results)
            index = order.index(reg.field)
            stage = timing.operand_cycles[index]
            bypass = schedule.bypass_class(timing, index) or "none"
            event = f"{'w' if result else 'r'}{stage}_{bypass.lower()}"
            events[event] = RegisterEvent("write" if result else "read", timing, index)
            state = reg.bank in _STATE_BANKS
            kind = d.OperandFlag.STATE_WRITE if result else d.OperandFlag.STATE_READ
            role = d.OperandRole.RESULT if result else d.OperandRole.OPERAND
            flags = (kind,) if state else ()
            if implicit:
                role = d.OperandRole.IMPLICIT
                flags += (d.OperandFlag.IMPLICIT,)
            pair = reg.bank in _PAIRS
            bank = _PAIRS[reg.bank][0] if pair else reg.bank
            part = (
                _X_PARTS[reg.subregister].name if reg.subregister is not None else None
            )
            operands.append(
                d.Operand(
                    reg.field,
                    role,
                    (d.RegClassAlt(f"aie4.{bank}", register_part=part),),
                    unit_count=2 if pair or reg.part is not None else 1,
                    flags=flags,
                    ready_stage=stage if result else 0,
                    read_stage=0 if result else stage,
                    write_event=event if result else None,
                    read_event=None if result else event,
                )
            )
        effects = ()
        memory_flags = ()
        if bool(timing.memory) != bool(op.access_bits or op.stream == "ss"):
            raise ValueError(f"{op.form} has inconsistent transfer timing")
        if timing.memory:
            # Cursor updates write a register and subword stores also read
            # SRAM. SS reads mutate stream state and carry both native flags.
            load = op.stream == "ss" or not has_property(_FORMS[op.form], "mayStore")
            prefix = "ld" if load else "st"
            event = f"{prefix}{timing.memory.first_cycle}_{timing.memory.last_cycle}"
            events[event] = timing.memory
            memories[event] = (load, timing.memory)
        if op.stream:
            if not timing.memory:
                transfer = _port_cycles(op.stream, timing)
                event = f"{op.stream}{transfer.first_cycle}_{transfer.last_cycle}"
                events[event] = ports[event] = transfer
            # Transferring a record is observable even when its result is
            # dead. None of these accesses owns an SRAM address.
            effects = (
                d.Effect(
                    d.EffectKind.BARRIER,
                    flags=(d.EffectFlag.PRESERVES_REGISTER_STATE,),
                    producer_event=event,
                    consumer_event=event,
                ),
            )
        elif op.observation:
            # A sample is an ordered observation, without a completion fence.
            effects = (d.Effect(d.EffectKind.BARRIER),)
        elif op.access_bits:
            effects = (
                d.Effect(
                    d.EffectKind.READ if load else d.EffectKind.WRITE,
                    d.MemorySpace.GENERIC,
                    flags=(d.EffectFlag.DEPENDENCY,),
                    width_bits=op.access_bits,
                    producer_event=event,
                    consumer_event=event,
                ),
            )
            memory_flags = (
                d.ScheduleClassFlag.MAY_LOAD if load else d.ScheduleClassFlag.MAY_STORE,
            )
        elif op.lock:
            locks.extend(choices.values())
            effects = (
                d.Effect(
                    d.EffectKind.BARRIER,
                    d.MemorySpace.WORKGROUP,
                    producer_event=op.lock,
                    consumer_event=op.lock,
                ),
            )
        for variant in choices.values():
            classes[variant.name.lower()] = _schedule_class(variant, memory_flags)
        instructions.append(
            Instruction(
                op.form,
                op.stream,
                tuple(
                    (r.candidates[r.part or 0], int(r.bank in _PAIRS))
                    for r in registers
                ),
                fields,
                tuple(
                    choices[i].name.lower() if i in choices else ""
                    for i in range(max(choices) + 1)
                ),
            )
        )
        operand_names = [o.field_name for o in operands]
        # An encoding tie updates its input register. Ordinary SSA values
        # retain their other uses. Fixed state already carries register
        # ownership through its explicit sequence of reads and writes.
        constraints = []
        asm_sources = tuple(r.field for r in op.sources)
        if op.results:
            written = op.results[0]
            if written.subregister == 1 or written.part == 1:
                # A W-high write retains W-low in its X. Advancing to
                # the second X retains the complete first X in the pair.
                flags = (d.OperandFlag.IMPLICIT,)
                prior = None
                if written.subregister == 1:
                    prior = _X_PARTS[0].name
                    flags += (d.OperandFlag.STORAGE_CONTINUATION,)
                constraints.append(
                    d.Constraint(d.ConstraintKind.TIED, 0, len(operands))
                )
                operands.append(
                    d.Operand(
                        "low",
                        d.OperandRole.OPERAND,
                        (d.RegClassAlt("aie4.x", register_part=prior),),
                        unit_count=2 if written.part is not None else 1,
                        flags=flags,
                    )
                )
                asm_sources += ("low",)
        for tie in _FORMS[op.form].ties:
            dst = operand_names.index(tie.definition)
            src = operand_names.index(tie.use)
            constraints.append(d.Constraint(d.ConstraintKind.TIED, dst, src))
            if d.OperandFlag.STATE_READ not in operands[src].flags:
                constraints.append(d.Constraint(d.ConstraintKind.DESTRUCTIVE, dst, src))
        constraints = tuple(constraints)
        op_kind = (
            d.DescriptorOpKind.CONST
            if op.results
            and not op.sources
            and not effects
            and not op.read_only_address
            else d.DescriptorOpKind.OP
        )
        branch = _ENCODINGS[op.form].delay_slot_count != 0
        if branch:
            instruction_classes = (d.InstructionClass.BRANCH,)
        elif op.lock:
            instruction_classes = (d.InstructionClass.SCALAR_ALU,)
        elif op.instruction_class is not None:
            instruction_classes = (op.instruction_class,)
        else:
            instruction_classes = () if op.access_bits else (d.InstructionClass.OTHER,)
        flags = ()
        if op.observation or op.stream or op.lock == "acq":
            # Blocking transfers and acquires gate subsequent execution.
            # Release allows independent register work to advance.
            flags = (d.DescriptorFlag.BARRIER,)
        elif len(op.results) == 1 and d.OperandFlag.STATE_WRITE in operands[0].flags:
            flags = (d.DescriptorFlag.STATE_ASSIGNMENT,)
        elif op_kind is d.DescriptorOpKind.CONST or op.read_only_address:
            flags = (d.DescriptorFlag.DEAD_REMOVABLE,)
            constraints += (d.Constraint(d.ConstraintKind.REMATERIALIZABLE, 0),)
        elif op.register_transfer:
            # Reuse a stable source or reconstruct a closed literal chain
            # through the transfer.
            flags = (d.DescriptorFlag.DEAD_REMOVABLE,)
            instruction_classes = (d.InstructionClass.REGISTER_MOVE,)
            constraints += (d.Constraint(d.ConstraintKind.REMATERIALIZABLE, 0, 1),)
        descriptors.append(
            d.Descriptor(
                key=f"{_KEY}.{op.name}",
                mnemonic=op.name,
                semantic_tag=None,
                op_kind=op_kind,
                instruction_classes=instruction_classes,
                operands=tuple(operands),
                constraints=constraints,
                schedule_class=timing.name.lower(),
                effects=effects,
                flags=flags,
                immediates=immediates,
                asm_surface=d.DescriptorAsmSurface.STRUCTURAL
                if branch
                else d.DescriptorAsmSurface.AUTHORABLE,
                asm_surface_reason="Low block edges select branch polarity and address."
                if branch
                else "",
                asm_forms=()
                if branch
                else (
                    d.AsmForm(
                        mnemonic=op.name,
                        results=tuple(r.field for r in op.results),
                        operands=asm_sources,
                        immediates=tuple(
                            d.AsmImmediate(i.field_name) for i in immediates
                        ),
                    ),
                ),
            )
        )
    names = list(dict.fromkeys(n for bank in _BANKS.values() for n in bank.candidates))
    # Every native pair aliases its two disjoint storage registers.
    units = [u for n in names for u in _REGISTERS[n].atomic_units]
    if len(set(units)) != len(units):
        raise ValueError("overlapping AIE4 classes need shared allocation units")
    ids = {name: i for i, name in enumerate(names)}
    for bank, layout in _BANKS.items():
        candidates = layout.candidates
        first = ids[candidates[0]]
        if any(ids[n] != first + i for i, n in enumerate(candidates)):
            raise ValueError(f"{bank} must be contiguous in physical ID order")
    resources = sorted({use.resource for v in classes.values() for use in v.issue_uses})
    spec = d.DescriptorSet(
        key=_KEY,
        inline_schedule_model_key=_KEY,
        target_key="amd.xdna.aie4",
        feature_key=None,
        c_header_path=Path(
            "loom/src/loom/target/arch/amd/xdna/aie4/core_descriptors.h"
        ),
        c_source_path=Path(
            "loom/src/loom/target/arch/amd/xdna/aie4/core_descriptors.c"
        ),
        header_guard="LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CORE_DESCRIPTORS_H_",
        public_header="loom/target/arch/amd/xdna/aie4/core_descriptors.h",
        function_name="loom_aie4_core_descriptor_set",
        c_table_prefix="Aie4Core",
        c_enum_prefix="AIE4_CORE",
        generator_version=1,
        physical_registers=(
            *(d.PhysicalRegister(n, (i,)) for n, i in ids.items()),
            *(
                d.PhysicalRegister(name, tuple(ids[p] for p in parts))
                for name, parts in _PHYSICAL_PAIRS.items()
            ),
        ),
        reg_classes=tuple(_reg_class(bank, layout) for bank, layout in _BANKS.items()),
        register_parts=_X_PARTS,
        resources=tuple(d.Resource(n, 1, d.ResourceKind.PIPELINE) for n in resources),
        schedule_classes=tuple(classes.values()),
        descriptors=tuple(descriptors),
        timing_events=tuple(d.TimingEvent(ev) for ev in (*events, "acq", "rel")),
        event_separations=(
            *event_separations(events),
            *_lock_separations(memories, locks, ports),
        ),
        supports_native_scheduling=True,
        requires_explicit_asm_surface=True,
        requires_function_data_layout=True,
    )
    return spec, tuple(instructions)


def _validate_jump_timing(
    spec: d.DescriptorSet, instructions: tuple[Instruction, ...]
) -> None:
    jumps = {
        op: native
        for op, native in zip(spec.descriptors, instructions, strict=True)
        if op.mnemonic in ("jump", "jz", "jnz")
    }
    validate_jump_predicates(spec, jumps)
    classes = {row.name: row for row in spec.schedule_classes}
    groups = {row.name: row.contention_group_id or row.name for row in spec.resources}
    ports = set()
    for op, native in jumps.items():
        if op.effects:
            raise ValueError(f"{op.key}: immediate jump has side effects")
        for choice in native.choices:
            row = classes[choice]
            if row.latency_cycles > 1 + _ENCODINGS[native.form].delay_slot_count:
                raise ValueError(f"{choice}: jump outlives its delay slots")
            for use in row.issue_uses:
                if use.stage != 1 or use.cycles != 1:
                    raise ValueError(f"{choice}: expected a single stage-one jump port")
                ports.add(groups[use.resource])
    # Earlier packets have finished by the jump's stage one. A packet
    # shifted into its first delay slot must not take that same port yet.
    for row in spec.schedule_classes:
        if any(
            use.stage == 0 and groups[use.resource] in ports for use in row.issue_uses
        ):
            raise ValueError(f"{row.name}: stage-zero use of a jump port")


AIE4_CORE_DESCRIPTOR_SET, AIE4_CORE_INSTRUCTIONS = _descriptors()
_validate_jump_timing(AIE4_CORE_DESCRIPTOR_SET, AIE4_CORE_INSTRUCTIONS)
