# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 operations on X and Y lanes and transfers to the accumulator bank."""

from itertools import combinations, product

from loom.dialect.scalar import conversion as scalar
from loom.dialect.vector import defs as vector
from loom.scalar_type import ScalarTypeKind
from loom.target.arch.amd.xdna.aie import word_pairs
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.arch.amd.xdna.aie.lanes import (
    PairLaneInsert,
    WordMaskInsert,
    bitstream_guards,
    extract_immediate,
    pair_extracts,
    table_broadcast_rule,
    three_byte_fields,
    view_extracts,
    view_inserts,
)
from loom.target.arch.amd.xdna.aie.vector_views import (
    PairPrefix,
    VectorViews,
    bitcast_alias,
    bitcast_transfer,
    concat_guards,
    register_slice,
    static_slice_guards,
)
from loom.target.arch.amd.xdna.aie4.core_descriptors import (
    AIE4_FLOAT_TO_INTEGER,
    AIE4_X_BYTES,
)
from loom.target.contracts import (
    AttrProject,
    DescriptorRule,
    EmitRegisterConcat,
    EmitRegisterCopy,
    EmitRegisterSlice,
    Guard,
    Scalar,
    ValueAliasRule,
    ValueProject,
    ValueRef,
    ValueTypeProject,
    Vector,
)
from loom.target.emit.integer_dot import dot_accumulator_rules

_RESULT = ValueRef.result("result")

# T16_32x2_lo/hi collect the even and odd halfwords of two X registers.
HALFWORD_UNZIP = (26, 27)
# Low transposes select the first element of each pair or quartet.
# AIE4 has no four-way or eight-way byte transpose. Collect the low
# halfwords first, then their low bytes.
_NARROW_MODES = {
    (16, 8): (28,),  # T8_64x2_lo
    (32, 16): (HALFWORD_UNZIP[0],),
    (32, 8): (HALFWORD_UNZIP[0], 28),
    (64, 32): (24,),  # T32_16x2_lo
    (64, 16): (40,),  # T16_16x4_lo
    (64, 8): (40, 28),
}

# Signed X and the 16x16 B-mode select 32 word additions.
_WORD_ADD_MODE = (1 << 9) | (1 << 3)


def packed_halves(field, wide, emits):
    """Reads consecutive X units, repeating a short input on both ports."""
    source = ValueRef.operand(field)
    if not wide:
        return source, source
    return _split_pair(source, field, emits)


def _split_pair(source, field, emits):
    low = ValueRef.temporary(f"{field}_low")
    high = ValueRef.temporary(f"{field}_high")
    for offset, half in enumerate((low, high)):
        emits.append(EmitRegisterSlice(source, half, unit_offset=offset, unit_count=1))
    return low, high


def _broadcasts(descriptor, width, elements, pair, first, last, *, accumulator=False):
    bank = "y" if pair else "x"
    broadcast = descriptor(f"vbroadcast.{width}.{bank}")

    def shape(types):
        return Guard.value_type(
            "result",
            Vector(types, minimum_static_elements=first, maximum_static_elements=last),
        )

    def emit(scalar):
        if not accumulator:
            return (register_op(broadcast, _RESULT, scalar),)
        # DM is two identical CM halves for a scalar seed.
        words = ValueRef.temporary("words")
        half = ValueRef.temporary("half")
        return (
            register_op(broadcast, words, scalar),
            register_op(descriptor("vmov.y"), half, words),
            EmitRegisterConcat(sources=(half, half), result=_RESULT),
        )

    yield DescriptorRule(
        source_op=vector.vector_splat,
        descriptor=broadcast,
        guards=(shape(elements),),
        emit=emit(ValueRef.operand("scalar")),
    )
    bits = ValueRef.temporary("bits")
    for integer in (True, False):
        types = tuple(t for t in elements if t.startswith("i") == integer)
        if not types:
            continue
        guard = (
            Guard.value_exact_i64("result")
            if integer
            else Guard.value_exact_float("result")
        )
        move = descriptor("mov.r.long")
        if width == 64:
            setup = word_pairs.literal(move, types[0], bits)
        else:
            if integer:
                literal = ValueProject.exact_i64_i32_word("result", word_index=0)
            elif width == 32:
                literal = ValueProject.float_as_f32_i32("result")
            else:
                literal = ValueProject.float_bits("result")
            setup = (constant(move, bits, literal),)
        yield DescriptorRule(
            source_op=vector.vector_splati if integer else vector.vector_splatf,
            descriptor=broadcast,
            guards=(shape(types), guard),
            emit=(*setup, *emit(bits)),
        )


def _control(descriptor, name, value):
    return constant(descriptor(f"mov.{name}"), ValueRef.temporary(name), value)


def _narrowings(descriptor, element, source, result, suffix):
    rnd = _control(descriptor, "rnd", 12)  # Convergent even.
    conv = descriptor(f"vfptrunc.{element}{suffix}")

    def floating(dst):
        return (
            _control(descriptor, "fpconv", 0),
            register_op(
                conv,
                dst,
                source,
                ValueRef.temporary("rnd"),
                ValueRef.temporary("fpconv"),
            ),
        )

    if element == "f16":
        # Every F32 subnormal rounds to signed zero in FP16.
        yield conv, (), (rnd, *floating(result))
        return
    native = Guard.value_not_subnormal_or_instance_flags_has_all(
        "input", "subnormal", "daz"
    )
    yield conv, (native,), (rnd, *floating(result))

    # VCONV flushes F32 subnormals before rounding. BF16 shares its
    # exponent with F32, so a convergent integer right shift by 16
    # rounds every finite input exactly, including across exponent edges.
    srs = descriptor(f"vsrs.2x{suffix}")
    shift = ValueRef.temporary("shift")

    def rounded(dst):
        return (
            _control(descriptor, "srs", 0),  # 32-bit inputs.
            _control(descriptor, "sat", 1),  # Keep positive NaNs positive.
            constant(descriptor("mov.s"), shift, 16),
            register_op(
                srs,
                dst,
                source,
                shift,
                ValueRef.temporary("rnd"),
                ValueRef.temporary("srs"),
                ValueRef.temporary("sat"),
            ),
        )

    yield srs, (Guard.value_not_nan("input"),), (rnd, *rounded(result))
    # Both paths agree on normals, zeros and infinities. VCONV supplies
    # only the sign bit for subnormals and preserves the NaN class when
    # integer rounding alone would discard the full mantissa.
    fp = ValueRef.temporary("floating")
    bits = ValueRef.temporary("rounded")
    yield (
        srs,
        (),
        (
            rnd,
            *floating(fp),
            *rounded(bits),
            register_op(descriptor("vbor.y" if suffix else "vbor.x"), result, fp, bits),
        ),
    )


def _casts(descriptor, element):
    # A complete 64-lane F32 row lives in DM. Converting the pair directly
    # frees the vector read port used by table gathers in the next row.
    for first, last, suffix in ((0, 0, ""), (1, 32, ""), (64, 64, ".dm")):
        packet = first != 0
        single, half = (
            Vector(kind, minimum_static_elements=first, maximum_static_elements=last)
            if packet
            else Scalar(kind)
            for kind in ("f32", element)
        )
        source = ValueRef.operand("input")
        guards = (Guard.value_type("input", half), Guard.value_type("result", single))
        op = descriptor(f"vextf.{element}{suffix}")
        if packet:
            emit = (register_op(op, _RESULT, source),)
        elif element == "bf16":
            # BF16 is exactly the upper half of the F32 word.
            op = descriptor("lshl.r")
            count = ValueRef.temporary("count")
            emit = (
                constant(descriptor("mov.r"), count, 16),
                register_op(op, _RESULT, source, count),
            )
        else:
            packed = ValueRef.temporary("packed")
            wide = ValueRef.temporary("wide")
            low = ValueRef.temporary("low")
            emit = (
                register_op(descriptor("vbroadcast.16.x"), packed, source),
                register_op(op, wide, packed),
                EmitRegisterSlice(wide, low, unit_offset=0, unit_count=1),
                extract_immediate(descriptor("vextract.32"), low, 0),
            )
        yield DescriptorRule(
            source_op=vector.vector_extf if packet else scalar.scalar_extf,
            descriptor=op,
            guards=guards,
            emit=emit,
        )

        guards = (Guard.value_type("input", single), Guard.value_type("result", half))
        before, after = (), ()
        result = _RESULT
        if not packet:
            packed = ValueRef.temporary("packed")
            result = ValueRef.temporary("converted")
            before = (register_op(descriptor("vbroadcast.32.y"), packed, source),)
            after = (extract_immediate(descriptor("vextract.16"), result, 0),)
            source = packed
        for op, conditions, emit in _narrowings(
            descriptor, element, source, result, suffix
        ):
            yield DescriptorRule(
                source_op=vector.vector_fptrunc if packet else scalar.scalar_fptrunc,
                descriptor=op,
                guards=guards + conditions,
                emit=before + emit + after,
            )


class LaneProgram:
    """Builds straight-line register instructions in dependency order."""

    def __init__(self, descriptor):
        self.descriptor = descriptor
        self.emits = []

    def literal(self, name, move, value):
        result = ValueRef.temporary(name)
        self.emits.append(constant(self.descriptor(move), result, value))
        return result

    def op(self, result, instruction, *operands, copy=()):
        if isinstance(result, str):
            result = ValueRef.temporary(result)
        self.emits.append(
            register_op(
                self.descriptor(instruction), result, *operands, copy_operands=copy
            )
        )
        return result

    def splat(self, name, bits, width, bank):
        (short,) = self.descriptor("mov.r").immediates
        fits = short.signed_min <= bits <= short.unsigned_max
        move = "mov.r" if fits else "mov.r.long"
        word = self.literal(f"{name}_word", move, bits)
        return self.op(name, f"vbroadcast.{width}.{bank}", word)


def _word_products(descriptor):
    def multiply(inputs, signs, wide, *, low_word=False):
        program = LaneProgram(descriptor)
        # VMAC_32x32, with independent sign bits on the two ports.
        control = (signs[0] << 9) | (signs[1] << 8) | (3 << 3)
        mode = program.literal("mode", "mov.rv8", control)
        wrap = program.literal("wrap", "mov.vecsat", 0)
        destination = _RESULT if wide and not low_word else "product"
        result = program.op(destination, "vmul.i", *inputs, mode, wrap)
        if low_word:
            program.emits.extend(project(result, wide, high=False))
        elif not wide:
            program.emits.append(EmitRegisterSlice(result, _RESULT))
        return descriptor("vmul.i"), program.emits

    def project(source, wide, high):
        program = LaneProgram(descriptor)
        parts = (
            _split_pair(source, "input", program.emits) if wide else (source, source)
        )
        # T32_16x2_lo/hi separates the low and high words of 16 lanes.
        mode = program.literal("unzip", "mov.rv8", 24 + high)
        program.op(_RESULT, "vshuffle.x", *parts, mode)
        return program.emits

    yield from word_pairs.packed_word_rules(
        multiply,
        project,
        move=descriptor("mov.r.long"),
        broadcast=descriptor("vbroadcast.32.x"),
        minimum_wrapping_lanes=4,
    )


def _integer_narrowing(descriptor, source_bits, result_bits, pair):
    """Collects low parts in lane order, independent of rounding and saturation."""
    modes = _NARROW_MODES[source_bits, result_bits]
    program = LaneProgram(descriptor)
    ports = packed_halves("input", pair, program.emits)
    for i, mode in enumerate(modes):
        control = program.literal(f"transpose{i}", "mov.rv8", mode)
        dst = _RESULT if i == len(modes) - 1 else "halves"
        value = program.op(dst, "vshuffle.x", *ports, control)
        ports = (value, value)
    lanes = 512 // source_bits
    shape = dict(
        minimum_static_elements=lanes + 1 if pair else 1,
        maximum_static_elements=2 * lanes if pair else lanes,
    )
    return DescriptorRule(
        source_op=vector.vector_trunci,
        descriptor=descriptor("vshuffle.x"),
        guards=(
            Guard.value_type("input", Vector(f"i{source_bits}", **shape)),
            Guard.value_type("result", Vector(f"i{result_bits}", **shape)),
        ),
        emit=tuple(program.emits),
    )


def _integer_extension(descriptor, source_bits, result_bits, signed, pair):
    """Widens ordinary lanes into one X or Y without scalar extraction."""
    program = LaneProgram(descriptor)
    sign = "signed" if signed else "unsigned"
    source = ValueRef.operand("input")
    factor = result_bits // source_bits
    # VUNPACK and VUPS.4x both produce a Y even for a short vector.
    slice_result = not pair and (result_bits == 16 or factor >= 4)
    result = ValueRef.temporary("wide") if slice_result else _RESULT
    if result_bits == 16 or factor == 8:
        # A byte extends to a doubleword via a halfword of the same sign.
        mode = program.literal("unpack", "mov.unpack", 1)
        halves = program.op(
            result if result_bits == 16 else "halves",
            f"vunpack.2x.{sign}",
            source,
            mode,
        )
        if factor == 8:
            source = ValueRef.temporary("low")
            program.emits.append(EmitRegisterSlice(halves, source, unit_count=1))
            factor = 4
    if result_bits >= 32:
        shift = program.literal("shift", "mov.s", 0)
        mode = program.literal("mode", "mov.ups", int(result_bits == 64))
        wrap = program.literal("wrap", "mov.sat", 0)
        port = ".x" if factor == 2 and not pair else ""
        program.op(result, f"vups.{factor}x.{sign}{port}", source, shift, mode, wrap)
    instruction = program.emits[-1].descriptor
    if slice_result:
        program.emits.append(EmitRegisterSlice(result, _RESULT))
    lanes = 512 // result_bits
    shape = dict(
        minimum_static_elements=lanes + 1 if pair else 1,
        maximum_static_elements=2 * lanes if pair else lanes,
    )
    return DescriptorRule(
        source_op=vector.vector_extsi if signed else vector.vector_extui,
        descriptor=instruction,
        guards=(
            Guard.value_type("input", Vector(f"i{source_bits}", **shape)),
            Guard.value_type("result", Vector(f"i{result_bits}", **shape)),
        ),
        emit=tuple(program.emits),
    )


def _packed_integer_dot(descriptor, bits, lhs_signed, rhs_signed, *, narrow):
    program = LaneProgram(descriptor)

    # Sixteen words transpose to four streams of bytes (T8_16x4).
    # VUNPACK expands each byte to adjacent low/high nibbles. Up to
    # eight nibble groups fit in one X if we unpack first, then
    # transpose to eight streams of bytes (T8_8x8).
    # T256_2x2_hi exposes the high 32 bytes at the multiply input.
    wide_nibbles = bits == 4 and not narrow
    transpose = program.literal("transpose", "mov.rv8", 72 if narrow else 86)
    upper = program.literal("upper", "mov.rv8", 19)
    if bits == 4:
        unpack = program.literal("unpack", "mov.unpack", 0)
    operands = []
    for field, signed in (("lhs", lhs_signed), ("rhs", rhs_signed)):
        packed = ValueRef.operand(field)
        sign = "signed" if signed else "unsigned"
        if narrow:
            packed = program.op(
                f"{field}_bytes", f"vunpack.2x.{sign}.x", packed, unpack
            )
        rows = program.op(f"{field}_rows", "vshuffle.x", packed, packed, transpose)
        if wide_nibbles:
            wide = program.op(f"{field}_bytes", f"vunpack.2x.{sign}", rows, unpack)
            packets = _split_pair(wide, field, program.emits)
        else:
            packets = (rows,)
        streams = []
        for i, low in enumerate(packets):
            high = program.op(f"{field}_upper_{i}", "vshuffle.x", low, low, upper)
            streams.extend((low, high))
        operands.append(streams)

    # Unpacked nibbles fit signed bytes. Full bytes retain their independent
    # signs on the two ports of the 32-way multiply.
    signs = 0x300 if bits == 4 else (lhs_signed << 9) | (rhs_signed << 8)
    mode = program.literal("mode", "mov.rv8", signs)
    saturation = program.literal("saturation", "mov.vecsat", 0)
    first, *rest = zip(*operands, strict=True)
    pairs = program.op("product", "vmul.i", *first, mode, saturation)
    for i, factors in enumerate(rest):
        pairs = program.op(f"sum_{i}", "vmac.i", pairs, *factors, mode, saturation)

    # For bytes the two halves hold positions 0 + 2 and 1 + 3. For
    # wide nibbles T32_16x2_lo/hi separate interleaved even and odd
    # sums. The short transpose groups four partial sums per result,
    # so it folds once across the two X halves, then within one X.
    partials = _split_pair(pairs, "pairs", program.emits)
    if wide_nibbles:
        partials = tuple(
            program.op(
                name,
                "vshuffle.x",
                *partials,
                program.literal(name + "_mode", "mov.rv8", control),
            )
            for name, control in (("even", 24), ("odd", 25))
        )
    dot = program.op("sum", "vadd.32.x", *partials)
    if narrow:
        odd = program.op("odd", "vshuffle.x", dot, dot, upper)
        dot = program.op("dot", "vadd.32.x", dot, odd)
    program.op(_RESULT, "vadd.32.x", dot, ValueRef.operand("acc"))
    kind = f"{'s' if lhs_signed else 'u'}{bits}{'s' if rhs_signed else 'u'}{bits}"
    return DescriptorRule(
        source_op=vector.vector_dot4i if bits == 8 else vector.vector_dot8i4,
        descriptor=descriptor("vmac.i"),
        guards=(
            Guard.enum_attr_equals("kind", kind),
            Guard.value_type(
                "result",
                Vector(
                    "i32",
                    minimum_static_elements=9 if wide_nibbles else 1,
                    maximum_static_elements=8 if narrow else 16,
                ),
            ),
        ),
        emit=tuple(program.emits),
    )


def unpack_destination(descriptor, ratio, sign, result):
    # Signed 8x uses the bipolar alphabet {-1, +1}. Two's complement
    # one-bit lanes need {0, -1}, the negated unsigned expansion.
    if ratio != 8 or sign != "signed":
        return sign, result, ()
    bits = ValueRef.temporary("bits")
    program = LaneProgram(descriptor)
    zero = program.splat("zero", 0, 8, "y")
    program.op(result, "vsub.8.y", zero, bits)
    return "unsigned", bits, tuple(program.emits)


def _bitpacks(descriptor):
    for field, pair in product((4, 8), (False, True)):
        program = LaneProgram(descriptor)
        mode = program.literal("pack_size", "mov.pack", int(field == 8))
        sat = program.literal("sat", "mov.sat", 0)
        bank = "x" if pair else "w"
        program.op(
            _RESULT, f"vpack.{bank}.unsigned", ValueRef.operand("source"), mode, sat
        )
        yield DescriptorRule(
            source_op=vector.vector_bitpack,
            guards=bitstream_guards(field, field * 2, pair, pack=True),
            emit=tuple(program.emits),
        )


def _bitunpacks(descriptor):
    # Subbyte fields first expand to bytes. The low X then supplies
    # any further widening, with the same signedness at each step.
    for source_op, sign in (
        (vector.vector_bitunpacku, "unsigned"),
        (vector.vector_bitunpacks, "signed"),
    ):
        for field, width, pair in product((1, 2, 4, 8), (8, 16, 32), (False, True)):
            if width == field:
                continue
            program = LaneProgram(descriptor)
            result = _RESULT if pair else ValueRef.temporary("wide")
            source = ValueRef.operand("source")
            if field < 8:
                controls = (
                    ()
                    if field == 1
                    else (program.literal("bytes_mode", "mov.unpack", 0),)
                )
                packed = result if width == 8 else ValueRef.temporary("bytes")
                ratio = 8 // field
                mode, expanded, finish = unpack_destination(
                    descriptor, ratio, sign, packed
                )
                program.op(expanded, f"vunpack.{ratio}x.{mode}", source, *controls)
                program.emits.extend(finish)
                if width != 8:
                    source = ValueRef.temporary("low")
                    program.emits.append(
                        EmitRegisterSlice(packed, source, unit_count=1)
                    )
            if width == 16:
                mode = program.literal("halfwords_mode", "mov.unpack", 1)
                program.op(result, f"vunpack.2x.{sign}", source, mode)
            elif width == 32:
                mode = program.literal("words_mode", "mov.ups", 0)
                shift = program.literal("shift", "mov.s", 0)
                sat = program.literal("sat", "mov.sat", 0)
                program.op(result, f"vups.4x.{sign}", source, shift, mode, sat)
            if not pair:
                program.emits.append(EmitRegisterSlice(result, _RESULT))
            yield DescriptorRule(
                source_op=source_op,
                guards=bitstream_guards(field, width, pair, pack=False),
                emit=tuple(program.emits),
            )


def _encode_e4m3(program, source, result, element, bank, *, may_be_infinite):
    # Saturating VCONV handles finite overflow, signed zeros, and signed
    # NaNs, but maps infinity to NaN. Doubling the raw bits drops the sign.
    # AND with the same shifted exponent mask clears the low exponent bit
    # of infinity, yielding the largest signed power of two in that format.
    op = program.op
    if may_be_infinite:
        width = 32 if element == "f32" else 16
        precision = {"f32": 24, "f16": 11, "bf16": 8}[element]
        mask = program.splat("exponent", -1 << precision, width, bank)
        doubled = op("doubled", f"vadd.{width}.{bank}", source, source)
        delta = op("delta", f"vbxor.{bank}", doubled, mask)
        infinite = op("infinite", f"veqz.{width}.{bank}", delta)
        power = op("power", f"vband.{bank}", source, mask)
        source = op("capped", f"vsel.{width}.{bank}", source, power, infinite)
    if bank == "x":
        source = op("pair", "vmov.y.low", source)
    args = [source]
    if element != "f16":
        args.append(program.literal("scale", "mov.s", 0))
    rnd = program.literal("rnd", "mov.rnd", 12)
    sat = program.literal("fpconv", "mov.fpconv", 1)
    conv = program.descriptor(f"vfptrunc.fp8.{element}")
    program.emits.append(register_op(conv, result, *args, rnd, sat))


def _encode_e5m2(program, source, result, element, *, may_be_nan, exact_half):
    # E5M2 occupies the high byte of F16. Its rounding boundaries,
    # including those of the subnormal binade, need at most three
    # fraction bits. Preserve them and jam the 20 discarded F32 bits
    # into the fourth. F16 then represents the tie and either side
    # exactly throughout the E5M2 rounding range [2^-17, 61440].
    op = program.op
    rnd = program.literal("rnd", "mov.rnd", 12)
    if element == "f32" and not exact_half:
        mask = program.splat("mask", 0x000FFFFF, 32, "y")
        sticky = program.splat("sticky", 0x00080000, 32, "y")
        tail = op("tail", "vband.y", source, mask)
        exact = op("exact", "veqz.32.y", tail)
        head = op("head", "vbxor.y", source, tail)
        interior = op("interior", "vbor.y", head, sticky)
        source = op("jammed", "vsel.32.y", interior, head, exact)
    elif element == "bf16":
        # BF16 already fits F16 exactly in that range.
        source = op("wide", "vextf.bf16", source)
    if element != "f16":
        sat = program.literal("fpconv", "mov.fpconv", 0)
        source = op("half", "vfptrunc.f16", source, rnd, sat)
    if may_be_nan:
        # Round NaNs to 0x7f or 0xff even for a one-bit payload.
        infinity = program.splat("infinity", -0x0800, 16, "x")
        doubled = op("doubled", "vadd.16.x", source, source)
        nan = op("nan", "vlt.u16.x", infinity, doubled)
        prefix = op("prefix", "vband.x", source, infinity)
        payload = program.splat("payload", 0x0700, 16, "x")
        canonical = op("canonical", "vbor.x", prefix, payload)
        source = op("corrected", "vsel.16.x", source, canonical, nan)

    # Signed extension shifts negative encodings by exactly 256 in the
    # rounded byte domain, preserving parity at ties and negative zero.
    ups = program.literal("ups", "mov.ups", 0)
    zero = program.literal("zero", "mov.s", 0)
    sat = program.literal("sat", "mov.sat", 0)
    words = op("words", "vups.2x.signed", source, zero, ups, sat)
    srs = program.literal("srs", "mov.srs", 0)
    shift = program.literal("shift", "mov.s", 8)
    pack = program.descriptor("vsrs.4x")
    program.emits.append(register_op(pack, result, words, shift, rnd, srs, sat))


def _float8_narrowings(descriptor, element, dest):
    # F32 lives in Y and short halfword inputs in X. VCONV also
    # processes a full Y of halfwords in one instruction for E4M3.
    e4m3 = dest == "f8E4M3"
    shapes = [
        (None, None, "y" if e4m3 or element == "f32" else "x"),
        (1, 32, "y" if element == "f32" else "x"),
    ]
    if e4m3 and element != "f32":
        shapes.append((33, 64, "y"))
    fact = Guard.value_not_inf("input") if e4m3 else Guard.value_not_nan("input")
    for first, last, bank in shapes:
        is_scalar = first is None
        types = tuple(
            Guard.value_type(
                name,
                Scalar(t)
                if is_scalar
                else Vector(
                    t, minimum_static_elements=first, maximum_static_elements=last
                ),
            )
            for name, t in (("input", element), ("result", dest))
        )
        # Exact F16 inputs cannot double round on the way to E5M2.
        half_proofs = (True, False) if element == "f32" and not e4m3 else (False,)
        for exact_half, proven in product(half_proofs, (True, False)):
            guards = types
            if exact_half:
                guards += (Guard.value_exact_float_type("input", ScalarTypeKind.F16),)
            if proven:
                guards += (fact,)
            program = LaneProgram(descriptor)
            source = ValueRef.operand("input")
            result = _RESULT
            if is_scalar:
                width = 32 if element == "f32" else 16
                source = program.op("packed", f"vbroadcast.{width}.{bank}", source)
                result = ValueRef.temporary("converted")
            if e4m3:
                _encode_e4m3(
                    program, source, result, element, bank, may_be_infinite=not proven
                )
            else:
                _encode_e5m2(
                    program,
                    source,
                    result,
                    element,
                    may_be_nan=not proven,
                    exact_half=exact_half,
                )
            conversion = program.emits[-1].descriptor
            if is_scalar:
                program.emits.append(
                    extract_immediate(descriptor("vextract.8"), result, 0)
                )
            yield DescriptorRule(
                source_op=scalar.scalar_fptrunc if is_scalar else vector.vector_fptrunc,
                descriptor=conversion,
                guards=guards,
                emit=tuple(program.emits),
            )


def _float8_widening(descriptor, element, dest, *, may_be_nan):
    """Expands up to 32 bytes as exact, possibly scaled F16 values."""
    program = LaneProgram(descriptor)
    op, literal = program.op, program.literal
    source = ValueRef.operand("input")
    e4m3 = element == "f8E4M3"
    exact_half = dest == "f16" and not e4m3
    decoded = "decoded" if may_be_nan else _RESULT
    if e4m3:
        # Align the three fraction bits and four exponent bits with F16.
        # Sign extension supplies both high bits. Clear bit 14, retaining
        # the sign in bit 15. The F16 value is now exactly x * 2^-8.
        shift = literal("shift", "mov.s", 7)
        ups = literal("ups", "mov.ups", 0)
        sat = literal("sat", "mov.sat", 0)
        words = op("words", "vups.4x.signed", source, shift, ups, sat)
        zero = literal("zero", "mov.s", 0)
        rnd = literal("rnd", "mov.rnd", 12)
        srs = literal("srs", "mov.srs", 0)
        aligned = op("aligned", "vsrs.2x", words, zero, rnd, srs, sat)
        mask = program.splat("mask", 0xBFFF, 16, "x")
        half = op("half", "vband.x", aligned, mask)
    else:
        # E5M2 occupies the high byte of F16, including subnormals.
        zero = op("zero", "vbxor.x", source, source)
        zip_low = literal("zip_low", "mov.rv8", 98)  # T8_2x64_lo.
        half = op(
            decoded if exact_half else "half", "vshuffle.x", zero, source, zip_low
        )
    if may_be_nan:
        # Doubling drops the sign. Compare against the last finite E4M3
        # encoding or the two infinities in E5M2.
        limit = program.splat("limit", 0x7E00 if e4m3 else -0x0800, 16, "x")
        doubled = op("doubled", "vadd.16.x", half, half)
        nan = op("nan", "vlt.u16.x", limit, doubled)
    value = half
    if not exact_half:
        out = decoded if dest == "f32" else "single"
        if e4m3:
            scale = literal("scale", "mov.rs8.long", 0x5C005C00)  # F16 256.
            mode = literal("mode", "mov.rv8", (3 << 8) | (1 << 3) | (1 << 1))
            value = op(out, "vmul.f16.r", half, scale, mode)
        else:
            value = op(out, "vextf.f16", half)
        if dest != "f32":
            if not e4m3:
                rnd = literal("rnd", "mov.rnd", 12)
            sat = literal("fpconv", "mov.fpconv", 0)
            value = op(decoded, f"vfptrunc.{dest}", value, rnd, sat)
    if may_be_nan:
        # VMUL can produce a signaling NaN from a quiet input. Select the
        # quiet encoding in the result format after the last conversion.
        quiet = {"f16": 0x7E00, "bf16": 0x7FC0, "f32": 0x7FC00000}[dest]
        width, bank = (32, "y") if dest == "f32" else (16, "x")
        canonical = (
            limit
            if e4m3 and dest == "f16"
            else program.splat("quiet", quiet, width, bank)
        )
        op(_RESULT, f"vsel.{width}.{bank}", value, canonical, nan)
    bounds = dict(minimum_static_elements=1, maximum_static_elements=32)
    return DescriptorRule(
        source_op=vector.vector_extf,
        descriptor=program.emits[-1].descriptor,
        guards=(
            Guard.value_type("input", Vector(element, **bounds)),
            Guard.value_type("result", Vector(dest, **bounds)),
        )
        + (() if may_be_nan else (Guard.value_not_nan("input"),)),
        emit=tuple(program.emits),
    )


def _float_to_integer(descriptor, sign):
    """Truncates a scalar or packet with the same VCONV rounding mode."""
    scalar_op = scalar.scalar_fptosi if sign == "signed" else scalar.scalar_fptoui
    vector_op = vector.vector_fptosi if sign == "signed" else vector.vector_fptoui
    for element, source_width, width, _ in AIE4_FLOAT_TO_INTEGER:
        lanes = AIE4_X_BYTES * 8 // source_width
        short = "y" if width == 8 else "x"
        shapes = [(None, None, short)]
        if element == "f32" and short == "y":
            shapes.append((1, 2 * lanes, "y"))
        else:
            shapes.extend(((1, lanes, short), (lanes + 1, 2 * lanes, "y")))
        for first, last, bank in shapes:
            program = LaneProgram(descriptor)
            scale = program.literal("scale", "mov.s3", 0)
            rnd = program.literal("rnd", "mov.rnd", 2)  # Symmetric floor (to zero).
            sat = program.literal("sat", "mov.sat", 0)
            source = ValueRef.operand("input")
            if first is None:
                real, integer = Scalar(element), Scalar(f"i{width}")
                source = program.op(
                    "packed", f"vbroadcast.{source_width}.{bank}", source
                )
            else:
                bounds = dict(
                    minimum_static_elements=first, maximum_static_elements=last
                )
                real, integer = Vector(element, **bounds), Vector(f"i{width}", **bounds)
                # F32 packets always occupy a Y, even if all live lanes
                # fit in its low X. Short halfword packets occupy one X.
                if element == "f32" and bank == "x":
                    low = ValueRef.temporary("low")
                    program.emits.append(EmitRegisterSlice(source, low, unit_count=1))
                    source = low
                elif last <= lanes and bank == "y":
                    source = program.op("pair", "vmov.y.low", source)
            conv = f"vfptoi.{element}.i{width}.{sign}.{bank}"
            result = program.op(
                "converted" if first is None else _RESULT, conv, source, scale, rnd, sat
            )
            if first is None:
                program.emits.append(
                    extract_immediate(descriptor(f"vextract.{width}"), result, 0)
                )
            yield DescriptorRule(
                source_op=scalar_op if first is None else vector_op,
                descriptor=descriptor(conv),
                guards=(
                    Guard.value_type("input", real),
                    Guard.value_type("result", integer),
                ),
                emit=tuple(program.emits),
            )


def integer_product_input(program, words, element, sign, last):
    """Maps integer X to unshifted words and selects mixed integer/F32 mode."""
    if element != "i32":
        ups = program.literal("ups", "mov.ups", 0)
        shift = program.literal("shift", "mov.s", 0)
        sat = program.literal("sat", "mov.sat", 0)
        factor = 4 if element == "i8" else 2
        suffix = ".dm" if last == 64 else ""
        words = program.op(
            "words", f"vups.{factor}x.{sign}{suffix}", words, shift, ups, sat
        )
    elif last <= 16:
        # VMUL reads a Y pair. Only the first X holds observable lanes.
        pair = ValueRef.temporary("pair")
        program.emits.append(
            EmitRegisterConcat(sources=(words, words), result=pair, unit_count=2)
        )
        words = pair

    # AMODE_I_FP and BMODE_32x32 interpret X as an integer and Y as F32.
    mode = ((sign == "signed") << 9) | (1 << 8) | (3 << 3) | (2 << 1)
    return words, program.literal("mode", "mov.rv8", mode)


def _integer_to_float(descriptor, element, sign, first, last):
    """Rounds signed or unsigned integers once with mixed multiplication."""
    program = LaneProgram(descriptor)
    words, control = integer_product_input(
        program, ValueRef.operand("input"), element, sign, last
    )
    # Multiplication by one preserves the rounding boundary of the conversion.
    one = program.literal("one", "mov.rs8.long", 0x3F800000)
    program.op(_RESULT, "vmul.f32.r", words, one, control)
    emits = program.emits
    return DescriptorRule(
        source_op=vector.vector_sitofp if sign == "signed" else vector.vector_uitofp,
        descriptor=emits[-1].descriptor,
        guards=(
            Guard.value_type(
                "input",
                Vector(
                    element, minimum_static_elements=first, maximum_static_elements=last
                ),
            ),
            Guard.value_type(
                "result",
                Vector(
                    "f32", minimum_static_elements=first, maximum_static_elements=last
                ),
            ),
        ),
        emit=tuple(emits),
    )


def _frexp(descriptor, first, last, *, normalize):
    """Replaces the exponent field, then recovers its signed change."""
    program = LaneProgram(descriptor)
    emits, literal, op = program.emits, program.literal, program.op
    # F32 always occupies a Y pair. For up to 16 lanes keep the integer
    # temporaries in single X registers, as required by the exponent result.
    bank = "x" if last <= 16 else "y"

    def prefix(name, source):
        if bank == "y":
            return source
        result = ValueRef.temporary(name)
        emits.append(EmitRegisterSlice(source, result, unit_count=1))
        return result

    def splat(name, bits):
        return program.splat(name, bits, 32, bank)

    def select(name, regular, alternate, mask):
        return op(name, f"vsel.32.{bank}", regular, alternate, mask, copy=("sel",))

    source = prefix("input_words", ValueRef.operand("input"))
    result = ValueRef.result("fraction")
    output = ValueRef.temporary("fraction_words") if bank == "x" else result
    if not normalize:
        # Exponent zero now means signed zero. Removing the exponent
        # leaves both the sign and all significant digits in place.
        mask = splat("mask", 0x7F800000)
        exponent_field = op("exponent_field", f"vband.{bank}", source, mask)
        sign_digits = op("sign_digits", f"vbxor.{bank}", source, exponent_field)
        zero = op("zero", f"veqz.32.{bank}", exponent_field)
        special = op("special", f"vge.u32.{bank}", exponent_field, mask)
        bypass = op("bypass", "or.r", zero, special, copy=("s0", "s1"))
        if bank == "x":
            half = splat("half", 0x3F000000)
            fraction = op("fraction", "vbor.x", sign_digits, half)
        else:
            half_word = literal("half_word", "mov.rs8.long", 0x3F000000)
            signed = literal("signed", "mov.rv8", _WORD_ADD_MODE)
            fraction = op("fraction", "vadd.i32.r", sign_digits, half_word, signed)
        select(output, fraction, source, bypass)
        original, adjusted = source, output
    else:
        positive = splat("positive", 0x7FFFFFFF)
        mantissa = splat("mantissa", 0x007FFFFF)
        half_word = literal(
            "half_word", "mov.r.long" if bank == "x" else "mov.rs8.long", 0x3F000000
        )
        magnitude = op("magnitude", f"vband.{bank}", source, positive)
        sign = op("sign", f"vbxor.{bank}", source, magnitude)
        tiny = op("tiny", f"vge.u32.{bank}", mantissa, magnitude)
        zero = op("zero", f"veqz.32.{bank}", magnitude)
        subnormal = op("subnormal", "xor.r", tiny, zero, copy=("s0", "s1"))
        # Filling the fraction bits makes every infinity or NaN exactly
        # 0x7fffffff, reusing the two masks already live here.
        filled = op("filled", f"vbor.{bank}", magnitude, mantissa)
        special = op("special", f"vge.u32.{bank}", filled, positive)
        bypass = op("bypass", "or.r", zero, special, copy=("s0", "s1"))

        # For a fraction field M, (0.5 + M * 2^-24) - 0.5 is exact.
        # Both operands and every nonzero result are normal. In a subnormal
        # lane the difference is the original magnitude scaled by 2^125.
        field = op("field", f"vband.{bank}", source, mantissa)
        mode = literal("mode", "mov.rv8", 0)
        if bank == "x":
            half = op("half", "vbroadcast.32.x", half_word)
            biased = op("biased", "vbor.x", field, half)
            biased = op("biased_pair", "vmov.y.low", biased)
            difference = op(
                "difference", "vsub.f32.r", biased, half_word, mode, copy=("src1",)
            )
        else:
            # The Y arithmetic port accepts a scalar. Adding these disjoint
            # bit fields avoids keeping a broadcast pair live across packets.
            signed = literal("signed", "mov.rv8", _WORD_ADD_MODE)
            biased = op("biased", "vadd.i32.r", field, half_word, signed)
            difference = op("difference", "vsub.f32.r", biased, half_word, mode)
        difference = prefix("difference_words", difference)
        normalized = select("normalized", magnitude, difference, subnormal)
        digits = op("digits", f"vband.{bank}", normalized, mantissa)
        if bank == "x":
            payload = op("payload", "vbor.x", digits, half)
        else:
            payload = op("payload", "vadd.i32.r", digits, half_word, signed)
        final_payload = select("final_payload", payload, normalized, bypass)
        op(output, f"vbor.{bank}", final_payload, sign)
        original, adjusted = normalized, final_payload
    if bank == "x":
        op(result, "vmov.y.low", output)

    # Undo the 2^125 scaling by subtracting 125 from the exponent
    # field. This depends only on the normalized magnitude, so the
    # correction can issue in parallel with the fraction calculation.
    if normalize:
        if bank == "x":
            offset = splat("offset", 125 << 23)
            corrected = op("corrected", "vsub.32.x", original, offset)
        else:
            offset = literal("offset", "mov.rs8.long", -(125 << 23))
            corrected = op("corrected", "vadd.i32.r", original, offset, signed)
        original = select("restored", original, corrected, subnormal)

    # Integer subtraction cancels identical signs and significands,
    # leaving the signed exponent difference in units of 2^23. Bypassed
    # lanes subtract themselves. All intermediate results fit in i32.
    delta = op("power", f"vsub.32.{bank}", original, adjusted)

    # All 23 discarded bits are zero. Shift into signed halfwords
    # (the exponent range is [-148, 128]) and extend to the i32 result.
    if bank == "x":
        delta = op("pair", "vmov.y.low", delta)
    rnd = literal("rnd", "mov.rnd", 12)
    srs = literal("srs", "mov.srs", 0)
    sat = literal("sat", "mov.sat", 0)
    shift = literal("shift", "mov.s", 23)
    powers = op("powers", "vsrs.2x", delta, shift, rnd, srs, sat)
    ups = literal("ups", "mov.ups", 0)
    unshifted = literal("unshifted", "mov.s", 0)
    dest = ValueRef.result("exponent")
    wide = op(
        "wide" if bank == "x" else dest, "vups.2x.signed", powers, unshifted, ups, sat
    )
    if bank == "x":
        emits.append(EmitRegisterSlice(wide, dest))
    return DescriptorRule(
        source_op=vector.vector_frexpf,
        descriptor=descriptor("vups.2x.signed"),
        guards=(
            Guard.value_type(
                "input",
                Vector(
                    "f32", minimum_static_elements=first, maximum_static_elements=last
                ),
            ),
        )
        + (() if normalize else (Guard.value_not_subnormal("input"),)),
        emit=tuple(emits),
    )


def _mask(first, last):
    return Vector("i1", minimum_lanes=first, maximum_lanes=last)


def _mask_extent(words):
    """Lane counts that occupy exactly this many 32-bit predicate words."""
    return _mask(32 * (words - 1) + 1, 32 * words)


def _mask_word(program, source, count, index):
    """Address the same packed bits in Rcmp, an R pair, or the low words of X."""
    word = ValueRef.temporary(f"{source.field}_{source.element}_{index}")
    if count == 1:
        program.emits.append(EmitRegisterCopy(source, word, result_type=Scalar("i32")))
    elif count == 2:
        program.emits.append(
            EmitRegisterSlice(source, word, unit_offset=index, unit_count=1)
        )
    else:
        program.emits.append(
            extract_immediate(
                program.descriptor("vextract.32"), source, index, result=word
            )
        )
    return word


def _join_mask_halves(program, low, high, high_width):
    # Only the low 128 bits of X are visible to byte selection. Put the
    # upper bits in place by broadcast, then replace the first 64 bits.
    fill = program.op("high", f"vbroadcast.{high_width}.x", high)
    program.op(_RESULT, "vinsert.64.zero", fill, low)


def _emit_mask(program, words):
    if len(words) == 1:
        program.emits.append(EmitRegisterCopy(words[0], _RESULT))
    elif len(words) == 2:
        program.emits.append(EmitRegisterConcat(sources=words, result=_RESULT))
    else:
        low = ValueRef.temporary("low_pair")
        program.emits.append(
            EmitRegisterConcat(sources=words[:2], result=low, unit_count=2)
        )
        high = words[2]
        if len(words) == 4:
            high = ValueRef.temporary("high_pair")
            program.emits.append(
                EmitRegisterConcat(sources=words[2:], result=high, unit_count=2)
            )
        _join_mask_halves(program, low, high, 32 * (len(words) - 2))


def _predicate_lane(descriptor, operation, first, last, slot):
    """Update or observe one bit without unpacking the predicate into bytes."""
    insert = operation is vector.vector_insert
    dynamic = slot is None
    mask = ValueRef.operand("dest" if insert else "source")
    program = LaneProgram(descriptor)
    shape = _mask(first, last)
    guards = (
        Guard.value_type(mask.field, shape),
        Guard.value_type("value" if insert else "result", Scalar("i1")),
        Guard.operand_segment_count("indices", int(dynamic)),
        Guard.i64_array_count("static_indices", 1),
    )
    if dynamic:
        # With one coordinate and one index operand the bit is dynamic.
        lane = ValueRef.operand("indices")
        if last > 32:
            low_bits = program.literal("low_bits", "mov.r", 31)
            down = program.literal("down", "mov.r", -5)
            index = program.op("index", "lshl.r", lane, down)
            lane = program.op("bit", "and.r", lane, low_bits)
        if not insert:
            zero = program.literal("zero", "mov.r", 0)
            lane = program.op("shift", "sub.r", zero, lane)
    else:
        start = 32 * slot
        guards += (
            Guard.i64_array_element_range("static_indices", 0, start, start + 31),
        )
        shift = (
            AttrProject.i64_array_element_plus_literal(
                "static_indices", element=0, literal=-start
            )
            if insert
            else AttrProject.i64_array_literal_minus_element(
                "static_indices", element=0, literal=start
            )
        )
        lane = program.literal("shift", "mov.r", shift)

    if last == 64 and (insert or dynamic):
        words = [_mask_word(program, mask, 2, i) for i in range(2)]
        word = (
            program.op("word", "sel.nez", words[1], words[0], index, copy=("r27",))
            if dynamic
            else words[slot]
        )
    elif last == 128 and dynamic:
        word = program.op("word", "vextract.32.r", mask, index)
    else:
        word = _mask_word(program, mask, last // 32, slot or 0)
    one = program.literal("one", "mov.r", 1)
    if insert:
        # Toggle only the selected bit if it differs from the incoming value.
        bit = program.op("mask_bit", "lshl.r", one, lane)
        value = program.op("incoming", "lshl.r", ValueRef.operand("value"), lane)
        difference = program.op("difference", "xor.r", word, value)
        change = program.op("change", "and.r", difference, bit)
        result = program.op("updated", "xor.r", word, change)
        if last == 32:
            _emit_mask(program, [result])
        elif last == 64:
            if dynamic:
                words = [
                    program.op(
                        "low", "sel.nez", words[0], result, index, copy=("r27",)
                    ),
                    program.op(
                        "high", "sel.nez", result, words[1], index, copy=("r27",)
                    ),
                ]
            else:
                words[slot] = result
            _emit_mask(program, words)
        elif slot == 0:
            program.op(_RESULT, "vinsert.32.zero", mask, result)
        else:
            if not dynamic:
                index = program.literal("index", "mov.r", slot)
            program.op(_RESULT, "vinsert.32.r", mask, index, result, copy=("r29",))
    else:
        shifted = program.op("shifted", "lshl.r", word, lane)
        program.op(_RESULT, "and.r", shifted, one)
    return DescriptorRule(source_op=operation, guards=guards, emit=program.emits)


def _shift_mask_words(program, words, count, down, up):
    # A negative LSHL shifts right. Each output combines the upper
    # bits of one word with the low bits of its successor.
    for index in range(count):
        word = program.op(f"lower_{index}", "lshl.r", words[index], down)
        if index + 1 < len(words):
            carry = program.op(f"carry_{index}", "lshl.r", words[index + 1], up)
            word = program.op(f"merged_{index}", "or.r", word, carry)
        yield word


def _predicate_slices(descriptor):
    """Keep bit i as the decision for lane i across native packet widths."""
    word, pair, packed = _mask(1, 32), _mask(33, 64), _mask(65, 128)
    source = ValueRef.operand("source")

    def rule(shape, result, first, last, program, *, multiple=1):
        guards = static_slice_guards(shape, result, first, last)
        if multiple > 1:
            guards += (Guard.i64_array_element_multiple("static_offsets", 0, multiple),)
        return DescriptorRule(
            source_op=vector.vector_slice, guards=guards, emit=program.emits
        )

    def extract(program, source, bits, lane):
        # VEXTRACT.64 writes an R pair directly. Narrower results must
        # be addressable in the comparison subset of scalar registers.
        result = _RESULT if bits == 64 else ValueRef.temporary("extracted")
        program.emits.append(
            extract_immediate(
                descriptor(f"vextract.{bits}"), source, lane, result=result
            )
        )
        if bits != 64:
            program.emits.append(EmitRegisterCopy(result, _RESULT))

    def shift_to(bit):
        return AttrProject.i64_array_literal_minus_element(
            "static_offsets", element=0, literal=bit
        )

    for shape in (word, pair, packed):
        yield register_slice(shape, shape, 0)
    for part in range(2):
        yield register_slice(pair, word, 32 * part, unit=part)

    # Project a native packet directly from X. The two middle words
    # of the packed mask straddle two VEXTRACT.64 positions.
    for bits in (64, 32, 16, 8):
        result = pair if bits == 64 else _mask(1, bits)
        lane = AttrProject.i64_array_element_quotient(
            "static_offsets", element=0, divisor=bits
        )
        program = LaneProgram(descriptor)
        extract(program, source, bits, lane)
        yield rule(packed, result, 0, 128 - bits, program, multiple=bits)
    program = LaneProgram(descriptor)
    _emit_mask(program, [_mask_word(program, source, 4, i) for i in (1, 2)])
    yield rule(packed, pair, 32, 32, program)

    # VSHIFT addresses bytes. Other byte-aligned windows can stay in
    # X even when they cross three or four words.
    for result, bits in ((packed, 128), (pair, 64), (word, 32)):
        program = LaneProgram(descriptor)
        offset = program.literal(
            "offset",
            "mov.r",
            AttrProject.i64_array_element_quotient(
                "static_offsets", element=0, divisor=8
            ),
        )
        window = program.op(
            _RESULT if bits == 128 else "window", "vshift.x", source, source, offset
        )
        if bits < 128:
            extract(program, window, bits, 0)
        yield rule(packed, result, 8, 128 - result.minimum_lanes, program, multiple=8)

    for shape, capacity in ((word, 1), (pair, 2), (packed, 4)):
        for start in range(capacity):
            base = start * 32
            remaining = capacity - start

            # Up to 16 bits starting at offsets 1..16 fit in one word.
            # This includes splitting a comparison for two i64 packets.
            if remaining > 1:
                program = LaneProgram(descriptor)
                value = _mask_word(program, source, capacity, start)
                down = program.literal("down", "mov.r", shift_to(base))
                _emit_mask(program, [program.op("shifted", "lshl.r", value, down)])
                yield rule(shape, _mask(1, 16), base + 1, base + 16, program)
            for count in range(1, remaining + 1):
                program = LaneProgram(descriptor)
                words = [
                    _mask_word(program, source, capacity, start + i)
                    for i in range(min(count + 1, remaining))
                ]
                down = program.literal("down", "mov.r", shift_to(base))
                up = (
                    program.literal("up", "mov.r", shift_to(base + 32))
                    if len(words) > 1
                    else None
                )
                result = list(_shift_mask_words(program, words, count, down, up))
                _emit_mask(program, result)
                yield rule(shape, _mask_extent(count), base + 1, base + 31, program)


def _predicate_concats(descriptor):
    left = ValueRef.operand("inputs", element=0)
    right = ValueRef.operand("inputs", element=1)
    # Two i64 packets produce 16 decisions each. Clear the inactive
    # left bits with an unsigned halfword extension.
    program = LaneProgram(descriptor)
    low = program.op("low", "extend.u16", left, copy=("s0",))
    shift = program.literal("shift", "mov.r", 16)
    high = program.op("high", "lshl.r", right, shift, copy=("s0",))
    _emit_mask(program, [program.op("combined", "or.r", low, high)])
    yield DescriptorRule(
        source_op=vector.vector_concat,
        guards=concat_guards(_mask(16, 16), _mask(17, 32)),
        emit=program.emits,
    )

    # A full left word joins directly to the next word. A full left pair
    # stays intact when extending into the vector bank.
    for left_count in range(1, 4):
        boundary = 32 * left_count
        for right_count in range(1, 5 - left_count):
            program = LaneProgram(descriptor)
            count = left_count + right_count
            if count == 2:
                program.emits.append(
                    EmitRegisterConcat(sources=(left, right), result=_RESULT)
                )
            elif left_count == 2:
                high = _mask_word(program, right, 1, 0) if right_count == 1 else right
                _join_mask_halves(program, left, high, 32 * right_count)
            else:
                words = [
                    _mask_word(program, source, size, index)
                    for source, size in ((left, left_count), (right, right_count))
                    for index in range(size)
                ]
                _emit_mask(program, words)
            yield DescriptorRule(
                source_op=vector.vector_concat,
                guards=concat_guards(_mask(boundary, boundary), _mask_extent(count)),
                emit=program.emits,
            )

    # A partial left word shares space with the first right word. All
    # subsequent words use the same pair of complementary shifts.
    for count in range(1, 5):
        for left_count in range(1, count + 1):
            base = 32 * (left_count - 1)
            tail = count - left_count
            # Sharing the boundary consumes at most one right word. The
            # right operand covers the tail alone or one additional word.
            for right_count in range(max(1, tail), tail + 2):
                program = LaneProgram(descriptor)
                prefix = [
                    _mask_word(program, left, left_count, i) for i in range(left_count)
                ]
                suffix = [
                    _mask_word(program, right, right_count, i)
                    for i in range(right_count)
                ]
                mask = program.literal(
                    "mask",
                    "mov.r.long",
                    ValueTypeProject.static_dim_low_bits_mask(left, addend=-base),
                )
                up = program.literal(
                    "up",
                    "mov.r",
                    ValueTypeProject.static_dim_scaled(left, scale=1, addend=-base),
                )
                head = program.op("masked", "and.r", prefix[-1], mask)
                carry = program.op("shifted", "lshl.r", suffix[0], up)
                prefix[-1] = program.op("boundary", "or.r", head, carry)
                if tail:
                    down = program.literal(
                        "down",
                        "mov.r",
                        ValueTypeProject.static_dim_scaled(
                            left, scale=1, addend=-base - 32
                        ),
                    )
                    prefix.extend(_shift_mask_words(program, suffix, tail, down, up))
                _emit_mask(program, prefix)
                yield DescriptorRule(
                    source_op=vector.vector_concat,
                    guards=concat_guards(
                        _mask(base + 1, base + 31),
                        _mask_extent(count),
                        _mask_extent(right_count),
                    ),
                    emit=program.emits,
                )


def _accumulator_views(descriptor):
    """A 64-word DM transfers one CM half at a time through a Y pair."""
    elements = ("i32", "f32")
    yield from _broadcasts(descriptor, 32, elements, True, 64, 64, accumulator=True)
    yield bitcast_alias(
        Vector(elements, minimum_static_elements=64, maximum_static_elements=64)
    )
    accumulator = Vector(elements, lanes=64)
    pair = Vector(elements, minimum_lanes=17, maximum_lanes=32)
    single = Vector("i32", minimum_lanes=1, maximum_lanes=16)
    prefix = Vector("f32", minimum_lanes=1, maximum_lanes=16)
    source = ValueRef.operand("source")
    halves = tuple(ValueRef.temporary(name) for name in ("low", "high"))
    for half, move in enumerate(("vmov.dm.low", "vmov.dm.high")):
        start = 32 * half
        read = descriptor(move)
        for shape in (pair, prefix):
            yield DescriptorRule(
                source_op=vector.vector_slice,
                guards=static_slice_guards(accumulator, shape, start, start),
                emit=(register_op(read, _RESULT, source),),
            )
        # Short F32 packets use the low X of a Y pair.
        upper = ValueRef.temporary("upper")
        yield DescriptorRule(
            source_op=vector.vector_slice,
            guards=static_slice_guards(accumulator, prefix, start + 16, start + 16),
            emit=(
                register_op(read, halves[half], source),
                EmitRegisterSlice(halves[half], upper, unit_offset=1, unit_count=1),
                register_op(descriptor("vmov.y.low"), _RESULT, upper),
            ),
        )
        for unit in range(2):
            lane = start + 16 * unit
            yield DescriptorRule(
                source_op=vector.vector_slice,
                guards=static_slice_guards(accumulator, single, lane, lane),
                emit=(
                    register_op(read, halves[half], source),
                    EmitRegisterSlice(halves[half], _RESULT, unit_offset=unit),
                ),
            )
    write = descriptor("vmov.y")
    yield DescriptorRule(
        source_op=vector.vector_concat,
        guards=concat_guards(Vector(elements, lanes=32), accumulator),
        emit=(
            register_op(write, halves[0], ValueRef.operand("inputs", element=0)),
            register_op(write, halves[1], ValueRef.operand("inputs", element=1)),
            EmitRegisterConcat(sources=halves, result=_RESULT),
        ),
    )


def _predicate_transfer(descriptor, source, width, bank, *, pack):
    """Move the ordered predicate payload between Rcmp/Rpair and X/Y."""
    word = ValueRef.temporary("word")
    if pack:
        broadcast = descriptor(f"vbroadcast.{width}.{bank}")
        if width == 32:
            return (
                EmitRegisterCopy(source, word, result_type=Scalar("i32")),
                register_op(broadcast, _RESULT, word),
            )
        return (register_op(broadcast, _RESULT, source),)

    prefix = ()
    if bank == "y":
        low = ValueRef.temporary("low")
        prefix = (EmitRegisterSlice(source, low, unit_count=1),)
        source = low
    extract = descriptor(f"vextract.{width}")
    if width == 32:
        return (
            *prefix,
            extract_immediate(extract, source, 0, result=word),
            EmitRegisterCopy(word, _RESULT),
        )
    return (*prefix, extract_immediate(extract, source, 0))


def _predicate_views(descriptor, elements):
    """One-bit fields and bitcasts share the mask's native bit order."""
    ordinary = Vector(
        tuple(element for element in elements if element != "f32"),
        minimum_static_elements=1,
        maximum_static_elements=16,
    )
    floating = Vector("f32", minimum_static_elements=1, maximum_static_elements=4)
    source = ValueRef.operand("input")
    for width, first in ((32, 1), (64, 33), (128, 65)):
        mask = Vector(
            "i1", minimum_static_elements=first, maximum_static_elements=width
        )
        # Rcmp carries the first 32 predicate bits. Bits 33 through 64 need
        # two R units. Longer masks already reside in the low bits of X.
        if width == 128:
            yield bitcast_alias(mask, ordinary)
            yield bitcast_alias(ordinary, mask)
            yield bitcast_transfer(
                mask, floating, register_op(descriptor("vmov.y.low"), _RESULT, source)
            )
            yield bitcast_transfer(
                floating, mask, EmitRegisterSlice(source, _RESULT, unit_offset=0)
            )
        else:
            for payload, bank in ((ordinary, "x"), (floating, "y")):
                for pack in (True, False):
                    src, dst = (mask, payload) if pack else (payload, mask)
                    yield bitcast_transfer(
                        src,
                        dst,
                        *_predicate_transfer(
                            descriptor, source, width, bank, pack=pack
                        ),
                    )

        # With i1 lanes the verifier already requires one bit per field.
        # Signed and unsigned unpacking therefore need no extension.
        for op in (
            vector.vector_bitpack,
            vector.vector_bitunpacku,
            vector.vector_bitunpacks,
        ):
            pack = op is vector.vector_bitpack
            src, dst = (mask, ordinary) if pack else (ordinary, mask)
            guards = (Guard.value_type("source", src), Guard.value_type("result", dst))
            bits = ValueRef.operand("source")
            if width == 128:
                yield ValueAliasRule(
                    source_op=op, source=bits, result=_RESULT, guards=guards
                )
            else:
                yield DescriptorRule(
                    source_op=op,
                    guards=guards,
                    emit=_predicate_transfer(descriptor, bits, width, "x", pack=pack),
                )


def _packed_bitcasts(descriptor, payloads):
    elements = tuple(element for _, group in payloads for element in group)
    yield from _predicate_views(descriptor, elements)
    destination = Vector(
        elements, minimum_static_elements=1, maximum_static_elements=128
    )
    # Only request a register mapping for source values that fit in X or Y.
    # The verified bit count bounds the destination too. Equal X unit counts
    # then imply the same ordered payload, including partial packets.
    for element_bytes, group in payloads:
        yield bitcast_alias(
            Vector(
                group,
                minimum_static_elements=1,
                maximum_static_elements=128 // element_bytes,
            ),
            destination,
            bank="aie4.x",
        )

    # Short F32 values occupy the low X of a Y pair. All other packed
    # elements covering those same bits use a single X.
    prefix = Vector("f32", minimum_static_elements=1, maximum_static_elements=16)
    single = Vector(
        tuple(element for element in elements if element != "f32"),
        minimum_static_elements=1,
        maximum_static_elements=64,
    )
    source = ValueRef.operand("input")
    yield DescriptorRule(
        source_op=vector.vector_bitcast,
        guards=(Guard.value_type("input", prefix), Guard.value_type("result", single)),
        emit=(EmitRegisterSlice(source, _RESULT, unit_offset=0),),
    )
    widen = descriptor("vmov.y.low")
    yield DescriptorRule(
        source_op=vector.vector_bitcast,
        descriptor=widen,
        guards=(Guard.value_type("input", single), Guard.value_type("result", prefix)),
        emit=(register_op(widen, _RESULT, source),),
    )


def lane_rules(descriptor, payloads):
    ordinary = VectorViews(descriptor("mov.r"), descriptor("vshift.x"))
    paired = VectorViews(
        ordinary.literal,
        ordinary.shift,
        PairPrefix(descriptor("vmov.y.low"), descriptor("vshift.y.low")),
    )
    yield from _packed_bitcasts(descriptor, payloads)
    yield from _bitpacks(descriptor)
    yield from _bitunpacks(descriptor)
    yield from three_byte_fields(
        short=descriptor("mov.r"),
        word=descriptor("mov.r.long"),
        shift=descriptor("vshift.x"),
        select=descriptor("vsel.32.x"),
        broadcast=descriptor("vbroadcast.32.x"),
        bitwise_and=descriptor("vband.x"),
        subtract=descriptor("vsub.32.x"),
    )
    for source_bits, result_bits in combinations((8, 16, 32, 64), 2):
        for pair in (False, True):
            yield _integer_narrowing(descriptor, result_bits, source_bits, pair)
        for signed, pair in product((False, True), repeat=2):
            yield _integer_extension(descriptor, source_bits, result_bits, signed, pair)
    yield from _word_products(descriptor)
    for bits, left, right in product((8, 4), (False, True), (False, True)):
        yield from dot_accumulator_rules(
            _packed_integer_dot(descriptor, bits, left, right, narrow=False)
        )
        if bits == 4:
            yield from dot_accumulator_rules(
                _packed_integer_dot(descriptor, bits, left, right, narrow=True)
            )
    for size, elements in payloads:
        width = 8 * size
        lanes = 512 // width
        paired_stream = "f32" in elements
        packets = paired if paired_stream else ordinary
        suffix = ".y.low" if paired_stream else ""
        yield table_broadcast_rule(
            descriptor(f"vextbcst.{width}{suffix}"), elements, lanes
        )
        yield from packets.slices(elements, size, 2 * lanes)
        yield from packets.dynamic_slices(
            elements,
            size,
            2 * lanes,
            scale=descriptor("lshl.r"),
            bitwise_and=descriptor("and.r"),
        )
        yield from packets.concats(elements, size, 2 * lanes)
        views = (
            ((True, 1, 2 * lanes),)
            if paired_stream
            else ((False, 1, lanes), (True, lanes + 1, 2 * lanes))
        )
        for pair, first, last in views:
            yield from _broadcasts(descriptor, width, elements, pair, first, last)
        immediate = descriptor(f"vextract.{width}")
        register = descriptor(f"vextract.{width}.r")
        # One scalar mask addresses all 32 words of Y. Finer updates
        # use the indexed insert in each X and preserve its other lanes.
        pair_insert = (
            WordMaskInsert(
                descriptor(f"vbroadcast.{width}.y"),
                descriptor("add.r"),
                descriptor("lshl.r"),
                descriptor("vsel.32.y"),
            )
            if width >= 32
            else PairLaneInsert(register, descriptor("and.r"), descriptor("sel.nez"))
        )
        for pair, first, last in (
            (paired_stream, 1, lanes),
            (True, lanes + 1, 2 * lanes),
        ):
            yield from view_inserts(
                Scalar(elements),
                Vector(elements, minimum_lanes=first, maximum_lanes=last),
                lanes,
                descriptor(f"vinsert.{width}.zero"),
                descriptor(f"vinsert.{width}.r"),
                descriptor("mov.r"),
                pair=pair_insert if pair else None,
                low_view=paired_stream and last == lanes,
            )
        yield from view_extracts(
            Vector(elements, minimum_lanes=1, maximum_lanes=lanes),
            Scalar(elements),
            lanes,
            immediate,
            register,
            low_view=paired_stream,
        )
        yield from pair_extracts(
            Vector(elements, minimum_lanes=lanes + 1, maximum_lanes=lanes * 2),
            Scalar(elements),
            lanes,
            immediate,
            register,
            move=descriptor("mov.r"),
            bitwise_and=descriptor("and.r"),
            select=descriptor("sel.nez"),
        )
    for element in ("bf16", "f16"):
        yield from _casts(descriptor, element)
    for wide in ("bf16", "f16", "f32"):
        for narrow in ("f8E4M3", "f8E5M2"):
            yield from _float8_narrowings(descriptor, wide, narrow)
            for may_be_nan in (False, True):
                yield _float8_widening(descriptor, narrow, wide, may_be_nan=may_be_nan)
    for first, last in ((1, 16), (17, 32)):
        yield _frexp(descriptor, first, last, normalize=False)
        yield _frexp(descriptor, first, last, normalize=True)
    for sign in ("signed", "unsigned"):
        yield from _float_to_integer(descriptor, sign)
        for element, first, last in (
            ("i8", 1, 32),
            ("i16", 1, 32),
            ("i32", 1, 16),
            ("i32", 17, 32),
        ):
            yield _integer_to_float(descriptor, element, sign, first, last)
    yield from _accumulator_views(descriptor)
    for operation in (vector.vector_insert, vector.vector_extract):
        for first, last in ((1, 32), (33, 64), (65, 128)):
            for slot in (*range(last // 32), None):
                yield _predicate_lane(descriptor, operation, first, last, slot)
    yield from _predicate_slices(descriptor)
    yield from _predicate_concats(descriptor)
