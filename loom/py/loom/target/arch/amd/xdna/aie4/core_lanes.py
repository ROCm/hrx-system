# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 operations on X and Y lanes and transfers to the accumulator bank."""

from loom.dialect.scalar import conversion as scalar
from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.arch.amd.xdna.aie.lanes import (
    PairLaneInsert,
    extract_immediate,
    pair_extracts,
    view_extracts,
    view_inserts,
)
from loom.target.arch.amd.xdna.aie.vector_views import (
    PairPrefix,
    VectorViews,
    bitcast_alias,
    concat_guards,
    static_slice_guards,
)
from loom.target.contracts import (
    DescriptorRule,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    ValueProject,
    ValueRef,
    Vector,
)

_RESULT = ValueRef.result("result")

# T16_32x2_lo/hi collect the even and odd halfwords of two X registers.
HALFWORD_UNZIP = (26, 27)

# Signed X and the 16x16 B-mode select 32 word additions.
_WORD_ADD_MODE = (1 << 9) | (1 << 3)


def packed_halves(field, wide, emits):
    """Reads consecutive X units, repeating a short input on both ports."""
    source = ValueRef.operand(field)
    if not wide:
        return source, source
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
        if integer:
            guard = Guard.value_exact_i64("result")
            literal = ValueProject.exact_i64_i32_word("result", word_index=0)
        else:
            guard = Guard.value_exact_float("result")
            literal = (
                ValueProject.float_as_f32_i32("result")
                if width == 32
                else ValueProject.float_bits("result")
            )
        yield DescriptorRule(
            source_op=vector.vector_splati if integer else vector.vector_splatf,
            descriptor=broadcast,
            guards=(shape(types), guard),
            emit=(
                constant(descriptor("mov.r.long"), bits, literal),
                *emit(bits),
            ),
        )


def _control(descriptor, name, value):
    return constant(descriptor(f"mov.{name}"), ValueRef.temporary(name), value)


def _narrowings(descriptor, element, source, result):
    rnd = _control(descriptor, "rnd", 12)  # Convergent even.
    conv = descriptor(f"vfptrunc.{element}")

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
    srs = descriptor("vsrs.2x")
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
            register_op(descriptor("vbor.x"), result, fp, bits),
        ),
    )


def _casts(descriptor, element):
    for packet in (False, True):
        single = Scalar("f32")
        half = Scalar(element)
        if packet:
            single = Vector(
                "f32", minimum_static_elements=1, maximum_static_elements=32
            )
            half = Vector(
                element, minimum_static_elements=1, maximum_static_elements=32
            )
        source = ValueRef.operand("input")
        guards = (Guard.value_type("input", half), Guard.value_type("result", single))
        op = descriptor(f"vextf.{element}")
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
        for op, conditions, emit in _narrowings(descriptor, element, source, result):
            yield DescriptorRule(
                source_op=vector.vector_fptrunc if packet else scalar.scalar_fptrunc,
                descriptor=op,
                guards=guards + conditions,
                emit=before + emit + after,
            )


def _integer_to_float(descriptor, element, sign, first, last):
    """Converts up to 32 integer lanes with one final F32 rounding."""
    emits = [_control(descriptor, "ups", 0)]  # Widen to 32 bits.

    def literal(name, move, value):
        result = ValueRef.temporary(name)
        emits.append(constant(descriptor(move), result, value))
        return result

    shift = literal("shift", "mov.s", 0)
    integer = literal("integer_mode", "mov.rv8", _WORD_ADD_MODE)
    floating = literal("floating_mode", "mov.rv8", 0)

    def place(name, source, kind, bias):
        # Both the unshifted integer and the biased bits fit in i32
        # regardless of the incoming saturation modes.
        factor = 4 if element == "i8" else 2
        unpack = descriptor(f"vups.{factor}x.{kind}")
        wide = ValueRef.temporary(f"{name}_wide")
        biased = ValueRef.temporary(f"{name}_biased")
        emits.extend(
            (
                register_op(unpack, wide, source, shift, ValueRef.temporary("ups")),
                register_op(descriptor("vadd.i32.r"), biased, wide, bias, integer),
            )
        )
        return biased

    subtract = descriptor("vsub.f32.r")
    if element != "i32":
        # The interior mantissa keeps both signs in the unit-spaced binade.
        bias = literal("bias", "mov.rs8.long", 0x4B010000)
        value = place("input", ValueRef.operand("input"), sign, bias)
        emits.append(register_op(subtract, _RESULT, value, bias, floating))
    else:
        # Put the high half at spacing 2^16 and the unsigned low half at
        # spacing 1. Absorb the low bias (2^23) into the high subtraction
        # as 128 high units. The subtraction is exact. The final addition
        # rounds the original integer once, including midpoint ties.
        parts = packed_halves("input", first > 16, emits)
        halves = []
        for name, mode in zip(("low", "high"), HALFWORD_UNZIP, strict=True):
            selector = literal(f"{name}_control", "mov.rv8", mode)
            half = ValueRef.temporary(name)
            emits.append(register_op(descriptor("vshuffle.x"), half, *parts, selector))
            halves.append(half)
        high_bias = literal("high_bias", "mov.rs8.long", 0x53010000)
        high = place("high", halves[1], sign, high_bias)
        bias = literal("bias", "mov.rs8.long", 0x53010080)
        coarse = ValueRef.temporary("coarse")
        emits.append(register_op(subtract, coarse, high, bias, floating))
        low_bias = literal("low_bias", "mov.rs8.long", 0x4B000000)
        low = place("low", halves[0], "unsigned", low_bias)
        emits.append(
            register_op(descriptor("vadd.f32"), _RESULT, coarse, low, floating)
        )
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


def _frexp(descriptor, first, last):
    """Decomposes F32 without lane-wise leading zero counts or shifts."""
    emits = []
    # F32 always occupies a Y pair. For up to 16 lanes keep the integer
    # temporaries in single X registers, as required by the exponent result.
    bank = "x" if last <= 16 else "y"

    def literal(name, move, bits):
        result = ValueRef.temporary(name)
        emits.append(constant(descriptor(move), result, bits))
        return result

    def op(name, instruction, *operands, copy=()):
        result = ValueRef.temporary(name)
        emits.append(
            register_op(descriptor(instruction), result, *operands, copy_operands=copy)
        )
        return result

    def prefix(name, source):
        if bank == "y":
            return source
        result = ValueRef.temporary(name)
        emits.append(EmitRegisterSlice(source, result, unit_count=1))
        return result

    def splat(name, bits):
        (short,) = descriptor("mov.r").immediates
        fits = short.signed_min <= bits <= short.unsigned_max
        move = "mov.r" if fits else "mov.r.long"
        word = literal(f"{name}_word", move, bits)
        return op(name, f"vbroadcast.32.{bank}", word)

    source = prefix("input_words", ValueRef.operand("input"))
    positive = splat("positive", 0x7FFFFFFF)
    mantissa = splat("mantissa", 0x007FFFFF)
    half_word = literal(
        "half_word", "mov.r.long" if bank == "x" else "mov.rs8.long", 0x3F000000
    )
    magnitude = op("magnitude", f"vband.{bank}", source, positive)
    sign = op("sign", f"vbxor.{bank}", source, magnitude)
    tiny = op("tiny", f"vge.u32.{bank}", mantissa, magnitude)
    zero = op("zero", f"veqz.32.{bank}", magnitude)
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
    normalized = op("normalized", f"vsel.32.{bank}", magnitude, difference, tiny)
    digits = op("digits", f"vband.{bank}", normalized, mantissa)
    if bank == "x":
        payload = op("payload", "vbor.x", digits, half)
    else:
        payload = op("payload", "vadd.i32.r", digits, half_word, signed)
    fraction = op("fraction", f"vbor.{bank}", sign, payload)
    result = ValueRef.result("fraction")
    final = ValueRef.temporary("fraction_words") if bank == "x" else result
    emits.append(
        register_op(
            descriptor(f"vsel.32.{bank}"),
            final,
            fraction,
            source,
            bypass,
            copy_operands=("sel",),
        )
    )
    if bank == "x":
        emits.append(register_op(descriptor("vmov.y.low"), result, final))

    # Clear the fraction bits and double to put the exponent in the
    # top byte. The neighboring bytes rotated into each word are zero.
    exponent_field = op("exponent_field", f"vbxor.{bank}", normalized, digits)
    doubled = op("doubled", f"vadd.32.{bank}", exponent_field, exponent_field)
    distance = literal("distance", "mov.r", 3)
    if bank == "x":
        encoded = op("encoded", "vshift.x", doubled, doubled, distance)
    else:
        parts = []
        for index in range(2):
            part = ValueRef.temporary(f"words_{index}")
            emits.append(
                EmitRegisterSlice(doubled, part, unit_offset=index, unit_count=1)
            )
            parts.append(op(f"bytes_{index}", "vshift.x", part, part, distance))
        encoded = ValueRef.temporary("encoded")
        emits.append(
            EmitRegisterConcat(sources=tuple(parts), result=encoded, unit_count=2)
        )
    # frexp puts the fraction in [0.5, 1) at encoded exponent 126.
    # Undo the extra factor of 2^125 for the normalized subnormal.
    if bank == "x":
        base = encoded
        normal_bias = splat("normal_bias", 126)
        tiny_bias = splat("tiny_bias", 126 + 125)
    else:
        # Write e - b as 2e - (e + b). Scalar additions avoid two more
        # Y broadcasts. Their nonnegative operands and results fit in
        # signed words regardless of the incoming saturation mode.
        normal = literal("normal", "mov.rs8.long", 126)
        subnormal = literal("subnormal", "mov.rs8.long", 126 + 125)
        normal_bias = op("normal_bias", "vadd.i32.r", encoded, normal, signed)
        tiny_bias = op("tiny_bias", "vadd.i32.r", encoded, subnormal, signed)
        base = op("base", "vadd.32.y", encoded, encoded)
    bias = op("bias", f"vsel.32.{bank}", normal_bias, tiny_bias, tiny)
    # Bypassed lanes subtract the base from itself for exponent zero.
    adjust = op("adjust", f"vsel.32.{bank}", bias, base, bypass, copy=("sel",))
    subtract = descriptor(f"vsub.32.{bank}")
    emits.append(register_op(subtract, ValueRef.result("exponent"), base, adjust))
    return DescriptorRule(
        source_op=vector.vector_frexpf,
        descriptor=subtract,
        guards=(
            Guard.value_type(
                "input",
                Vector(
                    "f32", minimum_static_elements=first, maximum_static_elements=last
                ),
            ),
        ),
        emit=tuple(emits),
    )


def _accumulator_views(descriptor):
    """A 64-word DM transfers one CM half at a time through a Y pair."""
    yield from _broadcasts(descriptor, 32, ("i32",), True, 64, 64, accumulator=True)
    yield bitcast_alias(
        Vector("i32", minimum_static_elements=64, maximum_static_elements=64)
    )
    accumulator = Vector("i32", lanes=64)
    pair = Vector("i32", minimum_lanes=17, maximum_lanes=32)
    single = Vector("i32", minimum_lanes=1, maximum_lanes=16)
    source = ValueRef.operand("source")
    halves = tuple(ValueRef.temporary(name) for name in ("low", "high"))
    for half, move in enumerate(("vmov.dm.low", "vmov.dm.high")):
        start = 32 * half
        read = descriptor(move)
        yield DescriptorRule(
            source_op=vector.vector_slice,
            guards=static_slice_guards(accumulator, pair, start, start),
            emit=(register_op(read, _RESULT, source),),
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
        guards=concat_guards(Vector("i32", lanes=32), accumulator),
        emit=(
            register_op(write, halves[0], ValueRef.operand("inputs", element=0)),
            register_op(write, halves[1], ValueRef.operand("inputs", element=1)),
            EmitRegisterConcat(sources=halves, result=_RESULT),
        ),
    )


def _packed_bitcasts(descriptor, payloads):
    elements = tuple(element for _, group in payloads for element in group)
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
    for size, elements in payloads:
        width = 8 * size
        lanes = 512 // width
        paired_stream = "f32" in elements
        packets = paired if paired_stream else ordinary
        yield from packets.slices(elements, size, 2 * lanes)
        yield from packets.dynamic_slices(
            elements,
            size,
            2 * lanes,
            scale=descriptor("lshl.r"),
            bitwise_and=descriptor("and.r"),
        )
        yield from packets.concats(elements, size, 2 * lanes)
        if width > 32:
            # Scalar payloads occupy one R register.
            continue
        views = (
            ((True, 1, 2 * lanes),)
            if paired_stream
            else ((False, 1, lanes), (True, lanes + 1, 2 * lanes))
        )
        for pair, first, last in views:
            yield from _broadcasts(descriptor, width, elements, pair, first, last)
        immediate = descriptor(f"vextract.{width}")
        register = descriptor(f"vextract.{width}.r")
        pair_insert = PairLaneInsert(
            register, descriptor("and.r"), descriptor("sel.nez")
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
    yield _frexp(descriptor, 1, 16)
    yield _frexp(descriptor, 17, 32)
    for sign in ("signed", "unsigned"):
        for element, first, last in (
            ("i8", 1, 32),
            ("i16", 1, 32),
            ("i32", 1, 16),
            ("i32", 17, 32),
        ):
            yield _integer_to_float(descriptor, element, sign, first, last)
    yield from _accumulator_views(descriptor)
