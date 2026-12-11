# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 operations on lanes in one X register or an aligned Y pair."""

from loom.dialect.scalar import conversion as scalar
from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.arch.amd.xdna.aie.lanes import (
    extract_immediate,
    pair_extracts,
    view_extracts,
)
from loom.target.arch.amd.xdna.aie.vector_views import PairPrefix, VectorViews
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    ValueProject,
    ValueRef,
    Vector,
)

_RESULT = ValueRef.result("result")

# T{width}_2x{lanes} and T{width}_{lanes}x2 transpose two X views.
# Each low selector is immediately followed by its high selector.
_TRANSPOSE = {8: (98, 28), 16: (82, 26), 32: (66, 24), 64: (50, 22)}


def transpose_selectors(width: int, *, join: bool) -> tuple[int, int]:
    pack, split = _TRANSPOSE[width]
    low = pack if join else split
    return low, low + 1


def _broadcasts(descriptor, width, elements, pair, first, last):
    bank = "y" if pair else "x"
    broadcast = descriptor(f"vbroadcast.{width}.{bank}")

    def shape(types):
        return Guard.value_type(
            "result",
            Vector(types, minimum_static_elements=first, maximum_static_elements=last),
        )

    yield DescriptorRule(
        source_op=vector.vector_splat,
        descriptor=broadcast,
        guards=(shape(elements),),
        emit=(register_op(broadcast, _RESULT, ValueRef.operand("scalar")),),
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
                register_op(broadcast, _RESULT, bits),
            ),
        )


def _interleave(descriptor, width, elements, *, join, wide, paired_stream):
    # Each stream fits in X. For a wide interleave, two shuffles
    # select consecutive halves of the packed pair. Splitting the pair
    # uses the inverse 2-column transpose, one shuffle per stream.
    lanes = 512 // width
    stream = Vector(
        elements,
        minimum_lanes=lanes // 2 + 1 if wide else 1,
        maximum_lanes=lanes if wide else lanes // 2,
    )
    selectors = transpose_selectors(width, join=join)
    setup = []

    def half(field, offset=0):
        source = ValueRef.operand(field)
        if not paired_stream and (join or not wide):
            return source
        result = ValueRef.temporary(f"{field}_{offset}")
        setup.append(
            EmitRegisterSlice(source, result, unit_offset=offset, unit_count=1)
        )
        return result

    if join:
        sources = half("even"), half("odd")
        outputs = (
            (ValueRef.temporary("low"), ValueRef.temporary("high"))
            if wide
            else (_RESULT,)
        )
    else:
        low = half("source")
        sources = low, half("source", 1) if wide else low
        outputs = ValueRef.result("even"), ValueRef.result("odd")
    op = descriptor(
        "vshuffle.y.low" if paired_stream and not (join and wide) else "vshuffle.x"
    )
    for i, output in enumerate(outputs):
        control = ValueRef.temporary(f"control_{i}")
        setup.append(constant(descriptor("mov.rv8"), control, selectors[i]))
        setup.append(register_op(op, output, *sources, control))
    if join and wide:
        setup.append(EmitRegisterConcat(sources=outputs, result=_RESULT))
    return DescriptorRule(
        source_op=vector.vector_interleave if join else vector.vector_deinterleave,
        descriptor=op,
        guards=(Guard.value_type("even", stream), Guard.i64_range("axis", 0, 0)),
        emit=tuple(setup),
    )


def _control(descriptor, name, value):
    return EmitDescriptorOp(
        descriptor=descriptor(f"mov.{name}"),
        results={"dst": ValueRef.temporary(name)},
        result_types={"dst": DescriptorResultType()},
        immediates={"src": value},
        form=DescriptorEmitForm.CONST,
    )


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


def lane_rules(descriptor, payloads):
    ordinary = VectorViews(descriptor("mov.r"), descriptor("vshift.x"))
    paired = VectorViews(
        ordinary.literal,
        ordinary.shift,
        PairPrefix(descriptor("vmov.y.low"), descriptor("vshift.y.low")),
    )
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
        for wide in (False, True):
            for join in (True, False):
                yield _interleave(
                    descriptor,
                    width,
                    elements,
                    join=join,
                    wide=wide,
                    paired_stream=paired_stream,
                )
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
