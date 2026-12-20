# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Builds single-rounding product and FMA programs for elementwise legalization."""

from functools import partial

from loom.builder import ValueRef
from loom.builders import LoomBuilder
from loom.ir import BF16, F16, F32, F64, I8, I16, I32, I64, Module, ScalarType
from loom.scalar_type import ScalarTypeKind

import loom

_FRACTION_BITS = {
    ScalarType(ScalarTypeKind.F8E4M3): 3,
    ScalarType(ScalarTypeKind.F8E5M2): 2,
    BF16: 7,
    F16: 10,
    F32: 23,
    F64: 52,
}


def _integer_fma(
    builder: LoomBuilder,
    a: ValueRef,
    b: ValueRef,
    c: ValueRef,
    *,
    zero_addend: bool = False,
    widening: bool = False,
) -> ValueRef:
    """Rounds an exact fixed-point sum or an F32 product with a signed zero."""
    element = a.type
    fraction = _FRACTION_BITS[element]
    sign = 1 << (element.bitwidth - 1)
    bias = (sign >> (fraction + 1)) - 1
    finite_only = element.kind == ScalarTypeKind.F8E4M3
    limit = sign - 2 if finite_only else sign - (1 << fraction)
    nan = limit + (1 if finite_only else 1 << (fraction - 1))
    last_exponent = (limit if finite_only else limit - 1) >> fraction
    storage = {8: I8, 16: I16, 32: I32, 64: I64}[element.bitwidth]
    # Two 16-bit limbs share one word for FP8, F16 and BF16.
    limb = max(element.bitwidth, 16)
    split = limb >= 32
    word = I64 if element == F64 else I32
    width = word.bitwidth

    def value(x: ValueRef | int) -> ValueRef:
        if isinstance(x, ValueRef):
            return x
        if x >= 1 << (width - 1):
            x -= 1 << width
        return builder.scalar.constant(value=x, results=[word])

    def binary(op, x, y):
        lhs, rhs = value(x), value(y)
        return op(lhs=lhs, rhs=rhs, results=[lhs.type])

    add = partial(binary, builder.scalar.addi)
    sub = partial(binary, builder.scalar.subi)
    mul = partial(binary, builder.scalar.muli)
    left = partial(binary, builder.scalar.shli)
    right = partial(binary, builder.scalar.shrui)
    signed_right = partial(binary, builder.scalar.shrsi)
    mask = partial(binary, builder.scalar.andi)
    merge = partial(binary, builder.scalar.ori)
    xor = partial(binary, builder.scalar.xori)
    maximum = partial(binary, builder.scalar.maxsi)
    minimum = partial(binary, builder.scalar.minsi)

    def compare(predicate, x, y):
        return builder.scalar.cmpi(predicate=predicate, lhs=value(x), rhs=value(y))

    def select(condition, x, y):
        return builder.scf.select(
            condition=condition,
            true_value=value(x),
            false_value=value(y),
            results=[word],
        )

    def bit(condition):
        return builder.scalar.extui(input=condition, results=[word])

    def nonzero(x):
        return bit(compare("ne", x, 0))

    def discarded(x, shift):
        return nonzero(mask(x, sub(left(1, shift), 1)))

    def decode(x):
        raw = builder.scalar.bitcast(input=x, results=[storage])
        if storage != word:
            raw = builder.scalar.extui(input=raw, results=[word])
        magnitude = mask(raw, sign - 1)
        exponent = maximum(right(magnitude, fraction), 1)
        significand = sub(magnitude, left(sub(exponent, 1), fraction))
        return raw, magnitude, exponent, significand

    def widened_pair(lhs, rhs):
        # Keep the two halves of one 32x32 -> 64 multiply visible to selection.
        a_wide = builder.scalar.extui(input=lhs, results=[I64])
        b_wide = builder.scalar.extui(input=rhs, results=[I64])
        pair = mul(a_wide, b_wide)
        count = builder.scalar.constant(value=32, results=[I64])
        high = builder.scalar.trunci(input=right(pair, count), results=[word])
        low = builder.scalar.trunci(input=pair, results=[word])
        return high, low

    def normalize(top, scale, bits, tail=None):
        # Fixed shifts keep normalization in vector lanes. In a two-word
        # sum, steps 16, 8 and 4 move the leading one to bits 28..31.
        # The remaining shifts can move bit 0 no higher than bit 3, below
        # the F32 halfway bit at 7. Fold the entire low word into bit 0.
        for step in (16, 8, 4, 2, 1):
            if tail is not None and step == 2:
                top = merge(top, nonzero(tail))
                tail = None
            grow = compare("ult" if bits == width else "slt", top, 1 << (bits - step))
            advanced = left(top, step)
            if tail is not None:
                advanced = merge(advanced, right(tail, width - step))
                tail = select(grow, left(tail, step), tail)
            top = select(grow, advanced, top)
            scale = select(grow, sub(scale, step), scale)
        return top, scale

    def rounded_f32(top, scale, guard):
        # Exact zeros are handled separately. In a positive magnitude the
        # lowest one is the only possible halfway bit. If the next higher
        # bit is clear, decrement before rounding half up. For every other
        # shift the decrement crosses no rounding boundary. This implements
        # ties to even without a variable shift to recover discarded bits.
        lowest = mask(top, sub(0, top))
        even = compare("eq", mask(add(lowest, lowest), top), 0)
        adjusted = select(even, sub(top, 1), top)
        # A product can have one extra leading bit. A normalized sum
        # already places the leading bit at the top of the word.
        carry = 0
        exponent = scale
        if fraction + guard + 1 < width:
            carry = right(top, fraction + guard + 1)
            exponent = add(scale, carry)
        down = minimum(maximum(sub(1, scale), carry), width - 1)
        doubled = right(right(adjusted, guard - 1), down)
        rounded = right(add(doubled, 1), 1)
        result = add(left(maximum(sub(exponent, 1), 0), fraction), rounded)
        return select(compare("sgt", exponent, last_exponent), limit, result)

    if zero_addend:
        # Resolve special values up front so neither raw factor is live
        # across the widening multiply. Only an exact zero product takes
        # its sign from both the product and the addend. Rounding a tiny
        # negative product to zero must preserve its sign even if C is +0.
        a_bits = builder.scalar.bitcast(input=a, results=[word])
        b_bits = builder.scalar.bitcast(input=b, results=[word])
        a_mag = mask(a_bits, sign - 1)
        b_mag = mask(b_bits, sign - 1)
        product_sign = mask(xor(a_bits, b_bits), sign)
        small = minimum(a_mag, b_mag)
        large = maximum(a_mag, b_mag)
        c_bits = builder.scalar.bitcast(input=c, results=[word])
        zero = compare("eq", small, 0)
        special = compare("sge", large, limit)
        exceptional = select(zero, nan, merge(product_sign, limit))
        quiet_bit = 1 << (fraction - 1)
        exceptional = select(
            compare("sgt", b_mag, limit), merge(b_bits, quiet_bit), exceptional
        )
        exceptional = select(
            compare("sgt", a_mag, limit), merge(a_bits, quiet_bit), exceptional
        )
        exceptional = select(special, exceptional, mask(product_sign, c_bits))
        exception = merge(zero, special)

        # Only the smaller magnitude needs normalization. If both factors
        # are subnormal, even supplying the larger an implicit one rounds
        # to zero. Fixed shifts move the leading one to bit 23 while
        # adjusting the biased exponent, without per-lane leading-zero counts.
        base = sub(maximum(right(small, fraction), 1), 1)
        small_sig = sub(small, left(base, fraction))
        scale = sub(add(base, right(large, fraction)), bias - 1)
        small_sig, scale = normalize(small_sig, scale, fraction + 1)
        large_sig = merge(mask(large, (1 << fraction) - 1), 1 << fraction)
        high, low = widened_pair(small_sig, large_sig)

        # The leading one is at bit 46 or 47. Keep bits 47..21 and OR
        # discarded bits into the low bit. For a normal result drop two
        # or three bits. For a subnormal, shift to the quantum 2^-149.
        # Past the 27 retained bits the rounded magnitude is always zero.
        top = merge(left(high, 11), right(low, 21))
        sticky = nonzero(mask(low, (1 << 21) - 1))
        top = merge(top, sticky)
        result = rounded_f32(top, scale, 2)
        result = select(exception, exceptional, merge(product_sign, result))
        return builder.scalar.bitcast(input=result, results=[element])

    a_bits, a_mag, a_exp, a_sig = decode(a)
    b_bits, b_mag, b_exp, b_sig = decode(b)
    c_bits, c_mag, c_exp, c_sig = decode(c)
    product_sign = mask(xor(a_bits, b_bits), sign)
    opposite = compare("ne", mask(c_bits, sign), product_sign)
    product_exp = sub(add(a_exp, b_exp), bias + fraction)

    def special_values(ordinary):
        # Without an ordinary result, collect the exceptional encodings
        # before the multiply to shorten the live ranges of all three inputs.
        zero_product = compare("eq", minimum(a_mag, b_mag), 0)
        signed_zero = mask(product_sign, c_bits)
        value = select(compare("eq", c_mag, 0), signed_zero, c_bits)
        if ordinary is not None:
            value = select(zero_product, value, ordinary)
        largest = maximum(a_mag, b_mag)
        if not finite_only:
            infinite_c = compare("eq", c_mag, limit)
            invalid = merge(zero_product, mask(infinite_c, opposite))
            infinite = select(invalid, nan, merge(product_sign, limit))
            infinite_product = compare("eq", largest, limit)
            if ordinary is not None:
                value = select(infinite_c, c_bits, value)
            value = select(infinite_product, infinite, value)
        magnitude = maximum(c_mag, largest)
        result = select(compare("ugt", magnitude, limit), nan, value)
        return result, zero_product, magnitude

    if widening:
        exceptional, zero_product, magnitude = special_values(None)
        exception = merge(zero_product, compare("sge", magnitude, limit))

    # Retain the exact significand product and three low guard bits. Each
    # factor occupies fewer than width-1 bits, so the two cross products
    # and the carry from the low half fit in a single word.
    guarded = left(a_sig, 3)
    if widening:
        product_high, product_low = widened_pair(guarded, b_sig)
        product = product_low
    elif split:
        product = mul(guarded, b_sig)
        half = width // 2
        low_mask = (1 << half) - 1
        a_low, a_high = mask(guarded, low_mask), right(guarded, half)
        b_low, b_high = mask(b_sig, low_mask), right(b_sig, half)
        carry = right(mul(a_low, b_low), half)
        cross = add(mul(a_low, b_high), mul(a_high, b_low))
        product_high = add(mul(a_high, b_high), right(add(cross, carry), half))
        product_low = product
    else:
        product = mul(guarded, b_sig)
        product_high = right(product, limb)
        product_low = mask(product, (1 << limb) - 1)

    # Align at the product quantum throughout the cancellation region. If C
    # starts at least a limb higher, shift the window up one limb and jam
    # discarded product bits into its low bit. Beyond two limbs the product
    # is smaller than a quarter ulp of C even at a binade boundary.
    gap = sub(c_exp, product_exp)
    upper = compare("sge", gap, limb)
    offset = select(upper, sub(gap, limb), gap)
    if widening:
        offset = minimum(offset, width - 1)
        scale = sub(c_exp, offset)
    else:
        up = minimum(maximum(offset, 0), limb - 1)
        down = minimum(maximum(sub(0, gap), 0), limb - 1)
        scale = maximum(product_exp, sub(c_exp, up))
    product = select(upper, merge(product_high, nonzero(product_low)), product)

    # Only a right shift larger than three can lose bits of C. Then at
    # least one factor is normal and C can cancel at most one leading bit.
    # Arithmetic shift rounds a negative contribution down. Setting its low
    # bit on loss therefore rounds to odd for either sign.
    term = left(select(opposite, sub(0, c_sig), c_sig), 3)
    if widening:
        # A left shift of a sign-extended word produces both directions.
        # For negative offsets the high word is the shifted addend and the
        # low word contains exactly the discarded bits.
        below = compare("slt", offset, 0)
        shift = mask(maximum(offset, 1 - width), width - 1)
        lower = left(term, shift)
        higher = signed_right(signed_right(term, 1), sub(width - 1, shift))
        term_low = select(below, merge(higher, nonzero(lower)), lower)
        term_high = select(below, signed_right(term, width - 1), higher)
    else:
        term_low = merge(signed_right(left(term, up), down), discarded(term, down))
    low = add(product, term_low)
    if split:
        # Split complementary shifts so neither can equal the word width.
        if not widening:
            term_high = signed_right(signed_right(term, 1), sub(width - 1, up))
        carry = bit(compare("ult", low, term_low))
        high = add(add(select(upper, 0, product_high), term_high), carry)
        negative = compare("slt", high, 0)
        high = select(negative, sub(sub(0, high), nonzero(low)), high)
        low = select(negative, sub(0, low), low)
        has_high = compare("ne", high, 0)
        scale = select(has_high, add(scale, width), scale)
        top = select(has_high, high, low)
        tail = select(has_high, low, 0)
    else:
        negative = compare("slt", low, 0)
        top = select(negative, sub(0, low), low)

    # Normalize into one word, retaining a sticky bit below the rounding
    # position even when the result uses the minimum subnormal quantum.
    if widening:
        # Zero factors were resolved above. Exact cancellation of two
        # nonzero terms gives +0. Carry a single word of sign or exceptional
        # result bits, plus a mask, through normalization and rounding.
        cancelled = compare("eq", top, 0)
        sum_sign = select(negative, xor(product_sign, sign), product_sign)
        result_bits = select(exception, exceptional, select(cancelled, 0, sum_sign))
        resolved = merge(exception, cancelled)
        head, scale = normalize(top, scale, width, tail)
        result = rounded_f32(
            head, add(scale, width - 4 - fraction), width - 1 - fraction
        )
        result = merge(result_bits, select(resolved, 0, result))
        return builder.scalar.bitcast(input=result, results=[element])

    lead = builder.scalar.ctlzi(input=merge(top, 1), results=[word])
    head = left(top, lead)
    if split:
        extra = right(right(tail, 1), sub(width - 1, lead))
        head = merge(head, merge(extra, nonzero(left(tail, lead))))
    exponent = add(sub(scale, lead), width - 4 - fraction)
    down = minimum(maximum(sub(1, exponent), 0), width - 1)
    head = merge(right(head, down), discarded(head, down))
    cut = width - 1 - fraction
    retained = right(head, cut)
    remainder = add(mask(head, (1 << cut) - 1), mask(retained, 1))
    rounded = add(retained, bit(compare("ugt", remainder, 1 << (cut - 1))))
    result = add(left(maximum(sub(exponent, 1), 0), fraction), rounded)
    result = select(compare("sgt", exponent, last_exponent), limit, result)
    if finite_only:
        result = binary(builder.scalar.minui, result, limit)
    result_sign = select(negative, xor(product_sign, sign), product_sign)
    zero_sign = mask(product_sign, c_bits)
    result = select(compare("eq", top, 0), zero_sign, merge(result_sign, result))

    # Exact cancellation gives +0. A pair of negative zeros gives -0.
    result, _, _ = special_values(result)
    if storage != word:
        result = builder.scalar.trunci(input=result, results=[storage])
    return builder.scalar.bitcast(input=result, results=[element])


def _product_fma(
    builder: LoomBuilder, a: ValueRef, b: ValueRef, c: ValueRef
) -> ValueRef:
    """A zero addend with permission to ignore zero signs and native flushing."""
    return builder.scalar.mulf(lhs=a, rhs=b, results=[a.type])


def _wide_sum(
    builder: LoomBuilder, a: ValueRef, b: ValueRef, c: ValueRef
) -> tuple[ValueRef, ValueRef, ValueRef]:
    """Returns the exact product, exact addend, and their rounded sum."""
    wide = F32 if a.type == F16 else F64
    scalar = builder.scalar
    a, b, c = (scalar.extf(input=v, results=[wide]) for v in (a, b, c))
    product = scalar.mulf(lhs=a, rhs=b, results=[wide])
    return product, c, scalar.addf(lhs=product, rhs=c, results=[wide])


def _narrow_sum(
    builder: LoomBuilder, rounded: ValueRef, element: ScalarType, quiet: bool
) -> ValueRef:
    scalar = builder.scalar
    result = scalar.fptrunc(input=rounded, results=[element])
    if not quiet:
        return result
    # Some native arithmetic environments can pass through signaling NaNs.
    bits, storage = (0x7E00, I16) if element == F16 else (0x7FC00000, I32)
    nan = scalar.bitcast(
        input=scalar.constant(value=bits, results=[storage]), results=[element]
    )
    unordered = scalar.cmpf(predicate="une", lhs=result, rhs=result)
    return builder.scf.select(
        condition=unordered, true_value=nan, false_value=result, results=[element]
    )


def _odd_neighbor(builder: LoomBuilder, bits: ValueRef, inward: ValueRef) -> ValueRef:
    """Keeps odd encodings and moves even ones one step toward the exact sum."""
    scalar = builder.scalar
    low = scalar.subi(lhs=bits, rhs=inward, results=[bits.type])
    one = scalar.constant(value=1, results=[bits.type])
    return scalar.ori(lhs=low, rhs=one, results=[bits.type])


def _narrow_fma(
    builder: LoomBuilder, a: ValueRef, b: ValueRef, c: ValueRef, *, quiet: bool = False
) -> ValueRef:
    # With a zero addend even a full-precision product fits exactly.
    # Otherwise both terms have at most p significant bits and the wider
    # format has at least 2p+2. Leading exponents within p+1 bits give
    # an exact sum including carry. Farther apart, the larger term lies
    # on the destination grid (or beyond its range) and the smaller one
    # stays strictly below half the distance to either neighbor, even
    # after wide rounding. A subnormal product larger than a nonzero
    # addend cannot have that exponent gap.
    _, _, rounded = _wide_sum(builder, a, b, c)
    return _narrow_sum(builder, rounded, a.type, quiet)


def _wide_fma(
    builder: LoomBuilder, a: ValueRef, b: ValueRef, c: ValueRef, *, quiet: bool = False
) -> ValueRef:
    """Forms an exact product and preserves the side of every rounding tie."""
    element = a.type
    wide, word = (F32, I32) if element == F16 else (F64, I64)
    scalar = builder.scalar
    product, c, rounded = _wide_sum(builder, a, b, c)

    # TwoSum makes rounded + error equal to the exact sum for finite inputs,
    # even under cancellation. Its operations must remain uncontracted.
    from_product = scalar.subf(lhs=rounded, rhs=c, results=[wide])
    from_addend = scalar.subf(lhs=rounded, rhs=from_product, results=[wide])
    lost_product = scalar.subf(lhs=product, rhs=from_product, results=[wide])
    lost_addend = scalar.subf(lhs=c, rhs=from_addend, results=[wide])
    error = scalar.addf(lhs=lost_addend, rhs=lost_product, results=[wide])

    # On loss select the adjacent odd encoding in the direction of error.
    # This preserves the side of every destination midpoint. An exact sum,
    # infinity or NaN takes the ordinary conversion.
    bits = scalar.bitcast(input=rounded, results=[word])
    error_bits = scalar.bitcast(input=error, results=[word])
    signs = scalar.xori(lhs=bits, rhs=error_bits, results=[word])
    shift = scalar.constant(value=word.bitwidth - 1, results=[word])
    inward = scalar.shrui(lhs=signs, rhs=shift, results=[word])
    odd = _odd_neighbor(builder, bits, inward)
    zero = scalar.bitcast(
        input=scalar.constant(value=0, results=[word]), results=[wide]
    )
    inexact = scalar.cmpf(predicate="one", lhs=error, rhs=zero)
    result = builder.scf.select(
        condition=inexact, true_value=odd, false_value=bits, results=[word]
    )
    result = scalar.bitcast(input=result, results=[wide])
    return _narrow_sum(builder, result, element, quiet)


def _residue_fma(
    builder: LoomBuilder, a: ValueRef, b: ValueRef, c: ValueRef, *, finite: bool = False
) -> ValueRef:
    """Resolves F32 midpoints with two F64 operations and a signed residue.

    Let e be the larger leading exponent of the exact product P and addend
    C, and q = 2**(e-52). The rounding error is at most q even on a carry.
    The larger term has at most 48 significant bits and is a multiple of
    32q. An F32 midpoint is also a multiple of 4q unless cancellation
    removes many leading bits. In that case the exponents differ by at most
    one and both terms are multiples of 16q, so the sum is exact.

    At a midpoint the smaller term modulo 4q therefore gives the direction
    of the error. Treat the residue as signed in [-2q, 2q), and reverse
    it when the terms have opposite signs. All midpoints are even F64
    encodings. Moving one step to odd can only affect narrowing at a tie.
    """
    scalar = builder.scalar
    product, _, rounded = _wide_sum(builder, a, b, c)
    product_bits = scalar.bitcast(input=product, results=[I64])
    addend = scalar.bitcast(input=c, results=[I32])
    bits = scalar.bitcast(input=rounded, results=[I64])

    def word(x):
        return scalar.constant(value=x, results=[I32]) if isinstance(x, int) else x

    def binary(op, x, y):
        return op(lhs=word(x), rhs=word(y), results=[I32])

    def upper(x):
        shift = scalar.constant(value=32, results=[I64])
        high = scalar.shrui(lhs=x, rhs=shift, results=[I64])
        return scalar.trunci(input=high, results=[I32])

    def select(condition, x, y):
        return builder.scf.select(
            condition=condition, true_value=x, false_value=y, results=[x.type]
        )

    sub = partial(binary, scalar.subi)
    left = partial(binary, scalar.shli)
    right = partial(binary, scalar.shrui)
    mask = partial(binary, scalar.andi)
    xor = partial(binary, scalar.xori)
    maximum = partial(binary, scalar.maxsi)

    # Subnormal C uses exponent -126 and no hidden bit. If P also lies
    # below -126, all subnormal midpoints still lie on the 4q grid and
    # a P larger than |C| gives an exact sum.
    high = upper(product_bits)
    magnitude = mask(addend, 0x7FFFFFFF)
    exponent = maximum(right(magnitude, 23), 1)
    significand = sub(magnitude, left(sub(exponent, 1), 23))
    product_exponent = right(mask(high, 0x7FFFFFFF), 20)
    gap = sub(sub(product_exponent, exponent), 1023 - 127)
    signs = xor(high, addend)

    # If P leads by fewer than 53-24 bits, C is a multiple of 2q
    # and their sum is exact. Otherwise C's unit is q * 2**(29-gap).
    # When C leads, the unit of P's low word is q * 2**gap.
    use_addend = scalar.cmpi(predicate="sge", lhs=gap, rhs=word(29))
    low = scalar.trunci(input=product_bits, results=[I32])
    tail = select(use_addend, significand, low)
    distance = select(use_addend, sub(gap, 29), sub(0, gap))

    # Put the 2q bit at bit 31. A P trailing by more than 25 bits
    # cannot change C, even at a power of two. For a tiny C the
    # saturated shift preserves all 24 bits and a clear sign bit.
    shift = sub(30, binary(scalar.minsi, maximum(distance, 0), 29))
    residue = left(tail, shift)
    inward = right(xor(residue, signs), 31)
    adjust = scalar.cmpi(predicate="ne", lhs=residue, rhs=word(0))
    if not finite:
        finite_sum = scalar.cmpi(
            predicate="ult", lhs=mask(upper(bits), 0x7FFFFFFF), rhs=word(0x7FF00000)
        )
        adjust = scalar.andi(lhs=adjust, rhs=finite_sum, results=[adjust.type])
    odd = _odd_neighbor(builder, bits, scalar.extui(input=inward, results=[I64]))
    result = scalar.bitcast(input=select(adjust, odd, bits), results=[F64])
    return _narrow_sum(builder, result, F32, quiet=not finite)


def fma_module() -> Module:
    """Specializes and verifies each homogeneous triple before C generation."""
    module, builder = loom.module_builder()
    for name, recipe, types in (
        ("integer_fma", _integer_fma, _FRACTION_BITS),
        ("integer_product", partial(_integer_fma, zero_addend=True), (F32,)),
        ("widening_integer_fma", partial(_integer_fma, widening=True), (F32,)),
        ("wide_fma", _wide_fma, (F16, F32)),
        ("quiet_wide_fma", partial(_wide_fma, quiet=True), (F16,)),
        ("residue_fma", _residue_fma, (F32,)),
        ("finite_residue_fma", partial(_residue_fma, finite=True), (F32,)),
        ("narrow_fma", _narrow_fma, (F16, F32)),
        ("quiet_narrow_fma", partial(_narrow_fma, quiet=True), (F16, F32)),
        ("product_fma", _product_fma, (F16, F32)),
    ):
        for element in types:
            body = builder.region()
            args = [builder.value(v, element) for v in ("a", "b", "c")]
            builder.func.def_(
                callee=f"{name}_{element}", args=args, results=[element], body=body
            )
            with builder.insertion_block(body.blocks[0]):
                builder.func.return_(operands=[recipe(builder, *args)])
    loom.verify_module(module, ops=loom.default_ops()).raise_if_errors()
    return module
