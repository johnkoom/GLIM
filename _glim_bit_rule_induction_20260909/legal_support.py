"""Factorized exact support for an independent-bit version space and Hangul legality."""
import math

FULL = (1 << 58) - 1
SHIFTS = (37, 23, 0)
WIDTHS = (21, 14, 23)


def possible_bits(masks, x):
    copy, flip, zero, one = masks
    may_one = ((copy & x) | (flip & ~x) | one) & FULL
    may_zero = ((copy & ~x) | (flip & x) | zero) & FULL
    if (may_one | may_zero) != FULL:
        return None
    return FULL ^ may_one, FULL ^ may_zero  # forced zero, forced one


def component_support(masks, x, parts):
    forced = possible_bits(masks, x)
    if forced is None:
        return ((), (), ())
    zero, one = forced
    alive = []
    for values, shift, width in zip(parts, SHIFTS, WIDTHS):
        mask = (1 << width) - 1
        z, o = (zero >> shift) & mask, (one >> shift) & mask
        alive.append(tuple(i for i, v in enumerate(values) if not (v & z) and (v & o) == o))
    return tuple(alive)


def answer_from_components(alive):
    count = math.prod(map(len, alive))
    if count != 1:
        return count, None
    c, j, t = (a[0] for a in alive)
    return 1, chr(0xAC00 + c * 588 + j * 28 + t)
