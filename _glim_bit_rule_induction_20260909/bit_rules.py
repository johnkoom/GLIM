"""Exact version-space intersection for four unary Boolean actions per bit.

These are independent per-bit programs, not arbitrary circuit synthesis.
No corpus, experiment, device, or file IO is performed on import.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Program:
    width: int
    copy: int
    flip: int
    one: int

    def apply(self, x):
        return ((x & self.copy) | ((~x) & self.flip) | self.one) & ((1 << self.width) - 1)


class VersionSpace:
    def __init__(self, width, masks=None):
        self.width = width
        self.full = (1 << width) - 1
        self.masks = [self.full] * 4 if masks is None else list(masks)
        if len(self.masks) != 4 or any(m < 0 or m > self.full for m in self.masks):
            raise ValueError("Invalid version-space masks")

    def observe(self, x, y):
        if x < 0 or y < 0 or x > self.full or y > self.full:
            raise ValueError("Value exceeds word width")
        different = x ^ y
        self.masks[0] &= ~different
        self.masks[1] &= different
        self.masks[2] &= ~y
        self.masks[3] &= y

    def merge(self, other):
        if self.width != other.width:
            raise ValueError("Different widths")
        return VersionSpace(self.width, [a & b for a, b in zip(self.masks, other.masks)])

    def candidate_count(self):
        count = 1
        for bit in range(self.width):
            count *= sum((m >> bit) & 1 for m in self.masks)
        return count

    def compile(self):
        c, n, z, o = self.masks
        if c | n | z | o != self.full:
            return None
        copy = c
        flip = n & ~copy
        zero = z & ~(copy | flip)
        one = o & ~(copy | flip | zero)
        return Program(self.width, copy, flip, one)


class ScalarSpace:
    """Independent scalar truth-table filtering, same version-space algorithm."""
    def __init__(self, width):
        self.width = width
        self.allowed = [set(range(4)) for _ in range(width)]

    def observe(self, x, y):
        for bit, allowed in enumerate(self.allowed):
            a, b = (x >> bit) & 1, (y >> bit) & 1
            outputs = (a, 1 - a, 0, 1)
            allowed.intersection_update(i for i, value in enumerate(outputs) if value == b)

    def masks(self):
        return [sum(1 << bit for bit, allowed in enumerate(self.allowed) if op in allowed) for op in range(4)]

    def apply(self, x):
        if any(not allowed for allowed in self.allowed):
            return None
        output = 0
        for bit, allowed in enumerate(self.allowed):
            a = (x >> bit) & 1
            output |= (a, 1 - a, 0, 1)[min(allowed)] << bit
        return output
