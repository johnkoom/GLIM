#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 214H 공개 학습핵.

이 모듈에는 숨은 분할, 세계 생성기, 씨앗, nonce, 채점표가 없다.
주소·문맥·두 출발점의 공개 원자관측만 받아 부분 예측상태를 만든다.

고정 경기장
  A=8 주소, C=16 미래문맥, S=8 상태, T=4 목표문맥
  float/로그/임베딩/역전파/GLIM58 해밍 의미거리 없음
  상태출생은 정수 KT 교차곱 부호만 사용
"""

from typing import Optional, Sequence, Tuple


A = 8
C = 16
S = 8
T = 4
MASK58 = (1 << 58) - 1
WCROSS_BITS = 1769
FORMAT_VERSION = 1

EV_NONE = 0
EV_REGISTERED = 1
EV_PARTIAL = 2
EV_COMPLETE = 3
EV_MEMORY_FULL = 4
EV_CONTEXT_FULL = 5
EV_NO_SCORE = 6
EV_STATE_BORN = 7
EV_SPLIT_STARTED = 8
EV_SPLIT_CLOSED = 9
EV_SPLIT_STABLE = 10
EV_BOUND = 11
EV_ABSTAIN = 12
EV_STATE_FULL = 13
EV_UNSUPPORTED = 14

SIGN_NEGATIVE = -1
SIGN_ZERO = 0
SIGN_POSITIVE = 1


def popcount(value: int) -> int:
    return int(value).bit_count()


def factorial_bounded(value: int) -> int:
    if value < 0 or value > 16:
        raise ValueError("factorial bound")
    answer = 1
    i = 2
    while i <= value:
        answer *= i
        i += 1
    return answer


def kt_pair(n0: int, n1: int) -> Tuple[int, int]:
    total = int(n0) + int(n1)
    if n0 < 0 or n1 < 0 or total > A:
        raise ValueError("KT count bound")
    numerator = factorial_bounded(2 * int(n0)) * factorial_bounded(2 * int(n1))
    denominator = (
        (1 << (2 * total))
        * factorial_bounded(int(n0))
        * factorial_bounded(int(n1))
        * factorial_bounded(total)
    )
    return int(numerator), int(denominator)


def laplace_pair(n0: int, n1: int) -> Tuple[int, int]:
    total = int(n0) + int(n1)
    if n0 < 0 or n1 < 0 or total > A:
        raise ValueError("Laplace count bound")
    return (
        factorial_bounded(int(n0)) * factorial_bounded(int(n1)),
        factorial_bounded(total + 1),
    )


def compare_rationals(
    proposal_n: int,
    proposal_d: int,
    proposal_r: int,
    current_n: int,
    current_d: int,
    current_r: int,
) -> Tuple[int, int, int]:
    left = int(proposal_n) * int(current_d) * (1 << int(current_r))
    right = int(current_n) * int(proposal_d) * (1 << int(proposal_r))
    if left.bit_length() > WCROSS_BITS or right.bit_length() > WCROSS_BITS:
        raise OverflowError("logical crossing register")
    if left > right:
        sign = SIGN_POSITIVE
    elif left < right:
        sign = SIGN_NEGATIVE
    else:
        sign = SIGN_ZERO
    if left.bit_length() > 1769 or right.bit_length() > 1769:
        raise OverflowError("Wcross 1769")
    return int(sign), int(left), int(right)


def _append_bits(accumulator: int, width: int, value: int) -> int:
    if width < 0 or value < 0 or value >= (1 << width):
        raise ValueError("bit field")
    return (int(accumulator) << int(width)) | int(value)


class _BitReader:
    __slots__ = ("value", "remaining")

    def __init__(self, value: int, bits: int) -> None:
        self.value = int(value)
        self.remaining = int(bits)

    def take(self, width: int) -> int:
        width = int(width)
        if width < 0 or width > self.remaining:
            raise ValueError("checkpoint width")
        shift = self.remaining - width
        mask = (1 << width) - 1
        answer = (self.value >> shift) & mask
        self.remaining -= width
        if self.remaining == 0:
            self.value = 0
        else:
            self.value &= (1 << self.remaining) - 1
        return int(answer)


class FutureLearner:
    __slots__ = (
        "context_live",
        "contexts",
        "address_live",
        "addresses",
        "seen",
        "values",
        "state_slot",
        "provisional",
        "state_live",
        "state_members",
        "start_seen0",
        "start_seen1",
        "temp_value",
        "world_conflict",
        "split_active",
        "split_context",
        "unsupported",
        "estimator",
    )

    def __init__(self, estimator: int = 0) -> None:
        if estimator not in (0, 1, 2):
            raise ValueError("estimator")
        self.context_live = [0] * C
        self.contexts = [0] * C
        self.address_live = [0] * A
        self.addresses = [0] * A
        self.seen = [0] * A
        self.values = [0] * A
        self.state_slot = [0] * A
        self.provisional = [0] * A
        self.state_live = [0] * S
        self.state_members = [0] * S
        self.start_seen0 = [0] * A
        self.start_seen1 = [0] * A
        self.temp_value = [0] * A
        self.world_conflict = 0
        self.split_active = 0
        self.split_context = 0
        self.unsupported = 0
        self.estimator = int(estimator)

    def _address_count(self) -> int:
        count = 0
        row = 0
        while row < A:
            count += int(self.address_live[row] != 0)
            row += 1
        return int(count)

    def _live_address_mask(self) -> int:
        mask = 0
        row = 0
        while row < A:
            if self.address_live[row]:
                mask |= 1 << row
            row += 1
        return int(mask)

    def _state_count(self) -> int:
        count = 0
        slot = 0
        while slot < S:
            count += int(self.state_live[slot] != 0)
            slot += 1
        return int(count)

    def find_address(self, address: int) -> int:
        address = int(address) & MASK58
        row = 0
        while row < A:
            if self.address_live[row] and self.addresses[row] == address:
                return int(row)
            row += 1
        return -1

    def _free_address_row(self) -> int:
        row = 0
        while row < A:
            if not self.address_live[row]:
                return int(row)
            row += 1
        return -1

    def find_context(self, context: int) -> int:
        context = int(context) & MASK58
        index = 0
        while index < C:
            if self.context_live[index] and self.contexts[index] == context:
                return int(index)
            index += 1
        return -1

    def _free_context_row(self) -> int:
        index = 0
        while index < C:
            if not self.context_live[index]:
                return int(index)
            index += 1
        return -1

    def register_address(self, address: int) -> Tuple[int, int]:
        address = int(address) & MASK58
        old = self.find_address(address)
        if old >= 0:
            return EV_REGISTERED, int(old)
        row = self._free_address_row()
        if row < 0:
            return EV_MEMORY_FULL, -1
        self.address_live[row] = 1
        self.addresses[row] = address
        self.seen[row] = 0
        self.values[row] = 0
        self.state_slot[row] = 8 + row
        self.provisional[row] = 0
        return EV_REGISTERED, int(row)

    def _ensure_context(self, context: int) -> int:
        old = self.find_context(context)
        if old >= 0:
            return int(old)
        row = self._free_context_row()
        if row < 0:
            return -1
        self.context_live[row] = 1
        self.contexts[row] = int(context) & MASK58
        return int(row)

    def _group_nd(self, member_mask: int, laplace: bool = False) -> Tuple[int, int]:
        numerator = 1
        denominator = 1
        context_index = 0
        while context_index < C:
            n0 = 0
            n1 = 0
            bit = 1 << context_index
            row = 0
            while row < A:
                if ((member_mask >> row) & 1) and self.address_live[row] and (self.seen[row] & bit):
                    if self.values[row] & bit:
                        n1 += 1
                    else:
                        n0 += 1
                row += 1
            if laplace:
                pair_n, pair_d = laplace_pair(n0, n1)
            else:
                pair_n, pair_d = kt_pair(n0, n1)
            numerator *= pair_n
            denominator *= pair_d
            context_index += 1
        return int(numerator), int(denominator)

    def _current_nd(self, laplace: bool = False) -> Tuple[int, int, int]:
        numerator = 1
        denominator = 1
        slot = 0
        while slot < S:
            if self.state_live[slot]:
                group_n, group_d = self._group_nd(self.state_members[slot], laplace)
                numerator *= group_n
                denominator *= group_d
            slot += 1
        row = 0
        while row < A:
            if self.address_live[row] and self.state_slot[row] >= 8:
                group_n, group_d = self._group_nd(1 << row, laplace)
                numerator *= group_n
                denominator *= group_d
            row += 1
        return int(numerator), int(denominator), 9 * self._state_count()

    def _proposal_union_nd(self, union_mask: int, laplace: bool = False) -> Tuple[int, int, int]:
        numerator, denominator = self._group_nd(union_mask, laplace)
        included_states = 0
        slot = 0
        while slot < S:
            if self.state_live[slot]:
                members = int(self.state_members[slot])
                overlap = members & int(union_mask)
                if overlap:
                    if overlap != members:
                        raise ValueError("partial stable-state candidate")
                    included_states += 1
                else:
                    group_n, group_d = self._group_nd(members, laplace)
                    numerator *= group_n
                    denominator *= group_d
            slot += 1
        row = 0
        while row < A:
            if self.address_live[row] and self.state_slot[row] >= 8 and ((union_mask >> row) & 1) == 0:
                group_n, group_d = self._group_nd(1 << row, laplace)
                numerator *= group_n
                denominator *= group_d
            row += 1
        proposal_states = self._state_count() - included_states + 1
        return int(numerator), int(denominator), 9 * int(proposal_states)

    def _proposal_split_nd(self, first: int, second: int, laplace: bool = False) -> Tuple[int, int, int]:
        first_n, first_d = self._group_nd(first, laplace)
        second_n, second_d = self._group_nd(second, laplace)
        numerator = first_n * second_n
        denominator = first_d * second_d
        covered = int(first) | int(second)
        row = 0
        while row < A:
            if self.address_live[row] and ((covered >> row) & 1) == 0:
                group_n, group_d = self._group_nd(1 << row, laplace)
                numerator *= group_n
                denominator *= group_d
            row += 1
        return int(numerator), int(denominator), 18

    def _mask_is_whole_predictors(self, mask: int) -> bool:
        slot = 0
        while slot < S:
            if self.state_live[slot]:
                members = int(self.state_members[slot])
                overlap = members & int(mask)
                if overlap != 0 and overlap != members:
                    return False
            slot += 1
        return True

    def _mask_compatible(self, mask: int) -> bool:
        context_index = 0
        while context_index < C:
            bit = 1 << context_index
            have = 0
            value = 0
            row = 0
            while row < A:
                if ((mask >> row) & 1) and self.address_live[row] and (self.seen[row] & bit):
                    observed = 1 if (self.values[row] & bit) else 0
                    if have and observed != value:
                        return False
                    have = 1
                    value = observed
                row += 1
            context_index += 1
        return True

    def _partition_same_as_current(self, mask: int) -> bool:
        slot = 0
        while slot < S:
            if self.state_live[slot] and self.state_members[slot] == mask:
                return True
            slot += 1
        return False

    def _free_state_slots(self, needed: int) -> Tuple[int, int]:
        first = -1
        second = -1
        slot = 0
        while slot < S:
            if not self.state_live[slot]:
                if first < 0:
                    first = slot
                elif second < 0:
                    second = slot
            slot += 1
        if needed == 1:
            return int(first), -1
        return int(first), int(second)

    def _commit_union(self, mask: int) -> bool:
        slot = 0
        while slot < S:
            if self.state_live[slot] and (self.state_members[slot] & mask):
                if (self.state_members[slot] & mask) != self.state_members[slot]:
                    return False
                self.state_live[slot] = 0
                self.state_members[slot] = 0
            slot += 1
        target, _ = self._free_state_slots(1)
        if target < 0:
            return False
        self.state_live[target] = 1
        self.state_members[target] = int(mask)
        row = 0
        while row < A:
            if (mask >> row) & 1:
                self.state_slot[row] = int(target)
                self.provisional[row] = 0
            row += 1
        return True

    def _completed_common_support(self, member_mask: int) -> int:
        support = 0
        context_index = 0
        while context_index < C:
            bit = 1 << context_index
            have = 0
            value = 0
            compatible = 1
            row = 0
            while row < A:
                if (member_mask >> row) & 1:
                    if not (self.seen[row] & bit):
                        compatible = 0
                        break
                    observed = 1 if (self.values[row] & bit) else 0
                    if have and observed != value:
                        compatible = 0
                        break
                    have = 1
                    value = observed
                row += 1
            if compatible and have:
                support += 1
            context_index += 1
        return support

    def _scan_fixed_support_candidates(self) -> Tuple[int, int, int, int, int, int, int]:
        live_mask = self._live_address_mask()
        best_mask = 0
        best_size = 0
        tie = 0
        mask = 1
        while mask < (1 << A):
            if (
                (mask & ~live_mask) == 0
                and popcount(mask) >= 2
                and self._mask_is_whole_predictors(mask)
                and self._mask_compatible(mask)
                and not self._partition_same_as_current(mask)
            ):
                size = popcount(mask)
                if size > best_size:
                    best_mask = mask
                    best_size = size
                    tie = 0
                elif size == best_size:
                    tie = 1
            mask += 1
        if best_mask == 0:
            return EV_ABSTAIN, SIGN_ZERO, 0, 3, 0, 9, 0
        support = self._completed_common_support(best_mask)
        if support >= 3 and not tie:
            if not self._commit_union(best_mask):
                return EV_STATE_FULL, SIGN_POSITIVE, support, 3, 0, 9, best_mask
            return EV_STATE_BORN, SIGN_POSITIVE, support, 3, 0, 9, best_mask
        sign = SIGN_NEGATIVE if support < 3 else SIGN_ZERO
        return EV_ABSTAIN, sign, support, 3, 0, 9, best_mask

    def _scan_union_candidates(self) -> Tuple[int, int, int, int, int, int, int]:
        if self.estimator == 2:
            return self._scan_fixed_support_candidates()
        live_mask = self._live_address_mask()
        use_laplace = self.estimator == 1
        current_n, current_d, current_r = self._current_nd(use_laplace)
        best_mask = 0
        tie = 0
        best_n = 0
        best_d = 1
        best_r = 0
        mask = 1
        while mask < (1 << A):
            if (
                (mask & ~live_mask) == 0
                and popcount(mask) >= 2
                and self._mask_is_whole_predictors(mask)
                and self._mask_compatible(mask)
                and not self._partition_same_as_current(mask)
            ):
                candidate_n, candidate_d, candidate_r = self._proposal_union_nd(mask, use_laplace)
                if best_mask == 0:
                    best_mask = mask
                    best_n = candidate_n
                    best_d = candidate_d
                    best_r = candidate_r
                    tie = 0
                else:
                    best_n, best_d, best_r = self._proposal_union_nd(best_mask, use_laplace)
                    sign, _, _ = compare_rationals(
                        candidate_n, candidate_d, candidate_r, best_n, best_d, best_r
                    )
                    if sign > 0:
                        best_mask = mask
                        tie = 0
                    elif sign == 0:
                        tie = 1
            mask += 1
        if best_mask == 0:
            return EV_ABSTAIN, SIGN_ZERO, 0, 0, current_r, current_r, 0
        best_n, best_d, best_r = self._proposal_union_nd(best_mask, use_laplace)
        sign, left, right = compare_rationals(best_n, best_d, best_r, current_n, current_d, current_r)
        if sign > 0 and not tie:
            if not self._commit_union(best_mask):
                return EV_STATE_FULL, sign, left, right, current_r, best_r, best_mask
            return EV_STATE_BORN, sign, left, right, current_r, best_r, best_mask
        return EV_ABSTAIN, sign, left, right, current_r, best_r, best_mask

    def _start_split(self, state_index: int, context_index: int) -> int:
        if self.split_active:
            return EV_UNSUPPORTED
        parent = int(self.state_members[state_index])
        if parent != self._live_address_mask() or self._state_count() != 1:
            self.unsupported = 1
            return EV_UNSUPPORTED
        self.state_live[state_index] = 0
        self.state_members[state_index] = 0
        self.split_active = 1
        self.split_context = int(context_index)
        bit = 1 << int(context_index)
        row = 0
        while row < A:
            if (parent >> row) & 1:
                self.state_slot[row] = 8 + row
                if self.seen[row] & bit:
                    self.provisional[row] = 2 if (self.values[row] & bit) else 1
                else:
                    self.provisional[row] = 0
            row += 1
        return EV_SPLIT_STARTED

    def _try_split_stable(self) -> Tuple[int, int, int, int, int, int, int]:
        if not self.split_active:
            return EV_NONE, SIGN_ZERO, 0, 0, 0, 0, 0
        first = 0
        second = 0
        row = 0
        while row < A:
            if self.address_live[row]:
                if self.provisional[row] == 1:
                    first |= 1 << row
                elif self.provisional[row] == 2:
                    second |= 1 << row
                else:
                    return EV_ABSTAIN, SIGN_ZERO, 0, 0, 0, 18, 0
            row += 1
        if first == 0 or second == 0:
            return EV_ABSTAIN, SIGN_ZERO, 0, 0, 0, 18, 0
        use_laplace = self.estimator == 1
        current_n, current_d, current_r = self._current_nd(use_laplace)
        proposal_n, proposal_d, proposal_r = self._proposal_split_nd(first, second, use_laplace)
        sign, left, right = compare_rationals(
            proposal_n, proposal_d, proposal_r, current_n, current_d, current_r
        )
        if sign <= 0:
            return EV_ABSTAIN, sign, left, right, current_r, proposal_r, first | second
        slot0, slot1 = self._free_state_slots(2)
        if slot0 < 0 or slot1 < 0:
            return EV_STATE_FULL, sign, left, right, current_r, proposal_r, first | second
        self.state_live[slot0] = 1
        self.state_members[slot0] = int(first)
        self.state_live[slot1] = 1
        self.state_members[slot1] = int(second)
        row = 0
        while row < A:
            if (first >> row) & 1:
                self.state_slot[row] = int(slot0)
            elif (second >> row) & 1:
                self.state_slot[row] = int(slot1)
            self.provisional[row] = 0
            row += 1
        self.split_active = 0
        self.split_context = 0
        return EV_SPLIT_STABLE, sign, left, right, current_r, proposal_r, first | second

    def _eligible_state(self, row: int, state_index: int) -> bool:
        if not self.state_live[state_index]:
            return False
        members = int(self.state_members[state_index])
        overlap_count = 0
        context_index = 0
        while context_index < C:
            bit = 1 << context_index
            if self.seen[row] & bit:
                have_state = 0
                state_value = 0
                member = 0
                while member < A:
                    if ((members >> member) & 1) and (self.seen[member] & bit):
                        observed = 1 if (self.values[member] & bit) else 0
                        if have_state and observed != state_value:
                            return False
                        have_state = 1
                        state_value = observed
                    member += 1
                if have_state:
                    overlap_count += 1
                    address_value = 1 if (self.values[row] & bit) else 0
                    if address_value != state_value:
                        return False
                else:
                    return False
            context_index += 1
        return overlap_count > 0

    def _try_bind(self, row: int) -> Tuple[int, int, int, int, int, int, int]:
        if self.state_slot[row] < 8 or self.split_active:
            return EV_NONE, SIGN_ZERO, 0, 0, 0, 0, 0
        eligible_count = 0
        eligible_state = -1
        slot = 0
        while slot < S:
            if self._eligible_state(row, slot):
                eligible_count += 1
                eligible_state = slot
            slot += 1
        if eligible_count != 1:
            return EV_ABSTAIN, SIGN_ZERO, 0, 0, 0, 0, eligible_count
        union_mask = int(self.state_members[eligible_state]) | (1 << row)
        use_laplace = self.estimator == 1
        current_n, current_d, current_r = self._current_nd(use_laplace)
        proposal_n, proposal_d, proposal_r = self._proposal_union_nd(union_mask, use_laplace)
        sign, left, right = compare_rationals(
            proposal_n, proposal_d, proposal_r, current_n, current_d, current_r
        )
        if sign > 0 and self._commit_union(union_mask):
            return EV_BOUND, sign, left, right, current_r, proposal_r, eligible_state
        return EV_ABSTAIN, sign, left, right, current_r, proposal_r, eligible_state

    def _complete_transition(self, row: int, context_index: int, z: int) -> Tuple[int, ...]:
        if self.split_active and context_index == self.split_context and self.provisional[row] == 0:
            self.provisional[row] = 2 if z else 1
        if self.state_slot[row] < 8:
            state_index = int(self.state_slot[row])
            members = int(self.state_members[state_index])
            bit = 1 << context_index
            member = 0
            while member < A:
                if member != row and ((members >> member) & 1) and (self.seen[member] & bit):
                    other = 1 if (self.values[member] & bit) else 0
                    if other != z:
                        event = self._start_split(state_index, context_index)
                        return (event, SIGN_ZERO, 0, 0, 9, 0, members)
                member += 1
        if self.split_active:
            return self._try_split_stable()
        if self._state_count() > 0 and self.state_slot[row] >= 8:
            return self._try_bind(row)
        return (EV_COMPLETE, SIGN_ZERO, 0, 0, 0, 0, 0)

    def observe(
        self, context: int, address: int, start_slot: int, end_slot: int
    ) -> Tuple[int, int, int, int, Tuple[int, ...]]:
        if self.world_conflict:
            return EV_NO_SCORE, -1, -1, 0, (EV_NO_SCORE, 0, 0, 0, 0, 0, 0)
        if start_slot not in (0, 1) or end_slot not in (0, 1):
            raise ValueError("slot")
        address = int(address) & MASK58
        context = int(context) & MASK58
        row = self.find_address(address)
        context_index = self.find_context(context)
        if row < 0 and self._free_address_row() < 0:
            return EV_MEMORY_FULL, -1, context_index, 0, (EV_MEMORY_FULL, 0, 0, 0, 0, 0, 0)
        if context_index < 0 and self._free_context_row() < 0:
            return EV_CONTEXT_FULL, row, -1, 0, (EV_CONTEXT_FULL, 0, 0, 0, 0, 0, 0)
        if row < 0:
            _, row = self.register_address(address)
        if context_index < 0:
            context_index = self._ensure_context(context)
        z = int(start_slot) ^ int(end_slot)
        bit = 1 << context_index
        if self.seen[row] & bit:
            old = 1 if (self.values[row] & bit) else 0
            if old != z:
                self.world_conflict = 1
                return EV_NO_SCORE, row, context_index, z, (EV_NO_SCORE, 0, 0, 0, 0, 0, 0)
            return EV_COMPLETE, row, context_index, z, (EV_NONE, 0, 0, 0, 0, 0, 0)
        selected = self.start_seen0 if start_slot == 0 else self.start_seen1
        other = self.start_seen1 if start_slot == 0 else self.start_seen0
        if selected[row] & bit:
            old = 1 if (self.temp_value[row] & bit) else 0
            if old != z:
                self.world_conflict = 1
                return EV_NO_SCORE, row, context_index, z, (EV_NO_SCORE, 0, 0, 0, 0, 0, 0)
            return EV_PARTIAL, row, context_index, z, (EV_NONE, 0, 0, 0, 0, 0, 0)
        if (self.start_seen0[row] | self.start_seen1[row]) & bit:
            old = 1 if (self.temp_value[row] & bit) else 0
            if old != z:
                self.world_conflict = 1
                return EV_NO_SCORE, row, context_index, z, (EV_NO_SCORE, 0, 0, 0, 0, 0, 0)
        selected[row] |= bit
        if z:
            self.temp_value[row] |= bit
        else:
            self.temp_value[row] &= ~bit
        if not (other[row] & bit):
            return EV_PARTIAL, row, context_index, z, (EV_NONE, 0, 0, 0, 0, 0, 0)
        self.seen[row] |= bit
        if z:
            self.values[row] |= bit
        else:
            self.values[row] &= ~bit
        self.start_seen0[row] &= ~bit
        self.start_seen1[row] &= ~bit
        self.temp_value[row] &= ~bit
        transition = self._complete_transition(row, context_index, z)
        return EV_COMPLETE, row, context_index, z, transition

    def close_context(self, context: int) -> Tuple[int, ...]:
        context_index = self.find_context(int(context) & MASK58)
        if context_index < 0:
            return (EV_CONTEXT_FULL, SIGN_ZERO, 0, 0, 0, 0, 0)
        if self.split_active:
            split_result = self._try_split_stable()
            if split_result[0] == EV_SPLIT_STABLE:
                return split_result
            if context_index == self.split_context:
                row = 0
                while row < A:
                    if self.address_live[row] and self.provisional[row] == 0:
                        return split_result
                    row += 1
                return (EV_SPLIT_CLOSED,) + split_result[1:]
            return split_result
        if self._state_count() == 0:
            return self._scan_union_candidates()
        return (EV_NONE, SIGN_ZERO, 0, 0, 9 * self._state_count(), 9 * self._state_count(), 0)

    def query_effect(self, context: int, address: int) -> Optional[int]:
        row = self.find_address(int(address) & MASK58)
        context_index = self.find_context(int(context) & MASK58)
        if row < 0 or context_index < 0 or self.state_slot[row] >= 8:
            return None
        state_index = int(self.state_slot[row])
        members = int(self.state_members[state_index])
        bit = 1 << context_index
        have = 0
        answer = 0
        member = 0
        while member < A:
            if ((members >> member) & 1) and (self.seen[member] & bit):
                value = 1 if (self.values[member] & bit) else 0
                if have and value != answer:
                    return None
                have = 1
                answer = value
            member += 1
        return int(answer) if have else None

    def query_end_slot(self, context: int, address: int, start_slot: int) -> Optional[int]:
        effect = self.query_effect(context, address)
        if effect is None:
            return None
        return int(start_slot) ^ int(effect)

    def normalized_members(self) -> Tuple[int, ...]:
        first = 0
        second = 0
        count = 0
        slot = 0
        while slot < S:
            if self.state_live[slot]:
                if count == 0:
                    first = int(self.state_members[slot])
                elif count == 1:
                    second = int(self.state_members[slot])
                count += 1
            slot += 1
        if count == 0:
            return ()
        if count == 1:
            return (first,)
        if first <= second:
            return (first, second)
        return (second, first)

    def scratch_zero(self) -> bool:
        row = 0
        while row < A:
            if self.start_seen0[row] or self.start_seen1[row] or self.temp_value[row]:
                return False
            row += 1
        return True

    def validate(self) -> None:
        context_index = 0
        while context_index < C:
            if not self.context_live[context_index]:
                if self.contexts[context_index] != 0:
                    raise ValueError("noncanonical free context")
            else:
                if self.contexts[context_index] == 0:
                    raise ValueError("zero live context")
                other = context_index + 1
                while other < C:
                    if self.context_live[other] and self.contexts[other] == self.contexts[context_index]:
                        raise ValueError("duplicate context")
                    other += 1
            context_index += 1
        row = 0
        while row < A:
            if not self.address_live[row]:
                if (
                    self.addresses[row]
                    or self.seen[row]
                    or self.values[row]
                    or self.state_slot[row]
                    or self.provisional[row]
                ):
                    raise ValueError("noncanonical free address")
            else:
                if self.addresses[row] == 0:
                    raise ValueError("zero live address")
                other = row + 1
                while other < A:
                    if self.address_live[other] and self.addresses[other] == self.addresses[row]:
                        raise ValueError("duplicate address")
                    other += 1
                if self.values[row] & ~self.seen[row]:
                    raise ValueError("value outside seen")
                slot = int(self.state_slot[row])
                if slot < 8:
                    if not self.state_live[slot] or ((self.state_members[slot] >> row) & 1) == 0:
                        raise ValueError("address-state mismatch")
                elif slot != 8 + row:
                    raise ValueError("singleton namespace")
                if self.provisional[row] < 0 or self.provisional[row] > 2:
                    raise ValueError("provisional code")
            row += 1
        slot = 0
        occupied = 0
        while slot < S:
            if not self.state_live[slot]:
                if self.state_members[slot] != 0:
                    raise ValueError("noncanonical free state")
            else:
                members = int(self.state_members[slot])
                if members == 0:
                    raise ValueError("empty live state")
                if members & ~self._live_address_mask():
                    raise ValueError("state contains free address")
                if members & occupied:
                    raise ValueError("overlapping states")
                occupied |= members
                member = 0
                while member < A:
                    if (members >> member) & 1 and self.state_slot[member] != slot:
                        raise ValueError("state-address reverse mismatch")
                    member += 1
            slot += 1
        if self.split_active:
            if self.split_context < 0 or self.split_context >= C:
                raise ValueError("split context")
        elif self.split_context != 0:
            raise ValueError("inactive split context")
        if not self.split_active:
            row = 0
            while row < A:
                if self.provisional[row] != 0:
                    raise ValueError("inactive provisional")
                row += 1

    def future_fields(self) -> Tuple[int, int, int, int]:
        self.validate()
        if not self.scratch_zero():
            raise ValueError("checkpoint with live scratch")
        context_bits = 0
        index = 0
        while index < C:
            context_bits = _append_bits(context_bits, 1, int(self.context_live[index]))
            context_bits = _append_bits(context_bits, 58, int(self.contexts[index]))
            index += 1
        address_bits = 0
        row = 0
        while row < A:
            address_bits = _append_bits(address_bits, 1, int(self.address_live[row]))
            address_bits = _append_bits(address_bits, 58, int(self.addresses[row]))
            address_bits = _append_bits(address_bits, 16, int(self.seen[row]))
            address_bits = _append_bits(address_bits, 16, int(self.values[row]))
            address_bits = _append_bits(address_bits, 4, int(self.state_slot[row]))
            address_bits = _append_bits(address_bits, 4, int(self.provisional[row]))
            row += 1
        state_bits = 0
        slot = 0
        while slot < S:
            state_bits = _append_bits(state_bits, 1, int(self.state_live[slot]))
            state_bits = _append_bits(state_bits, 8, int(self.state_members[slot]))
            slot += 1
        header = 0
        header = _append_bits(header, 4, FORMAT_VERSION)
        header = _append_bits(header, 1, int(self.split_active))
        header = _append_bits(header, 4, self._address_count())
        header = _append_bits(header, 4, int(self.split_context) if self.split_active else 0)
        header = _append_bits(header, 2, 0)
        return int(context_bits), int(address_bits), int(state_bits), int(header)

    def future_checkpoint_bytes(self) -> bytes:
        context_bits, address_bits, state_bits, header = self.future_fields()
        value = context_bits
        value = _append_bits(value, 792, address_bits)
        value = _append_bits(value, 72, state_bits)
        value = _append_bits(value, 15, header)
        return (value << 1).to_bytes(228, "big")


class TargetStore:
    __slots__ = (
        "context_live",
        "contexts",
        "actions",
        "live",
        "seen0",
        "seen1",
        "values",
        "conflict",
        "mode",
    )

    def __init__(self, action0: int, action1: int) -> None:
        action0 = int(action0) & MASK58
        action1 = int(action1) & MASK58
        if action0 == action1:
            raise ValueError("actions must differ")
        self.context_live = [0] * T
        self.contexts = [0] * T
        self.actions = [action0, action1]
        self.live = [0] * A
        self.seen0 = [0] * A
        self.seen1 = [0] * A
        self.values = [0] * A
        self.conflict = [0] * A
        self.mode = 0

    def _find_context(self, context: int) -> int:
        context = int(context) & MASK58
        index = 0
        while index < T:
            if self.context_live[index] and self.contexts[index] == context:
                return int(index)
            index += 1
        return -1

    def _ensure_context(self, context: int) -> int:
        old = self._find_context(context)
        if old >= 0:
            return int(old)
        index = 0
        while index < T:
            if not self.context_live[index]:
                self.context_live[index] = 1
                self.contexts[index] = int(context) & MASK58
                return int(index)
            index += 1
        return -1

    def observe(
        self, context: int, address_row: int, start_slot: int, end_slot: int
    ) -> Tuple[int, int, int]:
        if self.mode != 0:
            return EV_UNSUPPORTED, -1, 0
        if address_row < 0 or address_row >= A:
            raise ValueError("address row")
        if start_slot not in (0, 1) or end_slot not in (0, 1):
            raise ValueError("target slots")
        context_index = self._ensure_context(int(context) & MASK58)
        if context_index < 0:
            return EV_CONTEXT_FULL, -1, 0
        bit = 1 << context_index
        z = int(start_slot) ^ int(end_slot)
        self.live[address_row] = 1
        selected = self.seen0 if start_slot == 0 else self.seen1
        if selected[address_row] & bit:
            old = 1 if (self.values[address_row] & bit) else 0
            if old != z:
                self.conflict[address_row] = 1
                return EV_NO_SCORE, context_index, z
            return EV_COMPLETE, context_index, z
        if (self.seen0[address_row] | self.seen1[address_row]) & bit:
            old = 1 if (self.values[address_row] & bit) else 0
            if old != z:
                self.conflict[address_row] = 1
                return EV_NO_SCORE, context_index, z
        selected[address_row] |= bit
        if z:
            self.values[address_row] |= bit
        else:
            self.values[address_row] &= ~bit
        if (self.seen0[address_row] & bit) and (self.seen1[address_row] & bit):
            return EV_COMPLETE, context_index, z
        return EV_PARTIAL, context_index, z

    def query_address_effect(self, context: int, address_row: int) -> Optional[int]:
        if self.mode != 0 or address_row < 0 or address_row >= A:
            return None
        context_index = self._find_context(int(context) & MASK58)
        if context_index < 0:
            return None
        bit = 1 << context_index
        if not self.live[address_row]:
            return None
        if (self.seen0[address_row] & bit) == 0 or (self.seen1[address_row] & bit) == 0:
            return None
        return 1 if (self.values[address_row] & bit) else 0

    def migrate(self, state_live: Sequence[int], state_members: Sequence[int]) -> Tuple[int, int]:
        if self.mode != 0:
            return EV_UNSUPPORTED, 0
        source_rows = [0] * 2
        source_live = [0] * 2
        source_seen0 = [0] * 2
        source_seen1 = [0] * 2
        source_values = [0] * 2
        source_conflict = [0] * 2
        source_count = 0
        row = 0
        while row < A:
            if self.live[row]:
                if source_count >= 2:
                    return EV_ABSTAIN, source_count + 1
                source_rows[source_count] = row
                source_live[source_count] = self.live[row]
                source_seen0[source_count] = self.seen0[row]
                source_seen1[source_count] = self.seen1[row]
                source_values[source_count] = self.values[row]
                source_conflict[source_count] = self.conflict[row]
                source_count += 1
            row += 1
        if source_count != 2:
            return EV_ABSTAIN, source_count
        next_live = [0] * A
        next_seen0 = [0] * A
        next_seen1 = [0] * A
        next_values = [0] * A
        next_conflict = [0] * A
        slot = 0
        migrated = 0
        while slot < S:
            if int(state_live[slot]):
                founders = 0
                selected = -1
                source = 0
                while source < 2:
                    if (int(state_members[slot]) >> source_rows[source]) & 1:
                        founders += 1
                        selected = source
                    source += 1
                if founders != 1:
                    return EV_ABSTAIN, migrated
                next_live[slot] = source_live[selected]
                next_seen0[slot] = source_seen0[selected]
                next_seen1[slot] = source_seen1[selected]
                next_values[slot] = source_values[selected]
                next_conflict[slot] = source_conflict[selected]
                migrated += 1
            slot += 1
        row = 0
        while row < A:
            self.live[row] = next_live[row]
            self.seen0[row] = next_seen0[row]
            self.seen1[row] = next_seen1[row]
            self.values[row] = next_values[row]
            self.conflict[row] = next_conflict[row]
            row += 1
        self.mode = 1
        return EV_BOUND, migrated

    def validate(self) -> None:
        if self.actions[0] == self.actions[1]:
            raise ValueError("duplicate target actions")
        if self.mode not in (0, 1):
            raise ValueError("target mode")
        index = 0
        while index < T:
            if not self.context_live[index]:
                if self.contexts[index] != 0:
                    raise ValueError("noncanonical free target context")
            else:
                if self.contexts[index] == 0:
                    raise ValueError("zero target context")
                other = index + 1
                while other < T:
                    if self.context_live[other] and self.contexts[other] == self.contexts[index]:
                        raise ValueError("duplicate target context")
                    other += 1
            index += 1
        row = 0
        while row < A:
            if not self.live[row]:
                if self.seen0[row] or self.seen1[row] or self.values[row] or self.conflict[row]:
                    raise ValueError("noncanonical free target row")
            elif self.values[row] & ~(self.seen0[row] | self.seen1[row]):
                raise ValueError("target value outside seen")
            row += 1

    def query_state_effect(self, context: int, state_slot: int) -> Optional[int]:
        if self.mode != 1 or state_slot < 0 or state_slot >= S:
            return None
        context_index = self._find_context(int(context) & MASK58)
        if context_index < 0 or not self.live[state_slot]:
            return None
        bit = 1 << context_index
        if (self.seen0[state_slot] & bit) == 0 or (self.seen1[state_slot] & bit) == 0:
            return None
        return 1 if (self.values[state_slot] & bit) else 0

    def query_action(self, context: int, state_slot: int, start_slot: int) -> Optional[int]:
        effect = self.query_state_effect(context, state_slot)
        if effect is None:
            return None
        return int(self.actions[int(start_slot) ^ int(effect)])

    def target_fields(self) -> Tuple[int, int, int, int]:
        self.validate()
        context_bits = 0
        index = 0
        while index < T:
            context_bits = _append_bits(context_bits, 1, int(self.context_live[index]))
            context_bits = _append_bits(context_bits, 58, int(self.contexts[index]))
            index += 1
        action_bits = 0
        action_bits = _append_bits(action_bits, 58, int(self.actions[0]))
        action_bits = _append_bits(action_bits, 58, int(self.actions[1]))
        bank_bits = 0
        row = 0
        while row < A:
            bank_bits = _append_bits(bank_bits, 1, int(self.live[row]))
            bank_bits = _append_bits(bank_bits, 4, int(self.seen0[row]))
            bank_bits = _append_bits(bank_bits, 4, int(self.seen1[row]))
            bank_bits = _append_bits(bank_bits, 4, int(self.values[row]))
            bank_bits = _append_bits(bank_bits, 1, int(self.conflict[row]))
            row += 1
        return int(context_bits), int(action_bits), int(bank_bits), int(self.mode)

    def target_checkpoint_bytes(self) -> bytes:
        context_bits, action_bits, bank_bits, mode = self.target_fields()
        value = context_bits
        value = _append_bits(value, 116, action_bits)
        value = _append_bits(value, 112, bank_bits)
        value = _append_bits(value, 1, mode)
        return (value << 7).to_bytes(59, "big")


def load_future_checkpoint_bytes(payload: bytes, estimator: int = 0) -> FutureLearner:
    if len(payload) != 228 or (payload[-1] & 1):
        raise ValueError("future checkpoint")
    reader = _BitReader(int.from_bytes(payload, "big") >> 1, 1823)
    future_context_bits = reader.take(944)
    address_bits = reader.take(792)
    state_bits = reader.take(72)
    future_header = reader.take(15)
    future = FutureLearner(estimator)
    context_reader = _BitReader(future_context_bits, 944)
    index = 0
    while index < C:
        future.context_live[index] = context_reader.take(1)
        future.contexts[index] = context_reader.take(58)
        index += 1
    address_reader = _BitReader(address_bits, 792)
    row = 0
    while row < A:
        future.address_live[row] = address_reader.take(1)
        future.addresses[row] = address_reader.take(58)
        future.seen[row] = address_reader.take(16)
        future.values[row] = address_reader.take(16)
        future.state_slot[row] = address_reader.take(4)
        future.provisional[row] = address_reader.take(4)
        row += 1
    state_reader = _BitReader(state_bits, 72)
    slot = 0
    while slot < S:
        future.state_live[slot] = state_reader.take(1)
        future.state_members[slot] = state_reader.take(8)
        slot += 1
    header_reader = _BitReader(future_header, 15)
    version = header_reader.take(4)
    if version != FORMAT_VERSION:
        raise ValueError("future version")
    future.split_active = header_reader.take(1)
    address_count = header_reader.take(4)
    future.split_context = header_reader.take(4)
    reserved = header_reader.take(2)
    if reserved or address_count != future._address_count():
        raise ValueError("future header")
    future.validate()
    if future.future_checkpoint_bytes() != payload:
        raise ValueError("future checkpoint canonical")
    return future


def load_target_checkpoint_bytes(payload: bytes) -> TargetStore:
    if len(payload) != 59 or (payload[-1] & 0x7F):
        raise ValueError("target checkpoint")
    reader = _BitReader(int.from_bytes(payload, "big") >> 7, 465)
    context_bits = reader.take(236)
    action_bits = reader.take(116)
    bank_bits = reader.take(112)
    mode = reader.take(1)
    action_reader = _BitReader(action_bits, 116)
    target = TargetStore(action_reader.take(58), action_reader.take(58))
    context_reader = _BitReader(context_bits, 236)
    index = 0
    while index < T:
        target.context_live[index] = context_reader.take(1)
        target.contexts[index] = context_reader.take(58)
        index += 1
    bank_reader = _BitReader(bank_bits, 112)
    row = 0
    while row < A:
        target.live[row] = bank_reader.take(1)
        target.seen0[row] = bank_reader.take(4)
        target.seen1[row] = bank_reader.take(4)
        target.values[row] = bank_reader.take(4)
        target.conflict[row] = bank_reader.take(1)
        row += 1
    target.mode = int(mode)
    if target.target_checkpoint_bytes() != payload:
        raise ValueError("target checkpoint canonical")
    return target


def combined_checkpoint_bytes(future: FutureLearner, target: TargetStore) -> bytes:
    future_contexts, addresses, states, future_header = future.future_fields()
    target_contexts, actions, target_bank, target_mode = target.target_fields()
    value = future_contexts
    value = _append_bits(value, 236, target_contexts)
    value = _append_bits(value, 116, actions)
    value = _append_bits(value, 792, addresses)
    value = _append_bits(value, 72, states)
    value = _append_bits(value, 112, target_bank)
    value = _append_bits(value, 15, future_header)
    value = _append_bits(value, 1, target_mode)
    return int(value).to_bytes(286, "big")


def load_combined_checkpoint(payload: bytes) -> Tuple[FutureLearner, TargetStore]:
    if len(payload) != 286:
        raise ValueError("checkpoint must be 286 bytes")
    reader = _BitReader(int.from_bytes(payload, "big"), 2288)
    future_context_bits = reader.take(944)
    target_context_bits = reader.take(236)
    action_bits = reader.take(116)
    address_bits = reader.take(792)
    state_bits = reader.take(72)
    target_bank_bits = reader.take(112)
    future_header = reader.take(15)
    target_mode = reader.take(1)
    if reader.remaining != 0:
        raise ValueError("checkpoint tail")

    action_reader = _BitReader(action_bits, 116)
    target = TargetStore(action_reader.take(58), action_reader.take(58))
    target_context_reader = _BitReader(target_context_bits, 236)
    index = 0
    while index < T:
        target.context_live[index] = target_context_reader.take(1)
        target.contexts[index] = target_context_reader.take(58)
        index += 1
    bank_reader = _BitReader(target_bank_bits, 112)
    row = 0
    while row < A:
        target.live[row] = bank_reader.take(1)
        target.seen0[row] = bank_reader.take(4)
        target.seen1[row] = bank_reader.take(4)
        target.values[row] = bank_reader.take(4)
        target.conflict[row] = bank_reader.take(1)
        row += 1
    target.mode = int(target_mode)

    future = FutureLearner()
    context_reader = _BitReader(future_context_bits, 944)
    index = 0
    while index < C:
        future.context_live[index] = context_reader.take(1)
        future.contexts[index] = context_reader.take(58)
        index += 1
    address_reader = _BitReader(address_bits, 792)
    row = 0
    while row < A:
        future.address_live[row] = address_reader.take(1)
        future.addresses[row] = address_reader.take(58)
        future.seen[row] = address_reader.take(16)
        future.values[row] = address_reader.take(16)
        future.state_slot[row] = address_reader.take(4)
        future.provisional[row] = address_reader.take(4)
        row += 1
    state_reader = _BitReader(state_bits, 72)
    slot = 0
    while slot < S:
        future.state_live[slot] = state_reader.take(1)
        future.state_members[slot] = state_reader.take(8)
        slot += 1
    header_reader = _BitReader(future_header, 15)
    version = header_reader.take(4)
    if version != FORMAT_VERSION:
        raise ValueError("checkpoint version")
    future.split_active = header_reader.take(1)
    address_count = header_reader.take(4)
    future.split_context = header_reader.take(4)
    reserved = header_reader.take(2)
    if reserved != 0 or address_count != future._address_count():
        raise ValueError("checkpoint header")
    future.validate()
    if combined_checkpoint_bytes(future, target) != payload:
        raise ValueError("checkpoint is not canonical")
    return future, target


def sign_coupling_probe(sign: int) -> int:
    if sign < 0:
        return EV_NONE
    if sign == 0:
        return EV_ABSTAIN
    return EV_STATE_BORN
