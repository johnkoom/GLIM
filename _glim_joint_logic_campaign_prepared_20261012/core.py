"""Joint discrete Write/Read program search. Import has no data access.

Programs are finite symbolic conditional stores, not learned glyph vectors.
Selection replays complete documents with document-excluded emission counts.
This implementation is a research candidate, not a performance result.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
import math
import time
import random

EOS = 0x110000
START = 0x110001
ALPHABET = 0x110000 - 0x800 + 1
HAN = 58
SPACE = 59
END = 60
OBS_WIDTH = 61


def valid_symbol(y):
    return type(y) is int and (y == EOS or 0 <= y < 0x110000 and not 0xD800 <= y < 0xE000)


def validate_documents(documents):
    if not documents or len({name for name, _ in documents}) != len(documents):
        raise ValueError('NONEMPTY_UNIQUE_DOCUMENTS_REQUIRED')
    for name, ys in documents:
        if not ys or ys[-1] != EOS or EOS in ys[:-1] or not all(map(valid_symbol, ys)):
            raise ValueError('COMPLETE_SCALAR_DOCUMENT_WITH_EOS_REQUIRED')


class Codec:
    width = OBS_WIDTH
    def __init__(self, codes):
        if len(codes) != 11172 or len(set(codes)) != 11172:
            raise ValueError('REVERSIBLE_HAN_CODEC_REQUIRED')
        if any(type(x) is not int or not 0 <= x < 1 << 58 for x in codes):
            raise ValueError('CODE_RANGE')
        self.codes = tuple(codes)

    def observation(self, y):
        if not valid_symbol(y):
            raise ValueError('INVALID_SCALAR')
        if 0xAC00 <= y <= 0xD7A3:
            return self.codes[y - 0xAC00] | 1 << HAN
        if y == EOS:
            return 1 << END
        return (1 << SPACE) if chr(y).isspace() else 0


@dataclass(frozen=True, order=True)
class Store:
    """If conjunction holds, store one observed bit; otherwise hold state.

    Condition can inspect observation and old state. All writes are synchronous.
    A target has one rule only, so conflicting assignments are impossible.
    """
    target: int
    ones: int
    zeros: int
    value_bit: int


@dataclass(frozen=True)
class Program:
    width: int
    stores: tuple = ()
    read_mask: int = 0
    obs_width: int = OBS_WIDTH

    def validate(self):
        if not 1 <= self.width <= 16 or not 1 <= self.obs_width <= 128 or not 0 <= self.read_mask < 1 << self.width:
            raise ValueError('STATE_WIDTH_OR_READ_MASK')
        if len({s.target for s in self.stores}) != len(self.stores):
            raise ValueError('ONE_STORE_PER_TARGET')
        for s in self.stores:
            if not 0 <= s.target < self.width or not 0 <= s.value_bit < self.obs_width:
                raise ValueError('STORE_RANGE')
            if s.ones < 0 or s.zeros < 0 or s.ones & s.zeros:
                raise ValueError('CONTRADICTORY_LITERAL')
            if (s.ones | s.zeros) >= 1 << (self.obs_width + self.width):
                raise ValueError('CONDITION_RANGE')
        return self

    def write(self, state, observation):
        merged = observation | state << self.obs_width
        result = state
        for rule in self.stores:
            if merged & rule.ones == rule.ones and merged & rule.zeros == 0:
                bit = 1 << rule.target
                result = (result | bit) if observation >> rule.value_bit & 1 else (result & ~bit)
        return result

    def description_bits(self):
        # Declared search regularizer; not a measurement of deployed file bytes.
        return 16 + self.width + sum(12 + 7 * (s.ones | s.zeros).bit_count() for s in self.stores)

    def payload(self):
        return {'width': self.width, 'read_mask': self.read_mask, 'obs_width': self.obs_width,
                'stores': [asdict(s) for s in self.stores]}


def advance(history, y):
    older, last, prefix, words = history
    if y == EOS:
        return last, y, (), words
    if chr(y).isspace():
        return last, y, (), words[-1:] + (prefix,)
    return last, y, prefix + (y,), words


def parent_keys(history):
    older, last, prefix, words = history
    keys = [('U', ()), ('c1', (last,)), ('c2', (older, last))]
    if len(words) >= 2 and len(prefix) <= 4 and all(0xAC00 <= y <= 0xD7A3 for y in prefix):
        keys += [('u', prefix), ('RECENT', (words[-1], prefix))]
    return keys


class Parent:
    """Existing five-layer lexical prior's reversible integer-key realization."""
    alphas = {'U': 1, 'c1': 16, 'c2': 16, 'u': 32, 'RECENT': 32}

    def __init__(self, documents):
        self.tables = defaultdict(Counter)
        for _, ys in documents:
            history = (START, START, (), ())
            for y in ys:
                for key in parent_keys(history):
                    self.tables[key][y] += 1
                history = advance(history, y)
        self.totals = {k: sum(v.values()) for k, v in self.tables.items()}

    def probability(self, history, y):
        if not valid_symbol(y):
            return 0.0
        p = 1 / ALPHABET
        for name, key in parent_keys(history):
            counts = self.tables.get((name, key), {})
            alpha = self.alphas[name]
            p = (counts.get(y, 0) + alpha * p) / (self.totals.get((name, key), 0) + alpha)
        return p


def trace(program, ys, codec, reset=False, one_step=False):
    """Yield state before target, then update after consuming that target."""
    if program.obs_width != codec.width:
        raise ValueError('REPRESENTATION_WIDTH_MISMATCH')
    state = 0
    for y in ys:
        yield state & program.read_mask, y
        if reset:
            state = 0
        else:
            state = program.write(0 if one_step else state, codec.observation(y))


class Model:
    def __init__(self, program, documents, codec, tau=64.0, reset=False, one_step=False):
        program.validate()
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError('POSITIVE_TAU')
        self.program, self.codec, self.tau = program, codec, tau
        self.reset, self.one_step = reset, one_step
        self.parent = Parent(documents)
        self.counts = defaultdict(Counter)
        for _, ys in documents:
            for state, y in trace(program, ys, codec, reset, one_step):
                self.counts[state][y] += 1
        self.totals = {s: sum(c.values()) for s, c in self.counts.items()}

    def probability(self, state, history, y):
        if not valid_symbol(y):
            return 0.0
        counts = self.counts.get(state, {})
        return (counts.get(y, 0) + self.tau * self.parent.probability(history, y)) / (self.totals.get(state, 0) + self.tau)

    def score(self, documents, checkpoint=lambda: None):
        result = []
        for name, ys in documents:
            history = (START, START, (), ())
            bits = 0.0
            for t, (state, y) in enumerate(trace(self.program, ys, self.codec, self.reset, self.one_step)):
                if t % 256 == 0:
                    checkpoint()
                bits -= math.log2(self.probability(state, history, y))
                history = advance(history, y)
            result.append({'doc': name, 'events': len(ys), 'bits': bits})
        checkpoint()
        return result


class SelectionObjective:
    """Reuse excluded lexical prior; rebuild only changed state/count traces.

    Count subtraction is exactly whole-document exclusion. No local reset or
    truncated Credit replaces the whole rollout when the program changes.
    """
    def __init__(self, documents, codec, tau=64, checkpoint=lambda: None):
        validate_documents(documents)
        if len(documents) < 2 or not math.isfinite(tau) or tau <= 0:
            raise ValueError('MULTIPLE_DOCUMENTS_AND_POSITIVE_TAU')
        self.documents, self.codec, self.tau = documents, codec, tau
        self.priors = []
        for i, (_, ys) in enumerate(documents):
            checkpoint()
            parent = Parent(documents[:i] + documents[i + 1:])
            history = (START, START, (), ())
            ps = []
            for t, y in enumerate(ys):
                if t % 256 == 0:
                    checkpoint()
                ps.append(parent.probability(history, y))
                history = advance(history, y)
            self.priors.append(ps)

    def evaluate(self, program, reset=False, one_step=False, checkpoint=lambda: None):
        program.validate()
        global_counts, global_totals = Counter(), Counter()
        per_doc = []
        for _, ys in self.documents:
            sequence = []
            counts, totals = Counter(), Counter()
            for t, pair in enumerate(trace(program, ys, self.codec, reset, one_step)):
                if t % 256 == 0:
                    checkpoint()
                sequence.append(pair)
                counts[pair] += 1
                totals[pair[0]] += 1
            global_counts.update(counts)
            global_totals.update(totals)
            per_doc.append((sequence, counts, totals))
        loss = float(program.description_bits())
        for priors, (sequence, counts, totals) in zip(self.priors, per_doc):
            for t, ((state, y), parent_p) in enumerate(zip(sequence, priors)):
                if t % 256 == 0:
                    checkpoint()
                n = global_counts[state, y] - counts[state, y]
                total = global_totals[state] - totals[state]
                q = (n + self.tau * parent_p) / (total + self.tau)
                loss -= math.log2(q)
        checkpoint()
        return loss


def objective(program, documents, codec, tau=64, reset=False, one_step=False, checkpoint=lambda: None):
    evaluator = SelectionObjective(documents, codec, tau, checkpoint)
    return evaluator.evaluate(program, reset, one_step, checkpoint)


def joint_edits(program, features):
    """Birth a store AND activate its Read in the same proposed program.

    Conditions/values come only from declared observed features, never targets
    of a validation document. Subsequent edits can replace a store's condition.
    This is bounded program search, not an exhaustive/universal search claim.
    """
    conditions = list(features)
    # Interleave prior-state predicates with observation predicates so a
    # bounded search does not always postpone recurrent conditions to its tail.
    for bit in range(program.width):
        conditions.insert(min(2 * bit + 1, len(conditions)), program.obs_width + bit)
    for rule in program.stores:
        retained = tuple(s for s in program.stores if s.target != rule.target)
        yield Program(program.width, retained, program.read_mask & ~(1 << rule.target), program.obs_width).validate()
        used = rule.ones | rule.zeros
        if used.bit_count() < 3:
            for condition in conditions:
                if used >> condition & 1:
                    continue
                for positive in (True, False):
                    changed = Store(rule.target, rule.ones | (1 << condition if positive else 0),
                                    rule.zeros | (0 if positive else 1 << condition), rule.value_bit)
                    yield Program(program.width, tuple(sorted(retained + (changed,))),
                                  program.read_mask | 1 << rule.target, program.obs_width).validate()
        if used.bit_count() > 1:
            for condition in conditions:
                bit = 1 << condition
                if not used & bit:
                    continue
                changed = Store(rule.target, rule.ones & ~bit, rule.zeros & ~bit, rule.value_bit)
                yield Program(program.width, tuple(sorted(retained + (changed,))),
                              program.read_mask | 1 << rule.target, program.obs_width).validate()
    for condition in conditions:
        for positive in (True, False):
            for value in features:
                for target in range(program.width):
                    retained = tuple(s for s in program.stores if s.target != target)
                    rule = Store(target, 1 << condition if positive else 0,
                                 0 if positive else 1 << condition, value)
                    stores = tuple(sorted(retained + (rule,)))
                    candidate = Program(program.width, stores, program.read_mask | 1 << target, program.obs_width)
                    if candidate != program:
                        yield candidate.validate()


def scheduled_edits(program, features, quota, seed, checkpoint):
    """Bounded sampled joint proposals, including multi-literal births.

    One-third of proposal attempts refine existing rules; other attempts birth
    or replace a Store with 1-3 literals. No exhaustive-search claim. Sampling
    avoids using all compute on the prefix of a large first-round bank.
    """
    rng = random.Random(seed)
    conditions = list(features) + list(range(program.obs_width, program.obs_width + program.width))
    seen = set()
    attempts = 0
    while len(seen) < quota and attempts < quota * 32:
        checkpoint()
        mode = attempts % 3
        attempts += 1
        target = rng.randrange(program.width)
        retained = tuple(s for s in program.stores if s.target != target)
        existing = next((s for s in program.stores if s.target == target), None)
        if mode == 2 and existing is not None:
            if rng.randrange(5) == 0:
                candidate = Program(program.width, retained, program.read_mask & ~(1 << target), program.obs_width).validate()
                if candidate != program and candidate not in seen:
                    seen.add(candidate)
                    yield candidate
                continue
            used = existing.ones | existing.zeros
            condition = rng.choice(conditions)
            bit = 1 << condition
            if used & bit and used.bit_count() > 1:
                rule = Store(target, existing.ones & ~bit, existing.zeros & ~bit, existing.value_bit)
            elif not used & bit and used.bit_count() < 3:
                positive = rng.choice((True, False))
                rule = Store(target, existing.ones | (bit if positive else 0),
                             existing.zeros | (0 if positive else bit), existing.value_bit)
            else:
                rule = Store(target, existing.ones, existing.zeros, rng.choice(features))
        else:
            count = 1 if mode == 0 else rng.randint(2, min(3, len(conditions)))
            literals = rng.sample(conditions, count)
            ones = zeros = 0
            for condition in literals:
                if rng.choice((True, False)):
                    ones |= 1 << condition
                else:
                    zeros |= 1 << condition
            rule = Store(target, ones, zeros, rng.choice(features))
        candidate = Program(program.width, tuple(sorted(retained + (rule,))),
                            program.read_mask | 1 << target, program.obs_width).validate()
        if candidate != program and candidate not in seen:
            seen.add(candidate)
            yield candidate


def learn(documents, codec, features, width=3, rounds=3, candidate_cap=2048,
          seconds=600, tau=64, progress=lambda row: None, clock=time.monotonic,
          reset=False, one_step=False, seed=20261013):
    """Exact trace replay per joint edit; limits terminate without auto-retry."""
    validate_documents(documents)
    if not features or len(set(features)) != len(features) or any(not 0 <= f < codec.width for f in features):
        raise ValueError('FEATURE_BANK')
    if candidate_cap < 1 or rounds < 1 or seconds <= 0:
        raise ValueError('SEARCH_BUDGET')
    deadline = clock() + seconds
    def checkpoint():
        if clock() >= deadline:
            raise TimeoutError('CAMPAIGN_TIME_LIMIT')
    current = Program(width, obs_width=codec.width).validate()
    evaluator = SelectionObjective(documents, codec, tau, checkpoint)
    score = evaluator.evaluate(current, reset, one_step, checkpoint)
    evaluations = 0
    progress({'round': -1, 'loss': score, 'program': current.payload()})
    for round_id in range(rounds):
        best, best_score = current, score
        quota = (candidate_cap - evaluations) // (rounds - round_id)
        for candidate in scheduled_edits(current, features, quota, seed + 104729 * round_id, checkpoint):
            if evaluations >= candidate_cap:
                return best, {'termination': 'CANDIDATE_CAP', 'evaluations': evaluations,
                              'loss': best_score, 'round_exhausted': False}
            checkpoint()
            loss = evaluator.evaluate(candidate, reset, one_step, checkpoint)
            evaluations += 1
            progress({'round': round_id, 'evaluation': evaluations, 'loss': loss, 'program': candidate.payload()})
            if loss < best_score:
                best, best_score = candidate, loss
        if best == current:
            # A later scheduled batch can test different compound proposals;
            # do not infer exhaustion of the whole language from one batch.
            progress({'round': round_id, 'accepted': False, 'batch_exhausted': True})
            continue
        current, score = best, best_score
        progress({'round': round_id, 'accepted': True, 'program': current.payload(), 'loss': score})
    return current, {'termination': 'SCHEDULED_ROUND_CAP', 'evaluations': evaluations,
                     'loss': score, 'seed': seed, 'exhaustive_search': False}
