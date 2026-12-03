"""Finite CPU conformance audit. No corpus, learner, model weights, or GPU.

The replay oracle uses a linear row list; correction uses indexed subscriptions.
Expression semantics is shared, so independent expected-value witnesses are also
required. Passing is bounded evidence, not a machine proof of the general theorem.
"""
from __future__ import annotations

import hashlib
import heapq
import importlib.util
import itertools
import json
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENCODER_PATH = HERE.parent / "glim_encoder.py"
spec = importlib.util.spec_from_file_location("canonical_glim_audit", ENCODER_PATH)
encoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encoder)

EOS = "<EOS>"
OMEGA_SIZE = 0x110000 - 0x800 + 1
ROLE_SLICES = {"cho": (0, 21), "jung": (21, 35), "jong": (35, 58)}
WHITESPACE = frozenset(" \t\r\n")


def legal(value):
    return value == EOS or (
        isinstance(value, str) and len(value) == 1
        and not 0xD800 <= ord(value) <= 0xDFFF
    )


def lit(value):
    return ("lit", value)


def char(offset=0):
    return ("char", offset)


def key(value):
    return (lit(value),)


def eq(a, b):
    return ("eq", a, b)


def ischar(value):
    return eq(char(), lit(value))


def field(expr, role):
    return ("field", expr, role)


def latest(address):
    return ("latest", address)


def completed_words(events, t):
    words, current = [], []
    for c in events[:t + 1]:
        if c in WHITESPACE:
            if current:
                words.append("".join(current))
                current = []
        else:
            current.append(c)
    return words


def eval_key(exprs, events, t, read):
    values = tuple(evaluate(e, events, t, read) for e in exprs)
    return None if any(v is None for v in values) else values


def evaluate(expr, events, t, read):
    op = expr[0]
    if op == "lit":
        return expr[1]
    if op == "char":
        index = t + expr[1]
        return events[index] if 0 <= index <= t else None
    if op == "word":
        words = completed_words(events, t)
        slot = expr[1]
        value = words[-slot] if slot <= len(words) else None
        return value if value is not None and len(value) <= 32 else None
    if op == "head":
        value = evaluate(expr[1], events, t, read)
        return value[0] if isinstance(value, str) and value else None
    if op == "field":
        value = evaluate(expr[1], events, t, read)
        if not isinstance(value, str) or len(value) != 1:
            return None
        bits = encoder.encode_syllable(value)
        if bits is None:
            return None
        lo, hi = ROLE_SLICES[expr[2]]
        return (expr[2], bits[lo:hi])
    if op == "mask":
        part = evaluate(field(expr[1], expr[2]), events, t, read)
        return part is not None and (int(part[1], 2) & expr[3]) == expr[4]
    if op in ("eq", "ne"):
        a = evaluate(expr[1], events, t, read)
        b = evaluate(expr[2], events, t, read)
        if a is None or b is None:
            return False
        return a == b if op == "eq" else a != b
    if op == "not":
        return not evaluate(expr[1], events, t, read)
    if op == "and":
        return bool(evaluate(expr[1], events, t, read)) and bool(
            evaluate(expr[2], events, t, read)
        )
    if op == "latest":
        address = eval_key(expr[1], events, t, read)
        rows = read(address, t) if address is not None else []
        return max(rows, key=lambda r: r[0])[1] if rows else None
    if op == "assemble":
        parts = [evaluate(e, events, t, read) for e in expr[1:]]
        if any(p is None for p in parts):
            return None
        if [p[0] for p in parts] != ["cho", "jung", "jong"]:
            return None
        try:
            return encoder.decode_syllable("".join(p[1] for p in parts))
        except ValueError:
            return None
    raise ValueError(f"unknown expression: {expr!r}")


@dataclass(frozen=True)
class Rule:
    rid: int
    guard: tuple
    address: tuple
    value: tuple


@dataclass(frozen=True)
class Program:
    rules: tuple[Rule, ...]
    query: tuple
    mode: str = "all"

    def __post_init__(self):
        assert self.mode in ("all", "latest")
        assert len({r.rid for r in self.rules}) == len(self.rules)


@dataclass(frozen=True)
class Distribution:
    base_per_symbol: Fraction
    extra: tuple

    def probability(self, symbol):
        assert legal(symbol)
        return self.base_per_symbol + dict(self.extra).get(symbol, Fraction(0))

    def valid(self):
        return (
            self.base_per_symbol > 0
            and all(legal(c) and mass >= 0 for c, mass in self.extra)
            and self.base_per_symbol * OMEGA_SIZE
            + sum((mass for _, mass in self.extra), Fraction(0)) == 1
        )


def distribution(rows, mode):
    if not rows:
        return Distribution(Fraction(1, OMEGA_SIZE), ())
    selected = [max(rows, key=lambda r: r[0])] if mode == "latest" else rows
    counts = Counter(value for _, value in selected)
    total = sum(counts.values())
    return Distribution(
        Fraction(1, 2 * OMEGA_SIZE),
        tuple(sorted((c, Fraction(n, 2 * total)) for c, n in counts.items())),
    )


def execute_rule(rule, events, t, read):
    if not evaluate(rule.guard, events, t, read):
        return None
    address = eval_key(rule.address, events, t, read)
    value = evaluate(rule.value, events, t, read)
    return (address, value) if address is not None and legal(value) else None


@dataclass
class Trace:
    events: tuple
    rows: dict
    outputs: tuple


def replay(program, events, prefix=None):
    """Cold oracle: scan an ordinary linear list, with explicit time filtering."""
    events = tuple(events)
    if prefix is None:
        row_list, outputs, start = [], [], 0
    else:
        assert events[:len(prefix.events)] == prefix.events
        row_list = list(prefix.rows.items())
        outputs, start = list(prefix.outputs), len(prefix.events)

    def read(address, cutoff):
        if address is None:
            return []
        return [(rid, value) for rid, (stored_key, value) in row_list
                if rid[0] < cutoff and stored_key == address]

    for t in range(start, len(events)):
        # All writes inspect the pre-event memory: no same-time rule recursion.
        pending = []
        for rule in sorted(program.rules, key=lambda r: r.rid):
            row = execute_rule(rule, events, t, read)
            if row is not None:
                pending.append(((t, rule.rid), row))
        row_list.extend(pending)
        q = eval_key(program.query, events, t, read)
        outputs.append(distribution(read(q, t + 1), program.mode))
    return Trace(events, dict(row_list), tuple(outputs))


class Corrector:
    """Conservative bucket watches include missing reads and hidden candidates."""

    def __init__(self, program, events, *, watch_empty=True):
        self.events = tuple(events)
        self.program = program
        self.watch_empty = watch_empty
        self.rows = {}
        self.buckets = defaultdict(dict)
        self.outputs = {}
        self.subscribers = defaultdict(dict)
        self.node_watches = defaultdict(set)
        self.pending, self.queued = [], set()
        self.stats = Counter()
        for t in range(len(self.events)):
            for r in program.rules:
                self.enqueue((t, 0, r.rid))
            self.enqueue((t, 1, -1))
        self.drain()

    def enqueue(self, node):
        if node not in self.queued:
            self.queued.add(node)
            heapq.heappush(self.pending, node)

    def forget_watches(self, node):
        for address in self.node_watches.pop(node, ()):
            self.subscribers[address].pop(node, None)
            if not self.subscribers[address]:
                del self.subscribers[address]

    def indexed_read(self, node, address, cutoff):
        if address is None:
            return []
        self.stats["read_calls"] += 1
        bucket = self.buckets.get(address, {})
        self.stats["bucket_entries_inspected"] += len(bucket)
        rows = [(rid, value) for rid, value in bucket.items() if rid[0] < cutoff]
        if self.watch_empty or rows:
            self.node_watches[node].add(address)
            previous = self.subscribers[address].get(node, -1)
            self.subscribers[address][node] = max(cutoff, previous)
        return rows

    def change_row(self, node, new):
        rid = (node[0], node[2])
        old = self.rows.get(rid)
        if old == new:
            return
        self.stats["changed_rows"] += 1
        affected = set()
        if old is not None:
            address, _ = old
            affected.add(address)
            del self.buckets[address][rid]
            if not self.buckets[address]:
                del self.buckets[address]
            del self.rows[rid]
        if new is not None:
            address, value = new
            affected.add(address)
            self.rows[rid] = new
            self.buckets[address][rid] = value
        for address in affected:
            for reader, cutoff in list(self.subscribers.get(address, {}).items()):
                if rid[0] < cutoff:
                    assert node < reader, (node, reader)
                    self.stats["notifications"] += 1
                    self.enqueue(reader)

    def drain(self):
        rules = {r.rid: r for r in self.program.rules}
        last_processed = None
        while self.pending:
            node = heapq.heappop(self.pending)
            self.queued.remove(node)
            if last_processed is not None:
                assert last_processed <= node
            last_processed = node
            self.stats["processed_nodes"] += 1
            self.forget_watches(node)
            read = lambda address, cutoff: self.indexed_read(node, address, cutoff)
            t, phase, rid = node
            if phase == 0:
                self.stats["write_nodes"] += 1
                rule = rules.get(rid)
                new = execute_rule(rule, self.events, t, read) if rule else None
                self.change_row(node, new)
            else:
                self.stats["output_nodes"] += 1
                address = eval_key(self.program.query, self.events, t, read)
                new = distribution(read(address, t + 1), self.program.mode)
                if self.outputs.get(t) != new:
                    self.stats["changed_outputs"] += 1
                self.outputs[t] = new

    def revise(self, program):
        before = self.program
        self.program = program
        self.stats = Counter()
        old_rules, new_rules = ({r.rid: r for r in p.rules} for p in (before, program))
        changed = {rid for rid in old_rules.keys() | new_rules.keys()
                   if old_rules.get(rid) != new_rules.get(rid)}
        changed_query = before.query != program.query or before.mode != program.mode
        for t in range(len(self.events)):
            for rid in changed:
                self.enqueue((t, 0, rid))
            if changed_query:
                self.enqueue((t, 1, -1))
        self.stats["initial_seed_nodes"] = len(self.queued)
        self.drain()
        return self.trace()

    def trace(self):
        return Trace(self.events, dict(self.rows),
                     tuple(self.outputs[t] for t in range(len(self.events))))


CHECKS = Counter()


def same(actual, expected, label):
    assert actual.events == expected.events, label
    assert actual.rows == expected.rows, (label, "rows", actual.rows, expected.rows)
    assert actual.outputs == expected.outputs, (label, "outputs")
    assert all(d.valid() for d in actual.outputs), (label, "probability mass")
    CHECKS["trace_comparisons"] += 1
    CHECKS["distributions_checked"] += len(actual.outputs)


def check_revision(old, new, events, label):
    engine = Corrector(old, events)
    same(engine.trace(), replay(old, events), label + ":initial")
    revised = engine.revise(new)
    same(revised, replay(new, events), label + ":revised")
    return revised, engine


def witnesses():
    outcomes = []
    a, b, k = key("a"), key("b"), key("k")
    rule = Rule(0, lit(False), k, lit("나"))
    old = Program((rule,), k)
    new = replace(old, rules=(replace(rule, guard=lit(True)),))
    result, _ = check_revision(old, new, "가나다", "absence")
    assert dict(result.outputs[0].extra) == {"나": Fraction(1, 2)}
    broken = Corrector(old, "가나다", watch_empty=False)
    assert broken.revise(new).outputs != result.outputs
    outcomes.append({"case": "absent_read", "correct": True,
                     "missing_watch_mutant_detected": True})

    r = Rule(0, lit(True), k, char())
    old = Program((r,), k, "latest")
    new = replace(old, rules=(replace(r, guard=("not", ischar("나"))),))
    result, _ = check_revision(old, new, "가나", "shadowed")
    assert dict(result.outputs[1].extra) == {"가": Fraction(1, 2)}
    outcomes.append({"case": "shadowed_old_value", "correct": True})

    source = Rule(0, ischar("가"), a, lit("나"))
    derived = Rule(1, ischar("나"), b, latest(a))
    old = Program((source, derived), b)
    new = replace(old, rules=(replace(source, value=lit("다")), derived))
    result, engine = check_revision(old, new, "가나다", "cascade")
    assert result.rows[(1, 1)] == (("b",), "다")
    assert dict(result.outputs[1].extra) == {"다": Fraction(1, 2)}
    assert replay(old, "가나다").outputs != result.outputs
    outcomes.append({"case": "derived_write_and_historical_outputs", "correct": True,
                     "revision_work": dict(engine.stats)})

    inactive = Rule(1, lit(False), k, lit("나"))
    old = Program((Rule(0, ischar("가"), k, lit("가")), inactive), k, "latest")
    new = replace(old, rules=(old.rules[0], replace(inactive, guard=ischar("나"))))
    result, _ = check_revision(old, new, "가나", "rank")
    assert dict(result.outputs[1].extra) == {"나": Fraction(1, 2)}
    outcomes.append({"case": "new_higher_ranked_row", "correct": True})

    old = Program((r,), k, "all")
    new = replace(old, rules=(replace(r, guard=("not", ischar("나"))),))
    result, _ = check_revision(old, new, "가나다", "normalization")
    assert dict(result.outputs[2].extra) == {"가": Fraction(1, 4), "다": Fraction(1, 4)}
    assert result.outputs[2].probability("가") > replay(old, "가나다").outputs[2].probability("가")
    stale_denominator = Fraction(1, 2) + Fraction(2, 6)
    assert stale_denominator != 1
    outcomes.append({"case": "normalizer_changes_unchanged_values", "correct": True,
                     "stale_denominator_mutant_mass": str(stale_denominator)})

    old = Program((Rule(0, lit(True), a, lit("가")),
                   Rule(1, lit(True), b, lit("나"))), a)
    new = replace(old, query=b)
    result, _ = check_revision(old, new, "다", "binding")
    assert set(result.rows.values()) == {(("a",), "가"), (("b",), "나")}
    assert (("a",), "나") not in result.rows.values()
    assert dict(result.outputs[0].extra) == {"나": Fraction(1, 2)}
    outcomes.append({"case": "paired_address_value", "correct": True})

    p = Program((source, replace(derived, guard=lit(True))), b)
    trace = replay(p, "가나")
    assert (0, 1) not in trace.rows and trace.rows[(1, 1)][1] == "나"
    assert not trace.outputs[0].extra
    same(Corrector(p, "가나").trace(), trace, "strict_past")
    outcomes.append({"case": "same_time_writes_not_read", "correct": True})

    p = Program((Rule(0, ischar(" "), (("word", 2),),
                      ("head", ("word", 1))),), key("가"))
    trace = replay(p, "가 나 ")
    assert trace.rows[(3, 0)] == (("가",), "나")
    same(Corrector(p, "가 나 ").trace(), trace, "raw_word_capture")
    outcomes.append({"case": "completed_raw_word_capture", "correct": True})

    assembled = ("assemble", field(lit("가"), "cho"),
                 field(lit("너"), "jung"), field(lit("각"), "jong"))
    assert evaluate(assembled, (), 0, lambda *_: []) == "걱"
    mask = ("mask", char(), "jong", 1 << 17, 1 << 17)
    p = Program((Rule(0, mask, k, assembled),), k)
    trace = replay(p, "가각간🙂")
    assert set(trace.rows) == {(1, 0), (2, 0)}
    assert all(value == "걱" for _, value in trace.rows.values())
    same(Corrector(p, "가각간🙂").trace(), trace, "raw58_mask_assembly")
    outcomes.append({"case": "actual_raw58_field_and_legal_assembly", "correct": True})

    empty = distribution([], "all")
    assert empty.valid()
    assert all(empty.probability(c) > 0 for c in ("🙂", "\n", "\t", "\u0301", EOS))
    assert not legal("\ud800")
    outcomes.append({"case": "all_unicode_scalars_and_eos", "correct": True,
                     "alphabet_size": OMEGA_SIZE})
    return outcomes


def programs_for_exhaustion():
    a, b, k = key("a"), key("b"), key("k")
    r = Rule(0, lit(True), k, char())
    source = Rule(0, ischar("가"), a, lit("나"))
    derived = Rule(1, ischar("나"), b, latest(a))
    missing = Rule(0, lit(True), k, latest(k))
    return (
        Program((r,), k),
        Program((replace(r, guard=ischar("가")),), k),
        Program((replace(r, guard=("not", ischar("가"))),), k, "latest"),
        Program((source, derived), b),
        Program((replace(source, value=lit("다")), derived), b),
        Program((missing,), k),
        Program((missing, Rule(1, ischar("가"), k, lit("다"))), k),
        Program((replace(r, address=(field(char(), "cho"),)),),
                (field(char(), "cho"),), "latest"),
    )


def exhaustive():
    programs = programs_for_exhaustion()
    transitions = ((0, 1), (1, 2), (2, 0), (3, 4), (4, 3), (5, 6), (6, 5), (0, 7))
    strings = revisions = compositions = prefix_checks = 0
    for length in range(1, 6):
        for events in itertools.product("가나다", repeat=length):
            strings += 1
            for left, right in transitions:
                check_revision(programs[left], programs[right], events,
                               f"exhaustive:{strings}:{left}>{right}")
                revisions += 1
            p = programs[3]
            full = replay(p, events)
            for split in range(length + 1):
                prefix = replay(p, events[:split])
                same(replay(p, events, prefix), full, "compose")
                compositions += 1
            perturbed = events[:-1] + (("다" if events[-1] != "다" else "가"),)
            assert replay(p, perturbed).outputs[:-1] == full.outputs[:-1]
            prefix_checks += 1
    p = programs[3]
    full = replay(p, "가나")
    independently_executed_b = replay(p, "나")
    assert full.outputs[-1] != independently_executed_b.outputs[-1]
    return {"alphabet": "가나다", "max_length": 5, "strings": strings,
            "revision_pairs": revisions, "block_compositions": compositions,
            "future_perturbations": prefix_checks,
            "independent_empty_state_block_mutant_detected": True}


def random_checks():
    rng = random.Random(20260907)
    alphabet = "가나다각강 \n🙂"
    addresses = (key("a"), key("b"), (char(),), (field(char(), "cho"),))
    guards = [lit(True), lit(False), ischar("가"), ("not", ischar("나")),
              eq(latest(key("a")), lit("다")),
              ("mask", char(), "jong", 1 << 17, 1 << 17)]
    values = [char(), char(-1), char(-2), lit("가"), lit("나"),
              latest(key("a")), latest(key("b"))]

    def rule(rid):
        return Rule(rid, rng.choice(guards), rng.choice(addresses), rng.choice(values))

    cases = semantic_edits = 0
    edit_types = Counter()
    for case in range(300):
        events = tuple(rng.choice(alphabet) for _ in range(rng.randint(1, 20)))
        rules = tuple(rule(rid) for rid in range(rng.randint(1, 3)))
        old = Program(rules, rng.choice(addresses), rng.choice(("all", "latest")))
        kind = case % 6
        if kind == 0:
            new = replace(old, rules=(replace(rules[0], guard=rng.choice(guards)),) + rules[1:])
            edit_types["guard"] += 1
        elif kind == 1:
            new = replace(old, rules=(replace(rules[0], value=rng.choice(values)),) + rules[1:])
            edit_types["value"] += 1
        elif kind == 2:
            new = replace(old, rules=(replace(rules[0], address=rng.choice(addresses)),) + rules[1:])
            edit_types["write_address"] += 1
        elif kind == 3:
            new = replace(old, rules=rules + (rule(10),))
            edit_types["add_rule"] += 1
        elif kind == 4:
            new = replace(old, rules=rules[1:])
            edit_types["delete_rule"] += 1
        else:
            new = replace(old, query=rng.choice(addresses),
                          mode="latest" if old.mode == "all" else "all")
            edit_types["query_and_mode"] += 1
        semantic_edits += old != new
        check_revision(old, new, events, f"random:{case}")
        cases += 1
    return {"seed": 20260907, "cases": cases,
            "nonidentical_program_edits": semantic_edits, "edit_types": dict(edit_types)}


def locality_and_revision_chain():
    k = key("k")
    source = Rule(0, ischar("가"), k, lit("나"))
    old = Program((source,), k)
    new = replace(old, rules=(replace(source, value=lit("다")),))
    effects = []
    for length in (8, 32, 128, 512):
        events = "가" + "나" * (length - 1)
        trace, engine = check_revision(old, new, events, "global_influence")
        assert engine.stats["changed_rows"] == 1
        assert engine.stats["changed_outputs"] == length
        effects.append({"events": length, **dict(engine.stats)})

    r0 = Rule(0, ischar("가"), key("a"), lit("나"))
    r1 = Rule(1, lit(True), key("b"), latest(key("a")))
    p0 = Program((r0, r1), key("b"))
    p1 = replace(p0, rules=(replace(r0, address=key("c")), r1))
    p2 = replace(p1, rules=(p1.rules[0], replace(r1, value=latest(key("c")))))
    p3 = replace(p2, rules=(replace(p2.rules[0], value=lit("다")), p2.rules[1]))
    events = "가나다가나"
    engine = Corrector(p0, events)
    for i, p in enumerate((p1, p2, p3, p0)):
        same(engine.revise(p), replay(p, events), f"successive_versions:{i}")
    return {"global_influence": effects, "successive_program_revisions": 4}


def main():
    start = time.perf_counter()
    report = {
        "status": "RUNNING", "scope": "CPU_CONTRACT_CHECK_ONLY",
        "natural_corpus_used": False, "learner_executed": False,
        "gpu_used": False, "new_glim_operation_adopted": False,
        "omega_size": OMEGA_SIZE,
        "shared_oracle_component": "expression semantics; direct expected-value witnesses included",
    }
    try:
        report["witnesses"] = witnesses()
        report["exhaustive"] = exhaustive()
        report["random"] = random_checks()
        report["locality"] = locality_and_revision_chain()
        report["checks"] = dict(CHECKS)
        report["mismatches"] = 0
        report["status"] = "PASS_BOUNDED_CORRECTNESS"
    except Exception:
        report["status"] = "FAIL_IMPLEMENTATION_OR_CONTRACT"
        report["error"] = traceback.format_exc()
    report["verification_wall_seconds"] = time.perf_counter() - start
    report["hashes"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), HERE / "CONTRACT.md", ENCODER_PATH)
    }
    report["limitations"] = [
        "Finite checks are not an automated universal proof.",
        "Candidate grammar is specified but no natural rule discovery learner is implemented.",
        "Runtime is verifier duration, not a cold-versus-incremental benchmark.",
        "One changed rule initially seeds all its event nodes; this is linear work.",
        "Raw58 ownership, ordinary-jamo controls, natural BPC, total memory and energy are unmeasured.",
    ]
    destination = HERE / "RESULT.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if report["status"] == "PASS_BOUNDED_CORRECTNESS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
