"""Causal competition between bound and unbound reads of one shared ledger."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

OLD = Path(__file__).resolve().parent.parent / "_glim_program_discovery_check_20260909"
sys.path.insert(0, str(OLD))
import program_discovery as core
sys.path.pop(0)

MODES = ("BIND", "POOL")
ALPHAS = core.ALPHAS
LN2 = math.log(2)


def shared_read(vm):
    """Two reads before one observe(); no second ledger or write."""
    bound = tuple(sorted(vm.query().items()))
    p = vm.program
    if len(vm.done) != 2 or vm.key(vm.done[p.query_form[1]]) != vm.key(p.query_guard):
        return bound, ()
    originals = {vm.nodes[version].origin: vm.nodes[version].word for version in vm.latest.values()}
    chars = Counter()
    for word in originals.values():
        if word.startswith(vm.current):
            chars[word[len(vm.current)] if len(vm.current) < len(word) else "\n"] += 1
    total = sum(chars.values())
    return bound, tuple(sorted((c, n / total) for c, n in chars.items())) if total else ()


def distribution_probability(base, masses, queries, target):
    p0 = base.probability(target)
    active, result = 0., 0.
    for k, pair in enumerate(queries):
        for mode, q in enumerate(pair):
            if q:
                mass = masses[mode][k]
                active += mass
                result += mass * sum(prob for c, prob in q if c == target)
    if active > 15 / 16 + 1e-10:
        raise ValueError("Mixture mass exceeds the legal confidence cap")
    return (1 - active) * p0 + result


def prior_logs(count, kind="COMBINED"):
    priors = [.5]
    for name in MODES:
        total = .25 if kind == "COMBINED" else (.5 if name == kind else 0.)
        priors.extend([total / (count * 15)] * (count * 15))
    return [math.log(p) if p else -math.inf for p in priors]


def summarize(log_weights, count):
    weights = [math.exp(w) for w in log_weights]
    masses = [[0.] * count for _ in MODES]
    program_posteriors = [[0.] * count for _ in MODES]
    for mode in range(2):
        for k in range(count):
            offset = 1 + (mode * count + k) * 15
            row = weights[offset:offset + 15]
            masses[mode][k] = math.fsum(w * a for w, a in zip(row, ALPHAS))
            program_posteriors[mode][k] = math.fsum(row)
    return {"baseline_posterior": weights[0], "mode_posterior": {
                name: math.fsum(program_posteriors[m]) for m, name in enumerate(MODES)},
            "program_posterior": program_posteriors, "alpha_masses": masses}


def batch_posterior(delta_bits, count, kind="COMBINED"):
    terms = [w - d * LN2 for w, d in zip(prior_logs(count, kind), delta_bits)]
    high = max(terms)
    z = high + math.log(math.fsum(math.exp(t - high) for t in terms))
    log_weights = [w - z for w in terms]
    # JSON does not need non-finite values for excluded control branches.
    return {"kind": kind, "log_weights": [None if w == -math.inf else w for w in log_weights],
            "training_gain_bits": z / LN2, **summarize(log_weights, count)}


@dataclass(frozen=True)
class Prediction:
    event_id: str
    sequence: int
    queries: tuple
    masses: tuple

    def fingerprint(self):
        return core.digest(asdict(self))


class Learner:
    def __init__(self, programs, base):
        self.programs = programs
        self.base = base
        self.count = len(programs)
        if not self.count:
            raise ValueError("A locked candidate bank is required")
        self.log_weights = prior_logs(self.count)
        self.delta_bits = [0.] * len(self.log_weights)
        self.base_bits, self.online_bits = 0., 0.
        self.sequence = 0
        self.credits = {}
        self.pending = None
        self.cached_summary = summarize(self.log_weights, self.count)

    def predict(self, event_id, queries):
        if self.pending is not None or event_id in self.credits or not event_id:
            raise ValueError("Prediction identity or ordering error")
        if len(queries) != self.count:
            raise ValueError("Wrong program bank")
        queries = tuple(tuple(tuple(q) for q in pair) for pair in queries)
        for pair in queries:
            if len(pair) != 2:
                raise ValueError("Both query modes are required")
            for q in pair:
                if q and (abs(sum(p for _, p in q) - 1) > 1e-10 or
                          any(not core.legal(c) or p <= 0 for c, p in q)):
                    raise ValueError("Invalid read distribution")
        masses = tuple(tuple(row) for row in self.cached_summary["alpha_masses"])
        self.pending = Prediction(event_id, self.sequence, queries, masses)
        return self.pending

    def probability(self, ticket, target):
        return distribution_probability(self.base, ticket.masses, ticket.queries, target)

    def credit(self, ticket, target):
        if not core.legal(target):
            raise ValueError("Invalid observed target")
        identity = [ticket.fingerprint(), target]
        if ticket.event_id in self.credits:
            if self.credits[ticket.event_id] != identity:
                raise ValueError("Conflicting repeated feedback")
            return False
        if ticket is not self.pending or ticket.sequence != self.sequence:
            raise ValueError("Feedback must follow its frozen prediction")
        p0 = self.base.probability(target)
        prediction = self.probability(ticket, target)
        increments = [0.] * len(self.log_weights)
        any_active = False
        for mode in range(2):
            for k, pair in enumerate(ticket.queries):
                q = pair[mode]
                if not q:
                    continue
                any_active = True
                ratio = sum(prob for c, prob in q if c == target) / p0
                offset = 1 + (mode * self.count + k) * 15
                for a, alpha in enumerate(ALPHAS):
                    increments[offset + a] = math.log((1 - alpha) + alpha * ratio)
        if any_active:
            terms = [w + inc for w, inc in zip(self.log_weights, increments)]
            high = max(terms)
            z = high + math.log(math.fsum(math.exp(v - high) for v in terms))
            assert abs(math.log(prediction / p0) - z) < 1e-9
            self.log_weights = [v - z for v in terms]
            self.delta_bits = [d - inc / LN2 for d, inc in zip(self.delta_bits, increments)]
            self.cached_summary = summarize(self.log_weights, self.count)
        self.base_bits -= math.log2(p0)
        self.online_bits -= math.log2(prediction)
        self.credits[ticket.event_id] = identity
        self.sequence += 1
        self.pending = None
        return True

    def snapshot(self):
        if self.pending is not None:
            raise ValueError("Snapshot after pending feedback")
        return {"schema": 1, "programs": [asdict(p) for p in self.programs], "base": self.base.snapshot(),
                "log_weights": self.log_weights[:], "delta_bits": self.delta_bits[:],
                "sequence": self.sequence, "base_bits": self.base_bits, "online_bits": self.online_bits,
                "credits": dict(self.credits), "summary": self.cached_summary,
                "alphas": ALPHAS, "modes": MODES}

    @classmethod
    def restore(cls, state):
        if state["schema"] != 1 or tuple(state["alphas"]) != ALPHAS or tuple(state["modes"]) != MODES:
            raise ValueError("Incompatible state")
        obj = cls([core.Program.restore(p) for p in state["programs"]], core.Base(state=state["base"]))
        for key in ("log_weights", "delta_bits", "sequence", "base_bits", "online_bits", "credits"):
            setattr(obj, key, state[key])
        obj.cached_summary = summarize(obj.log_weights, obj.count)
        return obj


def fit(programs, documents, base, budget):
    core.validate_documents(documents)
    learner = Learner(programs, base)
    trace = []
    for doc in documents:
        vms = [core.VM(p, doc["id"]) for p in programs]
        for pos, target in enumerate(list(doc["text"]) + [core.EOS]):
            queries = tuple(shared_read(vm) for vm in vms)
            ticket = learner.predict(f"{doc['id']}:{pos}", queries)
            learner.credit(ticket, target)
            if target != core.EOS:
                for vm in vms:
                    vm.observe(target)
        trace.append({"document": doc["id"], "sequence": learner.sequence,
                      "base_bits": learner.base_bits, "online_bits": learner.online_bits,
                      "mode_posterior": learner.cached_summary["mode_posterior"]})
        budget((len(doc["text"]) + 1) * (2 * len(programs) + 1))
    state = learner.snapshot()
    batch = batch_posterior(state["delta_bits"], len(programs))
    weight_error = max(abs(a - b) for a, b in zip(state["log_weights"], batch["log_weights"]))
    assert weight_error < 1e-8
    assert abs(learner.base_bits - batch["training_gain_bits"] - learner.online_bits) < 1e-8
    assert learner.online_bits <= learner.base_bits + 1 + 1e-8
    return state, trace, {"batch_log_weight_max_error": weight_error,
                          "batch_online_bits_error": learner.base_bits - batch["training_gain_bits"] - learner.online_bits}


def score(programs, documents, metadata, base, models, budget):
    core.validate_documents(documents)
    results = {name: {"totals": Counter(), "documents": [], "query_first": []} for name in models}
    query_accuracy = Counter()
    for doc in documents:
        vms = [core.VM(p, doc["id"]) for p in programs]
        queries_meta = metadata[doc["id"]]["queries"]
        firsts = {q["start"]: q for q in queries_meta}
        expected_word_positions = {q["start"] + j: (q["start"], char)
                                   for q in queries_meta if q["kind"] == "snapshot"
                                   for j, char in enumerate(q["word"] + "\n")}
        correct_words = {q["start"]: True for q in queries_meta if q["kind"] == "snapshot"}
        top = max(range(len(programs)), key=lambda k: sum(models["COMBINED"]["program_posterior"][m][k] for m in range(2)))
        doc_scores = {name: Counter() for name in models}
        base_raw, base_eos = 0., 0.
        for pos, target in enumerate(list(doc["text"]) + [core.EOS]):
            queries = tuple(shared_read(vm) for vm in vms)
            if pos in expected_word_positions:
                start, char = expected_word_positions[pos]
                correct_words[start] &= dict(queries[top][0]).get(char, 0) == 1.
            base_bits = -math.log2(base.probability(target))
            if target == core.EOS:
                base_eos += base_bits
            else:
                base_raw += base_bits
            for name, model in models.items():
                prob = distribution_probability(base, model["alpha_masses"], queries, target)
                assert 0 < prob <= 1 + 1e-12
                bits = -math.log2(prob)
                field = "eos_bits" if target == core.EOS else "raw_bits"
                doc_scores[name][field] += bits
                if pos in firsts:
                    kind = firsts[pos]["kind"]
                    doc_scores[name][f"first_{kind}_bits"] += bits
                    doc_scores[name][f"first_{kind}_count"] += 1
                    results[name]["query_first"].append({"document": doc["id"], "position": pos,
                        "kind": kind, "target": target, "probability": prob, "base_probability": base.probability(target)})
            if target != core.EOS:
                for vm in vms:
                    vm.observe(target)
        query_accuracy["correct"] += sum(correct_words.values())
        query_accuracy["count"] += len(correct_words)
        for name, values in doc_scores.items():
            values.update({"raw_chars": len(doc["text"]), "eos_count": 1,
                           "base_raw_bits": base_raw, "base_eos_bits": base_eos})
            results[name]["totals"].update(values)
            results[name]["documents"].append({"document": doc["id"], **dict(values)})
        budget((len(doc["text"]) + 1) * len(models) * (2 * len(programs) + 1))
    for item in results.values():
        t = dict(item["totals"])
        t["total_bits"] = t["raw_bits"] + t["eos_bits"]
        t["raw_bpc"] = t["raw_bits"] / t["raw_chars"]
        t["total_bits_per_raw_char"] = t["total_bits"] / t["raw_chars"]
        item["totals"] = t
    return results, dict(query_accuracy)
