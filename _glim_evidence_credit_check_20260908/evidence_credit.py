"""A provenance ledger and finite Bayesian calibration component, not an LM."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ENCODER_PATH = Path(__file__).resolve().parent.parent / "glim_encoder.py"
spec = importlib.util.spec_from_file_location("glim_credit_canonical_encoder", ENCODER_PATH)
encoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encoder)
EOS = "<EOS>"
OMEGA = 0x110000 - 0x800 + 1
ESCAPE = 1 / 4096
ALPHAS = tuple(i / 16 for i in range(16))
PRIORS = (0.5,) + (1 / 30,) * 15


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def legal(value):
    return value == EOS or (isinstance(value, str) and len(value) == 1 and not 0xD800 <= ord(value) <= 0xDFFF)


def base_probability(target):
    if not legal(target):
        raise ValueError("Not a Unicode scalar or EOS")
    return ESCAPE / OMEGA + ((1 - ESCAPE) / 2 if target in ("가", "나") else 0)


def cue_key(cue):
    if not isinstance(cue, str) or len(cue) != 1 or not legal(cue):
        raise ValueError("A cue must be one observed scalar")
    bits = encoder.encode_syllable(cue)
    # Canonical [cho:21][jung:14][jong:23], never a learned embedding.
    return int(bits, 2) >> 37 if bits is not None else None


def mixture_probability(alpha, counts, target):
    p0 = base_probability(target)
    total = sum(n for _, n in counts)
    if not total:
        return p0
    q = sum(n for c, n in counts if c == target) / total
    return (1 - alpha) * p0 + alpha * q


class EvidenceLedger:
    def __init__(self):
        self.events = {}
        self.aliases = {}
        self.by_key = {}
        self.counts = {}
        self.bag_counts = {}

    def observe(self, event_id, key, target):
        if not isinstance(event_id, str) or not event_id or not isinstance(key, int) or not legal(target):
            raise ValueError("Invalid observed event")
        payload = (key, target)
        if event_id in self.aliases:
            raise ValueError("An alias cannot become a new observation")
        if event_id in self.events:
            if self.events[event_id] != payload:
                raise ValueError("Conflicting observation identity")
            return False
        self.events[event_id] = payload
        self.by_key.setdefault(key, set()).add(event_id)
        self.counts.setdefault(key, Counter())[target] += 1
        self.bag_counts.setdefault(key, Counter())[target] += 1
        return True

    def root(self, event_id):
        visited = set()
        while event_id in self.aliases:
            if event_id in visited:
                raise ValueError("Cyclic provenance")
            visited.add(event_id)
            event_id = self.aliases[event_id]
        if event_id not in self.events:
            raise ValueError("Unknown provenance source")
        return event_id

    def derive(self, alias_id, source_id):
        if not isinstance(alias_id, str) or not alias_id or alias_id in self.events:
            raise ValueError("Invalid alias identity")
        if alias_id in self.aliases:
            if self.aliases[alias_id] != source_id:
                raise ValueError("Conflicting alias identity")
            return False
        root = self.root(source_id)
        self.aliases[alias_id] = source_id
        key, target = self.events[root]
        self.bag_counts[key][target] += 1
        return True

    def read(self, key, *, bag=False):
        table = self.bag_counts if bag else self.counts
        return tuple(sorted(table.get(key, {}).items()))

    def origins(self, key):
        return tuple(sorted(self.by_key.get(key, ())))

    def snapshot(self):
        # Derived indices remain in RAM; the serialized source records rebuild them.
        return {"events": [[eid, k, y] for eid, (k, y) in self.events.items()],
                "aliases": [[aid, src] for aid, src in self.aliases.items()]}

    @classmethod
    def restore(cls, state):
        obj = cls()
        for eid, key, target in state["events"]:
            obj.observe(eid, key, target)
        for aid, source in state["aliases"]:
            obj.derive(aid, source)
        return obj

    def compose(self, other):
        obj = self.restore(self.snapshot())
        for eid, (key, target) in other.events.items():
            obj.observe(eid, key, target)
        for aid, source in other.aliases.items():
            obj.derive(aid, source)
        return obj


@dataclass(frozen=True)
class Prediction:
    event_id: str
    sequence: int
    cue: str
    key: int | None
    alpha: float
    counts: tuple
    origins: tuple

    def probability(self, target):
        return mixture_probability(self.alpha, self.counts, target)

    def fingerprint(self):
        return digest(asdict(self))


class CreditLearner:
    def __init__(self, ledger):
        self.ledger = ledger
        self.log_weights = [math.log(p) for p in PRIORS]
        self.credits = {}
        self.pending = None
        self.sequence = 0
        self.cumulative_bits = 0.0
        self.base_bits = 0.0
        self.expert_bits = [0.0] * len(ALPHAS)

    @property
    def alpha(self):
        return math.fsum(math.exp(w) * a for w, a in zip(self.log_weights, ALPHAS))

    def predict(self, event_id, cue):
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("A prediction needs an explicit observation identity")
        if self.pending is not None:
            raise ValueError("Observe the pending prediction before issuing the next one")
        if event_id in self.credits:
            raise ValueError("This prediction event was already observed")
        key = cue_key(cue)
        self.pending = Prediction(event_id, self.sequence, cue, key, self.alpha,
                                  self.ledger.read(key), self.ledger.origins(key))
        return self.pending

    def credit(self, ticket, target):
        if not legal(target):
            raise ValueError("Invalid observed target")
        identity = (ticket.fingerprint(), target)
        if ticket.event_id in self.credits:
            if self.credits[ticket.event_id] != identity:
                raise ValueError("Conflicting repeated feedback")
            return False
        if ticket is not self.pending or ticket.sequence != self.sequence:
            raise ValueError("Feedback must follow its actual pending prediction")
        likelihood = [mixture_probability(a, ticket.counts, target) for a in ALPHAS]
        mixture = ticket.probability(target)
        assert abs(mixture - math.fsum(math.exp(w) * p for w, p in zip(self.log_weights, likelihood))) < 1e-12
        if ticket.counts:
            terms = [w + math.log(p) for w, p in zip(self.log_weights, likelihood)]
            largest = max(terms)
            normalizer = largest + math.log(math.fsum(math.exp(v - largest) for v in terms))
            self.log_weights = [v - normalizer for v in terms]
        self.cumulative_bits -= math.log2(mixture)
        self.base_bits -= math.log2(base_probability(target))
        self.expert_bits = [v - math.log2(p) for v, p in zip(self.expert_bits, likelihood)]
        self.credits[ticket.event_id] = identity
        self.sequence += 1
        self.pending = None
        return True

    def frozen_probability(self, cue, target):
        return mixture_probability(self.alpha, self.ledger.read(cue_key(cue)), target)

    def snapshot(self):
        if self.pending is not None:
            raise ValueError("Snapshot after the pending outcome has arrived")
        return {"schema": 1, "ledger": self.ledger.snapshot(), "log_weights": self.log_weights[:],
                "credits": {k: list(v) for k, v in self.credits.items()}, "sequence": self.sequence,
                "cumulative_bits": self.cumulative_bits, "base_bits": self.base_bits,
                "expert_bits": self.expert_bits[:], "alphas": ALPHAS, "priors": PRIORS,
                "omega": OMEGA, "base_escape": ESCAPE}

    @classmethod
    def restore(cls, state):
        if (state["schema"] != 1 or tuple(state["alphas"]) != ALPHAS or
            tuple(state["priors"]) != PRIORS or state["omega"] != OMEGA or state["base_escape"] != ESCAPE):
            raise ValueError("Incompatible component state")
        obj = cls(EvidenceLedger.restore(state["ledger"]))
        obj.log_weights = list(state["log_weights"])
        obj.credits = {k: tuple(v) for k, v in state["credits"].items()}
        obj.sequence = state["sequence"]
        obj.cumulative_bits = state["cumulative_bits"]
        obj.base_bits = state["base_bits"]
        obj.expert_bits = list(state["expert_bits"])
        if (len(obj.log_weights) != len(ALPHAS) or len(obj.expert_bits) != len(ALPHAS) or
            obj.sequence != len(obj.credits) or any(not math.isfinite(w) for w in obj.log_weights) or
            abs(math.fsum(math.exp(w) for w in obj.log_weights) - 1) > 1e-12):
            raise ValueError("Invalid learned state")
        return obj
