"""Raw-text selection of supplied write/copy/read instructions, not a general LM."""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("glim_discovery_encoder", ROOT / "glim_encoder.py")
encoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encoder)
EOS = "<EOS>"
OMEGA = 0x110000 - 0x800 + 1
ALPHAS = tuple(i / 16 for i in range(1, 16))
FORMS = tuple(itertools.permutations(range(3)))  # key, guard, value indices
QUERY_FORMS = ((0, 1, 2), (1, 0, 2))  # all required inputs precede target


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(stable(value).encode("utf-8")).hexdigest()


def legal(target):
    return target == EOS or (isinstance(target, str) and len(target) == 1
                            and not 0xD800 <= ord(target) <= 0xDFFF)


@lru_cache(maxsize=4096)
def bit_word(word):
    result = []
    for c in word:
        if not legal(c):
            raise ValueError("Invalid Unicode scalar")
        bits = encoder.encode_syllable(c)
        result.append((1 << 58) | int(bits, 2) if bits is not None else ord(c))
    return tuple(result)


@dataclass(frozen=True)
class Program:
    direct_guard: str
    direct_form: tuple
    copy_guard: str | None
    copy_form: tuple | None
    query_guard: str
    query_form: tuple

    @property
    def identity(self):
        return digest(asdict(self))[:16]

    @classmethod
    def restore(cls, obj):
        return cls(obj["direct_guard"], tuple(obj["direct_form"]), obj["copy_guard"],
                   tuple(obj["copy_form"]) if obj["copy_form"] is not None else None,
                   obj["query_guard"], tuple(obj["query_form"]))


def rows(text):
    for index, line in enumerate(text.splitlines(keepends=True)):
        if not line.endswith("\n"):
            continue
        words = line[:-1].split(" ")
        if len(words) == 3 and all(words):
            yield index, tuple(words)


def validate_documents(documents):
    if len({d["id"] for d in documents}) != len(documents):
        raise ValueError("Document identities must be unique")
    for doc in documents:
        if set(doc) != {"id", "text"} or not doc["text"].endswith("\n"):
            raise ValueError("This diagnostic accepts raw, newline-terminated documents only")
        if not all(legal(c) for c in doc["text"]):
            raise ValueError("Invalid scalar in raw input")


def propose(documents, limit=64):
    """Only raw document IDs/text enter; no generator roles or desired guards."""
    validate_documents(documents)
    document_frequency = Counter()
    for doc in documents:
        document_frequency.update(set(doc["text"].split()))
    eligible = {w for w, n in document_frequency.items() if n * 2 >= len(documents)}
    support = {}

    def add(program, docid, witness):
        entry = support.setdefault(program, {"documents": set(), "witnesses": set()})
        entry["documents"].add(docid)
        entry["witnesses"].add((docid,) + witness)

    for doc in documents:
        past = []
        indirect = defaultdict(list)
        for t, words in rows(doc["text"]):
            for qform in QUERY_FORMS:
                key, guard, value = (words[i] for i in qform)
                if guard not in eligible:
                    continue
                for si, sk, sg, sv, sf in past:
                    if sk == key and sv == value and sg != guard:
                        add(Program(sg, sf, None, None, guard, qform), doc["id"], (si, t))
                for si, ci, sg, sf, cg, cf in indirect.get((key, value), ()):
                    if len({sg, cg, guard}) == 3:
                        add(Program(sg, sf, cg, cf, guard, qform), doc["id"], (si, ci, t))
            views = []
            for form in FORMS:
                key, guard, value = (words[i] for i in form)
                if guard in eligible:
                    views.append((t, key, guard, value, form))
            for _, key, guard, value, form in views:
                for si, sk, sg, sv, sf in past:
                    if sk == value and sg != guard and sk != key:
                        indirect[(key, sv)].append((si, t, sg, sf, guard, form))
            past.extend(views)
    ordered = sorted(support, key=lambda p: (-len(support[p]["documents"]),
                     -len(support[p]["witnesses"]), len(stable(asdict(p)).encode("utf-8")),
                     stable(asdict(p))))
    selected = ordered[:limit]
    return selected, [{"program": asdict(p), "id": p.identity,
                       "support_documents": len(support[p]["documents"]),
                       "support_witnesses": len(support[p]["witnesses"]),
                       "witness_examples": sorted(support[p]["witnesses"])[:4]}
                      for p in selected], {"eligible_literals": sorted(eligible),
                                          "total_supported_candidates": len(ordered)}


@dataclass(frozen=True)
class Node:
    version: str
    word: str
    origin: str
    parent: str | None
    link_key: str | None


class VM:
    def __init__(self, program, docid, mode="BIND", key_mode="bits"):
        self.program, self.docid, self.mode, self.key_mode = program, docid, mode, key_mode
        self.latest, self.nodes = {}, {}
        self.done, self.current = [], ""
        self.line_index = 0
        self.writes = []

    def key(self, text):
        return bit_word(text) if self.key_mode == "bits" else text

    def resolve(self, key, seen=None):
        seen = set() if seen is None else seen
        encoded = self.key(key)
        if encoded in seen or encoded not in self.latest:
            return None
        seen.add(encoded)
        node = self.nodes[self.latest[encoded]]
        if self.mode == "LIVE" and node.link_key is not None:
            return self.resolve(node.link_key, seen)
        return node

    def query(self):
        p = self.program
        if len(self.done) != 2 or self.key(self.done[p.query_form[1]]) != self.key(p.query_guard):
            return {}
        key = self.done[p.query_form[0]]
        if self.mode == "POOL":
            # A copy does not become another independent source vote.
            unique = {}
            for version in self.latest.values():
                node = self.nodes[version]
                unique[node.origin] = node.word
            options = list(unique.values())
        else:
            node = self.resolve(key)
            options = [] if node is None else [node.word]
        chars = Counter()
        for word in options:
            if word.startswith(self.current):
                chars[word[len(self.current)] if len(self.current) < len(word) else "\n"] += 1
        total = sum(chars.values())
        return {c: n / total for c, n in chars.items()} if total else {}

    def observe(self, char):
        if not legal(char) or char == EOS:
            raise ValueError("observe accepts one Unicode scalar; EOS has no write")
        if char == " ":
            self.done.append(self.current)
            self.current = ""
        elif char == "\n":
            words = self.done + [self.current]
            if len(words) == 3 and all(words):
                p = self.program
                direct = self.key(words[p.direct_form[1]]) == self.key(p.direct_guard)
                copy = p.copy_guard is not None and self.key(words[p.copy_form[1]]) == self.key(p.copy_guard)
                version = f"{self.docid}:{self.line_index}"
                if direct and not copy:
                    key, _, value = (words[i] for i in p.direct_form)
                    node = Node(version, value, version, None, None)
                    self.nodes[version] = node
                    self.latest[self.key(key)] = version
                    self.writes.append({"key": key, "kind": "direct", **asdict(node)})
                elif copy and not direct and self.mode != "NO_COPY":
                    key, _, source = (words[i] for i in p.copy_form)
                    old = self.resolve(source)
                    if old is not None:
                        node = Node(version, old.word, old.origin, old.version, source)
                        self.nodes[version] = node
                        self.latest[self.key(key)] = version
                        self.writes.append({"key": key, "kind": "copy", **asdict(node)})
            self.done, self.current = [], ""
            self.line_index += 1
        else:
            self.current += char

    def snapshot(self):
        return {"program": asdict(self.program), "docid": self.docid, "mode": self.mode,
                "key_mode": self.key_mode, "done": self.done[:], "current": self.current,
                "line_index": self.line_index, "nodes": [asdict(n) for n in self.nodes.values()],
                "latest": [[k, v] for k, v in self.latest.items()], "writes": self.writes[:]}

    @classmethod
    def restore(cls, obj):
        vm = cls(Program.restore(obj["program"]), obj["docid"], obj["mode"], obj["key_mode"])
        vm.done, vm.current, vm.line_index = obj["done"][:], obj["current"], obj["line_index"]
        vm.nodes = {n["version"]: Node(**n) for n in obj["nodes"]}
        vm.latest = {(tuple(k) if vm.key_mode == "bits" else k): v for k, v in obj["latest"]}
        vm.writes = obj["writes"][:]
        return vm


class Base:
    def __init__(self, documents=None, state=None):
        if state is None:
            self.counts = Counter()
            for doc in documents:
                self.counts.update(doc["text"])
                self.counts[EOS] += 1
        else:
            self.counts = Counter(state["counts"])
        self.total = sum(self.counts.values())

    def probability(self, target):
        if not legal(target):
            raise ValueError("Invalid target")
        return (self.counts[target] + 1 / OMEGA) / (self.total + 1)

    def snapshot(self):
        return {"counts": dict(self.counts), "total": self.total, "omega": OMEGA}


def fit(programs, documents, base, mode, budget):
    validate_documents(documents)
    delta = [[0.0] * len(ALPHAS) for _ in programs]
    base_bits = sum(-math.log2(base.probability(c)) for d in documents for c in d["text"])
    base_bits += len(documents) * -math.log2(base.probability(EOS))
    budget(sum(len(d["text"]) + 1 for d in documents))
    active = [0] * len(programs)
    for k, program in enumerate(programs):
        for doc in documents:
            vm = VM(program, doc["id"], mode)
            for char in doc["text"]:
                q = vm.query()
                if q:
                    active[k] += 1
                    ratio = q.get(char, 0) / base.probability(char)
                    for a, alpha in enumerate(ALPHAS):
                        delta[k][a] -= math.log2((1 - alpha) + alpha * ratio)
                vm.observe(char)
            budget(len(doc["text"]))
    prior = .5 / (len(programs) * len(ALPHAS))
    terms = [math.log(.5)] + [math.log(prior) - d * math.log(2) for row in delta for d in row]
    high = max(terms)
    log_z = high + math.log(math.fsum(math.exp(t - high) for t in terms))
    weights = [math.exp(t - log_z) for t in terms]
    masses, probabilities = [], []
    for k in range(len(programs)):
        row = weights[1 + k * len(ALPHAS):1 + (k + 1) * len(ALPHAS)]
        masses.append(math.fsum(w * a for w, a in zip(row, ALPHAS)))
        probabilities.append(math.fsum(row))
    assert abs(math.fsum(weights) - 1) < 1e-10
    return {"mode": mode, "baseline_posterior": weights[0], "program_posterior": probabilities,
            "alpha_masses": masses, "branch_weights": weights[1:], "branch_delta_bits": delta,
            "active_prediction_events": active, "base_bits": base_bits,
            "training_sequence_mixture_bits": base_bits - log_z / math.log(2),
            "program_ids": [p.identity for p in programs]}


def score(programs, documents, metadata, base, masses, mode, budget):
    validate_documents(documents)
    totals = Counter()
    by_doc, query_details = [], []
    for doc in documents:
        vms = [VM(p, doc["id"], mode) for p in programs]
        marks = metadata[doc["id"]]["queries"]
        first = {m["start"]: m for m in marks}
        doc_bits, base_bits = 0.0, 0.0
        for pos, char in enumerate(doc["text"]):
            p0 = base.probability(char)
            mass, outcome_mass = 0.0, 0.0
            for weight, vm in zip(masses, vms):
                q = vm.query()
                if q:
                    mass += weight
                    outcome_mass += weight * q.get(char, 0)
                vm.observe(char)
            probability = (1 - mass) * p0 + outcome_mass
            if not 0 < probability <= 1 + 1e-12 or mass > 15 / 16 + 1e-10:
                raise AssertionError("Invalid mixture")
            bits = -math.log2(probability)
            doc_bits += bits
            base_bits -= math.log2(p0)
            if pos in first:
                kind = first[pos]["kind"]
                totals[f"query_first_{kind}_bits"] += bits
                totals[f"query_first_{kind}_count"] += 1
                query_details.append({"docid": doc["id"], "position": pos, "kind": kind,
                                      "target": char, "probability": probability})
        eos_bits = -math.log2(base.probability(EOS))
        totals["raw_chars"] += len(doc["text"])
        totals["raw_bits"] += doc_bits
        totals["eos_bits"] += eos_bits
        totals["eos_count"] += 1
        totals["base_raw_bits"] += base_bits
        by_doc.append({"id": doc["id"], "raw_chars": len(doc["text"]), "raw_bits": doc_bits,
                       "eos_bits": eos_bits})
        budget(len(doc["text"]) * (len(programs) + 1) + 1)
    totals["total_bits"] = totals["raw_bits"] + totals["eos_bits"]
    totals["raw_bpc"] = totals["raw_bits"] / totals["raw_chars"]
    totals["total_bits_per_raw_char"] = totals["total_bits"] / totals["raw_chars"]
    return {"totals": dict(totals), "documents": by_doc, "query_first": query_details}
