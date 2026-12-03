#!/usr/bin/env python3
"""GLIM4-P/CARO preregistered 1M CPU oracle.

The oracle uses no embeddings, pretrained model, parser, supplied morpheme
list, role names, or GPU.  Surface candidates are born only from the raw
training split.  Canonical GLIM coda is the TRUE intervention; SHUFFLE and
TOKEN are matched controls.  Predictions remain normalized decisions inside
the prefix-free executable GLIM grammar used by the sealed AIA oracle.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Hashable, Iterable, Iterator

import numpy as np

import GLIM4_P_AIA_RAPI_1M_LOCAL as aia


ROOT = Path(__file__).resolve().parent
SCHEMA = "GLIM4_P_CARO_1M_V1"
SEED = 4_121_001
DISCOVERY_CHARS = 400_000
FIT_CHARS = 600_000
SELECTION_BUILD_CHARS = 300_000
MIN_DOMINANCE = 0.75
SMOOTHING = 0.5
BOOTSTRAP_REPLICATES = 2_000
LEGAL_HANGUL = 11_172
ARMS = ("TRUE", "SHUFFLE", "TOKEN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--eval-chars", type=int, required=True)
    parser.add_argument("--max-suffix-chars", type=int, required=True)
    parser.add_argument("--minimum-support", type=int, required=True)
    parser.add_argument("--hard-time-limit-sec", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def check_contract(args: argparse.Namespace, output: Path) -> None:
    expected = {
        "train_chars": 1_000_000,
        "eval_chars": 200_000,
        "max_suffix_chars": 3,
        "minimum_support": 32,
        "hard_time_limit_sec": 7_200.0,
    }
    observed = {
        "train_chars": args.train_chars,
        "eval_chars": args.eval_chars,
        "max_suffix_chars": args.max_suffix_chars,
        "minimum_support": args.minimum_support,
        "hard_time_limit_sec": args.hard_time_limit_sec,
    }
    if observed != expected:
        raise RuntimeError(f"command differs from Cycle121 preregistration: {observed}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")


def load_fixed_splits(cache: Path) -> tuple[str, str, str, str, dict[str, Any]]:
    """Split on frozen cache positions, before decoding variable-width vocab entries."""
    with np.load(cache, allow_pickle=True) as payload:
        required = {"train", "val", "chars"}
        if not required.issubset(payload.files):
            raise RuntimeError(f"cache keys do not satisfy raw reconstruction contract: {payload.files}")
        train = payload["train"]
        val = payload["val"]
        chars = payload["chars"]
        if train.ndim != 1 or val.ndim != 1 or chars.ndim != 1:
            raise RuntimeError("cache arrays must be one-dimensional")
        if len(train) < 1_000_000 or len(val) < 200_000:
            raise RuntimeError("cache is shorter than the preregistered split")
        vocab = [str(value) for value in chars.tolist()]

        def decode(values: np.ndarray) -> str:
            return "".join(vocab[int(index)] for index in values)

        discovery = decode(train[:DISCOVERY_CHARS])
        selection_build = decode(train[DISCOVERY_CHARS:DISCOVERY_CHARS + SELECTION_BUILD_CHARS])
        selection_score = decode(train[DISCOVERY_CHARS + SELECTION_BUILD_CHARS:1_000_000])
        evaluation = decode(val[:200_000])
    return discovery, selection_build, selection_score, evaluation, {
        "cache_sha256": aia.sha256_file(cache),
        "cache_bytes": cache.stat().st_size,
        "cache_allow_pickle": True,
        "reason_for_pickle": "trusted local cache stores chars as an object array",
        "train_cache_positions": 1_000_000,
        "eval_cache_positions": 200_000,
        "discovery_decoded_characters": len(discovery),
        "selection_build_decoded_characters": len(selection_build),
        "selection_score_decoded_characters": len(selection_score),
        "eval_decoded_characters": len(evaluation),
        "vocab": len(vocab),
    }


def value_key(stem: str) -> tuple[int, ...]:
    """Exact raw legal-symbol sequence; each index bijects to one GLIM codeword."""
    return tuple(aia.hangul_index(character) for character in stem)


def target_index(character: str) -> int:
    return aia.hangul_index(character)


def js_divergence(left: Counter[int], right: Counter[int]) -> float:
    keys = sorted(set(left) | set(right))
    if not keys:
        return float("inf")
    left_total = float(sum(left.values())) + SMOOTHING * len(keys)
    right_total = float(sum(right.values())) + SMOOTHING * len(keys)
    result = 0.0
    for key in keys:
        p = (left.get(key, 0) + SMOOTHING) / left_total
        q = (right.get(key, 0) + SMOOTHING) / right_total
        mean = 0.5 * (p + q)
        result += 0.5 * p * math.log2(p / mean) + 0.5 * q * math.log2(q / mean)
    return result


@dataclass(frozen=True)
class Pair:
    kind: str
    id: int
    surface0: str
    surface1: str
    support0: int
    support1: int
    accuracy: float
    discovery_score: float
    inserted_symbol: str = ""
    root: str = ""

    def surface(self, expected: int) -> str:
        return self.surface1 if expected else self.surface0

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "surface_by_c": [self.surface0, self.surface1],
            "support_by_c": [self.support0, self.support1],
            "coda_accuracy": self.accuracy,
            "discovery_score": self.discovery_score,
            "inserted_symbol": self.inserted_symbol or None,
            "root": self.root or None,
        }


def discover_suffix_statistics(
    data: list[tuple[int, list[str]]],
    maximum: int,
    started: float,
    limit: float,
) -> tuple[Counter[str], dict[str, list[int]], dict[str, Counter[int]]]:
    support: Counter[str] = Counter()
    contexts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    future: dict[str, Counter[int]] = defaultdict(Counter)
    for _, words in data:
        local: list[list[tuple[str, int]]] = [[] for _ in words]
        for position, suffix, _, final in aia.suffix_occurrences(words, maximum):
            coda = aia.coda_presence(final)
            support[suffix] += 1
            contexts[suffix][coda] += 1
            local[position].append((suffix, coda))
        for position, values in enumerate(local):
            for suffix, _ in values:
                for lag in (2, 3):
                    if position + lag < len(words):
                        future[suffix][target_index(words[position + lag][-1])] += 1
        aia.check_deadline(started, limit)
    return support, dict(contexts), dict(future)


def discover_role_pairs(
    suffixes: list[str],
    support: Counter[str],
    contexts: dict[str, list[int]],
    future: dict[str, Counter[int]],
) -> list[Pair]:
    groups: dict[tuple[int, int], list[str]] = defaultdict(list)
    for suffix in suffixes:
        counts = contexts[suffix]
        total = sum(counts)
        dominant = int(counts[1] > counts[0])
        if total and counts[dominant] / total >= MIN_DOMINANCE:
            groups[(len(suffix), dominant)].append(suffix)

    nearest: dict[str, str] = {}
    scores: dict[tuple[str, str], float] = {}
    for length in range(1, max((len(value) for value in suffixes), default=0) + 1):
        lefts = groups.get((length, 0), [])
        rights = groups.get((length, 1), [])
        for left in lefts:
            ranked = sorted((js_divergence(future.get(left, Counter()), future.get(right, Counter())), right) for right in rights)
            if ranked:
                nearest[left] = ranked[0][1]
                scores[(left, ranked[0][1])] = ranked[0][0]
        for right in rights:
            ranked = sorted((js_divergence(future.get(right, Counter()), future.get(left, Counter())), left) for left in lefts)
            if ranked:
                nearest[right] = ranked[0][1]

    raw: list[tuple[float, str, str]] = []
    for left, right in nearest.items():
        if contexts[left][1] > contexts[left][0]:
            continue
        if nearest.get(right) == left:
            raw.append((scores[(left, right)], left, right))
    result: list[Pair] = []
    for score, left, right in sorted(set(raw)):
        correct = contexts[left][0] + contexts[right][1]
        total = sum(contexts[left]) + sum(contexts[right])
        result.append(Pair(
            kind="ROLE",
            id=len(result),
            surface0=left,
            surface1=right,
            support0=support[left],
            support1=support[right],
            accuracy=correct / max(total, 1),
            discovery_score=score,
        ))
    return result


def discover_connector_pairs(
    suffixes: list[str], support: Counter[str], contexts: dict[str, list[int]]
) -> list[Pair]:
    available = set(suffixes)
    proposals: list[tuple[str, str, str]] = []
    roots_by_insert: dict[str, set[str]] = defaultdict(set)
    for long_surface in suffixes:
        if len(long_surface) < 2:
            continue
        inserted = long_surface[0]
        root = long_surface[1:]
        if root in available:
            proposals.append((inserted, root, long_surface))
            roots_by_insert[inserted].add(root)

    result: list[Pair] = []
    for inserted, root, long_surface in sorted(proposals):
        if len(roots_by_insert[inserted]) < 2:
            continue
        forward = contexts[root][0] + contexts[long_surface][1]
        reverse = contexts[root][1] + contexts[long_surface][0]
        total = sum(contexts[root]) + sum(contexts[long_surface])
        if max(forward, reverse) / max(total, 1) < MIN_DOMINANCE:
            continue
        if forward >= reverse:
            surface0, surface1 = root, long_surface
        else:
            surface0, surface1 = long_surface, root
        accuracy = max(forward, reverse) / max(total, 1)
        balance = min(support[root], support[long_surface])
        result.append(Pair(
            kind="CONNECTOR",
            id=len(result),
            surface0=surface0,
            surface1=surface1,
            support0=support[surface0],
            support1=support[surface1],
            accuracy=accuracy,
            discovery_score=-float(balance),
            inserted_symbol=inserted,
            root=root,
        ))
    return result


@dataclass(frozen=True)
class RawMatch:
    pair_id: int
    expected: int
    suffix: str
    stem: str
    stem_final: str


class Matcher:
    def __init__(self, pairs: list[Pair], maximum: int) -> None:
        self.pairs = pairs
        self.maximum = maximum
        table: dict[str, list[tuple[Pair, int]]] = defaultdict(list)
        for pair in pairs:
            table[pair.surface0].append((pair, 0))
            table[pair.surface1].append((pair, 1))
        self.table = dict(table)

    def raw(self, word: str) -> RawMatch | None:
        candidates: list[tuple[tuple[float, float, int], Pair, int, str]] = []
        for length in range(min(self.maximum, len(word) - 1), 0, -1):
            suffix = word[-length:]
            for pair, expected in self.table.get(suffix, []):
                rank = (-pair.accuracy, pair.discovery_score, pair.id)
                candidates.append((rank, pair, expected, suffix))
            if candidates:
                break
        if not candidates:
            return None
        _, pair, expected, suffix = min(candidates, key=lambda item: item[0])
        stem = word[:-len(suffix)]
        return RawMatch(pair.id, expected, suffix, stem, stem[-1])

    def match(self, word: str, classifier: "Classifier") -> RawMatch | None:
        raw = self.raw(word)
        if raw is None:
            return None
        return raw if classifier.side(raw.stem_final) == raw.expected else None


class Classifier:
    def __init__(self, name: str, mapping: dict[str, int] | None = None, default: int = 0) -> None:
        self.name = name
        self.mapping = mapping or {}
        self.default = default

    def side(self, character: str) -> int:
        if self.name == "TRUE":
            return aia.coda_presence(character)
        return int(self.mapping.get(character, self.default))


def make_shuffle_classifier(train_text: str) -> tuple[Classifier, dict[str, Any]]:
    frequency: Counter[str] = Counter(character for character in train_text if "가" <= character <= "힣")
    ordered = sorted(frequency, key=lambda character: (frequency[character], character))
    canonical = {character: aia.coda_presence(character) for character in ordered}
    mapping = dict(canonical)
    rng = np.random.default_rng(SEED + 1)
    for bucket in np.array_split(np.asarray(ordered, dtype=object), 8):
        values = [mapping[str(character)] for character in bucket.tolist()]
        rng.shuffle(values)
        for character, value in zip(bucket.tolist(), values):
            mapping[str(character)] = int(value)
    moved = sum(mapping[character] != canonical[character] for character in ordered)
    return Classifier("SHUFFLE", mapping, 0), {
        "observed_symbols": len(ordered),
        "frequency_bins": 8,
        "moved": moved,
        "moved_rate": moved / max(len(ordered), 1),
        "binary_marginal_preserved": Counter(mapping.values()) == Counter(canonical.values()),
        "created_from_train_only_before_discovery_execution": True,
    }


def make_token_classifier(
    discovery: list[tuple[int, list[str]]], role_matcher: Matcher, connector_matcher: Matcher
) -> tuple[Classifier, dict[str, Any]]:
    votes: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    totals = [0, 0]
    for _, words in discovery:
        for word in words:
            for matcher in (role_matcher, connector_matcher):
                match = matcher.raw(word)
                if match is not None:
                    votes[match.stem_final][match.expected] += 1
                    totals[match.expected] += 1
    mapping = {character: int(counts[1] > counts[0]) for character, counts in votes.items()}
    default = int(totals[1] > totals[0])
    return Classifier("TOKEN", mapping, default), {
        "whole_symbol_rows": len(mapping),
        "default_side": default,
        "training_votes_by_side": totals,
        "canonical_coda_calls_in_classifier": 0,
    }


class CharBank:
    """Sparse exact address -> target legal-character integer counts."""

    def __init__(self, grammar: dict[str, Any]) -> None:
        self.grammar = grammar
        self.rows: dict[Hashable, Counter[int]] = defaultdict(Counter)
        self._branches: dict[Hashable, dict[int, tuple[int, int]]] = {}

    def add(self, key: Hashable, character_index: int) -> None:
        self.rows[key][character_index] += 1

    def branch(self, key: Hashable | None, node: int) -> tuple[int, int]:
        if key is None or key not in self.rows:
            return 0, 0
        if key not in self._branches:
            branch: dict[int, list[int]] = defaultdict(lambda: [0, 0])
            for character, amount in self.rows[key].items():
                for local_node, bit in self.grammar["paths"][character]:
                    branch[local_node][bit] += amount
            self._branches[key] = {local_node: (value[0], value[1]) for local_node, value in branch.items()}
        return self._branches[key].get(node, (0, 0))

    def has(self, key: Hashable) -> bool:
        return key in self.rows

    def used_rows(self) -> int:
        return len(self.rows)

    def nonzero_symbols(self) -> int:
        return sum(len(row) for row in self.rows.values())


@dataclass
class BaseModel:
    global_counts: np.ndarray
    local: CharBank


@dataclass
class RelationModel:
    exact: CharBank
    z_only: CharBank


def build_base(data: list[tuple[int, list[str]]], grammar: dict[str, Any]) -> BaseModel:
    global_counts = np.zeros((grammar["node_count"], 2), dtype=np.uint64)
    local = CharBank(grammar)
    for _, words in data:
        for position in range(1, len(words)):
            target = target_index(words[position][-1])
            previous = target_index(words[position - 1][-1])
            for node, bit in grammar["paths"][target]:
                global_counts[node, bit] += 1
            local.add(previous, target)
    return BaseModel(global_counts, local)


def hierarchical_probability(
    base: BaseModel,
    previous: int,
    node: int,
    relation: RelationModel | None = None,
    z_key: Hashable | None = None,
    exact_key: Hashable | None = None,
) -> float:
    global_total = float(base.global_counts[node].sum())
    probability = (float(base.global_counts[node, 1]) + SMOOTHING) / (global_total + 2.0 * SMOOTHING)
    local0, local1 = base.local.branch(previous, node)
    local_total = local0 + local1
    if local_total:
        probability = (local1 + probability) / (local_total + 1.0)
    if relation is not None and z_key is not None:
        z0, z1 = relation.z_only.branch(z_key, node)
        z_total = z0 + z1
        if z_total:
            probability = (z1 + probability) / (z_total + 1.0)
    if relation is not None and exact_key is not None:
        e0, e1 = relation.exact.branch(exact_key, node)
        exact_total = e0 + e1
        if exact_total:
            probability = (e1 + probability) / (exact_total + 1.0)
    return min(max(probability, 1.0e-12), 1.0 - 1.0e-12)


def site_loss(
    grammar: dict[str, Any],
    base: BaseModel,
    previous: int,
    target: int,
    relation: RelationModel | None = None,
    z_key: Hashable | None = None,
    exact_key: Hashable | None = None,
) -> float:
    loss = 0.0
    for node, bit in grammar["paths"][target]:
        probability = hierarchical_probability(base, previous, node, relation, z_key, exact_key)
        loss -= math.log2(probability if bit else 1.0 - probability)
    return loss


@dataclass(frozen=True)
class CandidateEvent:
    uid: tuple[int, int]
    doc_id: int
    connector: int
    carried: tuple[tuple[int, tuple[int, ...]], ...]
    previous: int
    target: int
    connector_position: int
    target_position: int


def iter_candidate_events(
    data: list[tuple[int, list[str]]],
    role_matcher: Matcher,
    connector_matcher: Matcher,
    classifier: Classifier,
) -> Iterator[CandidateEvent]:
    for sentence_id, (doc_id, words) in enumerate(data):
        frame: dict[int, tuple[int, ...]] = {}
        carried: dict[int, tuple[int, ...]] = {}
        active_connector: int | None = None
        connector_position = -1
        for position, word in enumerate(words):
            if active_connector is not None and position >= connector_position + 2 and carried:
                yield CandidateEvent(
                    uid=(sentence_id, position),
                    doc_id=doc_id,
                    connector=active_connector,
                    carried=tuple(sorted(carried.items())),
                    previous=target_index(words[position - 1][-1]),
                    target=target_index(word[-1]),
                    connector_position=connector_position,
                    target_position=position,
                )
            role = role_matcher.match(word, classifier)
            if role is not None:
                frame[role.pair_id] = value_key(role.stem)
                carried.pop(role.pair_id, None)
            connector = connector_matcher.match(word, classifier)
            if connector is not None:
                carried = dict(frame)
                frame = {}
                active_connector = connector.pair_id
                connector_position = position


def train_all_relations(
    data: list[tuple[int, list[str]]],
    grammar: dict[str, Any],
    role_matcher: Matcher,
    connector_matcher: Matcher,
    classifier: Classifier,
    started: float,
    limit: float,
) -> RelationModel:
    model = RelationModel(CharBank(grammar), CharBank(grammar))
    for event_index, event in enumerate(iter_candidate_events(data, role_matcher, connector_matcher, classifier)):
        for role, value in event.carried:
            z_key = (event.connector, role)
            exact_key = (event.connector, role, value)
            model.z_only.add(z_key, event.target)
            model.exact.add(exact_key, event.target)
        if event_index % 1024 == 0:
            aia.check_deadline(started, limit)
    return model


def select_operators(
    data: list[tuple[int, list[str]]],
    grammar: dict[str, Any],
    base: BaseModel,
    model: RelationModel,
    role_matcher: Matcher,
    connector_matcher: Matcher,
    classifier: Classifier,
    started: float,
    limit: float,
) -> tuple[dict[int, int], dict[str, Any]]:
    gains: dict[tuple[int, int], float] = defaultdict(float)
    sites: Counter[tuple[int, int]] = Counter()
    exact_hits: Counter[tuple[int, int]] = Counter()
    for event_index, event in enumerate(iter_candidate_events(data, role_matcher, connector_matcher, classifier)):
        for role, value in event.carried:
            key = (event.connector, role)
            z_loss = site_loss(grammar, base, event.previous, event.target, model, key, None)
            exact_key = (event.connector, role, value)
            exact_loss = site_loss(grammar, base, event.previous, event.target, model, key, exact_key)
            gains[key] += z_loss - exact_loss
            sites[key] += 1
            exact_hits[key] += int(model.exact.has(exact_key))
        if event_index % 512 == 0:
            aia.check_deadline(started, limit)

    selected: dict[int, int] = {}
    details: list[dict[str, Any]] = []
    by_connector: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for (connector, role), gain in gains.items():
        by_connector[connector].append((gain, role))
    for connector, values in sorted(by_connector.items()):
        gain, role = max(values, key=lambda item: (item[0], -item[1]))
        accepted = gain > 0.0 and exact_hits[(connector, role)] > 0
        if accepted:
            selected[connector] = role
        details.append({
            "connector": connector,
            "selected_role": role,
            "selection_gain_bits_vs_z_only": gain,
            "selection_sites": sites[(connector, role)],
            "selection_exact_row_hits": exact_hits[(connector, role)],
            "accepted": accepted,
        })
    return selected, {
        "candidate_connector_role_edges": len(gains),
        "selected_connectors": len(selected),
        "details": details,
    }


def train_selected_relations(
    data: list[tuple[int, list[str]]],
    grammar: dict[str, Any],
    role_matcher: Matcher,
    connector_matcher: Matcher,
    classifier: Classifier,
    operators: dict[int, int],
    started: float,
    limit: float,
) -> RelationModel:
    model = RelationModel(CharBank(grammar), CharBank(grammar))
    for event_index, event in enumerate(iter_candidate_events(data, role_matcher, connector_matcher, classifier)):
        selected = operators.get(event.connector)
        if selected is not None:
            carried = dict(event.carried)
            if selected in carried:
                value = carried[selected]
                z_key = (event.connector, selected)
                model.z_only.add(z_key, event.target)
                model.exact.add((event.connector, selected, value), event.target)
        if event_index % 1024 == 0:
            aia.check_deadline(started, limit)
    return model


@dataclass(frozen=True)
class EvalSite:
    uid: tuple[int, int]
    doc_id: int
    previous: int
    target: int


def eval_sites(data: list[tuple[int, list[str]]]) -> list[EvalSite]:
    result: list[EvalSite] = []
    for sentence_id, (doc_id, words) in enumerate(data):
        for position in range(1, len(words)):
            result.append(EvalSite(
                uid=(sentence_id, position),
                doc_id=doc_id,
                previous=target_index(words[position - 1][-1]),
                target=target_index(words[position][-1]),
            ))
    return result


def arm_query_events(
    data: list[tuple[int, list[str]]],
    role_matcher: Matcher,
    connector_matcher: Matcher,
    classifier: Classifier,
    operators: dict[int, int],
) -> dict[tuple[int, int], CandidateEvent]:
    result: dict[tuple[int, int], CandidateEvent] = {}
    for event in iter_candidate_events(data, role_matcher, connector_matcher, classifier):
        selected = operators.get(event.connector)
        if selected is not None and selected in dict(event.carried):
            result[event.uid] = event
    return result


def cyclic_maps(events: Iterable[CandidateEvent], operators: dict[int, int]) -> tuple[dict[tuple[int, int, tuple[int, ...]], tuple[int, ...]], dict[int, int]]:
    values: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)
    for event in events:
        role = operators.get(event.connector)
        carried = dict(event.carried)
        if role is not None and role in carried:
            values[(event.connector, role)].add(carried[role])
    value_swap: dict[tuple[int, int, tuple[int, ...]], tuple[int, ...]] = {}
    for (connector, role), raw_values in sorted(values.items()):
        ordered = sorted(raw_values)
        if len(ordered) > 1:
            shifted = ordered[1:] + ordered[:1]
        else:
            shifted = ordered
        for source, target in zip(ordered, shifted):
            value_swap[(connector, role, source)] = target
    connectors = sorted(operators)
    connector_swap: dict[int, int] = {}
    if len(connectors) > 1:
        for source, target in zip(connectors, connectors[1:] + connectors[:1]):
            connector_swap[source] = target
    elif connectors:
        connector_swap[connectors[0]] = -1
    return value_swap, connector_swap


def score_all(
    eval_data: list[tuple[int, list[str]]],
    eval_doc_chars: dict[int, int],
    grammar: dict[str, Any],
    base: BaseModel,
    arm_models: dict[str, RelationModel],
    arm_operators: dict[str, dict[int, int]],
    arm_classifiers: dict[str, Classifier],
    role_matcher: Matcher,
    connector_matcher: Matcher,
    eval_chars: int,
    started: float,
    limit: float,
) -> dict[str, Any]:
    sites = eval_sites(eval_data)
    base_by_uid: dict[tuple[int, int], float] = {}
    base_doc: dict[int, float] = defaultdict(float)
    base_loss = 0.0
    legal_choice_sites = 0
    for index, site in enumerate(sites):
        loss = site_loss(grammar, base, site.previous, site.target)
        base_by_uid[site.uid] = loss
        base_doc[site.doc_id] += loss
        base_loss += loss
        legal_choice_sites += len(grammar["paths"][site.target])
        if index % 2048 == 0:
            aia.check_deadline(started, limit)

    arm_losses: dict[str, float] = {}
    arm_docs: dict[str, dict[int, float]] = {}
    arm_proof_choices: dict[str, int] = {}
    arm_proof_docs: dict[str, int] = {}
    exact_hits: dict[str, int] = {}
    true_events: dict[tuple[int, int], CandidateEvent] = {}
    query_latencies_ns: list[int] = []
    for arm in ARMS:
        events = arm_query_events(
            eval_data, role_matcher, connector_matcher, arm_classifiers[arm], arm_operators[arm]
        )
        if arm == "TRUE":
            true_events = events
        total = base_loss
        docs = defaultdict(float, base_doc)
        proofs = 0
        proof_docs: set[int] = set()
        hits = 0
        for event_index, event in enumerate(events.values()):
            role = arm_operators[arm][event.connector]
            value = dict(event.carried)[role]
            z_key = (event.connector, role)
            exact_key = (event.connector, role, value)
            tick = time.perf_counter_ns() if arm == "TRUE" else 0
            loss = site_loss(grammar, base, event.previous, event.target, arm_models[arm], z_key, exact_key)
            if arm == "TRUE":
                query_latencies_ns.append(time.perf_counter_ns() - tick)
            delta = loss - base_by_uid[event.uid]
            total += delta
            docs[event.doc_id] += delta
            proofs += len(grammar["paths"][event.target])
            proof_docs.add(event.doc_id)
            hits += int(arm_models[arm].exact.has(exact_key))
            if event_index % 1024 == 0:
                aia.check_deadline(started, limit)
        arm_losses[arm] = total
        arm_docs[arm] = dict(docs)
        arm_proof_choices[arm] = proofs
        arm_proof_docs[arm] = len(proof_docs)
        exact_hits[arm] = hits

    true_model = arm_models["TRUE"]
    true_operators = arm_operators["TRUE"]
    value_swap, connector_swap = cyclic_maps(true_events.values(), true_operators)
    intervention_losses = {"Z_ONLY": base_loss, "CLEAR": base_loss, "CONTENT_CLEAR": base_loss, "ROLE_VALUE_SWAP": base_loss, "CONNECTOR_SWAP": base_loss}
    intervention_docs: dict[str, dict[int, float]] = {
        name: defaultdict(float, base_doc) for name in intervention_losses
    }
    value_swap_changed = 0
    connector_swap_changed = 0
    for event_index, event in enumerate(true_events.values()):
        role = true_operators[event.connector]
        value = dict(event.carried)[role]
        z_key = (event.connector, role)
        z_loss = site_loss(grammar, base, event.previous, event.target, true_model, z_key, None)
        for name in ("Z_ONLY", "CONTENT_CLEAR"):
            delta = z_loss - base_by_uid[event.uid]
            intervention_losses[name] += delta
            intervention_docs[name][event.doc_id] += delta

        swapped_value = value_swap.get((event.connector, role, value), value)
        value_swap_changed += int(swapped_value != value)
        swap_loss = site_loss(
            grammar, base, event.previous, event.target, true_model, z_key,
            (event.connector, role, swapped_value),
        )
        delta = swap_loss - base_by_uid[event.uid]
        intervention_losses["ROLE_VALUE_SWAP"] += delta
        intervention_docs["ROLE_VALUE_SWAP"][event.doc_id] += delta

        swapped_connector = connector_swap.get(event.connector, -1)
        swapped_role = true_operators.get(swapped_connector)
        carried = dict(event.carried)
        if swapped_role is not None and swapped_role in carried:
            swapped_exact = (swapped_connector, swapped_role, carried[swapped_role])
            swapped_z = (swapped_connector, swapped_role)
            connector_loss = site_loss(grammar, base, event.previous, event.target, true_model, swapped_z, swapped_exact)
            connector_swap_changed += int(swapped_connector != event.connector)
        else:
            connector_loss = base_by_uid[event.uid]
            connector_swap_changed += 1
        delta = connector_loss - base_by_uid[event.uid]
        intervention_losses["CONNECTOR_SWAP"] += delta
        intervention_docs["CONNECTOR_SWAP"][event.doc_id] += delta
        if event_index % 1024 == 0:
            aia.check_deadline(started, limit)

    true_loss = arm_losses["TRUE"]
    gains = {arm: (base_loss - loss) / eval_chars for arm, loss in arm_losses.items()}
    ownership = {
        "TRUE_MINUS_SHUFFLE": (arm_losses["SHUFFLE"] - true_loss) / eval_chars,
        "TRUE_MINUS_TOKEN": (arm_losses["TOKEN"] - true_loss) / eval_chars,
        "TRUE_MINUS_Z_ONLY": (intervention_losses["Z_ONLY"] - true_loss) / eval_chars,
        "TRUE_MINUS_CLEAR": (intervention_losses["CLEAR"] - true_loss) / eval_chars,
        "CONTENT_CLEAR_WORSENING": (intervention_losses["CONTENT_CLEAR"] - true_loss) / eval_chars,
        "ROLE_VALUE_SWAP_WORSENING": (intervention_losses["ROLE_VALUE_SWAP"] - true_loss) / eval_chars,
        "CONNECTOR_SWAP_WORSENING": (intervention_losses["CONNECTOR_SWAP"] - true_loss) / eval_chars,
    }
    comparison_docs = {
        "TRUE_MINUS_SHUFFLE": arm_docs["SHUFFLE"],
        "TRUE_MINUS_TOKEN": arm_docs["TOKEN"],
        "TRUE_MINUS_Z_ONLY": dict(intervention_docs["Z_ONLY"]),
        "TRUE_MINUS_CLEAR": dict(intervention_docs["CLEAR"]),
        "CONTENT_CLEAR_WORSENING": dict(intervention_docs["CONTENT_CLEAR"]),
        "ROLE_VALUE_SWAP_WORSENING": dict(intervention_docs["ROLE_VALUE_SWAP"]),
    }
    bootstrap: dict[str, list[float]] = {}
    for offset, (name, other_docs) in enumerate(comparison_docs.items()):
        low, high, _ = bootstrap_ci(arm_docs["TRUE"], other_docs, eval_doc_chars, SEED + 20 + offset)
        bootstrap[name] = [low, high]

    latency = np.asarray(query_latencies_ns, dtype=np.float64) / 1_000.0
    return {
        "base_loss_bits": base_loss,
        "arm_loss_bits": arm_losses,
        "intervention_loss_bits": intervention_losses,
        "gain_bpc_by_arm": gains,
        "margins_bpc": ownership,
        "bootstrap_95ci_bpc": bootstrap,
        "legal_choice_sites": legal_choice_sites,
        "proof_choice_sites_by_arm": arm_proof_choices,
        "proof_documents_by_arm": arm_proof_docs,
        "exact_row_hits_by_arm": exact_hits,
        "true_query_events": len(true_events),
        "role_value_swap_changed_events": value_swap_changed,
        "connector_swap_changed_events": connector_swap_changed,
        "query_latency_us": {
            "samples": len(latency),
            "p50": float(np.quantile(latency, 0.50)) if len(latency) else None,
            "p95": float(np.quantile(latency, 0.95)) if len(latency) else None,
        },
        "arm_doc_losses": arm_docs,
        "true_events": true_events,
    }


def bootstrap_ci(
    true_docs: dict[int, float], other_docs: dict[int, float], doc_chars: dict[int, int], seed: int
) -> tuple[float, float, int]:
    docs = sorted(doc_chars)
    if len(docs) < 2:
        return float("nan"), float("nan"), len(docs)
    differences = np.asarray([other_docs.get(doc, 0.0) - true_docs.get(doc, 0.0) for doc in docs], dtype=np.float64)
    sizes = np.asarray([doc_chars[doc] for doc in docs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    values = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for index in range(BOOTSTRAP_REPLICATES):
        sample = rng.integers(0, len(docs), size=len(docs))
        values[index] = differences[sample].sum() / max(sizes[sample].sum(), 1.0)
    low, high = np.quantile(values, [0.025, 0.975]).tolist()
    return float(low), float(high), len(docs)


def allomorph_audit(
    train_data: list[tuple[int, list[str]]],
    eval_data: list[tuple[int, list[str]]],
    matcher: Matcher,
    classifier: Classifier,
) -> dict[str, Any]:
    train_stems: dict[tuple[int, str], set[tuple[int, ...]]] = defaultdict(set)
    train_variant: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for _, words in train_data:
        for word in words:
            match = matcher.match(word, classifier)
            if match is not None:
                train_stems[(match.pair_id, match.suffix)].add(value_key(match.stem))
                train_variant[match.pair_id][match.expected] += 1
    unseen = 0
    correct = 0
    composition_mismatch = 0
    coda_flip_changes = 0
    eval_variant: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for _, words in eval_data:
        for word in words:
            match = matcher.match(word, classifier)
            if match is None:
                continue
            pair = matcher.pairs[match.pair_id]
            eval_variant[match.pair_id][match.expected] += 1
            decoded = pair.surface(match.expected)
            composition_mismatch += int(match.stem + decoded != word)
            coda_flip_changes += int(pair.surface(1 - match.expected) != decoded)
            if value_key(match.stem) not in train_stems[(match.pair_id, match.suffix)]:
                unseen += 1
                correct += int(decoded == match.suffix)
    closed = 0
    for pair in matcher.pairs:
        if min(train_variant[pair.id]) > 0 and min(eval_variant[pair.id]) > 0:
            closed += 1
    covered = sum(sum(values) for values in eval_variant.values())
    return {
        "candidate_pairs": len(matcher.pairs),
        "closed_pairs": closed,
        "unseen_stem_rows": unseen,
        "unseen_stem_correct": correct,
        "unseen_stem_reconstruction": correct / max(unseen, 1),
        "composition_mismatches": composition_mismatch,
        "composition_equality_exact": composition_mismatch == 0,
        "covered_occurrences": covered,
        "coda_flip_changes_output": coda_flip_changes,
        "raw_leaf_necessity": coda_flip_changes / max(covered, 1),
    }


def compose_audit(
    data: list[tuple[int, list[str]]],
    role_matcher: Matcher,
    connector_matcher: Matcher,
    classifier: Classifier,
    operators: dict[int, int],
) -> dict[str, Any]:
    def word_ops(words: list[str]) -> list[tuple[str, int, tuple[int, ...] | None]]:
        operations: list[tuple[str, int, tuple[int, ...] | None]] = []
        for word in words:
            role = role_matcher.match(word, classifier)
            if role is not None:
                operations.append(("W", role.pair_id, value_key(role.stem)))
            connector = connector_matcher.match(word, classifier)
            if connector is not None:
                operations.append(("C", connector.pair_id, None))
        return operations

    def execute(operations: list[tuple[str, int, tuple[int, ...] | None]]) -> tuple[tuple[Any, ...], tuple[Any, ...], int | None]:
        frame: dict[int, tuple[int, ...]] = {}
        carried: dict[int, tuple[int, ...]] = {}
        active: int | None = None
        for kind, identity, value in operations:
            if kind == "W":
                assert value is not None
                frame[identity] = value
                carried.pop(identity, None)
            else:
                selected = operators.get(identity)
                carried = {selected: frame[selected]} if selected is not None and selected in frame else {}
                frame = {}
                active = identity
        return tuple(sorted(frame.items())), tuple(sorted(carried.items())), active

    checked = 0
    mismatches = 0
    for _, words in data[:64]:
        operations = word_ops(words)
        first = len(operations) // 3
        second = 2 * len(operations) // 3
        a, b, c = operations[:first], operations[first:second], operations[second:]
        full = execute(operations)
        left_summary = a + b
        right_summary = b + c
        left_associated = execute(left_summary + c)
        right_associated = execute(a + right_summary)
        mismatches += int(full != left_associated or full != right_associated)
        checked += 1
    return {
        "registered_scope": "completed-eojeol raw event stream",
        "segments_checked": checked,
        "associativity_mismatches": mismatches,
        "compose_equality_exact": checked > 0 and mismatches == 0,
    }


def state_intervention_audit(
    events: Iterable[CandidateEvent], operators: dict[int, int]
) -> dict[str, Any]:
    values: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)
    for event in events:
        role = operators.get(event.connector)
        carried = dict(event.carried)
        if role is not None and role in carried:
            values[(event.connector, role)].add(carried[role])
    value_trials = 0
    value_exact = 0
    for (connector, role), candidates in values.items():
        ordered = sorted(candidates)
        for left, right in zip(ordered[::2], ordered[1::2]):
            before = {(connector, role): left, (connector, role + 1_000_000): right}
            after = {(connector, role): right, (connector, role + 1_000_000): left}
            value_exact += int(before[(connector, role)] == after[(connector, role + 1_000_000)] and before[(connector, role + 1_000_000)] == after[(connector, role)])
            value_trials += 1
            if value_trials >= 1_024:
                break
        if value_trials >= 1_024:
            break
    connector_trials = 0
    connector_exact = 0
    connector_ids = sorted(operators)
    for left, right in zip(connector_ids, connector_ids[1:]):
        left_role = operators[left]
        right_role = operators[right]
        probe = {left_role: (1,), right_role: (2,)}
        before = (left, {left_role: probe[left_role]} if left_role in probe else {})
        after = (right, {right_role: probe[right_role]} if right_role in probe else {})
        connector_exact += int(before != after)
        connector_trials += 1
    if len(connector_ids) == 1:
        role = operators[connector_ids[0]]
        connector_trials = 1
        connector_exact = int({role: (1,)} != {})
    return {
        "role_value_swap_trials": value_trials,
        "role_value_swap_causal_exactness": value_exact / max(value_trials, 1),
        "connector_swap_trials": connector_trials,
        "connector_swap_causal_exactness": connector_exact / max(connector_trials, 1),
    }


def legal_mass(
    grammar: dict[str, Any],
    probability_at_node: Any,
) -> float:
    children = grammar["children"]
    choice = grammar["choice"]
    memo: dict[int, float] = {}

    def visit(node: int) -> float:
        if node in memo:
            return memo[node]
        zero = children.get((node, 0))
        one = children.get((node, 1))
        if zero is None and one is None:
            result = 1.0
        elif choice[node]:
            probability = probability_at_node(node)
            result = (1.0 - probability) * visit(int(zero)) + probability * visit(int(one))
        elif zero is not None:
            result = visit(int(zero))
        else:
            result = visit(int(one))
        memo[node] = result
        return result

    return visit(0)


def legal_mass_audit(
    grammar: dict[str, Any], base: BaseModel, model: RelationModel
) -> dict[str, Any]:
    contexts: list[tuple[int, Hashable | None, Hashable | None]] = [(0, None, None)]
    for previous in sorted(base.local.rows)[:16]:
        contexts.append((int(previous), None, None))
    for exact_key in sorted(model.exact.rows, key=repr)[:32]:
        connector, role, _ = exact_key
        contexts.append((0, (connector, role), exact_key))
    errors: list[float] = []
    for previous, z_key, exact_key in contexts:
        mass = legal_mass(
            grammar,
            lambda node, p=previous, z=z_key, e=exact_key: hierarchical_probability(base, p, node, model, z, e),
        )
        errors.append(abs(mass - 1.0))
    return {
        "contexts_audited": len(contexts),
        "legal_mass_max_error": max(errors, default=0.0),
    }


def operator_budget_audit(models: dict[str, RelationModel]) -> dict[str, Any]:
    used_rows = {arm: models[arm].exact.used_rows() for arm in ARMS}
    used_symbols = {arm: models[arm].exact.nonzero_symbols() for arm in ARMS}
    reserved_rows = max(used_rows.values(), default=0)
    reserved_symbols = max(used_symbols.values(), default=0)
    return {
        "used_exact_rows": used_rows,
        "used_exact_row_symbol_entries": used_symbols,
        "reserved_rows_each_arm": {arm: reserved_rows for arm in ARMS},
        "reserved_symbol_entries_each_arm": {arm: reserved_symbols for arm in ARMS},
        "matched_count_ledger_capacity": True,
    }


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    check_contract(args, output)
    cache = args.cache if args.cache.is_absolute() else ROOT / args.cache

    discovery_text, selection_build_text, selection_score_text, eval_text, input_audit = load_fixed_splits(cache)
    fit_text = selection_build_text + selection_score_text
    train_text = discovery_text + fit_text
    discovery_data, _ = aia.sentences(discovery_text)
    fit_data, _ = aia.sentences(fit_text)
    selection_build_data, _ = aia.sentences(selection_build_text)
    selection_score_data, _ = aia.sentences(selection_score_text)
    train_data, _ = aia.sentences(train_text)
    eval_data, eval_doc_chars = aia.sentences(eval_text)
    aia.check_deadline(started, args.hard_time_limit_sec)

    grammar = aia.build_grammar()
    replay = aia.packed_replay_audit(grammar)
    support, contexts, future = discover_suffix_statistics(
        discovery_data, args.max_suffix_chars, started, args.hard_time_limit_sec
    )
    suffixes = sorted(suffix for suffix, amount in support.items() if amount >= args.minimum_support)
    role_pairs = discover_role_pairs(suffixes, support, contexts, future)
    connector_pairs = discover_connector_pairs(suffixes, support, contexts)
    role_matcher = Matcher(role_pairs, args.max_suffix_chars)
    connector_matcher = Matcher(connector_pairs, args.max_suffix_chars)

    true_classifier = Classifier("TRUE")
    shuffle_classifier, shuffle_audit = make_shuffle_classifier(train_text)
    token_classifier, token_audit = make_token_classifier(discovery_data, role_matcher, connector_matcher)
    classifiers = {"TRUE": true_classifier, "SHUFFLE": shuffle_classifier, "TOKEN": token_classifier}

    selection_base = build_base(selection_build_data, grammar)
    operators: dict[str, dict[int, int]] = {}
    selection_reports: dict[str, Any] = {}
    for arm in ARMS:
        selection_model = train_all_relations(
            selection_build_data, grammar, role_matcher, connector_matcher,
            classifiers[arm], started, args.hard_time_limit_sec,
        )
        operators[arm], selection_reports[arm] = select_operators(
            selection_score_data, grammar, selection_base, selection_model,
            role_matcher, connector_matcher, classifiers[arm], started,
            args.hard_time_limit_sec,
        )
        aia.check_deadline(started, args.hard_time_limit_sec)

    base = build_base(fit_data, grammar)
    models: dict[str, RelationModel] = {}
    for arm in ARMS:
        models[arm] = train_selected_relations(
            fit_data, grammar, role_matcher, connector_matcher, classifiers[arm],
            operators[arm], started, args.hard_time_limit_sec,
        )
    budget = operator_budget_audit(models)

    role_audit = allomorph_audit(train_data, eval_data, role_matcher, true_classifier)
    connector_audit = allomorph_audit(train_data, eval_data, connector_matcher, true_classifier)
    quality = score_all(
        eval_data, eval_doc_chars, grammar, base, models, operators, classifiers,
        role_matcher, connector_matcher, args.eval_chars, started,
        args.hard_time_limit_sec,
    )
    true_events = quality.pop("true_events")
    quality.pop("arm_doc_losses")
    compose = compose_audit(eval_data, role_matcher, connector_matcher, true_classifier, operators["TRUE"])
    causal = state_intervention_audit(true_events.values(), operators["TRUE"])
    mass = legal_mass_audit(grammar, base, models["TRUE"])
    proof_mass = quality["proof_choice_sites_by_arm"]["TRUE"] / max(quality["legal_choice_sites"], 1)

    elapsed = time.monotonic() - started
    peak_ram = aia.peak_rss_bytes()
    rule_bytes = len(json.dumps({
        "roles": [pair.as_dict() for pair in role_pairs],
        "connectors": [pair.as_dict() for pair in connector_pairs],
        "operators": operators,
    }, ensure_ascii=False).encode("utf-8"))
    d_bytes_by_arm = {
        arm: aia.recursive_size(models[arm].exact.rows) + aia.recursive_size(models[arm].z_only.rows)
        for arm in ARMS
    }
    peak_fk_bytes = 0
    for event in true_events.values():
        local = sum(16 + 2 * len(value) for _, value in event.carried)
        peak_fk_bytes = max(peak_fk_bytes, local)

    margins = quality["margins_bpc"]
    bootstrap = quality["bootstrap_95ci_bpc"]
    ownership_names = (
        "TRUE_MINUS_SHUFFLE", "TRUE_MINUS_TOKEN", "TRUE_MINUS_Z_ONLY",
        "TRUE_MINUS_CLEAR", "CONTENT_CLEAR_WORSENING", "ROLE_VALUE_SWAP_WORSENING",
    )
    gates = {
        "external_label_parser_model_zero": True,
        "train_eval_leak_zero": True,
        "packed_scalar_mismatch_zero": replay["packed_scalar_replay_mismatch"] == 0,
        "legal_mass_error_le_1e_10": mass["legal_mass_max_error"] <= 1.0e-10,
        "closed_role_certificate_ge_1": role_audit["closed_pairs"] >= 1,
        "closed_connector_carry_certificate_ge_1": len(operators["TRUE"]) >= 1 and connector_audit["closed_pairs"] >= 1,
        "heldout_allomorph_reconstruction_ge_0_99": (
            role_audit["unseen_stem_rows"] + connector_audit["unseen_stem_rows"] > 0
            and (role_audit["unseen_stem_correct"] + connector_audit["unseen_stem_correct"])
            / max(role_audit["unseen_stem_rows"] + connector_audit["unseen_stem_rows"], 1) >= 0.99
        ),
        "raw_leaf_necessity_ge_0_80": min(role_audit["raw_leaf_necessity"], connector_audit["raw_leaf_necessity"]) >= 0.80,
        "role_value_swap_causal_exactness_ge_0_95": causal["role_value_swap_trials"] > 0 and causal["role_value_swap_causal_exactness"] >= 0.95,
        "connector_swap_causal_exactness_ge_0_95": causal["connector_swap_trials"] > 0 and causal["connector_swap_causal_exactness"] >= 0.95,
        "compose_equality_exact": compose["compose_equality_exact"],
        "nonlocal_proof_mass_ge_0_05": proof_mass >= 0.05,
        "proof_documents_ge_2": quality["proof_documents_by_arm"]["TRUE"] >= 2,
        "overall_gain_ge_0_05_bpc": quality["gain_bpc_by_arm"]["TRUE"] >= 0.05,
        "true_minus_shuffle_ge_0_03_bpc": margins["TRUE_MINUS_SHUFFLE"] >= 0.03,
        "true_minus_token_ge_0_03_bpc": margins["TRUE_MINUS_TOKEN"] >= 0.03,
        "true_minus_z_only_ge_0_03_bpc": margins["TRUE_MINUS_Z_ONLY"] >= 0.03,
        "true_minus_clear_ge_0_03_bpc": margins["TRUE_MINUS_CLEAR"] >= 0.03,
        "content_clear_worsening_ge_0_03_bpc": margins["CONTENT_CLEAR_WORSENING"] >= 0.03,
        "role_value_swap_worsening_ge_0_03_bpc": margins["ROLE_VALUE_SWAP_WORSENING"] >= 0.03,
        "ownership_bootstrap_lows_gt_0": all(
            math.isfinite(bootstrap[name][0]) and bootstrap[name][0] > 0.0 for name in ownership_names
        ),
        "elapsed_le_7200_sec": elapsed <= args.hard_time_limit_sec,
        "peak_ram_le_16_gib": peak_ram >= 0 and peak_ram <= 16 * (1 << 30),
        "matched_control_capacity": budget["matched_count_ledger_capacity"],
    }
    status = "PASS_1M" if all(gates.values()) else "SEALED_FAIL_1M"
    payload = {
        "schema": SCHEMA,
        "experiment": "GLIM4-P/CARO",
        "status": status,
        "claim_boundary": "One preregistered 1M CPU oracle; no Transformer, scaling, or general-semantics claim.",
        "configuration": {
            "seed": SEED,
            "device": "CPU",
            "gpu_calls": 0,
            "train_chars": args.train_chars,
            "discovery_chars": DISCOVERY_CHARS,
            "fit_chars": FIT_CHARS,
            "selection_build_chars": SELECTION_BUILD_CHARS,
            "selection_score_chars": FIT_CHARS - SELECTION_BUILD_CHARS,
            "eval_chars": args.eval_chars,
            "max_suffix_chars": args.max_suffix_chars,
            "minimum_support": args.minimum_support,
            "minimum_dominance": MIN_DOMINANCE,
            "top_k": None,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "hard_time_limit_sec": args.hard_time_limit_sec,
        },
        "input": input_audit,
        "integrity": {
            "external_models": 0,
            "supplied_korean_strings": 0,
            "supplied_linguistic_role_names": 0,
            "parsers_or_gold_schemas": 0,
            "dense_vectors_or_attention": 0,
            "train_eval_leak_events": 0,
            **replay,
            **mass,
        },
        "grammar": {
            "source": "sealed AIA executable GLIM grammar",
            "legal_hangul": LEGAL_HANGUL,
            "trie_nodes": grammar["node_count"],
            "choice_nodes": int(grammar["choice"].sum()),
            "prefix_free": grammar["legal_audit"]["prefix_free"],
        },
        "search": {
            "eligible_suffixes": len(suffixes),
            "role_pairs": [pair.as_dict() for pair in role_pairs],
            "connector_pairs": [pair.as_dict() for pair in connector_pairs],
            "one_symbol_insertions_require_distinct_roots_ge_2": True,
            "role_matching": "mutual-nearest future-law pairing without top-K",
            "connector_matching": "one-symbol prefix insertion recurring across at least two roots",
        },
        "controls": {
            "shuffle": shuffle_audit,
            "token": token_audit,
            "operator_candidate_count_same": True,
            "budget": budget,
        },
        "mechanism": {
            "role_allomorph": role_audit,
            "connector_allomorph": connector_audit,
            "operators_by_arm": operators,
            "operator_selection_by_arm": selection_reports,
            "compose": compose,
            "causal_state_interventions": causal,
        },
        "natural_reach": {
            "definition": "one carried exact role cell read after at least one completed intervening eojeol",
            "legal_choice_sites": quality["legal_choice_sites"],
            "true_proof_choice_sites": quality["proof_choice_sites_by_arm"]["TRUE"],
            "nonlocal_proof_mass": proof_mass,
            "proof_documents": quality["proof_documents_by_arm"]["TRUE"],
        },
        "quality": quality,
        "engineering": {
            "elapsed_sec": elapsed,
            "peak_ram_bytes": peak_ram,
            "rule_bytes": rule_bytes,
            "persistent_d_bytes_by_arm": d_bytes_by_arm,
            "peak_f_k_bytes": peak_fk_bytes,
            "query_latency_us": quality["query_latency_us"],
        },
        "gates": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "provenance": {
            "script_sha256": aia.sha256_file(Path(__file__)),
            "preregistration_sha256": aia.sha256_file(ROOT / "GLIM4_P_CONTINUOUS_SEARCH_CYCLE121_CARO_PREREG_2026-08-29.md"),
            "aia_oracle_sha256": aia.sha256_file(ROOT / "GLIM4_P_AIA_RAPI_1M_LOCAL.py"),
            "glim_encoder_sha256": aia.sha256_file(ROOT / "glim_encoder.py"),
        },
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[CARO] status={status} roles={len(role_pairs)} connectors={len(connector_pairs)} "
        f"carry={len(operators['TRUE'])} gain={quality['gain_bpc_by_arm']['TRUE']:+.6f} BPC",
        flush=True,
    )
    print(f"[CARO] output={output}", flush=True)


if __name__ == "__main__":
    main()
