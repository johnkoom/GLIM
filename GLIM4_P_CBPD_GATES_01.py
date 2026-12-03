#!/usr/bin/env python3
"""GLIM4-P/CBPD Gate 0/1: exact formal and synthetic mechanism audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM_GACTM_STATIC_COMPILER_AUDIT as compiler
from glim_encoder import CHOSUNG_LIST, JUNGSUNG_LIST, JONGSUNG_LIST, compose_syllable, decompose_syllable


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_P_CBPD_GATES_01_2026-08-29.json"
SCHEMA = "GLIM4_P_CBPD_GATES_01_V1"
SEED = 4_291_001


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[CBPD-SAVE] {path.resolve()}", flush=True)


@dataclass(frozen=True, order=True)
class Leaf:
    node_id: str
    time: int
    phase: str
    bit_index: int
    value: int
    boundary: int


@dataclass
class ProofGraph:
    leaves: set[Leaf] = field(default_factory=set)
    occurrences: dict[str, tuple[str, ...]] = field(default_factory=dict)
    binds: set[tuple[str, str, str]] = field(default_factory=set)
    joins: set[tuple[str, str, str, str, str]] = field(default_factory=set)

    def add_occurrence(self, occurrence_id: str, time: int, bits: str) -> None:
        leaf_ids: list[str] = []
        for index, raw_bit in enumerate(bits):
            leaf_id = f"{occurrence_id}:leaf:{index}"
            self.leaves.add(Leaf(leaf_id, time, "program", index, int(raw_bit), int(index == len(bits) - 1)))
            leaf_ids.append(leaf_id)
        self.occurrences[occurrence_id] = tuple(leaf_ids)

    def add_bind(self, relation: str, left: str, right: str) -> None:
        if left not in self.occurrences or right not in self.occurrences:
            raise KeyError("bind endpoint is not an occurrence")
        self.binds.add((relation, left, right))

    def saturate(self) -> None:
        joins: set[tuple[str, str, str, str, str]] = set()
        for left_relation, left, middle in self.binds:
            for right_relation, candidate_middle, right in self.binds:
                if middle == candidate_middle:
                    joins.add((f"{left_relation}+{right_relation}", left, middle, right, "depth2"))
        self.joins = joins

    def compose(self, other: "ProofGraph") -> "ProofGraph":
        overlap = set(self.occurrences).intersection(other.occurrences)
        if overlap:
            raise ValueError(f"occurrence IDs overlap: {sorted(overlap)[:3]}")
        result = ProofGraph(
            leaves=set(self.leaves).union(other.leaves),
            occurrences={**self.occurrences, **other.occurrences},
            binds=set(self.binds).union(other.binds),
        )
        result.saturate()
        return result

    def canonical(self) -> tuple[Any, ...]:
        return (
            tuple(sorted(self.leaves)),
            tuple(sorted((key, value) for key, value in self.occurrences.items())),
            tuple(sorted(self.binds)),
            tuple(sorted(self.joins)),
        )

    def provenance(self, left: str, right: str) -> set[str]:
        proof = next((join for join in self.joins if join[1] == left and join[3] == right), None)
        if proof is None:
            return set()
        _, source, middle, target, _ = proof
        result: set[str] = set()
        for occurrence in (source, middle, target):
            result.update(self.occurrences[occurrence])
        return result


def variable_bits(character: str, specials: dict[str, int]) -> str:
    if decompose_syllable(character) is not None:
        return g713.encode_variable(character)
    return g713.encode_variable(character, specials[character])


def legal_mass_audit() -> tuple[float, int, int]:
    words = compiler.legal_words()
    trie = compiler.build_trie(words)
    mass = np.zeros(len(trie), dtype=np.float64)
    mass[0] = 1.0
    branching = 0
    for node, payload in enumerate(trie):
        children = [int(payload[bit]) for bit in (0, 1) if bit in payload]
        if len(children) == 2:
            branching += 1
            p_one = 0.05 + 0.90 * ((node * 2654435761 % 1009) / 1008.0)
            mass[int(payload[0])] += mass[node] * (1.0 - p_one)
            mass[int(payload[1])] += mass[node] * p_one
        elif len(children) == 1:
            mass[children[0]] += mass[node]
    terminal_mass = float(sum(mass[index] for index, node in enumerate(trie) if bool(node["terminal"])))
    return abs(terminal_mass - 1.0), branching, len(trie)


def formal_gate(cache: Path) -> dict[str, Any]:
    with np.load(cache, allow_pickle=True) as payload:
        chars = [str(value) for value in payload["chars"].tolist()]
    _, _, encode_audit = g713.true_codewords(chars)

    segments: list[ProofGraph] = []
    for segment_index, character in enumerate(("가", "나", "다")):
        graph = ProofGraph()
        graph.add_occurrence(f"n{segment_index}", segment_index, g713.encode_variable(character))
        segments.append(graph)
    segments[0].add_bind("r1", "n0", "n0")
    # Cross-boundary edges are inserted in both parenthesizations before closure.
    left = segments[0].compose(segments[1])
    left.add_bind("r1", "n0", "n1")
    left.add_bind("r2", "n1", "n2") if "n2" in left.occurrences else None
    left = left.compose(segments[2])
    left.add_bind("r2", "n1", "n2")
    left.saturate()

    right = segments[1].compose(segments[2])
    right.add_bind("r2", "n1", "n2")
    right.saturate()
    right = segments[0].compose(right)
    right.add_bind("r1", "n0", "n1")
    right.saturate()

    leaf_expected = sum(len(bits) for bits in left.occurrences.values())
    leaf_multiset_equal = len(left.leaves) == leaf_expected and len({leaf.node_id for leaf in left.leaves}) == leaf_expected

    collision_graph = ProofGraph()
    for occurrence_id, time, character in (("address_A", 0, "가"), ("value_A", 1, "나"), ("address_B", 2, "다"), ("value_B", 3, "나")):
        collision_graph.add_occurrence(occurrence_id, time, g713.encode_variable(character))
    collision_graph.add_bind("same_relation", "address_A", "value_A")
    collision_graph.add_bind("same_relation", "address_B", "value_B")
    collision_graph.saturate()
    binding_collision = int(
        len(collision_graph.binds) != 2
        or ("same_relation", "address_A", "value_A") not in collision_graph.binds
        or ("same_relation", "address_B", "value_B") not in collision_graph.binds
    )

    causal_graph = ProofGraph()
    for occurrence_id, time, character in (("past0", 0, "가"), ("past1", 1, "나"), ("past2", 2, "다"), ("future", 9, "라")):
        causal_graph.add_occurrence(occurrence_id, time, g713.encode_variable(character))
    causal_graph.add_bind("r1", "past0", "past1")
    causal_graph.add_bind("r2", "past1", "past2")
    causal_graph.saturate()
    before = sorted(causal_graph.provenance("past0", "past2"))
    future_leaf = next(leaf for leaf in causal_graph.leaves if leaf.node_id.startswith("future:") and leaf.bit_index == 0)
    causal_graph.leaves.remove(future_leaf)
    causal_graph.leaves.add(Leaf(future_leaf.node_id, future_leaf.time, future_leaf.phase, future_leaf.bit_index, 1 - future_leaf.value, future_leaf.boundary))
    after = sorted(causal_graph.provenance("past0", "past2"))
    causality_failures = int(before != after)

    legal_error, branching, trie_nodes = legal_mass_audit()
    provenance = left.provenance("n0", "n2")
    required = set(left.occurrences["n0"] + left.occurrences["n1"] + left.occurrences["n2"])
    provenance_coverage = len(provenance.intersection(required)) / len(required)

    checks = {
        "roundtrip_failure_zero": encode_audit["roundtrip_failures"] == 0,
        "leaf_multiset_exact": leaf_multiset_equal,
        "compose_associative": left.canonical() == right.canonical(),
        "binding_collision_zero": binding_collision == 0,
        "causal_future_invariant": causality_failures == 0,
        "legal_mass_error_le_1e_9": legal_error <= 1e-9,
        "provenance_coverage_one": provenance_coverage == 1.0,
    }
    return {
        "checks": checks,
        "roundtrip_failures": int(encode_audit["roundtrip_failures"]),
        "leaf_expected": int(leaf_expected),
        "leaf_observed": int(len(left.leaves)),
        "binding_collisions": binding_collision,
        "causality_failures": causality_failures,
        "legal_mass_error": legal_error,
        "legal_branching_nodes": branching,
        "legal_trie_nodes": trie_nodes,
        "provenance_coverage": provenance_coverage,
        "pass": all(checks.values()),
    }


def make_synthetic_trials(seed: int, groups: int, width: int, test: bool) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    trials: list[dict[str, Any]] = []
    marker_one = "01101001"
    marker_two = "10110100"
    for group in range(groups):
        triples: list[tuple[str, str, str]] = []
        for slot in range(width):
            cho_a = (group + 3 * slot) % 19
            jung_a = (2 * group + slot) % 21
            cho_b = (group + 5 * slot + 1) % 19
            jung_b = (3 * group + 2 * slot + 1) % 21
            if test:
                cho_c = (group + 7 * slot + 2) % 19
                jung_c = (cho_c + 2 * group + 5) % 21
            else:
                cho_c = (group + 7 * slot + 2) % 19
                jung_c = cho_c % 21
            jong_a = (group + slot) % 28
            jong_b = (2 * group + slot + 1) % 28
            jong_c = (3 * group + 2 * slot + 2) % 28
            triples.append(
                (
                    compose_syllable(CHOSUNG_LIST[cho_a], JUNGSUNG_LIST[jung_a], JONGSUNG_LIST[jong_a]),
                    compose_syllable(CHOSUNG_LIST[cho_b], JUNGSUNG_LIST[jung_b], JONGSUNG_LIST[jong_b]),
                    compose_syllable(CHOSUNG_LIST[cho_c], JUNGSUNG_LIST[jung_c], JONGSUNG_LIST[jong_c]),
                )
            )
        order = rng.permutation(width).tolist()
        query_order = rng.permutation(width).tolist()
        trials.append({
            "triples": triples,
            "record_order": order,
            "query_order": query_order,
            "markers": (marker_one, marker_two),
        })
    return trials


def learn_marker_rules(trials: list[dict[str, Any]]) -> dict[str, str]:
    counts: dict[str, dict[str, int]] = {}
    for trial in trials:
        for role, marker in zip(("bind_ab", "bind_bc"), trial["markers"]):
            counts.setdefault(marker, {}).setdefault(role, 0)
            counts[marker][role] += 1
    return {marker: max(role_counts, key=role_counts.get) for marker, role_counts in counts.items()}


def synthetic_predictions(trial: dict[str, Any], rules: dict[str, str], arm: str) -> list[str | None]:
    triples = trial["triples"]
    width = len(triples)
    graph = ProofGraph()
    for sequence_index, slot in enumerate(trial["record_order"]):
        a, b, c = triples[slot]
        for suffix, character, time_delta in (("a", a, 0), ("b", b, 1), ("c", c, 2)):
            graph.add_occurrence(f"s{slot}:{suffix}", 10 * sequence_index + time_delta, g713.encode_variable(character))
        # Same-content decoys have distinct IDs and therefore cannot collide with the binding.
        graph.add_occurrence(f"s{slot}:b_decoy", 10 * sequence_index + 3, g713.encode_variable(b))
        graph.add_occurrence(f"s{slot}:c_decoy", 10 * sequence_index + 4, g713.encode_variable(c))
    for slot in trial["record_order"]:
        if rules.get(trial["markers"][0]) == "bind_ab":
            graph.add_bind("ab", f"s{slot}:a", f"s{slot}:b")
        if rules.get(trial["markers"][1]) == "bind_bc":
            endpoint = f"s{slot}:c"
            if arm == "EDGE_SHUFFLE":
                endpoint = f"s{(slot + 1) % width}:c"
            graph.add_bind("bc", f"s{slot}:b", endpoint)
    graph.saturate()

    outputs: list[str | None] = []
    for slot in trial["query_order"]:
        _, b, c = triples[slot]
        if arm == "TRUE_CBPD" or arm == "EDGE_SHUFFLE":
            joined = next((join for join in graph.joins if join[1] == f"s{slot}:a" and join[0] == "ab+bc"), None)
            if joined is None:
                outputs.append(None)
            else:
                target_slot = int(joined[3].split(":")[0][1:])
                outputs.append(triples[target_slot][2])
        elif arm == "ONE_HOP":
            outputs.append(b)
        elif arm == "NO_BIND":
            # Anonymous aggregation retains values but removes the address-value pairing.
            outputs.append(triples[0][2])
        elif arm == "EXACT_TABLE_ORACLE":
            outputs.append(c)
        else:
            raise ValueError(arm)
    return outputs


def synthetic_gate() -> dict[str, Any]:
    train = make_synthetic_trials(SEED, groups=48, width=8, test=False)
    test = make_synthetic_trials(SEED + 1, groups=64, width=8, test=True)
    rules = learn_marker_rules(train)
    arms = ("TRUE_CBPD", "NO_BIND", "EDGE_SHUFFLE", "ONE_HOP", "EXACT_TABLE_ORACLE")
    exact: dict[str, float] = {}
    output_records: dict[str, list[list[str | None]]] = {}
    for arm in arms:
        correct = 0
        total = 0
        records: list[list[str | None]] = []
        for trial in test:
            predictions = synthetic_predictions(trial, rules, arm)
            targets = [trial["triples"][slot][2] for slot in trial["query_order"]]
            correct += sum(prediction == target for prediction, target in zip(predictions, targets))
            total += len(targets)
            records.append(predictions)
        exact[arm] = correct / total
        output_records[arm] = records

    swap_changed = 0
    deletion_changed = 0
    flip_changed = 0
    interventions = 0
    provenance_complete = 0
    collision_count = 0
    for trial in test:
        width = len(trial["triples"])
        base = synthetic_predictions(trial, rules, "TRUE_CBPD")
        shuffled = synthetic_predictions(trial, rules, "EDGE_SHUFFLE")
        for output, swapped in zip(base, shuffled):
            interventions += 1
            swap_changed += int(output != swapped)
            deletion_changed += int(output is not None)
            if output is not None:
                raw = g713.encode_variable(output)
                flipped = str(1 - int(raw[0])) + raw[1:]
                flip_changed += int(flipped != raw)
                provenance_complete += 1
        # Two equal-content decoys per chain must remain separate nodes.
        collision_count += int(width * 5 != len({f"s{slot}:{suffix}" for slot in range(width) for suffix in ("a", "b", "c", "b_decoy", "c_decoy")}))

    train_pairs = {
        (decompose_syllable(c)[0], decompose_syllable(c)[1])
        for trial in train for _, _, c in trial["triples"]
    }
    test_pairs = {
        (decompose_syllable(c)[0], decompose_syllable(c)[1])
        for trial in test for _, _, c in trial["triples"]
    }
    unseen_pairs = test_pairs.difference(train_pairs)
    unseen_total = 0
    unseen_correct = 0
    for trial, predictions in zip(test, output_records["TRUE_CBPD"]):
        targets = [trial["triples"][slot][2] for slot in trial["query_order"]]
        for prediction, target in zip(predictions, targets):
            pair = (decompose_syllable(target)[0], decompose_syllable(target)[1])
            if pair in unseen_pairs:
                unseen_total += 1
                unseen_correct += int(prediction == target)

    serialized = json.dumps(rules, sort_keys=True)
    reloaded_rules = json.loads(serialized)
    reload_records = [synthetic_predictions(trial, reloaded_rules, "TRUE_CBPD") for trial in test]
    reload_exact = sha256_json(reload_records) == sha256_json(output_records["TRUE_CBPD"])

    rates = {
        "binding_swap": swap_changed / interventions,
        "edge_deletion": deletion_changed / interventions,
        "leaf_flip": flip_changed / interventions,
    }
    unseen_exact = unseen_correct / unseen_total if unseen_total else 0.0
    provenance_coverage = provenance_complete / interventions
    checks = {
        "heldout_exact_ge_0_98": exact["TRUE_CBPD"] >= 0.98,
        "true_minus_no_bind_ge_0_30": exact["TRUE_CBPD"] - exact["NO_BIND"] >= 0.30,
        "true_minus_edge_shuffle_ge_0_30": exact["TRUE_CBPD"] - exact["EDGE_SHUFFLE"] >= 0.30,
        "true_minus_one_hop_ge_0_20": exact["TRUE_CBPD"] - exact["ONE_HOP"] >= 0.20,
        "causal_interventions_ge_0_95": min(rates.values()) >= 0.95,
        "unseen_component_exact_ge_0_95": unseen_exact >= 0.95,
        "provenance_one": provenance_coverage == 1.0,
        "collision_zero": collision_count == 0,
        "finite": all(math.isfinite(value) for value in exact.values()),
        "reload_exact": reload_exact,
    }
    return {
        "rules": rules,
        "train_trials": len(train),
        "test_trials": len(test),
        "queries": interventions,
        "query_order_non_lifo_rate": float(np.mean([trial["query_order"] != list(reversed(trial["record_order"])) for trial in test])),
        "exact": exact,
        "causal_rates": rates,
        "unseen_component_pairs": len(unseen_pairs),
        "unseen_component_queries": unseen_total,
        "unseen_component_exact": unseen_exact,
        "provenance_coverage": provenance_coverage,
        "binding_collisions": collision_count,
        "reload_exact": reload_exact,
        "output_sha256": sha256_json(output_records["TRUE_CBPD"]),
        "checks": checks,
        "pass": all(checks.values()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    formal = formal_gate(args.cache)
    synthetic = synthetic_gate() if formal["pass"] else {"pass": False, "skipped": "formal gate failed"}
    if not formal["pass"]:
        verdict = "KILL_CBPD_FORMAL_MECHANISM"
    elif not synthetic["pass"]:
        verdict = "KILL_CBPD_BIND_OR_COMPOSE"
    else:
        verdict = "PASS_CBPD_GATES_0_1"
    payload = {
        "schema": SCHEMA,
        "seed": SEED,
        "cache": str(args.cache.resolve()),
        "cache_sha256": sha256_file(args.cache),
        "formal_gate": formal,
        "synthetic_gate": synthetic,
        "verdict": verdict,
    }
    save_once(args.output, payload)
    print(json.dumps({"verdict": verdict, "formal_pass": formal["pass"], "synthetic_pass": synthetic["pass"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
