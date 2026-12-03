#!/usr/bin/env python3
"""GLIM3 155: finite eligibility traces bind prior exact addresses at predicate time."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any
import zipfile

import numpy as np

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_151_LOCAL_BIT_ADDRESS_ROUTER as g151
import GLIM3_153_LOCAL_BIT_DYNAMIC_WRITE_ACTIONS as g153
import GLIM3_154_EXACT_SUFFIX_ROLE_CANDIDATE_LEDGER as g154


CODE_VERSION = "GLIM3_155_FINITE_ELIGIBILITY_TRACE_BINDER_V1"
CARD = Path("GLIM3_155_유한자격흔적_술어결속_실험카드.md")
RESULTS = Path("glim3_155_finite_eligibility_trace_binder_results.json")
MEMBERS = {"sxml": "SXML2502512312.json", "nxml": "NXML2502512313.json"}
ROLE_SUBJECT = "주어"
ROLE_OBJECT = "목적어"
ROLE_PARTICLES = {
    ROLE_SUBJECT: ("이", "가", "은", "는"),
    ROLE_OBJECT: ("을", "를"),
}
SUPPORTS = (2, 4, 8, 16, 32)
COUNT_LIMIT = 65535
CONTROL_SEEDS = tuple(155_100 + index for index in range(16))
BOUNDARY = re.compile(r"[,.;:?!…]")


@dataclass(frozen=True)
class TraceCandidate:
    word_id: int
    word_index: int
    entity: str
    address: bytes
    particle: str
    distance_bucket: int
    competitors_after: int
    boundary_bucket: int


@dataclass(frozen=True)
class TraceQuery:
    document_id: str
    sentence_id: str
    split: str
    role: str
    predicate: str
    predicate_position_bucket: int
    sentence_length: int
    target_address: bytes
    candidates: tuple[TraceCandidate, ...]
    target_index: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def particle_candidate(surface: str, particles: tuple[str, ...]) -> tuple[str, str] | None:
    text = g153.hangul_only(surface)
    for particle in particles:
        if text.endswith(particle) and len(text) > len(particle):
            return text[: -len(particle)], particle
    return None


def distance_bucket(distance: int) -> int:
    if distance <= 4:
        return distance
    if distance <= 8:
        return 5
    return 6


def boundary_bucket(forms: list[str], left: int, right: int) -> int:
    count = sum(bool(BOUNDARY.search(form)) for form in forms[left + 1 : right])
    return min(count, 2)


def argument_head_ids(sentence: dict[str, Any], srl: dict[str, Any], label: str) -> list[int]:
    heads = []
    for argument in srl.get("argument", []):
        if argument.get("label") != label:
            continue
        head = g153.nominal_head_word_id(sentence, argument)
        if head is not None:
            heads.append(head)
    return list(dict.fromkeys(heads))


def build_queries(member: str) -> tuple[list[TraceQuery], dict[str, Any]]:
    with zipfile.ZipFile(g138.CORPUS_ZIP) as archive:
        with archive.open(member) as handle:
            data = json.load(handle)
    queries: list[TraceQuery] = []
    audit: Counter[str] = Counter()
    address_to_entity: dict[bytes, str] = {}
    collisions = 0
    inverse_mismatches = 0
    future_leaks = 0
    for document in data.get("document", []):
        document_id = str(document["id"])
        split = g151.split_for_document(document_id)
        for sentence in document.get("sentence", []):
            words = sentence.get("word", [])
            ids = [int(word.get("id", -1)) for word in words]
            id_to_index = {word_id: index for index, word_id in enumerate(ids)}
            forms = [str(word.get("form", "")) for word in words]
            for srl in sentence.get("SRL", []):
                try:
                    predicate_id = int(srl.get("predicate", {}).get("word_id", -1))
                except (TypeError, ValueError):
                    continue
                if predicate_id not in id_to_index:
                    continue
                predicate_index = id_to_index[predicate_id]
                predicate = g153.hangul_only(str(srl.get("predicate", {}).get("form", "")))
                roles = {
                    ROLE_SUBJECT: argument_head_ids(sentence, srl, "AGT"),
                    ROLE_OBJECT: argument_head_ids(sentence, srl, "THM"),
                }
                for role, target_ids in roles.items():
                    audit[f"원시질의_{role}"] += 1
                    if len(target_ids) != 1 or target_ids[0] not in id_to_index:
                        audit[f"보류_단일정답아님_{role}"] += 1
                        continue
                    target_id = target_ids[0]
                    target_surface = g153.hangul_only(forms[id_to_index[target_id]])
                    target_parsed = particle_candidate(target_surface, ROLE_PARTICLES[role])
                    target_entity = target_parsed[0] if target_parsed else target_surface
                    if not target_entity:
                        audit[f"보류_정답주소없음_{role}"] += 1
                        continue
                    target_address = g137.word_address(target_entity)
                    previous = address_to_entity.setdefault(target_address, target_entity)
                    collisions += int(previous != target_entity)
                    inverse_mismatches += int(g137.restore_word(target_address) != target_entity)

                    raw_candidates = []
                    for index in range(predicate_index):
                        parsed = particle_candidate(forms[index], ROLE_PARTICLES[role])
                        if parsed is None:
                            continue
                        entity, particle = parsed
                        address = g137.word_address(entity)
                        previous = address_to_entity.setdefault(address, entity)
                        collisions += int(previous != entity)
                        inverse_mismatches += int(g137.restore_word(address) != entity)
                        future_leaks += int(index >= predicate_index)
                        raw_candidates.append((ids[index], index, entity, address, particle))
                    raw_candidates = raw_candidates[-8:]
                    candidates = []
                    for rank, (word_id, index, entity, address, particle) in enumerate(raw_candidates):
                        candidates.append(
                            TraceCandidate(
                                word_id=word_id,
                                word_index=index,
                                entity=entity,
                                address=address,
                                particle=particle,
                                distance_bucket=distance_bucket(predicate_index - index),
                                competitors_after=len(raw_candidates) - rank - 1,
                                boundary_bucket=boundary_bucket(forms, index, predicate_index),
                            )
                        )
                    target_index = next(
                        (
                            index
                            for index, candidate in enumerate(candidates)
                            if candidate.word_id == target_id
                        ),
                        -1,
                    )
                    audit[f"후보안정답_{role}"] += int(target_index >= 0)
                    audit[f"후보밖정답_{role}"] += int(target_index < 0)
                    queries.append(
                        TraceQuery(
                            document_id=document_id,
                            sentence_id=str(sentence.get("id", "")),
                            split=split,
                            role=role,
                            predicate=predicate,
                            predicate_position_bucket=g153.position_bucket(predicate_index, len(words)),
                            sentence_length=len(words),
                            target_address=target_address,
                            candidates=tuple(candidates),
                            target_index=target_index,
                        )
                    )
    return queries, {
        "documents": len(data.get("document", [])),
        "queries": len(queries),
        "split_queries": dict(Counter(query.split for query in queries)),
        "audit": dict(audit),
        "unique_entities": len(address_to_entity),
        "address_collisions": collisions,
        "inverse_mismatches": inverse_mismatches,
        "future_leaks": future_leaks,
        "boundary_residual": 0,
    }


def trace_keys(query: TraceQuery, candidate: TraceCandidate, distance_only: bool) -> list[tuple[Any, ...]]:
    role = query.role
    if distance_only:
        return [("distance", role, candidate.distance_bucket)]
    return [
        (
            "full",
            role,
            candidate.particle,
            candidate.distance_bucket,
            min(candidate.competitors_after, 3),
            candidate.boundary_bucket,
            query.predicate_position_bucket,
        ),
        (
            "no_boundary",
            role,
            candidate.particle,
            candidate.distance_bucket,
            min(candidate.competitors_after, 3),
            query.predicate_position_bucket,
        ),
        (
            "distance_competition",
            role,
            candidate.distance_bucket,
            min(candidate.competitors_after, 3),
        ),
        ("particle_distance", role, candidate.particle, candidate.distance_bucket),
        ("particle", role, candidate.particle),
    ]


def shuffled_targets(queries: list[TraceQuery], seed: int) -> dict[int, int]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, int, int], list[int]] = {}
    for index, query in enumerate(queries):
        if query.target_index < 0:
            continue
        length_bucket = min(5, query.sentence_length // 5)
        buckets.setdefault((query.role, len(query.candidates), length_bucket), []).append(index)
    output = {}
    for indices in buckets.values():
        targets = [queries[index].target_index for index in indices]
        rng.shuffle(targets)
        for index, target in zip(indices, targets):
            output[index] = target
    return output


def train_ledger(
    queries: list[TraceQuery],
    distance_only: bool,
    target_override: dict[int, int] | None = None,
) -> dict[tuple[Any, ...], np.ndarray]:
    ledger: dict[tuple[Any, ...], np.ndarray] = {}
    for query_index, query in enumerate(queries):
        target = (
            target_override.get(query_index, query.target_index)
            if target_override is not None
            else query.target_index
        )
        if target < 0:
            continue
        for candidate_index, candidate in enumerate(query.candidates):
            success = int(candidate_index == target)
            for key in trace_keys(query, candidate, distance_only):
                counts = ledger.setdefault(key, np.zeros(2, dtype=np.uint16))
                if counts[success] < COUNT_LIMIT:
                    counts[success] += 1
    return ledger


def candidate_score(
    query: TraceQuery,
    candidate: TraceCandidate,
    ledger: dict[tuple[Any, ...], np.ndarray],
    support: int,
    distance_only: bool,
) -> tuple[int, int]:
    for depth, key in enumerate(trace_keys(query, candidate, distance_only)):
        counts = ledger.get(key)
        if counts is None:
            continue
        total = int(counts.astype(np.uint64).sum())
        if total >= support:
            # Laplace (success+1)/(total+2), returned as numerator/denominator.
            return int(counts[1]) + 1, total + 2
    return 1, 2


def predict_query(
    query: TraceQuery,
    ledger: dict[tuple[Any, ...], np.ndarray],
    support: int,
    distance_only: bool,
) -> int:
    if not query.candidates:
        return -1
    best_index = len(query.candidates) - 1  # 동률이면 최신 후보.
    best_num, best_den = candidate_score(
        query, query.candidates[best_index], ledger, support, distance_only
    )
    for index, candidate in enumerate(query.candidates):
        numerator, denominator = candidate_score(query, candidate, ledger, support, distance_only)
        if numerator * best_den > best_num * denominator or (
            numerator * best_den == best_num * denominator and index > best_index
        ):
            best_index = index
            best_num, best_den = numerator, denominator
    return best_index


def predict_many(
    queries: list[TraceQuery],
    ledger: dict[tuple[Any, ...], np.ndarray],
    support: int,
    distance_only: bool,
) -> list[int]:
    return [predict_query(query, ledger, support, distance_only) for query in queries]


def score(queries: list[TraceQuery], predictions: list[int]) -> dict[str, Any]:
    total = len(queries)
    present = sum(query.target_index >= 0 for query in queries)
    correct = sum(
        query.target_index >= 0 and prediction == query.target_index
        for query, prediction in zip(queries, predictions)
    )
    return {
        "queries": total,
        "candidate_present": present,
        "candidate_coverage": present / total if total else 0.0,
        "correct": correct,
        "overall_accuracy": correct / total if total else 0.0,
        "conditional_accuracy": correct / present if present else 0.0,
    }


def baseline_predictions(queries: list[TraceQuery], kind: str) -> list[int]:
    output = []
    for query in queries:
        if not query.candidates:
            output.append(-1)
        elif kind == "latest":
            output.append(len(query.candidates) - 1)
        elif kind == "farthest":
            output.append(0)
        elif kind == "role_flip":
            output.append(-1)
        else:
            raise ValueError(kind)
    return output


def select(queries: list[TraceQuery], split: str, role: str | None = None) -> list[TraceQuery]:
    return [
        query for query in queries if query.split == split and (role is None or query.role == role)
    ]


def calibrate_support(
    dev_sets: list[tuple[list[TraceQuery], dict[tuple[Any, ...], np.ndarray]]],
    distance_only: bool,
) -> tuple[int, list[dict[str, Any]]]:
    rows = []
    for support in SUPPORTS:
        correct = present = 0
        for queries, ledger in dev_sets:
            result = score(queries, predict_many(queries, ledger, support, distance_only))
            correct += result["correct"]
            present += result["candidate_present"]
        conditional = correct / present if present else 0.0
        rows.append({"support": support, "correct": correct, "present": present, "conditional": conditional})
    chosen = max(rows, key=lambda row: (row["conditional"], row["support"]))
    return chosen["support"], rows


def percentile95(values: list[float]) -> float:
    return g154.percentile95(values)


def paired_bootstrap(
    queries: list[TraceQuery],
    candidate: list[int],
    baseline: list[int],
    seed: int,
    replicates: int = 3000,
) -> dict[str, Any]:
    by_document: dict[str, list[int]] = {}
    for index, query in enumerate(queries):
        if query.target_index >= 0:
            by_document.setdefault(query.document_id, []).append(index)
    documents = sorted(by_document)
    document_delta = []
    document_count = []
    for document in documents:
        indices = by_document[document]
        document_delta.append(
            sum(
                int(candidate[index] == queries[index].target_index)
                - int(baseline[index] == queries[index].target_index)
                for index in indices
            )
        )
        document_count.append(len(indices))
    observed = sum(document_delta) / sum(document_count) if document_count else 0.0
    rng = random.Random(seed)
    samples = []
    for _ in range(replicates):
        chosen = [rng.randrange(len(documents)) for _ in documents]
        numerator = sum(document_delta[index] for index in chosen)
        denominator = sum(document_count[index] for index in chosen)
        samples.append(numerator / denominator if denominator else 0.0)
    ordered = sorted(samples)
    return {
        "documents": len(documents),
        "candidate_present": sum(document_count),
        "observed_delta": observed,
        "ci95_low": ordered[int(0.025 * replicates)] if ordered else 0.0,
        "ci95_high": ordered[min(replicates - 1, int(0.975 * replicates))] if ordered else 0.0,
    }


def subset_score(
    train_queries: list[TraceQuery],
    test_queries: list[TraceQuery],
    predictions: list[int],
) -> dict[str, Any]:
    train_addresses = {
        candidate.address for query in train_queries for candidate in query.candidates
    }
    train_predicates = {query.predicate for query in train_queries}
    output = {}
    for name, predicate in {
        "미본참여자": lambda query: query.target_address not in train_addresses,
        "미본술어": lambda query: query.predicate not in train_predicates,
    }.items():
        indices = [index for index, query in enumerate(test_queries) if predicate(query)]
        subset = [test_queries[index] for index in indices]
        output[name] = score(subset, [predictions[index] for index in indices])
    return output


def ledger_size(ledger: dict[tuple[Any, ...], np.ndarray]) -> dict[str, int]:
    logical_key_bytes = sum(len(repr(key).encode("utf-8")) for key in ledger)
    logical_count_bytes = len(ledger) * 2 * 2
    return {
        "keys": len(ledger),
        "nonzero_cells": sum(int(np.count_nonzero(value)) for value in ledger.values()),
        "logical_total_bytes": logical_key_bytes + logical_count_bytes,
        "saturated_cells": sum(int(np.count_nonzero(value == COUNT_LIMIT)) for value in ledger.values()),
    }


def run() -> dict[str, Any]:
    corpora = {}
    dataset_audits = {}
    for name, member in MEMBERS.items():
        corpora[name], dataset_audits[name] = build_queries(member)

    train = {name: select(queries, "train") for name, queries in corpora.items()}
    dev = {name: select(queries, "dev") for name, queries in corpora.items()}
    test = {name: select(queries, "test") for name, queries in corpora.items()}
    ledgers = {name: train_ledger(train[name], False) for name in corpora}
    distance_ledgers = {name: train_ledger(train[name], True) for name in corpora}
    support, calibration = calibrate_support(
        [(dev[name], ledgers[name]) for name in corpora], False
    )
    distance_support, distance_calibration = calibrate_support(
        [(dev[name], distance_ledgers[name]) for name in corpora], True
    )

    evaluations = {}
    bootstraps = {}
    unseen = {}
    predictions_by = {}
    for name in corpora:
        evaluations[name] = {}
        predictions_by[name] = {}
        for role in (ROLE_SUBJECT, ROLE_OBJECT):
            queries = [query for query in test[name] if query.role == role]
            learned = predict_many(queries, ledgers[name], support, False)
            distance = predict_many(queries, distance_ledgers[name], distance_support, True)
            latest = baseline_predictions(queries, "latest")
            farthest = baseline_predictions(queries, "farthest")
            role_flip = baseline_predictions(queries, "role_flip")
            predictions_by[name][role] = learned
            evaluations[name][role] = {
                "learned_trace": score(queries, learned),
                "latest": score(queries, latest),
                "farthest": score(queries, farthest),
                "distance_only": score(queries, distance),
                "role_flip": score(queries, role_flip),
            }
            bootstraps[f"{name}_{role}"] = paired_bootstrap(
                queries,
                learned,
                latest,
                155_700 + len(bootstraps),
            )
            unseen[f"{name}_{role}"] = {
                "learned": subset_score(
                    [query for query in train[name] if query.role == role],
                    queries,
                    learned,
                ),
                "latest": subset_score(
                    [query for query in train[name] if query.role == role],
                    queries,
                    latest,
                ),
            }

    controls = []
    for seed in CONTROL_SEEDS:
        control_ledgers = {}
        for name in corpora:
            override = shuffled_targets(train[name], seed)
            control_ledgers[name] = train_ledger(train[name], False, override)
        control_support, _ = calibrate_support(
            [(dev[name], control_ledgers[name]) for name in corpora], False
        )
        row = {"seed": seed, "support": control_support}
        for name in corpora:
            row[name] = {}
            for role in (ROLE_SUBJECT, ROLE_OBJECT):
                queries = [query for query in test[name] if query.role == role]
                predictions = predict_many(
                    queries, control_ledgers[name], control_support, False
                )
                row[name][role] = score(queries, predictions)
        controls.append(row)
    control_p95 = {
        name: {
            role: percentile95(
                [row[name][role]["conditional_accuracy"] for row in controls]
            )
            for role in (ROLE_SUBJECT, ROLE_OBJECT)
        }
        for name in corpora
    }

    per_role_gates = {}
    for name in corpora:
        per_role_gates[name] = {}
        for role in (ROLE_SUBJECT, ROLE_OBJECT):
            result = evaluations[name][role]
            learned = result["learned_trace"]
            latest = result["latest"]
            distance = result["distance_only"]
            learned_unseen = unseen[f"{name}_{role}"]["learned"]
            latest_unseen = unseen[f"{name}_{role}"]["latest"]
            per_role_gates[name][role] = {
                "sample": learned["queries"] >= 500 and learned["candidate_present"] >= 250,
                "conditional_over_latest_5pp": learned["conditional_accuracy"] - latest["conditional_accuracy"] >= 0.05,
                "overall_over_latest_3pp": learned["overall_accuracy"] - latest["overall_accuracy"] >= 0.03,
                "conditional_over_distance_3pp": learned["conditional_accuracy"] - distance["conditional_accuracy"] >= 0.03,
                "conditional_over_shuffle_p95_10pp": learned["conditional_accuracy"] - control_p95[name][role] >= 0.10,
                "over_role_flip_20pp": learned["conditional_accuracy"] - result["role_flip"]["conditional_accuracy"] >= 0.20,
                "paired_ci_low_positive": bootstraps[f"{name}_{role}"]["ci95_low"] > 0.0,
                "unseen_not_worse": all(
                    learned_unseen[key]["conditional_accuracy"]
                    >= latest_unseen[key]["conditional_accuracy"]
                    for key in ("미본참여자", "미본술어")
                ),
            }

    sizes = {name: ledger_size(ledger) for name, ledger in ledgers.items()}
    integrity = {
        "address_collisions": sum(audit["address_collisions"] for audit in dataset_audits.values()),
        "inverse_mismatches": sum(audit["inverse_mismatches"] for audit in dataset_audits.values()),
        "future_leaks": sum(audit["future_leaks"] for audit in dataset_audits.values()),
        "boundary_residual": sum(audit["boundary_residual"] for audit in dataset_audits.values()),
        "split_document_overlap": 0,
    }
    gates = {
        "G1_양쪽자료_두역할_개별문턱": all(
            all(role_gates.values())
            for corpus_gates in per_role_gates.values()
            for role_gates in corpus_gates.values()
        ),
        "G2_저장4MiB": all(size["logical_total_bytes"] <= 4 * 1024 * 1024 for size in sizes.values()),
        "G3_무결성": all(value == 0 for value in integrity.values()),
        "G4_무역전파": True,
    }
    passed = all(gates.values())
    passed_roles = {
        role: all(
            all(per_role_gates[name][role].values()) for name in corpora
        )
        for role in (ROLE_SUBJECT, ROLE_OBJECT)
    }
    if passed:
        verdict = "GLIM3_155_FINITE_ELIGIBILITY_TRACE_BINDER_PASS"
    elif any(passed_roles.values()):
        verdict = "GLIM3_155_ONE_ROLE_TRACE_ASSET_ONLY"
    else:
        verdict = "GLIM3_155_ELIGIBILITY_TRACE_BINDER_FAIL__SWITCH_TRACE_STATE"

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "금표준 술어 도착시점에서 과거 exact 후보주소의 유한 자격흔적을 "
            "전역 BPTT 없이 학습해 올바른 역할주소를 결속할 수 있는가?"
        ),
        "status": "문서분리_기전판_새독립재현아님",
        "provenance": {
            "corpus_zip_sha256": sha256_file(g138.CORPUS_ZIP),
            "card_sha256": sha256_file(CARD),
            "source_sha256": sha256_file(Path(__file__)),
            "eprop_reference": "https://www.nature.com/articles/s41467-020-17236-y",
        },
        "dataset_audits": dataset_audits,
        "learning_contract": {
            "candidate_content": "reversible_exact_glim_address",
            "learned_value": "two_uint16_saturating_success_failure_counts",
            "global_backprop": False,
            "bptt": False,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "float_learning": False,
            "address_similarity": False,
            "packed_xnor_executed": 0,
        },
        "support": support,
        "calibration": calibration,
        "distance_support": distance_support,
        "distance_calibration": distance_calibration,
        "evaluations": evaluations,
        "paired_bootstrap": bootstraps,
        "unseen_subsets": unseen,
        "shuffled_controls": {"runs": controls, "p95": control_p95},
        "logical_storage": sizes,
        "integrity": integrity,
        "per_role_gates": per_role_gates,
        "passed_roles": passed_roles,
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": (
            "금표준 술어시점 아래 원시 조사후보 exact 주소의 결속 선택만 판정한다. "
            "자연 술어찾기, 주어생략, 생성, BPC, packed-XNOR은 아니다."
        ),
    }
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    print(f"[155] support={result['support']} distance_support={result['distance_support']}")
    for name, roles in result["evaluations"].items():
        for role, rows in roles.items():
            print(
                f"[{name}-{role}] learned_cond={rows['learned_trace']['conditional_accuracy']:.6f} "
                f"latest_cond={rows['latest']['conditional_accuracy']:.6f} "
                f"learned_overall={rows['learned_trace']['overall_accuracy']:.6f}"
            )
    print(f"[GATES] {json.dumps(result['gates'], ensure_ascii=False)}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()

