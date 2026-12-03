#!/usr/bin/env python3
"""GLIM3 349Q: 자연 사건 삼항조건 인자분해의 부동소수 정보상한."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Iterable

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn

import GLIM3_348P_CROSS_ROLE_PREDICATE_PREFERENCE_DIRECT as e348


CODE_VERSION = "GLIM3_349Q_TERNARY_CONDITIONAL_FACTOR_CEILING_V1"
LEDGER = Path("glim3_129_t1_binary_event_ledger.jsonl")
CARD = Path("GLIM3_349Q_삼항조건_연결인자_정보상한카드.md")
SMOKE_RESULTS = Path("_glim3_349q_local/glim3_349q_actual_type_smoke.json")
RESULTS = Path("_glim3_349q_local/glim3_349q_ternary_ceiling_results.json")
RANK = 32
EPOCHS = 60
SMOKE_EPOCHS = 4
BATCH_SIZE = 256
LEARNING_RATE = 0.025
WEIGHT_DECAY = 1e-5
MODEL_SEED = 349_101
PREDICATE_CONTROL_SEED = 349_201
SUBJECT_CONTROL_SEED = 349_202
BOOTSTRAP_SEED = 349_701
BOOTSTRAPS = 5_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def sattolo_indices(size: int, seed: int) -> np.ndarray:
    values = list(range(size))
    rng = random.Random(seed)
    for index in range(size - 1, 0, -1):
        other = rng.randrange(index)
        values[index], values[other] = values[other], values[index]
    if size > 1 and any(index == value for index, value in enumerate(values)):
        raise AssertionError("Sattolo control contains a fixed point")
    return np.asarray(values, dtype=np.int64)


def make_vocabulary(values: Iterable[str]) -> tuple[list[str], dict[str, int]]:
    ordered = sorted(set(values))
    return ordered, {value: index for index, value in enumerate(ordered)}


def index_events(
    train: list[dict[str, str]],
) -> tuple[np.ndarray, dict[str, Any]]:
    subjects, subject_index = make_vocabulary(row["subject"] for row in train)
    predicates, predicate_index = make_vocabulary(row["predicate"] for row in train)
    objects, object_index = make_vocabulary(row["object"] for row in train)
    triples = np.asarray(
        [
            (
                subject_index[row["subject"]],
                predicate_index[row["predicate"]],
                object_index[row["object"]],
            )
            for row in train
        ],
        dtype=np.int64,
    )
    return triples, {
        "subjects": subjects,
        "predicates": predicates,
        "objects": objects,
        "subject_index": subject_index,
        "predicate_index": predicate_index,
        "object_index": object_index,
    }


def build_queries(
    train: list[dict[str, str]],
    development: list[dict[str, str]],
    vocabulary: dict[str, Any],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    train_triples = {
        (row["subject"], row["predicate"], row["object"]) for row in train
    }
    train_sp = {(row["subject"], row["predicate"]) for row in train}
    train_po = {(row["predicate"], row["object"]) for row in train}
    train_so = {(row["subject"], row["object"]) for row in train}
    subject_vocabulary = set(vocabulary["subjects"])
    predicate_vocabulary = set(vocabulary["predicates"])
    object_vocabulary = set(vocabulary["objects"])

    eligible: list[dict[str, str]] = []
    pair_leaks = 0
    for row in sorted(development, key=lambda item: item["sentence_sha256"]):
        triple = (row["subject"], row["predicate"], row["object"])
        if (
            row["subject"] not in subject_vocabulary
            or row["predicate"] not in predicate_vocabulary
            or row["object"] not in object_vocabulary
            or triple in train_triples
        ):
            continue
        unseen = (
            (row["subject"], row["predicate"]) not in train_sp
            and (row["predicate"], row["object"]) not in train_po
            and (row["subject"], row["object"]) not in train_so
        )
        if not unseen:
            pair_leaks += 1
            continue
        eligible.append(row)

    unique: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in eligible:
        unique.setdefault((row["subject"], row["predicate"], row["object"]), row)
    queries = list(unique.values())
    return queries, {
        "eligible_before_dedup": len(eligible),
        "queries": len(queries),
        "duplicates_removed": len(eligible) - len(queries),
        "excluded_observed_pair_rows": pair_leaks,
        "unique_subjects": len({row["subject"] for row in queries}),
        "unique_predicates": len({row["predicate"] for row in queries}),
        "unique_targets": len({row["object"] for row in queries}),
    }


class TernaryFactor(nn.Module):
    def __init__(self, n_subjects: int, n_predicates: int, n_objects: int) -> None:
        super().__init__()
        self.subject = nn.Embedding(n_subjects, RANK)
        self.predicate = nn.Embedding(n_predicates, RANK)
        self.object = nn.Embedding(n_objects, RANK)
        self.object_bias = nn.Parameter(torch.zeros(n_objects))
        generator = torch.Generator(device="cpu").manual_seed(MODEL_SEED)
        for embedding in (self.subject, self.predicate, self.object):
            values = torch.randn(embedding.weight.shape, generator=generator) * 0.08
            with torch.no_grad():
                embedding.weight.copy_(values)

    def forward(self, subjects: torch.Tensor, predicates: torch.Tensor) -> torch.Tensor:
        query = self.subject(subjects) * self.predicate(predicates)
        return query @ self.object.weight.T + self.object_bias


@torch.no_grad()
def mean_loss(
    model: TernaryFactor,
    triples: np.ndarray,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    seen = 0
    for start in range(0, len(triples), BATCH_SIZE):
        batch = torch.as_tensor(triples[start : start + BATCH_SIZE], device=device)
        logits = model(batch[:, 0], batch[:, 1])
        loss = nn.functional.cross_entropy(logits, batch[:, 2], reduction="sum")
        total += float(loss.item())
        seen += len(batch)
    return total / max(1, seen)


def train_model(
    triples: np.ndarray,
    sizes: tuple[int, int, int],
    device: torch.device,
    epochs: int,
) -> tuple[TernaryFactor, dict[str, float | int]]:
    torch.manual_seed(MODEL_SEED)
    model = TernaryFactor(*sizes).to(device)
    initial_loss = mean_loss(model, triples, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    rng = np.random.default_rng(MODEL_SEED)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(triples))
        for start in range(0, len(order), BATCH_SIZE):
            batch = torch.as_tensor(triples[order[start : start + BATCH_SIZE]], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(
                model(batch[:, 0], batch[:, 1]), batch[:, 2]
            )
            loss.backward()
            optimizer.step()
    final_loss = mean_loss(model, triples, device)
    return model, {
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "relative_loss_reduction": (initial_loss - final_loss) / initial_loss,
        "epochs": epochs,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }


@torch.no_grad()
def model_scores(
    model: TernaryFactor,
    queries: list[dict[str, str]],
    vocabulary: dict[str, Any],
    device: torch.device,
) -> list[np.ndarray]:
    model.eval()
    subjects = torch.as_tensor(
        [vocabulary["subject_index"][row["subject"]] for row in queries],
        dtype=torch.long,
        device=device,
    )
    predicates = torch.as_tensor(
        [vocabulary["predicate_index"][row["predicate"]] for row in queries],
        dtype=torch.long,
        device=device,
    )
    rows: list[np.ndarray] = []
    for start in range(0, len(queries), BATCH_SIZE):
        score = model(
            subjects[start : start + BATCH_SIZE], predicates[start : start + BATCH_SIZE]
        )
        rows.extend(score.detach().cpu().numpy().astype(np.float64, copy=False))
    return rows


def sparse_scores(graph: dict[str, Any], cue: str, objects: list[str]) -> np.ndarray:
    row = graph["rows"].get(cue, {})
    return np.asarray([float(row.get(obj, 0)) for obj in objects], dtype=np.float64)


def cctc_scores(graph: dict[str, Any], cue: str, objects: list[str]) -> np.ndarray:
    scores = e348.fast_baseline(graph, cue)
    return np.asarray([float(scores.get(obj, 0)) for obj in objects], dtype=np.float64)


def candidate_mask(
    query: dict[str, str],
    so_graph: dict[str, Any],
    po_graph: dict[str, Any],
    objects: list[str],
) -> np.ndarray:
    forbidden = set(so_graph["raw_counts"].get(query["subject"], {}))
    forbidden.update(po_graph["raw_counts"].get(query["predicate"], {}))
    return np.asarray([obj not in forbidden for obj in objects], dtype=bool)


def auc_top100(scores: np.ndarray, target: int, mask: np.ndarray) -> tuple[float, float]:
    if not mask[target]:
        raise AssertionError("strict-unseen target left the candidate universe")
    selected = scores[mask]
    target_score = float(scores[target])
    lower = int(np.count_nonzero(selected < target_score))
    equal = int(np.count_nonzero(selected == target_score)) - 1
    greater = int(np.count_nonzero(selected > target_score))
    denominator = max(1, len(selected) - 1)
    auc = (lower + 0.5 * equal) / denominator
    top100 = min(1.0, max(0.0, (100 - greater) / max(1, equal + 1)))
    return float(auc), float(top100)


def paired_predicate_bootstrap(
    queries: list[dict[str, str]], differences: list[float]
) -> dict[str, float | int]:
    grouped: dict[str, list[float]] = {}
    for query, difference in zip(queries, differences):
        grouped.setdefault(query["predicate"], []).append(float(difference))
    keys = sorted(grouped)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(BOOTSTRAPS, dtype=np.float64)
    for draw in range(BOOTSTRAPS):
        sampled = rng.integers(0, len(keys), len(keys))
        values: list[float] = []
        for index in sampled:
            values.extend(grouped[keys[int(index)]])
        draws[draw] = float(np.mean(values))
    return {
        "predicate_groups": len(keys),
        "samples": BOOTSTRAPS,
        "mean_query_weighted": float(np.mean(differences)),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
    }


def run(smoke: bool) -> dict[str, Any]:
    started = time.perf_counter()
    events, address_audit = e348.load_events(LEDGER)
    parts = e348.partition(events)
    train = parts["A_train"]
    development = parts["B_development"]
    epochs = SMOKE_EPOCHS if smoke else EPOCHS
    if smoke:
        train = train[: min(2_000, len(train))]
        development = development[: min(400, len(development))]

    sentence_sets = {
        name: {row["sentence_sha256"] for row in rows} for name, rows in parts.items()
    }
    split_overlap = sum(
        len(sentence_sets[left] & sentence_sets[right])
        for left, right in (
            ("A_train", "B_development"),
            ("A_train", "C_independent"),
            ("B_development", "C_independent"),
        )
    )

    triples, vocabulary = index_events(train)
    queries, query_audit = build_queries(train, development, vocabulary)
    if smoke:
        queries = queries[: min(48, len(queries))]
        query_audit = {**query_audit, "smoke_queries_used": len(queries)}

    subjects = vocabulary["subjects"]
    predicates = vocabulary["predicates"]
    objects = vocabulary["objects"]
    sizes = (len(subjects), len(predicates), len(objects))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    predicate_permutation = sattolo_indices(len(predicates), PREDICATE_CONTROL_SEED)
    subject_permutation = sattolo_indices(len(subjects), SUBJECT_CONTROL_SEED)
    predicate_control_triples = triples.copy()
    predicate_control_triples[:, 1] = predicate_permutation[predicate_control_triples[:, 1]]
    subject_control_triples = triples.copy()
    subject_control_triples[:, 0] = subject_permutation[subject_control_triples[:, 0]]

    main_model, main_training = train_model(triples, sizes, device, epochs)
    predicate_model, predicate_training = train_model(
        predicate_control_triples, sizes, device, epochs
    )
    subject_model, subject_training = train_model(
        subject_control_triples, sizes, device, epochs
    )

    main_rows = model_scores(main_model, queries, vocabulary, device)
    predicate_rows = model_scores(predicate_model, queries, vocabulary, device)
    subject_rows = model_scores(subject_model, queries, vocabulary, device)
    finite_rate = float(
        np.mean(
            [
                np.isfinite(row).all()
                for rows in (main_rows, predicate_rows, subject_rows)
                for row in rows
            ]
        )
    ) if queries else 0.0
    predicate_rank_difference = float(
        np.mean(
            [not np.array_equal(np.argsort(main), np.argsort(control))
             for main, control in zip(main_rows, predicate_rows)]
        )
    ) if queries else 0.0
    subject_rank_difference = float(
        np.mean(
            [not np.array_equal(np.argsort(main), np.argsort(control))
             for main, control in zip(main_rows, subject_rows)]
        )
    ) if queries else 0.0

    pair_leak_count = 0
    train_sp = {(row["subject"], row["predicate"]) for row in train}
    train_po = {(row["predicate"], row["object"]) for row in train}
    train_so = {(row["subject"], row["object"]) for row in train}
    for row in queries:
        pair_leak_count += int((row["subject"], row["predicate"]) in train_sp)
        pair_leak_count += int((row["predicate"], row["object"]) in train_po)
        pair_leak_count += int((row["subject"], row["object"]) in train_so)

    direct_gates = {
        "split_overlap_zero": split_overlap == 0,
        "address_integrity": (
            address_audit["address_collisions"] == 0
            and address_audit["inverse_mismatches"] == 0
            and address_audit["source_address_mismatches"] == 0
        ),
        "queries_ge_256": smoke or query_audit["queries"] >= 256,
        "unique_predicates_ge_64": smoke or query_audit["unique_predicates"] >= 64,
        "unique_targets_ge_128": smoke or query_audit["unique_targets"] >= 128,
        "all_pair_leaks_zero": pair_leak_count == 0,
        "main_loss_gate": (
            main_training["relative_loss_reduction"] > 0.0
            if smoke
            else main_training["relative_loss_reduction"] >= 0.20
        ),
        "all_scores_finite": finite_rate == 1.0,
        "predicate_control_rank_difference_ge_080": predicate_rank_difference >= 0.80,
        "subject_control_rank_difference_ge_080": subject_rank_difference >= 0.80,
    }
    direct_passed = all(direct_gates.values())
    verdict = "GLIM3_349Q_TERNARY_CONDITIONAL_DIRECT_PASS"
    performance: dict[str, Any] | None = None
    performance_gates: dict[str, bool] | None = None

    if smoke:
        verdict = (
            "GLIM3_349Q_ACTUAL_TYPE_SMOKE_PASS"
            if direct_passed
            else "GLIM3_349Q_ACTUAL_TYPE_SMOKE_FAIL"
        )
    elif not direct_passed:
        verdict = "GLIM3_349Q_TERNARY_CONDITIONAL_NO_SCORE"
    else:
        so_graph = e348.build_positive_ppmi(train, "subject", "object")
        po_graph = e348.build_positive_ppmi(train, "predicate", "object")
        address_to_word = address_audit["address_to_word"]
        object_frequency = Counter(row["object"] for row in train)
        lexical_order = {obj: index for index, obj in enumerate(sorted(objects))}
        n_objects = len(objects)
        candidate_only = {
            "object_frequency": np.asarray(
                [object_frequency[obj] for obj in objects], dtype=np.float64
            ),
            "shorter_word": np.asarray(
                [-len(address_to_word[obj]) for obj in objects], dtype=np.float64
            ),
            "longer_word": np.asarray(
                [len(address_to_word[obj]) for obj in objects], dtype=np.float64
            ),
            "address_order": np.asarray(
                [n_objects - lexical_order[obj] for obj in objects], dtype=np.float64
            ),
            "reverse_address_order": np.asarray(
                [lexical_order[obj] for obj in objects], dtype=np.float64
            ),
        }
        arm_names = [
            "main",
            "predicate_deranged",
            "subject_deranged",
            "predicate_ppmi",
            "subject_ppmi",
            "predicate_cctc",
            "subject_cctc",
            "pairwise_rank_sum",
            *candidate_only,
        ]
        aucs: dict[str, list[float]] = {name: [] for name in arm_names}
        top100s: dict[str, list[float]] = {name: [] for name in arm_names}
        object_index = vocabulary["object_index"]

        for query_index, query in enumerate(queries):
            mask = candidate_mask(query, so_graph, po_graph, objects)
            target = object_index[query["object"]]
            predicate_ppmi = sparse_scores(po_graph, query["predicate"], objects)
            subject_ppmi = sparse_scores(so_graph, query["subject"], objects)
            predicate_cctc = cctc_scores(po_graph, query["predicate"], objects)
            subject_cctc = cctc_scores(so_graph, query["subject"], objects)
            pairwise_rank_sum = rankdata(predicate_cctc) + rankdata(subject_cctc)
            rows: dict[str, np.ndarray] = {
                "main": main_rows[query_index],
                "predicate_deranged": predicate_rows[query_index],
                "subject_deranged": subject_rows[query_index],
                "predicate_ppmi": predicate_ppmi,
                "subject_ppmi": subject_ppmi,
                "predicate_cctc": predicate_cctc,
                "subject_cctc": subject_cctc,
                "pairwise_rank_sum": pairwise_rank_sum,
                **candidate_only,
            }
            for name, scores in rows.items():
                auc, top100 = auc_top100(scores, target, mask)
                aucs[name].append(auc)
                top100s[name].append(top100)

        mean_auc = {name: float(np.mean(values)) for name, values in aucs.items()}
        mean_top100 = {
            name: float(np.mean(values)) for name, values in top100s.items()
        }
        strongest_candidate = max(candidate_only, key=lambda name: mean_auc[name])
        pairwise_names = (
            "predicate_ppmi",
            "subject_ppmi",
            "predicate_cctc",
            "subject_cctc",
            "pairwise_rank_sum",
        )
        strongest_pairwise = max(pairwise_names, key=lambda name: mean_auc[name])
        deranged_names = ("predicate_deranged", "subject_deranged")
        strongest_deranged = max(deranged_names, key=lambda name: mean_auc[name])
        deranged_differences = [
            main - control
            for main, control in zip(aucs["main"], aucs[strongest_deranged])
        ]
        bootstrap = paired_predicate_bootstrap(queries, deranged_differences)
        performance = {
            "queries": len(queries),
            "auc": mean_auc,
            "top100_expected_recall": mean_top100,
            "strongest_candidate_only": strongest_candidate,
            "strongest_pairwise": strongest_pairwise,
            "strongest_deranged": strongest_deranged,
            "main_minus_candidate_auc": mean_auc["main"] - mean_auc[strongest_candidate],
            "main_minus_pairwise_auc": mean_auc["main"] - mean_auc[strongest_pairwise],
            "main_minus_deranged_auc": mean_auc["main"] - mean_auc[strongest_deranged],
            "main_minus_candidate_top100": mean_top100["main"] - mean_top100[strongest_candidate],
            "main_minus_pairwise_top100": mean_top100["main"] - mean_top100[strongest_pairwise],
            "predicate_bootstrap_vs_strongest_deranged": bootstrap,
        }
        performance_gates = {
            "main_auc_ge_082": mean_auc["main"] >= 0.82,
            "main_minus_candidate_auc_ge_003": performance["main_minus_candidate_auc"] >= 0.03,
            "main_minus_pairwise_auc_ge_002": performance["main_minus_pairwise_auc"] >= 0.02,
            "main_minus_deranged_auc_ge_005": performance["main_minus_deranged_auc"] >= 0.05,
            "deranged_bootstrap_low_gt_zero": bootstrap["ci95_low"] > 0,
            "main_minus_candidate_top100_ge_002": performance["main_minus_candidate_top100"] >= 0.02,
            "main_minus_pairwise_top100_ge_002": performance["main_minus_pairwise_top100"] >= 0.02,
        }
        verdict = (
            "GLIM3_349Q_TERNARY_CONDITIONAL_FACTOR_CEILING_PASS"
            if all(performance_gates.values())
            else "GLIM3_349Q_TERNARY_CONDITIONAL_FACTOR_CEILING_FAIL"
        )

    address_audit = {key: value for key, value in address_audit.items() if key != "address_to_word"}
    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "smoke": smoke,
        "device": str(device),
        "source": {
            "ledger": str(LEDGER.resolve()),
            "ledger_sha256": sha256_file(LEDGER),
            "card": str(CARD.resolve()),
            "card_sha256": sha256_file(CARD),
            "code_sha256": sha256_file(Path(__file__).resolve()),
        },
        "configuration": {
            "rank": RANK,
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "model_seed": MODEL_SEED,
        },
        "partitions": {name: len(rows) for name, rows in parts.items()},
        "train_rows_used": len(train),
        "development_rows_used": len(development),
        "c_independent_role_labels_scored": 0,
        "split_overlap": split_overlap,
        "address_audit": address_audit,
        "vocabulary_sizes": {
            "subjects": len(subjects),
            "predicates": len(predicates),
            "objects": len(objects),
        },
        "query_audit": query_audit,
        "training": {
            "main": main_training,
            "predicate_deranged": predicate_training,
            "subject_deranged": subject_training,
        },
        "direct_metrics": {
            "finite_score_rate": finite_rate,
            "predicate_control_rank_difference": predicate_rank_difference,
            "subject_control_rank_difference": subject_rank_difference,
            "pair_leak_count": pair_leak_count,
        },
        "direct_gates": direct_gates,
        "performance": performance,
        "performance_gates": performance_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "부동소수 전역미분 정보상한이다. 통과해도 GLIM 정수·국소학습·출력 개선을 증명하지 않는다."
        ),
    }
    atomic_json(payload, SMOKE_RESULTS if smoke else RESULTS)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    payload = run(args.smoke)
    print(
        "[VERDICT]",
        json.dumps(
            {
                "verdict": payload["verdict"],
                "queries": payload["query_audit"].get("queries", 0),
                "main_loss_reduction": payload["training"]["main"]["relative_loss_reduction"],
                "performance": payload["performance"],
                "elapsed_seconds": payload["elapsed_seconds"],
            },
            ensure_ascii=False,
        ),
    )


if __name__ == "__main__":
    main()
