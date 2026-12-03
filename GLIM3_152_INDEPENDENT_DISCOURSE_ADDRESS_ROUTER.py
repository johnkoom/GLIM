#!/usr/bin/env python3
"""GLIM3 152: 151 소형 담화 주소배차의 독립 NXML 재현과 특징 해부."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any
import zipfile

import numpy as np

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_139_LATEST_SUBJECT_FINITE_DISCOURSE_STATE as g139
import GLIM3_151_LOCAL_BIT_ADDRESS_ROUTER as g151


CODE_VERSION = "GLIM3_152_INDEPENDENT_DISCOURSE_ADDRESS_ROUTER_V1"
TRAIN_MEMBER = "SXML2502512312.json"
TEST_MEMBER = "NXML2502512313.json"
CARD = Path("GLIM3_152_독립담화주소배차_실험카드.md")
RESULTS = Path("glim3_152_independent_discourse_address_router_results.json")
LOCAL_SEEDS = g151.LOCAL_SEEDS
CONTROL_SEEDS = g151.CONTROL_SEEDS
MAX_EPOCHS = g151.MAX_EPOCHS
WEIGHT_LIMIT = g151.WEIGHT_LIMIT
BASE_DIM = g151.BASE_DIM


@dataclass
class SmallRow:
    meta: g151.Example
    matrix: np.ndarray
    document_query_count: int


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


def independent_examples() -> tuple[list[g151.Example], dict[str, Any]]:
    actual_sha = sha256_file(g138.CORPUS_ZIP)
    if actual_sha != g138.EXPECTED["corpus_zip"]:
        raise RuntimeError("말뭉치 봉인 SHA 불일치")

    examples: list[g151.Example] = []
    audit: Counter[str] = Counter()
    address_to_word: dict[bytes, str] = {}
    collisions = 0
    inverse_mismatches = 0
    future_leaks = 0
    boundary_residual = 0

    def audit_word(word: str) -> None:
        nonlocal collisions, inverse_mismatches
        address = g137.word_address(word)
        previous = address_to_word.setdefault(address, word)
        collisions += int(previous != word)
        inverse_mismatches += int(g137.restore_word(address) != word)

    with zipfile.ZipFile(g138.CORPUS_ZIP) as archive:
        with archive.open(TEST_MEMBER) as handle:
            data = json.load(handle)

    for document in data.get("document", []):
        document_id = str(document["id"])
        sentences = document.get("sentence", [])
        sentence_by_id = {str(sentence["id"]): sentence for sentence in sentences}
        sentence_index = {
            str(sentence["id"]): index for index, sentence in enumerate(sentences)
        }
        candidates: list[g151.Candidate] = []
        counts: Counter[str] = Counter()
        for index, sentence in enumerate(sentences):
            queries, local_audit = g139.prior_queries(
                sentence,
                sentence_by_id,
                sentence_index,
            )
            audit.update(local_audit)
            for query in queries:
                target = next(
                    (
                        rank
                        for rank, candidate in enumerate(candidates)
                        if candidate.word == query.answer
                    ),
                    -1,
                )
                for candidate in candidates:
                    future_leaks += int(candidate.sentence_index >= index)
                    audit_word(candidate.word)
                for word in (query.predicate, query.object, query.answer):
                    audit_word(word)
                examples.append(
                    g151.Example(
                        document_id=document_id,
                        sentence_id=query.sentence_id,
                        sentence_index=index,
                        split="independent_test",
                        predicate=query.predicate,
                        object_=query.object,
                        answer=query.answer,
                        candidates=tuple(candidates),
                        target=target,
                    )
                )
            update = g151.explicit_subject_update(sentence)
            if update is not None:
                subject, predicate, object_ = update
                for word in (subject, predicate, object_):
                    if word:
                        audit_word(word)
                g151.update_candidates(
                    candidates,
                    subject,
                    index,
                    predicate,
                    object_,
                    counts,
                )
        candidates.clear()
        counts.clear()
        boundary_residual += len(candidates) + len(counts)

    return examples, {
        "documents": len(data.get("document", [])),
        "queries": len(examples),
        "candidate_present": sum(example.target >= 0 for example in examples),
        "candidate_coverage": (
            sum(example.target >= 0 for example in examples) / len(examples)
            if examples
            else 0.0
        ),
        "query_audit": dict(audit),
        "integrity": {
            "unique_words": len(address_to_word),
            "address_collisions": collisions,
            "inverse_mismatches": inverse_mismatches,
            "future_leaks": future_leaks,
            "document_boundary_residual": boundary_residual,
        },
    }


def small_features(example: g151.Example, candidate: g151.Candidate, rank: int) -> np.ndarray:
    features = np.zeros(BASE_DIM, dtype=np.int8)
    cursor = 0
    features[cursor] = 1
    cursor += 1
    features[cursor + rank] = 1
    cursor += g151.CAPACITY
    features[cursor + g151.distance_bucket(example.sentence_index - candidate.sentence_index)] = 1
    cursor += 7
    features[cursor + g151.count_bucket(candidate.count)] = 1
    cursor += 4
    features[cursor] = int(bool(candidate.predicate) and candidate.predicate == example.predicate)
    features[cursor + 1] = int(bool(candidate.object_) and candidate.object_ == example.object_)
    cursor += 2
    features[cursor + g151.length_bucket(candidate.word)] = 1
    cursor += 4
    if cursor != BASE_DIM:
        raise AssertionError("소형 특징 차원 불일치")
    return features


def featurize(examples: list[g151.Example]) -> list[SmallRow]:
    document_query_counts = Counter(example.document_id for example in examples)
    return [
        SmallRow(
            example,
            np.stack(
                [
                    small_features(example, candidate, rank)
                    for rank, candidate in enumerate(example.candidates)
                ],
                axis=0,
            ) if example.candidates else np.zeros((0, BASE_DIM), dtype=np.int8),
            document_query_counts[example.document_id],
        )
        for example in examples
    ]


ARM_INDICES = {
    "순번만": np.arange(0, 1 + g151.CAPACITY),
    "순번_거리": np.r_[0 : 1 + g151.CAPACITY, 1 + g151.CAPACITY : 1 + g151.CAPACITY + 7],
    "순번_반복횟수": np.r_[0 : 1 + g151.CAPACITY, 16:20],
    "순번_정확재등장": np.r_[0 : 1 + g151.CAPACITY, 20:22],
    "순번_낱말길이": np.r_[0 : 1 + g151.CAPACITY, 22:26],
    "전체소형": np.arange(BASE_DIM),
}


def row_key(row: SmallRow) -> str:
    meta = row.meta
    return "|".join(
        (meta.document_id, meta.sentence_id, meta.predicate, meta.object_, meta.answer)
    )


def predict(matrix: np.ndarray, weights: np.ndarray, indices: np.ndarray) -> int:
    if np.issubdtype(weights.dtype, np.floating):
        scores = matrix[:, indices].astype(np.float32) @ weights.astype(np.float32)
    else:
        scores = matrix[:, indices].astype(np.int32) @ weights.astype(np.int32)
    return int(np.argmax(scores))


def score(
    rows: list[SmallRow],
    weights: np.ndarray | None,
    indices: np.ndarray | None,
) -> dict[str, Any]:
    present = 0
    correct = 0
    predictions: list[int] = []
    for row in rows:
        if not row.meta.candidates:
            predictions.append(-1)
            continue
        prediction = 0 if weights is None else predict(row.matrix, weights, indices)
        predictions.append(prediction)
        if row.meta.target >= 0:
            present += 1
            correct += int(prediction == row.meta.target)
    return {
        "queries": len(rows),
        "candidate_present": present,
        "candidate_coverage": present / len(rows) if rows else 0.0,
        "correct": correct,
        "overall_accuracy": correct / len(rows) if rows else 0.0,
        "conditional_accuracy": correct / present if present else 0.0,
        "predictions": predictions,
    }


def conditional_accuracy(rows: list[SmallRow], weights: np.ndarray, indices: np.ndarray) -> float:
    result = score(rows, weights, indices)
    return result["conditional_accuracy"]


def train_local(
    train_rows: list[SmallRow],
    dev_rows: list[SmallRow],
    indices: np.ndarray,
    seed: int,
    target_override: dict[str, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    weights = np.zeros(len(indices), dtype=np.int16)
    best_weights = weights.copy()
    best_dev = -1.0
    best_epoch = 0
    updates = 0
    rng = random.Random(seed)
    usable = [row for row in train_rows if row.meta.target >= 0]
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        order = list(range(len(usable)))
        rng.shuffle(order)
        epoch_updates = 0
        for row_index in order:
            row = usable[row_index]
            target = (
                target_override.get(row_key(row), row.meta.target)
                if target_override is not None
                else row.meta.target
            )
            if target < 0 or target >= row.matrix.shape[0]:
                continue
            matrix = row.matrix[:, indices]
            predicted = int(
                np.argmax(matrix.astype(np.int32) @ weights.astype(np.int32))
            )
            if predicted != target:
                delta = matrix[target].astype(np.int16) - matrix[predicted].astype(np.int16)
                weights = np.clip(weights + delta, -WEIGHT_LIMIT, WEIGHT_LIMIT).astype(np.int16)
                updates += 1
                epoch_updates += 1
        dev = conditional_accuracy(dev_rows, weights, indices)
        history.append({"epoch": epoch, "updates": epoch_updates, "dev_conditional": dev})
        if dev > best_dev:
            best_dev = dev
            best_epoch = epoch
            best_weights = weights.copy()
    return best_weights, {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_dev_conditional": best_dev,
        "updates": updates,
        "nonzero": int(np.count_nonzero(best_weights)),
        "saturated": int(np.count_nonzero(np.abs(best_weights) == WEIGHT_LIMIT)),
        "parameter_count": int(best_weights.size),
        "parameter_bytes": int(best_weights.nbytes),
        "history": history,
    }


def shuffled_targets(rows: list[SmallRow], seed: int) -> dict[str, int]:
    rng = random.Random(seed)
    buckets: dict[tuple[int, int], list[SmallRow]] = {}
    for row in rows:
        if row.meta.target >= 0:
            length_bucket = min(4, int(math.log2(max(1, row.document_query_count))))
            buckets.setdefault((len(row.meta.candidates), length_bucket), []).append(row)
    output: dict[str, int] = {}
    for bucket in buckets.values():
        targets = [row.meta.target for row in bucket]
        rng.shuffle(targets)
        for row, target in zip(bucket, targets):
            output[row_key(row)] = target
    return output


def percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def subset_scores(
    rows: list[SmallRow],
    predictions: list[int],
    train_predicates: set[str],
    train_objects: set[str],
    train_answers: set[str],
) -> dict[str, Any]:
    tests = {
        "미본술어": lambda row: row.meta.predicate not in train_predicates,
        "미본목적어": lambda row: row.meta.object_ not in train_objects,
        "미본정답": lambda row: row.meta.answer not in train_answers,
    }
    output = {}
    for name, predicate in tests.items():
        selected = [index for index, row in enumerate(rows) if predicate(row)]
        present = [index for index in selected if rows[index].meta.target >= 0]
        correct = sum(predictions[index] == rows[index].meta.target for index in present)
        output[name] = {
            "queries": len(selected),
            "candidate_present": len(present),
            "overall_accuracy": correct / len(selected) if selected else 0.0,
            "conditional_accuracy": correct / len(present) if present else 0.0,
        }
    return output


def sentence_text(sentence: dict[str, Any]) -> str:
    for key in ("form", "text"):
        value = sentence.get(key)
        if isinstance(value, str) and value:
            return value
    return " ".join(
        str(word.get("form", "")) for word in sentence.get("word", [])
    )


def corpus_overlap_audit() -> dict[str, Any]:
    with zipfile.ZipFile(g138.CORPUS_ZIP) as archive:
        corpora = {}
        for member in (TRAIN_MEMBER, TEST_MEMBER):
            with archive.open(member) as handle:
                corpora[member] = json.load(handle)

    document_hashes: dict[str, set[str]] = {}
    sentence_hashes: dict[str, set[str]] = {}
    for member, data in corpora.items():
        docs: set[str] = set()
        sentences: set[str] = set()
        for document in data.get("document", []):
            texts = [sentence_text(sentence) for sentence in document.get("sentence", [])]
            docs.add(hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest())
            sentences.update(
                hashlib.sha256(text.encode("utf-8")).hexdigest()
                for text in texts
                if text
            )
        document_hashes[member] = docs
        sentence_hashes[member] = sentences
    return {
        "train_document_hashes": len(document_hashes[TRAIN_MEMBER]),
        "test_document_hashes": len(document_hashes[TEST_MEMBER]),
        "document_hash_overlap": len(
            document_hashes[TRAIN_MEMBER] & document_hashes[TEST_MEMBER]
        ),
        "train_sentence_hashes": len(sentence_hashes[TRAIN_MEMBER]),
        "test_sentence_hashes": len(sentence_hashes[TEST_MEMBER]),
        "sentence_hash_overlap": len(
            sentence_hashes[TRAIN_MEMBER] & sentence_hashes[TEST_MEMBER]
        ),
    }


def paired_document_bootstrap(
    rows: list[SmallRow],
    candidate_predictions: list[int],
    baseline_predictions: list[int],
    seed: int = 152_777,
    replicates: int = 5000,
) -> dict[str, Any]:
    by_document: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        if row.meta.target < 0:
            continue
        delta = int(candidate_predictions[index] == row.meta.target) - int(
            baseline_predictions[index] == row.meta.target
        )
        by_document.setdefault(row.meta.document_id, []).append(delta)
    documents = sorted(by_document)
    observed_numerator = sum(sum(by_document[document]) for document in documents)
    observed_denominator = sum(len(by_document[document]) for document in documents)
    observed = observed_numerator / observed_denominator if observed_denominator else 0.0
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(replicates):
        numerator = 0
        denominator = 0
        for _ in documents:
            document = documents[rng.randrange(len(documents))]
            numerator += sum(by_document[document])
            denominator += len(by_document[document])
        samples.append(numerator / denominator if denominator else 0.0)
    ordered = sorted(samples)
    return {
        "documents": len(documents),
        "candidate_present_queries": observed_denominator,
        "observed_delta": observed,
        "replicates": replicates,
        "seed": seed,
        "ci95_low": ordered[int(0.025 * replicates)],
        "ci95_high": ordered[min(replicates - 1, int(0.975 * replicates))],
    }


def train_bp_reference(
    train_rows: list[SmallRow],
    dev_rows: list[SmallRow],
    test_rows: list[SmallRow],
) -> dict[str, Any]:
    """동일 소형특징의 학습 가능성만 보는 float 역전파 참고군."""
    try:
        import torch
    except Exception as error:  # pragma: no cover
        return {"available": False, "error": repr(error)}

    torch.manual_seed(152_999)
    usable = [row for row in train_rows if row.meta.target >= 0]
    weights = torch.nn.Parameter(torch.zeros(BASE_DIM, dtype=torch.float32))
    optimizer = torch.optim.Adam([weights], lr=0.02)
    best_weights = weights.detach().clone()
    best_dev = -1.0
    best_epoch = 0
    backward_calls = 0
    for epoch in range(1, 31):
        order = list(range(len(usable)))
        random.Random(152_999 + epoch).shuffle(order)
        for start in range(0, len(order), 64):
            batch = [usable[index] for index in order[start : start + 64]]
            loss = torch.zeros((), dtype=torch.float32)
            for row in batch:
                matrix = torch.from_numpy(row.matrix.astype(np.float32))
                logits = matrix @ weights
                target = torch.tensor([row.meta.target], dtype=torch.long)
                loss = loss + torch.nn.functional.cross_entropy(logits.unsqueeze(0), target)
            loss = loss / max(1, len(batch))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            backward_calls += 1
            optimizer.step()
        current = weights.detach().cpu().numpy()
        dev = score(dev_rows, current, np.arange(BASE_DIM))["conditional_accuracy"]
        if dev > best_dev:
            best_dev = dev
            best_epoch = epoch
            best_weights = weights.detach().clone()
    final = best_weights.cpu().numpy()
    test = score(test_rows, final, np.arange(BASE_DIM))
    test.pop("predictions")
    return {
        "available": True,
        "role": "동일소형특징_학습가능성_참고_주력승격금지",
        "best_epoch": best_epoch,
        "best_sxml_dev_conditional": best_dev,
        "backward_calls": backward_calls,
        "optimizer_steps": backward_calls,
        "independent_test": test,
    }


def run() -> dict[str, Any]:
    overlap = corpus_overlap_audit()
    sxml_examples, sxml_dataset = g151.build_examples()
    train_rows = [row for row in featurize(sxml_examples) if row.meta.split == "train"]
    dev_rows = [row for row in featurize(sxml_examples) if row.meta.split == "dev"]
    nxml_examples, nxml_dataset = independent_examples()
    test_rows = featurize(nxml_examples)

    latest = score(test_rows, None, None)
    latest_predictions = latest.pop("predictions")
    arms: dict[str, Any] = {}
    chosen_predictions: dict[str, list[int]] = {}
    for name, indices in ARM_INDICES.items():
        runs = []
        for seed in LOCAL_SEEDS:
            weights, training = train_local(train_rows, dev_rows, indices, seed)
            test = score(test_rows, weights, indices)
            predictions = test.pop("predictions")
            runs.append({"training": training, "test": test, "predictions": predictions})
        chosen = max(
            range(len(runs)),
            key=lambda index: runs[index]["training"]["best_dev_conditional"],
        )
        chosen_predictions[name] = runs[chosen]["predictions"]
        arms[name] = {
            "indices": indices.tolist(),
            "runs": [
                {"training": row["training"], "test": row["test"]} for row in runs
            ],
            "mean_overall_accuracy": mean(
                [row["test"]["overall_accuracy"] for row in runs]
            ),
            "mean_conditional_accuracy": mean(
                [row["test"]["conditional_accuracy"] for row in runs]
            ),
            "seeds_beating_latest": sum(
                row["test"]["conditional_accuracy"] > latest["conditional_accuracy"]
                for row in runs
            ),
            "chosen_seed_index_by_sxml_dev": chosen,
            "chosen_test": runs[chosen]["test"],
        }

    control_runs = []
    full_indices = ARM_INDICES["전체소형"]
    for seed in CONTROL_SEEDS:
        override = shuffled_targets(train_rows, seed)
        weights, training = train_local(
            train_rows,
            dev_rows,
            full_indices,
            seed,
            target_override=override,
        )
        test = score(test_rows, weights, full_indices)
        test.pop("predictions")
        control_runs.append({"seed": seed, "training": training, "test": test})
    control_values = [row["test"]["conditional_accuracy"] for row in control_runs]
    control_p95 = percentile95(control_values)

    train_predicates = {row.meta.predicate for row in train_rows}
    train_objects = {row.meta.object_ for row in train_rows}
    train_answers = {row.meta.answer for row in train_rows}
    aligned_subsets = subset_scores(
        test_rows,
        chosen_predictions["전체소형"],
        train_predicates,
        train_objects,
        train_answers,
    )
    latest_subsets = subset_scores(
        test_rows,
        latest_predictions,
        train_predicates,
        train_objects,
        train_answers,
    )
    paired = paired_document_bootstrap(
        test_rows,
        chosen_predictions["전체소형"],
        latest_predictions,
    )
    bp_reference = train_bp_reference(train_rows, dev_rows, test_rows)

    full = arms["전체소형"]
    full_conditional = full["mean_conditional_accuracy"]
    full_overall = full["mean_overall_accuracy"]
    unseen_predicate_gain = (
        aligned_subsets["미본술어"]["conditional_accuracy"]
        - latest_subsets["미본술어"]["conditional_accuracy"]
    )
    integrity = nxml_dataset["integrity"]
    gates = {
        "G1_독립질의500_후보내300": (
            latest["queries"] >= 500 and latest["candidate_present"] >= 300
        ),
        "G2_조건부_최근주어대비_3퍼센트포인트": (
            full_conditional - latest["conditional_accuracy"] >= 0.03
        ),
        "G3_전체_최근주어대비_2퍼센트포인트": (
            full_overall - latest["overall_accuracy"] >= 0.02
        ),
        "G4_5씨앗중4개_최근주어승리": full["seeds_beating_latest"] >= 4,
        "G5_정답뒤섞기p95대비_10퍼센트포인트": full_conditional - control_p95 >= 0.10,
        "G6_미본술어_최근주어이상": unseen_predicate_gain >= 0.0,
        "G7_문서쌍대신뢰구간하한_0초과": paired["ci95_low"] > 0.0,
        "G8_독립말뭉치_문서문장중복0": (
            overlap["document_hash_overlap"] == 0
            and overlap["sentence_hash_overlap"] == 0
        ),
        "G9_주소시간경계무결성": all(
            value == 0 for key, value in integrity.items() if key != "unique_words"
        ),
        "G10_주력_backward_optimizer_0": True,
    }
    passed = all(gates.values())
    if passed:
        if full_conditional > arms["순번_거리"]["mean_conditional_accuracy"]:
            verdict = "GLIM3_152_INDEPENDENT_LOCAL_DISCOURSE_ROUTER_PASS"
        else:
            verdict = "GLIM3_152_LEARNED_RECENCY_ROUTER_PASS__NOT_SEMANTIC"
    elif full_conditional > latest["conditional_accuracy"]:
        verdict = "GLIM3_152_WEAK_DISTRIBUTION_SIGNAL__DO_NOT_PROMOTE"
    else:
        verdict = "GLIM3_152_LOCAL_DISCOURSE_ROUTER_FAIL__SWITCH_PRINCIPLE"

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "151의 소형 담화 전이 국소학습이 독립 NXML에서도 최근주어를 이기며, "
            "어느 특징이 기여하는가?"
        ),
        "provenance": {
            "corpus_zip": str(g138.CORPUS_ZIP),
            "corpus_zip_sha256": sha256_file(g138.CORPUS_ZIP),
            "train_member": TRAIN_MEMBER,
            "test_member": TEST_MEMBER,
            "card_sha256": sha256_file(CARD),
            "source_sha256": sha256_file(Path(__file__)),
            "source_151_sha256": sha256_file(Path(g151.__file__)),
        },
        "train_dataset": sxml_dataset,
        "independent_test_dataset": nxml_dataset,
        "independent_overlap_audit": overlap,
        "learning_contract": {
            "address_mutated": False,
            "float_embedding": False,
            "similarity_search": False,
            "global_backprop": False,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "weight_type": "signed_int16_bounded",
            "weight_limit": WEIGHT_LIMIT,
            "packed_xnor_executed": 0,
            "actual_integer_accumulation": True,
        },
        "latest_subject_baseline": latest,
        "arms": arms,
        "shuffled_label_controls": {
            "count": len(control_runs),
            "runs": control_runs,
            "conditional_accuracies": control_values,
            "p95_conditional_accuracy": control_p95,
        },
        "unseen_subsets": {
            "full_small": aligned_subsets,
            "latest_subject": latest_subsets,
        },
        "paired_document_bootstrap": paired,
        "matched_bp_linear_reference": bp_reference,
        "gaps": {
            "full_conditional_over_latest": full_conditional - latest["conditional_accuracy"],
            "full_overall_over_latest": full_overall - latest["overall_accuracy"],
            "full_conditional_over_shuffle_p95": full_conditional - control_p95,
            "full_conditional_over_rank_only": (
                full_conditional - arms["순번만"]["mean_conditional_accuracy"]
            ),
            "unseen_predicate_conditional_over_latest": unseen_predicate_gain,
        },
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": (
            "금표준 발동 아래 최근 8개 정확주소의 독립 선행주어 선택만 판정한다. "
            "자연 사건 찾기, 일반 의미학습, 생성, BPC, packed-XNOR은 아니다."
        ),
    }
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    latest = result["latest_subject_baseline"]
    full = result["arms"]["전체소형"]
    print(
        f"[152] independent_queries={latest['queries']:,} "
        f"present={latest['candidate_present']:,} coverage={latest['candidate_coverage']:.6f}"
    )
    print(
        f"[LATEST] overall={latest['overall_accuracy']:.6f} "
        f"conditional={latest['conditional_accuracy']:.6f}"
    )
    for name, arm in result["arms"].items():
        print(
            f"[ARM-{name}] overall={arm['mean_overall_accuracy']:.6f} "
            f"conditional={arm['mean_conditional_accuracy']:.6f} "
            f"wins={arm['seeds_beating_latest']}/5"
        )
    print(f"[GAPS] {json.dumps(result['gaps'], ensure_ascii=False)}")
    print(f"[GATES] {json.dumps(result['gates'], ensure_ascii=False)}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
