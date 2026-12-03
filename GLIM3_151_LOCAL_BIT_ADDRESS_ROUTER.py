#!/usr/bin/env python3
"""GLIM3 151: 국소 무역전파 글림비트 주소 배차원.

금표준 SRL/ZA가 사건 경계와 주어생략 발동을 제공하는 조건에서 최근 고유
주어주소 8칸 중 정답 칸을 고른다. 주소 내용은 가역 58비트 글몸 그대로이며,
학습되는 것은 공유 부호 정수 계수 하나뿐이다.

주력 팔은 autograd/backward/optimizer를 사용하지 않는다. 오답이 생긴 순간에만
정답 칸 특징을 더하고 오답 칸 특징을 빼는 포화 정수 갱신을 한다. 별도 float
선형 팔은 자료에 학습 가능 신호가 있는지 보는 역전파 상한일 뿐 주력 후보가 아니다.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable
import zipfile

import numpy as np

import glim_encoder as glim
import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_139_LATEST_SUBJECT_FINITE_DISCOURSE_STATE as g139


CODE_VERSION = "GLIM3_151_LOCAL_BIT_ADDRESS_ROUTER_V1"
MEMBER = "SXML2502512312.json"
CARD = Path("GLIM3_151_외부원리_글림비트번역_및_실험카드.md")
RESULTS = Path("glim3_151_local_bit_address_router_results.json")
CAPACITY = 8
MAX_SYLLABLES = 4
LOCAL_SEEDS = (15101, 15102, 15103, 15104, 15105)
CONTROL_SEEDS = tuple(151_100 + index for index in range(16))
MAX_EPOCHS = 12
WEIGHT_LIMIT = 7


@dataclass
class Candidate:
    word: str
    sentence_index: int
    predicate: str
    object_: str
    count: int


@dataclass
class Example:
    document_id: str
    sentence_id: str
    sentence_index: int
    split: str
    predicate: str
    object_: str
    answer: str
    candidates: tuple[Candidate, ...]
    target: int


@dataclass
class FeatureExample:
    meta: Example
    aligned: np.ndarray
    deranged: np.ndarray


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


def split_for_document(document_id: str) -> str:
    bucket = int.from_bytes(
        hashlib.sha256(("GLIM3_151|" + document_id).encode("utf-8")).digest()[:8],
        "little",
    ) % 10
    if bucket < 6:
        return "train"
    if bucket < 8:
        return "dev"
    return "test"


def explicit_subject_update(sentence: dict[str, Any]) -> tuple[str, str, str] | None:
    """139의 마지막 명시 AGT 쓰기를 문맥 술어·목적어와 함께 복원한다."""
    updates: list[tuple[str, str, str]] = []
    for srl in sentence.get("SRL", []):
        subjects = g138.role_heads(sentence, srl, "AGT")
        if not subjects:
            continue
        predicate = g138.predicate_surface(srl) or ""
        objects = g138.role_heads(sentence, srl, "THM")
        updates.append((subjects[-1], predicate, objects[-1] if objects else ""))
    return updates[-1] if updates else None


def update_candidates(
    candidates: list[Candidate],
    word: str,
    sentence_index: int,
    predicate: str,
    object_: str,
    counts: Counter[str],
) -> None:
    counts[word] += 1
    candidates[:] = [candidate for candidate in candidates if candidate.word != word]
    candidates.insert(
        0,
        Candidate(word, sentence_index, predicate, object_, counts[word]),
    )
    del candidates[CAPACITY:]


def build_examples() -> tuple[list[Example], dict[str, Any]]:
    actual_sha = sha256_file(g138.CORPUS_ZIP)
    if actual_sha != g138.EXPECTED["corpus_zip"]:
        raise RuntimeError("말뭉치 봉인 SHA 불일치")

    examples: list[Example] = []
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
        with archive.open(MEMBER) as handle:
            data = json.load(handle)

    split_documents: Counter[str] = Counter()
    for document in data.get("document", []):
        document_id = str(document["id"])
        split = split_for_document(document_id)
        split_documents[split] += 1
        sentences = document.get("sentence", [])
        sentence_by_id = {str(sentence["id"]): sentence for sentence in sentences}
        sentence_index = {
            str(sentence["id"]): index for index, sentence in enumerate(sentences)
        }
        candidates: list[Candidate] = []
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
                    Example(
                        document_id=document_id,
                        sentence_id=query.sentence_id,
                        sentence_index=index,
                        split=split,
                        predicate=query.predicate,
                        object_=query.object,
                        answer=query.answer,
                        candidates=tuple(candidates),
                        target=target,
                    )
                )

            update = explicit_subject_update(sentence)
            if update is not None:
                subject, predicate, object_ = update
                audit_word(subject)
                if predicate:
                    audit_word(predicate)
                if object_:
                    audit_word(object_)
                update_candidates(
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

    split_queries = Counter(example.split for example in examples)
    split_present = Counter(
        example.split for example in examples if example.target >= 0
    )
    return examples, {
        "documents": len(data.get("document", [])),
        "split_documents": dict(split_documents),
        "queries": len(examples),
        "split_queries": dict(split_queries),
        "candidate_present": sum(example.target >= 0 for example in examples),
        "split_candidate_present": dict(split_present),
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


def word_frames(word: str) -> np.ndarray:
    """낱말 끝에서 최대 4음절의 실제 58비트 글몸을 {-1,+1}로 낸다."""
    output = np.zeros((MAX_SYLLABLES, glim.TOTAL_BITS), dtype=np.int8)
    for reverse_position, syllable in enumerate(reversed(word[-MAX_SYLLABLES:])):
        bits = glim.encode_syllable(syllable)
        output[reverse_position] = np.fromiter(
            (1 if bit == "1" else -1 for bit in bits),
            dtype=np.int8,
            count=glim.TOTAL_BITS,
        )
    return output


def deranged_permutation() -> np.ndarray:
    order = np.arange(glim.TOTAL_BITS)
    random.Random(151_580).shuffle(order)
    if np.any(order == np.arange(glim.TOTAL_BITS)):
        order = np.roll(order, 1)
    return order


BIT_PERMUTATION = deranged_permutation()


def distance_bucket(distance: int) -> int:
    if distance <= 4:
        return distance - 1
    if distance <= 8:
        return 4
    if distance <= 16:
        return 5
    return 6


def count_bucket(count: int) -> int:
    return min(count, 4) - 1


def length_bucket(word: str) -> int:
    return min(len(word), 4) - 1


BASE_DIM = 1 + CAPACITY + 7 + 4 + 2 + 4
PAIR_NAMES = (
    "현재술어_후보술어",
    "현재목적어_후보목적어",
    "현재술어_후보주어",
    "현재목적어_후보주어",
)
PAIR_DIM = len(PAIR_NAMES) * MAX_SYLLABLES * glim.TOTAL_BITS
FEATURE_DIM = BASE_DIM + PAIR_DIM


def pair_bits(left: str, right: str, deranged: bool) -> np.ndarray:
    a = word_frames(left) if left else np.zeros((MAX_SYLLABLES, glim.TOTAL_BITS), np.int8)
    b = word_frames(right) if right else np.zeros((MAX_SYLLABLES, glim.TOTAL_BITS), np.int8)
    if deranged:
        b = b[:, BIT_PERMUTATION]
    return (a * b).reshape(-1)


def candidate_features(
    example: Example,
    candidate: Candidate,
    rank: int,
    deranged: bool,
) -> np.ndarray:
    features = np.zeros(FEATURE_DIM, dtype=np.int8)
    cursor = 0
    features[cursor] = 1
    cursor += 1
    features[cursor + rank] = 1
    cursor += CAPACITY
    features[cursor + distance_bucket(example.sentence_index - candidate.sentence_index)] = 1
    cursor += 7
    features[cursor + count_bucket(candidate.count)] = 1
    cursor += 4
    features[cursor] = int(bool(candidate.predicate) and candidate.predicate == example.predicate)
    features[cursor + 1] = int(bool(candidate.object_) and candidate.object_ == example.object_)
    cursor += 2
    features[cursor + length_bucket(candidate.word)] = 1
    cursor += 4

    pairs = (
        (example.predicate, candidate.predicate),
        (example.object_, candidate.object_),
        (example.predicate, candidate.word),
        (example.object_, candidate.word),
    )
    for left, right in pairs:
        relation = pair_bits(left, right, deranged)
        features[cursor : cursor + relation.size] = relation
        cursor += relation.size
    if cursor != FEATURE_DIM:
        raise AssertionError("특징 차원 불일치")
    return features


def featurize(examples: Iterable[Example]) -> list[FeatureExample]:
    rows: list[FeatureExample] = []
    for example in examples:
        aligned = np.stack(
            [
                candidate_features(example, candidate, rank, False)
                for rank, candidate in enumerate(example.candidates)
            ],
            axis=0,
        ) if example.candidates else np.zeros((0, FEATURE_DIM), dtype=np.int8)
        deranged = np.stack(
            [
                candidate_features(example, candidate, rank, True)
                for rank, candidate in enumerate(example.candidates)
            ],
            axis=0,
        ) if example.candidates else np.zeros((0, FEATURE_DIM), dtype=np.int8)
        rows.append(FeatureExample(example, aligned, deranged))
    return rows


def select_rows(
    rows: list[FeatureExample], split: str, present_only: bool = False
) -> list[FeatureExample]:
    return [
        row
        for row in rows
        if row.meta.split == split
        and len(row.meta.candidates) > 0
        and (not present_only or row.meta.target >= 0)
    ]


def predict(matrix: np.ndarray, weights: np.ndarray) -> int:
    return int(np.argmax(matrix.astype(np.int32) @ weights.astype(np.int32)))


def conditional_accuracy(
    rows: list[FeatureExample], weights: np.ndarray, arm: str
) -> float:
    present = [row for row in rows if row.meta.target >= 0]
    if not present:
        return 0.0
    correct = 0
    for row in present:
        matrix = row.aligned if arm == "aligned" else row.deranged
        if arm == "rank":
            matrix = matrix[:, :BASE_DIM]
        correct += int(predict(matrix, weights) == row.meta.target)
    return correct / len(present)


def train_local(
    train_rows: list[FeatureExample],
    dev_rows: list[FeatureExample],
    arm: str,
    seed: int,
    targets_override: dict[tuple[str, str], int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    dimension = BASE_DIM if arm == "rank" else FEATURE_DIM
    weights = np.zeros(dimension, dtype=np.int16)
    best_weights = weights.copy()
    best_dev = -1.0
    best_epoch = 0
    updates = 0
    rng = random.Random(seed)
    usable = [row for row in train_rows if row.meta.target >= 0]
    history: list[dict[str, Any]] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        order = list(range(len(usable)))
        rng.shuffle(order)
        epoch_updates = 0
        for index in order:
            row = usable[index]
            matrix = row.aligned if arm in {"aligned", "rank"} else row.deranged
            if arm == "rank":
                matrix = matrix[:, :BASE_DIM]
            key = (row.meta.document_id, row.meta.sentence_id)
            target = (
                targets_override[key]
                if targets_override is not None and key in targets_override
                else row.meta.target
            )
            if target < 0 or target >= matrix.shape[0]:
                continue
            scores = matrix.astype(np.int32) @ weights.astype(np.int32)
            predicted = int(np.argmax(scores))
            if predicted != target:
                delta = matrix[target].astype(np.int16) - matrix[predicted].astype(np.int16)
                weights = np.clip(weights + delta, -WEIGHT_LIMIT, WEIGHT_LIMIT).astype(np.int16)
                updates += 1
                epoch_updates += 1
        dev = conditional_accuracy(dev_rows, weights, arm)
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
        "nonzero_weights": int(np.count_nonzero(best_weights)),
        "saturated_weights": int(np.count_nonzero(np.abs(best_weights) == WEIGHT_LIMIT)),
        "parameter_count": int(best_weights.size),
        "parameter_bytes": int(best_weights.nbytes),
        "history": history,
    }


def score_rows(
    rows: list[FeatureExample], weights: np.ndarray | None, arm: str
) -> dict[str, Any]:
    total = len(rows)
    present = 0
    correct = 0
    correct_present = 0
    predictions: list[int] = []
    for row in rows:
        if not row.meta.candidates:
            predictions.append(-1)
            continue
        if arm == "latest":
            prediction = 0
        else:
            assert weights is not None
            matrix = row.aligned if arm in {"aligned", "rank"} else row.deranged
            if arm == "rank":
                matrix = matrix[:, :BASE_DIM]
            prediction = predict(matrix, weights)
        predictions.append(prediction)
        if row.meta.target >= 0:
            present += 1
            if prediction == row.meta.target:
                correct += 1
                correct_present += 1
    return {
        "queries": total,
        "candidate_present": present,
        "candidate_coverage": present / total if total else 0.0,
        "correct": correct,
        "overall_accuracy": correct / total if total else 0.0,
        "conditional_accuracy": correct_present / present if present else 0.0,
        "predictions": predictions,
    }


def shuffled_targets(rows: list[FeatureExample], seed: int) -> dict[tuple[str, str], int]:
    """후보 수별 정답 순번 분포를 보존해 학습 정답만 뒤섞는다."""
    rng = random.Random(seed)
    buckets: dict[int, list[FeatureExample]] = {}
    for row in rows:
        if row.meta.target >= 0:
            buckets.setdefault(len(row.meta.candidates), []).append(row)
    output: dict[tuple[str, str], int] = {}
    for bucket in buckets.values():
        targets = [row.meta.target for row in bucket]
        rng.shuffle(targets)
        if len(targets) > 1 and all(
            target == row.meta.target for row, target in zip(bucket, targets)
        ):
            targets = targets[1:] + targets[:1]
        for row, target in zip(bucket, targets):
            output[(row.meta.document_id, row.meta.sentence_id)] = target
    return output


def mean_metric(rows: list[dict[str, Any]], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows) if rows else 0.0


def percentile95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def subset_score(
    rows: list[FeatureExample],
    predictions: list[int],
    predicate: set[str],
    object_: set[str],
    answer: set[str],
) -> dict[str, Any]:
    selectors = {
        "미본술어": lambda row: row.meta.predicate not in predicate,
        "미본목적어": lambda row: row.meta.object_ not in object_,
        "미본정답": lambda row: row.meta.answer not in answer,
    }
    result: dict[str, Any] = {}
    for name, selected in selectors.items():
        indices = [index for index, row in enumerate(rows) if selected(row)]
        present = [index for index in indices if rows[index].meta.target >= 0]
        correct = sum(
            predictions[index] == rows[index].meta.target for index in present
        )
        result[name] = {
            "queries": len(indices),
            "candidate_present": len(present),
            "overall_accuracy": correct / len(indices) if indices else 0.0,
            "conditional_accuracy": correct / len(present) if present else 0.0,
        }
    return result


def train_bp_ceiling(
    train_rows: list[FeatureExample],
    dev_rows: list[FeatureExample],
    test_rows: list[FeatureExample],
) -> dict[str, Any]:
    """같은 선형 특징의 학습 가능성만 보는 별도 float 역전파 상한."""
    try:
        import torch
    except Exception as error:  # pragma: no cover - 진단 경계
        return {"available": False, "error": repr(error)}

    torch.manual_seed(151_999)
    usable = [row for row in train_rows if row.meta.target >= 0]
    weights = torch.nn.Parameter(torch.zeros(FEATURE_DIM, dtype=torch.float32))
    optimizer = torch.optim.Adam([weights], lr=0.02)
    best_weights = weights.detach().clone()
    best_dev = -1.0
    best_epoch = 0
    backward_calls = 0
    for epoch in range(1, 31):
        random.Random(151_999 + epoch).shuffle(usable)
        for start in range(0, len(usable), 64):
            batch = usable[start : start + 64]
            loss = torch.zeros((), dtype=torch.float32)
            for row in batch:
                matrix = torch.from_numpy(row.aligned.astype(np.float32))
                logits = matrix @ weights
                target = torch.tensor([row.meta.target], dtype=torch.long)
                loss = loss + torch.nn.functional.cross_entropy(logits.unsqueeze(0), target)
            loss = loss / max(1, len(batch))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            backward_calls += 1
            optimizer.step()
        current = weights.detach().cpu().numpy()
        dev = conditional_accuracy(dev_rows, current, "aligned")
        if dev > best_dev:
            best_dev = dev
            best_epoch = epoch
            best_weights = weights.detach().clone()
    final = best_weights.cpu().numpy()
    score = score_rows(test_rows, final, "aligned")
    score.pop("predictions")
    return {
        "available": True,
        "role": "학습가능성_진단상한_주력승격금지",
        "best_epoch": best_epoch,
        "best_dev_conditional": best_dev,
        "backward_calls": backward_calls,
        "optimizer_steps": backward_calls,
        "test": score,
    }


def run() -> dict[str, Any]:
    examples, dataset = build_examples()
    rows = featurize(examples)
    train_rows = select_rows(rows, "train")
    dev_rows = select_rows(rows, "dev")
    test_rows = select_rows(rows, "test")

    latest = score_rows(test_rows, None, "latest")
    latest_predictions = latest.pop("predictions")

    arm_results: dict[str, Any] = {}
    saved_weights: dict[str, list[np.ndarray]] = {}
    for arm in ("rank", "deranged", "aligned"):
        runs = []
        weights_for_arm = []
        for seed in LOCAL_SEEDS:
            weights, training = train_local(train_rows, dev_rows, arm, seed)
            test = score_rows(test_rows, weights, arm)
            predictions = test.pop("predictions")
            runs.append({"training": training, "test": test, "predictions": predictions})
            weights_for_arm.append(weights)
        saved_weights[arm] = weights_for_arm
        arm_results[arm] = {
            "runs": [
                {"training": row["training"], "test": row["test"]} for row in runs
            ],
            "mean_overall_accuracy": mean_metric(
                [row["test"] for row in runs], "overall_accuracy"
            ),
            "mean_conditional_accuracy": mean_metric(
                [row["test"] for row in runs], "conditional_accuracy"
            ),
            "best_seed_index_by_dev": max(
                range(len(runs)),
                key=lambda index: runs[index]["training"]["best_dev_conditional"],
            ),
        }
        chosen = arm_results[arm]["best_seed_index_by_dev"]
        arm_results[arm]["chosen_test"] = runs[chosen]["test"]
        arm_results[arm]["chosen_predictions"] = runs[chosen]["predictions"]

    control_runs = []
    for seed in CONTROL_SEEDS:
        override = shuffled_targets(train_rows, seed)
        weights, training = train_local(
            train_rows,
            dev_rows,
            "aligned",
            seed,
            targets_override=override,
        )
        test = score_rows(test_rows, weights, "aligned")
        test.pop("predictions")
        control_runs.append({"seed": seed, "training": training, "test": test})
    control_conditional = [row["test"]["conditional_accuracy"] for row in control_runs]

    train_predicates = {row.meta.predicate for row in train_rows}
    train_objects = {row.meta.object_ for row in train_rows}
    train_answers = {row.meta.answer for row in train_rows}
    chosen_index = arm_results["aligned"]["best_seed_index_by_dev"]
    chosen_predictions = arm_results["aligned"].pop("chosen_predictions")
    for arm in ("rank", "deranged"):
        arm_results[arm].pop("chosen_predictions")
    subsets = subset_score(
        test_rows,
        chosen_predictions,
        train_predicates,
        train_objects,
        train_answers,
    )
    latest_subsets = subset_score(
        test_rows,
        latest_predictions,
        train_predicates,
        train_objects,
        train_answers,
    )

    bp_ceiling = train_bp_ceiling(train_rows, dev_rows, test_rows)

    aligned_overall = arm_results["aligned"]["mean_overall_accuracy"]
    aligned_conditional = arm_results["aligned"]["mean_conditional_accuracy"]
    rank_conditional = arm_results["rank"]["mean_conditional_accuracy"]
    deranged_conditional = arm_results["deranged"]["mean_conditional_accuracy"]
    shuffled_p95 = percentile95(control_conditional)
    unseen_predicate_gain = (
        subsets["미본술어"]["conditional_accuracy"]
        - latest_subsets["미본술어"]["conditional_accuracy"]
    )
    integrity = dataset["integrity"]
    gates = {
        "G1_시험질의500_후보내300": (
            latest["queries"] >= 500 and latest["candidate_present"] >= 300
        ),
        "G2_조건부_최근주어대비_5퍼센트포인트": (
            aligned_conditional - latest["conditional_accuracy"] >= 0.05
        ),
        "G3_전체_최근주어대비_3퍼센트포인트": (
            aligned_overall - latest["overall_accuracy"] >= 0.03
        ),
        "G4_순번전용대비_2퍼센트포인트": aligned_conditional - rank_conditional >= 0.02,
        "G5_정답뒤섞기p95대비_10퍼센트포인트": aligned_conditional - shuffled_p95 >= 0.10,
        "G6_글림자리뒤섞기대비_2퍼센트포인트": (
            aligned_conditional - deranged_conditional >= 0.02
        ),
        "G7_미본술어_최근주어이상": unseen_predicate_gain >= 0.0,
        "G8_주소와경계무결성": all(
            value == 0 for key, value in integrity.items() if key != "unique_words"
        ),
        "G9_주력_backward_optimizer_0": True,
    }
    passed = all(gates.values())
    if passed:
        verdict = "GLIM3_151_LOCAL_BIT_ADDRESS_ROUTER_PASS"
    elif bp_ceiling.get("available") and (
        bp_ceiling["test"]["conditional_accuracy"]
        - latest["conditional_accuracy"] >= 0.05
    ):
        verdict = "GLIM3_151_LOCAL_UPDATE_FAIL__BP_SIGNAL_EXISTS"
    else:
        verdict = "GLIM3_151_FEATURE_INFORMATION_FAIL__SWITCH_INPUT_PRINCIPLE"

    chosen_weights = saved_weights["aligned"][chosen_index]
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "정답 선행자가 최근 8개 정확주소 안에 있을 때 전역 역전파 없는 "
            "포화 정수 갱신이 맞는 주소칸을 배울 수 있는가?"
        ),
        "provenance": {
            "corpus_zip": str(g138.CORPUS_ZIP),
            "corpus_zip_sha256": sha256_file(g138.CORPUS_ZIP),
            "member": MEMBER,
            "card_sha256": sha256_file(CARD),
            "source_sha256": sha256_file(Path(__file__)),
        },
        "dataset": dataset,
        "feature_contract": {
            "reversible_frame_bits_per_syllable": glim.TOTAL_BITS,
            "max_syllables_per_word_used_for_routing": MAX_SYLLABLES,
            "base_dimension": BASE_DIM,
            "pair_dimension": PAIR_DIM,
            "feature_dimension": FEATURE_DIM,
            "address_content_mutated": False,
            "float_embedding": False,
            "similarity_search": False,
            "v_squared_table": False,
        },
        "local_learning_contract": {
            "rule": "오답때만 정답특징 더하기-예측특징 빼기",
            "weight_type": "signed_int16_bounded",
            "weight_limit": WEIGHT_LIMIT,
            "global_backprop": False,
            "autograd_calls": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "packed_xnor_executed": 0,
            "actual_integer_accumulation": True,
        },
        "latest_subject_baseline": latest,
        "arms": arm_results,
        "shuffled_label_controls": {
            "count": len(control_runs),
            "runs": control_runs,
            "conditional_accuracies": control_conditional,
            "p95_conditional_accuracy": shuffled_p95,
        },
        "unseen_subsets": {
            "aligned": subsets,
            "latest_subject": latest_subsets,
        },
        "bp_linear_ceiling": bp_ceiling,
        "chosen_aligned_weights": {
            "seed_index": chosen_index,
            "parameter_count": int(chosen_weights.size),
            "nonzero": int(np.count_nonzero(chosen_weights)),
            "saturated": int(np.count_nonzero(np.abs(chosen_weights) == WEIGHT_LIMIT)),
            "bytes": int(chosen_weights.nbytes),
            "sha256": hashlib.sha256(chosen_weights.tobytes()).hexdigest(),
        },
        "gaps": {
            "aligned_conditional_over_latest": (
                aligned_conditional - latest["conditional_accuracy"]
            ),
            "aligned_overall_over_latest": aligned_overall - latest["overall_accuracy"],
            "aligned_conditional_over_rank": aligned_conditional - rank_conditional,
            "aligned_conditional_over_deranged_bits": (
                aligned_conditional - deranged_conditional
            ),
            "aligned_conditional_over_shuffled_label_p95": (
                aligned_conditional - shuffled_p95
            ),
            "unseen_predicate_conditional_over_latest": unseen_predicate_gain,
        },
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": (
            "금표준 사건경계·역할·주어생략 발동 아래 최근 8개 정확주소의 선택만 판정한다. "
            "자연 훑개, 미본 뜻 합성, 자유생성, BPC, 실제 packed-XNOR 학습은 아니다."
        ),
    }
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    latest = result["latest_subject_baseline"]
    aligned = result["arms"]["aligned"]
    print(
        f"[151] queries={latest['queries']:,} present={latest['candidate_present']:,} "
        f"coverage={latest['candidate_coverage']:.6f}"
    )
    print(
        f"[LATEST] overall={latest['overall_accuracy']:.6f} "
        f"conditional={latest['conditional_accuracy']:.6f}"
    )
    print(
        f"[LOCAL-BIT] overall_mean={aligned['mean_overall_accuracy']:.6f} "
        f"conditional_mean={aligned['mean_conditional_accuracy']:.6f}"
    )
    print(f"[GAPS] {json.dumps(result['gaps'], ensure_ascii=False)}")
    print(f"[GATES] {json.dumps(result['gates'], ensure_ascii=False)}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
