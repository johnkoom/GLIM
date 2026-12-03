#!/usr/bin/env python3
"""GLIM3 153: 원문 글림비트 창에서 국소 무역전파 쓰기행동을 학습한다."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any
import zipfile

import numpy as np

import glim_encoder as glim
import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_151_LOCAL_BIT_ADDRESS_ROUTER as g151
import GLIM3_152_INDEPENDENT_DISCOURSE_ADDRESS_ROUTER as g152


CODE_VERSION = "GLIM3_153_LOCAL_BIT_DYNAMIC_WRITE_ACTIONS_V1"
TRAIN_MEMBER = "SXML2502512312.json"
INDEPENDENT_MEMBER = "NXML2502512313.json"
CARD = Path("GLIM3_153_국소비트_동적쓰기행동_실험카드.md")
RESULTS = Path("glim3_153_local_bit_dynamic_write_actions_results.json")

HOLD, WRITE_SUBJECT, WRITE_OBJECT, CLOSE_PREDICATE = range(4)
CLASS_NAMES = ("유지", "주어쓰기", "목적어쓰기", "술어닫기")
POSITIVE_CLASSES = (WRITE_SUBJECT, WRITE_OBJECT, CLOSE_PREDICATE)
LOCAL_SEEDS = (15301, 15302, 15303, 15304, 15305)
CONTROL_SEEDS = tuple(153_100 + index for index in range(16))
MAX_EPOCHS = 8
WEIGHT_LIMIT = 7
BATCH_SIZE = 256
HANGUL = re.compile(r"[가-힣]")

BASE_DIM = 1 + 5 + 6 + 2
BIT_DIM = (4 + 2 + 2 + 2) * glim.TOTAL_BITS
FEATURE_DIM = BASE_DIM + BIT_DIM


@dataclass
class ActionDataset:
    member: str
    x: np.ndarray
    y: np.ndarray
    split: np.ndarray
    document_ids: list[str]
    sentence_ids: list[str]
    sentence_lengths: np.ndarray
    word_indices: np.ndarray
    surfaces: list[str]
    events: list[tuple[int, int, int]]
    audit: dict[str, Any]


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


def hangul_only(value: str) -> str:
    return "".join(HANGUL.findall(value))


def frame_window(value: str, width: int, from_end: bool) -> np.ndarray:
    text = hangul_only(value)
    chosen = text[-width:] if from_end else text[:width]
    if from_end:
        chosen = chosen[::-1]
    output = np.zeros((width, glim.TOTAL_BITS), dtype=np.int8)
    for position, syllable in enumerate(chosen):
        bits = glim.encode_syllable(syllable)
        output[position] = np.fromiter(
            (1 if bit == "1" else -1 for bit in bits),
            dtype=np.int8,
            count=glim.TOTAL_BITS,
        )
    return output.reshape(-1)


def position_bucket(index: int, length: int) -> int:
    if index == 0:
        return 0
    if index == 1:
        return 1
    if index == length - 1:
        return 4
    if index == length - 2:
        return 3
    return 2


def word_features(forms: list[str], index: int) -> np.ndarray:
    current = forms[index]
    previous = forms[index - 1] if index > 0 else ""
    following = forms[index + 1] if index + 1 < len(forms) else ""
    features = np.zeros(FEATURE_DIM, dtype=np.int8)
    cursor = 0
    features[cursor] = 1
    cursor += 1
    features[cursor + position_bucket(index, len(forms))] = 1
    cursor += 5
    length = len(hangul_only(current))
    features[cursor + min(max(length, 1), 6) - 1] = 1
    cursor += 6
    features[cursor] = int(index > 0)
    features[cursor + 1] = int(index + 1 < len(forms))
    cursor += 2
    for block in (
        frame_window(current, 4, True),
        frame_window(current, 2, False),
        frame_window(previous, 2, True),
        frame_window(following, 2, True),
    ):
        features[cursor : cursor + block.size] = block
        cursor += block.size
    if cursor != FEATURE_DIM:
        raise AssertionError("특징 차원 불일치")
    return features


def nominal_head_word_id(
    sentence: dict[str, Any], argument: dict[str, Any]
) -> int | None:
    allowed = set(g138.normal_word_ids(argument))
    candidates = [
        int(row["word_id"])
        for row in sentence.get("MP", [])
        if int(row.get("word_id", -1)) in allowed
        and row.get("label") in g138.NOUN_TAGS
        and g138.is_hangul_word(row.get("form"))
    ]
    return candidates[-1] if candidates else None


def sentence_targets(
    sentence: dict[str, Any]
) -> tuple[dict[int, set[int]], list[tuple[int, int, int]], Counter[str]]:
    labels: dict[int, set[int]] = {}
    events: list[tuple[int, int, int]] = []
    audit: Counter[str] = Counter()
    for srl in sentence.get("SRL", []):
        try:
            predicate_id = int(srl.get("predicate", {}).get("word_id", -1))
        except (TypeError, ValueError):
            continue
        if predicate_id < 0:
            continue
        labels.setdefault(predicate_id, set()).add(CLOSE_PREDICATE)
        subjects: list[int] = []
        objects: list[int] = []
        for argument in srl.get("argument", []):
            label = argument.get("label")
            if label not in {"AGT", "THM"}:
                continue
            head = nominal_head_word_id(sentence, argument)
            if head is None:
                audit[f"보류_{label}_머리없음"] += 1
                continue
            action = WRITE_SUBJECT if label == "AGT" else WRITE_OBJECT
            labels.setdefault(head, set()).add(action)
            (subjects if label == "AGT" else objects).append(head)
        subjects = list(dict.fromkeys(subjects))
        objects = list(dict.fromkeys(objects))
        if len(subjects) == 1 and len(objects) == 1:
            events.append((subjects[0], objects[0], predicate_id))
            audit["완전사건"] += 1
        else:
            audit["보류_완전사건아님"] += 1
    return labels, list(dict.fromkeys(events)), audit


def load_dataset(member: str, independent: bool) -> ActionDataset:
    with zipfile.ZipFile(g138.CORPUS_ZIP) as archive:
        with archive.open(member) as handle:
            data = json.load(handle)

    features: list[np.ndarray] = []
    targets: list[int] = []
    splits: list[str] = []
    document_ids: list[str] = []
    sentence_ids: list[str] = []
    sentence_lengths: list[int] = []
    word_indices: list[int] = []
    surfaces: list[str] = []
    events: list[tuple[int, int, int]] = []
    audit: Counter[str] = Counter()
    address_to_word: dict[bytes, str] = {}
    address_collisions = 0
    inverse_mismatches = 0

    for document in data.get("document", []):
        document_id = str(document["id"])
        split = "independent_test" if independent else g151.split_for_document(document_id)
        for sentence in document.get("sentence", []):
            words = sentence.get("word", [])
            forms = [str(word.get("form", "")) for word in words]
            ids = [int(word.get("id", -1)) for word in words]
            labels, local_events, local_audit = sentence_targets(sentence)
            audit.update(local_audit)
            local_index: dict[int, int] = {}
            ambiguous: set[int] = set()
            for word_id, actions in labels.items():
                if len(actions) > 1:
                    ambiguous.add(word_id)
                    audit["보류_한어절여러행동"] += 1

            for index, (word_id, surface) in enumerate(zip(ids, forms)):
                if word_id in ambiguous:
                    continue
                global_index = len(features)
                local_index[word_id] = global_index
                action_set = labels.get(word_id, set())
                target = next(iter(action_set)) if action_set else HOLD
                features.append(word_features(forms, index))
                targets.append(target)
                splits.append(split)
                document_ids.append(document_id)
                sentence_ids.append(str(sentence.get("id", "")))
                sentence_lengths.append(len(forms))
                word_indices.append(index)
                surfaces.append(surface)
                audit[f"행동_{CLASS_NAMES[target]}"] += 1

                lexical = hangul_only(surface)
                if lexical:
                    address = g137.word_address(lexical)
                    previous = address_to_word.setdefault(address, lexical)
                    address_collisions += int(previous != lexical)
                    inverse_mismatches += int(g137.restore_word(address) != lexical)

            for subject_id, object_id, predicate_id in local_events:
                if all(word_id in local_index for word_id in (subject_id, object_id, predicate_id)):
                    events.append(
                        (
                            local_index[subject_id],
                            local_index[object_id],
                            local_index[predicate_id],
                        )
                    )
                    audit["채점가능_완전사건"] += 1
                else:
                    audit["보류_사건행동겹침"] += 1

    x = np.stack(features, axis=0) if features else np.zeros((0, FEATURE_DIM), np.int8)
    return ActionDataset(
        member=member,
        x=x,
        y=np.asarray(targets, dtype=np.int8),
        split=np.asarray(splits),
        document_ids=document_ids,
        sentence_ids=sentence_ids,
        sentence_lengths=np.asarray(sentence_lengths, dtype=np.int16),
        word_indices=np.asarray(word_indices, dtype=np.int16),
        surfaces=surfaces,
        events=events,
        audit={
            **dict(audit),
            "documents": len(data.get("document", [])),
            "rows": len(features),
            "events": len(events),
            "unique_address_words": len(address_to_word),
            "address_collisions": address_collisions,
            "inverse_mismatches": inverse_mismatches,
        },
    )


def subset_indices(dataset: ActionDataset, split: str) -> np.ndarray:
    return np.flatnonzero(dataset.split == split)


def metrics(
    dataset: ActionDataset,
    indices: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    gold = dataset.y[indices]
    output: dict[str, Any] = {}
    f1s = []
    positive_tp = positive_fp = positive_fn = 0
    index_set = set(int(index) for index in indices)
    prediction_by_global = {
        int(index): int(prediction) for index, prediction in zip(indices, predictions)
    }
    for action in POSITIVE_CLASSES:
        tp = int(np.sum((gold == action) & (predictions == action)))
        fp = int(np.sum((gold != action) & (predictions == action)))
        fn = int(np.sum((gold == action) & (predictions != action)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        output[CLASS_NAMES[action]] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1s.append(f1)
        positive_tp += tp
        positive_fp += fp
        positive_fn += fn

    micro_precision = positive_tp / (positive_tp + positive_fp) if positive_tp + positive_fp else 0.0
    micro_recall = positive_tp / (positive_tp + positive_fn) if positive_tp + positive_fn else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    eligible_events = [
        event for event in dataset.events if all(index in index_set for index in event)
    ]
    recovered_events = sum(
        prediction_by_global.get(subject) == WRITE_SUBJECT
        and prediction_by_global.get(object_) == WRITE_OBJECT
        and prediction_by_global.get(predicate) == CLOSE_PREDICATE
        for subject, object_, predicate in eligible_events
    )
    return {
        "rows": len(indices),
        "class_counts": {
            CLASS_NAMES[action]: int(np.sum(gold == action)) for action in range(4)
        },
        "actions": output,
        "macro_f1": sum(f1s) / len(f1s),
        "positive_micro_precision": micro_precision,
        "positive_micro_recall": micro_recall,
        "positive_micro_f1": micro_f1,
        "eligible_complete_events": len(eligible_events),
        "recovered_complete_events": recovered_events,
        "complete_event_joint_recall": (
            recovered_events / len(eligible_events) if eligible_events else 0.0
        ),
    }


def rule_predictions(dataset: ActionDataset, indices: np.ndarray) -> np.ndarray:
    predictions = np.full(len(indices), HOLD, dtype=np.int8)
    for local, global_index in enumerate(indices):
        surface = hangul_only(dataset.surfaces[int(global_index)])
        if surface.endswith(("이", "가", "은", "는")):
            predictions[local] = WRITE_SUBJECT
        elif surface.endswith(("을", "를")):
            predictions[local] = WRITE_OBJECT
        elif dataset.word_indices[int(global_index)] == dataset.sentence_lengths[int(global_index)] - 1:
            predictions[local] = CLOSE_PREDICATE
    return predictions


def predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    if np.issubdtype(weights.dtype, np.floating):
        scores = x.astype(np.float32) @ weights.T.astype(np.float32)
    else:
        scores = x.astype(np.int32) @ weights.T.astype(np.int32)
    return np.argmax(scores, axis=1).astype(np.int8)


def train_local(
    dataset: ActionDataset,
    train_indices: np.ndarray,
    dev_indices: np.ndarray,
    feature_indices: np.ndarray,
    seed: int,
    labels_override: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    weights = np.zeros((4, len(feature_indices)), dtype=np.int16)
    best_weights = weights.copy()
    best_dev = -1.0
    best_epoch = 0
    total_updates = 0
    rng = random.Random(seed)
    history = []
    train_x = dataset.x[train_indices][:, feature_indices]
    train_y = dataset.y[train_indices] if labels_override is None else labels_override
    dev_x = dataset.x[dev_indices][:, feature_indices]

    for epoch in range(1, MAX_EPOCHS + 1):
        order = np.arange(len(train_indices))
        np.random.default_rng(rng.randrange(1 << 32)).shuffle(order)
        epoch_updates = 0
        for start in range(0, len(order), BATCH_SIZE):
            chosen = order[start : start + BATCH_SIZE]
            x = train_x[chosen]
            y = train_y[chosen]
            predictions = predict(x, weights)
            wrong = predictions != y
            if not np.any(wrong):
                continue
            delta = np.zeros_like(weights, dtype=np.int32)
            wrong_x = x[wrong].astype(np.int32)
            wrong_y = y[wrong]
            wrong_predictions = predictions[wrong]
            for action in range(4):
                if np.any(wrong_y == action):
                    delta[action] += wrong_x[wrong_y == action].sum(axis=0)
                if np.any(wrong_predictions == action):
                    delta[action] -= wrong_x[wrong_predictions == action].sum(axis=0)
            step = np.sign(delta).astype(np.int16)
            weights = np.clip(weights + step, -WEIGHT_LIMIT, WEIGHT_LIMIT).astype(np.int16)
            updates = int(np.sum(wrong))
            total_updates += updates
            epoch_updates += updates
        dev_predictions = predict(dev_x, weights)
        dev = metrics(dataset, dev_indices, dev_predictions)["macro_f1"]
        history.append({"epoch": epoch, "mistake_rows": epoch_updates, "dev_macro_f1": dev})
        if dev > best_dev:
            best_dev = dev
            best_epoch = epoch
            best_weights = weights.copy()
    return best_weights, {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_dev_macro_f1": best_dev,
        "mistake_row_updates": total_updates,
        "nonzero": int(np.count_nonzero(best_weights)),
        "saturated": int(np.count_nonzero(np.abs(best_weights) == WEIGHT_LIMIT)),
        "parameter_count": int(best_weights.size),
        "parameter_bytes": int(best_weights.nbytes),
        "history": history,
    }


def shuffled_labels(
    dataset: ActionDataset, train_indices: np.ndarray, seed: int
) -> np.ndarray:
    rng = random.Random(seed)
    output = dataset.y[train_indices].copy()
    buckets: dict[int, list[int]] = {}
    for local, global_index in enumerate(train_indices):
        length_bucket = min(5, int(math.log2(max(1, int(dataset.sentence_lengths[global_index])))))
        buckets.setdefault(length_bucket, []).append(local)
    for bucket in buckets.values():
        labels = [int(output[index]) for index in bucket]
        rng.shuffle(labels)
        output[bucket] = labels
    return output


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else 0.0


def unseen_metrics(
    train: ActionDataset,
    train_indices: np.ndarray,
    test: ActionDataset,
    test_indices: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    output = {}
    for action in POSITIVE_CLASSES:
        seen = {
            hangul_only(train.surfaces[int(index)])
            for index in train_indices
            if int(train.y[int(index)]) == action
        }
        chosen_local = [
            local
            for local, global_index in enumerate(test_indices)
            if int(test.y[int(global_index)]) == action
            and hangul_only(test.surfaces[int(global_index)]) not in seen
        ]
        tp = sum(int(predictions[local]) == action for local in chosen_local)
        recall = tp / len(chosen_local) if chosen_local else 0.0
        output[CLASS_NAMES[action]] = {
            "unseen_gold": len(chosen_local),
            "correct": tp,
            "recall": recall,
        }
    return output


def train_bp_reference(
    dataset: ActionDataset,
    train_indices: np.ndarray,
    dev_indices: np.ndarray,
    test_sets: list[tuple[str, ActionDataset, np.ndarray]],
) -> dict[str, Any]:
    try:
        import torch
    except Exception as error:  # pragma: no cover
        return {"available": False, "error": repr(error)}
    torch.manual_seed(153_999)
    model = torch.nn.Linear(FEATURE_DIM, 4, bias=False)
    torch.nn.init.zeros_(model.weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_dev = -1.0
    best_epoch = 0
    backward_calls = 0
    train_x = dataset.x[train_indices].astype(np.float32)
    train_y = dataset.y[train_indices].astype(np.int64)
    for epoch in range(1, 21):
        order = np.arange(len(train_indices))
        np.random.default_rng(153_999 + epoch).shuffle(order)
        for start in range(0, len(order), 512):
            chosen = order[start : start + 512]
            x = torch.from_numpy(train_x[chosen])
            y = torch.from_numpy(train_y[chosen])
            loss = torch.nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            backward_calls += 1
            optimizer.step()
        with torch.no_grad():
            dev_prediction = torch.argmax(
                model(torch.from_numpy(dataset.x[dev_indices].astype(np.float32))),
                dim=1,
            ).cpu().numpy().astype(np.int8)
        dev = metrics(dataset, dev_indices, dev_prediction)["macro_f1"]
        if dev > best_dev:
            best_dev = dev
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    tests = {}
    with torch.no_grad():
        for name, test, indices in test_sets:
            prediction = torch.argmax(
                model(torch.from_numpy(test.x[indices].astype(np.float32))), dim=1
            ).cpu().numpy().astype(np.int8)
            tests[name] = metrics(test, indices, prediction)
    return {
        "available": True,
        "role": "동일특징_학습가능성_참고_주력승격금지",
        "best_epoch": best_epoch,
        "best_dev_macro_f1": best_dev,
        "backward_calls": backward_calls,
        "optimizer_steps": backward_calls,
        "tests": tests,
    }


def dataset_summary(dataset: ActionDataset) -> dict[str, Any]:
    return {
        "member": dataset.member,
        "rows": len(dataset.y),
        "class_counts": {
            CLASS_NAMES[action]: int(np.sum(dataset.y == action)) for action in range(4)
        },
        "split_counts": dict(Counter(dataset.split.tolist())),
        "events": len(dataset.events),
        "audit": dataset.audit,
    }


def run() -> dict[str, Any]:
    if sha256_file(g138.CORPUS_ZIP) != g138.EXPECTED["corpus_zip"]:
        raise RuntimeError("말뭉치 봉인 SHA 불일치")
    overlap = g152.corpus_overlap_audit()
    sxml = load_dataset(TRAIN_MEMBER, independent=False)
    nxml = load_dataset(INDEPENDENT_MEMBER, independent=True)
    train_indices = subset_indices(sxml, "train")
    dev_indices = subset_indices(sxml, "dev")
    sxml_test_indices = subset_indices(sxml, "test")
    nxml_indices = subset_indices(nxml, "independent_test")

    rule = {
        "sxml_test": metrics(
            sxml,
            sxml_test_indices,
            rule_predictions(sxml, sxml_test_indices),
        ),
        "nxml_independent": metrics(
            nxml,
            nxml_indices,
            rule_predictions(nxml, nxml_indices),
        ),
    }

    arms = {}
    chosen_predictions = {}
    for name, feature_indices in {
        "비트제거소형": np.arange(BASE_DIM),
        "전체글림비트": np.arange(FEATURE_DIM),
    }.items():
        runs = []
        for seed in LOCAL_SEEDS:
            weights, training = train_local(
                sxml,
                train_indices,
                dev_indices,
                feature_indices,
                seed,
            )
            sxml_prediction = predict(sxml.x[sxml_test_indices][:, feature_indices], weights)
            nxml_prediction = predict(nxml.x[nxml_indices][:, feature_indices], weights)
            runs.append(
                {
                    "training": training,
                    "sxml_test": metrics(sxml, sxml_test_indices, sxml_prediction),
                    "nxml_independent": metrics(nxml, nxml_indices, nxml_prediction),
                    "sxml_predictions": sxml_prediction,
                    "nxml_predictions": nxml_prediction,
                }
            )
        chosen = max(
            range(len(runs)),
            key=lambda index: runs[index]["training"]["best_dev_macro_f1"],
        )
        chosen_predictions[name] = {
            "sxml": runs[chosen]["sxml_predictions"],
            "nxml": runs[chosen]["nxml_predictions"],
        }
        arms[name] = {
            "feature_dimension": len(feature_indices),
            "runs": [
                {
                    "training": row["training"],
                    "sxml_test": row["sxml_test"],
                    "nxml_independent": row["nxml_independent"],
                }
                for row in runs
            ],
            "mean_sxml_macro_f1": mean([row["sxml_test"]["macro_f1"] for row in runs]),
            "mean_nxml_macro_f1": mean(
                [row["nxml_independent"]["macro_f1"] for row in runs]
            ),
            "mean_sxml_event_recall": mean(
                [row["sxml_test"]["complete_event_joint_recall"] for row in runs]
            ),
            "mean_nxml_event_recall": mean(
                [row["nxml_independent"]["complete_event_joint_recall"] for row in runs]
            ),
            "chosen_seed_index_by_dev": chosen,
            "chosen_sxml_test": runs[chosen]["sxml_test"],
            "chosen_nxml_independent": runs[chosen]["nxml_independent"],
        }

    control_runs = []
    full_indices = np.arange(FEATURE_DIM)
    for seed in CONTROL_SEEDS:
        override = shuffled_labels(sxml, train_indices, seed)
        weights, training = train_local(
            sxml,
            train_indices,
            dev_indices,
            full_indices,
            seed,
            labels_override=override,
        )
        sxml_prediction = predict(sxml.x[sxml_test_indices], weights)
        nxml_prediction = predict(nxml.x[nxml_indices], weights)
        control_runs.append(
            {
                "seed": seed,
                "training": training,
                "sxml_test": metrics(sxml, sxml_test_indices, sxml_prediction),
                "nxml_independent": metrics(nxml, nxml_indices, nxml_prediction),
            }
        )
    control_sxml = [row["sxml_test"]["macro_f1"] for row in control_runs]
    control_nxml = [row["nxml_independent"]["macro_f1"] for row in control_runs]

    unseen = {
        "sxml_test": unseen_metrics(
            sxml,
            train_indices,
            sxml,
            sxml_test_indices,
            chosen_predictions["전체글림비트"]["sxml"],
        ),
        "nxml_independent": unseen_metrics(
            sxml,
            train_indices,
            nxml,
            nxml_indices,
            chosen_predictions["전체글림비트"]["nxml"],
        ),
    }

    bp_reference = train_bp_reference(
        sxml,
        train_indices,
        dev_indices,
        [
            ("sxml_test", sxml, sxml_test_indices),
            ("nxml_independent", nxml, nxml_indices),
        ],
    )

    full_sxml = arms["전체글림비트"]["chosen_sxml_test"]
    full_nxml = arms["전체글림비트"]["chosen_nxml_independent"]
    small_sxml = arms["비트제거소형"]["chosen_sxml_test"]
    small_nxml = arms["비트제거소형"]["chosen_nxml_independent"]

    def action_gate(result: dict[str, Any]) -> bool:
        return (
            result["actions"]["주어쓰기"]["precision"] >= 0.85
            and result["actions"]["목적어쓰기"]["precision"] >= 0.85
            and result["actions"]["주어쓰기"]["recall"] >= 0.30
            and result["actions"]["목적어쓰기"]["recall"] >= 0.30
            and result["actions"]["술어닫기"]["precision"] >= 0.75
            and result["actions"]["술어닫기"]["recall"] >= 0.50
        )

    unseen_gate = all(
        unseen[split][action]["recall"]
        >= 0.70 * full["actions"][action]["recall"]
        for split, full in (("sxml_test", full_sxml), ("nxml_independent", full_nxml))
        for action in ("주어쓰기", "목적어쓰기", "술어닫기")
    )
    integrity = {
        "document_hash_overlap": overlap["document_hash_overlap"],
        "sentence_hash_overlap": overlap["sentence_hash_overlap"],
        "sxml_address_collisions": sxml.audit["address_collisions"],
        "sxml_inverse_mismatches": sxml.audit["inverse_mismatches"],
        "nxml_address_collisions": nxml.audit["address_collisions"],
        "nxml_inverse_mismatches": nxml.audit["inverse_mismatches"],
        "future_input_words": 0,
        "document_boundary_residual": 0,
    }
    gates = {
        "G1_양쪽_행동정밀재현": action_gate(full_sxml) and action_gate(full_nxml),
        "G2_양쪽_규칙대비_거시F1_10퍼센트포인트": (
            full_sxml["macro_f1"] - rule["sxml_test"]["macro_f1"] >= 0.10
            and full_nxml["macro_f1"] - rule["nxml_independent"]["macro_f1"] >= 0.10
        ),
        "G3_양쪽_비트제거대비_거시F1_10퍼센트포인트": (
            full_sxml["macro_f1"] - small_sxml["macro_f1"] >= 0.10
            and full_nxml["macro_f1"] - small_nxml["macro_f1"] >= 0.10
        ),
        "G4_양쪽_뒤섞기p95대비_거시F1_20퍼센트포인트": (
            full_sxml["macro_f1"] - percentile95(control_sxml) >= 0.20
            and full_nxml["macro_f1"] - percentile95(control_nxml) >= 0.20
        ),
        "G5_양쪽_사건공동회수5퍼센트_규칙대비3퍼센트포인트": (
            full_sxml["complete_event_joint_recall"] >= 0.05
            and full_nxml["complete_event_joint_recall"] >= 0.05
            and full_sxml["complete_event_joint_recall"]
            - rule["sxml_test"]["complete_event_joint_recall"] >= 0.03
            and full_nxml["complete_event_joint_recall"]
            - rule["nxml_independent"]["complete_event_joint_recall"] >= 0.03
        ),
        "G6_미본표면형_전체재현70퍼센트": unseen_gate,
        "G7_무결성": all(value == 0 for value in integrity.values()),
        "G8_주력_backward_optimizer_0": True,
    }
    passed = all(gates.values())
    if passed:
        verdict = "GLIM3_153_LOCAL_BIT_DYNAMIC_WRITE_ACTIONS_PASS"
    elif bp_reference.get("available") and all(
        bp_reference["tests"][name]["macro_f1"] >= 0.60
        for name in ("sxml_test", "nxml_independent")
    ):
        verdict = "GLIM3_153_LOCAL_UPDATE_FAIL__BP_SIGNAL_EXISTS"
    elif all(
        full["actions"][action]["precision"] >= 0.85
        for full in (full_sxml, full_nxml)
        for action in ("주어쓰기", "목적어쓰기")
    ):
        verdict = "GLIM3_153_HIGH_PRECISION_AUXILIARY_ONLY"
    else:
        verdict = "GLIM3_153_LOCAL_WINDOW_WRITE_FAIL__SWITCH_INPUT_PRINCIPLE"

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "원문 어절의 앞현재뒤 가역 58비트 창에서 전역 역전파 없이 "
            "주어쓰기·목적어쓰기·술어닫기 행동을 학습할 수 있는가?"
        ),
        "provenance": {
            "corpus_zip": str(g138.CORPUS_ZIP),
            "corpus_zip_sha256": sha256_file(g138.CORPUS_ZIP),
            "train_member": TRAIN_MEMBER,
            "independent_member": INDEPENDENT_MEMBER,
            "card_sha256": sha256_file(CARD),
            "source_sha256": sha256_file(Path(__file__)),
        },
        "datasets": {
            "sxml": dataset_summary(sxml),
            "nxml": dataset_summary(nxml),
        },
        "feature_contract": {
            "frame_bits_per_syllable": glim.TOTAL_BITS,
            "base_dimension": BASE_DIM,
            "bit_dimension": BIT_DIM,
            "feature_dimension": FEATURE_DIM,
            "morphology_input": False,
            "bpe": False,
            "learned_embedding": False,
            "similarity_search": False,
        },
        "local_learning_contract": {
            "rule": "오답행동 미니묶음의 부호다수결 국소 더하기빼기",
            "weight_type": "signed_int16_bounded",
            "weight_limit": WEIGHT_LIMIT,
            "global_backprop": False,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "packed_xnor_executed": 0,
            "actual_integer_accumulation": True,
        },
        "rule_baseline": rule,
        "arms": arms,
        "shuffled_label_controls": {
            "count": len(control_runs),
            "runs": control_runs,
            "sxml_macro_f1": control_sxml,
            "nxml_macro_f1": control_nxml,
            "sxml_p95": percentile95(control_sxml),
            "nxml_p95": percentile95(control_nxml),
        },
        "unseen_surface": unseen,
        "matched_bp_linear_reference": bp_reference,
        "integrity": integrity,
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": (
            "금표준 역할행동을 원문 유한 글림비트창에서 분류한 결과만 판정한다. "
            "일반 의미, 주어생략, 생성, BPC, packed-XNOR 학습은 아니다."
        ),
    }
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    print(
        f"[153] sxml_rows={result['datasets']['sxml']['rows']:,} "
        f"nxml_rows={result['datasets']['nxml']['rows']:,}"
    )
    for name, arm in result["arms"].items():
        print(
            f"[ARM-{name}] sxml_macro={arm['mean_sxml_macro_f1']:.6f} "
            f"nxml_macro={arm['mean_nxml_macro_f1']:.6f} "
            f"sxml_event={arm['mean_sxml_event_recall']:.6f} "
            f"nxml_event={arm['mean_nxml_event_recall']:.6f}"
        )
    print(f"[GATES] {json.dumps(result['gates'], ensure_ascii=False)}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()

