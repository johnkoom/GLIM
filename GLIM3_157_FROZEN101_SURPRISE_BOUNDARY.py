#!/usr/bin/env python3
"""GLIM3 157: 동결 101 놀람급변을 포화 정수 술어경계 장부로 읽는다."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any
import zipfile

import numpy as np
import torch

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_151_LOCAL_BIT_ADDRESS_ROUTER as g151
import GLIM3_153_LOCAL_BIT_DYNAMIC_WRITE_ACTIONS as g153


CODE_VERSION = "GLIM3_157_FROZEN101_SURPRISE_BOUNDARY_V1"
CARD = Path("GLIM3_157_동결101_놀람경계_실험카드.md")
RESULTS = Path("glim3_157_frozen101_surprise_boundary_results.json")
CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
MEMBERS = {"sxml": "SXML2502512312.json", "nxml": "NXML2502512313.json"}
MAX_CHARS = 256
BATCH_SIZE = 64
SUPPORTS = (4, 8, 16, 32)
RATIOS = ((1, 2), (2, 3), (3, 4), (4, 5), (9, 10))
SHUFFLE_SEEDS = tuple(157_100 + index for index in range(16))
COUNT_LIMIT = 65535


@dataclass(frozen=True)
class SentenceRecord:
    corpus: str
    document_id: str
    sentence_id: str
    split: str
    text: str
    word_ends: tuple[int, ...]
    word_forms: tuple[str, ...]
    labels: tuple[int, ...]


@dataclass(frozen=True)
class BoundaryRow:
    corpus: str
    document_id: str
    sentence_id: str
    split: str
    word: str
    predicate: str
    label: int
    suffix1: bytes
    suffix2: bytes
    length_bucket: int
    position_bucket: int
    coda_bucket: int
    nll_bucket: int
    delta_bucket: int
    margin_bucket: int
    flip_bucket: int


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


def wilson(success: int, total: int) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = success / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return center - radius, center + radius


def predicate_word_ids(sentence: dict[str, Any]) -> set[int]:
    output = set()
    for srl in sentence.get("SRL", []):
        try:
            output.add(int(srl.get("predicate", {}).get("word_id", -1)))
        except (TypeError, ValueError):
            continue
    output.discard(-1)
    return output


def build_sentence_records() -> tuple[list[SentenceRecord], dict[str, Any]]:
    records = []
    audit: dict[str, dict[str, int]] = {}
    with zipfile.ZipFile(g138.CORPUS_ZIP) as archive:
        for corpus, member in MEMBERS.items():
            with archive.open(member) as handle:
                data = json.load(handle)
            counters = defaultdict(int)
            for document in data.get("document", []):
                document_id = str(document.get("id", ""))
                split = g151.split_for_document(document_id)
                for sentence in document.get("sentence", []):
                    counters["sentences"] += 1
                    words = sentence.get("word", [])
                    if not words:
                        counters["empty"] += 1
                        continue
                    pieces = [str(word.get("form", "")) for word in words]
                    text_parts = []
                    ends = []
                    cursor = 0
                    for index, piece in enumerate(pieces):
                        if index:
                            text_parts.append(" ")
                            cursor += 1
                        text_parts.append(piece)
                        cursor += len(piece)
                        ends.append(cursor - 1)
                    text_parts.append("\n")
                    text = "".join(text_parts)
                    if len(text) > MAX_CHARS or len(text) < 2:
                        counters["length_excluded"] += 1
                        continue
                    gold = predicate_word_ids(sentence)
                    ids = [int(word.get("id", -1)) for word in words]
                    labels = tuple(int(word_id in gold) for word_id in ids)
                    counters["kept"] += 1
                    counters["words"] += len(words)
                    counters["positive_words"] += sum(labels)
                    records.append(
                        SentenceRecord(
                            corpus=corpus,
                            document_id=document_id,
                            sentence_id=str(sentence.get("id", "")),
                            split=split,
                            text=text,
                            word_ends=tuple(ends),
                            word_forms=tuple(pieces),
                            labels=labels,
                        )
                    )
            audit[corpus] = dict(counters)
    return records, audit


def load_model() -> tuple[Any, dict[str, int]]:
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    frame_table = payload["model_state"]["frame_table"]
    model = g101.GLIMBitWordLM(frame_table)
    layers = [
        g101.MaskedXNORRelationLayer101(model.dim)
        for _ in range(model.n_layers - 1)
    ]
    final = g101.RoleSemanticAssemblyLayer101(model.dim)
    final.assembly_scale = g101.ASSEMBLY_FINAL_SCALE_101
    layers.append(final)
    model.context_layers = torch.nn.ModuleList(layers)
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(g101.DEVICE).eval().requires_grad_(False)
    return model, payload["char2idx"]


def last_hangul(text: str, count: int) -> str:
    hangul = g153.hangul_only(text)
    return hangul[-count:] if hangul else ""


def final_coda_bucket(word: str) -> int:
    ending = last_hangul(word, 1)
    if not ending:
        return 0
    value = ord(ending[-1]) - 0xAC00
    return value % 28 if 0 <= value < 11172 else 0


def q_nll(value: float) -> int:
    return min(15, max(0, int(value * 2.0)))


def q_delta(value: float) -> int:
    return min(4, max(-4, int(round(value * 2.0))))


def q_margin(value: float) -> int:
    return min(7, max(0, int(value * 2.0)))


def q_flip(value: float) -> int:
    return min(7, max(0, int(value * 8.0)))


def extract_rows(
    records: list[SentenceRecord], model: Any, char2idx: dict[str, int]
) -> tuple[list[BoundaryRow], dict[str, Any]]:
    rows: list[BoundaryRow] = []
    oov = 0
    tokens = 0
    ordered = sorted(records, key=lambda row: (len(row.text), row.sentence_id))
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for start in range(0, len(ordered), BATCH_SIZE):
        batch = ordered[start : start + BATCH_SIZE]
        width = max(len(row.text) for row in batch)
        ids = torch.zeros((len(batch), width), dtype=torch.long)
        lengths = []
        for batch_index, record in enumerate(batch):
            encoded = [char2idx.get(char, 0) for char in record.text]
            oov += sum(token == 0 for token in encoded)
            tokens += len(encoded)
            ids[batch_index, : len(encoded)] = torch.tensor(encoded)
            lengths.append(len(encoded))
        ids = ids.to(g101.DEVICE)
        with torch.inference_mode(), torch.autocast(
            device_type=g101.DEVICE.type,
            dtype=amp_dtype,
            enabled=g101.DEVICE.type == "cuda",
        ):
            logits, states = model(ids, return_states=True)
        logits = logits.float()
        states = states.float()
        for batch_index, record in enumerate(batch):
            length = lengths[batch_index]
            local_logits = logits[batch_index, :length]
            local_states = states[batch_index, :length]
            target_ids = ids[batch_index, :length]
            nll = torch.zeros(length, device=local_logits.device)
            if length > 1:
                previous = local_logits[:-1]
                targets = target_ids[1:]
                nll[1:] = torch.logsumexp(previous, dim=-1) - previous.gather(
                    1, targets.unsqueeze(1)
                ).squeeze(1)
            top2 = torch.topk(local_logits, 2, dim=-1).values
            margins = top2[:, 0] - top2[:, 1]
            flips = torch.zeros(length, device=local_logits.device)
            if length > 1:
                flips[1:] = (
                    (local_states[1:] >= 0) != (local_states[:-1] >= 0)
                ).float().mean(dim=-1)
            nll_cpu = nll.cpu().numpy()
            margins_cpu = margins.cpu().numpy()
            flips_cpu = flips.cpu().numpy()
            for word_index, (word, end, label) in enumerate(
                zip(record.word_forms, record.word_ends, record.labels)
            ):
                if end <= 0 or end >= length:
                    continue
                left = max(1, end - 4)
                history = float(np.mean(nll_cpu[left:end])) if end > left else 0.0
                current_nll = float(nll_cpu[end])
                suffix1_text = last_hangul(word, 1)
                suffix2_text = last_hangul(word, 2)
                suffix1 = g137.word_address(suffix1_text) if suffix1_text else b""
                suffix2 = g137.word_address(suffix2_text) if suffix2_text else b""
                predicate = g153.hangul_only(word) if label else ""
                rows.append(
                    BoundaryRow(
                        corpus=record.corpus,
                        document_id=record.document_id,
                        sentence_id=record.sentence_id,
                        split=record.split,
                        word=word,
                        predicate=predicate,
                        label=label,
                        suffix1=suffix1,
                        suffix2=suffix2,
                        length_bucket=min(7, len(g153.hangul_only(word))),
                        position_bucket=min(7, word_index * 8 // max(len(record.word_forms), 1)),
                        coda_bucket=final_coda_bucket(word),
                        nll_bucket=q_nll(current_nll),
                        delta_bucket=q_delta(current_nll - history),
                        margin_bucket=q_margin(float(margins_cpu[end])),
                        flip_bucket=q_flip(float(flips_cpu[end])),
                    )
                )
        if (start // BATCH_SIZE + 1) % 100 == 0:
            print(f"[157-FEATURES] sentences={min(start + BATCH_SIZE, len(ordered)):,}/{len(ordered):,}")
    return rows, {
        "sentences": len(records),
        "tokens": tokens,
        "oov": oov,
        "oov_rate": oov / tokens if tokens else 0.0,
        "rows": len(rows),
        "positives": sum(row.label for row in rows),
    }


def keys(row: BoundaryRow, surprise: bool, unicode_key: bool = False) -> list[tuple[Any, ...]]:
    suffix1: Any = last_hangul(row.word, 1) if unicode_key else row.suffix1
    suffix2: Any = last_hangul(row.word, 2) if unicode_key else row.suffix2
    structure = [
        ("구조전체", suffix2, row.length_bucket, row.position_bucket, row.coda_bucket),
        ("두끝", suffix2, row.length_bucket),
        ("한끝", suffix1, row.length_bucket),
        ("꼴", row.coda_bucket, row.length_bucket, row.position_bucket),
    ]
    if not surprise:
        return structure
    return [
        (
            "놀람전체", suffix2, row.length_bucket, row.position_bucket,
            row.nll_bucket, row.delta_bucket, row.margin_bucket, row.flip_bucket,
        ),
        (
            "끝놀람", suffix1, row.nll_bucket, row.delta_bucket,
            row.margin_bucket, row.flip_bucket,
        ),
        (
            "놀람", row.nll_bucket, row.delta_bucket,
            row.margin_bucket, row.flip_bucket,
        ),
        *structure,
    ]


def train_ledger(
    rows: list[BoundaryRow], surprise: bool, labels: list[int] | None = None
) -> dict[tuple[Any, ...], np.ndarray]:
    ledger: dict[tuple[Any, ...], np.ndarray] = {}
    for index, row in enumerate(rows):
        label = row.label if labels is None else labels[index]
        for key in keys(row, surprise):
            counts = ledger.setdefault(key, np.zeros(2, dtype=np.uint16))
            if counts[label] < COUNT_LIMIT:
                counts[label] += 1
    return ledger


def probability(
    row: BoundaryRow,
    ledger: dict[tuple[Any, ...], np.ndarray],
    support: int,
    surprise: bool,
    unicode_key: bool = False,
) -> tuple[int, int]:
    for key in keys(row, surprise, unicode_key=unicode_key):
        counts = ledger.get(key)
        if counts is None:
            continue
        total = int(counts.astype(np.uint64).sum())
        if total >= support:
            return int(counts[1]) + 1, total + 2
    return 0, 1


def predict(
    rows: list[BoundaryRow], ledger: dict[tuple[Any, ...], np.ndarray],
    support: int, ratio: tuple[int, int], surprise: bool,
    unicode_key: bool = False,
) -> list[int]:
    threshold_num, threshold_den = ratio
    output = []
    for row in rows:
        numerator, denominator = probability(
            row, ledger, support, surprise, unicode_key=unicode_key
        )
        output.append(int(numerator * threshold_den >= threshold_num * denominator))
    return output


def score(rows: list[BoundaryRow], predictions: list[int]) -> dict[str, Any]:
    tp = sum(row.label == 1 and pred == 1 for row, pred in zip(rows, predictions))
    fp = sum(row.label == 0 and pred == 1 for row, pred in zip(rows, predictions))
    fn = sum(row.label == 1 and pred == 0 for row, pred in zip(rows, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    low, high = wilson(tp, tp + fp)
    return {
        "rows": len(rows), "positives": tp + fn, "predicted": tp + fp,
        "tp": tp, "fp": fp, "fn": fn, "precision": precision,
        "recall": recall, "f1": f1, "wilson95": [low, high],
    }


def choose_config(
    rows: list[BoundaryRow], ledger: dict[tuple[Any, ...], np.ndarray], surprise: bool
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    candidates = []
    for support in SUPPORTS:
        for ratio in RATIOS:
            metrics = score(rows, predict(rows, ledger, support, ratio, surprise))
            candidates.append({"support": support, "ratio": list(ratio), "metrics": metrics})
    eligible = [
        row for row in candidates
        if row["metrics"]["precision"] >= 0.90
        and row["metrics"]["wilson95"][0] >= 0.85
    ]
    pool = eligible if eligible else candidates
    chosen = max(
        pool,
        key=lambda row: (
            row["metrics"]["recall"] if eligible else row["metrics"]["f1"],
            row["metrics"]["precision"],
            -row["support"],
        ),
    )
    return chosen, candidates


def shuffled_labels(rows: list[BoundaryRow], seed: int) -> list[int]:
    rng = random.Random(seed)
    buckets: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        buckets[(row.corpus, row.length_bucket, row.position_bucket)].append(index)
    labels = [row.label for row in rows]
    for indices in buckets.values():
        values = [labels[index] for index in indices]
        rng.shuffle(values)
        for index, value in zip(indices, values):
            labels[index] = value
    return labels


def storage(ledger: dict[tuple[Any, ...], np.ndarray]) -> dict[str, int]:
    key_bytes = sum(len(repr(key).encode("utf-8")) for key in ledger)
    cell_bytes = sum(value.nbytes for value in ledger.values())
    return {
        "keys": len(ledger),
        "logical_bytes": key_bytes + cell_bytes,
        "saturated_cells": sum(int((value == COUNT_LIMIT).sum()) for value in ledger.values()),
    }


def main() -> None:
    records, corpus_audit = build_sentence_records()
    model, char2idx = load_model()
    state_before = hashlib.sha256(
        b"".join(
            tensor.detach().cpu().contiguous().numpy().tobytes()
            for tensor in model.state_dict().values()
        )
    ).hexdigest()
    rows, feature_audit = extract_rows(records, model, char2idx)
    state_after = hashlib.sha256(
        b"".join(
            tensor.detach().cpu().contiguous().numpy().tobytes()
            for tensor in model.state_dict().values()
        )
    ).hexdigest()

    address_to_suffix: dict[bytes, str] = {}
    address_collisions = 0
    inverse_mismatches = 0
    for row in rows:
        for count, address in ((1, row.suffix1), (2, row.suffix2)):
            suffix = last_hangul(row.word, count)
            if not suffix:
                continue
            previous = address_to_suffix.setdefault(address, suffix)
            address_collisions += int(previous != suffix)
            inverse_mismatches += int(g137.restore_word(address) != suffix)

    train = [row for row in rows if row.split == "train"]
    dev = [row for row in rows if row.split == "dev"]
    tests = {
        corpus: [row for row in rows if row.split == "test" and row.corpus == corpus]
        for corpus in MEMBERS
    }
    train_predicates = {row.predicate for row in train if row.label and row.predicate}
    ledgers = {
        "원문구조": train_ledger(train, surprise=False),
        "놀람급변": train_ledger(train, surprise=True),
    }
    chosen = {}
    calibration = {}
    evaluations = {}
    unseen = {}
    unicode_mismatches = 0
    for arm, surprise in (("원문구조", False), ("놀람급변", True)):
        chosen[arm], calibration[arm] = choose_config(dev, ledgers[arm], surprise)
        support = chosen[arm]["support"]
        ratio = tuple(chosen[arm]["ratio"])
        evaluations[arm] = {}
        unseen[arm] = {}
        for corpus, test_rows in tests.items():
            predictions = predict(test_rows, ledgers[arm], support, ratio, surprise)
            evaluations[arm][corpus] = score(test_rows, predictions)
            unseen_rows = [
                row for row in test_rows if row.label and row.predicate not in train_predicates
            ]
            unseen_predictions = predict(
                unseen_rows, ledgers[arm], support, ratio, surprise
            )
            unseen[arm][corpus] = score(unseen_rows, unseen_predictions)
            # exact GLIM suffix address is a bijective payload key. Build the
            # matched Unicode ledger separately and require identical decisions.
            unicode_counts: dict[tuple[Any, ...], np.ndarray] = {}
            for row in train:
                for key in keys(row, surprise, unicode_key=True):
                    counts = unicode_counts.setdefault(key, np.zeros(2, dtype=np.uint16))
                    if counts[row.label] < COUNT_LIMIT:
                        counts[row.label] += 1
            unicode_predictions = predict(
                test_rows, unicode_counts, support, ratio, surprise, unicode_key=True
            )
            unicode_mismatches += sum(a != b for a, b in zip(predictions, unicode_predictions))

    selected_surprise = chosen["놀람급변"]
    surprise_support = selected_surprise["support"]
    surprise_ratio = tuple(selected_surprise["ratio"])
    controls = []
    for seed in SHUFFLE_SEEDS:
        labels = shuffled_labels(train, seed)
        ledger = train_ledger(train, surprise=True, labels=labels)
        controls.append(
            {
                "seed": seed,
                "sxml": score(
                    tests["sxml"],
                    predict(tests["sxml"], ledger, surprise_support, surprise_ratio, True),
                ),
                "nxml": score(
                    tests["nxml"],
                    predict(tests["nxml"], ledger, surprise_support, surprise_ratio, True),
                ),
            }
        )
    control_p95 = {
        corpus: float(np.percentile([row[corpus]["f1"] for row in controls], 95))
        for corpus in MEMBERS
    }

    per_corpus_gates = {}
    for corpus in MEMBERS:
        base = evaluations["원문구조"][corpus]
        learned = evaluations["놀람급변"][corpus]
        base_unseen = unseen["원문구조"][corpus]
        learned_unseen = unseen["놀람급변"][corpus]
        per_corpus_gates[corpus] = {
            "sample": learned["positives"] >= 500,
            "precision_90": learned["precision"] >= 0.90,
            "wilson_low_85": learned["wilson95"][0] >= 0.85,
            "recall_50": learned["recall"] >= 0.50,
            "f1_over_structure_5pp": learned["f1"] - base["f1"] >= 0.05,
            "f1_over_shuffle_p95_10pp": learned["f1"] - control_p95[corpus] >= 0.10,
            "unseen_not_worse": learned_unseen["f1"] >= base_unseen["f1"],
        }
    total_storage = sum(storage(ledger)["logical_bytes"] for ledger in ledgers.values())
    integrity = {
        "model_state_hash_match": state_before == state_after,
        "address_collisions": address_collisions,
        "inverse_mismatches": inverse_mismatches,
        "unicode_prediction_mismatches": unicode_mismatches,
        "test_updates": 0,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "float_parameter_updates": 0,
    }
    gates = {
        "G1_양쪽자료_개별문턱": all(
            all(values.values()) for values in per_corpus_gates.values()
        ),
        "G2_본체_주소_시험무결성": state_before == state_after
        and address_collisions == 0
        and inverse_mismatches == 0
        and unicode_mismatches == 0,
        "G3_국소장부4MiB": total_storage <= 4 * 1024 * 1024,
        "G4_새역전파없음": True,
    }
    passed = all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "question": "동결 101 놀람급변이 exact 접미주소 구조대조군 너머 술어경계를 구분하는가?",
        "status": "동결_BP몸통_위_국소무역전파출력학습_독립재현아님",
        "provenance": {
            "corpus_zip_sha256": sha256_file(g138.CORPUS_ZIP),
            "checkpoint_sha256": sha256_file(CHECKPOINT),
            "card_sha256": sha256_file(CARD),
            "source_sha256": sha256_file(Path(__file__)),
        },
        "corpus_audit": corpus_audit,
        "feature_audit": feature_audit,
        "learning_contract": {
            "body": "frozen_GLiM3_101_pretrained_with_global_BP_and_float_STE",
            "new_values": "two_uint16_saturating_nonboundary_boundary_counts",
            "new_backward_calls": 0,
            "new_optimizer_steps": 0,
            "exact_address_similarity": False,
            "packed_xnor_executed": 0,
        },
        "chosen": chosen,
        "calibration": calibration,
        "evaluations": evaluations,
        "unseen_predicates": unseen,
        "shuffled_controls": {"runs": controls, "p95_f1": control_p95},
        "storage": {arm: storage(ledger) for arm, ledger in ledgers.items()},
        "total_logical_storage": total_storage,
        "integrity": integrity,
        "per_corpus_gates": per_corpus_gates,
        "gates": gates,
        "verdict": (
            "GLIM3_157_FROZEN101_SURPRISE_BOUNDARY_PASS"
            if passed else
            "GLIM3_157_SURPRISE_BOUNDARY_FAIL__STOP_SURPRISE_BOUNDARY_FAMILY"
        ),
        "claim_boundary": "동결 BP/float-STE 101 위 국소 uint16 술어경계 출력학습만 판정한다. 역할결속, 생성, BPC, 처음부터 no-BP, packed-XNOR은 아니다.",
    }
    atomic_json(result, RESULTS)
    for corpus in MEMBERS:
        base = evaluations["원문구조"][corpus]
        learned = evaluations["놀람급변"][corpus]
        print(
            f"[{corpus}] base_p/r/f1={base['precision']:.4f}/{base['recall']:.4f}/{base['f1']:.4f} "
            f"surprise={learned['precision']:.4f}/{learned['recall']:.4f}/{learned['f1']:.4f} "
            f"shuffle_p95={control_p95[corpus]:.4f}"
        )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
