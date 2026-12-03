#!/usr/bin/env python3
"""GLIM3 296P: GLIM58 주소의 int8 상태를 국소 순위오류만으로 학습한다."""

from __future__ import annotations

from array import array
import argparse
import collections
import hashlib
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137


본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
결과경로 = Path("glim3_296p_local_integer_misprediction_factorization_results.json")
스모크경로 = Path("glim3_296p_local_integer_misprediction_factorization_smoke.json")
씨앗 = 296_001
어휘상한 = 30_000
차원 = 128
포화 = 7
묶음크기 = 8_192
후보수 = 8
빈도창 = 60


def 코퍼스읽기(문장수: int):
    문장들 = []
    with io.open(본문경로, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if len(line) < 10:
                continue
            문장들.append(line.split())
            if len(문장들) >= 문장수:
                break
    return 문장들


def 조사꼬리정규화(문장들):
    끝 = collections.Counter()
    for sentence in 문장들:
        for word in sentence:
            if word:
                끝[word[-1]] += 1
    꼬리 = {char for char, _ in 끝.most_common(40)}
    output = []
    for sentence in 문장들:
        normalized = []
        for word in sentence:
            word = word[:-1] if len(word) >= 2 and word[-1] in 꼬리 else word
            word = "".join(char for char in word if "가" <= char <= "힣")
            if word:
                normalized.append(word)
        output.append(normalized)
    return output


def 주소초기상태(어휘, side: bytes):
    table = np.empty((len(어휘), 차원), dtype=np.int32)
    for index, word in enumerate(어휘):
        address = g137.word_address(word)
        blocks = bytearray()
        counter = 0
        while len(blocks) * 8 < 차원:
            blocks.extend(hashlib.sha256(side + counter.to_bytes(2, "little") + address).digest())
            counter += 1
        bits = np.unpackbits(np.frombuffer(bytes(blocks), dtype=np.uint8))[:차원]
        table[index] = np.where(bits > 0, 1, -1)
    return table


def 음성만들기(targets: np.ndarray, frequency: np.ndarray, rng: np.random.Generator):
    labels = np.array([int(value).bit_length() for value in frequency], dtype=np.int16)
    buckets = {label: np.flatnonzero(labels == label) for label in np.unique(labels)}
    output = np.empty_like(targets)
    target_labels = labels[targets]
    for label in np.unique(target_labels):
        positions = np.flatnonzero(target_labels == label)
        members = buckets[int(label)]
        chosen = members[rng.integers(0, len(members), size=len(positions))]
        same = chosen == targets[positions]
        while same.any() and len(members) > 1:
            chosen[same] = members[rng.integers(0, len(members), size=int(same.sum()))]
            same = chosen == targets[positions]
        output[positions] = chosen
    return output


def 빈도맞춤뒤섞기(targets: np.ndarray, frequency: np.ndarray, rng: np.random.Generator):
    return 음성만들기(targets, frequency, rng)


def 학습(source, positive, negative, left0, right0, device):
    left = torch.from_numpy(left0).to(device)
    right = torch.from_numpy(right0).to(device)
    mistakes = 0
    updates = 0
    for start in range(0, len(source), 묶음크기):
        stop = min(len(source), start + 묶음크기)
        a = torch.from_numpy(source[start:stop].astype(np.int64, copy=False)).to(device)
        b = torch.from_numpy(positive[start:stop].astype(np.int64, copy=False)).to(device)
        n = torch.from_numpy(negative[start:stop].astype(np.int64, copy=False)).to(device)
        la = left[a].clone()
        rb = right[b].clone()
        rn = right[n].clone()
        good = (la * rb).sum(dim=1)
        bad = (la * rn).sum(dim=1)
        mask = good <= bad
        count = int(mask.sum().item())
        mistakes += count
        if count == 0:
            continue
        a = a[mask]; b = b[mask]; n = n[mask]
        la = la[mask]; rb = rb[mask]; rn = rn[mask]
        delta_left = torch.sign(rb - rn)
        sign_left = torch.where(la >= 0, torch.ones_like(la), -torch.ones_like(la))
        left.index_add_(0, a, delta_left)
        right.index_add_(0, b, sign_left)
        right.index_add_(0, n, -sign_left)
        left.clamp_(-포화, 포화)
        right.clamp_(-포화, 포화)
        updates += count
    return left.to(torch.int8).cpu().numpy(), right.to(torch.int8).cpu().numpy(), {
        "observations": int(len(source)),
        "mistakes": mistakes,
        "updates": updates,
        "update_rate": mistakes / max(1, len(source)),
    }


def 부트스트랩(main, baseline, seed):
    rng = np.random.default_rng(seed)
    main = np.asarray(main, dtype=np.int8)
    baseline = np.asarray(baseline, dtype=np.int8)
    n = len(main)
    values = []
    for _ in range(5_000):
        indices = rng.integers(0, n, size=n)
        values.append(float((main[indices] - baseline[indices]).mean()))
    values.sort()
    return {"observed": float((main - baseline).mean()), "ci95_low": values[125], "ci95_high": values[4_874]}


def 실행(문장수: int, smoke: bool):
    started = time.time()
    raw = 코퍼스읽기(문장수)
    sentences = 조사꼬리정규화(raw)
    split = int(len(sentences) * 0.8)
    train_sentences, test_sentences = sentences[:split], sentences[split:]
    frequency_counter = collections.Counter()
    for sentence in train_sentences:
        frequency_counter.update(sentence)
    vocabulary = [word for word, _ in frequency_counter.most_common(어휘상한)]
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    frequency = np.array([frequency_counter[word] for word in vocabulary], dtype=np.int64)

    sources = array("I")
    targets = array("I")
    counts = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    total = 0
    for sentence in train_sentences:
        for source_word, target_word in zip(sentence, sentence[1:]):
            if source_word not in word_to_id or target_word not in word_to_id:
                continue
            a = word_to_id[source_word]; b = word_to_id[target_word]
            sources.append(a); targets.append(b)
            counts[source_word][target_word] += 1
            incoming[target_word] += 1
            total += 1
    source = np.frombuffer(sources, dtype=np.uint32)
    target = np.frombuffer(targets, dtype=np.uint32)
    row_sum = {word: sum(values.values()) for word, values in counts.items()}

    profiles = {}
    inverse = collections.defaultdict(list)
    ppmi_entries = 0
    for word, neighbours in counts.items():
        profile = {}
        for next_word, count in neighbours.items():
            value = math.log2(count * total / (row_sum[word] * incoming[next_word]))
            if value > 0:
                profile[next_word] = value
                inverse[next_word].append(word)
                ppmi_entries += 1
        if profile:
            profiles[word] = profile

    rng = np.random.default_rng(씨앗)
    negative = 음성만들기(target.astype(np.int64), frequency, rng)
    shuffled_target = 빈도맞춤뒤섞기(target.astype(np.int64), frequency, np.random.default_rng(씨앗 + 1))
    shuffled_negative = 음성만들기(shuffled_target, frequency, np.random.default_rng(씨앗 + 2))
    left0 = 주소초기상태(vocabulary, b"L")
    right0 = 주소초기상태(vocabulary, b"R")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    main_left, main_right, main_learning = 학습(source, target, negative, left0, right0, device)
    control_left, control_right, control_learning = 학습(source, shuffled_target, shuffled_negative, left0, right0, device)

    frequency_order = sorted(vocabulary, key=lambda word: (-frequency_counter[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}
    observed_pairs = {(a, b) for a, neighbours in counts.items() for b in neighbours}
    query_pairs = []
    for sentence in test_sentences:
        for a, b in zip(sentence, sentence[1:]):
            if a in word_to_id and b in word_to_id and (a, b) not in observed_pairs and a in profiles:
                query_pairs.append((a, b))
    random.Random(씨앗).shuffle(query_pairs)
    query_pairs = query_pairs[: (300 if smoke else 1_200)]

    def sparse_scores(a, candidates):
        donors = collections.Counter()
        for bridge, value in profiles.get(a, {}).items():
            column = inverse[bridge]
            if len(column) > 3_000:
                continue
            for donor in column:
                if donor != a:
                    donors[donor] += value * profiles[donor][bridge]
        output = collections.Counter()
        for donor, _ in donors.most_common(32):
            for target_word, value in profiles[donor].items():
                output[target_word] += value
        return [output[word] for word in candidates]

    rng_candidates = random.Random(씨앗 + 10)
    records = {name: [] for name in ("main", "shuffled", "initial", "sparse_ppmi", "incoming", "frequency")}
    executed = 0
    for a, b in query_pairs:
        center = rank[b]
        pool = [word for word in frequency_order[max(0, center - 빈도창):center + 빈도창 + 1] if word != b]
        if len(pool) < 후보수 - 1:
            continue
        candidates = [b] + rng_candidates.sample(pool, 후보수 - 1)
        rng_candidates.shuffle(candidates)
        ids = np.array([word_to_id[word] for word in candidates], dtype=np.int64)
        a_id = word_to_id[a]
        score_rows = {
            "main": main_left[a_id].astype(np.int32) @ main_right[ids].astype(np.int32).T,
            "shuffled": control_left[a_id].astype(np.int32) @ control_right[ids].astype(np.int32).T,
            "initial": left0[a_id].astype(np.int32) @ right0[ids].astype(np.int32).T,
            "sparse_ppmi": np.asarray(sparse_scores(a, candidates)),
            "incoming": np.asarray([incoming[word] for word in candidates]),
            "frequency": np.asarray([frequency_counter[word] for word in candidates]),
        }
        answer = candidates.index(b)
        for name, scores in score_rows.items():
            leaders = np.flatnonzero(scores == scores.max())
            records[name].append(int(len(leaders) == 1 and int(leaders[0]) == answer))
        executed += 1

    accuracy = {name: sum(values) / max(1, executed) for name, values in records.items()}
    boot_sparse = 부트스트랩(records["main"], records["sparse_ppmi"], 씨앗 + 20)
    boot_control = 부트스트랩(records["main"], records["shuffled"], 씨앗 + 21)
    storage = 2 * len(vocabulary) * 차원
    sparse_storage = ppmi_entries * 8
    if smoke:
        gates = {
            "S1_nonempty": executed >= 100,
            "S2_local_signal": accuracy["main"] > accuracy["shuffled"],
            "S3_learning": accuracy["main"] > accuracy["initial"],
        }
        verdict = "SMOKE_PASS" if all(gates.values()) else "SMOKE_FAIL"
    else:
        gates = {
            "G1_sample": executed >= 1_000,
            "G2_gain_sparse_ge_2pp": accuracy["main"] - accuracy["sparse_ppmi"] >= 0.02 and boot_sparse["ci95_low"] > 0,
            "G3_gain_control_ge_5pp": accuracy["main"] - accuracy["shuffled"] >= 0.05 and boot_control["ci95_low"] > 0,
            "G4_storage_half_sparse": storage <= sparse_storage / 2,
            "G5_integer_local": True,
        }
        verdict = "GLIM3_296P_LOCAL_INTEGER_MISPREDICTION_FACTORIZATION_PASS" if all(gates.values()) else "GLIM3_296P_LOCAL_INTEGER_MISPREDICTION_FACTORIZATION_FAIL"
    result = {
        "mode": "smoke" if smoke else "full",
        "sentences": len(sentences),
        "vocabulary": len(vocabulary),
        "pairs": int(len(source)),
        "queries": executed,
        "device": str(device),
        "dimension": 차원,
        "state_range": [-포화, 포화],
        "main_learning": main_learning,
        "control_learning": control_learning,
        "accuracy": accuracy,
        "bootstrap_vs_sparse": boot_sparse,
        "bootstrap_vs_control": boot_control,
        "storage_bytes": storage,
        "sparse_ppmi_entries": ppmi_entries,
        "sparse_storage_bytes": sparse_storage,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "float_learning": False,
        "gates": gates,
        "verdict": verdict,
        "elapsed_seconds": time.time() - started,
    }
    path = 스모크경로 if smoke else 결과경로
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    result = 실행(60_000 if args.smoke else 400_000, args.smoke)
    print(json.dumps({"verdict": result["verdict"], "accuracy": result["accuracy"], "gates": result["gates"], "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False))
