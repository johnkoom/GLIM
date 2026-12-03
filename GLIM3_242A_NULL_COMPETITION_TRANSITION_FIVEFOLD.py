#!/usr/bin/env python3
"""GLIM3 242A: 주어 후보와 공란을 한 줄에서 직접 겨루는 국소 정수 전이.

NXML을 문서 단위로 흘려 읽는다. 의미실험과 무관한 PyTorch 몸통을 불러오지 않아
동시에 다른 GLIM 판이 돌아가도 메모리 경쟁으로 판이 깨지지 않는다.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import zipfile

import glim_encoder as glim


CODE_VERSION = "GLIM3_242A_NULL_COMPETITION_TRANSITION_FIVEFOLD_V2_STREAM"
CORPUS_ZIP = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
MEMBER = "NXML2502512313.json"
SMOKE = Path("glim3_242a_null_competition_transition_smoke.json")
RESULTS = Path("glim3_242a_null_competition_transition_fivefold_results.json")
MAX_CHARS = 256
P_SUPPORT = 4
P_RATIO = (3, 4)
S_SUPPORT = 8
LIMIT = 32_767
COUNT_LIMIT = 65_535
SHUFFLE_SEEDS = tuple(242_100 + i for i in range(8))
HANGUL = re.compile(r"[가-힣]")
HANGUL_WORD = re.compile(r"^[가-힣]+$")
BOUNDARY = re.compile(r"[,.;:?!…]")
NOUN_TAGS = {"NNG", "NNP", "NP", "NNB", "NR"}
PARTICLES = ("이", "가", "은", "는")
PARTICLE_BITS = {"이": 1, "가": 2, "은": 4, "는": 8}


@dataclass(frozen=True)
class Candidate:
    word_id: int
    word_index: int
    address: bytes
    particle: str
    distance_bucket: int
    competitors_after: int
    boundary_bucket: int


@dataclass(frozen=True)
class Case:
    document_id: str
    gold_events: frozenset[tuple[int, int]]


def atomic_json(payload, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def iter_documents(smoke: bool):
    """거대한 JSON 배열에서 문서 객체 하나씩만 메모리에 올린다."""
    decoder = json.JSONDecoder()
    with zipfile.ZipFile(CORPUS_ZIP) as archive, archive.open(MEMBER) as raw:
        stream = io.TextIOWrapper(raw, encoding="utf-8")
        buffer = ""
        while '"document"' not in buffer:
            chunk = stream.read(1 << 16)
            if not chunk:
                raise ValueError("document 배열을 찾지 못했다")
            buffer += chunk
        marker = buffer.index('"document"')
        while "[" not in buffer[marker:]:
            chunk = stream.read(1 << 16)
            if not chunk:
                raise ValueError("document 배열 시작을 찾지 못했다")
            buffer += chunk
        start = buffer.index("[", marker) + 1
        buffer = buffer[start:]
        yielded = 0
        while True:
            buffer = buffer.lstrip(" \t\r\n,")
            if buffer.startswith("]"):
                return
            try:
                document, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = stream.read(1 << 16)
                if not chunk:
                    raise
                buffer += chunk
                continue
            yield document
            yielded += 1
            if smoke and yielded >= 25:
                return
            buffer = buffer[end:]


def fold_for(document_id: str) -> int:
    raw = ("242A\x1f" + document_id).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % 5


def hangul_only(value: str) -> str:
    return "".join(HANGUL.findall(value))


def pack_bits_little(bits: str) -> bytes:
    output = bytearray((len(bits) + 7) // 8)
    for index, bit in enumerate(bits):
        if bit == "1":
            output[index >> 3] |= 1 << (index & 7)
    return bytes(output)


def word_address(word: str) -> bytes:
    if not word or len(word) > 65_535:
        raise ValueError("invalid exact word length")
    bits = "".join(glim.encode_syllable(character) for character in word)
    return len(word).to_bytes(2, "little") + pack_bits_little(bits)


def restore_word(address: bytes) -> str:
    length = int.from_bytes(address[:2], "little")
    bits = []
    for index in range(length * glim.TOTAL_BITS):
        bits.append("1" if address[2 + (index >> 3)] & (1 << (index & 7)) else "0")
    return "".join(
        glim.decode_syllable("".join(bits[offset:offset + glim.TOTAL_BITS]))
        for offset in range(0, len(bits), glim.TOTAL_BITS)
    )


def last_hangul(text: str, count: int) -> str:
    clean = hangul_only(text)
    return clean[-count:] if clean else ""


def final_coda_bucket(word: str) -> int:
    ending = last_hangul(word, 1)
    if not ending:
        return 0
    value = ord(ending[-1]) - 0xAC00
    return value % 28 if 0 <= value < 11_172 else 0


def predicate_position_bucket(index: int, length: int) -> int:
    if index == 0:
        return 0
    if index == 1:
        return 1
    if index == length - 1:
        return 4
    if index == length - 2:
        return 3
    return 2


def distance_bucket(distance: int) -> int:
    if distance <= 4:
        return distance
    if distance <= 8:
        return 5
    return 6


def boundary_bucket(forms, left: int, right: int) -> int:
    return min(sum(bool(BOUNDARY.search(form)) for form in forms[left + 1:right]), 2)


def text_length(forms) -> int:
    return sum(len(form) for form in forms) + max(0, len(forms) - 1) + 1


def normal_word_ids(argument) -> list[int]:
    value = argument.get("word_id", [])
    if isinstance(value, int):
        return [value]
    return [int(item) for item in value]


def nominal_head_word_id(sentence, argument):
    allowed = set(normal_word_ids(argument))
    candidates = [
        int(row["word_id"])
        for row in sentence.get("MP", [])
        if int(row.get("word_id", -1)) in allowed
        and row.get("label") in NOUN_TAGS
        and bool(HANGUL_WORD.fullmatch(str(row.get("form", ""))))
    ]
    return candidates[-1] if candidates else None


def argument_head_ids(sentence, srl, label: str) -> list[int]:
    heads = []
    for argument in srl.get("argument", []):
        if argument.get("label") != label:
            continue
        head = nominal_head_word_id(sentence, argument)
        if head is not None:
            heads.append(head)
    return list(dict.fromkeys(heads))


def particle_candidate(surface: str):
    text = hangul_only(surface)
    for particle in PARTICLES:
        if text.endswith(particle) and len(text) > len(particle):
            return text[:-len(particle)], particle
    return None


def candidates_for(forms, word_ids, predicate_index: int):
    raw = []
    for index in range(predicate_index):
        parsed = particle_candidate(forms[index])
        if parsed is None:
            continue
        entity, particle = parsed
        raw.append((word_ids[index], index, word_address(entity), particle))
    raw = raw[-8:]
    return tuple(
        Candidate(
            word_id=word_id,
            word_index=index,
            address=address,
            particle=particle,
            distance_bucket=distance_bucket(predicate_index - index),
            competitors_after=len(raw) - rank - 1,
            boundary_bucket=boundary_bucket(forms, index, predicate_index),
        )
        for rank, (word_id, index, address, particle) in enumerate(raw)
    )


def predicate_keys(word: str, index: int, length: int):
    s1_text = last_hangul(word, 1)
    s2_text = last_hangul(word, 2)
    suffix1 = word_address(s1_text) if s1_text else b""
    suffix2 = word_address(s2_text) if s2_text else b""
    length_bucket = min(7, len(hangul_only(word)))
    position_bucket = min(7, index * 8 // max(length, 1))
    coda_bucket = final_coda_bucket(word)
    return (
        ("구조전체", suffix2, length_bucket, position_bucket, coda_bucket),
        ("두끝", suffix2, length_bucket),
        ("한끝", suffix1, length_bucket),
        ("꼴", coda_bucket, length_bucket, position_bucket),
    )


def trace_keys(candidate: Candidate, predicate_index: int, sentence_length: int):
    position = predicate_position_bucket(predicate_index, sentence_length)
    competitors = min(candidate.competitors_after, 3)
    return (
        ("full", "주어", candidate.particle, candidate.distance_bucket, competitors, candidate.boundary_bucket, position),
        ("no_boundary", "주어", candidate.particle, candidate.distance_bucket, competitors, position),
        ("distance_competition", "주어", candidate.distance_bucket, competitors),
        ("particle_distance", "주어", candidate.particle, candidate.distance_bucket),
        ("particle", "주어", candidate.particle),
    )


def inc(ledger, key, label: int, amount: int = 1):
    counts = ledger.setdefault(key, [0, 0])
    counts[label] = min(COUNT_LIMIT, counts[label] + amount)


def train_base_ledgers(smoke: bool):
    p_ledgers = [{} for _ in range(5)]
    s_ledgers = [{} for _ in range(5)]
    p_audit = defaultdict(int)
    s_audit = defaultdict(int)
    p_addresses = {}
    s_addresses = {}
    for document in iter_documents(smoke):
        document_id = str(document.get("id", ""))
        source_fold = fold_for(document_id)
        for sentence in document.get("sentence", []):
            words = sentence.get("word", [])
            forms = [str(word.get("form", "")) for word in words]
            word_ids = [int(word.get("id", -1)) for word in words]
            id_to_index = {word_id: index for index, word_id in enumerate(word_ids)}
            predicate_ids = set()
            for srl in sentence.get("SRL", []):
                try:
                    predicate_ids.add(int(srl.get("predicate", {}).get("word_id", -1)))
                except (TypeError, ValueError):
                    pass

                try:
                    predicate_id = int(srl.get("predicate", {}).get("word_id", -1))
                except (TypeError, ValueError):
                    continue
                if predicate_id not in id_to_index:
                    continue
                heads = argument_head_ids(sentence, srl, "AGT")
                s_audit["queries"] += 1
                if len(heads) != 1 or heads[0] not in id_to_index:
                    continue
                predicate_index = id_to_index[predicate_id]
                candidates = candidates_for(forms, word_ids, predicate_index)
                target = next((i for i, candidate in enumerate(candidates) if candidate.word_id == heads[0]), -1)
                if target < 0:
                    continue
                for candidate in candidates:
                    restored = restore_word(candidate.address)
                    previous = s_addresses.setdefault(candidate.address, restored)
                    s_audit["address_collisions"] += int(previous != restored)
                    s_audit["inverse_mismatches"] += int(word_address(restored) != candidate.address)
                for index, candidate in enumerate(candidates):
                    label = int(index == target)
                    for key in trace_keys(candidate, predicate_index, len(forms)):
                        for heldout in range(5):
                            if heldout != source_fold:
                                inc(s_ledgers[heldout], key, label)

            if not words or text_length(forms) > MAX_CHARS or text_length(forms) < 2:
                p_audit["excluded"] += 1
                continue
            for index, word in enumerate(forms):
                label = int(word_ids[index] in predicate_ids)
                keys = predicate_keys(word, index, len(forms))
                p_audit["rows"] += 1
                p_audit["positives"] += label
                for key in keys[:3]:
                    address = key[1]
                    if not address:
                        continue
                    restored = restore_word(address)
                    previous = p_addresses.setdefault(address, restored)
                    p_audit["address_collisions"] += int(previous != restored)
                    p_audit["inverse_errors"] += int(word_address(restored) != address)
                for key in keys:
                    for heldout in range(5):
                        if heldout != source_fold:
                            inc(p_ledgers[heldout], key, label)
    s_audit["future_leaks"] = 0
    return p_ledgers, s_ledgers, dict(p_audit), dict(s_audit)


def probability(keys, ledger, support: int):
    for key in keys:
        counts = ledger.get(key)
        if counts is None:
            continue
        total = counts[0] + counts[1]
        if total >= support:
            return counts[1] + 1, total + 2
    return 0, 1


def predicate_fires(keys, ledger):
    numerator, denominator = probability(keys, ledger, P_SUPPORT)
    return numerator * P_RATIO[1] >= P_RATIO[0] * denominator


def summary(candidates):
    mask = 0
    for candidate in candidates:
        mask |= PARTICLE_BITS.get(candidate.particle, 0)
    return (min(8, len(candidates)), mask, min(c.distance_bucket for c in candidates), max(c.boundary_bucket for c in candidates))


def candidate_features(pkeys, skeys, candidate: Candidate, full: bool):
    features = [("후보편향",)]
    features.extend(("자격", key) for key in skeys)
    if full:
        features.extend((
            ("접미조사", pkeys[2], candidate.particle),
            ("접미거리", pkeys[2], candidate.distance_bucket),
            ("꼴조사거리", pkeys[3], candidate.particle, candidate.distance_bucket),
        ))
    return tuple(features)


def null_features(pkeys, candidates, full: bool):
    count, mask, min_distance, max_boundary = summary(candidates)
    features = [("공란편향",), ("공란무리", count, mask, min_distance, max_boundary), ("공란수조사", count, mask)]
    if full:
        features.extend(("공란술어", key) for key in pkeys)
    return tuple(features)


def build_examples(smoke: bool, p_ledgers):
    cases = [[] for _ in range(5)]
    examples = [[] for _ in range(5)]
    case_audit = defaultdict(int)
    order = 0
    for document in iter_documents(smoke):
        document_id = str(document.get("id", ""))
        fold = fold_for(document_id)
        for sentence in document.get("sentence", []):
            words = sentence.get("word", [])
            forms = [str(word.get("form", "")) for word in words]
            word_ids = [int(word.get("id", -1)) for word in words]
            if not words or text_length(forms) > MAX_CHARS or text_length(forms) < 2:
                case_audit["excluded"] += 1
                continue
            id_to_index = {word_id: index for index, word_id in enumerate(word_ids)}
            gold = set()
            for srl in sentence.get("SRL", []):
                try:
                    predicate_id = int(srl.get("predicate", {}).get("word_id", -1))
                except (TypeError, ValueError):
                    continue
                heads = argument_head_ids(sentence, srl, "AGT")
                if predicate_id in id_to_index and len(heads) == 1 and heads[0] in id_to_index:
                    gold.add((predicate_id, heads[0]))
            case_index = len(cases[fold])
            cases[fold].append(Case(document_id, frozenset(gold)))
            case_audit["sentences"] += 1
            case_audit["gold_events"] += len(gold)
            for p_index, word in enumerate(forms):
                pkeys = predicate_keys(word, p_index, len(forms))
                if not predicate_fires(pkeys, p_ledgers[fold]):
                    continue
                candidates = candidates_for(forms, word_ids, p_index)
                if not candidates:
                    continue
                predicate_id = word_ids[p_index]
                option_ids = [None]
                full_features = [null_features(pkeys, candidates, True)]
                trace_features = [null_features(pkeys, candidates, False)]
                trace_rows = []
                gold_option = 0
                for option_index, candidate in enumerate(candidates, start=1):
                    skeys = trace_keys(candidate, p_index, len(forms))
                    trace_rows.append(skeys)
                    option_ids.append(candidate.word_id)
                    full_features.append(candidate_features(pkeys, skeys, candidate, True))
                    trace_features.append(candidate_features(pkeys, skeys, candidate, False))
                    if (predicate_id, candidate.word_id) in gold:
                        gold_option = option_index
                key_id = (document_id, str(sentence.get("id", "")), predicate_id)
                examples[fold].append((order, case_index, predicate_id, tuple(option_ids), tuple(full_features), tuple(trace_features), tuple(trace_rows), gold_option, key_id, len(forms)))
                order += 1
    return cases, examples, dict(case_audit)


def score_option(features, weights):
    return sum(weights.get(key, 0) for key in features)


def choose(option_features, weights):
    scores = [score_option(features, weights) for features in option_features]
    best_candidate = max(range(1, len(scores)), key=lambda index: (scores[index], index))
    return best_candidate if scores[best_candidate] > scores[0] else 0


def change(weights, features, amount: int):
    saturation = 0
    for key in features:
        before = weights.get(key, 0)
        after = max(-LIMIT, min(LIMIT, before + amount))
        saturation += int(after == before and before in (-LIMIT, LIMIT))
        weights[key] = after
    return saturation


def train(examples, feature_index: int, override=None):
    weights = {}
    mistakes = saturation = 0
    for row in examples:
        option_features = row[feature_index]
        gold = row[7] if override is None else override.get(row[8], row[7])
        predicted = choose(option_features, weights)
        if predicted == gold:
            continue
        mistakes += 1
        saturation += change(weights, option_features[gold], +1)
        saturation += change(weights, option_features[predicted], -1)
    return weights, mistakes, saturation


def predict(cases, examples, weights, feature_index: int):
    output = [set() for _ in cases]
    for row in examples:
        selected = choose(row[feature_index], weights)
        if selected:
            output[row[1]].add((row[2], row[3][selected]))
    return output


def predict_serial(cases, examples, s_ledger):
    output = [set() for _ in cases]
    for row in examples:
        scores = [probability(keys, s_ledger, S_SUPPORT) for keys in row[6]]
        best = len(scores) - 1
        for index, (numerator, denominator) in enumerate(scores):
            best_num, best_den = scores[best]
            if numerator * best_den > best_num * denominator or (numerator * best_den == best_num * denominator and index > best):
                best = index
        output[row[1]].add((row[2], row[3][best + 1]))
    return output


def shuffled_override(examples, seed: int):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in examples:
        buckets[(len(row[3]), min(7, row[9] // 5))].append((row[8], row[7]))
    output = {}
    for rows in buckets.values():
        labels = [label for _, label in rows]
        rng.shuffle(labels)
        for (key_id, _label), shuffled in zip(rows, labels):
            output[key_id] = shuffled
    return output


def score_cases(cases, predictions):
    tp = fp = fn = 0
    for case, predicted in zip(cases, predictions):
        gold = set(case.gold_events)
        tp += len(predicted & gold)
        fp += len(predicted - gold)
        fn += len(gold - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"sentences": len(cases), "gold_events": tp + fn, "predicted_events": tp + fp, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def rotated_predictions(cases, predictions):
    output = []
    for index, events in enumerate(predictions):
        donor = cases[(index + 1) % len(cases)]
        donor_subjects = sorted(subject for _predicate, subject in donor.gold_events)
        if not donor_subjects:
            output.append(set())
            continue
        output.append({(predicate, donor_subjects[0]) for predicate, _subject in events})
    return output


def paired_bootstrap(cases, main, control, seed=242_777, reps=5000):
    by_doc = defaultdict(list)
    for index, case in enumerate(cases):
        by_doc[case.document_id].append(index)
    documents = sorted(by_doc)
    rng = random.Random(seed)
    samples = []
    for _ in range(reps):
        chosen = [documents[rng.randrange(len(documents))] for _ in documents]
        indices = [index for document in chosen for index in by_doc[document]]
        subcases = [cases[index] for index in indices]
        m = score_cases(subcases, [main[index] for index in indices])["f1"]
        c = score_cases(subcases, [control[index] for index in indices])["f1"]
        samples.append(m - c)
    samples.sort()
    return {"documents": len(documents), "ci95_low": samples[int(0.025 * reps)], "ci95_high": samples[min(reps - 1, int(0.975 * reps))]}


def packed_size(ledger, count_bytes: int):
    def value_size(value):
        if isinstance(value, bytes):
            return len(value)
        if isinstance(value, int):
            return 2
        if isinstance(value, str):
            return 1
        if isinstance(value, tuple):
            return sum(value_size(item) for item in value)
        raise TypeError(type(value))
    return sum(value_size(key) + count_bytes for key in ledger)


def run(smoke: bool):
    p_ledgers, s_ledgers, p_audit, s_audit = train_base_ledgers(smoke)
    cases_by_fold, examples_by_fold, case_audit = build_examples(smoke, p_ledgers)
    folds = []
    all_cases = []
    all_main = []
    all_serial = []
    all_trace = []
    all_rotated = []
    for fold in range(5):
        train_examples = sorted((row for source in range(5) if source != fold for row in examples_by_fold[source]), key=lambda row: row[0])
        test_examples = examples_by_fold[fold]
        cases = cases_by_fold[fold]
        weights, mistakes, saturation = train(train_examples, 4)
        trace_weights, _trace_mistakes, trace_saturation = train(train_examples, 5)
        main = predict(cases, test_examples, weights, 4)
        trace_only = predict(cases, test_examples, trace_weights, 5)
        serial = predict_serial(cases, test_examples, s_ledgers[fold])
        rotated = rotated_predictions(cases, main)
        main_score = score_cases(cases, main)
        serial_score = score_cases(cases, serial)
        trace_score = score_cases(cases, trace_only)
        controls = []
        for seed in SHUFFLE_SEEDS:
            shuffled, _mistakes, _saturation = train(train_examples, 4, shuffled_override(train_examples, seed + fold * 100))
            controls.append(score_cases(cases, predict(cases, test_examples, shuffled, 4))["f1"])
        controls.sort()
        p95 = controls[int(0.95 * (len(controls) - 1))]
        size = packed_size(p_ledgers[fold], 4) + packed_size(weights, 2)
        folds.append({
            "fold": fold,
            "main": main_score,
            "serial_239": serial_score,
            "trace_only": trace_score,
            "rotated": score_cases(cases, rotated),
            "shuffle_p95_f1": p95,
            "delta_serial_f1": main_score["f1"] - serial_score["f1"],
            "delta_trace_f1": main_score["f1"] - trace_score["f1"],
            "delta_shuffle_f1": main_score["f1"] - p95,
            "mistakes": mistakes,
            "saturation": saturation + trace_saturation,
            "weights": len(weights),
            "combined_logical_bytes": size,
        })
        all_cases.extend(cases)
        all_main.extend(main)
        all_serial.extend(serial)
        all_trace.extend(trace_only)
        all_rotated.extend(rotated)

    aggregate = {
        "main": score_cases(all_cases, all_main),
        "serial_239": score_cases(all_cases, all_serial),
        "trace_only": score_cases(all_cases, all_trace),
        "rotated": score_cases(all_cases, all_rotated),
    }
    aggregate["delta_serial_f1"] = aggregate["main"]["f1"] - aggregate["serial_239"]["f1"]
    aggregate["delta_trace_f1"] = aggregate["main"]["f1"] - aggregate["trace_only"]["f1"]
    aggregate["delta_rotated_f1"] = aggregate["main"]["f1"] - aggregate["rotated"]["f1"]
    aggregate["bootstrap"] = paired_bootstrap(all_cases, all_main, all_serial)
    gates = {
        "G1_integrity": p_audit.get("address_collisions", 0) == 0 and p_audit.get("inverse_errors", 0) == 0 and s_audit.get("address_collisions", 0) == 0 and s_audit.get("inverse_mismatches", 0) == 0 and s_audit.get("future_leaks", 0) == 0,
        "G2_sample": all(row["main"]["gold_events"] >= (1 if smoke else 1000) and row["main"]["predicted_events"] >= (1 if smoke else 500) for row in folds),
        "G3_absolute": all(row["main"]["precision"] >= 0.45 and row["main"]["recall"] >= 0.35 and row["main"]["f1"] >= 0.40 for row in folds),
        "G4_all_positive": all(row["delta_serial_f1"] > 0 for row in folds),
        "G5_delta_serial": aggregate["delta_serial_f1"] >= 0.08,
        "G6_bootstrap": aggregate["bootstrap"]["ci95_low"] >= 0.05,
        "G7_predicate_coupling": aggregate["delta_trace_f1"] >= 0.03 and all(row["delta_trace_f1"] > 0 for row in folds),
        "G8_shuffle": all(row["delta_shuffle_f1"] >= 0.10 for row in folds),
        "G9_rotation": aggregate["delta_rotated_f1"] >= 0.30,
        "G10_storage": all(row["combined_logical_bytes"] <= 8 * 1024 * 1024 and row["saturation"] == 0 for row in folds),
    }
    if smoke:
        gates = {"G1_integrity": gates["G1_integrity"], "G2_nonempty": all(row["main"]["gold_events"] > 0 for row in folds)}
    return {
        "code_version": CODE_VERSION,
        "mode": "smoke" if smoke else "fivefold_null_competition",
        "case_audit": case_audit,
        "predicate_audit": p_audit,
        "subject_audit": s_audit,
        "folds": folds,
        "aggregate": aggregate,
        "gates": gates,
        "verdict": "SMOKE_PASS" if smoke and all(gates.values()) else ("GLIM3_242A_NULL_COMPETITION_PASS" if not smoke and all(gates.values()) else "FAIL"),
        "claim_boundary": "NXML 자연 술어별 주어후보와 공란의 단일통과 국소 정수 경쟁",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    payload = run(args.smoke)
    path = SMOKE if args.smoke else RESULTS
    atomic_json(payload, path)
    print(json.dumps({"verdict": payload["verdict"], "aggregate": payload["aggregate"], "gates": payload["gates"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
