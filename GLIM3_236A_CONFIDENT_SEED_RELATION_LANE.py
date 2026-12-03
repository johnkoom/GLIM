#!/usr/bin/env python3
"""GLIM3 236A: 127 T1 확신사건에서 배운 연결을 이/가 차선에 전이한다.

개발판이다. 119의 열린 사람 라벨은 모든 순위와 상위 12행을 고정한 뒤
마지막 채점에서만 읽는다. 학습은 말뭉치 앞 450MB의 자연문과 127의 동결
규칙만 사용한다.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_118A_PREDICATE_FIRST_LEDGER_PREFLIGHT as a118
import GLIM3_119_RECURRENCE_CERTIFIED_EVENT_LEDGER_PREFLIGHT as s119


CODE_VERSION = "GLIM3_236A_CONFIDENT_SEED_RELATION_LANE_V1"
QUALIFIED = Path("glim3_117e_qualified_nominal_bases.json")
PREFLIGHT = Path("glim3_119_recurrence_certified_preflight.json")
LABELS = Path("glim3_119_blind_manual_codes.tsv")
CACHE = Path("glim3_236a_confident_seed_relation_cache.json")
SMOKE = Path("glim3_236a_confident_seed_relation_smoke.json")
RESULTS = Path("glim3_236a_confident_seed_relation_results.json")

TOP_K = 12
COUNT_MAX = 65_535
SEED = 236_000_127


def inc(counter: Counter[Any], key: Any) -> None:
    counter[key] = min(COUNT_MAX, counter[key] + 1)


def address(word: str) -> bytes:
    return a104.exact_word_address(word)


def t1_event(sentence: str, qualified: set[str]) -> tuple[str, str, str] | None:
    """128의 동결 분류를 그대로 따라 T1의 S,O,P 낱말만 반환한다."""
    mentions = a118.mentions(sentence)
    if not mentions:
        return None
    predicates = a118.predicate_anchors(sentence, mentions)
    if not predicates:
        return None
    predicate = predicates[-1]
    usable = [
        m for m in mentions
        if m.entity in qualified and m.end <= predicate.start
    ]
    subjects = [m for m in usable if m.role == "S"]
    topics = [m for m in usable if m.role == "T"]
    objects = [m for m in usable if m.role == "O"]
    if subjects or len(topics) != 1 or not objects:
        return None
    subject = topics[0]
    later = [o for o in objects if o.start > subject.start]
    if not later:
        return None
    object_ = min(later, key=lambda m: m.start)
    if object_.start >= predicate.start:
        return None
    if predicate.start - object_.end > 4:
        return None
    return subject.entity, object_.entity, predicate.surface


def train(corpus: Path, end: int) -> dict[str, Any]:
    qualified = set(json.loads(QUALIFIED.read_text(encoding="utf-8"))["bases"])
    c_sp: Counter[tuple[bytes, bytes]] = Counter()
    c_op: Counter[tuple[bytes, bytes]] = Counter()
    c_any: Counter[tuple[bytes, bytes]] = Counter()
    c_s: Counter[bytes] = Counter()
    c_o: Counter[bytes] = Counter()
    c_p: Counter[bytes] = Counter()
    scanned = 0
    events = 0
    inverse_errors = 0
    seen_words: set[tuple[bytes, str]] = set()

    for sentence in s119.iter_sentences(corpus, 0, end):
        scanned += 1
        row = t1_event(sentence, qualified)
        if row is None:
            continue
        s, o, p = row
        sa, oa, pa = address(s), address(o), address(p)
        for addr, word in ((sa, s), (oa, o), (pa, p)):
            if (addr, word) not in seen_words:
                inverse_errors += int(d114.decode_exact_word_address(addr) != word)
                seen_words.add((addr, word))
        events += 1
        inc(c_sp, (sa, pa))
        inc(c_op, (oa, pa))
        inc(c_any, (sa, pa))
        inc(c_any, (oa, pa))
        inc(c_s, sa)
        inc(c_o, oa)
        inc(c_p, pa)

    def pack_pair(counter: Counter[tuple[bytes, bytes]]) -> list[list[Any]]:
        return [[a.hex(), b.hex(), n] for (a, b), n in counter.items()]

    def pack_one(counter: Counter[bytes]) -> list[list[Any]]:
        return [[a.hex(), n] for a, n in counter.items()]

    return {
        "code_version": CODE_VERSION,
        "corpus": str(corpus.resolve()),
        "end": end,
        "scanned_sentences": scanned,
        "t1_events": events,
        "inverse_errors": inverse_errors,
        "c_sp": pack_pair(c_sp),
        "c_op": pack_pair(c_op),
        "c_any": pack_pair(c_any),
        "c_s": pack_one(c_s),
        "c_o": pack_one(c_o),
        "c_p": pack_one(c_p),
    }


def unpack_pair(rows: Iterable[list[Any]]) -> Counter[tuple[bytes, bytes]]:
    return Counter({(bytes.fromhex(a), bytes.fromhex(b)): int(n) for a, b, n in rows})


def unpack_one(rows: Iterable[list[Any]]) -> Counter[bytes]:
    return Counter({bytes.fromhex(a): int(n) for a, n in rows})


def ratio_cmp(a: tuple[int, int], b: tuple[int, int]) -> int:
    """두 음이 아닌 유리수를 나눗셈 없이 비교한다."""
    left = a[0] * b[1]
    right = b[0] * a[1]
    return (left > right) - (left < right)


def min_ratio(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return a if ratio_cmp(a, b) <= 0 else b


def average_precision(ranked: list[dict[str, Any]]) -> float:
    positives = sum(int(row["label"]) for row in ranked)
    if positives == 0:
        return 0.0
    hit = 0
    total = 0.0
    for rank, row in enumerate(ranked, 1):
        if row["label"]:
            hit += 1
            total += hit / rank
    return total / positives


def wilson_lower(k: int, n: int, z: float = 1.959963984540054) -> float:
    if n == 0:
        return 0.0
    p = k / n
    den = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (centre - spread) / den


def stable_tie(blind_id: str) -> int:
    raw = f"{SEED}\x1f{blind_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    corpus = Path(s119.DEFAULT_CORPUS)
    end = min(s119.TRAIN_END, 450_000 if args.smoke else s119.TRAIN_END)
    out = SMOKE if args.smoke else RESULTS

    if args.smoke or args.rebuild or not CACHE.exists():
        learned = train(corpus, end)
        if not args.smoke:
            CACHE.write_text(json.dumps(learned, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        learned = json.loads(CACHE.read_text(encoding="utf-8"))

    c_sp = unpack_pair(learned["c_sp"])
    c_op = unpack_pair(learned["c_op"])
    c_any = unpack_pair(learned["c_any"])
    c_s = unpack_one(learned["c_s"])
    c_o = unpack_one(learned["c_o"])
    c_p = unpack_one(learned["c_p"])
    n_events = int(learned["t1_events"])

    preflight = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    with LABELS.open("r", encoding="utf-8", newline="") as handle:
        labels = {row["blind_id"]: row for row in csv.DictReader(handle, delimiter="\t")}

    ranked_rows: list[dict[str, Any]] = []
    for hidden in preflight["blind_audit"]["hidden_manifest"]:
        event = hidden["event"]
        if hidden["arm"] != "CERTIFIED" or event["subject_particle"] not in {"이", "가"}:
            continue
        sa = address(event["subject_entity"])
        oa = address(event["object_entity"])
        pa = address(event["predicate"])
        sp = c_sp[(sa, pa)]
        op = c_op[(oa, pa)]
        any_s = c_any[(sa, pa)]
        any_o = c_any[(oa, pa)]
        # 0회 연결은 0/1로 두어 정렬에서 자연스럽게 맨 아래로 보낸다.
        main_s = (sp * n_events, max(1, c_s[sa] * c_p[pa]))
        main_o = (op * n_events, max(1, c_o[oa] * c_p[pa]))
        main = min_ratio(main_s, main_o)
        roleless_s = (any_s * 2 * n_events, max(1, (c_s[sa] + c_o[sa]) * c_p[pa]))
        roleless_o = (any_o * 2 * n_events, max(1, (c_s[oa] + c_o[oa]) * c_p[pa]))
        roleless = min_ratio(roleless_s, roleless_o)
        label = int(labels[hidden["blind_id"]]["same_event_0_or_1"])
        ranked_rows.append({
            "blind_id": hidden["blind_id"],
            "label": label,
            "main_num": main[0], "main_den": main[1],
            "raw_count": min(sp, op),
            "roleless_num": roleless[0], "roleless_den": roleless[1],
            "frequency": min(c_s[sa], c_o[oa]),
            "subject_edge": sp, "object_edge": op,
        })

    # 유리수 정렬을 위해 비교키를 Fraction으로만 감싼다. 학습식은 정수다.
    from fractions import Fraction
    def rank_by(name: str) -> list[dict[str, Any]]:
        if name in {"main", "roleless"}:
            return sorted(
                ranked_rows,
                key=lambda r: (Fraction(r[f"{name}_num"], r[f"{name}_den"]), -stable_tie(r["blind_id"])),
                reverse=True,
            )
        return sorted(ranked_rows, key=lambda r: (r[name], -stable_tie(r["blind_id"])), reverse=True)

    rankings = {name: rank_by(name) for name in ("main", "raw_count", "roleless", "frequency")}
    summaries = {}
    for name, rows in rankings.items():
        top = rows[:TOP_K]
        correct = sum(row["label"] for row in top)
        summaries[name] = {
            "top_k": TOP_K,
            "top_correct": correct,
            "top_precision": correct / TOP_K,
            "wilson_lower": wilson_lower(correct, TOP_K),
            "average_precision": average_precision(rows),
            "top_blind_ids": [row["blind_id"] for row in top],
        }

    rng = random.Random(SEED)
    labels_only = [row["label"] for row in ranked_rows]
    shuffled_top = []
    for _ in range(10_000):
        rng.shuffle(labels_only)
        shuffled_top.append(sum(labels_only[:TOP_K]))
    shuffled_top.sort()
    shuffle_p95 = shuffled_top[int(0.95 * (len(shuffled_top) - 1))]

    prior_223a = 10 / 14
    strongest_control = max(
        prior_223a,
        summaries["raw_count"]["top_precision"],
        summaries["roleless"]["top_precision"],
        summaries["frequency"]["top_precision"],
    )
    gates = {
        "G1_smoke_and_inverse": learned["inverse_errors"] == 0,
        "G2_teacher_events_ge_1000": n_events >= (1 if args.smoke else 1000),
    }
    if not args.smoke:
        gates.update({
            "G3_main_precision_ge_085": summaries["main"]["top_precision"] >= 0.85,
            "G4_gain_over_strongest_ge_010": summaries["main"]["top_precision"] - strongest_control >= 0.10,
            "G5_ap_gain_over_raw_ge_005": summaries["main"]["average_precision"] - summaries["raw_count"]["average_precision"] >= 0.05,
            "G6_shuffle_p95": summaries["main"]["top_correct"] > shuffle_p95,
        })

    payload = {
        "code_version": CODE_VERSION,
        "mode": "smoke" if args.smoke else "full_development",
        "learned": {k: learned[k] for k in ("end", "scanned_sentences", "t1_events", "inverse_errors")},
        "evaluation_rows": len(ranked_rows),
        "summaries": summaries,
        "prior_223a_precision": prior_223a,
        "strongest_control_precision": strongest_control,
        "shuffle_top_correct_p95": shuffle_p95,
        "gates": gates,
        "verdict": "SMOKE_PASS" if args.smoke and all(gates.values()) else (
            "NATURAL_DEV_PASS" if not args.smoke and all(gates.values()) else "FAIL"
        ),
        "claim_boundary": [
            "119 열린 라벨의 개발판이며 독립 승격이 아님",
            "글몸 비트 닮음은 점수에 사용하지 않음",
            "학습은 127 T1 자동교사와 정확 글몸주소의 포화 정수 횟수뿐",
        ],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": payload["verdict"], "learned": payload["learned"], "gates": gates}, ensure_ascii=False))


if __name__ == "__main__":
    main()
