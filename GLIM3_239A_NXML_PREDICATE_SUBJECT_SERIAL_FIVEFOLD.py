#!/usr/bin/env python3
"""GLIM3 239A: 자연 술어탐지에서 주어 exact 주소 결속까지 직렬 채점한다."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any
import zipfile

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_153_LOCAL_BIT_DYNAMIC_WRITE_ACTIONS as g153
import GLIM3_155_FINITE_ELIGIBILITY_TRACE_BINDER as g155
import GLIM3_157_FROZEN101_SURPRISE_BOUNDARY as g157
import GLIM3_238A_NXML_PREDICATE_SUFFIX_FIVEFOLD as g238


CODE_VERSION = "GLIM3_239A_NXML_PREDICATE_SUBJECT_SERIAL_FIVEFOLD_V1"
SMOKE = Path("glim3_239a_nxml_predicate_subject_serial_smoke.json")
RESULTS = Path("glim3_239a_nxml_predicate_subject_serial_fivefold_results.json")
P_SUPPORT = 4
P_RATIO = (3, 4)
S_SUPPORT = 8


@dataclass(frozen=True)
class SentenceCase:
    document_id: str
    sentence_id: str
    forms: tuple[str, ...]
    word_ids: tuple[int, ...]
    gold_events: frozenset[tuple[int, int]]


def fold_for(document_id: str) -> int:
    raw = ("239A\x1f" + document_id).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % 5


def text_length(forms: list[str]) -> int:
    return sum(len(x) for x in forms) + max(0, len(forms) - 1) + 1


def load_cases() -> tuple[list[SentenceCase], dict[str, int]]:
    cases = []
    audit = defaultdict(int)
    with zipfile.ZipFile(g138.CORPUS_ZIP) as archive:
        with archive.open(g155.MEMBERS["nxml"]) as handle:
            data = json.load(handle)
    for document in data.get("document", []):
        document_id = str(document.get("id", ""))
        for sentence in document.get("sentence", []):
            words = sentence.get("word", [])
            forms = [str(w.get("form", "")) for w in words]
            ids = [int(w.get("id", -1)) for w in words]
            if not words or text_length(forms) > g157.MAX_CHARS:
                audit["excluded"] += 1
                continue
            id_to_index = {word_id: i for i, word_id in enumerate(ids)}
            gold = set()
            for srl in sentence.get("SRL", []):
                try:
                    predicate_id = int(srl.get("predicate", {}).get("word_id", -1))
                except (TypeError, ValueError):
                    continue
                heads = g155.argument_head_ids(sentence, srl, "AGT")
                if predicate_id not in id_to_index or len(heads) != 1 or heads[0] not in id_to_index:
                    continue
                gold.add((predicate_id, heads[0]))
            cases.append(SentenceCase(
                document_id=document_id,
                sentence_id=str(sentence.get("id", "")),
                forms=tuple(forms),
                word_ids=tuple(ids),
                gold_events=frozenset(gold),
            ))
            audit["sentences"] += 1
            audit["gold_events"] += len(gold)
    return cases, dict(audit)


def boundary_row(case: SentenceCase, index: int) -> g157.BoundaryRow:
    word = case.forms[index]
    s1_text = g157.last_hangul(word, 1)
    s2_text = g157.last_hangul(word, 2)
    return g157.BoundaryRow(
        corpus="nxml", document_id=case.document_id, sentence_id=case.sentence_id,
        split="fivefold", word=word, predicate="", label=0,
        suffix1=g137.word_address(s1_text) if s1_text else b"",
        suffix2=g137.word_address(s2_text) if s2_text else b"",
        length_bucket=min(7, len(g153.hangul_only(word))),
        position_bucket=min(7, index * 8 // max(len(case.forms), 1)),
        coda_bucket=g157.final_coda_bucket(word),
        nll_bucket=0, delta_bucket=0, margin_bucket=0, flip_bucket=0,
    )


def candidates_for(case: SentenceCase, predicate_index: int) -> tuple[g155.TraceCandidate, ...]:
    raw = []
    for index in range(predicate_index):
        parsed = g155.particle_candidate(case.forms[index], g155.ROLE_PARTICLES[g155.ROLE_SUBJECT])
        if parsed is None:
            continue
        entity, particle = parsed
        raw.append((case.word_ids[index], index, entity, g137.word_address(entity), particle))
    raw = raw[-8:]
    output = []
    for rank, (word_id, index, entity, address, particle) in enumerate(raw):
        output.append(g155.TraceCandidate(
            word_id=word_id,
            word_index=index,
            entity=entity,
            address=address,
            particle=particle,
            distance_bucket=g155.distance_bucket(predicate_index - index),
            competitors_after=len(raw) - rank - 1,
            boundary_bucket=g155.boundary_bucket(list(case.forms), index, predicate_index),
        ))
    return tuple(output)


def trace_query(case: SentenceCase, predicate_index: int, candidates, target_word_id: int | None = None) -> g155.TraceQuery:
    target_index = -1 if target_word_id is None else next((i for i, c in enumerate(candidates) if c.word_id == target_word_id), -1)
    target_address = b"" if target_index < 0 else candidates[target_index].address
    return g155.TraceQuery(
        document_id=case.document_id,
        sentence_id=case.sentence_id,
        split="fivefold",
        role=g155.ROLE_SUBJECT,
        predicate=g153.hangul_only(case.forms[predicate_index]),
        predicate_position_bucket=g153.position_bucket(predicate_index, len(case.forms)),
        sentence_length=len(case.forms),
        target_address=target_address,
        candidates=candidates,
        target_index=target_index,
    )


def predict_events(case: SentenceCase, p_ledger, s_ledger, subject_kind: str) -> set[tuple[int, int]]:
    events = set()
    for p_index in range(len(case.forms)):
        row = boundary_row(case, p_index)
        if not g157.predict([row], p_ledger, P_SUPPORT, P_RATIO, False)[0]:
            continue
        candidates = candidates_for(case, p_index)
        if not candidates:
            continue
        if subject_kind == "learned":
            q = trace_query(case, p_index, candidates)
            chosen = g155.predict_query(q, s_ledger, S_SUPPORT, False)
        elif subject_kind == "latest":
            chosen = len(candidates) - 1
        elif subject_kind == "farthest":
            chosen = 0
        else:
            raise ValueError(subject_kind)
        if chosen >= 0:
            events.add((case.word_ids[p_index], candidates[chosen].word_id))
    return events


def score_cases(cases: list[SentenceCase], predictions: list[set[tuple[int, int]]]) -> dict[str, Any]:
    tp = fp = fn = 0
    for case, pred in zip(cases, predictions):
        gold = set(case.gold_events)
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"sentences": len(cases), "gold_events": tp + fn, "predicted_events": tp + fp, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def rotated_predictions(cases, predictions):
    output = []
    for i, (case, events) in enumerate(zip(cases, predictions)):
        donor = cases[(i + 1) % len(cases)]
        donor_subjects = [s for _, s in donor.gold_events]
        if not donor_subjects:
            output.append(set())
            continue
        subject = donor_subjects[0]
        output.append({(p, subject) for p, _ in events})
    return output


def paired_bootstrap(cases, main, control, reps=5000):
    by_doc: dict[str, list[int]] = defaultdict(list)
    for i, case in enumerate(cases):
        by_doc[case.document_id].append(i)
    docs = sorted(by_doc)
    rng = random.Random(239_777)
    samples = []
    for _ in range(reps):
        chosen = [docs[rng.randrange(len(docs))] for _ in docs]
        indices = [i for doc in chosen for i in by_doc[doc]]
        subcases = [cases[i] for i in indices]
        m = score_cases(subcases, [main[i] for i in indices])["f1"]
        c = score_cases(subcases, [control[i] for i in indices])["f1"]
        samples.append(m - c)
    samples.sort()
    return {"documents": len(docs), "ci95_low": samples[int(0.025 * reps)], "ci95_high": samples[min(reps - 1, int(0.975 * reps))]}


def run(smoke: bool) -> dict[str, Any]:
    cases, case_audit = load_cases()
    p_rows, p_audit = g238.structural_rows()
    s_queries, s_audit = g155.build_queries(g155.MEMBERS["nxml"])
    s_queries = [q for q in s_queries if q.role == g155.ROLE_SUBJECT]
    if smoke:
        docs = sorted({c.document_id for c in cases})[:25]
        keep = set(docs)
        cases = [c for c in cases if c.document_id in keep]
        p_rows = [r for r in p_rows if r.document_id in keep]
        s_queries = [q for q in s_queries if q.document_id in keep]

    fold_rows = []
    all_cases = []
    all_main = []
    all_latest = []
    all_deranged = []
    storage = []
    for fold in range(5):
        p_train = [r for r in p_rows if fold_for(r.document_id) != fold]
        s_train = [q for q in s_queries if fold_for(q.document_id) != fold]
        test = [c for c in cases if fold_for(c.document_id) == fold]
        p_ledger = g157.train_ledger(p_train, False)
        s_ledger = g155.train_ledger(s_train, False)
        main = [predict_events(c, p_ledger, s_ledger, "learned") for c in test]
        latest = [predict_events(c, p_ledger, s_ledger, "latest") for c in test]
        farthest = [predict_events(c, p_ledger, s_ledger, "farthest") for c in test]
        deranged = rotated_predictions(test, main)
        scores = {
            "main": score_cases(test, main),
            "latest": score_cases(test, latest),
            "farthest": score_cases(test, farthest),
            "deranged": score_cases(test, deranged),
        }

        # 같은 겹에서 각 부품의 조건부 천장도 다시 센다.
        gold_q = [q for q in s_queries if fold_for(q.document_id) == fold]
        gold_learned = g155.score(gold_q, g155.predict_many(gold_q, s_ledger, S_SUPPORT, False))
        gold_latest = g155.score(gold_q, g155.baseline_predictions(gold_q, "latest"))
        p_test = [r for r in p_rows if fold_for(r.document_id) == fold]
        p_score = g157.score(p_test, g157.predict(p_test, p_ledger, P_SUPPORT, P_RATIO, False))
        packed = g238.packed_size(p_ledger) + g155.ledger_size(s_ledger)["logical_total_bytes"]
        storage.append(packed)
        fold_rows.append({
            "fold": fold,
            "scores": scores,
            "delta_latest_f1": scores["main"]["f1"] - scores["latest"]["f1"],
            "gold_predicate_subject": {"learned": gold_learned, "latest": gold_latest},
            "predicate_detection": p_score,
            "combined_logical_bytes": packed,
        })
        all_cases.extend(test)
        all_main.extend(main)
        all_latest.extend(latest)
        all_deranged.extend(deranged)

    aggregate = {
        "main": score_cases(all_cases, all_main),
        "latest": score_cases(all_cases, all_latest),
        "deranged": score_cases(all_cases, all_deranged),
    }
    aggregate["delta_latest_f1"] = aggregate["main"]["f1"] - aggregate["latest"]["f1"]
    aggregate["delta_deranged_f1"] = aggregate["main"]["f1"] - aggregate["deranged"]["f1"]
    aggregate["bootstrap"] = paired_bootstrap(all_cases, all_main, all_latest)
    gates = {
        "G1_integrity": p_audit["address_collisions"] == 0 and p_audit["inverse_errors"] == 0 and s_audit["address_collisions"] == 0 and s_audit["inverse_mismatches"] == 0 and s_audit["future_leaks"] == 0,
        "G2_sample": all(r["scores"]["main"]["gold_events"] >= (1 if smoke else 1000) and r["scores"]["main"]["predicted_events"] >= (1 if smoke else 500) for r in fold_rows),
        "G3_precision": all(r["scores"]["main"]["precision"] >= 0.65 for r in fold_rows),
        "G4_recall": all(r["scores"]["main"]["recall"] >= 0.40 for r in fold_rows),
        "G5_f1": all(r["scores"]["main"]["f1"] >= 0.50 for r in fold_rows),
        "G6_all_positive": all(r["delta_latest_f1"] > 0 for r in fold_rows),
        "G7_delta_latest": aggregate["delta_latest_f1"] >= 0.08,
        "G8_bootstrap": aggregate["bootstrap"]["ci95_low"] >= 0.05,
        "G9_deranged": aggregate["delta_deranged_f1"] >= 0.30,
        "G10_gold_predicate": all(r["gold_predicate_subject"]["learned"]["conditional_accuracy"] >= 0.75 for r in fold_rows),
        "G11_predicate": all(r["predicate_detection"]["precision"] >= 0.90 and r["predicate_detection"]["recall"] >= 0.65 for r in fold_rows),
        "G12_storage": all(value <= 8 * 1024 * 1024 for value in storage),
    }
    if smoke:
        gates = {"G1_integrity": gates["G1_integrity"], "G2_nonempty": all(r["scores"]["main"]["gold_events"] > 0 for r in fold_rows)}
    return {
        "code_version": CODE_VERSION,
        "mode": "smoke" if smoke else "fivefold_natural_serial",
        "case_audit": case_audit,
        "predicate_audit": p_audit,
        "subject_audit": s_audit,
        "folds": fold_rows,
        "aggregate": aggregate,
        "gates": gates,
        "verdict": "SMOKE_PASS" if smoke and all(gates.values()) else ("GLIM3_239A_NATURAL_PREDICATE_SUBJECT_SERIAL_PASS" if not smoke and all(gates.values()) else "FAIL"),
        "claim_boundary": "NXML 자연 술어탐지에서 명시 주어 exact 주소 결속까지의 사건쓰기",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    payload = run(args.smoke)
    path = SMOKE if args.smoke else RESULTS
    g157.atomic_json(payload, path)
    print(json.dumps({"verdict": payload["verdict"], "aggregate": payload["aggregate"], "gates": payload["gates"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
