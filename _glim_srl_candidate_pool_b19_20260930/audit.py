"""Independent B-19 recount using B-18's separate selective ObjectBuilder extractor."""
from __future__ import annotations

import importlib.util
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
B18_DIR = HERE.parent / "_glim_srl_surface_precision_b18_20260930"


def load_reference():
    spec = importlib.util.spec_from_file_location("b19_frozen_b18_audit", B18_DIR / "audit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidates(form, ref):
    matches = list(re.finditer(r"\S+", form))
    if not matches:
        return None, [], []
    last = matches[-1]
    p = ref.clean(last.group())
    if p is None or len(p) < 2:
        return None, [], []
    subjects, objects = [], []
    for word in matches[:-1]:
        v = ref.clean(word.group())
        if v is None or len(v) < 3:
            continue
        entry = (v[:-1], (word.start(), word.start() + len(v)))
        if v[-1] in ("은", "는", "이", "가"):
            subjects.append(entry)
        elif v[-1] in ("을", "를"):
            objects.append(entry)
    return last.start(), subjects, objects


def pair_tally(subjects, objects, arguments):
    total = distinct = directed = 0
    for s_word, s_span in subjects:
        s_ann = [(a,b,l) for a,b,l in arguments if a <= s_span[0] and s_span[1] <= b]
        for o_word, o_span in objects:
            if s_word == o_word:
                continue
            total += 1
            o_ann = [(a,b,l) for a,b,l in arguments if a <= o_span[0] and o_span[1] <= b]
            has_different = False
            has_directed = False
            for a,b,l in s_ann:
                for x,y,q in o_ann:
                    if (a,b) != (x,y):
                        has_different = True
                        if l == "AGT" and q == "THM":
                            has_directed = True
            distinct += has_different
            directed += has_directed
    return total, distinct, directed


def band(n):
    return "1" if n == 1 else "2-4" if n <= 4 else "5-16" if n <= 16 else "17-64" if n <= 64 else "65+"


def audit_recount():
    ref = load_reference()
    frozen = json.loads((B18_DIR / "RESULT.json").read_text(encoding="utf8"))
    baseline = Counter()
    baseline_genre = defaultdict(Counter)
    baseline_labels = {"S": Counter(), "O": Counter()}
    baseline_docs = set()
    c = Counter()
    genre_stats = defaultdict(Counter)
    bins = defaultdict(Counter)
    expanded_docs = set()
    widths = []
    sum_uniform_distinct = sum_uniform_directed = 0.0
    all_pairs = all_distinct = all_directed = 0
    for genre, doc in ref.documents():
        docid = doc["id"]
        sentences = doc.get("sentence") or []
        baseline["fit_documents"] += 1
        baseline["sentence_pairs"] += max(len(sentences)-1,0)
        for sentence in sentences[:-1]:
            form = sentence["form"]
            annotations = sentence.get("SRL") or []
            ref.process_sentence(form, annotations, baseline, baseline_genre[genre],
                                 docid, baseline_docs, baseline_labels)
            words = list(re.finditer(r"\S+", form))
            if not words:
                continue
            last_begin = words[-1].start()
            ann_index = ref.annotation_index(form, annotations, Counter())
            gold = ann_index.get(last_begin)
            if gold is None:
                continue
            start, subjects, objects = candidates(form, ref)
            number, good, directed = (pair_tally(subjects, objects, gold["arguments"])
                                      if start == last_begin else (0,0,0))
            raw = ref.raw_candidate(form)
            if number:
                c["expanded_matched_events"] += 1
                genre_stats[genre]["expanded_matched_events"] += 1
                expanded_docs.add(docid)
                c["expanded_oracle_distinct"] += bool(good)
                c["expanded_oracle_AGT_THM"] += bool(directed)
            if raw is not None:
                if not number:
                    raise AssertionError("reference raw pair missing from candidate pool")
                c["baseline_matched_events"] += 1
                c["oracle_distinct"] += bool(good)
                c["oracle_AGT_THM"] += bool(directed)
                genre_stats[genre]["baseline_matched_events"] += 1
                genre_stats[genre]["oracle_distinct"] += bool(good)
                genre_stats[genre]["oracle_AGT_THM"] += bool(directed)
                widths.append(number)
                all_pairs += number
                all_distinct += good
                all_directed += directed
                sum_uniform_distinct += good / number
                sum_uniform_directed += directed / number
                category = band(number)
                bins[category]["events"] += 1
                bins[category]["oracle_distinct"] += bool(good)
                bins[category]["oracle_AGT_THM"] += bool(directed)
                last_s = ref.contains(raw["s"][1], gold["arguments"])
                last_o = ref.contains(raw["o"][1], gold["arguments"])
                last_distinct = any((a,b)!=(x,y) for a,b,_ in last_s for x,y,_ in last_o)
                last_directed = any(l=="AGT" and q=="THM" and (a,b)!=(x,y)
                                    for a,b,l in last_s for x,y,q in last_o)
                c["last_distinct_recomputed"] += last_distinct
                c["last_AGT_THM_recomputed"] += last_directed
                bins[category]["last_distinct"] += last_distinct
                bins[category]["last_AGT_THM"] += last_directed
            agts = [(a,b) for a,b,l in gold["arguments"] if l=="AGT" and b<=last_begin]
            themes = [(a,b) for a,b,l in gold["arguments"] if l=="THM" and b<=last_begin]
            if agts and themes:
                c["gold_final_AGT_THM"] += 1
                c["gold_oracle_distinct"] += bool(good)
                c["gold_oracle_AGT_THM"] += bool(directed)
    baseline["raw_predicate_match_documents"] = len(baseline_docs)
    if dict(baseline) != frozen["counts"]:
        raise AssertionError("independent B-18 total mismatch")
    reproduce = {"baseline_matched_events": baseline["raw_predicate_match"],
                 "last_distinct_recomputed": baseline["both_distinct"],
                 "last_AGT_THM_recomputed": baseline["S_AGT_O_THM"],
                 "gold_final_AGT_THM": baseline["gold_final_AGT_THM"]}
    for key,value in reproduce.items():
        if c[key] != value:
            raise AssertionError("reference B-18 field mismatch: " + key)
    n = c["baseline_matched_events"]
    gold_n = c["gold_final_AGT_THM"]
    last_rate = c["last_distinct_recomputed"] / n
    oracle_rate = c["oracle_distinct"] / n
    rates = {
        "last_distinct_same_matched": last_rate,
        "oracle_distinct_same_matched": oracle_rate,
        "oracle_minus_last_distinct": oracle_rate - last_rate,
        "last_AGT_THM_same_matched": c["last_AGT_THM_recomputed"] / n,
        "oracle_AGT_THM_same_matched": c["oracle_AGT_THM"] / n,
        "gold_oracle_distinct_capture": c["gold_oracle_distinct"] / gold_n,
        "gold_oracle_AGT_THM_capture": c["gold_oracle_AGT_THM"] / gold_n,
        "gold_last_AGT_THM_capture": baseline["gold_core_S_AGT_O_THM"] / gold_n,
        "uniform_random_one_pair_distinct_macro": sum_uniform_distinct / n,
        "uniform_random_one_pair_AGT_THM_macro": sum_uniform_directed / n,
        "all_pairs_distinct_micro": all_distinct / all_pairs,
        "all_pairs_AGT_THM_micro": all_directed / all_pairs,
    }
    sample = n >= 100 and len(baseline_docs) >= 30
    signal = (sample and oracle_rate >= .50 and oracle_rate-last_rate >= .15
              and rates["gold_oracle_AGT_THM_capture"] >= .50)
    status = "INCONCLUSIVE_SAMPLE" if not sample else "PAIR_ORACLE_HEADROOM" if signal else "PAIR_ORACLE_LIMITED"
    widths.sort()
    size = {"median": (widths[(n-1)//2] + widths[n//2])/2,
            "p90_nearest_rank": widths[math.ceil(n*.90)-1], "max": widths[-1],
            "total_pairs": all_pairs, "total_distinct_pairs": all_distinct,
            "total_AGT_THM_pairs": all_directed}
    c["expanded_matched_documents"] = len(expanded_docs)
    return {"status": status, "counts": dict(c), "rates": rates,
            "pair_width": size,
            "by_pair_count": {k: dict(bins[k]) for k in ("1","2-4","5-16","17-64","65+")},
            "by_genre": {k: dict(v) for k,v in sorted(genre_stats.items())},
            "b18_full_counts_reproduced": True}


def main():
    ref = load_reference()
    lock = json.loads((HERE / "SOURCE_LOCK.json").read_text(encoding="utf8"))
    paths = {"source_sha256": ref.ZIP, "b18_run_sha256": B18_DIR / "run.py",
             "b18_audit_sha256": B18_DIR / "audit.py", "b18_result_sha256": B18_DIR / "RESULT.json",
             "contract_sha256": HERE / "CONTRACT.md", "run_sha256": HERE / "run.py",
             "audit_sha256": HERE / "audit.py", "watch_sha256": HERE / "watch.py"}
    hashes = {k: ref.digest(path) == lock[k] for k,path in paths.items()}
    actual = audit_recount()
    expected = json.loads((HERE / "RESULT.json").read_text(encoding="utf8"))
    keys = ("status","counts","rates","pair_width","by_pair_count","by_genre","b18_full_counts_reproduced")
    checks = {k: ref.same(actual[k], expected[k]) for k in keys}
    outcome = {"status": "PASS" if all(hashes.values()) and all(checks.values()) else "FAIL",
               "hashes": hashes, "independent_recount": checks}
    (HERE / "AUDIT.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(outcome))
    if outcome["status"] != "PASS":
        raise AssertionError("B-19 audit mismatch")


if __name__ == "__main__":
    main()
