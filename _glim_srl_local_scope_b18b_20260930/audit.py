"""Independent B-18b TUNE recount using B-18's separate ObjectBuilder SRL auditor."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
B18 = HERE.parent / "_glim_srl_surface_precision_b18_20260930"


def load_reference():
    spec = importlib.util.spec_from_file_location("frozen_b18_audit", B18 / "audit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def keep_tune(docid):
    x = hashlib.sha256(("GLIM-B10:" + docid).encode()).digest()[0]
    y = hashlib.sha256(("GLIM-B12:" + docid).encode()).digest()[0]
    return x % 5 != 0 and y % 5 == 1


def local_candidate(form, reference):
    words = list(re.finditer(r"\S+", form))
    if not words:
        return None
    final = words[-1]
    pred = reference.clean(final.group())
    if pred is None or len(pred) < 2:
        return None
    s = o = None
    for word in words[max(0, len(words) - 7):len(words) - 1]:
        v = reference.clean(word.group())
        if v is None or len(v) < 3:
            continue
        span = (word.start(), word.start() + len(v))
        if v[-1] in ("은", "는", "이", "가"):
            s = (v[:-1], span)
        elif v[-1] in ("을", "를"):
            o = (v[:-1], span)
    if s is None or o is None or s[0] == o[0]:
        return None
    return {"begin": final.start(), "clean_end": final.start() + len(pred),
            "raw_end": final.end(), "s": s, "o": o}


def ratio(num, den):
    return num / den if den else None


def recount_bootstrap(rows):
    generator = random.Random(1810)
    n = len(rows)
    draws = []
    for _ in range(1000):
        broad_yes = broad_all = local_yes = local_all = 0
        for _ in range(n):
            row = rows[generator.randrange(n)]
            broad_yes += row["BROAD"]["both_distinct"]
            broad_all += row["BROAD"]["raw_predicate_match"]
            local_yes += row["LOCAL6"]["both_distinct"]
            local_all += row["LOCAL6"]["raw_predicate_match"]
        if broad_all == 0 or local_all == 0:
            raise AssertionError("zero bootstrap denominator")
        draws.append(local_yes / local_all - broad_yes / broad_all)
    draws.sort()
    return {"seed": 1810, "replicates": 1000,
            "quantile_method": "sorted_zero_based_indices_24_974",
            "lower": draws[24], "upper": draws[974]}


def recount():
    r = load_reference()
    r.keep_doc = keep_tune
    original = r.raw_candidate
    arms = ("BROAD", "LOCAL6")
    totals = {a: Counter() for a in arms}
    genres = {a: defaultdict(Counter) for a in arms}
    labels = {a: {"S": Counter(), "O": Counter()} for a in arms}
    matched = {a: set() for a in arms}
    rows = []
    common = 0
    for genre, doc in r.documents():
        did = doc["id"]
        sents = doc.get("sentence") or []
        per_doc = {a: Counter() for a in arms}
        for a in arms:
            per_doc[a]["tune_documents"] = 1
            per_doc[a]["sentence_pairs"] = max(len(sents) - 1, 0)
        for sent in sents[:-1]:
            form, entries = sent["form"], sent.get("SRL") or []
            broad, local = original(form), local_candidate(form, r)
            if local is not None:
                common += 1
                if local != broad:
                    raise AssertionError("LOCAL6 is not a BROAD subset")
            for a, extractor in (("BROAD", original),
                                 ("LOCAL6", lambda text: local_candidate(text, r))):
                r.raw_candidate = extractor
                r.process_sentence(form, entries, per_doc[a], genres[a][genre],
                                   did, matched[a], labels[a])
        rows.append({a: {"raw_predicate_match": per_doc[a]["raw_predicate_match"],
                         "both_distinct": per_doc[a]["both_distinct"]} for a in arms})
        for a in arms:
            totals[a].update(per_doc[a])
    r.raw_candidate = original
    for a in arms:
        totals[a]["raw_predicate_match_documents"] = len(matched[a])
    if totals["BROAD"]["gold_final_AGT_THM"] != totals["LOCAL6"]["gold_final_AGT_THM"]:
        raise AssertionError("gold denominator discrepancy")
    fractions = {a: {
        "predicate_match_in_srl_sentence": ratio(totals[a]["raw_predicate_match"], totals[a]["raw_in_srl_sentence"]),
        "both_distinct_given_matched_predicate": ratio(totals[a]["both_distinct"], totals[a]["raw_predicate_match"]),
        "gold_core_both_distinct_capture": ratio(totals[a]["gold_core_both_distinct"], totals[a]["gold_final_AGT_THM"]),
    } for a in arms}
    ci = recount_bootstrap(rows)
    delta = (fractions["LOCAL6"]["both_distinct_given_matched_predicate"]
             - fractions["BROAD"]["both_distinct_given_matched_predicate"])
    enough = totals["LOCAL6"]["raw_predicate_match"] >= 100 and len(matched["LOCAL6"]) >= 30
    signal = (enough and fractions["LOCAL6"]["both_distinct_given_matched_predicate"] >= .40
              and delta >= .10 and ci["lower"] > 0
              and fractions["LOCAL6"]["gold_core_both_distinct_capture"] >= .20)
    status = ("INCONCLUSIVE_SAMPLE" if not enough else
              "LOCAL_SCOPE_WRITE_SIGNAL" if signal else "LOCAL_SCOPE_NO_CONFIRMED_GAIN")
    return {
        "status": status, "counts": {a: dict(totals[a]) for a in arms},
        "fractions": fractions, "delta_both_distinct": delta, "paired_bootstrap_95": ci,
        "selection": {
            "common_firing": common,
            "broad_only_firing": totals["BROAD"]["raw_events"] - common,
            "common_site_events_identical": True,
            "common_site_both_distinct": totals["LOCAL6"]["both_distinct"],
            "broad_only_predicate_match": totals["BROAD"]["raw_predicate_match"] - totals["LOCAL6"]["raw_predicate_match"],
            "broad_only_both_distinct": totals["BROAD"]["both_distinct"] - totals["LOCAL6"]["both_distinct"],
        },
        "by_genre": {a: {k: dict(v) for k,v in sorted(genres[a].items())} for a in arms},
        "argument_labels": {a: {k: dict(v) for k,v in labels[a].items()} for a in arms},
    }


def main():
    reference = load_reference()
    lock = json.loads((HERE / "SOURCE_LOCK.json").read_text(encoding="utf8"))
    paths = {"source_sha256": reference.ZIP, "b18_run_sha256": B18 / "run.py",
             "b18_audit_sha256": B18 / "audit.py", "b18_result_sha256": B18 / "RESULT.json",
             "contract_sha256": HERE / "CONTRACT.md", "run_sha256": HERE / "run.py",
             "audit_sha256": HERE / "audit.py", "watch_sha256": HERE / "watch.py"}
    hashes = {k: reference.digest(v) == lock[k] for k,v in paths.items()}
    expected = json.loads((HERE / "RESULT.json").read_text(encoding="utf8"))
    actual = recount()
    keys = ("status", "counts", "fractions", "delta_both_distinct", "paired_bootstrap_95",
            "selection", "by_genre", "argument_labels")
    checks = {key: reference.same(actual[key], expected[key]) for key in keys}
    output = {"status": "PASS" if all(hashes.values()) and all(checks.values()) else "FAIL",
              "hashes": hashes, "independent_recount": checks}
    (HERE / "AUDIT.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(output, ensure_ascii=False))
    if output["status"] != "PASS":
        raise AssertionError("B-18b audit mismatch")


if __name__ == "__main__":
    main()
