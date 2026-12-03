"""B-18b: one preregistered raw LOCAL6 filter on B-12 TUNE SRL."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
B18 = HERE.parent / "_glim_srl_surface_precision_b18_20260930"


def load_b18():
    spec = importlib.util.spec_from_file_location("frozen_b18_run", B18 / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tune(docid):
    return (hashlib.sha256(("GLIM-B10:" + docid).encode()).digest()[0] % 5 != 0
            and hashlib.sha256(("GLIM-B12:" + docid).encode()).digest()[0] % 5 == 1)


def local6_event(form, b18):
    matches = list(b18.TOKEN.finditer(form))
    if not matches:
        return None
    last = matches[-1]
    predicate = b18.cleaned(last.group())
    if not predicate or len(predicate) < 2:
        return None
    s = o = None
    for m in matches[-7:-1]:
        v = b18.cleaned(m.group())
        if v is None or len(v) < 3:
            continue
        span = (m.start(), m.start() + len(v))
        if v[-1] in "은는이가":
            s = (v[:-1], span)
        elif v[-1] in "을를":
            o = (v[:-1], span)
    if s is None or o is None or s[0] == o[0]:
        return None
    return {"predicate": predicate, "predicate_begin": last.start(),
            "predicate_clean_end": last.start() + len(predicate),
            "predicate_raw_end": last.end(), "S": s, "O": o}


def fraction(n, d):
    return n / d if d else None


def paired_bootstrap(rows):
    rng = random.Random(1810)
    diffs = []
    n = len(rows)
    for _ in range(1000):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        bn = sum(r["BROAD"]["both_distinct"] for r in sample)
        bd = sum(r["BROAD"]["raw_predicate_match"] for r in sample)
        ln = sum(r["LOCAL6"]["both_distinct"] for r in sample)
        ld = sum(r["LOCAL6"]["raw_predicate_match"] for r in sample)
        if not bd or not ld:
            raise AssertionError("zero denominator in bootstrap")
        diffs.append(ln / ld - bn / bd)
    diffs.sort()
    return {"seed": 1810, "replicates": 1000,
            "quantile_method": "sorted_zero_based_indices_24_974",
            "lower": diffs[24], "upper": diffs[974]}


def main():
    b18 = load_b18()
    lock = json.loads((HERE / "SOURCE_LOCK.json").read_text(encoding="utf8"))
    for key, path in (("source_sha256", b18.SOURCE),
                      ("b18_run_sha256", B18 / "run.py"),
                      ("b18_audit_sha256", B18 / "audit.py"),
                      ("b18_result_sha256", B18 / "RESULT.json"),
                      ("contract_sha256", HERE / "CONTRACT.md"),
                      ("run_sha256", HERE / "run.py"),
                      ("audit_sha256", HERE / "audit.py"),
                      ("watch_sha256", HERE / "watch.py")):
        if b18.digest(path) != lock[key]:
            raise RuntimeError("locked file mismatch: " + key)
    b18.fit = tune
    arms = ("BROAD", "LOCAL6")
    counts = {a: Counter() for a in arms}
    genres = {a: defaultdict(Counter) for a in arms}
    labels = {a: {"S": Counter(), "O": Counter()} for a in arms}
    matched = {a: set() for a in arms}
    rows = []
    common_firing = 0
    for did, genre, sentences in b18.documents():
        per_doc = {a: Counter() for a in arms}
        for a in arms:
            per_doc[a]["tune_documents"] += 1
            per_doc[a]["sentence_pairs"] += max(len(sentences) - 1, 0)
        for sentence in sentences[:-1]:
            broad = b18.raw_event(sentence["form"])
            local = local6_event(sentence["form"], b18)
            if local is not None:
                common_firing += 1
                if broad != local:
                    raise AssertionError("LOCAL6 must be an exact BROAD subset")
            for arm, raw in (("BROAD", broad), ("LOCAL6", local)):
                b18.score_sentence(sentence, raw, per_doc[arm], genres[arm][genre],
                                   did, matched[arm], labels[arm])
        rows.append({a: {"raw_predicate_match": per_doc[a]["raw_predicate_match"],
                         "both_distinct": per_doc[a]["both_distinct"]} for a in arms})
        for a in arms:
            counts[a].update(per_doc[a])
    for a in arms:
        counts[a]["raw_predicate_match_documents"] = len(matched[a])
    if counts["BROAD"]["gold_final_AGT_THM"] != counts["LOCAL6"]["gold_final_AGT_THM"]:
        raise AssertionError("gold opportunity denominator mismatch")
    if common_firing != counts["LOCAL6"]["raw_events"]:
        raise AssertionError("common firing mismatch")
    fractions = {a: {
        "predicate_match_in_srl_sentence": fraction(counts[a]["raw_predicate_match"], counts[a]["raw_in_srl_sentence"]),
        "both_distinct_given_matched_predicate": fraction(counts[a]["both_distinct"], counts[a]["raw_predicate_match"]),
        "gold_core_both_distinct_capture": fraction(counts[a]["gold_core_both_distinct"], counts[a]["gold_final_AGT_THM"]),
    } for a in arms}
    ci = paired_bootstrap(rows)
    delta = (fractions["LOCAL6"]["both_distinct_given_matched_predicate"]
             - fractions["BROAD"]["both_distinct_given_matched_predicate"])
    enough = counts["LOCAL6"]["raw_predicate_match"] >= 100 and len(matched["LOCAL6"]) >= 30
    signal = (enough and fractions["LOCAL6"]["both_distinct_given_matched_predicate"] >= .40
              and delta >= .10 and ci["lower"] > 0
              and fractions["LOCAL6"]["gold_core_both_distinct_capture"] >= .20)
    status = ("INCONCLUSIVE_SAMPLE" if not enough else
              "LOCAL_SCOPE_WRITE_SIGNAL" if signal else "LOCAL_SCOPE_NO_CONFIRMED_GAIN")
    result = {
        "experiment": "B-18b", "status": status, "scope": "tune_only_raw_local6_vs_broad_srl",
        "counts": {a: dict(counts[a]) for a in arms},
        "fractions": fractions, "delta_both_distinct": delta,
        "paired_bootstrap_95": ci,
        "selection": {
            "common_firing": common_firing,
            "broad_only_firing": counts["BROAD"]["raw_events"] - common_firing,
            "common_site_events_identical": True,
            "common_site_both_distinct": counts["LOCAL6"]["both_distinct"],
            "broad_only_predicate_match": counts["BROAD"]["raw_predicate_match"] - counts["LOCAL6"]["raw_predicate_match"],
            "broad_only_both_distinct": counts["BROAD"]["both_distinct"] - counts["LOCAL6"]["both_distinct"],
        },
        "by_genre": {a: {k: dict(v) for k,v in sorted(genres[a].items())} for a in arms},
        "argument_labels": {a: {k: dict(v) for k,v in labels[a].items()} for a in arms},
        "claim_boundary": "LOCAL6 is a BROAD abstention filter, not a changed binding computation or LM/GLIM-bit gain",
    }
    (HERE / "RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({"status": status, "counts": result["counts"],
                      "fractions": fractions, "delta": delta, "bootstrap": ci,
                      "selection": result["selection"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
