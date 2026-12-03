"""B-17c frozen B-17b recency selector on the EVAL document split."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

ROOT = Path(__file__).resolve().parent
B17A = ROOT.parent/"_glim_explicit_role_return_b17a_20260930"
B17B = ROOT.parent/"_glim_explicit_role_selector_b17b_20260930"
SOURCE = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
spec = importlib.util.spec_from_file_location("b17b_frozen", B17B/"run.py")
b17b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b17b)
ARMS = ("GENRE", "RECENCY", "SWAP_RECENCY")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def documents():
    with zipfile.ZipFile(SOURCE) as z:
        for member, genre in (("NXML2502512313.json", "newspaper"),
                              ("SXML2502512312.json", "dialogue")):
            with z.open(member) as f:
                docid, part, forms = None, None, None
                for path, event, value in ijson.parse(f):
                    if path == "document.item" and event == "start_map":
                        docid, part, forms = None, None, []
                    elif path == "document.item.id" and event == "string":
                        docid, part = value, b17b.part_of(value)
                    elif path == "document.item.sentence.item.form" and event == "string":
                        if docid is None:
                            raise AssertionError("form before id")
                        if part in ("FIT", "EVAL"):
                            forms.append(value)
                    elif path == "document.item" and event == "end_map" and part in ("FIT", "EVAL"):
                        yield docid, part, genre, forms


def evaluate(row, tables):
    q = b17b.distributions(row, tables)
    probs = {
        "GENRE": q["GENRE"],
        "RECENCY": q["RECENCY"],
        "SWAP_RECENCY": {
            "S": q["RECENCY"]["O"], "O": q["RECENCY"]["S"],
            "NONE": q["RECENCY"]["NONE"],
        },
    }
    y = row["label"]
    return {
        arm: {
            "probabilities": p,
            "all_bits": -math.log2(p[y]),
            "positive_bits": (
                -math.log2(p[y]/(p["S"]+p["O"])) if y != "NONE" else None
            ),
        }
        for arm,p in probs.items()
    }


def summary(rows):
    positive = [r for r in rows if r["label"] != "NONE"]
    result = {"events": len(rows), "documents": len({r["document_id"] for r in rows}),
              "S": sum(r["label"] == "S" for r in rows),
              "O": sum(r["label"] == "O" for r in rows),
              "NONE": sum(r["label"] == "NONE" for r in rows)}
    for arm in ARMS:
        total = sum(r["scores"][arm]["all_bits"] for r in rows)
        pos = sum(r["scores"][arm]["positive_bits"] for r in positive)
        result[arm+"_all_total_bits"] = total
        result[arm+"_all_bits_per_event"] = total/len(rows) if rows else None
        result[arm+"_positive_total_bits"] = pos
        result[arm+"_positive_bits_per_event"] = pos/len(positive) if positive else None
    return result


def interval(rows, comparison, suffix, seed):
    per_doc = defaultdict(lambda: [0, 0.])
    for r in rows:
        d = per_doc[r["document_id"]]
        d[0] += 1
        d[1] += r["scores"][comparison][suffix]-r["scores"]["RECENCY"][suffix]
    docs = list(per_doc.values())
    rng = random.Random(seed)
    samples = []
    for _ in range(1000):
        picked = [docs[rng.randrange(len(docs))] for __ in docs]
        samples.append(sum(x[1] for x in picked)/sum(x[0] for x in picked))
    samples.sort()
    return {"lower_2p5": samples[24], "upper_97p5": samples[974]}


def main():
    lock = json.loads((ROOT/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    for key,path in (
        ("source_sha256", SOURCE),
        ("b17a_result_sha256", B17A/"RESULT.json"),
        ("b17b_run_sha256", B17B/"run.py"),
        ("b17b_audit_sha256", B17B/"audit.py"),
        ("b17b_result_sha256", B17B/"RESULT.json"),
        ("contract_sha256", ROOT/"CONTRACT.md"),
        ("run_sha256", ROOT/"run.py"), ("audit_sha256", ROOT/"audit.py"),
        ("watch_sha256", ROOT/"watch.py"),
    ):
        if sha(path) != lock[key]:
            raise RuntimeError("locked input mismatch: "+key)
    fit, evaluation = [], []
    docs = Counter()
    eval_raw_chars = 0
    for docid, part, genre, forms in documents():
        docs[part] += 1
        if part == "EVAL":
            eval_raw_chars += sum(len(x) for x in forms)
        (fit if part == "FIT" else evaluation).extend(b17b.extract(docid, genre, forms))
    ref = json.loads((B17A/"RESULT.json").read_text(encoding="utf8"))
    fit_counts = Counter(r["label"] for r in fit)
    if len(fit) != ref["metrics"]["eligible_events"] or any(
        fit_counts[y] != ref["metrics"][metric] for y,metric in (
            ("S","S_first_events"), ("O","O_first_events"), ("NONE","no_exact_return"))
    ):
        raise AssertionError("FIT does not reproduce B-17a")
    model = b17b.learn(fit)
    seen_pairs = {(r["predicate"],r["subject"],r["object"]) for r in fit}
    seen_predicates = {r["predicate"] for r in fit}
    for r in evaluation:
        r["unseen_pair"] = (r["predicate"],r["subject"],r["object"]) not in seen_pairs
        r["seen_predicate"] = r["predicate"] in seen_predicates
        r["scores"] = evaluate(r, model)
    primary = [r for r in evaluation if r["unseen_pair"] and r["seen_predicate"]]
    positive = [r for r in primary if r["label"] != "NONE"]
    all_unseen = [r for r in evaluation if r["unseen_pair"]]
    groups = {"primary_all": summary(primary), "primary_positive": summary(positive),
              "all_unseen": summary(all_unseen), "all_eval": summary(evaluation)}
    for genre in ("newspaper","dialogue"):
        groups["genre_"+genre] = summary([r for r in primary if r["genre"] == genre])
    gains = {
        "all_genre_minus_recency": (
            groups["primary_all"]["GENRE_all_total_bits"]-
            groups["primary_all"]["RECENCY_all_total_bits"]
        )/len(primary) if primary else None,
        "positive_genre_minus_recency": (
            groups["primary_positive"]["GENRE_positive_total_bits"]-
            groups["primary_positive"]["RECENCY_positive_total_bits"]
        )/len(positive) if positive else None,
        "positive_swap_minus_recency": (
            groups["primary_positive"]["SWAP_RECENCY_positive_total_bits"]-
            groups["primary_positive"]["RECENCY_positive_total_bits"]
        )/len(positive) if positive else None,
    }
    intervals = {
        "all_genre_minus_recency": interval(primary,"GENRE","all_bits",1713),
        "positive_genre_minus_recency": interval(positive,"GENRE","positive_bits",1714),
        "positive_swap_minus_recency": interval(positive,"SWAP_RECENCY","positive_bits",1715),
    } if positive else {}
    sufficient = (
        len(primary) >= 500 and len(positive) >= 80
        and groups["primary_positive"]["S"] >= 25
        and groups["primary_positive"]["O"] >= 25
        and groups["primary_positive"]["documents"] >= 20
    )
    thresholds = {"all_genre_minus_recency": .010,
                  "positive_genre_minus_recency": .050,
                  "positive_swap_minus_recency": .050}
    if not sufficient:
        status = "INCONCLUSIVE_SAMPLE"
    elif all(gains[k] >= thresholds[k] and intervals[k]["lower_2p5"] > 0 for k in thresholds):
        status = "RECENCY_SOURCE_REPLICATION"
    elif any(value > 0 for value in gains.values()):
        status = "LIMITED_REPLICATION"
    else:
        status = "NO_REPLICATION"
    result = {
        "experiment": "B-17c", "status": status,
        "scope": "frozen_fit_recency_development_eval",
        "split_documents": dict(docs), "fit_events": len(fit),
        "fit_label_counts": dict(fit_counts),
        "eval_events": len(evaluation), "eval_raw_characters": eval_raw_chars,
        "groups": groups, "gains_bits_per_event": gains,
        "document_bootstrap_95pct": intervals,
        "input_sufficient": sufficient, "thresholds": thresholds,
        "primary_genre_minus_recency_task_bits_per_raw_char": (
            groups["primary_all"]["GENRE_all_total_bits"]-
            groups["primary_all"]["RECENCY_all_total_bits"]
        )/eval_raw_chars,
        "claim_boundary": "development replication of 3-class proxy; not full LM BPC or GLIM bit ownership",
    }
    (ROOT/"RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                    encoding="utf8")
    with (ROOT/"EVAL_ROWS.jsonl").open("w", encoding="utf8") as f:
        for row in evaluation:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n")
    print(json.dumps({"status": status, "primary": groups["primary_positive"],
                      "gains": gains, "intervals": intervals}, ensure_ascii=False))


if __name__ == "__main__":
    main()
