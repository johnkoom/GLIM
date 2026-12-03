"""B-17b fixed FIT count selector, evaluated once on TUNE documents."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
B17A = HERE.parent/"_glim_explicit_role_return_b17a_20260930"
SOURCE = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
LABELS = ("S", "O", "NONE")
ARMS = ("GENRE", "PRED", "RECENCY", "COMBINED", "PAIR", "SWAP")
NOISE = re.compile(r"[^가-힣]+$")
PURE = re.compile(r"[가-힣]+\Z")
SUFFIX = frozenset("은는이가을를의에")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def part_of(docid):
    if hashlib.sha256(("GLIM-B10:" + docid).encode()).digest()[0] % 5 == 0:
        return "HOLDOUT"
    return ("EVAL", "TUNE", "FIT", "FIT", "FIT")[
        hashlib.sha256(("GLIM-B12:" + docid).encode()).digest()[0] % 5
    ]


def documents():
    """Stream all source bytes, but materialize only FIT/TUNE raw forms."""
    with zipfile.ZipFile(SOURCE) as z:
        for filename, genre in (("NXML2502512313.json", "newspaper"),
                                ("SXML2502512312.json", "dialogue")):
            with z.open(filename) as f:
                docid, part, forms = None, None, None
                for prefix, action, value in ijson.parse(f):
                    if prefix == "document.item" and action == "start_map":
                        docid, part, forms = None, None, []
                    elif prefix == "document.item.id" and action == "string":
                        docid, part = value, part_of(value)
                    elif prefix == "document.item.sentence.item.form" and action == "string":
                        if docid is None:
                            raise AssertionError("form precedes document id")
                        if part in ("FIT", "TUNE"):
                            forms.append(value)
                    elif prefix == "document.item" and action == "end_map" and part in ("FIT", "TUNE"):
                        yield docid, part, genre, forms


def clean(token):
    word = NOISE.sub("", token)
    return word if PURE.fullmatch(word) else None


def previous_state(form):
    words = form.split()
    if not words:
        return None
    predicate = clean(words[-1])
    if predicate is None or len(predicate) < 2:
        return None
    s = o = s_idx = o_idx = None
    for j, original in enumerate(words[:-1]):
        word = clean(original)
        if word is None or len(word) < 3:
            continue
        if word[-1] in "은는이가":
            s, s_idx = word[:-1], j
        elif word[-1] in "을를":
            o, o_idx = word[:-1], j
    if s is None or o is None or s == o:
        return None
    return predicate, s, o, "S" if s_idx > o_idx else "O"


def returning_role(token, s, o):
    word = clean(token)
    if word is None:
        return None
    hits = []
    for label, stem in (("S", s), ("O", o)):
        if word == stem or (len(word) == len(stem)+1 and word.startswith(stem)
                            and word[-1] in SUFFIX):
            hits.append(label)
    return hits[0] if len(hits) == 1 else None


def extract(docid, genre, forms):
    for i in range(len(forms)-1):
        state = previous_state(forms[i])
        if state is None:
            continue
        predicate, s, o, last_role = state
        target = "NONE"
        for token in forms[i+1].split():
            label = returning_role(token, s, o)
            if label is not None:
                target = label
                break
        yield {"document_id": docid, "genre": genre, "sentence_index": i+1,
               "predicate": predicate, "subject": s, "object": o,
               "last_role": last_role, "label": target}


def learn(rows):
    counts = {
        "genre": defaultdict(Counter), "predicate": defaultdict(Counter),
        "recency": defaultdict(Counter), "combined": defaultdict(Counter),
        "pair": defaultdict(Counter),
    }
    for r in rows:
        y, g, p, z = r["label"], r["genre"], r["predicate"], r["last_role"]
        counts["genre"][g][y] += 1
        counts["predicate"][p][y] += 1
        counts["recency"][(g,z)][y] += 1
        counts["combined"][(p,z)][y] += 1
        counts["pair"][(p,r["subject"],r["object"])][y] += 1
    return counts


def blend(cell, prior, strength):
    n = sum(cell.values())
    return {y: (cell[y]+strength*prior[y])/(n+strength) for y in LABELS}


def distributions(r, tables):
    g, p, z = r["genre"], r["predicate"], r["last_role"]
    cg = tables["genre"][g]
    n = sum(cg.values())
    genre = {y: (cg[y]+.5)/(n+1.5) for y in LABELS}
    pred = blend(tables["predicate"][p], genre, 20.)
    recent = blend(tables["recency"][(g,z)], genre, 20.)
    combined = blend(tables["combined"][(p,z)], pred, 20.)
    pair = blend(tables["pair"][(p,r["subject"],r["object"])], pred, 20.)
    swapped = {"S": combined["O"], "O": combined["S"], "NONE": combined["NONE"]}
    q = {"GENRE": genre, "PRED": pred, "RECENCY": recent,
         "COMBINED": combined, "PAIR": pair, "SWAP": swapped}
    if not all(abs(sum(values.values())-1) < 1e-12 for values in q.values()):
        raise AssertionError("un-normalized class distribution")
    return q


def score(r, tables):
    dist = distributions(r, tables)
    y = r["label"]
    return {
        arm: {"probabilities": p, "all_bits": -math.log2(p[y]),
              "positive_bits": (
                  -math.log2(p[y]/(p["S"]+p["O"])) if y != "NONE" else None
              )}
        for arm, p in dist.items()
    }


def summarize(rows):
    d = {"events": len(rows), "documents": len({r["document_id"] for r in rows}),
         "S": sum(r["label"] == "S" for r in rows),
         "O": sum(r["label"] == "O" for r in rows),
         "NONE": sum(r["label"] == "NONE" for r in rows)}
    for arm in ARMS:
        d[arm+"_all_total_bits"] = sum(r["scores"][arm]["all_bits"] for r in rows)
        d[arm+"_all_bits_per_event"] = d[arm+"_all_total_bits"]/len(rows) if rows else None
        positives = [r for r in rows if r["label"] != "NONE"]
        d[arm+"_positive_total_bits"] = sum(
            r["scores"][arm]["positive_bits"] for r in positives
        )
        d[arm+"_positive_bits_per_event"] = (
            d[arm+"_positive_total_bits"]/len(positives) if positives else None
        )
    return d


def interval(positive_rows):
    by_doc = defaultdict(Counter)
    for r in positive_rows:
        d = by_doc[r["document_id"]]
        d["n"] += 1
        for arm in ARMS:
            d[arm] += r["scores"][arm]["positive_bits"]
    docs = list(by_doc.values())
    rng = random.Random(1710)
    comparisons = {arm: [] for arm in ARMS if arm != "COMBINED"}
    for _ in range(1000):
        sample = [docs[rng.randrange(len(docs))] for __ in docs]
        n = sum(x["n"] for x in sample)
        for arm in comparisons:
            comparisons[arm].append(sum(x[arm]-x["COMBINED"] for x in sample)/n)
    return {arm: {"lower_2p5": sorted(xs)[24], "upper_97p5": sorted(xs)[974]}
            for arm, xs in comparisons.items()}


def main():
    lock = json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    for key, path in (
        ("source_sha256", SOURCE),
        ("b17a_contract_sha256", B17A/"CONTRACT.md"),
        ("b17a_run_sha256", B17A/"run.py"),
        ("b17a_result_sha256", B17A/"RESULT.json"),
        ("contract_sha256", HERE/"CONTRACT.md"),
        ("run_sha256", HERE/"run.py"),
        ("audit_sha256", HERE/"audit.py"),
        ("watch_sha256", HERE/"watch.py"),
    ):
        if sha(path) != lock[key]:
            raise RuntimeError("locked input changed: "+key)
    fit, tune = [], []
    split_docs = Counter()
    tune_raw_chars = 0
    for docid, part, genre, forms in documents():
        split_docs[part] += 1
        if part == "TUNE":
            tune_raw_chars += sum(map(len, forms))
        (fit if part == "FIT" else tune).extend(extract(docid, genre, forms))
    b17a = json.loads((B17A/"RESULT.json").read_text(encoding="utf8"))
    fit_labels = Counter(r["label"] for r in fit)
    if (len(fit) != b17a["metrics"]["eligible_events"]
        or fit_labels["S"] != b17a["metrics"]["S_first_events"]
        or fit_labels["O"] != b17a["metrics"]["O_first_events"]
        or fit_labels["NONE"] != b17a["metrics"]["no_exact_return"]):
        raise AssertionError("B-17a FIT extraction not reproduced")
    tables = learn(fit)
    seen_pairs = {(r["predicate"],r["subject"],r["object"]) for r in fit}
    seen_pred = {r["predicate"] for r in fit}
    for r in tune:
        r["unseen_pair"] = (r["predicate"],r["subject"],r["object"]) not in seen_pairs
        r["seen_predicate"] = r["predicate"] in seen_pred
        r["scores"] = score(r, tables)
    primary = [r for r in tune if r["unseen_pair"] and r["seen_predicate"]]
    positive = [r for r in primary if r["label"] != "NONE"]
    groups = {"primary_all": summarize(primary), "primary_positive": summarize(positive),
              "all_tune": summarize(tune)}
    for genre in ("newspaper", "dialogue"):
        groups["genre_"+genre] = summarize([r for r in primary if r["genre"] == genre])
    ci = interval(positive) if positive else {}
    gains = {
        arm: ((groups["primary_positive"][arm+"_positive_total_bits"]-
               groups["primary_positive"]["COMBINED_positive_total_bits"])/len(positive)
              if positive else None)
        for arm in ARMS if arm != "COMBINED"
    }
    sufficient = (len(positive) >= 80 and groups["primary_positive"]["S"] >= 25
                  and groups["primary_positive"]["O"] >= 25
                  and groups["primary_positive"]["documents"] >= 20)
    if not sufficient:
        status = "INCONCLUSIVE_SAMPLE"
    elif (all(gains[arm] >= .020 and ci[arm]["lower_2p5"] > 0 for arm in gains)
          and groups["primary_all"]["COMBINED_all_total_bits"] <
              groups["primary_all"]["GENRE_all_total_bits"]):
        status = "DIRECTIONAL_SOURCE_SIGNAL"
    elif any(gain > 0 for gain in gains.values()):
        status = "LIMITED_SIGNAL"
    else:
        status = "NO_DIRECTIONAL_GAIN_IN_SCOPE"
    result = {
        "experiment": "B-17b", "status": status,
        "scope": "fit_train_tune_eval_raw_surface_source_selection_only",
        "split_documents": dict(split_docs), "fit_events": len(fit),
        "fit_label_counts": dict(fit_labels), "tune_events": len(tune),
        "tune_raw_characters": tune_raw_chars, "groups": groups,
        "primary_positive_gains_bits_per_event": gains,
        "primary_positive_bootstrap_95pct": ci,
        "primary_input_sufficient": sufficient,
        "primary_combined_vs_genre_task_bits_per_raw_char": (
            groups["primary_all"]["GENRE_all_total_bits"]-
            groups["primary_all"]["COMBINED_all_total_bits"]
        )/tune_raw_chars,
        "claim_boundary": "3-way future-role proxy task, not whole-word LM, GLIM ownership, or Transformer comparison",
    }
    (HERE/"RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                    encoding="utf8")
    with (HERE/"TUNE_ROWS.jsonl").open("w", encoding="utf8") as f:
        for row in tune:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n")
    print(json.dumps({"status": status, "split_documents": dict(split_docs),
                      "tune_events": len(tune), "primary": groups["primary_positive"],
                      "gains": gains}, ensure_ascii=False))


if __name__ == "__main__":
    main()
