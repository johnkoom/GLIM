"""B-17b independent source extraction and fixed probability recount."""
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
ZIP = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
CLASSES = ("S", "O", "NONE")
ARMS = ("GENRE", "PRED", "RECENCY", "COMBINED", "PAIR", "SWAP")


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while data := f.read(1048576):
            h.update(data)
    return h.hexdigest()


def split(docid):
    if hashlib.sha256(("GLIM-B10:" + docid).encode("utf8")).digest()[0] % 5 == 0:
        return "HOLDOUT"
    x = hashlib.sha256(("GLIM-B12:" + docid).encode("utf8")).digest()[0] % 5
    return ("EVAL", "TUNE", "FIT", "FIT", "FIT")[x]


def documents():
    with zipfile.ZipFile(ZIP) as archive:
        for member, genre in (("NXML2502512313.json", "newspaper"),
                              ("SXML2502512312.json", "dialogue")):
            with archive.open(member) as inp:
                docid, location, forms = None, None, None
                for path, event, value in ijson.parse(inp):
                    if path == "document.item" and event == "start_map":
                        docid, location, forms = None, None, []
                    elif path == "document.item.id" and event == "string":
                        docid, location = value, split(value)
                    elif path == "document.item.sentence.item.form" and event == "string":
                        if docid is None:
                            raise AssertionError("form before id")
                        if location in ("FIT", "TUNE"):
                            forms.append(value)
                    elif path == "document.item" and event == "end_map" and location in ("FIT", "TUNE"):
                        yield docid, location, genre, forms


def normalize(original):
    j = len(original)
    while j and not ("가" <= original[j-1] <= "힣"):
        j -= 1
    v = original[:j]
    return v if v and re.fullmatch("[가-힣]+", v) else None


def prior(form):
    tokens = re.findall(r"\S+", form)
    if not tokens:
        return None
    p = normalize(tokens[-1])
    if not p or len(p) < 2:
        return None
    s = o = si = oi = None
    for i, raw in enumerate(tokens[:-1]):
        v = normalize(raw)
        if v is None or len(v) < 3:
            continue
        if v[-1] in ("은", "는", "이", "가"):
            s, si = v[:-1], i
        elif v[-1] in ("을", "를"):
            o, oi = v[:-1], i
    if s is None or o is None or s == o:
        return None
    return p, s, o, "S" if si > oi else "O"


def matching(token, s, o):
    v = normalize(token)
    if v is None:
        return None
    matched = []
    for label, stem in (("S", s), ("O", o)):
        if v == stem or v in (stem+suffix for suffix in "은는이가을를의에"):
            matched.append(label)
    return matched[0] if len(matched) == 1 else None


def events(docid, genre, forms):
    for i in range(len(forms)-1):
        previous = prior(forms[i])
        if previous is None:
            continue
        p, s, o, last = previous
        label = "NONE"
        for token in re.findall(r"\S+", forms[i+1]):
            hit = matching(token, s, o)
            if hit:
                label = hit
                break
        yield {"document_id": docid, "genre": genre, "sentence_index": i+1,
               "predicate": p, "subject": s, "object": o,
               "last_role": last, "label": label}


def collect(rows):
    d = {
        "genre": defaultdict(Counter), "pred": defaultdict(Counter),
        "last": defaultdict(Counter), "joined": defaultdict(Counter),
        "pair": defaultdict(Counter),
    }
    for row in rows:
        g, p, z, y = row["genre"], row["predicate"], row["last_role"], row["label"]
        d["genre"][g][y] += 1
        d["pred"][p][y] += 1
        d["last"][(g,z)][y] += 1
        d["joined"][(p,z)][y] += 1
        d["pair"][(p,row["subject"],row["object"])][y] += 1
    return d


def smooth(cell, base):
    count = sum(cell.values())
    return {y: (cell[y]+20*base[y])/(count+20) for y in CLASSES}


def probs(row, counts):
    g, p, z = row["genre"], row["predicate"], row["last_role"]
    cell = counts["genre"][g]
    n = sum(cell.values())
    genre = {y: (cell[y]+.5)/(n+1.5) for y in CLASSES}
    pred = smooth(counts["pred"][p], genre)
    last = smooth(counts["last"][(g,z)], genre)
    joined = smooth(counts["joined"][(p,z)], pred)
    pair = smooth(counts["pair"][(p,row["subject"],row["object"])], pred)
    return {"GENRE": genre, "PRED": pred, "RECENCY": last, "COMBINED": joined,
            "PAIR": pair,
            "SWAP": {"S": joined["O"], "O": joined["S"], "NONE": joined["NONE"]}}


def score(row, counts):
    dist = probs(row, counts)
    y = row["label"]
    return {name: {
        "probabilities": distribution,
        "all_bits": -math.log2(distribution[y]),
        "positive_bits": (
            -math.log2(distribution[y]/(distribution["S"]+distribution["O"]))
            if y != "NONE" else None
        ),
    } for name, distribution in dist.items()}


def summarize(rows):
    d = {"events": len(rows), "documents": len({r["document_id"] for r in rows}),
         "S": sum(r["label"] == "S" for r in rows),
         "O": sum(r["label"] == "O" for r in rows),
         "NONE": sum(r["label"] == "NONE" for r in rows)}
    positive = [r for r in rows if r["label"] != "NONE"]
    for arm in ARMS:
        all_bits = sum(r["scores"][arm]["all_bits"] for r in rows)
        positive_bits = sum(r["scores"][arm]["positive_bits"] for r in positive)
        d[arm+"_all_total_bits"] = all_bits
        d[arm+"_all_bits_per_event"] = all_bits/len(rows) if rows else None
        d[arm+"_positive_total_bits"] = positive_bits
        d[arm+"_positive_bits_per_event"] = (
            positive_bits/len(positive) if positive else None
        )
    return d


def interval(rows):
    docs = defaultdict(Counter)
    for row in rows:
        d = docs[row["document_id"]]
        d["n"] += 1
        for arm in ARMS:
            d[arm] += row["scores"][arm]["positive_bits"]
    values = list(docs.values())
    rng = random.Random(1710)
    gaps = {arm: [] for arm in ARMS if arm != "COMBINED"}
    for _ in range(1000):
        sample = [values[rng.randrange(len(values))] for __ in values]
        n = sum(x["n"] for x in sample)
        for arm in gaps:
            gaps[arm].append(sum(x[arm]-x["COMBINED"] for x in sample)/n)
    return {arm: {"lower_2p5": sorted(xs)[24], "upper_97p5": sorted(xs)[974]}
            for arm, xs in gaps.items()}


def nested_equal(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(
            nested_equal(v, b[k]) for k, v in a.items()
        )
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(
            nested_equal(x,y) for x,y in zip(a,b)
        )
    if isinstance(a, (int,float)) and not isinstance(a, bool):
        return isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-8)
    return a == b


def main():
    lock = json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    hashes = {
        k: digest(path) == lock[k] for k,path in (
            ("source_sha256", ZIP), ("b17a_contract_sha256", B17A/"CONTRACT.md"),
            ("b17a_run_sha256", B17A/"run.py"),
            ("b17a_result_sha256", B17A/"RESULT.json"),
            ("contract_sha256", HERE/"CONTRACT.md"),
            ("run_sha256", HERE/"run.py"), ("audit_sha256", HERE/"audit.py"),
            ("watch_sha256", HERE/"watch.py"),
        )
    }
    fit, tune = [], []
    doc_counts = Counter()
    tune_chars = 0
    for docid, part, genre, forms in documents():
        doc_counts[part] += 1
        if part == "TUNE":
            tune_chars += sum(len(s) for s in forms)
        (fit if part == "FIT" else tune).extend(events(docid, genre, forms))
    fit_counts = Counter(x["label"] for x in fit)
    tables = collect(fit)
    seen_pair = {(r["predicate"],r["subject"],r["object"]) for r in fit}
    seen_pred = {r["predicate"] for r in fit}
    for row in tune:
        row["unseen_pair"] = (row["predicate"],row["subject"],row["object"]) not in seen_pair
        row["seen_predicate"] = row["predicate"] in seen_pred
        row["scores"] = score(row, tables)
    primary = [x for x in tune if x["unseen_pair"] and x["seen_predicate"]]
    positive = [x for x in primary if x["label"] != "NONE"]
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
    enough = (len(positive) >= 80 and groups["primary_positive"]["S"] >= 25
              and groups["primary_positive"]["O"] >= 25
              and groups["primary_positive"]["documents"] >= 20)
    if not enough:
        status = "INCONCLUSIVE_SAMPLE"
    elif (all(gains[k] >= .020 and ci[k]["lower_2p5"] > 0 for k in gains)
          and groups["primary_all"]["COMBINED_all_total_bits"] <
              groups["primary_all"]["GENRE_all_total_bits"]):
        status = "DIRECTIONAL_SOURCE_SIGNAL"
    elif any(v > 0 for v in gains.values()):
        status = "LIMITED_SIGNAL"
    else:
        status = "NO_DIRECTIONAL_GAIN_IN_SCOPE"
    expected = json.loads((HERE/"RESULT.json").read_text(encoding="utf8"))
    trace = [json.loads(line) for line in
             (HERE/"TUNE_ROWS.jsonl").read_text(encoding="utf8").splitlines()]
    checks = {
        "split": dict(doc_counts) == expected["split_documents"],
        "fit_b17a": (len(fit) == expected["fit_events"] and
                     dict(fit_counts) == expected["fit_label_counts"]),
        "tune_count_chars": len(tune) == expected["tune_events"] and
                            tune_chars == expected["tune_raw_characters"],
        "every_tune_row": nested_equal(tune, trace),
        "groups": nested_equal(groups, expected["groups"]),
        "interval": nested_equal(ci, expected["primary_positive_bootstrap_95pct"]),
        "gains": nested_equal(gains, expected["primary_positive_gains_bits_per_event"]),
        "gate": status == expected["status"] and enough == expected["primary_input_sufficient"],
    }
    result = {"status": "PASS" if all(hashes.values()) and all(checks.values()) else "FAIL",
              "hashes": hashes, "checks": checks, "recounted_tune_events": len(tune)}
    (HERE/"AUDIT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                   encoding="utf8")
    print(json.dumps(result))
    if result["status"] != "PASS":
        raise AssertionError("B-17b independent audit failed")


if __name__ == "__main__":
    main()
