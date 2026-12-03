"""B-12 fixed CPU diagnostic: predictive value of a causal role register."""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import random
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
SOURCE = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
MEMBERS = (("NXML2502512313.json", "newspaper"), ("SXML2502512312.json", "dialogue"))
GRID = ((0., 0.), (.25, 0.), (.5, 0.), (.25, .25), (.5, .25))
VOCAB = 11172
ALPHA, BETA, GAMMA = 20., 50., 20.
ROLE_S = frozenset("은는이가")
ROLE_O = frozenset("을를")
WORD_RE = re.compile(r"\S+")
KOREAN_RE = re.compile(r"[가-힣]+")
END_NOISE_RE = re.compile(r"[^가-힣]+$")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def partition(docid):
    if hashlib.sha256(("GLIM-B10:" + docid).encode()).digest()[0] % 5 == 0:
        return "HOLDOUT"
    return ("EVAL", "TUNE", "FIT", "FIT", "FIT")[(
        hashlib.sha256(("GLIM-B12:" + docid).encode()).digest()[0] % 5)]


def docs():
    """Only materialize raw sentence.form for non-HOLDOUT documents."""
    with zipfile.ZipFile(SOURCE) as archive:
        for member, genre in MEMBERS:
            with archive.open(member) as f:
                docid = None
                forms = None
                keep = False
                for prefix, event, value in ijson.parse(f):
                    if prefix == "document.item" and event == "start_map":
                        docid, forms, keep = None, [], False
                    elif prefix == "document.item.id" and event == "string":
                        docid = value
                        keep = partition(docid) != "HOLDOUT"
                    elif prefix == "document.item.sentence.item.form" and event == "string":
                        if docid is None:
                            raise ValueError("Source form before document ID")
                        if keep:
                            forms.append(value)
                    elif prefix == "document.item" and event == "end_map":
                        if keep:
                            yield docid, genre, forms


def last_hangul(token):
    for c in reversed(token or ""):
        if "가" <= c <= "힣":
            return c
    return None


def written_role(token):
    clean = END_NOISE_RE.sub("", token)
    if len(clean) < 2 or not KOREAN_RE.fullmatch(clean):
        return None, None
    marker = clean[-1]
    if marker in ROLE_S:
        return "subject", clean[:-1]
    if marker in ROLE_O:
        return "object", clean[:-1]
    return None, None


def events(docid, genre, forms):
    prev1 = prev2 = prev3 = subject = object_ = None
    subject_at = object_at = None
    position = 0
    for form in forms:
        for match in WORD_RE.finditer(form):
            token = match.group()
            if "가" <= token[0] <= "힣":
                yield {"document_id": docid, "genre": genre, "y": token[0], "token": token,
                       "prev": prev1, "tail": last_hangul(prev1), "lag2": prev2,
                       "lag3": prev3, "subject": subject, "object": object_,
                       "subject_age": position-subject_at if subject_at is not None else None,
                       "object_age": position-object_at if object_at is not None else None}
            role, stem = written_role(token)
            if role == "subject":
                subject, subject_at = stem, position
            elif role == "object":
                object_, object_at = stem, position
            prev1, prev2, prev3 = token, prev1, prev2
            position += 1


def fresh_model():
    names = ("tail", "prev", "subject", "object", "lag2", "lag3")
    return {"global": Counter(), "global_total": 0,
            "counts": {name: defaultdict(Counter) for name in names},
            "totals": {name: Counter() for name in names}, "fit_vocab": set()}


def train(model, e):
    y = e["y"]
    model["global"][y] += 1
    model["global_total"] += 1
    model["fit_vocab"].add(e["token"])
    for name in model["counts"]:
        key = e[name]
        if key is not None:
            model["counts"][name][key][y] += 1
            model["totals"][name][key] += 1


def probability(model, e):
    y = e["y"]
    pg = (model["global"].get(y, 0) + .1) / (model["global_total"] + .1*VOCAB)

    def smoothed(name, prior, strength):
        key = e[name]
        if key is None:
            return prior
        n = model["totals"][name].get(key, 0)
        if not n:
            return prior
        return (model["counts"][name][key].get(y, 0) + strength*prior) / (n+strength)

    ptail = smoothed("tail", pg, BETA)
    base = smoothed("prev", ptail, ALPHA)
    feature = {name: smoothed(name, base, GAMMA)
               for name in ("subject", "object", "lag2", "lag3")}
    return base, feature


def mixture(base, a, b, first, second):
    return (1.-a-b)*base + a*first + b*second


def jline(f, obj):
    f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")


def model_digest(model):
    h = hashlib.sha256()
    def add(row):
        h.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
    add(["global_total", model["global_total"]])
    for y, count in sorted(model["global"].items()):
        add(["global", y, count])
    for name in sorted(model["counts"]):
        for key, outcomes in sorted(model["counts"][name].items()):
            for y, count in sorted(outcomes.items()):
                add([name, key, y, count])
    for token in sorted(model["fit_vocab"]):
        add(["fit_vocab", token])
    return h.hexdigest()


def select_weights(model, filename):
    score = {"ROLE": [0.]*len(GRID), "RECENCY": [0.]*len(GRID)}
    n = 0
    with filename.open(encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            base, p = probability(model, e)
            for i, (a, b) in enumerate(GRID):
                role = mixture(base, a, b, p["subject"], p["object"])
                rec = mixture(base, a, b, p["lag2"], p["lag3"])
                score["ROLE"][i] -= math.log2(role)
                score["RECENCY"][i] -= math.log2(rec)
            n += 1
    chosen = {name: min(range(len(GRID)), key=lambda i: score[name][i])
              for name in score}
    return {"events": n, "weights": {name: GRID[i] for name, i in chosen.items()},
            "losses": score, "chosen_index": chosen}


def score_eval(model, filename, selected):
    doc = defaultdict(lambda: Counter())
    groups = defaultdict(Counter)
    count = Counter()
    role_weights = selected["weights"]["ROLE"]
    rec_weights = selected["weights"]["RECENCY"]
    with filename.open(encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            base, p = probability(model, e)
            role = mixture(base, *role_weights, p["subject"], p["object"])
            rec = mixture(base, *rec_weights, p["lag2"], p["lag3"])
            values = {"base_bits": -math.log2(base), "role_bits": -math.log2(role),
                      "recency_bits": -math.log2(rec)}
            active = e["subject"] is not None or e["object"] is not None
            stale = any(age is not None and age > 3 for age in
                        (e["subject_age"], e["object_age"]))
            novel = e["token"] not in model["fit_vocab"]
            tags = ["all", e["genre"], "active" if active else "inactive",
                    "stale" if stale else "fresh_or_inactive",
                    "novel_word" if novel else "seen_word"]
            d = doc[e["document_id"]]
            d["events"] += 1
            for name, value in values.items():
                d[name] += value
            for tag in tags:
                g = groups[tag]
                g["events"] += 1
                for name, value in values.items():
                    g[name] += value
            count["events"] += 1
            if active:
                count["active"] += 1
            if stale:
                count["stale"] += 1
            if novel:
                count["novel_word"] += 1
    return doc, groups, count


def intervals(docs_by_id):
    docs = list(docs_by_id.values())
    rng = random.Random(1209)
    diffs = {"BASE-ROLE": [], "RECENCY-ROLE": []}
    for _ in range(1000):
        sample = [docs[rng.randrange(len(docs))] for _ in docs]
        n = sum(x["events"] for x in sample)
        diffs["BASE-ROLE"].append(sum(x["base_bits"]-x["role_bits"] for x in sample)/n)
        diffs["RECENCY-ROLE"].append(sum(x["recency_bits"]-x["role_bits"] for x in sample)/n)
    return {name: {"lower_2p5": sorted(values)[24], "upper_97p5": sorted(values)[974]}
            for name, values in diffs.items()}


def main():
    started = time.perf_counter()
    lock = {"source": str(SOURCE), "source_bytes": SOURCE.stat().st_size,
            "source_sha256": sha(SOURCE),
            "files": {name: sha(HERE/name) for name in
                      ("CONTRACT.md", "run.py", "audit.py", "watch.py")}}
    (HERE/"SOURCE_LOCK.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    model = fresh_model()
    source_stats = defaultdict(Counter)
    with (HERE/"TUNE_EVENTS.jsonl").open("w", encoding="utf-8") as tune, \
         (HERE/"EVAL_EVENTS.jsonl").open("w", encoding="utf-8") as evalfd:
        for docid, genre, forms in docs():
            split = partition(docid)
            key = f"{split}/{genre}"
            source_stats[key]["documents"] += 1
            source_stats[key]["sentences"] += len(forms)
            source_stats[key]["source_form_chars"] += sum(len(x) for x in forms)
            for e in events(docid, genre, forms):
                source_stats[key]["targets"] += 1
                if split == "FIT":
                    train(model, e)
                elif split == "TUNE":
                    jline(tune, e)
                else:
                    jline(evalfd, e)
    with (HERE/"MODEL.pkl").open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    digest = model_digest(model)
    selected = select_weights(model, HERE/"TUNE_EVENTS.jsonl")
    per_doc, groups, counts = score_eval(model, HERE/"EVAL_EVENTS.jsonl", selected)
    with (HERE/"EVAL_BY_DOC.jsonl").open("w", encoding="utf-8") as f:
        for docid in sorted(per_doc):
            jline(f, {"document_id": docid, **per_doc[docid]})
    n = counts["events"]
    all_ = groups["all"]
    improvement = {"BASE-ROLE": (all_["base_bits"]-all_["role_bits"])/n,
                   "RECENCY-ROLE": (all_["recency_bits"]-all_["role_bits"])/n}
    ci = intervals(per_doc)
    if counts["active"] < 1000 or counts["stale"] < 1000:
        status = "INCONCLUSIVE_SAMPLE"
    elif all(improvement[x] >= .010 and ci[x]["lower_2p5"] > 0 for x in improvement):
        status = "ROLE_SIGNAL_PASS"
    elif any(improvement[x] > 0 for x in improvement):
        status = "LIMITED_SIGNAL"
    else:
        status = "NO_GAIN_IN_SCOPE"
    cell_counts = {name: sum(len(c) for c in table.values())
                   for name, table in model["counts"].items()}
    result = {"status": status, "seconds": time.perf_counter()-started,
              "source_sha256": lock["source_sha256"], "source_stats": {
                  x: dict(y) for x, y in source_stats.items()},
              "model": {"fit_events": model["global_total"], "fit_vocabulary": len(model["fit_vocab"]),
                        "table_cells": cell_counts, "serialized_bytes": (HERE/"MODEL.pkl").stat().st_size,
                        "serialized_sha256": sha(HERE/"MODEL.pkl"),
                        "model_digest": digest, "codec_bytes": 0},
              "tune": selected, "eval": {"counts": dict(counts),
                                           "groups": {x: dict(y) for x, y in groups.items()},
                                           "improvement_bits_per_target": improvement,
                                           "bootstrap_95pct": ci,
                                           "eval_documents": len(per_doc)},
              "scope": "first modern Hangul syllable of whitespace eojeols; not full LM BPC"}
    (HERE/"RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": status, "seconds": result["seconds"],
                      "source_stats": result["source_stats"], "model": result["model"],
                      "chosen_weights": selected["weights"],
                      "eval": {"counts": result["eval"]["counts"],
                               "improvement_bits_per_target": improvement,
                               "bootstrap_95pct": ci}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
