"""Independent B-12 source/state/count/loss audit; no annotation features."""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

BASE = Path(__file__).resolve().parent
GRID = ((0., 0.), (.25, 0.), (.5, 0.), (.25, .25), (.5, .25))
MEMBERS = (("NXML2502512313.json", "newspaper"), ("SXML2502512312.json", "dialogue"))
N_SYLLABLES = 11172
FEATURES = ("tail", "prev", "subject", "object", "lag2", "lag3")


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                return h.hexdigest()
            h.update(b)


def split(did):
    hb = hashlib.sha256(f"GLIM-B10:{did}".encode()).digest()[0]
    if hb % 5 == 0:
        return "HOLDOUT"
    b = hashlib.sha256(f"GLIM-B12:{did}".encode()).digest()[0] % 5
    return {0: "EVAL", 1: "TUNE", 2: "FIT", 3: "FIT", 4: "FIT"}[b]


def raw_documents(source):
    with zipfile.ZipFile(source) as z:
        for member, genre in MEMBERS:
            with z.open(member) as f:
                current_id = None
                current_forms = []
                allowed = False
                for path, kind, val in ijson.parse(f):
                    if path == "document.item" and kind == "start_map":
                        current_id, current_forms, allowed = None, [], False
                    elif path == "document.item.id" and kind == "string":
                        current_id = val
                        allowed = split(val) != "HOLDOUT"
                    elif path == "document.item.sentence.item.form" and kind == "string":
                        assert current_id is not None
                        if allowed:
                            current_forms.append(val)
                    elif path == "document.item" and kind == "end_map" and allowed:
                        yield current_id, genre, current_forms


def get_role(token):
    end = len(token)
    while end and not ("가" <= token[end-1] <= "힣"):
        end -= 1
    stemmed = token[:end]
    if len(stemmed) < 2 or any(not ("가" <= c <= "힣") for c in stemmed):
        return None, None
    marker = stemmed[-1]
    if marker in ("은", "는", "이", "가"):
        return "subject", stemmed[:-1]
    if marker in ("을", "를"):
        return "object", stemmed[:-1]
    return None, None


def tail(token):
    for c in reversed(token or ""):
        if "가" <= c <= "힣":
            return c
    return None


def annotated_free_events(docid, genre, forms):
    history = []
    slots = {"subject": (None, None), "object": (None, None)}
    t = 0
    for sentence in forms:
        for token in sentence.split():
            if "가" <= token[0] <= "힣":
                s, si = slots["subject"]
                o, oi = slots["object"]
                yield {"document_id": docid, "genre": genre, "y": token[0], "token": token,
                       "prev": history[0] if len(history)>0 else None,
                       "tail": tail(history[0]) if history else None,
                       "lag2": history[1] if len(history)>1 else None,
                       "lag3": history[2] if len(history)>2 else None,
                       "subject": s, "object": o,
                       "subject_age": t-si if si is not None else None,
                       "object_age": t-oi if oi is not None else None}
            role, stem = get_role(token)
            if role:
                slots[role] = (stem, t)
            history.insert(0, token)
            if len(history) > 3:
                history.pop()
            t += 1


def train_row(m, e):
    y = e["y"]
    m["global"][y] += 1
    m["global_total"] += 1
    m["fit_vocab"].add(e["token"])
    for name in FEATURES:
        key = e[name]
        if key is not None:
            m["counts"][name][key][y] += 1
            m["totals"][name][key] += 1


def normalized_digest(m):
    h = hashlib.sha256()
    def feed(data):
        h.update(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    feed(["global_total", m["global_total"]])
    for y in sorted(m["global"]):
        feed(["global", y, m["global"][y]])
    for feature in sorted(FEATURES):
        for key in sorted(m["counts"][feature]):
            for y in sorted(m["counts"][feature][key]):
                feed([feature, key, y, m["counts"][feature][key][y]])
    for token in sorted(m["fit_vocab"]):
        feed(["fit_vocab", token])
    return h.hexdigest()


def probs(m, e):
    y = e["y"]
    global_p = (m["global"].get(y, 0)+.1)/(m["global_total"]+.1*N_SYLLABLES)
    def posterior(kind, prior, strength):
        key = e[kind]
        if key is None:
            return prior
        total = m["totals"][kind].get(key, 0)
        if total == 0:
            return prior
        n = m["counts"][kind][key].get(y, 0)
        return (n+strength*prior)/(total+strength)
    pt = posterior("tail", global_p, 50.)
    b = posterior("prev", pt, 20.)
    return b, {kind: posterior(kind, b, 20.) for kind in ("subject", "object", "lag2", "lag3")}


def mix(base, p, pair, arm):
    x, y = pair
    first, second = (("subject", "object") if arm == "ROLE" else ("lag2", "lag3"))
    return (1-x-y)*base+x*p[first]+y*p[second]


def equal(actual, expected, label):
    if isinstance(actual, dict) and isinstance(expected, dict):
        assert set(actual)==set(expected), f"{label} keys differ"
        for k in actual:
            equal(actual[k], expected[k], f"{label}/{k}")
    elif isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), f"{label} length differs"
        for i, (a, b) in enumerate(zip(actual, expected)):
            equal(a, b, f"{label}/{i}")
    elif isinstance(actual, float) or isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-7), f"{label} differs"
    else:
        assert actual == expected, f"{label} differs"


def main():
    started = time.perf_counter()
    lock = json.loads((BASE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    result = json.loads((BASE/"RESULT.json").read_text(encoding="utf8"))
    source = Path(lock["source"])
    assert source.stat().st_size == lock["source_bytes"]
    assert digest_file(source) == lock["source_sha256"] == result["source_sha256"]
    for name, recorded in lock["files"].items():
        assert digest_file(BASE/name) == recorded
    m = {"global": Counter(), "global_total": 0,
         "counts": {name: defaultdict(Counter) for name in FEATURES},
         "totals": {name: Counter() for name in FEATURES}, "fit_vocab": set()}
    stats = defaultdict(Counter)
    tune_n = eval_n = 0
    with (BASE/"TUNE_EVENTS.jsonl").open(encoding="utf8") as tf, \
         (BASE/"EVAL_EVENTS.jsonl").open(encoding="utf8") as ef:
        for did, genre, forms in raw_documents(source):
            part = split(did)
            k = f"{part}/{genre}"
            stats[k]["documents"] += 1
            stats[k]["sentences"] += len(forms)
            stats[k]["source_form_chars"] += sum(map(len, forms))
            for e in annotated_free_events(did, genre, forms):
                stats[k]["targets"] += 1
                if part == "FIT":
                    train_row(m, e)
                elif part == "TUNE":
                    assert json.loads(tf.readline()) == e, "TUNE state/event mismatch"
                    tune_n += 1
                else:
                    assert json.loads(ef.readline()) == e, "EVAL state/event mismatch"
                    eval_n += 1
        assert not tf.readline() and not ef.readline()
    equal({x: dict(y) for x,y in stats.items()}, result["source_stats"], "source_stats")
    assert normalized_digest(m) == result["model"]["model_digest"]
    assert digest_file(BASE/"MODEL.pkl") == result["model"]["serialized_sha256"]
    assert (BASE/"MODEL.pkl").stat().st_size == result["model"]["serialized_bytes"]
    assert m["global_total"] == result["model"]["fit_events"]
    assert len(m["fit_vocab"]) == result["model"]["fit_vocabulary"]
    cells = {name: sum(map(len, m["counts"][name].values())) for name in FEATURES}
    equal(cells, result["model"]["table_cells"], "cells")
    tunes = {"ROLE": [0.]*len(GRID), "RECENCY": [0.]*len(GRID)}
    first_sample = None
    with (BASE/"TUNE_EVENTS.jsonl").open(encoding="utf8") as f:
        for line in f:
            e = json.loads(line)
            if first_sample is None:
                first_sample = e.copy()
            base, p = probs(m, e)
            for i, pair in enumerate(GRID):
                for arm in tunes:
                    tunes[arm][i] += -math.log2(mix(base, p, pair, arm))
    indexes = {arm: min(range(len(GRID)), key=lambda i: tunes[arm][i]) for arm in tunes}
    weights = {arm: GRID[i] for arm,i in indexes.items()}
    equal({"events": tune_n, "weights": weights, "losses": tunes,
           "chosen_index": indexes}, result["tune"], "tune")
    docs = defaultdict(Counter)
    groups = defaultdict(Counter)
    counts = Counter()
    with (BASE/"EVAL_EVENTS.jsonl").open(encoding="utf8") as f:
        for line in f:
            e = json.loads(line)
            b, p = probs(m, e)
            role = mix(b, p, weights["ROLE"], "ROLE")
            rec = mix(b, p, weights["RECENCY"], "RECENCY")
            bits = {"base_bits": -math.log2(b), "role_bits": -math.log2(role),
                    "recency_bits": -math.log2(rec)}
            active = bool(e["subject"] or e["object"])
            stale = any(x is not None and x>3 for x in (e["subject_age"],e["object_age"]))
            new_word = e["token"] not in m["fit_vocab"]
            d = docs[e["document_id"]]
            d["events"] += 1
            for label,v in bits.items():
                d[label] += v
            tags = ("all", e["genre"], "active" if active else "inactive",
                    "stale" if stale else "fresh_or_inactive", "novel_word" if new_word else "seen_word")
            for tag in tags:
                groups[tag]["events"] += 1
                for label,v in bits.items():
                    groups[tag][label] += v
            counts["events"] += 1
            counts["active"] += int(active)
            counts["stale"] += int(stale)
            counts["novel_word"] += int(new_word)
    assert eval_n == counts["events"]
    stored_docs = [json.loads(line) for line in (BASE/"EVAL_BY_DOC.jsonl").open(encoding="utf8")]
    assert len(stored_docs) == len(docs)
    for row in stored_docs:
        did = row.pop("document_id")
        equal(row, dict(docs[did]), "document losses")
    equal(dict(counts), result["eval"]["counts"], "eval counts")
    equal({x: dict(y) for x,y in groups.items()}, result["eval"]["groups"], "groups")
    n = counts["events"]
    all_ = groups["all"]
    improvement = {"BASE-ROLE": (all_["base_bits"]-all_["role_bits"])/n,
                   "RECENCY-ROLE": (all_["recency_bits"]-all_["role_bits"])/n}
    equal(improvement, result["eval"]["improvement_bits_per_target"], "improvement")
    vals = list(docs.values())
    rng = random.Random(1209)
    boot = {key: [] for key in improvement}
    for _ in range(1000):
        selected = [vals[rng.randrange(len(vals))] for __ in vals]
        total = sum(d["events"] for d in selected)
        boot["BASE-ROLE"].append(sum(d["base_bits"]-d["role_bits"] for d in selected)/total)
        boot["RECENCY-ROLE"].append(sum(d["recency_bits"]-d["role_bits"] for d in selected)/total)
    ci = {key: {"lower_2p5": sorted(v)[24], "upper_97p5": sorted(v)[974]}
          for key,v in boot.items()}
    equal(ci, result["eval"]["bootstrap_95pct"], "bootstrap")
    if counts["active"] < 1000 or counts["stale"] < 1000:
        verdict = "INCONCLUSIVE_SAMPLE"
    elif all(improvement[k]>=.010 and ci[k]["lower_2p5"]>0 for k in improvement):
        verdict = "ROLE_SIGNAL_PASS"
    elif any(improvement[k]>0 for k in improvement):
        verdict = "LIMITED_SIGNAL"
    else:
        verdict = "NO_GAIN_IN_SCOPE"
    assert verdict == result["status"]
    # One explicit full-alphabet normalization check for the legal 11,172-way target.
    assert first_sample is not None
    sums = [0.,0.,0.]
    for code in range(0xAC00, 0xD7A4):
        first_sample["y"] = chr(code)
        b,p = probs(m,first_sample)
        sums[0] += b
        sums[1] += mix(b,p,weights["ROLE"],"ROLE")
        sums[2] += mix(b,p,weights["RECENCY"],"RECENCY")
    assert all(abs(v-1.)<1e-8 for v in sums), "Output distribution not normalized"
    evidence = {"audit": "PASS", "seconds": time.perf_counter()-started,
                "fit_events": m["global_total"], "tune_events": tune_n,
                "eval_events": eval_n, "normalization": sums,
                "holdout_forms_materialized": False,
                "audit_code_sha256": digest_file(BASE/"audit_v2.py")}
    (BASE/"AUDIT.json").write_text(json.dumps(evidence, indent=2), encoding="utf8")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
