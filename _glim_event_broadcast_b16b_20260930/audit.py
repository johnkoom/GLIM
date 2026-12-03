"""B-16 source-level independent relation extraction and probability recount."""
import hashlib
import importlib.util
import json
import math
import pickle
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ZIP = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
GROUP = BASE/"_glim_role_specificity_b13b_20260930"
B15 = BASE/"_glim_raw_event_opportunity_b15_20260930"
spec = importlib.util.spec_from_file_location("b13b_audit_frozen", GROUP/"run.py")
b13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b13)
GRID = (0., .05, .1, .2, .4, .8, 1.)
ARMS = ("PRED", "ROLE", "SWAP", "UNDIR")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1048576):
            h.update(block)
    return h.hexdigest()


def group_of(docid):
    if hashlib.sha256(("GLIM-B10:" + docid).encode()).digest()[0] % 5 == 0:
        return "HOLDOUT"
    x = hashlib.sha256(("GLIM-B12:" + docid).encode()).digest()[0] % 5
    return ("EVAL", "TUNE", "FIT", "FIT", "FIT")[x]


def documents():
    with zipfile.ZipFile(ZIP) as z:
        for filename, genre in (("NXML2502512313.json", "newspaper"),
                                ("SXML2502512312.json", "dialogue")):
            with z.open(filename) as inp:
                docid, subset, forms = None, None, None
                for path, event, value in ijson.parse(inp):
                    if path == "document.item" and event == "start_map":
                        docid, subset, forms = None, None, []
                    elif path == "document.item.id" and event == "string":
                        docid, subset = value, group_of(value)
                    elif path == "document.item.sentence.item.form" and event == "string":
                        if docid is None:
                            raise AssertionError("form before ID")
                        if subset != "HOLDOUT":
                            forms.append(value)
                    elif path == "document.item" and event == "end_map" and subset != "HOLDOUT":
                        yield docid, subset, genre, forms


def word(original):
    end = len(original)
    while end and not ("가" <= original[end-1] <= "힣"):
        end -= 1
    candidate = original[:end]
    return candidate if candidate and re.fullmatch("[가-힣]+", candidate) else None


def preceding_event(left):
    earlier = re.findall(r"\S+", left)
    if not earlier:
        return None
    pred = word(earlier[-1])
    if not pred or len(pred) < 2:
        return None
    s = o = None
    for token in earlier[:-1]:
        v = word(token)
        if v is None or len(v) < 2:
            continue
        if v[-1] in "은는이가":
            s = v[:-1]
        elif v[-1] in "을를":
            o = v[:-1]
    if s is None or o is None or s == o:
        return None
    return pred, s, o


def markers(forms):
    annotations, first = [], []
    for i, form in enumerate(forms):
        event = preceding_event(forms[i-1]) if i else None
        if event:
            first.append((i, event))
        for token in re.findall(r"\S+", form):
            if "가" <= token[0] <= "힣":
                annotations.append((i, event) if event else None)
    return annotations, first


def probability(row, tables):
    key, target = row["predicate"], row["y"]
    p0 = row["first_probability"]
    n = tables[key]["n"]
    pc = (tables[key]["ys"][target]+50*p0)/(n+50)
    cs = int(target == row["subject"][0])
    co = int(target == row["object"][0])
    a = tables[key]["s"]/(n+20)
    b = tables[key]["o"]/(n+20)
    neutral = (1-a-b)*pc
    return {"PRED": pc, "ROLE": neutral+a*cs+b*co,
            "SWAP": neutral+a*co+b*cs,
            "UNDIR": neutral+(a+b)*(cs+co)/2}


def score(row, tables, weights):
    q = probability(row, tables)
    p0 = row["first_probability"]
    answer = {"FIRST": -math.log2(p0), "CURRENT": -math.log2(row["current_probability"])}
    for arm in ARMS:
        p = (1-weights[arm])*p0+weights[arm]*q[arm]
        answer[arm] = -math.log2(p)
    return answer


def summarize(rows):
    d = {"word_starts": len(rows),
         "documents": len({r["document_id"] for r in rows}),
         "events": len({(r["document_id"], r["sentence_index"]) for r in rows})}
    for arm in ("FIRST", "CURRENT", *ARMS):
        d[arm+"_bits"] = sum(r["bits"][arm] for r in rows)
        d[arm+"_bits_per_word_start"] = d[arm+"_bits"]/len(rows) if rows else None
    return d


def document_interval(rows):
    by_doc = defaultdict(Counter)
    for r in rows:
        x = by_doc[r["document_id"]]
        x["n"] += 1
        for arm in ("FIRST", "CURRENT", *ARMS):
            x[arm] += r["bits"][arm]
    corpus = list(by_doc.values())
    values = {arm: [] for arm in ("FIRST", "CURRENT", "PRED", "SWAP", "UNDIR")}
    rng = random.Random(1610)
    for _ in range(1000):
        sample = [corpus[rng.randrange(len(corpus))] for __ in corpus]
        size = sum(d["n"] for d in sample)
        for arm in values:
            values[arm].append(sum(d[arm]-d["ROLE"] for d in sample)/size)
    return {name: {"lower_2p5": sorted(xs)[24], "upper_97p5": sorted(xs)[974]}
            for name, xs in values.items()}


def same_nested(actual, expected, tolerance=1e-8):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(same_nested(actual[k], v, tolerance) for k, v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(same_nested(a, e, tolerance) for a, e in zip(actual, expected)))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return (isinstance(actual, (int, float))
                and math.isclose(actual, expected, rel_tol=1e-11, abs_tol=tolerance))
    return actual == expected


def independent_recount():
    model = pickle.loads((GROUP/"MODEL.pkl").read_bytes())
    first_stats = defaultdict(lambda: {"n": 0, "docs": set(), "pairs": set(), "ys": set()})
    raw_rows = {"FIT": [], "TUNE": [], "EVAL": []}
    prior_events = Counter()
    b15_events = Counter()
    entire_eval_n = 0
    entire_first = entire_current = 0.
    raw_chars = 0
    for docid, subset, genre, forms in documents():
        marks, first = markers(forms)
        prior_events[subset] += len(first)
        if subset == "EVAL":
            raw_chars += sum(len(x) for x in forms)
        for i, (pred, s, o) in first:
            target = re.findall(r"\S+", forms[i])
            if not target or not ("가" <= target[0][0] <= "힣"):
                continue
            b15_events[subset] += 1
            if subset == "FIT":
                y = target[0][0]
                d = first_stats[pred]
                d["n"] += 1
                d["docs"].add(docid)
                d["pairs"].add((s, o))
                d["ys"].add(y)
        predictions = list(b13.raw_events(docid, genre, forms))
        if len(predictions) != len(marks):
            raise AssertionError("frozen target alignment")
        for e, mark in zip(predictions, marks):
            if subset != "FIT":
                base, features = b13.probabilities(model, e)
                p_first = .75*base+.25*features["first_subject"]
                p_current = .75*base+.25*features["subject"]
                if subset == "EVAL":
                    entire_eval_n += 1
                    entire_first -= math.log2(p_first)
                    entire_current -= math.log2(p_current)
            if mark is None:
                continue
            index, (pred, s, o) = mark
            row = {"document_id": docid, "genre": genre, "sentence_index": index,
                   "predicate": pred, "subject": s, "object": o, "y": e["y"]}
            if subset != "FIT":
                row["first_probability"] = p_first
                row["current_probability"] = p_current
            raw_rows[subset].append(row)
    good = {pred for pred, d in first_stats.items()
            if d["n"] >= 5 and len(d["docs"]) >= 3
            and len(d["pairs"]) >= 3 and len(d["ys"]) >= 2}
    tables = defaultdict(lambda: {"n": 0, "ys": Counter(), "s": 0, "o": 0})
    for row in raw_rows["FIT"]:
        pred = row["predicate"]
        if pred not in good:
            continue
        d = tables[pred]
        d["n"] += 1
        d["ys"][row["y"]] += 1
        if row["y"] == row["subject"][0] and row["y"] != row["object"][0]:
            d["s"] += 1
        elif row["y"] == row["object"][0] and row["y"] != row["subject"][0]:
            d["o"] += 1
    losses = {arm: [0.]*len(GRID) for arm in ARMS}
    tune_n = 0
    for row in raw_rows["TUNE"]:
        if row["predicate"] not in good:
            continue
        q = probability(row, tables)
        for arm in ARMS:
            for j, weight in enumerate(GRID):
                losses[arm][j] -= math.log2((1-weight)*row["first_probability"]
                                             +weight*q[arm])
        tune_n += 1
    weights = {arm: GRID[min(range(len(GRID)), key=lambda j: losses[arm][j])]
               for arm in ARMS}
    evaluation = []
    for row in raw_rows["EVAL"]:
        pred = row["predicate"]
        if pred not in good:
            continue
        row["unseen_binding"] = (row["subject"], row["object"]) not in first_stats[pred]["pairs"]
        row["bits"] = score(row, tables, weights)
        evaluation.append(row)
    unseen = [r for r in evaluation if r["unseen_binding"]]
    seen = [r for r in evaluation if not r["unseen_binding"]]
    groups = {"qualified_all": summarize(evaluation), "unseen_binding": summarize(unseen),
              "seen_binding": summarize(seen)}
    for genre in ("newspaper", "dialogue"):
        groups["genre_"+genre] = summarize([r for r in evaluation if r["genre"] == genre])
    gains = {arm: ((groups["unseen_binding"][arm+"_bits"]-
                    groups["unseen_binding"]["ROLE_bits"])/len(unseen) if unseen else None)
             for arm in ("FIRST", "CURRENT", "PRED", "SWAP", "UNDIR")}
    ci = document_interval(unseen) if unseen else {}
    event_count = groups["unseen_binding"]["events"]
    sufficient = (event_count >= 200 and groups["unseen_binding"]["documents"] >= 20
                  and groups["unseen_binding"]["word_starts"] >= 1000)
    if not sufficient:
        verdict = "INCONCLUSIVE_SAMPLE"
    elif (all(gains[k] >= .010 and ci[k]["lower_2p5"] > 0 for k in gains)
          and groups["qualified_all"]["ROLE_bits"] < groups["qualified_all"]["FIRST_bits"]):
        verdict = "DIRECTIONAL_TRANSFER_SIGNAL"
    elif any(x > 0 for x in gains.values()):
        verdict = "LIMITED_OR_NONDIRECTIONAL_SIGNAL"
    else:
        verdict = "NO_DIRECTIONAL_GAIN_IN_SCOPE"
    return {
        "prior_events_by_split": dict(prior_events),
        "b15_source_events_by_split": dict(b15_events),
        "qualified_fit_predicate_families": len(good),
        "tune_word_starts": tune_n,
        "tune_grid_total_bits": losses,
        "selected_weights": weights,
        "eval_all_word_starts": entire_eval_n,
        "eval_all_first_bits_reproduced": entire_first,
        "eval_all_current_bits_reproduced": entire_current,
        "eval_raw_characters": raw_chars,
        "groups": groups,
        "unseen_role_gain_bits_per_word_start": gains,
        "unseen_bootstrap_95pct": ci,
        "qualified_role_gain_bits_per_raw_character": (
            groups["qualified_all"]["FIRST_bits"]-groups["qualified_all"]["ROLE_bits"]
        )/raw_chars,
        "qualification_input_pass": sufficient,
        "status": verdict,
        "selected_eval_rows": evaluation,
    }


def main():
    lock = json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    paths = {
        "zip_sha256": ZIP, "b15_contract_sha256": B15/"CONTRACT.md",
        "b15_run_sha256": B15/"run.py", "b15_result_sha256": B15/"RESULT.json",
        "b13_model_sha256": GROUP/"MODEL.pkl", "b13_result_sha256": GROUP/"RESULT.json",
        "b13_run_sha256": GROUP/"run.py", "contract_sha256": HERE/"CONTRACT.md",
        "run_sha256": HERE/"run.py", "audit_sha256": HERE/"audit.py",
        "watch_sha256": HERE/"watch.py",
    }
    hashes = {field: sha(path) == lock[field] for field, path in paths.items()}
    result = json.loads((HERE/"RESULT.json").read_text(encoding="utf8"))
    audit = independent_recount()
    trace = [json.loads(line) for line in
             (HERE/"EVAL_ROWS.jsonl").read_text(encoding="utf8").splitlines()]
    checks = {
        "prior_events": audit["prior_events_by_split"] == result["prior_events_by_split"],
        "b15_events": audit["b15_source_events_by_split"] == result["b15_source_events_by_split"],
        "b15_family_gate": (audit["qualified_fit_predicate_families"]
                            == result["qualified_fit_predicate_families"]),
        "b13_all_eval_count": audit["eval_all_word_starts"] == result["eval_all_word_starts"],
        "b13_all_eval_first": same_nested(audit["eval_all_first_bits_reproduced"],
                                          result["eval_all_first_bits_reproduced"]),
        "b13_all_eval_current": same_nested(audit["eval_all_current_bits_reproduced"],
                                            result["eval_all_current_bits_reproduced"]),
        "tune_selection": same_nested(
            {k: audit[k] for k in ("tune_word_starts", "tune_grid_total_bits", "selected_weights")},
            {k: result[k] for k in ("tune_word_starts", "tune_grid_total_bits", "selected_weights")}),
        "raw_characters": audit["eval_raw_characters"] == result["eval_raw_characters"],
        "all_groups": same_nested(audit["groups"], result["groups"]),
        "gains_intervals_verdict": same_nested(
            {k: audit[k] for k in ("unseen_role_gain_bits_per_word_start",
                                  "unseen_bootstrap_95pct",
                                  "qualified_role_gain_bits_per_raw_character",
                                  "qualification_input_pass", "status")},
            {k: result[k] for k in ("unseen_role_gain_bits_per_word_start",
                                    "unseen_bootstrap_95pct",
                                    "qualified_role_gain_bits_per_raw_character",
                                    "qualification_input_pass", "status")}),
        "each_eval_row": same_nested(audit["selected_eval_rows"], trace),
    }
    status = "PASS" if all(hashes.values()) and all(checks.values()) else "FAIL"
    output = {"status": status, "locked_hashes": hashes, "checks": checks,
              "recounted_qualified_rows": len(audit["selected_eval_rows"])}
    (HERE/"AUDIT.json").write_text(json.dumps(output, indent=2), encoding="utf8")
    print(json.dumps(output))
    if status != "PASS":
        raise AssertionError("B-16 audit failed")


if __name__ == "__main__":
    main()
