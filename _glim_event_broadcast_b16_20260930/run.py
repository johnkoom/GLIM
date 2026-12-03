"""B-16 preregistered next-sentence broadcast of an ordered surface event."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
B15_DIR = ROOT.parent / "_glim_raw_event_opportunity_b15_20260930"
B13_DIR = ROOT.parent / "_glim_role_specificity_b13b_20260930"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


b15 = load_module("b15_frozen", B15_DIR/"run.py")
b13 = load_module("b13b_frozen", B13_DIR/"run.py")
ARMS = ("PRED", "ROLE", "SWAP", "UNDIR")
GRID = (0., .05, .1, .2, .4, .8, 1.)


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def surface_event(earlier, later):
    """Return ordered variables and next first character under B-15 definitions."""
    source = earlier.split()
    following = later.split()
    if not source or not following or not ("가" <= following[0][0] <= "힣"):
        return None
    predicate = b15.clean(source[-1])
    if not predicate or len(predicate) < 2:
        return None
    subject = object_ = None
    for token in source[:-1]:
        kind, value = b15.role(token)
        if kind == "S":
            subject = value
        elif kind == "O":
            object_ = value
    if subject is None or object_ is None or subject == object_:
        return None
    return predicate, subject, object_, following[0][0]


def marked_tokens(docid, forms):
    """Align each Hangul-start raw token to the preceding sentence's completed event."""
    marks = []
    first_events = []
    for i, form in enumerate(forms):
        event = surface_event(forms[i-1], form) if i else None
        if event:
            first_events.append((i, *event))
        for token in form.split():
            if "가" <= token[0] <= "힣":
                marks.append((i, event) if event else None)
    return marks, first_events


def qualified(first_stats):
    return {pred for pred, cell in first_stats.items()
            if cell["n"] >= 5 and len(cell["docs"]) >= 3
            and len(cell["bindings"]) >= 3 and len(cell["ys"]) >= 2}


def arm_values(row, tables):
    pred, subject, object_, y = row["predicate"], row["subject"], row["object"], row["y"]
    n = tables["sizes"][pred]
    base = row["first_probability"]
    pred_p = (tables["counts"][pred][y] + 50*base)/(n+50)
    subject_p = int(y == subject[0])
    object_p = int(y == object_[0])
    a_s = tables["subject_hits"][pred]/(n+20)
    a_o = tables["object_hits"][pred]/(n+20)
    residual = (1-a_s-a_o)*pred_p
    return {
        "PRED": pred_p,
        "ROLE": residual+a_s*subject_p+a_o*object_p,
        "SWAP": residual+a_s*object_p+a_o*subject_p,
        "UNDIR": residual+(a_s+a_o)*.5*(subject_p+object_p),
    }


def chosen_weights(tune_rows, tables, eligible):
    sums = {arm: [0.]*len(GRID) for arm in ARMS}
    used = 0
    for row in tune_rows:
        if row["predicate"] not in eligible:
            continue
        q = arm_values(row, tables)
        first = row["first_probability"]
        for arm in ARMS:
            for j, lam in enumerate(GRID):
                sums[arm][j] -= math.log2((1-lam)*first + lam*q[arm])
        used += 1
    indices = {arm: min(range(len(GRID)), key=lambda j: sums[arm][j]) for arm in ARMS}
    return {arm: GRID[indices[arm]] for arm in ARMS}, sums, used


def output_bits(row, tables, weights):
    q = arm_values(row, tables)
    first = row["first_probability"]
    probabilities = {"FIRST": first, "CURRENT": row["current_probability"]}
    for arm in ARMS:
        lam = weights[arm]
        probabilities[arm] = (1-lam)*first + lam*q[arm]
    if not all(0 < v <= 1 for v in probabilities.values()):
        raise AssertionError("illegal output probability")
    return {arm: -math.log2(p) for arm, p in probabilities.items()}


def summed_group(rows):
    out = {"word_starts": len(rows), "documents": len({r["document_id"] for r in rows}),
           "events": len({(r["document_id"], r["sentence_index"]) for r in rows})}
    for arm in ("FIRST", "CURRENT", *ARMS):
        out[arm+"_bits"] = sum(r["bits"][arm] for r in rows)
        out[arm+"_bits_per_word_start"] = out[arm+"_bits"]/len(rows) if rows else None
    return out


def bootstrap(eval_rows):
    per_doc = defaultdict(lambda: Counter())
    for row in eval_rows:
        d = per_doc[row["document_id"]]
        d["n"] += 1
        for arm in ("FIRST", "CURRENT", *ARMS):
            d[arm] += row["bits"][arm]
    data = list(per_doc.values())
    differences = {arm: [] for arm in ("FIRST", "CURRENT", "PRED", "SWAP", "UNDIR")}
    rng = random.Random(1610)
    for _ in range(1000):
        chosen = [data[rng.randrange(len(data))] for __ in data]
        n = sum(x["n"] for x in chosen)
        for arm in differences:
            differences[arm].append(sum(x[arm]-x["ROLE"] for x in chosen)/n)
    return {arm: {"lower_2p5": sorted(values)[24], "upper_97p5": sorted(values)[974]}
            for arm, values in differences.items()}


def main():
    lock = json.loads((ROOT/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    paths = {
        "zip_sha256": b15.SOURCE, "b15_contract_sha256": B15_DIR/"CONTRACT.md",
        "b15_run_sha256": B15_DIR/"run.py", "b15_result_sha256": B15_DIR/"RESULT.json",
        "b13_model_sha256": B13_DIR/"MODEL.pkl",
        "b13_result_sha256": B13_DIR/"RESULT.json",
        "b13_run_sha256": B13_DIR/"run.py",
        "contract_sha256": ROOT/"CONTRACT.md", "run_sha256": ROOT/"run.py",
        "audit_sha256": ROOT/"audit.py", "watch_sha256": ROOT/"watch.py",
    }
    for key, path in paths.items():
        if hash_file(path) != lock[key]:
            raise RuntimeError("locked file mismatch: " + key)

    model = pickle.loads((B13_DIR/"MODEL.pkl").read_bytes())
    reference = json.loads((B13_DIR/"RESULT.json").read_text(encoding="utf8"))
    b15_result = json.loads((B15_DIR/"RESULT.json").read_text(encoding="utf8"))
    stats = defaultdict(lambda: {"n": 0, "docs": set(), "bindings": set(), "ys": set()})
    first_count = Counter()
    rows = {"FIT": [], "TUNE": [], "EVAL": []}
    all_eval_first = all_eval_current = 0.
    all_eval_word_starts = 0
    eval_raw_chars = 0
    for docid, genre, part, forms in b15.documents():
        marks, first_events = marked_tokens(docid, forms)
        first_count[part] += len(first_events)
        if part == "EVAL":
            eval_raw_chars += sum(map(len, forms))
        for _, pred, subject, object_, y in first_events:
            if part == "FIT":
                cell = stats[pred]
                cell["n"] += 1
                cell["docs"].add(docid)
                cell["bindings"].add((subject, object_))
                cell["ys"].add(y)
        raw = list(b13.raw_events(docid, genre, forms))
        if len(raw) != len(marks):
            raise AssertionError("B-13b target alignment mismatch")
        for e, mark in zip(raw, marks):
            if part != "FIT":
                base, features = b13.probabilities(model, e)
                pfirst = .75*base + .25*features["first_subject"]
                pcurrent = .75*base + .25*features["subject"]
                if part == "EVAL":
                    all_eval_first -= math.log2(pfirst)
                    all_eval_current -= math.log2(pcurrent)
                    all_eval_word_starts += 1
            if mark is None:
                continue
            sentence_index, (pred, subject, object_, _) = mark
            row = {"document_id": docid, "genre": genre, "sentence_index": sentence_index,
                   "predicate": pred, "subject": subject, "object": object_, "y": e["y"]}
            if part != "FIT":
                row["first_probability"] = pfirst
                row["current_probability"] = pcurrent
            rows[part].append(row)

    expected = {part: b15_result["denominators"][part]["BOTH"] for part in first_count}
    if dict(first_count) != expected:
        raise AssertionError(f"B-15 event reproduction failed: {first_count} vs {expected}")
    if all_eval_word_starts != reference["eval_counts"]["events"]:
        raise AssertionError("B-13b eval event count mismatch")
    for got, field in ((all_eval_first, "first_bits"), (all_eval_current, "current_bits")):
        if not math.isclose(got, reference["eval_groups"]["all"][field], rel_tol=1e-10, abs_tol=1e-4):
            raise AssertionError("B-13b frozen baseline mismatch: " + field)
    eligible = qualified(stats)
    if len(eligible) != b15_result["channels"]["BOTH"]["metrics"]["qualified_families"]:
        raise AssertionError("B-15 family qualification mismatch")
    tables = {"counts": defaultdict(Counter), "sizes": Counter(),
              "subject_hits": Counter(), "object_hits": Counter()}
    for row in rows["FIT"]:
        pred = row["predicate"]
        if pred not in eligible:
            continue
        y, subject, object_ = row["y"], row["subject"], row["object"]
        tables["counts"][pred][y] += 1
        tables["sizes"][pred] += 1
        if y == subject[0] and y != object_[0]:
            tables["subject_hits"][pred] += 1
        elif y == object_[0] and y != subject[0]:
            tables["object_hits"][pred] += 1
    weights, tune_grid_bits, tune_word_starts = chosen_weights(rows["TUNE"], tables, eligible)

    selected = []
    for row in rows["EVAL"]:
        pred = row["predicate"]
        if pred not in eligible:
            continue
        row["unseen_binding"] = (row["subject"], row["object"]) not in stats[pred]["bindings"]
        row["bits"] = output_bits(row, tables, weights)
        selected.append(row)
    unseen = [r for r in selected if r["unseen_binding"]]
    seen = [r for r in selected if not r["unseen_binding"]]
    unseen_events = {(r["document_id"], r["sentence_index"]) for r in unseen}
    if len(unseen_events) != b15_result["channels"]["BOTH"]["metrics"]["eval_unseen_binding_events"]:
        raise AssertionError("B-15 unseen pair count mismatch")
    if len({d for d, _ in unseen_events}) != b15_result["channels"]["BOTH"]["metrics"]["eval_unseen_binding_docs"]:
        raise AssertionError("B-15 unseen pair document count mismatch")
    groups = {"qualified_all": summed_group(selected), "unseen_binding": summed_group(unseen),
              "seen_binding": summed_group(seen)}
    for genre in ("newspaper", "dialogue"):
        groups["genre_"+genre] = summed_group([r for r in selected if r["genre"] == genre])
    ci = bootstrap(unseen) if unseen else {}
    gains = {arm: ((groups["unseen_binding"][arm+"_bits"]-
                    groups["unseen_binding"]["ROLE_bits"])/len(unseen) if unseen else None)
             for arm in ("FIRST", "CURRENT", "PRED", "SWAP", "UNDIR")}
    sufficient = (len(unseen_events) >= 200
                  and groups["unseen_binding"]["documents"] >= 20
                  and groups["unseen_binding"]["word_starts"] >= 1000)
    if not sufficient:
        status = "INCONCLUSIVE_SAMPLE"
    elif (all(gains[arm] >= .010 and ci[arm]["lower_2p5"] > 0 for arm in gains)
          and groups["qualified_all"]["ROLE_bits"] < groups["qualified_all"]["FIRST_bits"]):
        status = "DIRECTIONAL_TRANSFER_SIGNAL"
    elif any(value > 0 for value in gains.values()):
        status = "LIMITED_OR_NONDIRECTIONAL_SIGNAL"
    else:
        status = "NO_DIRECTIONAL_GAIN_IN_SCOPE"
    delta_all = groups["qualified_all"]["FIRST_bits"] - groups["qualified_all"]["ROLE_bits"]
    result = {
        "experiment": "B-16",
        "status": status,
        "scope": "next_sentence_hangul_word_onset_only",
        "first_events_by_split": dict(first_count),
        "qualified_fit_predicate_families": len(eligible),
        "tune_word_starts": tune_word_starts,
        "tune_grid": GRID,
        "tune_grid_total_bits": tune_grid_bits,
        "selected_weights": weights,
        "eval_all_word_starts": all_eval_word_starts,
        "eval_all_first_bits_reproduced": all_eval_first,
        "eval_all_current_bits_reproduced": all_eval_current,
        "eval_raw_characters": eval_raw_chars,
        "groups": groups,
        "unseen_role_gain_bits_per_word_start": gains,
        "unseen_bootstrap_95pct": ci,
        "qualified_role_gain_bits_per_raw_character": delta_all/eval_raw_chars,
        "qualification_input_pass": sufficient,
        "claim_boundary": "development-only raw surface event; no linguistic precision, GLIM-bit, full LM BPC, or Transformer claim",
    }
    (ROOT/"RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    with (ROOT/"EVAL_ROWS.jsonl").open("w", encoding="utf8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":"))+"\n")
    print(json.dumps({"status": status, "first_events_by_split": dict(first_count),
                      "selected_weights": weights, "unseen": groups["unseen_binding"],
                      "gains": gains, "raw_char_gain": delta_all/eval_raw_chars},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
