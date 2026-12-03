"""Independent B-15 recount from source bytes; does not import run.py."""
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

ROOT = Path(__file__).resolve().parent
ZIP = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
FILES = (("NXML2502512313.json", "newspaper"),
         ("SXML2502512312.json", "dialogue"))


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as src:
        while True:
            chunk = src.read(1048576)
            if not chunk:
                return h.hexdigest()
            h.update(chunk)


def location(name):
    if hashlib.sha256(("GLIM-B10:" + name).encode("utf8")).digest()[0] % 5 == 0:
        return "HOLDOUT"
    number = hashlib.sha256(("GLIM-B12:" + name).encode("utf8")).digest()[0] % 5
    if number == 0:
        return "EVAL"
    if number == 1:
        return "TUNE"
    return "FIT"


def source_documents():
    with zipfile.ZipFile(ZIP) as z:
        for filename, genre in FILES:
            with z.open(filename) as stream:
                name, subset, sentences = None, None, None
                for path, action, value in ijson.parse(stream):
                    if path == "document.item" and action == "start_map":
                        name, subset, sentences = None, None, []
                    elif path == "document.item.id" and action == "string":
                        name = value
                        subset = location(name)
                    elif path == "document.item.sentence.item.form" and action == "string":
                        if name is None:
                            raise AssertionError("form before id")
                        if subset != "HOLDOUT":
                            sentences.append(value)
                    elif path == "document.item" and action == "end_map":
                        if subset != "HOLDOUT":
                            yield name, subset, genre, sentences


def normalize(original):
    j = len(original)
    while j and not ("가" <= original[j-1] <= "힣"):
        j -= 1
    candidate = original[:j]
    if candidate and re.fullmatch("[가-힣]+", candidate):
        return candidate
    return None


def independent_events(sentences):
    for index in range(len(sentences) - 1):
        earlier = re.findall(r"\S+", sentences[index])
        later = re.findall(r"\S+", sentences[index+1])
        if not earlier or not later or later[0][0] < "가" or later[0][0] > "힣":
            yield "NO_TARGET", None
            continue
        final = normalize(earlier[-1])
        if final is None or len(final) < 2:
            yield "NO_PREDICATE", None
            continue
        subj, obj = None, None
        for original in earlier[:-1]:
            candidate = normalize(original)
            if candidate is None or len(candidate) < 2:
                continue
            if candidate[-1] in ("은", "는", "이", "가"):
                subj = candidate[:-1]
            elif candidate[-1] in ("을", "를"):
                obj = candidate[:-1]
        if subj is None:
            yield "NO_SUBJECT", None
            continue
        y = later[0][0]
        yield "SUBJECT", (final, subj, y)
        if obj is not None and obj != subj:
            yield "BOTH", (final, (subj, obj), y)


def reference():
    groups = {"BOTH": defaultdict(lambda: {"n": 0, "docs": set(), "bindings": set(),
                                           "ys": set()}),
              "SUBJECT": defaultdict(lambda: {"n": 0, "docs": set(), "bindings": set(),
                                              "ys": set()})}
    future = {"BOTH": [], "SUBJECT": []}
    documents = defaultdict(set)
    active_fit_docs = defaultdict(set)
    totals = defaultdict(Counter)
    per_genre = defaultdict(Counter)
    for docid, subset, genre, sentences in source_documents():
        documents[subset].add(docid)
        totals[subset]["sentence_pairs"] += max(len(sentences)-1, 0)
        totals[subset]["raw_characters"] += sum(map(len, sentences))
        for kind, event in independent_events(sentences):
            totals[subset][kind] += 1
            if event is None:
                continue
            predicate, entity, target = event
            per_genre[subset + ":" + genre][kind] += 1
            if subset == "FIT":
                cell = groups[kind][predicate]
                cell["n"] += 1
                cell["docs"].add(docid)
                cell["bindings"].add(entity)
                cell["ys"].add(target)
                active_fit_docs[kind].add(docid)
            if subset == "EVAL":
                future[kind].append((predicate, entity, docid))
    computed = {}
    for kind in groups:
        good = {key for key, cell in groups[kind].items()
                if cell["n"] >= 5 and len(cell["docs"]) >= 3
                and len(cell["bindings"]) >= 3 and len(cell["ys"]) >= 2}
        good_eval = [(key, bind, docid) for key, bind, docid in future[kind]
                     if key in good]
        unknown = [(key, bind, docid) for key, bind, docid in good_eval
                   if bind not in groups[kind][key]["bindings"]]
        known = len(good_eval) - len(unknown)
        computed[kind] = {
            "fit_events": totals["FIT"][kind],
            "fit_docs": len(active_fit_docs[kind]),
            "fit_predicate_families": len(groups[kind]),
            "qualified_families": len(good),
            "eval_events": totals["EVAL"][kind],
            "eval_qualified_family_events": len(good_eval),
            "eval_qualified_family_docs": len({v[2] for v in good_eval}),
            "eval_seen_binding_events": known,
            "eval_unseen_binding_events": len(unknown),
            "eval_unseen_binding_docs": len({v[2] for v in unknown}),
        }
    return {
        "split_documents": {k: len(v) for k, v in sorted(documents.items())},
        "denominators": {k: dict(v) for k, v in sorted(totals.items())},
        "genre_events": {k: dict(v) for k, v in sorted(per_genre.items())},
        "channels": computed,
    }


def main():
    lock = json.loads((ROOT/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    verified = {}
    for field, filepath in (
        ("source_sha256", ZIP),
        ("contract_sha256", ROOT/"CONTRACT.md"),
        ("run_sha256", ROOT/"run.py"),
        ("audit_sha256", ROOT/"audit.py"),
    ):
        verified[field] = digest(filepath) == lock[field]
    observed = json.loads((ROOT/"RESULT.json").read_text(encoding="utf8"))
    reference_result = reference()
    comparisons = {
        "split_documents": reference_result["split_documents"] == observed["split_documents"],
        "denominators": reference_result["denominators"] == observed["denominators"],
        "genre_events": reference_result["genre_events"] == observed["genre_events"],
        "channels": all(reference_result["channels"][name] == observed["channels"][name]["metrics"]
                        for name in ("BOTH", "SUBJECT")),
        "gate_verdict": (
            observed["verdict"] ==
            ("BOTH_AND_SUBJECT_INPUT_PASS" if all(
                observed["channels"][name]["pass"] for name in ("BOTH", "SUBJECT"))
             else "BOTH_INPUT_PASS" if observed["channels"]["BOTH"]["pass"]
             else "SUBJECT_INPUT_PASS" if observed["channels"]["SUBJECT"]["pass"]
             else "INPUT_INSUFFICIENT")
        ),
        "gate_thresholds": all(
            observed["channels"][name]["pass"] ==
            all(observed["channels"][name]["metrics"][metric] >= limit
                for metric, limit in observed["channels"][name]["limits"].items())
            for name in ("BOTH", "SUBJECT")
        ),
    }
    output = {"status": "PASS" if all(verified.values()) and all(comparisons.values()) else "FAIL",
              "hash_verified": verified, "independent_recount": comparisons}
    (ROOT/"AUDIT.json").write_text(json.dumps(output, ensure_ascii=False, indent=2),
                                   encoding="utf8")
    print(json.dumps(output))
    if output["status"] != "PASS":
        raise AssertionError("Independent recount did not reproduce the main result")


if __name__ == "__main__":
    main()
