"""B-15 preregistered raw event opportunity audit. CPU-only, no annotation labels."""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
SOURCE = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
MEMBERS = (("NXML2502512313.json", "newspaper"),
           ("SXML2502512312.json", "dialogue"))
TRAIL = re.compile(r"[^가-힣]+$")
HANGUL = re.compile(r"[가-힣]+\Z")
GATES = {
    "BOTH": {"fit_events": 500, "fit_docs": 50, "qualified_families": 20,
             "eval_unseen_binding_events": 200, "eval_unseen_binding_docs": 20},
    "SUBJECT": {"fit_events": 2000, "fit_docs": 100, "qualified_families": 40,
                "eval_unseen_binding_events": 500, "eval_unseen_binding_docs": 30},
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split(doc_id):
    if hashlib.sha256(("GLIM-B10:" + doc_id).encode()).digest()[0] % 5 == 0:
        return "HOLDOUT"
    return ("EVAL", "TUNE", "FIT", "FIT", "FIT")[
        hashlib.sha256(("GLIM-B12:" + doc_id).encode()).digest()[0] % 5
    ]


def documents():
    """Never materialize HOLDOUT sentence text."""
    with zipfile.ZipFile(SOURCE) as archive:
        for member, genre in MEMBERS:
            with archive.open(member) as f:
                doc_id, forms, part = None, None, None
                for prefix, event, value in ijson.parse(f):
                    if prefix == "document.item" and event == "start_map":
                        doc_id, forms, part = None, [], None
                    elif prefix == "document.item.id" and event == "string":
                        doc_id = value
                        part = split(doc_id)
                    elif prefix == "document.item.sentence.item.form" and event == "string":
                        if doc_id is None:
                            raise ValueError("sentence.form precedes document.id")
                        if part != "HOLDOUT":
                            forms.append(value)
                    elif prefix == "document.item" and event == "end_map":
                        if part != "HOLDOUT":
                            yield doc_id, genre, part, forms


def clean(token):
    word = TRAIL.sub("", token)
    return word if HANGUL.fullmatch(word) else None


def role(token):
    word = clean(token)
    if not word or len(word) < 2:
        return None, None
    suffix = word[-1]
    if suffix in "은는이가":
        return "S", word[:-1]
    if suffix in "을를":
        return "O", word[:-1]
    return None, None


def events(forms):
    for before, after in zip(forms, forms[1:]):
        words = before.split()
        target_words = after.split()
        if not words or not target_words or not ("가" <= target_words[0][0] <= "힣"):
            yield "NO_TARGET", None
            continue
        y = target_words[0][0]
        predicate = clean(words[-1])
        if not predicate or len(predicate) < 2:
            yield "NO_PREDICATE", None
            continue
        subject = object_ = None
        for token in words[:-1]:
            slot, binding = role(token)
            if slot == "S":
                subject = binding
            elif slot == "O":
                object_ = binding
        if subject is None:
            yield "NO_SUBJECT", None
            continue
        yield "SUBJECT", (predicate, subject, y)
        if object_ is not None and object_ != subject:
            yield "BOTH", (predicate, (subject, object_), y)


def main():
    lock = json.loads((HERE / "SOURCE_LOCK.json").read_text(encoding="utf8"))
    for key, path in (("source_sha256", SOURCE), ("contract_sha256", HERE / "CONTRACT.md"),
                      ("run_sha256", HERE / "run.py"), ("audit_sha256", HERE / "audit.py")):
        got = sha(path)
        if got != lock[key]:
            raise RuntimeError(f"locked file mismatch: {key}: {got}")

    fit = {channel: defaultdict(lambda: [0, set(), set(), set()])
           for channel in GATES}
    eval_rows = {channel: [] for channel in GATES}
    denominators = defaultdict(Counter)
    split_docs = defaultdict(set)
    fit_docs_by_channel = defaultdict(set)
    genre_events = defaultdict(Counter)
    for doc_id, genre, part, forms in documents():
        split_docs[part].add(doc_id)
        den = denominators[part]
        den["sentence_pairs"] += max(0, len(forms) - 1)
        den["raw_characters"] += sum(len(f) for f in forms)
        for kind, record in events(forms):
            den[kind] += 1
            if record is None:
                continue
            predicate, binding, y = record
            genre_events[part + ":" + genre][kind] += 1
            if part == "FIT":
                row = fit[kind][predicate]
                row[0] += 1
                row[1].add(doc_id)
                row[2].add(binding)
                row[3].add(y)
                fit_docs_by_channel[kind].add(doc_id)
            elif part == "EVAL":
                eval_rows[kind].append((predicate, binding, doc_id))

    channels = {}
    for channel, limits in GATES.items():
        qualified = {
            pred for pred, (n, docs, bindings, ys) in fit[channel].items()
            if n >= 5 and len(docs) >= 3 and len(bindings) >= 3 and len(ys) >= 2
        }
        seen = unseen = 0
        unseen_docs = set()
        family_docs = set()
        family_events = 0
        for pred, binding, doc_id in eval_rows[channel]:
            if pred not in qualified:
                continue
            family_events += 1
            family_docs.add(doc_id)
            if binding not in fit[channel][pred][2]:
                unseen += 1
                unseen_docs.add(doc_id)
            else:
                seen += 1
        values = {
            "fit_events": denominators["FIT"][channel],
            "fit_docs": len(fit_docs_by_channel[channel]),
            "fit_predicate_families": len(fit[channel]),
            "qualified_families": len(qualified),
            "eval_events": denominators["EVAL"][channel],
            "eval_qualified_family_events": family_events,
            "eval_qualified_family_docs": len(family_docs),
            "eval_seen_binding_events": seen,
            "eval_unseen_binding_events": unseen,
            "eval_unseen_binding_docs": len(unseen_docs),
        }
        passed = all(values[key] >= need for key, need in limits.items())
        channels[channel] = {"metrics": values, "limits": limits, "pass": passed}
    verdict = ("BOTH_AND_SUBJECT_INPUT_PASS" if all(x["pass"] for x in channels.values())
               else "BOTH_INPUT_PASS" if channels["BOTH"]["pass"]
               else "SUBJECT_INPUT_PASS" if channels["SUBJECT"]["pass"]
               else "INPUT_INSUFFICIENT")
    result = {
        "experiment": "B-15",
        "scope": "raw_surface_event_opportunity_only",
        "source_sha256": lock["source_sha256"],
        "split_documents": {k: len(v) for k, v in sorted(split_docs.items())},
        "denominators": {k: dict(v) for k, v in sorted(denominators.items())},
        "genre_events": {k: dict(v) for k, v in sorted(genre_events.items())},
        "channels": channels,
        "verdict": verdict,
        "stage_2_percent": 83,
    }
    (HERE / "RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                      encoding="utf8")
    print(json.dumps({"verdict": verdict, "channels": channels,
                      "split_documents": result["split_documents"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
