"""B-17a preregistered FIT-only exact role-return opportunity audit."""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

ROOT = Path(__file__).resolve().parent
SOURCE = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
FILES = (("NXML2502512313.json", "newspaper"),
         ("SXML2502512312.json", "dialogue"))
ENDING = re.compile(r"[^가-힣]+$")
HANGUL = re.compile(r"[가-힣]+\Z")
FOLLOW_SUFFIXES = frozenset("은는이가을를의에")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def subset(docid):
    if hashlib.sha256(("GLIM-B10:" + docid).encode()).digest()[0] % 5 == 0:
        return "HOLDOUT"
    return ("EVAL", "TUNE", "FIT", "FIT", "FIT")[
        hashlib.sha256(("GLIM-B12:" + docid).encode()).digest()[0] % 5
    ]


def fit_documents():
    """Traverse JSON but retain only FIT sentence forms."""
    with zipfile.ZipFile(SOURCE) as archive:
        for filename, genre in FILES:
            with archive.open(filename) as stream:
                docid, part, forms = None, None, None
                for path, event, value in ijson.parse(stream):
                    if path == "document.item" and event == "start_map":
                        docid, part, forms = None, None, []
                    elif path == "document.item.id" and event == "string":
                        docid, part = value, subset(value)
                    elif path == "document.item.sentence.item.form" and event == "string":
                        if docid is None:
                            raise AssertionError("form before ID")
                        if part == "FIT":
                            forms.append(value)
                    elif path == "document.item" and event == "end_map" and part == "FIT":
                        yield docid, genre, forms


def plain(token):
    cleaned = ENDING.sub("", token)
    return cleaned if HANGUL.fullmatch(cleaned) else None


def event_before(form):
    tokens = form.split()
    if not tokens:
        return None
    predicate = plain(tokens[-1])
    if predicate is None or len(predicate) < 2:
        return None
    subject = object_ = None
    for tok in tokens[:-1]:
        w = plain(tok)
        if w is None or len(w) < 3:
            continue
        if w[-1] in "은는이가":
            subject = w[:-1]
        elif w[-1] in "을를":
            object_ = w[:-1]
    if subject is None or object_ is None or subject == object_:
        return None
    return predicate, subject, object_


def match_role(token, subject, object_):
    w = plain(token)
    if w is None:
        return None
    matches = []
    for tag, stem in (("S", subject), ("O", object_)):
        if w == stem or (len(w) == len(stem)+1 and
                         w.startswith(stem) and w[-1] in FOLLOW_SUFFIXES):
            matches.append(tag)
    if len(matches) > 1:
        return "AMBIG"
    return matches[0] if matches else None


def main():
    lock = json.loads((ROOT/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    for key, path in (("source_sha256", SOURCE), ("contract_sha256", ROOT/"CONTRACT.md"),
                      ("run_sha256", ROOT/"run.py"), ("audit_sha256", ROOT/"audit.py"),
                      ("watch_sha256", ROOT/"watch.py")):
        if sha(path) != lock[key]:
            raise RuntimeError("locked input changed: " + key)
    counts = Counter()
    genre_counts = defaultdict(Counter)
    first_docs = {"S": set(), "O": set()}
    all_docs = set()
    all_pairs = set()
    positive_pairs = set()
    families = defaultdict(lambda: {"labels": Counter(), "docs": {"S": set(), "O": set()},
                                    "pairs": set()})
    for docid, genre, forms in fit_documents():
        all_docs.add(docid)
        counts["sentence_pairs"] += max(len(forms)-1, 0)
        for earlier, later in zip(forms, forms[1:]):
            state = event_before(earlier)
            if state is None:
                continue
            predicate, subject, object_ = state
            pair = (subject, object_)
            all_pairs.add(pair)
            counts["eligible_events"] += 1
            genre_counts[genre]["eligible_events"] += 1
            sequence = []
            words = later.split()
            counts["following_hangul_word_starts"] += sum(
                bool(w) and "가" <= w[0] <= "힣" for w in words
            )
            for position, token in enumerate(words):
                role = match_role(token, subject, object_)
                if role is None and token and token[0] in (subject[0], object_[0]):
                    counts["same_initial_nonexact_word_starts"] += 1
                if role:
                    sequence.append((position, role))
            if any(role == "AMBIG" for _, role in sequence):
                counts["events_with_ambiguous_word"] += 1
            unambiguous = [(p, r) for p, r in sequence if r in ("S", "O")]
            if not unambiguous:
                counts["no_exact_return"] += 1
                genre_counts[genre]["no_exact_return"] += 1
                continue
            _, first = unambiguous[0]
            counts[first+"_first"] += 1
            genre_counts[genre][first+"_first"] += 1
            counts["first_return_position_sum"] += unambiguous[0][0]
            if len({r for _, r in unambiguous}) == 2:
                counts["both_roles_return_in_sentence"] += 1
            first_docs[first].add(docid)
            positive_pairs.add(pair)
            family = families[predicate]
            family["labels"][first] += 1
            family["docs"][first].add(docid)
            family["pairs"].add(pair)
    discriminating = {
        pred for pred, item in families.items()
        if item["labels"]["S"] >= 2 and item["labels"]["O"] >= 2
        and len(item["pairs"]) >= 3
    }
    positive_counts = sorted((sum(item["labels"].values()) for item in families.values()),
                             reverse=True)
    positive_total = counts["S_first"] + counts["O_first"]
    metrics = {
        "fit_documents": len(all_docs),
        "sentence_pairs": counts["sentence_pairs"],
        "eligible_events": counts["eligible_events"],
        "eligible_ordered_pairs": len(all_pairs),
        "following_hangul_word_starts": counts["following_hangul_word_starts"],
        "S_first_events": counts["S_first"],
        "S_first_documents": len(first_docs["S"]),
        "O_first_events": counts["O_first"],
        "O_first_documents": len(first_docs["O"]),
        "positive_ordered_pairs": len(positive_pairs),
        "positive_predicate_families": len(families),
        "discriminating_families": len(discriminating),
        "both_roles_return_in_sentence": counts["both_roles_return_in_sentence"],
        "events_with_ambiguous_word": counts["events_with_ambiguous_word"],
        "same_initial_nonexact_word_starts": counts["same_initial_nonexact_word_starts"],
        "no_exact_return": counts["no_exact_return"],
        "first_return_position_sum": counts["first_return_position_sum"],
        "top5_positive_family_share": (
            sum(positive_counts[:5])/positive_total if positive_total else None
        ),
    }
    limits = {"S_first_events": 100, "S_first_documents": 20,
              "O_first_events": 100, "O_first_documents": 20,
              "discriminating_families": 5, "positive_ordered_pairs": 100}
    passed = all(metrics[k] >= threshold for k, threshold in limits.items())
    result = {
        "experiment": "B-17a", "scope": "fit_only_raw_exact_role_return_opportunity",
        "source_sha256": lock["source_sha256"], "metrics": metrics, "limits": limits,
        "genre_counts": {k: dict(v) for k, v in sorted(genre_counts.items())},
        "status": "INPUT_GATE_PASS" if passed else "INPUT_INSUFFICIENT",
        "claim_boundary": "surface return proxy only; no relation model, annotation truth, GLIM ownership, or full LM BPC",
    }
    (ROOT/"RESULT.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                    encoding="utf8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
