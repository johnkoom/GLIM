"""Independent B-17a FIT-only recount from original JSON, no run.py import."""
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
SOURCE = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
SUFFIXES = tuple("은는이가을를의에")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(1048576):
            h.update(data)
    return h.hexdigest()


def keep(docid):
    a = hashlib.sha256(("GLIM-B10:" + docid).encode("utf8")).digest()[0]
    b = hashlib.sha256(("GLIM-B12:" + docid).encode("utf8")).digest()[0]
    return a % 5 != 0 and b % 5 in (2, 3, 4)


def documents():
    with zipfile.ZipFile(SOURCE) as z:
        for member, genre in (("NXML2502512313.json", "newspaper"),
                              ("SXML2502512312.json", "dialogue")):
            with z.open(member) as stream:
                docid, selected, sentences = None, False, None
                for path, action, value in ijson.parse(stream):
                    if path == "document.item" and action == "start_map":
                        docid, selected, sentences = None, False, []
                    elif path == "document.item.id" and action == "string":
                        docid, selected = value, keep(value)
                    elif path == "document.item.sentence.item.form" and action == "string":
                        if docid is None:
                            raise AssertionError("form preceded ID")
                        if selected:
                            sentences.append(value)
                    elif path == "document.item" and action == "end_map" and selected:
                        yield docid, genre, sentences


def normalized(original):
    last = len(original)
    while last and not ("가" <= original[last-1] <= "힣"):
        last -= 1
    cleaned = original[:last]
    if cleaned and re.fullmatch("[가-힣]+", cleaned):
        return cleaned
    return None


def prior_event(sentence):
    xs = re.findall(r"\S+", sentence)
    if not xs:
        return None
    predicate = normalized(xs[-1])
    if predicate is None or len(predicate) < 2:
        return None
    s = o = None
    for raw in xs[:-1]:
        v = normalized(raw)
        if v is None or len(v) < 3:
            continue
        if v[-1] in ("은", "는", "이", "가"):
            s = v[:-1]
        elif v[-1] in ("을", "를"):
            o = v[:-1]
    if s is None or o is None or s == o:
        return None
    return predicate, s, o


def tag(raw, subject, object_):
    clean = normalized(raw)
    if clean is None:
        return None
    hits = []
    for label, stem in (("S", subject), ("O", object_)):
        if clean == stem or clean in (stem+x for x in SUFFIXES):
            hits.append(label)
    return hits[0] if len(hits) == 1 else "AMBIG" if hits else None


def recount():
    docs = set()
    all_pairs = set()
    positive_pairs = set()
    positives_by_pred = defaultdict(lambda: {"S": 0, "O": 0, "pairs": set()})
    labels_by_doc = {"S": set(), "O": set()}
    numbers = Counter()
    genres = defaultdict(Counter)
    for docid, genre, sentences in documents():
        docs.add(docid)
        numbers["sentence_pairs"] += max(0, len(sentences)-1)
        for i in range(len(sentences)-1):
            state = prior_event(sentences[i])
            if state is None:
                continue
            predicate, subject, object_ = state
            binding = subject, object_
            all_pairs.add(binding)
            numbers["eligible_events"] += 1
            genres[genre]["eligible_events"] += 1
            words = re.findall(r"\S+", sentences[i+1])
            numbers["following_hangul_word_starts"] += sum(
                "가" <= w[0] <= "힣" for w in words
            )
            found = []
            for j, raw in enumerate(words):
                label = tag(raw, subject, object_)
                if label is None and raw[0] in (subject[0], object_[0]):
                    numbers["same_initial_nonexact_word_starts"] += 1
                if label:
                    found.append((j, label))
            if any(label == "AMBIG" for _, label in found):
                numbers["events_with_ambiguous_word"] += 1
            candidates = [(j, label) for j, label in found if label in ("S", "O")]
            if not candidates:
                numbers["no_exact_return"] += 1
                genres[genre]["no_exact_return"] += 1
                continue
            first_position, first_label = candidates[0]
            numbers[first_label+"_first"] += 1
            numbers["first_return_position_sum"] += first_position
            genres[genre][first_label+"_first"] += 1
            labels_by_doc[first_label].add(docid)
            positive_pairs.add(binding)
            if len({label for _, label in candidates}) == 2:
                numbers["both_roles_return_in_sentence"] += 1
            row = positives_by_pred[predicate]
            row[first_label] += 1
            row["pairs"].add(binding)
    both_families = sum(
        row["S"] >= 2 and row["O"] >= 2 and len(row["pairs"]) >= 3
        for row in positives_by_pred.values()
    )
    total_positive = numbers["S_first"]+numbers["O_first"]
    family_counts = sorted(
        (row["S"]+row["O"] for row in positives_by_pred.values()), reverse=True
    )
    return {
        "metrics": {
            "fit_documents": len(docs),
            "sentence_pairs": numbers["sentence_pairs"],
            "eligible_events": numbers["eligible_events"],
            "eligible_ordered_pairs": len(all_pairs),
            "following_hangul_word_starts": numbers["following_hangul_word_starts"],
            "S_first_events": numbers["S_first"],
            "S_first_documents": len(labels_by_doc["S"]),
            "O_first_events": numbers["O_first"],
            "O_first_documents": len(labels_by_doc["O"]),
            "positive_ordered_pairs": len(positive_pairs),
            "positive_predicate_families": len(positives_by_pred),
            "discriminating_families": both_families,
            "both_roles_return_in_sentence": numbers["both_roles_return_in_sentence"],
            "events_with_ambiguous_word": numbers["events_with_ambiguous_word"],
            "same_initial_nonexact_word_starts": numbers["same_initial_nonexact_word_starts"],
            "no_exact_return": numbers["no_exact_return"],
            "first_return_position_sum": numbers["first_return_position_sum"],
            "top5_positive_family_share": (
                sum(family_counts[:5])/total_positive if total_positive else None
            ),
        },
        "genre_counts": {k: dict(v) for k, v in sorted(genres.items())},
    }


def main():
    lock = json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    hash_checks = {
        key: digest(path) == lock[key] for key, path in (
            ("source_sha256", SOURCE), ("contract_sha256", HERE/"CONTRACT.md"),
            ("run_sha256", HERE/"run.py"), ("audit_sha256", HERE/"audit.py"),
            ("watch_sha256", HERE/"watch.py"))
    }
    result = json.loads((HERE/"RESULT.json").read_text(encoding="utf8"))
    own = recount()
    checks = {
        "metrics": own["metrics"] == result["metrics"],
        "genre_counts": own["genre_counts"] == result["genre_counts"],
        "gate": result["status"] == (
            "INPUT_GATE_PASS" if all(
                result["metrics"][k] >= v for k, v in result["limits"].items()
            ) else "INPUT_INSUFFICIENT"
        ),
        "fit_only_source": own["metrics"]["fit_documents"] == 524,
    }
    audit = {"status": "PASS" if all(hash_checks.values()) and all(checks.values())
             else "FAIL", "hash_checks": hash_checks, "independent_recount": checks}
    (HERE/"AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2),
                                   encoding="utf8")
    print(json.dumps(audit))
    if audit["status"] != "PASS":
        raise AssertionError("B-17a independent audit mismatch")


if __name__ == "__main__":
    main()
