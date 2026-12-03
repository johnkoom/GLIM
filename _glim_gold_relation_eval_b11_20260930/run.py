"""B-11 preregistered input audit. No model is trained or scored here."""
from __future__ import annotations

import hashlib
import json
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
SOURCE = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
MEMBERS = (("NXML2502512313.json", "newspaper"), ("SXML2502512312.json", "dialogue"))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jline(f, row):
    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def holdout(doc_id: str) -> bool:
    return hashlib.sha256(("GLIM-B10:" + doc_id).encode("utf-8")).digest()[0] % 5 == 0


def span_valid(sentence, span, *, match_word=False):
    try:
        a, b = span["begin"], span["end"]
        if not isinstance(a, int) or not isinstance(b, int) or a < 0 or b <= a:
            return False
        form = sentence["form"]
        if b > len(form) or form[a:b] != span["form"]:
            return False
        if match_word:
            matching = [w for w in sentence.get("word", []) if w.get("id") == span.get("word_id")]
            return len(matching) == 1 and matching[0].get("begin") == a and matching[0].get("end") == b
        return True
    except (KeyError, TypeError):
        return False


def classify(sentence, za, ellipsis, sent_index):
    pred = za.get("predicate") or {}
    pred_id = pred.get("sentence_id")
    if pred_id != sentence.get("id") or not span_valid(sentence, pred, match_word=True):
        return "invalid_predicate", [], False
    source = ellipsis.get("antecedent")
    if not isinstance(source, list) or not source:
        return "missing_antecedent", [], False
    rows = []
    invalid = False
    placeholder = False
    future = False
    all_previous = True
    for ant in source:
        if isinstance(ant, dict) and ant.get("form") == "#" and ant.get("begin") == "" and ant.get("end") == "":
            placeholder = True
            rows.append({"raw": ant, "status": "unaddressable_placeholder"})
            continue
        if not isinstance(ant, dict) or ant.get("sentence_id") not in sent_index:
            invalid = True
            rows.append({"raw": ant, "status": "invalid_source"})
            continue
        index, ant_sent = sent_index[ant["sentence_id"]]
        if not span_valid(ant_sent, ant):
            invalid = True
            rows.append({"raw": ant, "status": "invalid_source"})
            continue
        a, b = ant["begin"], ant["end"]
        pred_index = sent_index[pred_id][0]
        is_past_sentence = index < pred_index
        all_previous &= is_past_sentence
        causal = is_past_sentence or (index == pred_index and b <= pred["begin"])
        future |= not causal
        rows.append({"sentence_id": ant["sentence_id"], "begin": a, "end": b,
                     "form": ant["form"], "previous_sentence": is_past_sentence})
    category = ("invalid_source" if invalid else "unaddressable_placeholder" if placeholder else
                "noncausal_future" if future else "causal_exact")
    return category, rows, bool(all_previous)


def main():
    started = time.perf_counter()
    scripts = {name: {"bytes": (HERE / name).stat().st_size, "sha256": digest(HERE / name)}
               for name in ("CONTRACT.md", "run.py", "audit.py", "watch.py")}
    with zipfile.ZipFile(SOURCE) as archive:
        source_lock = {"source": str(SOURCE), "bytes": SOURCE.stat().st_size,
                       "sha256": digest(SOURCE), "members": {
                           name: {"bytes": archive.getinfo(name).file_size,
                                  "compressed_bytes": archive.getinfo(name).compress_size,
                                  "crc32": f"{archive.getinfo(name).CRC:08x}"}
                           for name, _ in MEMBERS}, "scripts": scripts}
        (HERE / "SOURCE_LOCK.json").write_text(json.dumps(source_lock, indent=2), encoding="utf-8")
        stats = {split: Counter() for split in ("DEV", "HOLDOUT")}
        by_genre = defaultdict(Counter)
        docs_with_causal = {split: set() for split in stats}
        with (HERE / "DEV_CASES.jsonl").open("w", encoding="utf-8") as dev_cases, \
             (HERE / "HOLDOUT_QUERIES.jsonl").open("w", encoding="utf-8") as hold_queries:
            for member, genre in MEMBERS:
                with archive.open(member) as stream:
                    for doc in ijson.items(stream, "document.item"):
                        doc_id = doc["id"]
                        split = "HOLDOUT" if holdout(doc_id) else "DEV"
                        s = stats[split]
                        g = by_genre[(split, genre)]
                        s["documents"] += 1
                        g["documents"] += 1
                        sentences = doc.get("sentence") or []
                        sent_index = {x["id"]: (i, x) for i, x in enumerate(sentences)}
                        assert len(sent_index) == len(sentences), "Duplicate sentence ID"
                        annotated = set()
                        predicates = set()
                        for sent in sentences:
                            sid = sent["id"]
                            s["sentences"] += 1
                            g["sentences"] += 1
                            for w in sent.get("word", []):
                                s["word_queries"] += 1
                                g["word_queries"] += 1
                                if split == "HOLDOUT":
                                    jline(hold_queries, {"corpus": genre, "document_id": doc_id,
                                                          "sentence_id": sid, "word_id": w["id"],
                                                          "begin": w["begin"], "end": w["end"]})
                            for role in sent.get("SRL", []):
                                p = role.get("predicate") or {}
                                predicates.add((sid, p.get("word_id")))
                            for zi, za in enumerate(sent.get("ZA", [])):
                                s["za_records"] += 1
                                g["za_records"] += 1
                                p = za.get("predicate") or {}
                                ellipses = za.get("ellipsis") or []
                                if ellipses and p.get("sentence_id") == sid and span_valid(sent, p, match_word=True):
                                    annotated.add((sid, p.get("word_id")))
                                for ei, ellipsis in enumerate(ellipses):
                                    category, antecedents, all_previous = classify(sent, za, ellipsis, sent_index)
                                    s["events"] += 1
                                    g["events"] += 1
                                    s[category] += 1
                                    g[category] += 1
                                    if category == "causal_exact":
                                        docs_with_causal[split].add(doc_id)
                                        if all_previous:
                                            s["all_previous_sentence"] += 1
                                            g["all_previous_sentence"] += 1
                                        else:
                                            s["includes_same_sentence"] += 1
                                            g["includes_same_sentence"] += 1
                                        if len(antecedents) > 1:
                                            s["composite_causal"] += 1
                                            g["composite_causal"] += 1
                                        else:
                                            s["single_causal"] += 1
                                            g["single_causal"] += 1
                                    if split == "DEV":
                                        jline(dev_cases, {"corpus": genre, "document_id": doc_id,
                                                          "sentence_id": sid, "za_index": zi,
                                                          "ellipsis_index": ei,
                                                          "predicate": p, "restored": ellipsis.get("restored"),
                                                          "antecedents": antecedents, "category": category})
                        s["srl_predicates"] += len(predicates)
                        g["srl_predicates"] += len(predicates)
                        s["no_annotated_ellipsis"] += len(predicates - annotated)
                        g["no_annotated_ellipsis"] += len(predicates - annotated)
        for split in stats:
            stats[split]["causal_documents"] = len(docs_with_causal[split])
        dev = stats["DEV"]
        invalid = sum(stats[split][category] for split in stats for category in
                      ("invalid_predicate", "invalid_source"))
        total_events = sum(stats[split]["events"] for split in stats)
        if total_events and invalid / total_events > .05:
            verdict = "INPUT_INVALID"
        elif (dev["causal_exact"] >= 500 and dev["causal_documents"] >= 100
              and dev["all_previous_sentence"] >= 100):
            verdict = "INPUT_GATE_PASS"
        else:
            verdict = "INCONCLUSIVE_SAMPLE"
        result = {"status": verdict, "seconds": time.perf_counter() - started,
                  "invalid_fraction": invalid / total_events if total_events else None,
                  "stats": {x: dict(y) for x, y in stats.items()},
                  "by_genre": {f"{x[0]}/{x[1]}": dict(y) for x, y in by_genre.items()},
                  "source_sha256": source_lock["sha256"],
                  "read_policy": "HOLDOUT individual ZA labels and forms are not emitted"}
        (HERE / "RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"status": verdict, "seconds": result["seconds"],
                          "stats": result["stats"], "invalid_fraction": result["invalid_fraction"]},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
