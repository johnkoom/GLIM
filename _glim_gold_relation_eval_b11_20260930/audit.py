"""Independent full-source B-11 audit; never prints holdout item labels."""
from __future__ import annotations

import hashlib
import json
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

BASE = Path(__file__).resolve().parent
MEMBERS = (("NXML2502512313.json", "newspaper"), ("SXML2502512312.json", "dialogue"))
QUERY_KEYS = {"corpus", "document_id", "sentence_id", "word_id", "begin", "end"}


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as fd:
        while True:
            piece = fd.read(1048576)
            if not piece:
                return h.hexdigest()
            h.update(piece)


def check_span(sent, span):
    if not isinstance(span, dict):
        return False
    a, b = span.get("begin"), span.get("end")
    return (type(a) is int and type(b) is int and 0 <= a < b <= len(sent["form"])
            and sent["form"][a:b] == span.get("form"))


def inspect_case(sent, pred, event, location):
    own_id = sent["id"]
    if pred.get("sentence_id") != own_id or not check_span(sent, pred):
        return "invalid_predicate", [], False
    pword = [w for w in sent.get("word", []) if w.get("id") == pred.get("word_id")]
    if len(pword) != 1 or (pword[0].get("begin"), pword[0].get("end")) != (pred["begin"], pred["end"]):
        return "invalid_predicate", [], False
    spans = event.get("antecedent")
    if not isinstance(spans, list) or not spans:
        return "missing_antecedent", [], False
    extracted = []
    past_only = True
    impossible = False
    invalid = False
    placeholder = False
    for ant in spans:
        if isinstance(ant, dict) and (ant.get("form"), ant.get("begin"), ant.get("end")) == ("#", "", ""):
            placeholder = True
            extracted.append({"raw": ant, "status": "unaddressable_placeholder"})
            continue
        sid = ant.get("sentence_id") if isinstance(ant, dict) else None
        if sid not in location:
            invalid = True
            extracted.append({"raw": ant, "status": "invalid_source"})
            continue
        source_pos, source_sent = location[sid]
        if not check_span(source_sent, ant):
            invalid = True
            extracted.append({"raw": ant, "status": "invalid_source"})
            continue
        pred_pos = location[own_id][0]
        is_earlier = source_pos < pred_pos
        past_only = past_only and is_earlier
        if not (is_earlier or source_pos == pred_pos and ant["end"] <= pred["begin"]):
            impossible = True
        extracted.append({"sentence_id": sid, "begin": ant["begin"], "end": ant["end"],
                          "form": ant["form"], "previous_sentence": is_earlier})
    category = ("invalid_source" if invalid else "unaddressable_placeholder" if placeholder else
                "noncausal_future" if impossible else "causal_exact")
    return category, extracted, past_only


def main():
    tic = time.perf_counter()
    lock = json.loads((BASE / "SOURCE_LOCK.json").read_text(encoding="utf-8"))
    result = json.loads((BASE / "RESULT.json").read_text(encoding="utf-8"))
    source = Path(lock["source"])
    assert source.stat().st_size == lock["bytes"] and file_hash(source) == lock["sha256"]
    assert lock["sha256"] == result["source_sha256"]
    for name, metadata in lock["scripts"].items():
        assert (BASE / name).stat().st_size == metadata["bytes"]
        assert file_hash(BASE / name) == metadata["sha256"]
    totals = {name: Counter() for name in ("DEV", "HOLDOUT")}
    genres = defaultdict(Counter)
    causal_docs = {name: set() for name in totals}
    dev_case_count = query_count = 0
    with zipfile.ZipFile(source) as archive, \
         (BASE / "DEV_CASES.jsonl").open(encoding="utf-8") as devfd, \
         (BASE / "HOLDOUT_QUERIES.jsonl").open(encoding="utf-8") as queryfd:
        for member, genre in MEMBERS:
            info = archive.getinfo(member)
            expected = lock["members"][member]
            assert (info.file_size, info.compress_size, f"{info.CRC:08x}") == (
                expected["bytes"], expected["compressed_bytes"], expected["crc32"])
            with archive.open(member) as contents:
                for doc in ijson.items(contents, "document.item"):
                    did = doc["id"]
                    key = hashlib.sha256(f"GLIM-B10:{did}".encode("utf-8")).digest()[0]
                    split = "HOLDOUT" if key % 5 == 0 else "DEV"
                    t, g = totals[split], genres[f"{split}/{genre}"]
                    t["documents"] += 1
                    g["documents"] += 1
                    sentences = doc.get("sentence") or []
                    positions = {x["id"]: (i, x) for i, x in enumerate(sentences)}
                    assert len(positions) == len(sentences)
                    roles = set()
                    annotated = set()
                    for sent in sentences:
                        sid = sent["id"]
                        t["sentences"] += 1
                        g["sentences"] += 1
                        for w in sent.get("word", []):
                            t["word_queries"] += 1
                            g["word_queries"] += 1
                            if split == "HOLDOUT":
                                query = json.loads(queryfd.readline())
                                assert set(query) == QUERY_KEYS, "Holdout query contains extra fields"
                                assert query == {"corpus": genre, "document_id": did, "sentence_id": sid,
                                                 "word_id": w["id"], "begin": w["begin"], "end": w["end"]}, \
                                    "Holdout query mismatch"
                                query_count += 1
                        for entry in sent.get("SRL", []):
                            roles.add((sid, (entry.get("predicate") or {}).get("word_id")))
                        for zi, za in enumerate(sent.get("ZA", [])):
                            t["za_records"] += 1
                            g["za_records"] += 1
                            pred = za.get("predicate") or {}
                            cases = za.get("ellipsis") or []
                            if cases and pred.get("sentence_id") == sid and check_span(sent, pred):
                                pp = [w for w in sent.get("word", []) if w.get("id") == pred.get("word_id")]
                                if len(pp) == 1 and (pp[0].get("begin"), pp[0].get("end")) == (
                                        pred["begin"], pred["end"]):
                                    annotated.add((sid, pred.get("word_id")))
                            for ei, event in enumerate(cases):
                                category, ants, earlier_only = inspect_case(sent, pred, event, positions)
                                t["events"] += 1
                                g["events"] += 1
                                t[category] += 1
                                g[category] += 1
                                if category == "causal_exact":
                                    causal_docs[split].add(did)
                                    name = "all_previous_sentence" if earlier_only else "includes_same_sentence"
                                    t[name] += 1
                                    g[name] += 1
                                    kind = "composite_causal" if len(ants) > 1 else "single_causal"
                                    t[kind] += 1
                                    g[kind] += 1
                                if split == "DEV":
                                    stored = json.loads(devfd.readline())
                                    assert stored == {"corpus": genre, "document_id": did,
                                                      "sentence_id": sid, "za_index": zi,
                                                      "ellipsis_index": ei, "predicate": pred,
                                                      "restored": event.get("restored"),
                                                      "antecedents": ants, "category": category}, \
                                        "DEV case mismatch"
                                    dev_case_count += 1
                    t["srl_predicates"] += len(roles)
                    g["srl_predicates"] += len(roles)
                    t["no_annotated_ellipsis"] += len(roles - annotated)
                    g["no_annotated_ellipsis"] += len(roles - annotated)
        assert not devfd.readline() and not queryfd.readline(), "Unexpected trailing rows"
    for split in totals:
        totals[split]["causal_documents"] = len(causal_docs[split])
        assert dict(totals[split]) == result["stats"][split], "Aggregate mismatch"
    assert {x: dict(y) for x, y in genres.items()} == result["by_genre"]
    invalid = sum(totals[split][key] for split in totals for key in
                  ("invalid_predicate", "invalid_source"))
    events = sum(totals[split]["events"] for split in totals)
    fraction = invalid / events if events else None
    assert fraction == result["invalid_fraction"]
    dev = totals["DEV"]
    status = ("INPUT_INVALID" if events and fraction > .05 else
              "INPUT_GATE_PASS" if dev["causal_exact"] >= 500 and
              dev["causal_documents"] >= 100 and dev["all_previous_sentence"] >= 100 else
              "INCONCLUSIVE_SAMPLE")
    assert status == result["status"]
    record = {"audit": "PASS", "seconds": time.perf_counter() - tic,
              "dev_cases_checked": dev_case_count, "holdout_query_rows_checked": query_count,
              "source_sha256": lock["sha256"], "holdout_labels_emitted": False}
    (BASE / "AUDIT.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
