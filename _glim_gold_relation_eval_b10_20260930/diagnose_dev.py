"""Exploratory diagnosis on DEV only; not a B-10 gate retest."""
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

BASE = Path(__file__).resolve().parent
ZIP = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
members = (("NXML2502512313.json", "newspaper"), ("SXML2502512312.json", "dialogue"))
counts = Counter()
samples = defaultdict(list)

with zipfile.ZipFile(ZIP) as archive:
    for member, genre in members:
        with archive.open(member) as stream:
            for doc in ijson.items(stream, "document.item"):
                did = doc["id"]
                if hashlib.sha256(("GLIM-B10:" + did).encode()).digest()[0] % 5 == 0:
                    continue
                idx = {s["id"]: s for s in doc["sentence"]}
                for sent in doc["sentence"]:
                    for za in sent.get("ZA", []):
                        for event in za.get("ellipsis") or []:
                            for ant in event.get("antecedent") or []:
                                sid = ant.get("sentence_id")
                                if sid not in idx:
                                    reason = "outside_document"
                                    detail = {"document_id": did, "predicate_sentence": sent["id"],
                                              "source_id": sid, "antecedent": ant}
                                else:
                                    src = idx[sid]
                                    a, b = ant.get("begin"), ant.get("end")
                                    if not isinstance(a, int) or not isinstance(b, int) or a < 0 or b > len(src["form"]):
                                        reason = "offset_out_of_bounds"
                                    elif src["form"][a:b] != ant.get("form"):
                                        reason = "surface_mismatch"
                                    else:
                                        reason = "matched"
                                    detail = {"document_id": did, "predicate_sentence": sent["id"],
                                              "source_id": sid, "antecedent": ant,
                                              "source_form": src["form"],
                                              "source_original_form": src.get("original_form"),
                                              "slice_form": src["form"][a:b] if isinstance(a, int) and isinstance(b, int) else None,
                                              "slice_original": src.get("original_form", "")[a:b] if isinstance(a, int) and isinstance(b, int) else None}
                                key = f"{genre}/{reason}"
                                counts[key] += 1
                                if len(samples[key]) < 5:
                                    samples[key].append(detail)
output = {"DEV_only": True, "counts": counts, "samples": samples}
(BASE / "DEV_DIAG.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf8")
print(json.dumps({"counts": counts, "DEV_only": True}))
