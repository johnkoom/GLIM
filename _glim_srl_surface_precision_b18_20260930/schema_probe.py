"""Read-only field-name probe for one FIT SRL record; no annotation values emitted."""
import hashlib
import json
import zipfile
from pathlib import Path

import ijson

source = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
out = Path(__file__).resolve().parent/"SCHEMA_FIELDS.json"
root = "document.item.sentence.item.SRL.item"
found = []
with zipfile.ZipFile(source) as z:
    with z.open("NXML2502512313.json") as f:
        current_id = None
        retain = False
        started = False
        for prefix, event, value in ijson.parse(f):
            if prefix == "document.item.id" and event == "string":
                current_id = value
                excluded = hashlib.sha256(("GLIM-B10:" + value).encode()).digest()[0] % 5 == 0
                tune_split = hashlib.sha256(("GLIM-B12:" + value).encode()).digest()[0] % 5
                retain = not excluded and tune_split in (2, 3, 4)
            if retain and prefix == root and event == "start_map":
                started = True
            if started and prefix.startswith(root):
                found.append([prefix[len(root):], event, type(value).__name__])
            if started and prefix == root and event == "end_map":
                break
out.write_text(json.dumps({"source_member":"NXML2502512313.json",
                           "fit_document_id_sha256": hashlib.sha256(current_id.encode()).hexdigest(),
                           "fields":found}, ensure_ascii=False, indent=2), encoding="utf8")
print(json.dumps({"field_count":len(found),"fields":found}, ensure_ascii=False))
