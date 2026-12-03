"""Read-only SRL label vocabulary probe on FIT docs; no text/IDs emitted."""
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import ijson

source = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
out = Path(__file__).resolve().parent/"LABEL_SCHEMA.json"
counts = Counter()
docs = 0
retain = False
for member in ("NXML2502512313.json","SXML2502512312.json"):
    with zipfile.ZipFile(source) as z:
        with z.open(member) as f:
            for prefix,event,value in ijson.parse(f):
                if prefix == "document.item.id" and event == "string":
                    a = hashlib.sha256(("GLIM-B10:"+value).encode()).digest()[0] % 5
                    b = hashlib.sha256(("GLIM-B12:"+value).encode()).digest()[0] % 5
                    retain = a != 0 and b in (2,3,4)
                    docs += int(retain)
                elif (retain and prefix ==
                      "document.item.sentence.item.SRL.item.argument.item.label"
                      and event == "string"):
                    counts[value] += 1
                if docs >= 10 and prefix == "document.item" and event == "end_map":
                    break
    if docs >= 10:
        break
out.write_text(json.dumps({"fit_documents_scanned":docs,"labels":dict(counts)},
                          ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps({"fit_documents_scanned":docs,"labels":dict(counts)},ensure_ascii=False))
