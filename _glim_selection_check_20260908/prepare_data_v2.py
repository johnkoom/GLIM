"""Before any natural score: exclude cross-split exact paragraph duplicates as whole documents."""
import hashlib
import json
import time
import zipfile
from collections import Counter
from pathlib import Path

from prepare_data import SOURCE, MEMBER, EXPECTED, MINIMUM, content_hash

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.perf_counter()
    assert not any((HERE / name).exists() for name in (
        "RESULT.json", "SELECTION_LOCK.json", "MANIFEST_V2.json", "A_V2.jsonl", "B_V2.jsonl", "C_V2.jsonl"))
    prior = json.loads((HERE / "MANIFEST.json").read_text(encoding="utf-8"))
    assert prior["identical_nonempty_paragraph_texts_across_splits"] == {"A_B": 0, "A_C": 0, "B_C": 2}
    with zipfile.ZipFile(SOURCE) as archive:
        data = archive.read(MEMBER)
    assert hashlib.sha256(data).hexdigest() == EXPECTED
    obj = json.loads(data.decode("utf-8-sig"))
    records, documents = {s: [] for s in MINIMUM}, {s: [] for s in MINIMUM}
    sizes, seen_ids, seen_content, seen_pids = Counter(), set(), set(), set()
    paragraph_owners, skipped, whole_duplicates = {}, [], 0
    for document in obj["document"]:
        docid, paragraphs = document["id"], document["paragraph"]
        assert isinstance(docid, str) and docid not in seen_ids
        seen_ids.add(docid)
        assert isinstance(paragraphs, list) and paragraphs
        for p in paragraphs:
            assert isinstance(p["id"], str) and isinstance(p["form"], str)
            assert not any(0xD800 <= ord(c) <= 0xDFFF for c in p["form"])
        digest = content_hash(paragraphs)
        if digest in seen_content:
            whole_duplicates += 1
            continue
        seen_content.add(digest)
        bucket = int(digest, 16) % 10
        split = "A" if bucket < 8 else ("B" if bucket == 8 else "C")
        if sizes[split] >= MINIMUM[split]:
            continue
        paragraph_hashes = {
            hashlib.sha256(p["form"].encode("utf-8")).hexdigest()
            for p in paragraphs if p["form"]
        }
        conflicts = sorted(h for h in paragraph_hashes
                           if h in paragraph_owners and paragraph_owners[h] != split)
        if conflicts:
            skipped.append({"document_id": docid, "split": split,
                            "content_sha256": digest, "conflicting_paragraph_hashes": conflicts,
                            "whole_document_raw_scalars": sum(len(p["form"]) for p in paragraphs)})
            continue
        documents[split].append({"id": docid, "content_sha256": digest})
        for h in paragraph_hashes:
            paragraph_owners[h] = split
        for p in paragraphs:
            assert p["id"] not in seen_pids
            seen_pids.add(p["id"])
            records[split].append({"document_id": docid, "paragraph_id": p["id"], "text": p["form"]})
            sizes[split] += len(p["form"])
        if all(sizes[s] >= MINIMUM[s] for s in MINIMUM):
            break
    assert all(sizes[s] >= MINIMUM[s] for s in MINIMUM)
    pairs = (("A", "B"), ("A", "C"), ("B", "C"))
    paragraph_sets = {s: {hashlib.sha256(r["text"].encode("utf-8")).hexdigest()
                          for r in rows if r["text"]} for s, rows in records.items()}
    overlaps = {a + "_" + b: len(paragraph_sets[a] & paragraph_sets[b]) for a, b in pairs}
    assert not any(overlaps.values())
    for a, b in pairs:
        for key in ("id", "content_sha256"):
            assert not ({d[key] for d in documents[a]} & {d[key] for d in documents[b]})
    manifest = {
        "status": "PASS_NATIVE_INPUT_SCHEMA_AND_EXACT_PARAGRAPH_SEPARATION",
        "version": 2, "source": str(SOURCE), "member": MEMBER, "member_sha256": EXPECTED,
        "archive_bytes": SOURCE.stat().st_size, "member_bytes": len(data),
        "native_documents_in_member": len(obj["document"]),
        "split_rule": prior["split_rule"], "minimum_raw_scalars": MINIMUM,
        "overlap_rule": "Native order; first accepted nonempty paragraph owns its split. Reject a whole later document assigned to another split if any paragraph hash conflicts; continue that same fixed split to its minimum.",
        "whole_documents": True, "normalization": "none", "inserted_scalar_separators": 0,
        "eos_policy": "one additional prediction per native paragraph",
        "duplicate_whole_documents_skipped_before_fill": whole_duplicates,
        "cross_split_overlap_documents_skipped": skipped,
        "identical_nonempty_paragraph_texts_across_splits": overlaps,
        "prior_input_manifest_sha256": sha(HERE / "MANIFEST.json"),
        "reason_for_pretraining_input_revision": "Two exact B/C paragraphs, 307 C scalars, found before any natural loss or candidate selection. Original inputs preserved; no outcome-directed replacement.",
        "natural_scoring_has_started": False, "splits": {},
    }
    source_by_id = {d["id"]: d for d in obj["document"]}
    for split, rows in records.items():
        output = HERE / (split + "_V2.jsonl")
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        reread = [json.loads(line) for line in output.open(encoding="utf-8")]
        assert reread == rows
        for d in documents[split]:
            exported = [r for r in reread if r["document_id"] == d["id"]]
            native = source_by_id[d["id"]]["paragraph"]
            assert [(r["paragraph_id"], r["text"]) for r in exported] == [(p["id"], p["form"]) for p in native]
        manifest["splits"][split] = {
            "file": output.name, "sha256": sha(output), "bytes": output.stat().st_size,
            "documents": documents[split], "document_count": len(documents[split]),
            "paragraphs": len(rows), "raw_scalars": sizes[split],
            "prediction_events": sizes[split] + len(rows),
            "hangul_scalars": sum(0xAC00 <= ord(c) <= 0xD7A3 for r in rows for c in r["text"]),
        }
    manifest["preparation_seconds"] = time.perf_counter() - started
    manifest["source_code_sha256"] = sha(Path(__file__))
    manifest["imported_preparation_code_sha256"] = sha(HERE / "prepare_data.py")
    with (HERE / "MANIFEST_V2.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    summary = {s: {k: v for k, v in m.items() if k != "documents"} for s, m in manifest["splits"].items()}
    print(json.dumps({"status": manifest["status"], "splits": summary, "overlaps": overlaps,
                      "whole_documents_skipped": len(skipped), "seconds": manifest["preparation_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
