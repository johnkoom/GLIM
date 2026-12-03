"""Prepare exact native paragraph records and document-exclusive fixed splits."""
import hashlib
import json
import struct
import time
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = Path("D:/COPURS_말뭉치/NIKL_NEWSPAPER_2025_v1.0.zip")
MEMBER = "NIKL_NEWSPAPER_2025_v1.0/NIRW2500000001.json"
EXPECTED = "9a1fb14a8c7d4e765c47b639ccc1610596eed3d805ef32f62090f437456506af"
MINIMUM = {"A": 32768, "B": 8192, "C": 8192}


def content_hash(paragraphs):
    h = hashlib.sha256()
    for paragraph in paragraphs:
        b = paragraph["form"].encode("utf-8")
        h.update(struct.pack("<Q", len(b)))
        h.update(b)
    return h.hexdigest()


def main():
    started = time.perf_counter()
    assert not (HERE / "MANIFEST.json").exists(), "input preparation already exists"
    assert not any((HERE / (s + ".jsonl")).exists() for s in MINIMUM)
    with zipfile.ZipFile(SOURCE) as archive:
        data = archive.read(MEMBER)
    assert hashlib.sha256(data).hexdigest() == EXPECTED
    obj = json.loads(data.decode("utf-8-sig"))
    records = {s: [] for s in MINIMUM}
    documents = {s: [] for s in MINIMUM}
    sizes = Counter()
    seen_documents, seen_content, seen_paragraphs = set(), set(), set()
    duplicates = 0
    for document in obj["document"]:
        docid = document["id"]
        assert isinstance(docid, str) and docid not in seen_documents
        seen_documents.add(docid)
        paragraphs = document["paragraph"]
        assert isinstance(paragraphs, list) and paragraphs
        for p in paragraphs:
            assert isinstance(p["id"], str) and isinstance(p["form"], str)
            assert not any(0xD800 <= ord(c) <= 0xDFFF for c in p["form"])
        digest = content_hash(paragraphs)
        if digest in seen_content:
            duplicates += 1
            continue
        seen_content.add(digest)
        bucket = int(digest, 16) % 10
        split = "A" if bucket < 8 else ("B" if bucket == 8 else "C")
        if sizes[split] >= MINIMUM[split]:
            continue
        documents[split].append({"id": docid, "content_sha256": digest})
        for paragraph in paragraphs:
            pid = paragraph["id"]
            assert pid not in seen_paragraphs
            seen_paragraphs.add(pid)
            record = {"document_id": docid, "paragraph_id": pid, "text": paragraph["form"]}
            records[split].append(record)
            sizes[split] += len(record["text"])
        if all(sizes[s] >= MINIMUM[s] for s in MINIMUM):
            break
    assert all(sizes[s] >= MINIMUM[s] for s in MINIMUM)
    for left in MINIMUM:
        for right in MINIMUM:
            if left != right:
                assert not ({d["id"] for d in documents[left]} & {d["id"] for d in documents[right]})
                assert not ({d["content_sha256"] for d in documents[left]} & {d["content_sha256"] for d in documents[right]})
    manifest = {
        "status": "PASS_NATIVE_INPUT_SCHEMA", "source": str(SOURCE), "member": MEMBER,
        "member_sha256": EXPECTED, "archive_bytes": SOURCE.stat().st_size,
        "member_bytes": len(data), "native_documents_in_member": len(obj["document"]),
        "split_rule": "SHA256 of length-framed ordered paragraph forms modulo 10: A<8, B=8, C=9",
        "minimum_raw_scalars": MINIMUM, "whole_documents": True,
        "normalization": "none", "inserted_scalar_separators": 0,
        "eos_policy": "one additional prediction per native paragraph",
        "duplicate_whole_documents_skipped_before_fill": duplicates, "splits": {},
    }
    paragraph_hash_sets = {}
    for split, rows in records.items():
        output = HERE / (split + ".jsonl")
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            for record in rows:
                stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        scalar_count = sum(len(r["text"]) for r in rows)
        paragraph_hash_sets[split] = {
            hashlib.sha256(r["text"].encode("utf-8")).hexdigest() for r in rows if r["text"]
        }
        manifest["splits"][split] = {
            "file": output.name, "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "bytes": output.stat().st_size, "documents": documents[split],
            "document_count": len(documents[split]), "paragraphs": len(rows),
            "raw_scalars": scalar_count, "prediction_events": scalar_count + len(rows),
            "hangul_scalars": sum(0xAC00 <= ord(c) <= 0xD7A3 for r in rows for c in r["text"]),
        }
        # Independently round-trip every exported native record; no lossy text builder.
        reread = [json.loads(line) for line in output.open(encoding="utf-8")]
        assert reread == rows
    manifest["identical_nonempty_paragraph_texts_across_splits"] = {
        a + "_" + b: len(paragraph_hash_sets[a] & paragraph_hash_sets[b])
        for a, b in (("A", "B"), ("A", "C"), ("B", "C"))
    }
    manifest["preparation_seconds"] = time.perf_counter() - started
    manifest["source_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (HERE / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {s: {k: v for k, v in m.items() if k != "documents"} for s, m in manifest["splits"].items()}
    print(json.dumps({"status": manifest["status"], "splits": summary,
                      "paragraph_overlap": manifest["identical_nonempty_paragraph_texts_across_splits"],
                      "preparation_seconds": manifest["preparation_seconds"]}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
