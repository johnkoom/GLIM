"""Deterministic raw document selection only; no labels or model selection."""
import hashlib
import json
import zipfile
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = Path('D:/COPURS_말뭉치/NIKL_NEWSPAPER_2025_v1.0.zip')
B6 = ROOT / '_glim_forward_frozen_router_b6_20260929' / 'SELECTION.json'
MEMBERS = {
    'TRAIN': 'NIKL_NEWSPAPER_2025_v1.0/NIRW2500000001.json',
    'EVAL': 'NIKL_NEWSPAPER_2025_v1.0/NIRW2500000002.json',
}
TARGETS = {'TRAIN': 900000, 'EVAL': 180000}


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def select(archive, member, target, forbidden_ids, forbidden_paragraphs):
    selected = []
    output = []
    chars = 0
    seen = set(forbidden_paragraphs)
    with archive.open(member) as stream:
        for doc in ijson.items(stream, 'document.item'):
            paragraphs = doc['paragraph']
            n = sum(len(p['form']) for p in paragraphs)
            if doc['id'] in forbidden_ids or not 500 <= n <= 3000:
                continue
            fingerprints = [text_sha(p['form']) for p in paragraphs if p['form'].strip()]
            if not fingerprints or len(set(fingerprints)) != len(fingerprints) or set(fingerprints) & seen:
                continue
            selected.append(dict(id=doc['id'], chars=n, paragraphs=len(paragraphs),
                                 content_sha256=text_sha('\x1f'.join(p['form'] for p in paragraphs))))
            output.extend(dict(document_id=doc['id'], paragraph_id=p['id'], text=p['form'])
                          for p in paragraphs)
            chars += n
            seen.update(fingerprints)
            if chars >= target:
                break
    assert target <= chars <= target + 3000, (member, chars)
    assert len({x['id'] for x in selected}) == len(selected)
    return selected, output, chars, seen


def main():
    assert not (HERE / 'TRAIN.jsonl').exists() and not (HERE / 'EVAL.jsonl').exists()
    b6_ids = {x['id'] for x in json.loads(B6.read_text(encoding='utf8'))['documents']}
    source = {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for name, member in MEMBERS.items():
            info = archive.getinfo(member)
            source[name] = dict(member=member, bytes=info.file_size, crc32=info.CRC)
        train_docs, train_rows, train_chars, train_fingerprints = select(
            archive, MEMBERS['TRAIN'], TARGETS['TRAIN'], set(), set())
        eval_docs, eval_rows, eval_chars, _ = select(
            archive, MEMBERS['EVAL'], TARGETS['EVAL'], b6_ids | {x['id'] for x in train_docs},
            train_fingerprints)
    assert not {x['id'] for x in train_docs} & {x['id'] for x in eval_docs}
    assert not b6_ids & {x['id'] for x in eval_docs}
    for name, rows in (('TRAIN', train_rows), ('EVAL', eval_rows)):
        with (HERE / (name + '.jsonl')).open('x', encoding='utf8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    result = dict(source_archive=str(ARCHIVE), archive_size=ARCHIVE.stat().st_size,
                  members=source, b6_selection_sha256=file_sha(B6),
                  train=dict(documents=train_docs, document_count=len(train_docs),
                             paragraph_count=len(train_rows), chars=train_chars,
                             raw_sha256=file_sha(HERE / 'TRAIN.jsonl')),
                  eval=dict(documents=eval_docs, document_count=len(eval_docs),
                            paragraph_count=len(eval_rows), chars=eval_chars,
                            raw_sha256=file_sha(HERE / 'EVAL.jsonl')))
    with (HERE / 'SELECTION.json').open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(train_docs=len(train_docs), train_chars=train_chars,
                          eval_docs=len(eval_docs), eval_chars=eval_chars), ensure_ascii=False))


if __name__ == '__main__':
    main()
