"""Deterministically select branch-new raw documents before opening predictions."""
import hashlib
import json
import struct
import zipfile
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = Path('D:/COPURS_말뭉치/NIKL_NEWSPAPER_2025_v1.0.zip')
MEMBER = 'NIKL_NEWSPAPER_2025_v1.0/NIRW2500000002.json'
FIT = ROOT / '_glim_relation_replication_20260912' / 'TRAIN.jsonl'
OLD = ROOT / '_glim_context_routes_20260919' / 'TEST.jsonl'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def text_hash(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def content_hash(paragraphs):
    h = hashlib.sha256()
    for p in paragraphs:
        data = p['form'].encode('utf-8')
        h.update(struct.pack('<Q', len(data)))
        h.update(data)
    return h.hexdigest()


def main():
    assert not (HERE / 'FORWARD.jsonl').exists()
    old = rows(FIT) + rows(OLD)
    used_ids = {r['document_id'] for r in old}
    used_text = {text_hash(r['text']) for r in old if r['text'].strip()}
    chosen, lines = [], []
    seen_text = set()
    chars = 0
    with zipfile.ZipFile(SOURCE) as z:
        info = z.getinfo(MEMBER)
        source_meta = {'archive': str(SOURCE), 'archive_size': SOURCE.stat().st_size,
                       'member': MEMBER, 'member_uncompressed_bytes': info.file_size,
                       'member_crc32': info.CRC}
        with z.open(MEMBER) as f:
            for doc in ijson.items(f, 'document.item'):
                ps = doc['paragraph']
                n = sum(len(p['form']) for p in ps)
                if doc['id'] in used_ids or not 1000 <= n <= 1800:
                    continue
                paragraph_hashes = [text_hash(p['form']) for p in ps if p['form'].strip()]
                if (not paragraph_hashes or len(set(paragraph_hashes)) != len(paragraph_hashes)
                        or set(paragraph_hashes) & (used_text | seen_text)):
                    continue
                csha = content_hash(ps)
                h = hashlib.sha256(('glim-b6-20260929:' + doc['id'] + ':' + csha).encode('utf-8')).digest()
                if int.from_bytes(h[:8], 'little') % 5:
                    continue
                if chars+n > 30600:
                    raise RuntimeError('INPUT_INVALID character cap before 17 documents')
                chosen.append({'id': doc['id'], 'characters': n, 'content_sha256': csha,
                               'paragraphs': len(ps)})
                lines.extend({'document_id': doc['id'], 'paragraph_id': p['id'], 'text': p['form']} for p in ps)
                chars += n
                seen_text.update(paragraph_hashes)
                if len(chosen) == 17:
                    break
    if len(chosen) != 17:
        raise RuntimeError('INPUT_INVALID fewer than 17 selected documents')
    assert chars <= 30600 and sum(len(x['text']) for x in rows(FIT)) + chars <= 100000
    raw = ''.join(json.dumps(x, ensure_ascii=False, separators=(',', ':'))+'\n' for x in lines)
    (HERE / 'FORWARD.jsonl').write_text(raw, encoding='utf-8')
    selection = {'source': source_meta, 'algorithm': 'first 17 eligible docs in member order; SHA256 first8 little mod5=0',
                 'documents': chosen, 'document_count': len(chosen), 'characters': chars,
                 'paragraphs': len(lines), 'forward_sha256': sha(HERE / 'FORWARD.jsonl'),
                 'prior_fit_sha256': sha(FIT), 'prior_eval_sha256': sha(OLD)}
    (HERE / 'SELECTION.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'documents': len(chosen), 'characters': chars, 'paragraphs': len(lines)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
