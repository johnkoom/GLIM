"""New whole-document split, excluding earlier exposed selector inputs."""
import hashlib
import json
import struct
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MIN = dict(TRAIN=65536, CAL=16384, TEST=16384)
EXPECTED = '9a1fb14a8c7d4e765c47b639ccc1610596eed3d805ef32f62090f437456506af'


def digest(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def main():
    assert not (HERE/'MANIFEST.json').exists()
    old_ids, old_paras, prior = set(), set(), {}
    inputs = [ROOT/'_glim_selection_check_20260908'/(name+'.jsonl')
              for name in ('A','B','C','A_V2','B_V2','C_V2')]
    inputs += [ROOT/'_glim_natural_soft_rules_20260909'/(name+'.jsonl')
               for name in ('TRAIN','CAL','TEST')]
    inputs += [ROOT/'_glim_natural_pair_condition_20260909'/(name+'.jsonl')
               for name in ('TRAIN','CAL','TEST')]
    inputs += [ROOT/'_glim_residual_condition_20260909'/(name+'.jsonl')
               for name in ('TRAIN','CAL','TEST')]
    inputs += [ROOT/'_glim_progress_gate_20260910'/(name+'.jsonl')
               for name in ('TRAIN','CAL','TEST')]
    inputs += [ROOT/'_glim_progress_relation_20260910'/(name+'.jsonl')
               for name in ('TRAIN','CAL','TEST')]
    for path in inputs:
        data = path.read_bytes()
        prior[str(path)] = hashlib.sha256(data).hexdigest()
        for line in data.decode('utf8').splitlines():
            r = json.loads(line)
            old_ids.add(r['document_id'])
            if r['text'].strip(): old_paras.add(digest(r['text']))
    source = Path('D:/COPURS_말뭉치/NIKL_NEWSPAPER_2025_v1.0.zip')
    member = 'NIKL_NEWSPAPER_2025_v1.0/NIRW2500000001.json'
    with zipfile.ZipFile(source) as z:
        raw = z.read(member)
    assert hashlib.sha256(raw).hexdigest() == EXPECTED
    source_bytes = len(raw)
    obj = json.loads(raw)
    del raw
    sizes, skipped = Counter(), Counter()
    rows, docs = {s: [] for s in MIN}, {s: [] for s in MIN}
    seen_id, selected_para, selected_doc = set(), set(), set()
    for doc in obj['document']:
        docid, paras = doc['id'], doc['paragraph']
        assert isinstance(docid, str) and docid not in seen_id
        seen_id.add(docid)
        assert isinstance(paras, list) and paras
        for p in paras:
            assert isinstance(p['id'], str) and isinstance(p['form'], str)
            assert all(not 0xD800 <= ord(c) <= 0xDFFF for c in p['form'])
        ph = {digest(p['form']) for p in paras if p['form'].strip()}
        if docid in old_ids or ph & old_paras:
            skipped['previously_exposed'] += 1
            continue
        n = sum(len(p['form']) for p in paras)
        if not 0 < n <= 8192:
            skipped['document_length'] += 1
            continue
        h = hashlib.sha256()
        for p in paras:
            b = p['form'].encode('utf8')
            h.update(struct.pack('<Q',len(b)))
            h.update(b)
        dh = h.hexdigest()
        bucket = int(digest('relation-replication-97601:'+dh),16) % 10
        split = 'TRAIN' if bucket < 8 else 'CAL' if bucket == 8 else 'TEST'
        if sizes[split] >= MIN[split]: continue
        if ph & selected_para or dh in selected_doc:
            skipped['selected_exact_duplicate'] += 1
            continue
        selected_para |= ph
        selected_doc.add(dh)
        docs[split].append(dict(id=docid, content_sha256=dh))
        rows[split].extend(dict(document_id=docid, paragraph_id=p['id'], text=p['form']) for p in paras)
        sizes[split] += n
        if all(sizes[s]>=MIN[s] for s in MIN): break
    assert all(MIN[s] <= sizes[s] <= MIN[s]+8192 for s in MIN)
    result = dict(status='PASS_FRESH_NATIVE_SPLIT', source=str(source), member=member,
                  member_sha256=EXPECTED, member_bytes=source_bytes,
                  archive_bytes=source.stat().st_size, native_document_count=len(obj['document']),
                  prior_inputs_sha256=prior, excluded_old_document_count=len(old_ids),
                  excluded_old_unique_paragraph_count=len(old_paras), skipped=dict(skipped),
                  contract_sha256=hashlib.sha256((HERE/'CONTRACT.md').read_bytes()).hexdigest(),
                  source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  normalization='none', inserted_scalar_separators=0, splits={})
    for s in MIN:
        path = HERE/(s+'.jsonl')
        with path.open('x',encoding='utf8',newline='\n') as f:
            for r in rows[s]: f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
        assert [json.loads(l) for l in path.read_text(encoding='utf8').splitlines()] == rows[s]
        result['splits'][s] = dict(documents=docs[s], paragraphs=len(rows[s]), raw_scalars=sizes[s],
            prediction_events=sizes[s]+len(rows[s]), bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            literal_markup_characters=sum(c in '<>' for r in rows[s] for c in r['text']))
    (HERE/'MANIFEST.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({s:{k:v for k,v in d.items() if k!='documents'} for s,d in result['splits'].items()}))


if __name__ == '__main__':
    main()
