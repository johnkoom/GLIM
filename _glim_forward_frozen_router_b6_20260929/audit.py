"""Independent source selection, event, and frozen-probability audit for B-6."""
import collections
import hashlib
import json
import math
import re
import struct
import sys
import unicodedata
import zipfile
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
B1 = ROOT / '_glim_relation_family_b_20260929'
B2 = ROOT / '_glim_causal_relation_router_b2_20260929'
B4 = ROOT / '_glim_position_relation_router_b4_20260929'
sys.path.insert(0, str(B2))
from common import distribution, extract_events, shuffle_map  # noqa: E402
sys.path.insert(0, str(B4))
from eval import new_distribution  # noqa: E402


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def source_hash(ps):
    h = hashlib.sha256()
    for p in ps:
        b = p['form'].encode('utf-8')
        h.update(struct.pack('<Q', len(b)))
        h.update(b)
    return h.hexdigest()


def original_selection_check(selection, raw):
    src = selection['source']
    archive = Path(src['archive'])
    assert archive.stat().st_size == src['archive_size']
    fit = [json.loads(x) for x in (ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl').read_text(encoding='utf-8').splitlines()]
    previous = [json.loads(x) for x in (ROOT/'_glim_context_routes_20260919/TEST.jsonl').read_text(encoding='utf-8').splitlines()]
    old_ids = {r['document_id'] for r in fit+previous}
    old_text = {hashlib.sha256(r['text'].encode('utf-8')).hexdigest() for r in fit+previous if r['text'].strip()}
    selected = []
    selected_text = set()
    total = 0
    with zipfile.ZipFile(archive) as z:
        info = z.getinfo(src['member'])
        assert info.file_size == src['member_uncompressed_bytes'] and info.CRC == src['member_crc32']
        with z.open(src['member']) as f:
            for d in ijson.items(f, 'document.item'):
                ps = d['paragraph']
                n = sum(len(p['form']) for p in ps)
                if d['id'] in old_ids or not 1000 <= n <= 1800:
                    continue
                hashes = [hashlib.sha256(p['form'].encode('utf-8')).hexdigest() for p in ps if p['form'].strip()]
                if not hashes or len(hashes) != len(set(hashes)) or set(hashes)&(old_text|selected_text):
                    continue
                ch = source_hash(ps)
                check = hashlib.sha256(('glim-b6-20260929:'+d['id']+':'+ch).encode('utf-8')).digest()
                if int.from_bytes(check[:8],'little')%5:
                    continue
                selected.append({'id':d['id'],'characters':n,'content_sha256':ch,'paragraphs':len(ps)})
                total += n
                selected_text.update(hashes)
                if len(selected) == 17:
                    break
    assert selected == selection['documents'] and total == selection['characters']
    assert len({r['document_id'] for r in raw}) == 17
    grouped = collections.defaultdict(list)
    for r in raw:
        grouped[r['document_id']].append({'id':r['paragraph_id'],'form':r['text']})
    for d in selected:
        assert source_hash(grouped[d['id']]) == d['content_sha256']
    return len(selected)


def independent_occurrences(raw):
    out = []
    for row in raw:
        for m in re.finditer(r'\S+', row['text']):
            piece = m.group()
            blocks = list(re.finditer(r'[가-힣]+', piece))
            if len(blocks) != 1:
                continue
            block = blocks[0]
            flank = piece[:block.start()] + piece[block.end():]
            if not all(unicodedata.category(c)[0] in ('P','S') for c in flank):
                continue
            if not 2 <= len(block.group()) <= 16:
                continue
            out.append({'document_id':row['document_id'],'paragraph_id':row['paragraph_id'],
                        'start':m.start()+block.start(),'end':m.start()+block.end(),
                        'word':block.group(),'raw_chunk':piece})
    return out


def main():
    lock = load(HERE/'MODEL_LOCK.json')
    for rel, expected in lock['files'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() == expected, rel
    selection = load(HERE/'SELECTION.json')
    raw = [json.loads(x) for x in (HERE/'FORWARD.jsonl').read_text(encoding='utf-8').splitlines()]
    assert original_selection_check(selection, raw) == 17
    expected_occ = independent_occurrences(raw)
    saved_occ = load(HERE/'FORWARD_OCCURRENCES.json')
    assert expected_occ == saved_occ
    model = load(B2/'ROUTER_MODEL.json')
    b1 = load(B1/'FIT_MODEL.json')
    posmodel = load(B4/'FIT_POSITION_MODEL.json')
    events, _ = extract_events(HERE/'FORWARD.jsonl', HERE/'FORWARD_OCCURRENCES.json', b1, 10000)
    rows = load(HERE/'FORWARD_EVENTS.json')
    result = load(HERE/'RESULT.json')
    assert len(events) == len(rows) == result['all_events']
    fit_texts = [json.loads(x)['text'] for x in (ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl').read_text(encoding='utf-8').splitlines()]
    perm = shuffle_map()
    strict_rows = []
    max_error = 0.0
    for e, r in zip(events, rows):
        assert (e['document_id'],e['paragraph_id'],e['start'],e['end'],e['root'],e['label']) == (
            r['document_id'],r['paragraph_id'],r['start'],r['end'],r['root'],r['label'])
        strict = not any(e['root'] in text for text in fit_texts)
        assert strict == r['strict']
        if not strict:
            continue
        strict_rows.append(r)
        p0 = distribution(model,b1,e,'NO_CONTEXT',perm)[e['label']]
        p1 = new_distribution(model,b1,posmodel,e,r['position'],'POSITION_GLIM',perm)[e['label']]
        for name, p in [('NO_CONTEXT',p0),('POSITION_GLIM',p1)]:
            error = abs(-math.log2(p)-r['bits'][name])
            max_error = max(max_error,error)
            assert error < 1e-12
    assert len(strict_rows) == result['strict_events']
    assert sum(r['target']=='REL' for r in strict_rows) == result['strict_relation_events']
    for name in ('NO_CONTEXT','POSITION_GLIM','POSITION_JAMO','POSITION_UNICODE'):
        avg = sum(r['bits'][name] for r in strict_rows)/len(strict_rows)
        assert abs(avg-result['overall_bits'][name]) < 1e-12
    assert all(r['bits']['POSITION_GLIM']==r['bits']['POSITION_JAMO']==r['bits']['POSITION_UNICODE'] for r in strict_rows)
    out = {'status':'PASS','locked_files':len(lock['files']),
           'source_documents_reselected':17,'occurrences_rebuilt':len(expected_occ),
           'events_rebuilt':len(events),'strict_events_verified':len(strict_rows),
           'max_score_error_bits':max_error}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
