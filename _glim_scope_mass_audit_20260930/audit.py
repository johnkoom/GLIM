"""Independent source-offset and bit-mass check of B-6 branch decisions."""
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
B6=ROOT/'_glim_forward_frozen_router_b6_20260929'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def close(a,b):assert math.isclose(a,b,rel_tol=0,abs_tol=1e-10),(a,b)


def main():
    lock=read(HERE/'INPUT_LOCK.json')
    for rel,expected in lock['files'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected,rel
    result=read(HERE/'RESULT.json')
    raw=[json.loads(x) for x in (B6/'FORWARD.jsonl').read_text(encoding='utf-8').splitlines()]
    source={(x['document_id'],x['paragraph_id']):x['text'] for x in raw}
    occ=read(B6/'FORWARD_OCCURRENCES.json')
    events=read(B6/'FORWARD_EVENTS.json')
    assert len(source)==len(raw)==result['input']['paragraphs']
    for x in occ:assert source[(x['document_id'],x['paragraph_id'])][x['start']:x['end']]==x['word']
    positions=set()
    for r in events:
        text=source[(r['document_id'],r['paragraph_id'])]
        assert text[r['start']:r['end']]==r['word']
        assert r['word'].startswith(r['root'])
        positions.add((r['document_id'],r['paragraph_id'],r['start']+len(r['root'])))
    duplicates=len(events)-len(positions)
    assert duplicates==result['input']['duplicate_decision_locations']
    raw_chars=sum(map(lambda x:len(x['text']),raw))
    raw_hangul=sum(sum(0xAC00<=ord(c)<=0xD7A3 for c in x['text']) for x in raw)
    eligible=sum(len(x['word']) for x in occ)
    for key,n in [('raw_chars',raw_chars),('raw_hangul_syllables',raw_hangul),
                  ('eligible_hangul_syllables',eligible),('eligible_words',len(occ))]:
        assert result['input'][key]==n
    for tier,rows in [('all',events),('strict',[x for x in events if x['strict']])]:
        assert result['scores'][tier]['events']==len(rows)
        rel=[x for x in rows if x['label'].startswith('R:')]
        assert len(rel)==result['scores'][tier]['relations']
        baseline=math.fsum(x['bits']['NO_CONTEXT'] for x in rows)
        position=math.fsum(x['bits']['POSITION_GLIM'] for x in rows)
        rel_gain=math.fsum(x['bits']['NO_CONTEXT']-x['bits']['POSITION_GLIM'] for x in rel)
        for key,value in [('no_context_bits',baseline),('position_bits',position),
                          ('position_gain_bits',baseline-position),('relation_gain_bits',rel_gain),
                          ('gain_bits_per_raw_character',(baseline-position)/raw_chars),
                          ('oracle_zero_category_bits_per_raw_character',position/raw_chars)]:
            close(result['scores'][tier][key],value)
    out={'status':'PASS','locked_files':len(lock['files']),
         'source_paragraphs_verified':len(raw),'decision_locations_verified':len(events),
         'duplicate_locations':duplicates,'all_bits_recomputed':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(out))


if __name__=='__main__':main()
