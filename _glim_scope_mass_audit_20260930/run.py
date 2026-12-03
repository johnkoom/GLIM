"""Read-only B-6 decision-density and aggregate-branch loss accounting."""
import collections
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
B6=ROOT/'_glim_forward_frozen_router_b6_20260929'
INPUTS=[ROOT/'GLIM_DEFAULT_GOAL.md', B6/'FORWARD.jsonl',
        B6/'FORWARD_OCCURRENCES.json',B6/'FORWARD_EVENTS.json',
        B6/'RESULT.json',B6/'SELECTION.json',B6/'INDEPENDENT_AUDIT.json',
        HERE/'CONTRACT.md',HERE/'run.py',HERE/'audit.py',HERE/'watch.py']


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')


def score(rows,denoms):
    prior=math.fsum(r['bits']['NO_CONTEXT'] for r in rows)
    pos=math.fsum(r['bits']['POSITION_GLIM'] for r in rows)
    rel=[r for r in rows if r['target']=='REL']
    gain=prior-pos
    rel_gain=math.fsum(r['bits']['NO_CONTEXT']-r['bits']['POSITION_GLIM'] for r in rel)
    return {'events':len(rows),'relations':len(rel),
            'no_context_bits':prior,'position_bits':pos,
            'position_gain_bits':gain,'relation_gain_bits':rel_gain,
            'gain_bits_per_raw_character':gain/denoms['raw_chars'],
            'gain_bits_per_eligible_hangul_syllable':gain/denoms['eligible_hangul_syllables'],
            'oracle_zero_category_bits_per_raw_character':pos/denoms['raw_chars']}


def main():
    assert not (HERE/'RESULT.json').exists()
    lock={'files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}}
    save(HERE/'INPUT_LOCK.json',lock)
    raw=[json.loads(x) for x in (B6/'FORWARD.jsonl').read_text(encoding='utf-8').splitlines()]
    occ=read(B6/'FORWARD_OCCURRENCES.json')
    events=read(B6/'FORWARD_EVENTS.json')
    b6=read(B6/'RESULT.json');selection=read(B6/'SELECTION.json')
    assert read(B6/'INDEPENDENT_AUDIT.json')['status']=='PASS'
    docs={x['document_id'] for x in raw}
    assert len(docs)==selection['document_count']==17
    raw_chars=sum(len(x['text']) for x in raw)
    assert raw_chars==selection['characters']==24777
    assert len(events)==b6['all_events']==1253
    assert sum(r['strict'] for r in events)==b6['strict_events']==659
    assert all(r['target'] in ('STOP','REL','OTHER') for r in events)
    raw_hangul=sum('가'<=c<='힣' for x in raw for c in x['text'])
    eligible=sum(len(x['word']) for x in occ)
    denoms={'raw_chars':raw_chars,'raw_hangul_syllables':raw_hangul,
            'eligible_hangul_syllables':eligible}
    assert 0<eligible<=raw_hangul<=raw_chars
    locations=[(r['document_id'],r['paragraph_id'],r['start']+len(r['root'])) for r in events]
    duplicates=len(locations)-len(set(locations))
    strict=[r for r in events if r['strict']]
    categories={name:dict(collections.Counter(r['target'] for r in rows)) for name,rows in
                [('all',events),('strict',strict)]}
    output={'status':'DESCRIPTIVE_SCOPE_AUDIT','execution_status':'COMPLETED_PENDING_AUDIT',
            'input':{'documents':len(docs),'paragraphs':len(raw),'eligible_words':len(occ),
                     **denoms,'selected_decisions':len(events),'strict_decisions':len(strict),
                     'duplicate_decision_locations':duplicates},
            'categories':categories,
            'decisions_per_100_raw_chars':{'all':100*len(events)/raw_chars,
                                           'strict':100*len(strict)/raw_chars,
                                           'all_REL':100*categories['all'].get('REL',0)/raw_chars,
                                           'strict_REL':100*categories['strict'].get('REL',0)/raw_chars},
            'scores':{'all':score(events,denoms),'strict':score(strict,denoms)},
            'warning':'10-way aggregate category loss is not full LM BPC; oracle zero is an unattainable component-only reference'}
    save(HERE/'RESULT.json',output)
    print(json.dumps({'status':output['status'],'input':output['input'],
                      'decisions_per_100_raw_chars':output['decisions_per_100_raw_chars'],
                      'scores':output['scores']},ensure_ascii=False))


if __name__=='__main__':main()
