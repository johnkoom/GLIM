import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def dump(n,v):(HERE/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def main():
    p=ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl'
    sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
    assert sha(p)=='76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5'
    dump('START.json',{'protected':{str(x):sha(x) for x in [p,ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md']},'contract_sha256':sha(HERE/'CONTRACT.md')})
    records=[json.loads(x) for x in p.read_text(encoding='utf8').splitlines()]
    docs=sorted({r['document_id'] for r in records},key=lambda s:hashlib.sha256(('sharing-exception-97901|'+s).encode()).hexdigest())
    assert len(docs)==51 and sum(len(r['text']) for r in records)==66248
    fitids=docs[:38];testids=docs[38:]
    fit=[{**r,'fold':fitids.index(r['document_id'])%2} for r in records if r['document_id'] in fitids]
    test=[r for r in records if r['document_id'] in testids]
    assert not {r['text'] for r in fit}&{r['text'] for r in test}
    assert not {r['text'] for r in fit if r['fold']==0}&{r['text'] for r in fit if r['fold']==1}
    for name,rows in [('FIT.jsonl',fit),('DEVTEST.jsonl',test)]:
        (HERE/name).write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows),encoding='utf8')
    out={'status':'READY_DEVELOPMENT_DOCUMENT_SPLIT','fit_documents':38,'test_documents':13,
      'fit_characters':sum(len(r['text']) for r in fit),'test_characters':sum(len(r['text']) for r in test),
      'fit_paragraphs':len(fit),'test_paragraphs':len(test),'fit_document_ids':fitids,'test_document_ids':testids,
      'exact_paragraph_overlap':0,'fresh_external_test':False}
    dump('PREPARATION.json',out);print(json.dumps({k:v for k,v in out.items() if not k.endswith('_ids')}))
if __name__=='__main__':main()
