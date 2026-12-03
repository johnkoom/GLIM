"""Independently rebuild causal features and inference of B-7 saved fold models."""
import collections
import hashlib
import json
import math
import re
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
B3=ROOT/'_glim_relation_history_screen_b3_20260929'
FIT=ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fold(doc):
    return hashlib.sha256(('B7-fold:'+doc).encode('utf-8')).digest()[0]%5


def features(e,text):
    root=e['root']; assert text[e['start']:e['end']]==e['word']
    b={'B|bias':1,'B|len='+str(min(len(root),5)):1,
       'B|last1='+root[-1]:1,'B|last2='+root[-2:]:1,
       'B|jong='+str(int((ord(root[-1])-44032)%28!=0)):1,
       'B|seen='+('1' if e['prior_count']==1 else '2+'):1,
       'B|pos='+e['history']['position']:1}
    prefix=text[max(0,e['start']-64):e['start']]
    words=re.findall('[가-힣]+',prefix)
    one=words[-1] if words else ''
    two=words[-2] if len(words)>1 else ''
    punctuation=max(prefix.rfind(c) for c in '.?!')
    gap=len(prefix)-punctuation-1 if punctuation>=0 else 64
    p={'P|distance='+('0' if gap==0 else '1-8' if gap<=8 else '9-32' if gap<=32 else '33+'):1}
    for i,w in ((1,one),(2,two)):
        if w:
            p['P|prev'+str(i)+'_end1='+w[-1]]=1
            p['P|prev'+str(i)+'_end2='+w[-2:]]=1
        else:p['P|prev'+str(i)+'=NONE']=1
    if one and two:p['P|pair='+two[-1]+'|'+one[-1]]=1
    if one:p['P|prev1_jong='+one[-1]+'|'+str(int((ord(root[-1])-44032)%28!=0))]=1
    return b,p


def predict(model,feature):
    z=model['intercept']+sum(model['weights'].get(k,0.0)*v for k,v in feature.items())
    if z>=0:return 1/(1+math.exp(-z))
    q=math.exp(z)
    return q/(1+q)


def loss(rows,arm):
    return sum(-math.log2(r['p'][arm] if r['y'] else 1-r['p'][arm]) for r in rows)/len(rows)


def auc(rows,arm):
    plus=[r['p'][arm] for r in rows if r['y']]
    minus=[r['p'][arm] for r in rows if not r['y']]
    assert plus and minus
    return sum((a>b)+.5*(a==b) for a in plus for b in minus)/(len(plus)*len(minus))


def main():
    lock=load(HERE/'INPUT_LOCK.json')
    for rel,expected in lock['files'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected,rel
    events=load(B3/'FIT_CONTEXT_EVENTS.json')
    raw=[json.loads(s) for s in FIT.read_text(encoding='utf-8').splitlines()]
    paras={(r['document_id'],r['paragraph_id']):r['text'] for r in raw}
    saved=load(HERE/'PREDICTIONS.json')
    result=load(HERE/'RESULT.json')
    model={(m['fold'],m['name']):m for m in load(HERE/'MODELS.json')}
    assert len(events)==len(saved)==3060 and len(model)==10
    indexed={(e['document_id'],e['paragraph_id'],e['start'],e['end'],e['root'],e['label']):e for e in events}
    assert len(indexed)==len(events)
    by_doc=collections.defaultdict(dict)
    feat={}
    for key,e in indexed.items():
        b,p=features(e,paras[(e['document_id'],e['paragraph_id'])])
        feat[key]=(b,p)
        by_doc[e['document_id']][(e['paragraph_id'],e['start'],e['end'])]=p
    for part in range(5):
        training=[key for key,e in indexed.items() if fold(e['document_id'])!=part]
        for name in ('BASE','PAST'):
            m=model[(part,name)]
            assert (m['n_train'],m['gradient_steps'],m['learning_rate'],m['lambda']) == (
                len(training),80,.25,.01)
            expected_features=set()
            for key in training:
                base,past=feat[key]
                expected_features.update(base if name=='BASE' else {**base,**past})
            assert set(m['weights'])==expected_features
            assert m['feature_count']==len(expected_features)
    shuffle={};selfgroups=0
    for doc,groups in by_doc.items():
        keys=sorted(groups)
        if len(keys)==1:
            shuffle[(doc,keys[0])]=keys[0];selfgroups+=1
        else:
            offset=1+int.from_bytes(hashlib.sha256(('B7-shuffle:'+doc).encode()).digest()[:4],'little')%(len(keys)-1)
            for i,key in enumerate(keys):shuffle[(doc,key)]=keys[(i+offset)%len(keys)]
    assert selfgroups==result['shuffle_self_groups']
    max_probability_error=0.0
    for r in saved:
        key=(r['document_id'],r['paragraph_id'],r['start'],r['end'],r['root'],r['label'])
        e=indexed[key]
        assert r['fold']==fold(e['document_id'])
        assert r['y']==int(e['label'].startswith('R:'))
        train_text=[x['text'] for x in raw if fold(x['document_id'])!=r['fold']]
        assert r['strict']==(not any(e['root'] in text for text in train_text))
        b,p=feat[key]
        group=(r['paragraph_id'],r['start'],r['end'])
        other=by_doc[r['document_id']][shuffle[(r['document_id'],group)]]
        for arm,f,model_name in (('BASE',b,'BASE'),('PAST',{**b,**p},'PAST'),
                                 ('PAST_SHUFFLED',{**b,**other},'PAST')):
            expected=predict(model[(r['fold'],model_name)],f)
            error=abs(expected-r['p'][arm])
            max_probability_error=max(max_probability_error,error)
            assert error<1e-12,(arm,error)
    strict=[r for r in saved if r['strict']]
    docs={r['document_id'] for r in strict}
    assert len(strict)==result['strict_events'] and sum(r['y'] for r in strict)==result['strict_rel']
    assert len(docs)==result['strict_docs']
    for arm in ('BASE','PAST','PAST_SHUFFLED'):
        assert abs(loss(strict,arm)-result['strict_logloss_bits'][arm])<1e-12
        assert abs(auc(strict,arm)-result['strict_auc'][arm])<1e-12
    output={'status':'PASS','locked_files':len(lock['files']),
            'events_verified':len(saved),'strict_verified':len(strict),
            'models_verified':len(model),'max_probability_error':max_probability_error,
            'past_only_context_verified':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(output))


if __name__=='__main__':main()
