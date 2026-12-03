"""Five document-fold causal near-context information screen (FIT only)."""
import collections
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
B3 = ROOT / '_glim_relation_history_screen_b3_20260929'
FIT = ROOT / '_glim_relation_replication_20260912' / 'TRAIN.jsonl'
INPUTS = [ROOT/'GLIM_DEFAULT_GOAL.md', ROOT/'glim_encoder.py', FIT,
          B3/'FIT_CONTEXT_EVENTS.json', HERE/'CONTRACT.md', HERE/'run.py',
          HERE/'audit.py', HERE/'watch.py']


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                               separators=(',', ':')), encoding='utf-8')


def fold_of(doc):
    return hashlib.sha256(('B7-fold:'+doc).encode('utf-8')).digest()[0] % 5


def base_features(e):
    root = e['root']
    f = {'B|bias':1, 'B|len='+str(min(len(root),5)):1,
         'B|last1='+root[-1]:1, 'B|last2='+root[-2:]:1,
         'B|jong='+str(int((ord(root[-1])-0xAC00)%28!=0)):1,
         'B|seen='+('1' if e['prior_count']==1 else '2+'):1,
         'B|pos='+e['history']['position']:1}
    return f


def past_features(e, paragraph):
    assert paragraph[e['start']:e['end']] == e['word']
    left = paragraph[max(0,e['start']-64):e['start']]
    words = re.findall(r'[가-힣]+', left)
    w1 = words[-1] if words else ''
    w2 = words[-2] if len(words)>1 else ''
    punct = max(left.rfind(c) for c in '.?!')
    dist = len(left)-punct-1 if punct>=0 else 64
    bucket = '0' if dist==0 else '1-8' if dist<=8 else '9-32' if dist<=32 else '33+'
    jong = str(int((ord(e['root'][-1])-0xAC00)%28!=0))
    out = {'P|distance='+bucket:1}
    for i,w in ((1,w1),(2,w2)):
        if w:
            out['P|prev'+str(i)+'_end1='+w[-1]] = 1
            out['P|prev'+str(i)+'_end2='+w[-2:]] = 1
        else:
            out['P|prev'+str(i)+'=NONE'] = 1
    if w1 and w2:
        out['P|pair='+w2[-1]+'|'+w1[-1]] = 1
    if w1:
        out['P|prev1_jong='+w1[-1]+'|'+jong] = 1
    return out


def logloss(rows, arm):
    return sum(-math.log2(r['p'][arm] if r['y'] else 1-r['p'][arm]) for r in rows)/len(rows)


def auc(rows, arm):
    ys = [r['y'] for r in rows]
    return float(roc_auc_score(ys,[r['p'][arm] for r in rows])) if 0 in ys and 1 in ys else None


def main():
    assert not (HERE/'RESULT.json').exists()
    lock = {'files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}}
    save(HERE/'INPUT_LOCK.json',lock)
    events = load(B3/'FIT_CONTEXT_EVENTS.json')
    raw = [json.loads(line) for line in FIT.read_text(encoding='utf-8').splitlines()]
    assert len(events)==3060 and len({x['document_id'] for x in raw})==51
    assert sum(len(x['text']) for x in raw)==66248
    paragraph = {(r['document_id'],r['paragraph_id']):r['text'] for r in raw}
    assert len(paragraph)==len(raw)
    data=[]
    for e in events:
        text=paragraph[(e['document_id'],e['paragraph_id'])]
        assert e['label'] in ('STOP','OTHER') or e['label'].startswith('R:')
        data.append({'event':e,'base':base_features(e),'past':past_features(e,text),
                     'fold':fold_of(e['document_id']),'y':int(e['label'].startswith('R:'))})
    saved=[]; models=[]; shuffle_self_groups=0
    for fold in range(5):
        train=[x for x in data if x['fold']!=fold]
        test=[x for x in data if x['fold']==fold]
        assert train and test and sum(x['y'] for x in train)>0
        train_text=[r['text'] for r in raw if fold_of(r['document_id'])!=fold]
        mapping={}
        by_doc=collections.defaultdict(dict)
        for x in test:
            e=x['event']; key=(e['paragraph_id'],e['start'],e['end'])
            by_doc[e['document_id']][key]=x['past']
        for doc, groups in by_doc.items():
            keys=sorted(groups)
            if len(keys)==1:
                mapping[(doc,keys[0])]=keys[0]
                shuffle_self_groups+=1
            else:
                offset=1+int.from_bytes(hashlib.sha256(('B7-shuffle:'+doc).encode()).digest()[:4],'little')%(len(keys)-1)
                for i,k in enumerate(keys):
                    mapping[(doc,k)]=keys[(i+offset)%len(keys)]
        fitted={}
        for name in ('BASE','PAST'):
            def features(x):
                return x['base'] if name=='BASE' else {**x['base'],**x['past']}
            vec=DictVectorizer(sparse=True)
            X=vec.fit_transform(features(x) for x in train)
            y=np.array([x['y'] for x in train],dtype=np.int8)
            clf=LogisticRegression(C=1.0,solver='liblinear',max_iter=200,class_weight=None)
            clf.fit(X,y)
            x_test=vec.transform(features(x) for x in test)
            fitted[name]=(vec,clf)
            for x,p in zip(test,clf.predict_proba(x_test)[:,int(np.where(clf.classes_==1)[0][0])]):
                x.setdefault('pred',{})[name]=float(p)
            assert clf.n_iter_[0] < 200
            models.append({'fold':fold,'name':name,'n_train':len(train),
                           'feature_count':len(vec.feature_names_),
                           'intercept':float(clf.intercept_[0]),
                           'weights':{k:float(v) for k,v in zip(vec.feature_names_,clf.coef_[0])}})
        vec,clf=fitted['PAST']
        shuffled=[]
        for x in test:
            e=x['event']; key=(e['paragraph_id'],e['start'],e['end'])
            source=mapping[(e['document_id'],key)]
            past=by_doc[e['document_id']][source]
            shuffled.append({**x['base'],**past})
        p_shuff=clf.predict_proba(vec.transform(shuffled))[:,int(np.where(clf.classes_==1)[0][0])]
        for x,p in zip(test,p_shuff):
            e=x['event']; strict=not any(e['root'] in text for text in train_text)
            saved.append({'document_id':e['document_id'],'paragraph_id':e['paragraph_id'],
                          'start':e['start'],'end':e['end'],'root':e['root'],
                          'label':e['label'],'fold':fold,'strict':strict,'y':x['y'],
                          'p':{'BASE':x['pred']['BASE'],'PAST':x['pred']['PAST'],
                               'PAST_SHUFFLED':float(p)}})
    assert len(saved)==len(events)==3060
    strict=[r for r in saved if r['strict']]
    docs=sorted({r['document_id'] for r in strict})
    rel=sum(r['y'] for r in strict)
    sample=len(strict)>=500 and rel>=70 and len(docs)>=30
    by_doc={d:[r for r in strict if r['document_id']==d] for d in docs}
    wins=sum(logloss(z,'PAST')<logloss(z,'BASE') for z in by_doc.values())
    loss={n:logloss(strict,n) if strict else None for n in ('BASE','PAST','PAST_SHUFFLED')}
    area={n:auc(strict,n) if strict else None for n in ('BASE','PAST','PAST_SHUFFLED')}
    gate=bool(sample and loss['BASE']-loss['PAST']>=.015 and area['PAST']-area['BASE']>=.03 and
              wins>len(docs)/2 and loss['PAST_SHUFFLED']-loss['PAST']>=.01)
    status=('INCONCLUSIVE_SAMPLE' if not sample else
            'LIMITED_SIGNAL' if gate else 'NO_GAIN_IN_SCOPE')
    result={'status':status,'execution_status':'COMPLETED_PENDING_AUDIT',
            'scope':'FIT-only 5-document-fold binary REL information screen',
            'events':len(saved),'strict_events':len(strict),'strict_rel':rel,
            'strict_docs':len(docs),'sample_gate':sample,'strict_logloss_bits':loss,
            'strict_auc':area,'past_doc_wins_vs_base':wins,
            'shuffle_self_groups':shuffle_self_groups,'past_information_signal':gate,
            'all_logloss_bits':{n:logloss(saved,n) for n in ('BASE','PAST','PAST_SHUFFLED')},
            'folds':{str(f):{'documents':len({e['document_id'] for e in events if fold_of(e['document_id'])==f}),
                             'events':sum(r['fold']==f for r in saved),
                             'strict_events':sum(r['fold']==f and r['strict'] for r in saved)} for f in range(5)},
            'model_feature_counts':{str(m['fold'])+'_'+m['name']:m['feature_count'] for m in models}}
    save(HERE/'PREDICTIONS.json',saved)
    save(HERE/'MODELS.json',models)
    save(HERE/'RESULT.json',result)
    print(json.dumps({k:result[k] for k in ('status','strict_events','strict_rel','strict_docs',
          'strict_logloss_bits','strict_auc','past_doc_wins_vs_base','past_information_signal')},ensure_ascii=False))


if __name__=='__main__':
    main()
