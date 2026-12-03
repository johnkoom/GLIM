import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
U=0x110000-0x800+1
IDENTITY=((-1,-1),)*3
def load(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def dump(n,v):(HERE/n).write_text(json.dumps(v,ensure_ascii=False,separators=(',',':')),encoding='utf8')
def parse_rows(blob):return {h:{int(k):v for k,v in row.items()} for h,row in blob.items()}
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert load('PREPARATION.json')['status']=='READY'
    dump('EXECUTION_START.json',{'code_hashes':{p.name:sha(p) for p in HERE.glob('*.py')},
       'input_hashes':{n:sha(HERE/n) for n in ['FIT.json','EVAL_DONORS.json','EVAL_TARGETS.json','CONTRACT.md']}})
    fit=load('FIT.json'); rows=parse_rows(fit['rows']); pairs=fit['pairs']
    codes={c:int(encode_syllable(chr(c)),2) for c in range(0xAC00,0xD7A4)}
    inv={v:c for c,v in codes.items()}
    masks=[(37,21),(23,14),(0,23)]
    def fields(c):return tuple((codes[c]>>s)&((1<<w)-1) for s,w in masks)
    def rule(a,b):return tuple(tuple(sorted((x,y))) if x!=y else (-1,-1) for x,y in zip(fields(a),fields(b)))
    cache={}
    def apply(t,y):
        if y not in codes:return y
        key=(t,y)
        if key not in cache:
            v=codes[y]
            for (u,z),(s,w) in zip(t,masks):
                f=(v>>s)&((1<<w)-1)
                if f==u or f==z:
                    v=(v&~(((1<<w)-1)<<s))|((z if f==u else u)<<s)
            cache[key]=inv[v]
        return cache[key]
    glob=Counter()
    for row in rows.values():glob.update(row)
    total=sum(glob.values())
    def prob(donor,y,t):
        z=apply(t,y)
        prior=(glob[z]+8/U)/(total+8)
        return (donor.get(z,0)+32*prior)/(sum(donor.values())+32)
    def candidates(ps):
        support=Counter()
        for p in ps:
            h,k=p['contexts']
            xs=sorted((c for c in rows[h] if c in codes),key=lambda c:(-rows[h][c],c))[:4]
            ys=sorted((c for c in rows[k] if c in codes),key=lambda c:(-rows[k][c],c))[:4]
            for x in xs:
                for y in ys:
                    t=rule(x,y)
                    if t!=IDENTITY:support[t]+=min(rows[h][x],rows[k][y])
        top=sorted(support,key=lambda t:(-support[t],t))[:64]
        return [IDENTITY]+sorted(top)
    def fit_one(ps):
        trials=[]; best=math.inf; chosen=IDENTITY
        for t in candidates(ps):
            loss=math.fsum(-n*math.log2(prob(rows[p['contexts'][0]],y,t))
                for p in ps for y,n in rows[p['contexts'][1]].items())
            trials.append({'rule':t,'bits':loss})
            if loss<best-1e-9:best,chosen=loss,t
        return {'selected':chosen,'candidates':trials}
    sigs=sorted({tuple(p['signature']) for p in pairs})
    models=[]
    for s in sigs:
        model=fit_one([p for p in pairs if tuple(p['signature'])==s])
        models.append({'signature':s,**model})
    global_model=fit_one(pairs)
    order=sorted(range(len(models)),key=lambda i:hashlib.sha256(('97801|'+','.join(map(str,sigs[i]))).encode()).hexdigest())
    shuffled={}
    for j,i in enumerate(order):shuffled[i]=models[order[(j+1)%len(order)]]['selected']
    for i,m in enumerate(models):m['shuffled']=shuffled[i]
    dump('MODEL_LOCK.json',{'models':models,'global':global_model,'global_counts':glob,
       'global_total':total,'universe':U,'evaluation_targets_parsed':False})
    # First evaluation target parsing after the model has been written and locked.
    eval_data=load('EVAL_DONORS.json'); donors=parse_rows(eval_data['rows'])
    targets=parse_rows(load('EVAL_TARGETS.json')['rows'])
    lookup={tuple(m['signature']):m for m in models}
    events=[]; scores=[]
    for p in eval_data['pairs']:
        h,k=p['contexts']; m=lookup[tuple(p['signature'])]
        ts={'IDENTITY':IDENTITY,'LEARNED':m['selected'],'GLOBAL':global_model['selected'],'SHUFFLED_RULE':m['shuffled']}
        ts={name:tuple(tuple(v) for v in t) for name,t in ts.items()}
        bits={name:0.0 for name in ts}
        for y,n in targets[k].items():
            probs={name:prob(donors[h],y,t) for name,t in ts.items()}
            assert all(0<v<=1 for v in probs.values())
            for name,v in probs.items():bits[name]-=n*math.log2(v)
            events.append({'signature':p['signature'],'donor':h,'target':k,'y':y,'count':n,'probabilities':probs})
        scores.append({'signature':p['signature'],'donor':h,'target':k,'events':sum(targets[k].values()),'bits':bits})
    names=['IDENTITY','LEARNED','GLOBAL','SHUFFLED_RULE']
    ne=sum(p['events'] for p in scores)
    mean={name:math.fsum(p['bits'][name] for p in scores)/ne for name in names}
    gains={name:mean[name]-mean['LEARNED'] for name in names if name!='LEARNED'}
    passes=gains['IDENTITY']>=.01 and gains['GLOBAL']>=.01 and gains['SHUFFLED_RULE']>0
    bysig=[]
    for s in sigs:
        ps=[p for p in scores if tuple(p['signature'])==s]
        bysig.append({'signature':s,'events':sum(p['events'] for p in ps),
                      'saved_bits_vs_identity':sum(p['bits']['IDENTITY']-p['bits']['LEARNED'] for p in ps)})
    result={'status':'LIMITED_SIGNAL_COMPONENT' if passes else 'NO_GAIN_IN_SCOPE',
            'metric':'bits_per_paired_target_event_not_raw_bpc','mean_bits':mean,'gains_learned':gains,
            'relation_events':ne,'eval_pairs':len(scores),'rules':len(models),
            'nonidentity_rules':sum(tuple(tuple(x) for x in m['selected'])!=IDENTITY for m in models),
            'positive_signatures':sum(s['saved_bits_vs_identity']>1e-9 for s in bysig),
            'negative_signatures':sum(s['saved_bits_vs_identity']< -1e-9 for s in bysig),
            'signatures':bysig,'stage2_percent':83}
    dump('PROBABILITIES.json',events); dump('PAIR_SCORES.json',scores); dump('RESULT.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='signatures'}))
if __name__=='__main__':main()
