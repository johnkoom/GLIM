import hashlib
import json
import math
import sys
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
ID=((-1,-1),)*3
U=1112065
def load(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def norm(t):return tuple(tuple(x) for x in t)
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for p,h in load('START.json')['protected'].items():assert sha(Path(p))==h
    ex=load('EXECUTION_START.json')
    for p,h in ex['code_hashes'].items():assert sha(HERE/p)==h
    for p,h in ex['input_hashes'].items():assert sha(HERE/p)==h
    ps=json.loads((ROOT/'_glim_context_pair_coverage_20260913/SELECTED_PAIRS.json').read_text(encoding='utf8'))
    endpoints=[set(h for p in ps if p['fold']==i for h in p['contexts']) for i in [0,1]]
    bad=endpoints[0].intersection(endpoints[1])
    remaining=[p for p in ps if all(h not in bad for h in p['contexts'])]
    grouped=defaultdict(lambda:[[],[]])
    for p in remaining:grouped[tuple(p['signature'])][p['fold']].append(p)
    permitted={s for s,v in grouped.items() if len(v[0])>=2 and len(v[1])>=2}
    fitpairs=[p for p in remaining if p['fold']==0 and tuple(p['signature']) in permitted]
    testpairs=[p for p in remaining if p['fold']==1 and tuple(p['signature']) in permitted]
    assert fitpairs==load('FIT.json')['pairs'] and testpairs==load('EVAL_DONORS.json')['pairs']
    fitctx={h for p in fitpairs for h in p['contexts']}
    testctx={h for p in testpairs for h in p['contexts']}
    assert not fitctx&testctx
    counts=defaultdict(Counter)
    for line in (ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl').read_text(encoding='utf8').splitlines():
        text=json.loads(line)['text']
        values=list(map(ord,text))+[0x110000]
        for i in range(2,len(values)):
            h=chr(values[i-2])+chr(values[i-1])
            if h in fitctx|testctx:counts[h][values[i]]+=1
    for file in ['FIT.json','EVAL_DONORS.json','EVAL_TARGETS.json']:
        for h,row in load(file)['rows'].items():assert counts[h]=={int(k):v for k,v in row.items()}
    global_counts=Counter()
    for h in fitctx:global_counts.update(counts[h])
    total=sum(global_counts.values())
    model=load('MODEL_LOCK.json')
    assert global_counts=={int(k):v for k,v in model['global_counts'].items()}
    values=[]; inverse=[]
    for role,card in enumerate([19,21,28]):
        table=[]
        for i in range(card):
            raw=encode_syllable(chr(0xAC00+[588*i,28*i,i][role]))
            table.append(int([raw[:21],raw[21:35],raw[35:]][role],2))
        values.append(table);inverse.append({v:i for i,v in enumerate(table)})
    def components(y):
        n=y-0xAC00
        return [n//588,n//28%21,n%28]
    converted={}
    def apply(t,y):
        if not 0xAC00<=y<=0xD7A3:return y
        if t not in converted:
            converted[t]=[(inverse[j][a],inverse[j][b]) if a!=-1 else (-1,-1) for j,(a,b) in enumerate(t)]
        f=components(y)
        for j,(a,b) in enumerate(converted[t]):
            if f[j]==a:f[j]=b
            elif f[j]==b:f[j]=a
        return 0xAC00+588*f[0]+28*f[1]+f[2]
    def probability(h,y,t):
        z=apply(t,y)
        return (counts[h][z]+32*(global_counts[z]+8/U)/(total+8))/(sum(counts[h].values())+32)
    def candidates(pairs):
        evidence=Counter()
        for p in pairs:
            h,k=p['contexts']
            left=sorted([(n,c) for c,n in counts[h].items() if 0xAC00<=c<=0xD7A3],key=lambda x:(-x[0],x[1]))[:4]
            right=sorted([(n,c) for c,n in counts[k].items() if 0xAC00<=c<=0xD7A3],key=lambda x:(-x[0],x[1]))[:4]
            for na,a in left:
                for nb,b in right:
                    aa,bb=components(a),components(b)
                    t=tuple(tuple(sorted((values[j][aa[j]],values[j][bb[j]]))) if aa[j]!=bb[j] else (-1,-1) for j in range(3))
                    if t!=ID:evidence[t]+=min(na,nb)
        return [ID]+sorted(sorted(evidence,key=lambda t:(-evidence[t],t))[:64])
    maxloss=0.0;trials=0
    for m in model['models']+[model['global']]:
        subset=fitpairs if 'signature' not in m else [p for p in fitpairs if p['signature']==m['signature']]
        expected=candidates(subset)
        assert expected==[norm(v['rule']) for v in m['candidates']]
        best=math.inf;choice=ID
        for t,rec in zip(expected,m['candidates']):
            loss=math.fsum(-n*math.log2(probability(p['contexts'][0],y,t))
                          for p in subset for y,n in list(counts[p['contexts'][1]].items()))
            maxloss=max(maxloss,abs(loss-rec['bits']));trials+=1
            if loss<best-1e-9:best,choice=loss,t
        assert choice==norm(m['selected'])
    assert maxloss<1e-7
    models=model['models'];lookup={tuple(m['signature']):m for m in models}
    order=sorted(range(len(models)),key=lambda i:hashlib.sha256(('97801|'+','.join(map(str,models[i]['signature']))).encode()).hexdigest())
    for j,i in enumerate(order):assert models[i]['shuffled']==models[order[(j+1)%len(order)]]['selected']
    unique_rules={norm(m['selected']) for m in models}|{norm(model['global']['selected'])}
    permchecks=0
    for t in unique_rules:
        outputs=[apply(t,y) for y in range(0xAC00,0xD7A4)]
        assert len(set(outputs))==11172 and min(outputs)==0xAC00 and max(outputs)==0xD7A3
        assert all(apply(t,z)==y for y,z in zip(range(0xAC00,0xD7A4),outputs))
        permchecks+=11172
    event_records=load('PROBABILITIES.json')
    observed={(e['donor'],e['target'],e['y']):e for e in event_records}
    assert len(observed)==len(event_records)
    bit_totals=defaultdict(float);maxprob=0.0;ne=0;checked=0
    for p in testpairs:
        h,k=p['contexts'];m=lookup[tuple(p['signature'])]
        rules={'IDENTITY':ID,'LEARNED':norm(m['selected']),'GLOBAL':norm(model['global']['selected']),'SHUFFLED_RULE':norm(m['shuffled'])}
        for y,n in list(counts[k].items()):
            if not n:continue
            e=observed[h,k,y];assert n==e['count'];ne+=n
            for name,t in rules.items():
                q=probability(h,y,t)
                maxprob=max(maxprob,abs(q-e['probabilities'][name]));checked+=1
                bit_totals[name]-=n*math.log2(q)
    result=load('RESULT.json')
    assert ne==result['relation_events']
    for name,bits in bit_totals.items():assert abs(bits/ne-result['mean_bits'][name])<1e-10
    assert maxprob<1e-12
    gains={n:bit_totals[n]/ne-bit_totals['LEARNED']/ne for n in ['IDENTITY','GLOBAL','SHUFFLED_RULE']}
    passed=gains['IDENTITY']>=.01 and gains['GLOBAL']>=.01 and gains['SHUFFLED_RULE']>0
    assert result['status']==('LIMITED_SIGNAL_COMPONENT' if passed else 'NO_GAIN_IN_SCOPE')
    for p,h in load('START.json')['protected'].items():assert sha(Path(p))==h
    out={'status':'PASS_INDEPENDENT_COUNTS_SELECTION_PROBABILITIES','fit_eval_overlap':0,
      'candidate_scores_checked':trials,'max_fit_bits_error':maxloss,'probabilities_checked':checked,
      'max_probability_error':maxprob,'selected_rules_legal_checks':permchecks,
      'selected_unique_rules':len(unique_rules),'protected_hashes_unchanged':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print(json.dumps(out))
if __name__=='__main__':main()
