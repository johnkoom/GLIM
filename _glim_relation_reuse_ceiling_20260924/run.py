import hashlib
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT/'_glim_context_pair_learning_20260913'
U=1112065
I=((-1,-1),)*3


def read(p):return json.loads(p.read_text('utf8'))
def dump(n,o):
    with (HERE/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2)
def tup(r):return tuple(tuple(v) for v in r)
def rows(o):return {h:{int(k):v for k,v in c.items()} for h,c in o['rows'].items()}


def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for p,h in read(HERE/'LOCK.json')['sha256'].items():assert sha(Path(p))==h,p
    completion=read(OLD/'COMPLETION.json')
    for n,h in completion['artifacts'].items():assert sha(OLD/n)==h,n
    assert sha(Path(completion['report']))==completion['report_sha256']
    spec=importlib.util.spec_from_file_location('enc',ROOT/'glim_encoder.py')
    enc=importlib.util.module_from_spec(spec);spec.loader.exec_module(enc)
    codes={y:int(enc.encode_syllable(chr(y)),2) for y in range(0xac00,0xd7a4)}
    inv={v:k for k,v in codes.items()}
    model=read(OLD/'MODEL_LOCK.json'); glob={int(k):v for k,v in model['global_counts'].items()}
    gt=model['global_total'];assert sum(glob.values())==gt
    er=read(OLD/'EVAL_DONORS.json'); donors=rows(er); targets=rows(read(OLD/'EVAL_TARGETS.json'))
    models={tuple(m['signature']):m for m in model['models']}
    masks=((37,21),(23,14),(0,23))
    def apply(rule,y):
        if y not in codes:return y
        v=codes[y]
        for (a,b),(s,w) in zip(rule,masks):
            value=(v>>s)&((1<<w)-1)
            if value==a or value==b:v=(v&~(((1<<w)-1)<<s))|((b if value==a else a)<<s)
        return inv[v]
    def probability(d,y):return (d.get(y,0)+32*(glob.get(y,0)+8/U)/(gt+8))/(sum(d.values())+32)
    ref=read(OLD/'PROBABILITIES.json')
    ref_index={(e['donor'],e['target'],e['y']):e for e in ref}
    matrix=[]; maxerr=0.; ranked={}
    for pair in er['pairs']:
        h,k=pair['contexts'];s=tuple(pair['signature']);m=models[s];d=donors[h];target=targets[k]
        rules=[tup(c['rule']) for c in m['candidates']]
        assert I in rules
        def loss(rule):return math.fsum(-n*math.log2(probability(d,apply(rule,y))) for y,n in target.items())
        losses=[loss(r) for r in rules]
        selected=tup(m['selected']);pi=rules.index(selected)
        if h not in ranked:
            ps=sorted((probability(d,y) for y in codes),reverse=True)
            ranked[h]=(ps,math.fsum(ps))
        probs,h_mass=ranked[h]
        fixed=math.fsum(-n*math.log2(probability(d,y)) for y,n in target.items() if y not in codes)
        hcounts=sorted((n for y,n in target.items() if y in codes),reverse=True);nh=sum(hcounts)
        perm=fixed+math.fsum(-n*math.log2(p) for n,p in zip(hcounts,probs))
        flex=fixed+(math.fsum(-n*math.log2(h_mass*n/nh) for n in hcounts) if nh else 0.)
        arms={'IDENTITY':I,'LEARNED':selected,'GLOBAL':tup(model['global']['selected']),
              'SHUFFLED_RULE':tup(m['shuffled'])}
        for y in target:
            e=ref_index[h,k,y]
            for a,t in arms.items():maxerr=max(maxerr,abs(probability(d,apply(t,y))-e['probabilities'][a]))
        matrix.append(dict(signature=list(s),donor=h,target=k,events=sum(target.values()),
                           hangul_events=nh,nonhangul_bits_fixed=fixed,hangul_mass=h_mass,
                           candidates=[list(map(list,r)) for r in rules],candidate_bits=losses,
                           IDENTITY=losses[rules.index(I)],LEARNED=losses[pi],
                           PAIR_ORACLE=min(losses),ARBITRARY_HANGUL_PERMUTATION_ORACLE=perm,
                           FLEXIBLE_HANGUL_FIXED_MASS_ORACLE=flex))
    bysig=[]
    for s,m in models.items():
        rs=[r for r in matrix if tuple(r['signature'])==s]
        totals=[math.fsum(r['candidate_bits'][i] for r in rs) for i in range(len(m['candidates']))]
        best=min(range(len(totals)),key=lambda i:(totals[i],i))
        for r in rs:r['SIGNATURE_ORACLE']=r['candidate_bits'][best]
        bysig.append(dict(signature=list(s),pairs=len(rs),events=sum(r['events'] for r in rs),
                          IDENTITY=math.fsum(r['IDENTITY'] for r in rs),LEARNED=math.fsum(r['LEARNED'] for r in rs),
                          SIGNATURE_ORACLE=totals[best],PAIR_ORACLE=math.fsum(r['PAIR_ORACLE'] for r in rs),
                          candidate_count=len(totals)))
    names=['IDENTITY','LEARNED','SIGNATURE_ORACLE','PAIR_ORACLE','ARBITRARY_HANGUL_PERMUTATION_ORACLE','FLEXIBLE_HANGUL_FIXED_MASS_ORACLE']
    ne=sum(r['events'] for r in matrix);assert(ne,len(matrix))==(975,104)
    totals={n:math.fsum(r[n] for r in matrix) for n in names}
    original=read(OLD/'RESULT.json')
    for n in ('IDENTITY','LEARNED'):assert abs(totals[n]-original['mean_bits'][n]*ne)<1e-8
    assert maxerr<=1e-12
    for r in matrix:
        # The signature optimum is global across pairs, so it need not beat identity on every pair.
        assert r['FLEXIBLE_HANGUL_FIXED_MASS_ORACLE']<=r['ARBITRARY_HANGUL_PERMUTATION_ORACLE']+1e-8
        assert r['ARBITRARY_HANGUL_PERMUTATION_ORACLE']<=r['PAIR_ORACLE']+1e-8
        assert r['PAIR_ORACLE']<=min(r['SIGNATURE_ORACLE'],r['IDENTITY'],r['LEARNED'])+1e-8
    assert totals['SIGNATURE_ORACLE']<=min(totals['IDENTITY'],totals['LEARNED'])+1e-8
    unique_targets={r['target'] for r in matrix}
    unique_n=sum(sum(targets[k].values()) for k in unique_targets)
    result=dict(status='POST_HOC_DIAGNOSTIC_NOT_LEARNER_SUCCESS',relation_events=ne,pairs=len(matrix),
                unique_targets=len(unique_targets),unique_target_events=unique_n,multiplicity=ne/unique_n,
                hangul_events=sum(r['hangul_events'] for r in matrix),
                nonhangul_bits_fixed=math.fsum(r['nonhangul_bits_fixed'] for r in matrix),
                totals_bits=totals,bits_per_relation_event={n:b/ne for n,b in totals.items()},
                gain_vs_identity_bits_per_event={n:(totals['IDENTITY']-b)/ne for n,b in totals.items()},
                original_probability_max_error=maxerr,
                beneficial_signature_oracles=sum(s['IDENTITY']-s['SIGNATURE_ORACLE']>1e-9 for s in bysig),
                signatures=len(bysig),stages=[100,83,0,0,0,0])
    dump('PAIR_CEILINGS.json',matrix);dump('SIGNATURE_CEILINGS.json',bysig);dump('RESULT.json',result)
    print(json.dumps(result))


if __name__=='__main__':main()
