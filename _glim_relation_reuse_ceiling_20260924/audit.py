"""Independent Unicode-index transforms and exact integer probability mass audit."""
import hashlib
import importlib.util
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT/'_glim_context_pair_learning_20260913'


def read(p):return json.loads(p.read_text('utf8'))


def main():
    for p,h in read(HERE/'LOCK.json')['sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    for n in ('run.py','audit.py','watch.py'):compile((HERE/n).read_text('utf8'),n,'exec')
    model=read(OLD/'MODEL_LOCK.json'); ev=read(OLD/'EVAL_DONORS.json'); target=read(OLD/'EVAL_TARGETS.json')['rows']
    globalcounts={int(k):v for k,v in model['global_counts'].items()};gt=model['global_total'];U=model['universe']
    assert U==1112065
    models={tuple(m['signature']):m for m in model['models']}
    spec=importlib.util.spec_from_file_location('enc_audit',ROOT/'glim_encoder.py')
    enc=importlib.util.module_from_spec(spec);spec.loader.exec_module(enc)
    convert=[]
    for role,(n,step,start,end) in enumerate(((19,588,0,21),(21,28,21,35),(28,1,35,58))):
        convert.append({int(enc.encode_syllable(chr(0xac00+i*step))[start:end],2):i for i in range(n)})
    def apply(r,y):
        if not 0xac00<=y<0xd7a4:return y
        z=y-0xac00; fs=[z//588,z//28%21,z%28]
        for i,(a,b) in enumerate(r):
            if a==-1 and b==-1:continue
            ai,bi=convert[i][a],convert[i][b]
            if fs[i]==ai:fs[i]=bi
            elif fs[i]==bi:fs[i]=ai
        return 0xac00+fs[0]*588+fs[1]*28+fs[2]
    output=read(HERE/'PAIR_CEILINGS.json'); assert len(output)==len(ev['pairs'])==104
    srcpred={(x['donor'],x['target'],x['y']):x for x in read(OLD/'PROBABILITIES.json')}
    srcscores={(x['donor'],x['target']):x for x in read(OLD/'PAIR_SCORES.json')}
    scored=[];candidate_checks=0;prob_checks=0;pe=0.;be=0.;ranked={};rulechecked=set()
    scale=U*(gt+8)
    gh=sum(v for y,v in globalcounts.items() if 0xac00<=y<0xd7a4)
    for pair,saved in zip(ev['pairs'],output):
        h,k=pair['contexts'];s=tuple(pair['signature']);m=models[s]
        d={int(y):n for y,n in ev['rows'][h].items()};tar={int(y):n for y,n in target[k].items()}
        dn=sum(d.values());den=(dn+32)*scale
        def num(y):return d.get(y,0)*scale+32*(globalcounts.get(y,0)*U+8)
        def bitcost(y):return math.log2(den)-math.log2(num(y))
        arms={'IDENTITY':[[-1,-1]]*3,'LEARNED':m['selected'],'GLOBAL':model['global']['selected'],'SHUFFLED_RULE':m['shuffled']}
        for a,r in arms.items():
            b=math.fsum(n*bitcost(apply(r,y)) for y,n in tar.items())
            be=max(be,abs(b-srcscores[h,k]['bits'][a]))
            for y in tar:
                pe=max(pe,abs(num(apply(r,y))/den-srcpred[h,k,y]['probabilities'][a]));prob_checks+=1
        losses=[]
        for c in m['candidates']:
            rule=c['rule'];rt=tuple(tuple(x) for x in rule)
            if rt not in rulechecked:
                # Valid swaps are involutions; each legal syllable returns after two applications.
                assert all(apply(rule,apply(rule,y))==y for y in range(0xac00,0xd7a4))
                rulechecked.add(rt)
            losses.append(math.fsum(n*bitcost(apply(rule,y)) for y,n in tar.items()))
        candidate_checks+=len(losses)
        assert len(losses)==len(saved['candidate_bits'])
        be=max(be,max(abs(x-y) for x,y in zip(losses,saved['candidate_bits'])))
        if h not in ranked:
            histogram=Counter(num(y) for y in range(0xac00,0xd7a4))
            ranked[h]=histogram
        demands=sorted((n for y,n in tar.items() if 0xac00<=y<0xd7a4),reverse=True)
        assigned=[]
        for mass,multiplicity in sorted(ranked[h].items(),reverse=True):
            assigned.extend([mass]*min(multiplicity,len(demands)-len(assigned)))
            if len(assigned)==len(demands):break
        fixed=math.fsum(n*bitcost(y) for y,n in tar.items() if not 0xac00<=y<0xd7a4)
        perm=fixed+math.fsum(n*(math.log2(den)-math.log2(z)) for n,z in zip(demands,assigned))
        hm=(sum(v for y,v in d.items() if 0xac00<=y<0xd7a4)*scale+32*(gh*U+8*11172))/den
        nh=sum(demands)
        flex=fixed+(nh*(-math.log2(hm))+nh*math.log2(nh)-math.fsum(n*math.log2(n) for n in demands) if nh else 0.)
        for key,value in [('ARBITRARY_HANGUL_PERMUTATION_ORACLE',perm),('FLEXIBLE_HANGUL_FIXED_MASS_ORACLE',flex)]:
            be=max(be,abs(value-saved[key]))
        assert flex<=perm+1e-8<=min(losses)+2e-8
        scored.append(dict(signature=s,losses=losses,IDENTITY=math.fsum(n*bitcost(y) for y,n in tar.items()),
                           LEARNED=math.fsum(n*bitcost(apply(m['selected'],y)) for y,n in tar.items()),
                           PAIR_ORACLE=min(losses),ARBITRARY_HANGUL_PERMUTATION_ORACLE=perm,
                           FLEXIBLE_HANGUL_FIXED_MASS_ORACLE=flex))
    for s in models:
        rs=[r for r in scored if r['signature']==s]
        totals=[math.fsum(r['losses'][i] for r in rs) for i in range(len(models[s]['candidates']))]
        j=min(range(len(totals)),key=lambda i:(totals[i],i))
        for r in rs:r['SIGNATURE_ORACLE']=r['losses'][j]
        assert totals[j]<=min(math.fsum(r['IDENTITY'] for r in rs),math.fsum(r['LEARNED'] for r in rs))+1e-8
    result=read(HERE/'RESULT.json')
    totals={n:math.fsum(r[n] for r in scored) for n in result['totals_bits']}
    be=max(be,max(abs(v-result['totals_bits'][n]) for n,v in totals.items()))
    assert pe<=1e-12 and be<=1e-8,(pe,be)
    audited=dict(status='PASS',method='Unicode role index swaps; exact integer mass; histogram rank bound',
                 probability_checks=prob_checks,candidate_pair_checks=candidate_checks,
                 distinct_rules_involution_checked=len(rulechecked),probability_max_error=pe,
                 bits_max_error=be,totals_bits=totals,no_fitted_model_or_new_data=True)
    with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f:json.dump(audited,f,indent=2)
    print(json.dumps(audited))


if __name__=='__main__':main()
