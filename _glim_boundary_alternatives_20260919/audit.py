"""Unicode reference for boundary variants, posteriors and all frozen predictions."""
import hashlib
import importlib.util
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PARENT=ROOT/'_glim_raw_variable_rules_20260919'
spec=importlib.util.spec_from_file_location('regex_reference',PARENT/'audit.py')
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)


def load(n): return json.loads((HERE/n).read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def norm(parts):
    out=[]
    for p in parts:
        if p=='': continue
        if isinstance(p,str) and out and isinstance(out[-1],str): out[-1]+=p
        else: out.append(p)
    return out


def main():
    lock=load('MODEL_LOCK.json')
    assert sha(HERE/'MODEL.json')==lock['model_sha']
    assert sha(HERE/'run.py')==lock['code_sha']
    assert sha(HERE/'CONTRACT.md')==lock['contract_sha']
    assert all(sha(p)==h for p,h in lock['protected'].items())
    assert all(sha(HERE/n)==h for n,h in lock['input_sha'].items())
    tr=load('TRAIN.json')
    ca={w:load('CAL_'+w.upper()+'.json') for w in ('variable','fixed')}
    te=load('TEST_META.json')
    meta=load('TRAIN_CAL_META.json')
    names=[{r['name'] for r in rows} for rows in (meta['train'],meta['cal'],te)]
    assert list(map(len,names))==[36,54,72]
    assert all(not names[i]&names[j] for i in range(3) for j in range(i+1,3))
    assert tr==[r['variable'] for r in meta['train']]
    for w in ca:
        assert ca[w]==[r[w] for r in meta['cal']]
        assert load('TEST_'+w.upper()+'.json')==[r[w] for r in te]
    z=Counter(''.join(tr))
    one=defaultdict(Counter)
    two=defaultdict(Counter)
    for s in tr:
        for i,c in enumerate(s):
            if i: one[s[i-1]][c]+=1
            if i>=2: two[s[i-2:i]][c]+=1
    def base(prefix,c):
        p=(z[c]+1/1112065)/(sum(z.values())+1)
        if prefix:
            d=one[prefix[-1]]
            p=(d[c]+8*p)/(sum(d.values())+8)
        if len(prefix)>=2:
            d=two[prefix[-2:]]
            p=(d[c]+16*p)/(sum(d.values())+16)
        return p
    models=load('MODEL.json')
    m=models['TRUE']
    groups=m['readable']
    comps=[ref.compile_rules(g['rules']) for g in groups]
    derivations=0
    for g in groups:
        full=[norm(r['prefix']+r['suffix']) for r in g['rules']]
        for j,p in enumerate(full):
            rx,_=ref.make_regex(p)
            assert all(rx.fullmatch(tr[i]) for i in g['support'])
            if j:
                e=g['derivation'][j]
                source=list(full[e['parent']])
                vpos=[i for i,x in enumerate(source) if isinstance(x,dict)]
                op=e['operation']
                n=op['length']
                chunks=[]
                for k in vpos:
                    index=k-1 if op['direction']=='LEFT' else k+1
                    value=source[index]
                    assert isinstance(value,str)
                    chunks.append(value[-n:] if op['direction']=='LEFT' else value[:n])
                    source[index]=value[:-n] if op['direction']=='LEFT' else value[n:]
                assert len(set(chunks))==1 and norm(source)==p
                derivations+=1
        widest=min(range(len(full)),key=lambda j:sum(len(p) for p in full[j] if isinstance(p,str)))
        assert widest==g['widest']
    posts={}
    max_post_error=0.
    max_cal_error=0.
    total_events=0
    for world,docs in ca.items():
        posterior=[[1/(len(g['rules'])+1)]*(len(g['rules'])+1) for g in groups]
        events=[]
        for d,s in enumerate(docs):
            for pos,c in enumerate(s):
                prefix=s[:pos]
                b=base(prefix,c)
                for i,g in enumerate(groups):
                    factors=[1.]*(len(g['rules'])+1)
                    for j,r in enumerate(g['rules']):
                        env=ref.bindings(comps[i][j],prefix)
                        if not env: continue
                        cp,_=ref.outputs(r,env)
                        p=.95*ref.first(cp,c)+.05*b
                        factors[j]=p/b
                        events.append([d,pos,i,j,p,b])
                    updated=[w*f for w,f in zip(posterior[i],factors)]
                    posterior[i]=[v/sum(updated) for v in updated]
        for a,b in zip(events,m['traces'][world],strict=True):
            assert a[:4]==b[:4]
            max_cal_error=max(max_cal_error,abs(a[4]-b[4]),abs(a[5]-b[5]))
        for i,logs in enumerate(m['logs'][world]):
            ex=[math.exp(v-max(logs)) for v in logs]
            saved=[v/sum(ex) for v in ex]
            max_post_error=max(max_post_error,max(abs(a-b) for a,b in zip(saved,posterior[i])))
        posts[world]=posterior
        total_events+=len(events)
    def ws(i,world,arm):
        k=len(groups[i]['rules'])
        if arm=='LEARNED': return posts[world][i]
        if arm=='LOCKED': return [1/(k+1)]*(k+1)
        if arm=='WIDEST': return [float(j==groups[i]['widest']) for j in range(k)]+[0.]
        # Independently accumulated candidate/NONE odds equal their posterior ratio.
        p=posts[world][i][0]
        b=posts[world][i][-1]
        return [p/(p+b)]+[0.]*(k-1)+[b/(p+b)]
    preds=load('PREDICTIONS.json')
    data={r['id']:r for r in te}
    max_prob_error=max_mass_error=max_norm_error=0.
    checked=0
    for row in preds['TRUE']:
        record=data[row['id']]
        world=row['world']
        prefix=record['prompt']
        answer=record[world][len(prefix):]
        assert answer==row['answer']
        target=answer[0]
        for arm,saved in row['arms'].items():
            coeff=0.
            sparse=Counter()
            words=Counter()
            active=[]
            for i,g in enumerate(groups):
                cp=[]
                for j,r in enumerate(g['rules']):
                    env=ref.bindings(comps[i][j],prefix)
                    cp.append(ref.outputs(r,env)[0] if env else {})
                if not any(cp): continue
                w=ws(i,world,arm)
                coeff+=w[-1]
                for j,dist in enumerate(cp):
                    coeff+=w[j]*(.05 if dist else 1.)
                    for s,p in dist.items():
                        words[s]+=.95*w[j]*p
                        sparse[s[0]]+=.95*w[j]*p
                active.append(dict(root=i,active_variants=[j for j,d in enumerate(cp) if d]))
            n=len(active)
            b=base(prefix,target)
            if n:
                p=(.5+.5*coeff/n)*b+.5*sparse[target]/n
                max_norm_error=max(max_norm_error,abs(.5+.5*(coeff+sum(sparse.values()))/n-1))
                best=max(words,key=words.get) if words else ''
                mass=words.get(best,0)/n
                completion=best if mass>=.5 else ''
            else: p=b; mass=0.; completion=''
            assert completion==saved['completion']
            assert active==[{k:a[k] for k in ('root','active_variants')} for a in saved['active']]
            max_prob_error=max(max_prob_error,abs(p-saved['probability']))
            max_mass_error=max(max_mass_error,abs(mass-saved['copy_mass']))
            assert 0<p<=1
            checked+=1
    assert max_prob_error<1e-12 and max_mass_error<1e-12 and max_post_error<1e-12
    assert max_cal_error<1e-12 and max_norm_error<1e-12
    for rep in ('SHUFFLE','TOKEN'):
        assert models[rep]['readable']==m['readable']
        assert models[rep]['logs']==m['logs']
        assert preds[rep]==preds['TRUE']
    result=dict(status='PASS_INDEPENDENT_BOUNDARY_AUDIT',derivations_checked=derivations,
                cal_active_candidate_events=total_events,probabilities_checked=checked,
                max_cal_error=max_cal_error,max_posterior_error=max_post_error,
                max_prediction_error=max_prob_error,max_copy_mass_error=max_mass_error,
                max_normalization_error=max_norm_error,split_name_counts=list(map(len,names)),
                split_name_overlap=0,representations_identical=True,parent_and_protected_unchanged=True)
    with (HERE/'INDEPENDENT_AUDIT.json').open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__': main()
