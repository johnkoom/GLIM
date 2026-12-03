"""Predeclared boundary alternatives and delayed evidence selection; synthetic only."""
import importlib.util
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PARENT=ROOT/'_glim_raw_variable_rules_20260919'
spec=importlib.util.spec_from_file_location('raw_core',PARENT/'run.py')
core=importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def dump(name,obj):
    with (HERE/name).open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)


def normalize(pattern):
    out=[]
    for t,v in pattern:
        if t=='L' and not v: continue
        if t=='L' and out and out[-1][0]=='L':
            out[-1]=('L',out[-1][1]+tuple(v))
        else: out.append((t,tuple(v) if t=='L' else v))
    return tuple(out)


def expand_once(p):
    positions=[i for i,(t,v) in enumerate(p) if t=='V']
    for direction in ('LEFT','RIGHT'):
        chunks=[]
        for i in positions:
            j=i-1 if direction=='LEFT' else i+1
            if not 0<=j<len(p) or p[j][0]!='L': break
            seq=p[j][1]
            chunks.append(tuple(reversed(seq)) if direction=='LEFT' else seq)
        if len(chunks)!=len(positions): continue
        common=0
        for k in range(min(3,min(map(len,chunks)))):
            if all(c[k]==chunks[0][k] for c in chunks): common+=1
            else: break
        for n in range(1,common+1):
            q=list(p)
            for i in positions:
                j=i-1 if direction=='LEFT' else i+1
                seq=q[j][1]
                q[j]=('L',seq[:-n] if direction=='LEFT' else seq[n:])
            yield normalize(q),dict(direction=direction,length=n)


def as_rule(pattern):
    vs=[i for i,(t,v) in enumerate(pattern) if t=='V']
    assert len(vs)==2 and all(pattern[i][1]==0 for i in vs)
    j=vs[1]
    return dict(prefix=pattern[:j],suffix=pattern[j:],target=0)


def build(docs):
    originals,stats=core.fit(docs)
    roots=[]
    for r in originals:
        p=normalize(tuple(r['prefix'])+tuple(r['suffix']))
        vs=[v for t,v in p if t=='V']
        if vs!=[0,0]: continue
        variants=[p]
        evidence=[dict(parent=None,operation='ORIGINAL')]
        frontier=[0]
        for depth in range(2):
            next_front=[]
            for idx in frontier:
                for q,change in expand_once(variants[idx]):
                    if q in variants: continue
                    if not all(core.match(q,docs[d]) for d in r['support']): continue
                    variants.append(q)
                    evidence.append(dict(parent=idx,operation=change))
                    next_front.append(len(variants)-1)
                    assert len(variants)<=16,'VARIANT_CAP'
            frontier=next_front
        roots.append(dict(support=r['support'],rules=[as_rule(q) for q in variants],
                          derivation=evidence,widest=min(range(len(variants)),
                          key=lambda i:sum(len(v) for t,v in variants[i] if t=='L'))))
    assert len(roots)<=48
    return roots,stats


def train(roots,docs,base):
    logs=[[0.]*(len(g['rules'])+1) for g in roots]
    trace=[]
    for d,seq in enumerate(docs):
        for pos,c in enumerate(seq):
            prefix=seq[:pos]
            b=base.prob(prefix,c)
            for i,g in enumerate(roots):
                for j,r in enumerate(g['rules']):
                    cp,_,envs=core.outcomes(r,prefix)
                    if not envs: continue
                    p=.95*core.first_prob(cp,c)+.05*b
                    logs[i][j]+=math.log(p/b)
                    trace.append([d,pos,i,j,p,b])
    return logs,trace


def arm_weights(group,logs,arm):
    k=len(group['rules'])
    if arm=='LEARNED': return core.weights(logs)
    if arm=='LOCKED': return [1/(k+1)]*(k+1)
    if arm=='WIDEST': return [float(j==group['widest']) for j in range(k)]+[0.]
    w=core.weights([logs[0],0.])
    return [w[0]]+[0.]*(k-1)+[w[1]]


def predict(roots,logs,prefix,target,base,arm):
    words=Counter()
    b=base.prob(prefix,target)
    ps=[]
    detail=[]
    for i,g in enumerate(roots):
        dist=[core.outcomes(r,prefix)[0] for r in g['rules']]
        if not any(dist): continue
        w=arm_weights(g,logs[i],arm)
        gp=w[-1]*b
        for j,cp in enumerate(dist):
            gp+=w[j]*(.95*core.first_prob(cp,target)+.05*b if cp else b)
            for seq,p in cp.items(): words[seq]+=.95*w[j]*p
        ps.append(gp)
        detail.append(dict(root=i,active_variants=[j for j,x in enumerate(dist) if x],weights=w))
    if not ps:
        return dict(probability=b,base=b,completion=(),copy_mass=0.,active=detail)
    words={s:p/len(ps) for s,p in words.items()}
    best=max(words,key=words.get) if words else ()
    mass=words.get(best,0.)
    return dict(probability=.5*b+.5*sum(ps)/len(ps),base=b,
                completion=best if mass>=.5 else (),copy_mass=mass,active=detail)


FRAMES=[
    '{}가 도착했다. 확인한 이름은 ',
    '{}의 기록을 읽었다. 확인한 이름은 ',
    '{}에게 표를 보냈다. 확인한 이름은 ',
]


def data(seed,old_n,new_n,used):
    rng=random.Random(seed)
    excluded=set(''.join(FRAMES)+'김수미상.')
    alphabet=[chr(x) for x in range(0xAC00,0xD7A4) if chr(x) not in excluded]
    random.Random(98800).shuffle(alphabet)
    alphabet=alphabet[:512]
    rows=[]
    for g,fmt in enumerate(FRAMES):
        for changed,n in ((False,old_n),(True,new_n)):
            for k in range(n):
                while True:
                    body=''.join(rng.choices(alphabet,k=rng.choice([1,2] if seed==98801 else [1,2,3])))
                    name=body if changed else (body+'수' if g==0 else '김'+body if g==1 else '김'+body+'수')
                    if name not in used:
                        used.add(name)
                        break
                prompt=fmt.format(name)
                rows.append(dict(id=f'{seed}-{g}-{int(changed)}-{k}',group=g,
                                 changed=changed,name=name,prompt=prompt,
                                 variable=prompt+name+'.',
                                 fixed=prompt+('미상' if changed else name)+'.'))
    rng.shuffle(rows)
    return rows


def readable(roots,codec):
    def pat(p): return [codec.decode(v) if t=='L' else {'var':v} for t,v in p]
    return [dict(support=g['support'],widest=g['widest'],derivation=g['derivation'],
                 rules=[dict(prefix=pat(r['prefix']),suffix=pat(r['suffix'])) for r in g['rules']]) for g in roots]


def main():
    started=time.perf_counter()
    protected={str(p):core.sha(p) for p in [ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md',
                                            PARENT/'run.py',PARENT/'MODEL.json',PARENT/'RESULT.json',PARENT/'COMPLETION.json']}
    used=set()
    tr=data(98801,12,0,used)
    ca=data(98802,6,12,used)
    dump('TRAIN.json',[r['variable'] for r in tr])
    dump('CAL_VARIABLE.json',[r['variable'] for r in ca])
    dump('CAL_FIXED.json',[r['fixed'] for r in ca])
    dump('TRAIN_CAL_META.json',dict(train=tr,cal=ca))
    models={}
    runtime={}
    for rep in ('TRUE','SHUFFLE','TOKEN'):
        codec=core.Codec(rep)
        docs=[codec.encode(r['variable']) for r in tr]
        roots,stats=build(docs)
        base=core.Base(docs)
        logsets={}
        traces={}
        for world in ('variable','fixed'):
            logs,trace=train(roots,[codec.encode(r[world]) for r in ca],base)
            logsets[world]=logs
            traces[world]=trace
        models[rep]=dict(roots=roots,readable=readable(roots,codec),stats=stats,
                         logs=logsets,traces=traces,codebook=codec.forward)
        runtime[rep]=(codec,roots,base,logsets)
        print(rep,'roots',len(roots),'variants',[len(g['rules']) for g in roots],flush=True)
    dump('MODEL.json',models)
    dump('MODEL_LOCK.json',dict(model_sha=core.sha(HERE/'MODEL.json'),code_sha=core.sha(__file__),
                                contract_sha=core.sha(HERE/'CONTRACT.md'),protected=protected,
                                input_sha={n:core.sha(HERE/n) for n in ('TRAIN.json','CAL_VARIABLE.json','CAL_FIXED.json')}))
    te=data(98803,12,12,used)
    dump('TEST_META.json',te)
    dump('TEST_VARIABLE.json',[r['variable'] for r in te])
    dump('TEST_FIXED.json',[r['fixed'] for r in te])
    chars=sum(len(r['variable']) for r in tr)+sum(len(r[w]) for r in ca+te for w in ('variable','fixed'))
    assert chars<=40000
    outputs={}
    for rep,(codec,roots,base,logsets) in runtime.items():
        rows=[]
        for world in ('variable','fixed'):
            for r in te:
                answer=r[world][len(r['prompt']):]
                prefix=codec.encode(r['prompt'])
                target=codec.encode(answer)[0]
                arms={}
                for arm in ('ORIGINAL','LEARNED','LOCKED','WIDEST'):
                    out=predict(roots,logsets[world],prefix,target,base,arm)
                    out['completion']=codec.decode(out['completion'])
                    arms[arm]=out
                rows.append(dict(id=r['id'],world=world,group=r['group'],changed=r['changed'],
                                 answer=answer,arms=arms))
        outputs[rep]=rows
    dump('PREDICTIONS.json',outputs)
    for rep in ('SHUFFLE','TOKEN'):
        assert models[rep]['readable']==models['TRUE']['readable']
        assert models[rep]['logs']==models['TRUE']['logs']
        assert outputs[rep]==outputs['TRUE']
    summary={}
    for world in ('variable','fixed'):
        summary[world]={}
        for changed in (False,True):
            rows=[r for r in outputs['TRUE'] if r['world']==world and r['changed']==changed]
            summary[world]['changed' if changed else 'original_shape']={}
            for arm in ('ORIGINAL','LEARNED','LOCKED','WIDEST'):
                summary[world]['changed' if changed else 'original_shape'][arm]=dict(
                    n=len(rows),exact=sum(r['arms'][arm]['completion']==r['answer'] for r in rows),
                    accepted=sum(bool(r['arms'][arm]['completion']) for r in rows),
                    first_char_bits=sum(-math.log2(r['arms'][arm]['probability']) for r in rows)/len(rows))
    va=summary['variable']['changed']
    fi=summary['fixed']['changed']
    gain_v=va['ORIGINAL']['first_char_bits']-va['LEARNED']['first_char_bits']
    gain_f=fi['WIDEST']['first_char_bits']-fi['LEARNED']['first_char_bits']
    gate=va['LEARNED']['exact']/36>=.9 and gain_v>=.5 and fi['LEARNED']['accepted']/36<=.1 and gain_f>=.5
    result=dict(verdict='LIMITED_SIGNAL_COMPONENT_ONLY' if gate else 'NO_GAIN_IN_SCOPE',summary=summary,
                variable_gain=gain_v,fixed_gain=gain_f,representations_identical=True,
                seconds=time.perf_counter()-started,characters=chars,
                roots=len(models['TRUE']['roots']),variants=sum(len(g['rules']) for g in models['TRUE']['roots']))
    assert all(core.sha(p)==h for p,h in protected.items())
    dump('RESULT.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__': main()
