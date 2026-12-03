"""Exact inclusion-exclusion count backend; preserves joint output counts."""
import importlib.util
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
PARENT=ROOT/'_glim_context_routes_20260919';PREV=ROOT/'_glim_compiled_routes_20260921'
spec=importlib.util.spec_from_file_location('reader',PREV/'run.py')
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
read=reader.read;sha=reader.sha;deep=reader.deep
REPS=('TRUE','TOKEN');KINDS=('DIRECT','FACTORED')
def dump(n,v):
    with (HERE/n).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def add(d,k):d[k]=d.get(k,0)+1

class Features:
    def __init__(self,lock,rep):
        self.rep=rep;self.keys=sorted({(p,b) for pair in lock['pairs'] for p,b in enumerate(pair)})
        index={x:i for i,x in enumerate(self.keys)}
        self.pairs=[(index[0,a],index[1,b]) for a,b in lock['pairs']]
        bits=sorted({b for _,b in self.keys});bid={b:i for i,b in enumerate(bits)}
        self.table={};self.codes={};self.indices=[(p,bid[b]) for p,b in self.keys]
        if rep=='TRUE':self.codes={int(c):v for c,v in lock['true_codes'].items()}
        else:self.table=[bytes((lock['true_codes'][str(c)]>>b)&1 for b in bits) for c in range(0xac00,0xd7a4)]
    def encode(self,events):
        out=[]
        for h,y in events:
            if self.rep=='TRUE':
                z=(self.codes[h[0]],self.codes[h[1]])
                f=tuple((z[p]>>b)&1 for p,b in self.keys)
            else:
                z=(self.table[h[0]-0xac00],self.table[h[1]-0xac00])
                f=tuple(z[p][b] for p,b in self.indices)
            out.append((f,y))
        return out

class Direct:
    def __init__(self,pairs,nfeatures):
        self.pairs=pairs;self.N={};self.n=0
        self.rows=[[{} for _ in range(4)] for _ in pairs];self.ns=[[0]*4 for _ in pairs]
    def update(self,f,y):
        add(self.N,y);self.n+=1
        for j,(a,b) in enumerate(self.pairs):
            g=2*f[a]+f[b];add(self.rows[j][g],y);self.ns[j][g]+=1
    def query(self,j,g,y):return self.rows[j][g].get(y,0),self.ns[j][g]
    def rows_all(self):return [r for gs in self.rows for r in gs]+[self.N]
    def serialize(self):return dict(N=self.N,rows=self.rows)

class Factored:
    def __init__(self,pairs,nfeatures):
        self.pairs=pairs;self.N={};self.n=0
        self.M=[{} for _ in range(nfeatures)];self.mn=[0]*nfeatures
        self.J=[{} for _ in pairs];self.jn=[0]*len(pairs)
    def update(self,f,y):
        add(self.N,y);self.n+=1
        for i,value in enumerate(f):
            if value:add(self.M[i],y);self.mn[i]+=1
        for j,(a,b) in enumerate(self.pairs):
            if f[a] and f[b]:add(self.J[j],y);self.jn[j]+=1
    def query(self,j,g,y):
        c=self.J[j].get(y,0);n=self.jn[j]
        if g==3:return c,n
        a,b=self.pairs[j]
        if g==2:return self.M[a].get(y,0)-c,self.mn[a]-n
        if g==1:return self.M[b].get(y,0)-c,self.mn[b]-n
        return self.N.get(y,0)-self.M[a].get(y,0)-self.M[b].get(y,0)+c,self.n-self.mn[a]-self.mn[b]+n
    def rows_all(self):return [self.N]+self.M+self.J
    def serialize(self):return dict(N=self.N,M=self.M,J=self.J)

def events(records):return [r for r in reader.raw_events(records) if all(0xac00<=c<=0xd7a3 for c in r[0])]
def inputs(lock):
    rank={d:i for i,d in enumerate(lock['warm_documents'])}
    fit=[json.loads(s) for s in (PARENT/'FIT.jsonl').read_text(encoding='utf8').splitlines()]
    warm=sorted((r for r in fit if r['document_id'] in rank),key=lambda r:rank[r['document_id']])
    test=[json.loads(s) for s in (PARENT/'TEST.jsonl').read_text(encoding='utf8').splitlines()]
    return events(warm),events(test),reader.raw_events(test)
def run_events(backend,data,with_read=False):
    checksum=0
    for f,y in data:
        if with_read:
            for j,(a,b) in enumerate(backend.pairs):
                count,total=backend.query(j,2*f[a]+f[b],y);checksum+=count+total
        backend.update(f,y)
    return checksum
def statecheck(backend,snapshot):
    targets=snapshot['groups']['TRUE'];ys=set(map(int,snapshot['hh']))|{-999}
    comparisons=0
    for j,gs in enumerate(targets):
        for g,row in enumerate(gs):
            n=sum(row.values())
            for y in ys:
                got=backend.query(j,g,y)
                assert got==(row.get(str(y),0),n),(j,g,y,got)
                assert got[0]>=0 and got[1]>=0
                comparisons+=1
    assert backend.N=={int(y):c for y,c in snapshot['hh'].items()}
    return comparisons
def probability(state,backend,h,y,j,g):
    p0=(state.c0.get(y,0)+8/1112065)/(state.n0+8)
    p1=(state.c1.get(h[1],{}).get(y,0)+16*p0)/(state.n1.get(h[1],0)+16)
    count=state.c2.get(h,{}).get(y,0);den=state.n2.get(h,0)+64;base=(count+64*p1)/den
    if j<0:return base
    prior=(state.hh.get(y,0)+32*p0)/(state.nh+32)
    c,n=backend.query(j,g,y);rel=(c+32*prior)/(n+32)
    q=(count+64*(.75*p1+.25*rel))/den;w=state.weights[j][g]
    return (1-w)*base+w*q
def full_read(state,backend,router,encoded,save=False):
    ps=[];s=0.
    for h,y,z in encoded:
        j,g=router.route(z);p=probability(state,backend,h,y,j,g);s+=p
        if save:ps.append(p)
    return ps if save else s

def main():
    files=[ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'glim_encoder.py',PREV/'run.py',PREV/'FROZEN_REFERENCE.json']
    files += [PARENT/n for n in ('FIT.jsonl','TEST.jsonl','WARM_STATE.json','FINAL_STATE.json','MODEL_LOCK.json','run.py')]
    dump('LOCK.json',dict(protected={str(p):sha(p) for p in files},code={n:sha(HERE/n) for n in ('CONTRACT.md','run.py','audit.py','watch.py')}))
    lock=read(PARENT/'MODEL_LOCK.json');warm,test,alltest=inputs(lock);assert len(warm)+len(test)==20022
    snapshots={n:read(PARENT/f'{n}_STATE.json') for n in ('WARM','FINAL')}
    specs={r:Features(lock,r) for r in REPS}
    encoded={r:(s.encode(warm),s.encode(test)) for r,s in specs.items()}
    assert encoded['TRUE']==encoded['TOKEN']
    fobj=specs['TRUE'];d=Direct(fobj.pairs,len(fobj.keys));f=Factored(fobj.pairs,len(fobj.keys))
    evidence={};comparisons=0;prequential=0;writecounts=Counter()
    for stage,data in zip(('WARM','FINAL'),encoded['TRUE']):
        for fv,y in data:
            for j,(a,b) in enumerate(fobj.pairs):
                g=2*fv[a]+fv[b];assert d.query(j,g,y)==f.query(j,g,y);prequential+=1
            writecounts['DIRECT']+=1+len(fobj.pairs)
            writecounts['FACTORED']+=1+sum(fv)+sum(fv[a] and fv[b] for a,b in fobj.pairs)
            d.update(fv,y);f.update(fv,y)
        comparisons+=statecheck(d,snapshots[stage])+statecheck(f,snapshots[stage])
        evidence[stage]={}
        for name,obj in [('DIRECT',d),('FACTORED',f)]:
            dump(f'{stage}_{name}.json',obj.serialize())
            evidence[stage][name]=dict(cells=sum(map(len,obj.rows_all())),counter_objects=len(obj.rows_all()),
                backend_bytes=deep(obj),codec_and_backend_bytes={r:deep((specs[r],obj)) for r in REPS},
                cumulative_count_writes=writecounts[name])
    timings={r+'_'+k:[] for r in REPS for k in KINDS};rng=random.Random(20260921)
    allraw=warm+test
    for roundno in range(4):
        order=list(timings);rng.shuffle(order)
        for method in order:
            rep,kind=method.split('_');cls=Direct if kind=='DIRECT' else Factored
            t0=time.perf_counter();fs=Features(lock,rep);t1=time.perf_counter();data=fs.encode(allraw);t2=time.perf_counter()
            be=cls(fs.pairs,len(fs.keys));run_events(be,data);t3=time.perf_counter()
            be2=cls(fs.pairs,len(fs.keys));check=run_events(be2,data,True);t4=time.perf_counter()
            assert be.N==be2.N==d.N
            if roundno:timings[method].append(dict(codec=t1-t0,encode=t2-t1,write_only=t3-t2,
                read_write=t4-t3,total_write=t3-t0,total_read_write=(t2-t0)+(t4-t3),checksum=check))
        print('round',roundno,flush=True)
    checks={v[0]['checksum'] for v in timings.values()};assert len(checks)==1
    # Frozen WARM probability cost: common backend query interface for both.
    st=reader.State(snapshots['WARM']);reference=read(PREV/'FROZEN_REFERENCE.json');fr={};frozen_models={}
    for rep in REPS:
        fs=specs[rep];wa=encoded[rep][0]
        rt=reader.Router(lock,rep+'_DIRECT');data=rt.encode(alltest)
        for kind,cls in [('DIRECT',Direct),('FACTORED',Factored)]:
            be=cls(fs.pairs,len(fs.keys));run_events(be,wa)
            probs=full_read(st,be,rt,data,True);error=max(abs(a-b) for a,b in zip(probs,reference));assert error<1e-12
            ts=[]
            for _ in range(3):
                t=time.perf_counter();z=full_read(st,be,rt,data);ts.append(time.perf_counter()-t);assert abs(z-sum(reference))<1e-9
            fr[rep+'_'+kind]=dict(seconds=ts,median_seconds=statistics.median(ts),max_probability_error=error)
            frozen_models[rep+'_'+kind]=deep((be,fs))
    medians={m:{k:statistics.median(v[k] for v in runs) for k in runs[0] if k!='checksum'} for m,runs in timings.items()}
    ef=evidence['FINAL'];size_gain=1-ef['FACTORED']['backend_bytes']/ef['DIRECT']['backend_bytes']
    write_gain=1-writecounts['FACTORED']/writecounts['DIRECT'];storage_signal=size_gain>=.1 and write_gain>=.1
    adopt={}
    for rep in REPS:
        a=rep+'_DIRECT';b=rep+'_FACTORED'
        adopt[rep]=storage_signal and medians[b]['total_read_write']<=.9*medians[a]['total_read_write'] and fr[b]['median_seconds']<=1.1*fr[a]['median_seconds']
    result=dict(verdict='STORAGE_WRITE_SIGNAL' if storage_signal else 'NO_STORAGE_WRITE_GAIN_IN_SCOPE',adoption=adopt,
        snapshots=evidence,final_backend_reduction=size_gain,count_write_reduction=write_gain,
        medians_seconds=medians,frozen_probability_read=fr,warm_hh=len(warm),test_hh=len(test),
        reconstructed_count_checks=comparisons,prequential_count_checks=prequential,
        feature_equivalence=True,full_probability_events=len(reference),
        note='Exact counter replay and frozen reads only; score/credit training cost not timed, no new BPC.')
    assert all(sha(p)==v for p,v in read(HERE/'LOCK.json')['protected'].items())
    dump('TIMINGS.json',timings);dump('RESULT.json',result);print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
