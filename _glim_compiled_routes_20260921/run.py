"""Equivalent frozen inference with direct and compiled conditional routes."""
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PARENT=ROOT/'_glim_context_routes_20260919'
METHODS=('TRUE_DIRECT','TRUE_COMPILED','TOKEN_DIRECT','TOKEN_COMPILED','SHUFFLE_COMPILED')

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(n,x):
    with (HERE/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def deep(x,seen=None):
    if seen is None:seen=set()
    if id(x) in seen:return 0
    seen.add(id(x));n=sys.getsizeof(x)
    if isinstance(x,dict):n+=sum(deep(k,seen)+deep(v,seen) for k,v in x.items())
    elif isinstance(x,(tuple,list)):n+=sum(deep(v,seen) for v in x)
    elif hasattr(x,'__dict__'):n+=deep(x.__dict__,seen)
    return n
def sigmoid(v):
    if v<0:e=math.exp(v);return e/(1+e)
    return 1/(1+math.exp(-v))

class State:
    def __init__(self,x):
        conv=lambda v:{int(k):c for k,c in v.items()}
        self.c0=conv(x['global']);self.n0=sum(self.c0.values())
        self.c1={int(k):conv(v) for k,v in x['one'].items()}
        self.c2={tuple(map(int,k.split(','))):conv(v) for k,v in x['two'].items()}
        self.n1={k:sum(v.values()) for k,v in self.c1.items()}
        self.n2={k:sum(v.values()) for k,v in self.c2.items()}
        self.hh=conv(x['hh']);self.nh=sum(self.hh.values())
        self.groups=[[conv(g) for g in gs] for gs in x['groups']['TRUE']]
        self.totals=[[sum(g.values()) for g in gs] for gs in self.groups]
        self.weights=[[sigmoid(v) for v in vs] for vs in x['odds']['TRUE']]
    def probability(self,h,y,j,branch):
        p0=(self.c0.get(y,0)+8/1112065)/(self.n0+8)
        p1=(self.c1.get(h[1],{}).get(y,0)+16*p0)/(self.n1.get(h[1],0)+16)
        count=self.c2.get(h,{}).get(y,0);den=self.n2.get(h,0)+64
        base=(count+64*p1)/den
        if j<0:return base
        prior=(self.hh.get(y,0)+32*p0)/(self.nh+32)
        rel=(self.groups[j][branch].get(y,0)+32*prior)/(self.totals[j][branch]+32)
        q=(count+64*(.75*p1+.25*rel))/den
        w=self.weights[j][branch]
        return (1-w)*base+w*q

class Router:
    def __init__(self,lock,method,choices=None):
        self.method=method;self.pairs=lock['pairs'];self.choices=list(lock['warm_choice'] if choices is None else choices)
        self.token=method.startswith('TOKEN');self.compiled=method.endswith('COMPILED')
        self.codes={} if self.token else {int(c):v for c,v in lock['true_codes' if method.startswith('TRUE') else 'shuffle_codes'].items()}
        self.restore={}
        if method.startswith('SHUFFLE'):
            self.restore={v:lock['true_codes'][c] for c,v in lock['shuffle_codes'].items()}
        used=sorted({10,15}|{b for j in self.choices if j>=0 for b in self.pairs[j]})
        values=list(lock['true_codes'].values())
        # Codebook keys are explicitly sorted when building Unicode-addressed tables.
        ordered=[lock['true_codes'][str(c)] for c in range(0xac00,0xd7a4)]
        self.tables={b:bytearray((v>>b)&1 for v in ordered) for b in used} if self.token else {}
        self.plan=[]
        for gate,j in enumerate(self.choices):
            if j<0:self.plan.append((-1,0,()));continue
            constant=0;unknown=[]
            for pos,bit in enumerate(self.pairs[j]):
                weight=2 if pos==0 else 1;gb=(10,15)[pos];gv=gate//2 if pos==0 else gate%2
                truth={(v>>bit)&1 for v in values if (v>>gb)&1==gv} if self.compiled else {0,1}
                if len(truth)==1:constant+=weight*next(iter(truth))
                else:unknown.append((pos,bit,weight))
            self.plan.append((j,constant,tuple(unknown)))
        self.route=self._token if self.token else self._bits
    def encode(self,raw):
        # Each event retains raw Unicode for BASE and output counts; preparation is charged.
        out=[]
        for h,y in raw:
            if all(0xac00<=c<=0xd7a3 for c in h):
                z=tuple(c-0xac00 for c in h) if self.token else tuple(self.codes[c] for c in h)
            else:z=None
            out.append((h,y,z))
        return out
    def _bits(self,z):
        if z is None:return -1,0
        if self.restore:z=(self.restore[z[0]],self.restore[z[1]])
        gate=2*((z[0]>>10)&1)+((z[1]>>15)&1)
        if not self.compiled:
            j=self.choices[gate]
            if j<0:return -1,0
            a,b=self.pairs[j];return j,2*((z[0]>>a)&1)+((z[1]>>b)&1)
        j,value,unknown=self.plan[gate]
        for pos,bit,weight in unknown:value+=weight*((z[pos]>>bit)&1)
        return j,value
    def _token(self,z):
        if z is None:return -1,0
        tables=self.tables
        gate=2*tables[10][z[0]]+tables[15][z[1]]
        if not self.compiled:
            j=self.choices[gate]
            if j<0:return -1,0
            a,b=self.pairs[j];return j,2*tables[a][z[0]]+tables[b][z[1]]
        j,value,unknown=self.plan[gate]
        for pos,bit,weight in unknown:value+=weight*tables[bit][z[pos]]
        return j,value

def raw_events(records):
    rows=[]
    for r in records:
        h=(-2,-1)
        for y in [*map(ord,r['text']),0x110000]:rows.append((h,y));h=(h[1],y)
    return rows
def batch(state,router,events,save=False):
    out=[] if save else None;s=0.
    for h,y,z in events:
        j,b=router.route(z);p=state.probability(h,y,j,b)
        s+=p
        if save:out.append(p)
    return out if save else s
def load_common():
    lock=read(PARENT/'MODEL_LOCK.json');state=State(read(PARENT/'WARM_STATE.json'))
    records=[json.loads(s) for s in (PARENT/'TEST.jsonl').read_text(encoding='utf8').splitlines()]
    return lock,state,raw_events(records)

def main():
    protected=[ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md']+[PARENT/n for n in ('WARM_STATE.json','MODEL_LOCK.json','TEST.jsonl','DOCUMENT_CHOICES.json','PREDICTIONS.json','BANK_TRACE.bin','run.py','RESULT.json')]
    dump('LOCK.json',dict(protected={str(p):sha(p) for p in protected},code={n:sha(HERE/n) for n in ('CONTRACT.md','run.py','audit.py','watch.py')}))
    lock,state,raw=load_common();assert len(raw)==16573
    original=Router(lock,'TRUE_DIRECT');reference=batch(state,original,original.encode(raw),True)
    correct={};sizes={}
    for method in METHODS:
        router=Router(lock,method);encoded=router.encode(raw)
        values=batch(state,router,encoded,True)
        error=max(abs(a-b) for a,b in zip(reference,values));assert error<1e-12
        for (_,_,a),(_,_,b) in zip(original.encode(raw),encoded):assert original.route(a)==router.route(b)
        correct[method]=dict(events=len(values),max_probability_error=error)
        sizes[method]=dict(common_state=deep(state),codec_plan=deep(router),encoded_fixture=deep(encoded),
                           combined_unique_objects=deep((state,router,encoded)))
    dump('FROZEN_REFERENCE.json',reference)
    runs={m:[] for m in METHODS};rng=random.Random(20260921)
    checksum=sum(reference)
    for roundno in range(8):
        order=list(METHODS);rng.shuffle(order)
        for method in order:
            t0=time.perf_counter();lk,st,rows=load_common();t1=time.perf_counter()
            rt=Router(lk,method);t2=time.perf_counter();data=rt.encode(rows);t3=time.perf_counter()
            got=batch(st,rt,data);t4=time.perf_counter()
            assert abs(got-checksum)<1e-9
            if roundno:runs[method].append(dict(common_load=t1-t0,compile_codec=t2-t1,encode=t3-t2,read=t4-t3,total=t4-t0))
        print('round',roundno,flush=True)
    median={m:{k:statistics.median(v[k] for v in vs) for k in vs[0]} for m,vs in runs.items()}
    baseline=median['TRUE_DIRECT'];compiled=median['TRUE_COMPILED']
    ratios={k:baseline[k]/compiled[k] for k in ('read','total')}
    comp_pass=all(v>=1/.9 for v in ratios.values())
    rivals=('TOKEN_DIRECT','TOKEN_COMPILED','SHUFFLE_COMPILED')
    strong={k:min(rivals,key=lambda m:median[m][k]) for k in ('read','total')}
    advantage={k:median[m][k]/compiled[k] for k,m in strong.items()}
    memory_ok=sizes['TRUE_COMPILED']['combined_unique_objects']<=min(sizes[m]['combined_unique_objects'] for m in rivals)
    result=dict(verdict='LIMITED_STRUCTURAL_COST_SIGNAL' if all(v>=1/.9 for v in advantage.values()) and memory_ok else 'NO_STRUCTURAL_GAIN_IN_SCOPE',
                compilation_pass=comp_pass,compilation_ratios=ratios,strongest=strong,structural_ratios=advantage,structural_memory_pass=memory_ok,
                medians_seconds=median,sizes=sizes,correctness=correct,events=len(raw),choices=lock['warm_choice'],
                note='Frozen WARM inference on historical workload; identical probabilities, not new prequential BPC or 64-candidate learning speed.')
    check=read(HERE/'LOCK.json');assert all(sha(p)==v for p,v in check['protected'].items())
    dump('TIMINGS.json',runs);dump('RESULT.json',result)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
