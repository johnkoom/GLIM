import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import hashlib,json,math,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'_glim_residual_condition_20260909'
EOS=0x110000
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(n):return json.loads((SRC/n).read_text(encoding='utf8'))
def rows(n):return [json.loads(s) for s in (SRC/n).read_text(encoding='utf8').splitlines()]
def h(c):return 0xac00<=c<=0xd7a3
def label(c):return 'EOS' if c==EOS else 'SPACE' if chr(c).isspace() else 'HANGUL' if h(c) else 'OTHER'
def freq(n):return '0' if n==0 else '1-3' if n<4 else '4-15' if n<16 else '16+'
def write(n,obj):
    with (HERE/n).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)

def main():
    started=time.perf_counter()
    names=['TRAIN.jsonl','TEST.jsonl','MODEL_LOCK.json','TEST_PROBABILITIES.npz','RESULT.json','CODEBOOKS.npz']
    protected={n:sha(SRC/n) for n in names}
    write('START.json',dict(source=protected,contract_sha256=sha(HERE/'CONTRACT.md'),code_sha256=sha(HERE/'diagnose.py')))
    train=rows('TRAIN.jsonl');test=rows('TEST.jsonl');lock=read('MODEL_LOCK.json');orig=read('RESULT.json')
    pairs=Counter();triples=Counter();globalc=Counter()
    for row in train:
        a=b=-1
        for y in [*map(ord,row['text']),EOS]:
            pairs[a,b]+=1;triples[a,b,y]+=1;globalc[y]+=1;a,b=b,y
    records=[]
    for row in test:
        a=b=-1;run=0;inside=False
        for pos,y in enumerate([*map(ord,row['text']),EOS]):
            if y==ord('<'):inside=True
            records.append(dict(a=a,b=b,y=y,run=run,tag=inside,document=row['document_id'],
                                paragraph=row['paragraph_id'],position=pos,text=row['text']))
            if y==ord('>'):inside=False
            run=run+1 if h(y) else 0;a,b=b,y
    raw=np.array([r['y']!=EOS for r in records]);n=int(raw.sum());assert n==orig['test_raw_chars']
    arrays=np.load(SRC/'TEST_PROBABILITIES.npz');books=np.load(SRC/'CODEBOOKS.npz')
    max_error=0.;checks=0
    for scale in orig['scales']:
        pp=arrays[str(scale['target'])];assert pp.shape==(len(orig['names']),len(records))
        for i,name in enumerate(orig['names']):
            for mask,key in ((raw,'raw_bits'),(~raw,'eos_bits')):
                observed=math.fsum(-math.log2(float(p)) for p in pp[i,mask])
                max_error=max(max_error,abs(observed-scale['scores'][name][key]));checks+=1
    assert max_error<1e-7
    pp=arrays['65536'];si=orig['names'].index('STRONG');ti=orig['names'].index('TRUE58_RESIDUAL_PAIR')
    single=orig['names'].index('TRUE58_RESIDUAL_SINGLE')
    delta=np.log2(pp[ti]/pp[si]);bits=-np.log2(pp[si]);pairbits=-np.log2(pp[ti])
    model=lock['scales']['65536']['models']['TRUE58_RESIDUAL_PAIR'];cols=model['bits'];ii=model['indices']
    bb=[cols[x] for x in ii];codes=books['TRUE58']
    groupings={k:defaultdict(list) for k in ('input_gate','context_frequency','past_hangul_run','branch','target_kind','target_seen','tag_region')}
    changed_outside=0;eq={};sameprobchecks=0
    aliases=defaultdict(list)
    for i,r in enumerate(records):
        a,b,y=r['a'],r['b'],r['y'];eligible=h(a) and h(b)
        if not eligible:assert pp[si,i]==pp[ti,i];changed_outside+=int(pp[si,i]!=pp[ti,i])
        key=(a,b,y)
        if key in eq:
            assert float(pp[ti,i])==eq[key];sameprobchecks+=1
        eq[key]=float(pp[ti,i])
        if not raw[i]:continue
        branch=str(2*((int(codes[a-0xac00])>>bb[0])&1)+((int(codes[b-0xac00])>>bb[1])&1)) if eligible else 'INACTIVE'
        seen='GLOBAL_UNSEEN' if not globalc[y] else 'CONTEXT_UNSEEN' if not pairs[a,b] else 'PAIR_TARGET_UNSEEN' if not triples[a,b,y] else 'PAIR_TARGET_SEEN'
        labels=dict(input_gate='HH_ACTIVE' if eligible else 'OTHER_INACTIVE',context_frequency=freq(pairs[a,b]),
                    past_hangul_run=str(min(r['run'],4)),branch=branch,target_kind=label(y),target_seen=seen,
                    tag_region='TAG_HEURISTIC' if r['tag'] else 'OUTSIDE_TAG')
        for group,key in labels.items():groupings[group][key].append(i)
        if eligible and r['run']>=3 and not r['tag']:
            aliases[a,b].append(i)
    def stats(indices):
        ids=np.array(indices,dtype=np.int64);d=delta[ids]
        return dict(chars=len(ids),strong_bits=float(bits[ids].sum()),pair_bits=float(pairbits[ids].sum()),
                    gain_bits=float(d.sum()),gain_whole_bpc=float(d.sum()/n),
                    positive_bits=float(d[d>0].sum()),negative_bits=float(d[d<0].sum()))
    groups={g:{k:stats(v) for k,v in sorted(parts.items())} for g,parts in groupings.items()}
    total=stats(np.flatnonzero(raw))
    for g in groups.values():
        assert sum(x['chars'] for x in g.values())==n
        for key in ('strong_bits','pair_bits','gain_bits','positive_bits','negative_bits'):
            assert abs(sum(x[key] for x in g.values())-total[key])<1e-7
    def example(i):
        r=records[i];p=r['position'];txt=r['text']
        return dict(document=r['document'],paragraph=r['paragraph'],position=p,
                    history=txt[max(0,p-28):p],target=chr(r['y']),following=txt[p+1:p+13],
                    past_hangul_run=r['run'],train_context_count=pairs[r['a'],r['b']],
                    train_context_target_count=triples[r['a'],r['b'],r['y']],
                    strong_probability=float(pp[si,i]),pair_probability=float(pp[ti,i]),gain_bits=float(delta[i]))
    valid=np.flatnonzero(raw);ordered=sorted(valid,key=lambda i:float(delta[i]))
    witnesses=[]
    for (a,b),indices in sorted(aliases.items(),key=lambda x:(-len(x[1]),x[0])):
        for i in indices:
            x=records[i];pre=x['text'][max(0,x['position']-x['run']):x['position']]
            for j in indices:
                z=records[j];pre2=z['text'][max(0,z['position']-z['run']):z['position']]
                if x['document']!=z['document'] and x['y']!=z['y'] and pre!=pre2:
                    witnesses.append(dict(last_two=chr(a)+chr(b),occurrences=len(indices),examples=[example(i),example(j)]));break
            else:continue
            break
        if len(witnesses)==12:break
    assert protected=={name:sha(SRC/name) for name in names}
    result=dict(status='COMPLETE_POSTHOC_CONTEXT_AUDIT',source=protected,raw_chars=n,eos_events=int((~raw).sum()),
                total=total,groups=groups,largest_harms=[example(i) for i in ordered[:12]],
                largest_gains=[example(i) for i in ordered[-12:][::-1]],longer_prefix_witnesses=witnesses,
                invariant=dict(model_sees_last_two_only=True,selected_bits=bb,unchanged_outside_hh=True,
                    same_context_target_exact_probability_checks=sameprobchecks),
                score_audit=dict(scalar_sum_checks=checks,max_bits_error=max_error),
                pair_vs_single_gain_bpc=float(np.log2(pp[ti,raw]/pp[single,raw]).sum()/n),
                seconds=time.perf_counter()-started,heldout_new_evidence=False,new_model_trained=False)
    write('RESULT.json',result)
    print(json.dumps({k:result[k] for k in ('total','groups','invariant','score_audit','seconds')},ensure_ascii=False))

if __name__=='__main__':main()
