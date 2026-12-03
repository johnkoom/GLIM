"""Scoped raw replay audit: independent preimages and selector arithmetic.

Snapshot replay uses the main exact snapshot kernel; 24 natural snapshots are
also compared over all 11172 outputs with the original scalar implementation.
This is not independent retraining of the frozen background.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import sys,time,json,hashlib,math,gc
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'output'
sys.path.append(str(ROOT/'_glim_bound_transform_20261021'))
from pipeline import load
from snapshots import SnapshotEngine,FrozenBelief

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()

def direct_preimage(donor,target,anchor,mask):
    if any(target[f]!=anchor[f] for f in range(3) if mask&(1<<f)):return 0.
    index=tuple(slice(None) if mask&(1<<f) else target[f] for f in range(3))
    return float(donor.projections[0][index].sum())

def scalar_feature_indices(source,anchor,kind,seed,book,inverse,permutations):
    if kind=='NO_BIT':return []
    def fields(value):
        i=inverse[value];return i//588,(i//28)%21,i%28
    x=fields(source);a=fields(anchor)
    if kind=='FREE':
        output=[];offset=0
        for f,n in enumerate((19,21,28)):
            for g,m in enumerate((19,21,28)):
                output.append(offset+x[f]*m+a[g]);offset+=n*m
        return output
    if kind=='SHUFFLE':
        p=permutations[seed]
        def perm(v):return book['native58'][int(p[0][v[0]])*588+int(p[1][v[1]])*28+int(p[2][v[2]])]
        difference=perm(x)^perm(a)
    else:difference=source^anchor
    return [bit for bit in range(58) if (difference>>bit)&1]

def independent_prediction(record,model,book,inverse,permutations):
    p=record['p0'].copy()
    if model is None or model['null']:return p
    theta=np.asarray(model['theta']);width=(len(theta)-10)//8
    matrix=theta[8:8+8*width].reshape(width,8);ends=np.r_[record['starts'][1:],len(record['source'])];cache={}
    for group,(start,end) in enumerate(zip(record['starts'],ends)):
        scores=[]
        for row in range(start,end):
            pair=(int(record['source'][row]),int(record['anchor'][row]))
            if pair not in cache:
                ix=scalar_feature_indices(*pair,model['kind'],model['seed'],book,inverse,permutations)
                cache[pair]=matrix[ix].sum(axis=0) if ix else np.zeros(8)
            age=-math.log1p(int(record['age'][row]))
            scores.extend(theta[:8]+cache[pair]+(1+theta[-2])*age)
        scores=np.asarray(scores);weight=np.exp(scores-scores.max());weight/=weight.sum()
        mean=float(weight@record[model['mechanism']][start:end].ravel())
        p[int(record['positions'][group])]=(1-model['lambda'])*record['base'][group]+model['lambda']*mean
    return p

def check_parent_unigram(saved,background):
    counts=Counter()
    for document in background:counts.update([*map(ord,document['text']),0x110000])
    actual,total=saved['parent']['U'][()]
    assert counts==actual and total==sum(counts.values())

def check_p0(c,book,saved,selected,folder):
    reference=FrozenBelief(book,'GLIM',saved,'EXACT_ACTIVE');maximum=0.;events=0
    for d in selected:
        values=reference.codec.encode(d['text']);rows,probability,diagnostic=reference.predict([(d['pageid'],values)])
        with np.load(folder/f'DOC_{d["pageid"]}.npz') as record:
            maximum=max(maximum,float(np.max(abs(np.asarray(probability)-record['p0']))));events+=len(values)
            assert int(record['document_id'])==d['pageid']
            assert np.max(abs(record['base']-record['p0'][record['positions']]),initial=0.)<1e-15
            remaining=np.ones(len(values),dtype=bool);remaining[record['positions']]=False
            assert abs(float(-np.log2(record['p0'][remaining]).sum())-float(record['constant']))<1e-8
    assert maximum<1e-12
    return maximum,events

def check_transport(c,book,saved,selected):
    engine=SnapshotEngine(book,saved);maximum=0.;scalar_error=0.;scalar_snapshots=0;emissions_checked=0
    for doc_index,d in enumerate(selected):
        engine.reset();values=engine.codec.encode(d['text']);group=0;source_row=0;sampled=False
        with np.load(OUT/'DATA_GLIM'/f'DOC_{d["pageid"]}.npz') as z:record={k:z[k].copy() for k in z.files}
        for position,y in enumerate(values):
            current=engine.begin_snapshot();p0,_,h=engine.probability(y)
            if current is not None and doc_index<24 and not sampled:
                sampled=True;scalar_snapshots+=1;read=engine.read_gate();expected=[]
                for value in engine.legal:
                    value=int(value);m=engine.base.parent(engine.parent_state,value)
                    components=[engine.base.route(value,m,s,{}, {'route_lookups':0,'route_cache_hits':0,'route_computations':0}) for s in range(29)]
                    expected.append(read*m[0]+(1-read)*float(engine.state@components))
                scalar_error=max(scalar_error,float(np.max(abs(current.projections[0].ravel()*h-np.asarray(expected)))))
            if current is not None and engine.memory:
                assert int(record['positions'][group])==position and int(record['starts'][group])==source_row
                a=engine.fields(engine.anchor)
                for donor in engine.memory:
                    assert int(record['source'][source_row])==donor.anchor and int(record['anchor'][source_row])==engine.anchor and int(record['age'][source_row])==position-donor.position
                    if engine.codec.han(y):
                        target=engine.fields(y)
                        full=[h*direct_preimage(donor,target,a,m) for m in range(8)]
                        now=[h*direct_preimage(current,target,a,m) for m in range(8)]
                        identity=[h*float(donor.projections[0][target])]*8
                        point=[]
                        if engine.codec.han(donor.observed):
                            original=engine.fields(donor.observed)
                            for mask in range(8):point.append(h*float(tuple(a[f] if mask&(1<<f) else original[f] for f in range(3))==target))
                        else:point=full
                    else:full=now=identity=point=[p0]*8
                    for name,expected in zip(('full','current','identity','point_with_predictive_fallback'),(full,now,identity,point)):
                        maximum=max(maximum,float(np.max(abs(record[name][source_row]-expected))));emissions_checked+=8
                    source_row+=1
                group+=1
            engine.observe(y)
        assert group==len(record['base']) and source_row==len(record['source'])
    assert maximum<1e-12 and scalar_error<1e-12
    return {'maximum_emission_error':maximum,'emissions_checked':emissions_checked,'full_scalar_snapshots':scalar_snapshots,'full_scalar_outputs':11172*scalar_snapshots,'maximum_full_scalar_error':scalar_error,'snapshot_kernel_reused_for_full_replay':True}

def main():
    start=time.perf_counter();c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8-sig'));book=json.loads(Path(c['codec']).read_text(encoding='utf-8'))
    watch=json.loads((OUT/'WATCH.json').read_text(encoding='utf-8-sig'));assert watch['status']=='COMPLETE'
    assert all(sha(HERE/name)==digest for name,digest in c['sources'].items())
    assert all(sha(path)==digest for path,digest in c['inputs'].items())
    docs=[json.loads(line) for line in Path(c['documents']).read_text(encoding='utf-8').splitlines()];by_id={d['pageid']:d for d in docs}
    p0_max=0.;p0_events=0
    for seed in c['seeds']:
        seen=[]
        for index,held in enumerate(c['folds'][str(seed)]):
            background=[i for row in c['folds'][str(seed)] for i in row if i not in held];assert len(background)==96 and len(held)==32 and not set(background)&set(held)
            saved=load(c['meta_priors'][f'{seed}_{index}']);check_parent_unigram(saved,[by_id[i] for i in background])
            folder=OUT/f'META_{seed}_{index}';meta=json.loads((folder/'RESULT.json').read_text(encoding='utf-8-sig'));assert meta['held_ids']==held and meta['background_ids']==background
            for entry in meta['manifest']:assert sha(folder/entry['file'])==entry['sha256']
            error,events=check_p0(c,book,saved,[by_id[i] for i in held],folder);p0_max=max(p0_max,error);p0_events+=events;seen.extend(held)
            del saved;gc.collect()
        assert len(set(seen))==128
    selected=[d for d in docs if d['partition']!='TRAIN'];saved=load(c['final_prior']);check_parent_unigram(saved,[d for d in docs if d['partition']=='TRAIN'])
    error,events=check_p0(c,book,saved,selected,OUT/'DATA_GLIM');p0_max=max(p0_max,error);p0_events+=events
    transport=check_transport(c,book,saved,selected);del saved;gc.collect()
    inverse={int(code):i for i,code in enumerate(book['native58'])};permutations={}
    for seed in c['seeds']:
        rng=np.random.default_rng(seed);permutations[seed]=[rng.permutation(n) for n in (19,21,28)]
    predictor_error=0.;bits_error=0.;probability_checks=0;codec_probability_error=0.;results={}
    for name,codec in c['evaluation_order']:
        folder=OUT/f'EVAL_{name}_{codec}';result=json.loads((folder/'RESULT.json').read_text(encoding='utf-8-sig'));saved_probability=np.load(folder/'PROBABILITIES.npy')
        assert sha(folder/'PROBABILITIES.npy')==result['probabilities_sha256'];model=None
        if codec!='GLIM':
            canonical_probability=np.load(OUT/f'EVAL_{name}_GLIM/PROBABILITIES.npy')
            codec_probability_error=max(codec_probability_error,float(np.max(abs(saved_probability-canonical_probability))))
        if name!='FROZEN':
            fit_folder=OUT/f'FIT_{name}';fit=json.loads((fit_folder/'RESULT.json').read_text(encoding='utf-8-sig'));assert sha(fit_folder/'MODEL.json')==fit['model_sha256']
            model=json.loads((fit_folder/'MODEL.json').read_text(encoding='utf-8-sig'));lam=0. if model['null'] else 1/(1+math.exp(-model['theta'][-1]));assert abs(lam-model['lambda'])<1e-15
        cursor=0
        for d,row in zip(selected,result['rows']):
            with np.load(OUT/f'DATA_{codec}'/f'DOC_{d["pageid"]}.npz') as z:record={k:z[k].copy() for k in z.files}
            with np.load(OUT/'DATA_GLIM'/f'DOC_{d["pageid"]}.npz') as z:
                for key in ('source','anchor','age','starts','positions','document_id'):
                    assert np.array_equal(record[key],z[key])
                for key in ('base','constant','p0','full','current','identity','point_with_predictive_fallback'):
                    assert np.max(abs(record[key]-z[key]),initial=0.)<1e-12
            assert np.max(abs(record['base']-record['p0'][record['positions']]),initial=0.)<1e-15
            prediction=independent_prediction(record,model,book,inverse,permutations);n=len(prediction)
            predictor_error=max(predictor_error,float(np.max(abs(prediction-saved_probability[cursor:cursor+n]))));cursor+=n;probability_checks+=n
            assert row['id']==d['pageid'] and row['events']==n
            bits_error=max(bits_error,abs(float(-np.log2(prediction).sum())-row['bits']))
        assert cursor==result['events']==106147
        assert abs(sum(r['bits'] for r in result['rows'])-result['bits'])<1e-8
        results[f'{name}_{codec}']=result
    assert predictor_error<1e-12 and bits_error<1e-8 and codec_probability_error<1e-12
    comparisons={};passed=True;events=np.asarray([r['events'] for r in results['FROZEN_GLIM']['rows']]);rng=np.random.default_rng(2026102101);indices=rng.integers(0,len(events),size=(1000,len(events)))
    controls=['FROZEN',*[n for n in c['names'] if not n.startswith('NATIVE_')]]
    for seed in c['seeds']:
        candidate=results[f'NATIVE_{seed}_GLIM'];bits=np.asarray([r['bits'] for r in candidate['rows']]);comparisons[str(seed)]={}
        for name in controls:
            difference=np.asarray([r['bits'] for r in results[f'{name}_GLIM']['rows']])-bits;gain=float(difference.sum()/events.sum());samples=difference[indices].sum(axis=1)/events[indices].sum(axis=1);low,high=map(float,np.quantile(samples,[.025,.975]));gate=gain>=c['quality_gain_bpc'] and low>0;passed&=gate
            comparisons[str(seed)][name]={'gain_bpc':gain,'paired95':[low,high],'pass':bool(gate)}
    result={'status':'PASS_SCOPED_RAW_REPLAY_AUDIT','development_quality_gate':bool(passed),'comparisons':comparisons,'original_p0_max_error':p0_max,'original_p0_events':p0_events,'transport':transport,'independent_selector_probability_error':predictor_error,'independent_selector_bits_error':bits_error,'native_three_codec_probability_error':codec_probability_error,'final_probability_checks':probability_checks,'independence_scope':'original scalar p0 full, original scalar fullHan on24 snapshots, direct preimage all final emissions using main snapshot replay, independent scalar selector all final predictions; no independent background retraining','cpu_self_seconds':time.process_time(),'wall_seconds':time.perf_counter()-start}
    with (OUT/'AUDIT_RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'status':result['status'],'development_quality_gate':bool(passed),'wall_seconds':result['wall_seconds']}))
if __name__=='__main__':main()
