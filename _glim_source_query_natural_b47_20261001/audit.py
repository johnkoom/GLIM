import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,itertools,time,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
s=importlib.util.spec_from_file_location('b42_independent',ROOT/'_glim_joint_forks_b42_20261001/audit.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a);ref=a.ref
NAMES=('ROOT','SOURCE_FREE2','QUERY_FREE2','CURRENT','TRUE','SHUFFLE','TOKEN','JAMO','TRUE_FREE4')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def prefixes(data,meta):
    records=[json.loads(x) for x in (ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl').read_text(encoding='utf8').splitlines()];lookup={};row=0
    for doc in records:
        text='\n'.join(doc['forms'])
        for offset in range(len(text)+1):
            length=int(data['q'][row])
            if length>=0:
                word=text[offset-length:offset];assert len(word)==length and all('가'<=ch<='힣' for ch in word);uid=int(data['u'][row])
                if uid in lookup:assert lookup[uid]==word
                else:lookup[uid]=word
            row+=1
    assert row==len(data['q']) and len(lookup)==meta['prefixes'];return [lookup[i] for i in range(len(lookup))]

def view(data,rows,words,queries,books,variant):
    X,definitions=ref.prior.independent_features(data,rows,words,variant,books);source={};valid={};defs=[];lens=np.asarray([len(w) for w in words])
    for who in (('B',) if variant=='CURRENT' else ('B','A')):
        for kind in ('FIRST','LAST','INNER2'):
            role=who+'.'+kind;ix=[i for i,d in enumerate(definitions) if d[0]==role];source[role]=X[:,ix];ids=data[who.lower()][rows].astype(np.int64);valid[role]=lens[ids]>=(3 if kind=='INNER2' else 1);defs.extend((role,bit) for bit in range(len(ix)))
    key=variant if variant in books else 'TRUE';width=68 if key=='JAMO' else 58;query={}
    for kind in ('FIRST','LAST'):
        strings=[]
        for word in queries:
            strings.append(books[key][ord(word[0 if kind=='FIRST' else -1])-0xac00] if word else '0'*width)
        matrix=np.asarray([[int(value[-1-bit]) for bit in range(width)] for value in strings],dtype=np.uint8);query[kind]=matrix[data['u'][rows].astype(np.int64)]
    return source,valid,query,defs

def register(name,defs):
    if name=='ROOT':return [('ROOT',0,'NONE')]
    if name=='SOURCE_FREE2':return [(r,b,'NONE') for r,b in defs]
    if name=='QUERY_FREE2':return [('NONE',i,k) for k in ('FIRST','LAST') for i in range(58)]
    return [(r,b,k) for r,b in defs for k in ('FIRST','LAST')]

def labels(name,p,v):
    S,valid,U,_=v;role,bit,kind=p
    if name=='ROOT':return np.zeros(len(next(iter(S.values()))),dtype=np.uint8)
    if name=='QUERY_FREE2':return U[kind][:,bit]
    if name=='SOURCE_FREE2':return np.where(valid[role],S[role][:,bit],2).astype(np.uint8)
    # Reverse group order relative to main, then permute results after summing.
    return np.where(valid[role],2*U[kind][:,bit]+S[role][:,bit],4).astype(np.uint8)

def moments(R,c,coupled):
    N=[];G=[];H=[]
    for e in R['info']:
        labels=c[e['rows']];counts=np.bincount(labels,minlength=5);observed=np.bincount(labels,weights=e['t'],minlength=5);b=np.bincount(labels,weights=e['b'],minlength=5);sq=np.bincount(labels,weights=e['b']**2,minlength=5);N.append(counts);G.append(observed-b);H.append(b-sq)
    arrays=[np.asarray(x).T for x in (N,G,H)]
    if coupled:arrays=[x[[0,2,1,3,4]] for x in arrays]
    return arrays

def coeff(name,N,G,H):
    Q=N.shape[1];theta=np.zeros((5,Q))
    if name=='ROOT':theta[0]=np.minimum(1,np.maximum(-1,G[0]/(1+H[0])));return np.ones(Q,dtype=bool),theta
    if name in ('SOURCE_FREE2','QUERY_FREE2'):
        ok=np.minimum(N[0],N[1])>=512;theta[:2]=np.minimum(1,np.maximum(-1,G[:2]/(1+H[:2])));return ok,theta
    a=N[:4];ok=np.min(np.asarray([a[0]+a[1],a[2]+a[3],a[0]+a[2],a[1]+a[3],a[0]+a[3],a[1]+a[2]]),axis=0)>=512;ok&=np.all((a>=512)|(a==0),axis=0)
    if name=='TRUE_FREE4':theta[:4]=np.minimum(1,np.maximum(-1,G[:4]/(1+H[:4])))
    else:
        v=np.minimum(1,np.maximum(-1,(G[0]+G[3]-G[1]-G[2])/(1+np.sum(H[:4],axis=0))));theta[0]=theta[3]=v;theta[1]=theta[2]=-v
    return ok,theta

def penalty(name,k,M,N,Q):
    D=4*k if name=='TRUE_FREE4' else 2*k if name in ('SOURCE_FREE2','QUERY_FREE2') else k
    bits=1+math.log2(Q) if k==1 else 1+math.log2(Q-1)+math.log2(Q*(Q-1)/2)
    return 1+4+math.log2(M)+bits+max(D*math.log2(3)+math.log2(N),D*math.log2(N)/2)+1

def verify(name,F,V,R,RV,saved):
    path=HERE/saved['archive'];assert sha(path)==saved['sha256'] and path.stat().st_size==saved['archive_bytes'];arc=np.load(path,allow_pickle=False);predicates=register(name,F[3]);Q=len(R['info']);subsets=[(j,) for j in range(Q)]+list(itertools.combinations(range(Q),2));M=len(predicates);scores=np.full((M,len(subsets)),np.nan);coupled=name not in ('ROOT','SOURCE_FREE2','QUERY_FREE2');assert saved['predicates']==[list(p) for p in predicates] and M==saved['candidate_count'];single=joint=0
    for ci,p in enumerate(predicates):
        N,G,H=moments(R,labels(name,p,F),coupled);ok,theta=coeff(name,N,G,H)
        for key,actual in (('N',N),('G',G),('H',H),('theta',theta)):
            assert np.allclose(arc[key][ci],actual,atol=1e-7 if key!='theta' else 1e-10,rtol=0),(name,ci,key)
        assert np.array_equal(arc['eligible'][ci],ok);group=labels(name,p,V)
        if coupled:group=np.asarray([0,2,1,3,4],dtype=np.uint8)[group]
        gains=np.full(Q,np.nan)
        for j in np.flatnonzero(ok):
            e=RV['info'][j];v=theta[group[e['rows']],j];gains[j]=float(np.sum(e['t']*v-np.log((1-e['b'])+e['b']*np.exp(v)))/math.log(2))
        assert np.allclose(gains,arc['gain'][ci],atol=1e-6,rtol=0,equal_nan=True)
        for si,js in enumerate(subsets):
            if all(ok[j] for j in js):scores[ci,si]=sum(gains[j] for j in js)-penalty(name,len(js),M,R['n'],Q)
    assert np.array_equal(np.isnan(scores),np.isnan(arc['score'])) and np.allclose(scores,arc['score'],atol=1e-6,rtol=0,equal_nan=True);single=int(np.isfinite(scores[:,:Q]).sum());joint=int(np.isfinite(scores[:,Q:]).sum());assert single==saved['eligible_single'] and joint==saved['eligible_joint'] and single+joint==saved['exact_select_rules']
    finite=np.flatnonzero(np.isfinite(scores));best=saved['best_raw']
    if len(finite):
        ci,si=best['candidate_index'],best['subset_index'];js=subsets[si];assert best['predicate']==list(predicates[ci]) and best['queries']==list(js);assert abs(best['score_bits']-scores[ci,si])<1e-6 and abs(best['score_bits']-np.nanmax(scores))<1e-6;assert abs(best['cost_bits']-penalty(name,len(js),M,R['n'],Q))<1e-10 and abs(best['gain_bits']-arc['gain'][ci,list(js)].sum())<1e-6;assert np.allclose(best['theta'],arc['theta'][ci,:,list(js)].T,atol=1e-10,rtol=0)
        assert saved['selected']==(best if best['score_bits']>1e-9 else None)
    else:assert best is None and saved['selected'] is None
    return dict(predicates=M,single=single,joint=joint,all_fixed_coefficients_and_SELECT=True)

def main():
    start=time.perf_counter();lock=json.loads((HERE/'LOCK.json').read_text());assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((HERE/'RESULT.json').read_text());prior=json.loads((ROOT/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());assert r['original_model_sha256']==sha(ROOT/'_glim_joint_forks_b42_20261001/MODEL.json') and r['original_result_sha256']==sha(ROOT/'_glim_joint_forks_b42_20261001/RESULT.json')
    data,words,meta=ref.ref.reconstruct();assert meta==r['metadata']==prior['metadata'];queries=prefixes(data,meta);assert sha(HERE/'PREFIXES.json')==r['prefix_archive_sha256'] and queries==json.loads((HERE/'PREFIXES.json').read_text());books=ref.ref.books();codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False);nodes,rank=codec['nodes'],codec['rank'];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prior['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];assert len(ta)==r['fit_active']==67390 and len(va)==r['select_active']==17785
    tables=ref.reference.build(data,tr);arc=np.load(ROOT/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(counts,totals) in tables.items():ref.ref.verify_table(counts,arc,name)
    project=ref.projections(tables,nodes,prior['output_pool'],rank);R=ref.relations(data,ta,project,nodes,prior['output_pool'],rank);V=ref.relations(data,va,project,nodes,prior['output_pool'],rank);summaries={};peak_views=0
    for name in NAMES:
        variant=name if name in books or name=='CURRENT' else 'TRUE';F=view(data,ta,words,queries,books,variant);VV=view(data,va,words,queries,books,variant);assert [list(d) for d in F[3]]==r['definitions'][name];peak_views=max(peak_views,sum(v.nbytes for view_ in (F,VV) for part in view_[:3] for v in part.values()));summaries[name]=verify(name,F,VV,R,V,r['scans'][name]);del F,VV
        print(json.dumps(dict(verified=name,elapsed=time.perf_counter()-start)),flush=True)
    # Equality of shared B predicates proves CURRENT/TRUE input/control mapping.
    current=r['scans']['CURRENT'];truth=r['scans']['TRUE'];mapping={tuple(p):i for i,p in enumerate(truth['predicates'])};cu=np.load(HERE/current['archive'],allow_pickle=False);tu=np.load(HERE/truth['archive'],allow_pickle=False)
    for i,p in enumerate(current['predicates']):
        j=mapping[tuple(p)]
        for key in ('N','G','H','theta','eligible','gain'):assert np.allclose(cu[key][i],tu[key][j],atol=1e-7,rtol=0,equal_nan=True)
    costs=r['costs'];assert costs['peak_input_view_arrays_bytes']==peak_views;assert costs['prefix_text_utf8_payload_bytes']==sum(len(p.encode('utf8')) for p in queries);assert costs['prefix_archive_bytes']==(HERE/'PREFIXES.json').stat().st_size;assert costs['scan_archives_bytes']==sum(s['archive_bytes'] for s in r['scans'].values());assert costs['parent_arrays_bytes']==sum(16*(len(tables[n][0])+len(tables[n][1])) for n in ('U','c1','c2','u','RECENT'))
    for name in books:
        width=68 if name=='JAMO' else 58;assert costs['codebook_integer_payload_bytes'][name]==11172*math.ceil(width/8)
        for key,values in (('word_state_payload_bytes',words),('prefix_state_payload_bytes',queries)):assert costs[key][name]==sum(4+math.ceil(len(w)*width/8) for w in values)
    assert r['status']==('NATURAL_FIXED_RULE_SIGNAL_EXPLORATORY' if truth['selected'] is not None else 'NO_GAIN_IN_SCOPE');out=dict(status='PASS',independent_Counter_parent_string_source_and_query=True,all_fixed_eligible_rules=True,proofs=summaries,CURRENT_TRUE_shared=348,original_model_result_unchanged=True,result_sha256=sha(HERE/'RESULT.json'),elapsed_seconds=time.perf_counter()-start);(HERE/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
