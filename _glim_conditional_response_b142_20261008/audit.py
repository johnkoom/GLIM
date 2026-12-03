"""Independent Unicode replay, offsets, selection, gradients, and legal output."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import reference as r
H=Path(__file__).resolve().parent;ROOT=H.parent;start=time.perf_counter()
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256']
for n,v in load(H/'MODEL_FREEZE.json')['files'].items():assert sha(H/n)==v
book=load(ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json');codes=book['native58']
for i,value in enumerate(codes):
    cc,vv,tt=i//588,(i//28)%21,i%28
    assert value==((book['cho_values'][cc]<<37)|(book['jung_values'][vv]<<23)|book['jong_values'][tt])
    assert book['legal_fields'][i]==[cc,vv,tt]
docs,raw,perdoc,ss,sx=r.build()
with np.load(H/'TRAIN.npz',allow_pickle=False) as ar:meta=ar['meta'];p0=ar['p0'];pairs=ar['pairs']
events=[];offsets=[]
for d in sorted(r.A):
    s=(r.START,r.START,'',())
    for pos,value in enumerate(docs[d]):
        if r.available(s) and r.han(value):
            events.append([d,pos,s[1],ord(s[3][-1][-1]),r.fields(value)[0]])
            offsets.append(r.offsets(raw,perdoc[d],ss,sx[d],s))
        s=r.advance(s,value)
assert np.array_equal(meta,np.asarray(events))
offset_error=float(np.max(np.abs(p0-np.array(offsets))));assert offset_error<1e-13
group=defaultdict(list)
for i,e in enumerate(events):group[e[0],e[2]].append(i)
expected=np.array([[ix[k],ix[k+1]] for key,ix in sorted(group.items()) for k in range(0,len(ix)-1,2)])
assert np.array_equal(pairs,expected)
prep=load(H/'PREP.json');assert prep['parent_exclusion']=={str(d):sorted(r.A-{d}) for d in r.A}
assert prep['train_sha256']==sha(H/'TRAIN.npz') and sum(map(len,docs.values()))==20694
del offsets,perdoc,sx
# Reconstruct frozen baseline counts, converting canonical word addresses to Unicode keys.
inv={value:chr(44032+i) for i,value in enumerate(codes)}
def decode_word(a):return ''.join(inv[x] if tag=='G' else chr(x) for tag,x in a)
parent=load(ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json')
for name,rows in parent.items():
    assert len(rows)==len(raw[name])
    for key,hist,N in rows:
        k=decode_word(key) if name=='u' else tuple(decode_word(v) for v in key) if name=='RECENT' else tuple(key)
        counts,total,nh,C,CV=raw[name][k]
        assert dict(hist)==counts and N==total
del parent
old=load(ROOT/'_glim_conditional_fields_b114_20261006'/'MODEL.json')['TRUE']
for key,hist in old:
    t=book['jong_values'].index(key);assert dict(hist)==ss[t][0]
del old
rep={'TRUE':np.asarray(codes,dtype=np.uint64),'SHUFFLE':np.asarray(codes,dtype=np.uint64)[np.random.default_rng(20261008).permutation(11172)]}
rep['JAMO']=np.array([(i//588)*1024+((i//28)%21)*32+i%28 for i in range(11172)],dtype=np.uint64)
def features(model):
    vals=rep[model['representation']]
    z=((vals[meta[:,2]-44032]>>model['source_bit'])&1).astype(int)
    q=((vals[meta[:,3]-44032]>>model['context_bit'])&1).astype(int)
    if model['family']=='CONTEXT_ONLY':z[:]=0
    return z,q
def unique_input_bits(a):
    result=[];seen=set()
    for bit in range(a.shape[1]):
        v=tuple(map(int,a[:,bit]));complement=tuple(1-x for x in v)
        if len(set(v))<2:continue
        signature=min(v,complement)
        if signature not in seen:seen.add(signature);result.append(bit)
    return result
all_rows={};expected_pools={}
for name,values in rep.items():
    width=15 if name=='JAMO' else 58
    z=np.array([[(int(values[e[2]-44032])>>b)&1 for b in range(width)] for e in events],dtype=np.int8)
    q=np.array([[(int(values[e[3]-44032])>>b)&1 for b in range(width)] for e in events],dtype=np.int8)
    all_rows[name]=(z,q);pool=[]
    for sb in unique_input_bits(z):
        for cb in unique_input_bits(q):
            change=q[pairs[:,0],cb]!=q[pairs[:,1],cb];src=z[pairs[:,0],sb]
            count=[int(np.count_nonzero(change&(src==v))) for v in (0,1)]
            if min(count):pool.append({'source_bit':sb,'context_bit':cb,'input_changed_pairs':count})
    expected_pools[name]=sorted(pool,key=lambda a:(-min(a['input_changed_pairs']),-sum(a['input_changed_pairs']),a['source_bit'],a['context_bit']))[:8]
def components(z,q,y,G):
    all_components=[];projection=np.zeros((G*19,G*19))
    for g in range(G):
        adjacency={k:set() for k in range(19)}
        for i,j in pairs:
            if z[i]==g and q[i]!=q[j] and y[i]!=y[j]:
                adjacency[int(y[i])].add(int(y[j]));adjacency[int(y[j])].add(int(y[i]))
        remaining=set(range(19));out=[]
        while remaining:
            visited=set();todo=[min(remaining)]
            while todo:
                a=todo.pop()
                if a not in visited:visited.add(a);todo.extend(adjacency[a]-visited)
            remaining-=visited;ix=np.array(sorted(visited));out.append(ix.tolist())
            ix=ix+19*g;projection[np.ix_(ix,ix)]=np.eye(len(ix))-np.ones((len(ix),len(ix)))/len(ix)
        all_components.append(out)
    return all_components,projection
discovery=load(H/'DISCOVERY.json');models=load(H/'MODEL.json');y=meta[:,4];gradient_error=0.;objective_error=0.;model_count=0
assert discovery['pools']==expected_pools
assert models['arms']==['FIXED','CONDITIONAL_TRUE','CONDITIONAL_SHUFFLE','CONDITIONAL_JAMO','CONTEXT_ONLY','SOURCE_ONLY','ADDITIVE','RAW_LIKELIHOOD']
assert set(discovery['models'])==set(models['arms'][1:])==set(models['selected'])
zt,qt=all_rows['TRUE']
expected_source=sorted(unique_input_bits(zt),key=lambda b:(-min(int(zt[:,b].sum()),len(zt)-int(zt[:,b].sum())),b))[:8]
expected_context=sorted(unique_input_bits(qt),key=lambda b:(-int(np.count_nonzero(qt[pairs[:,0],b]!=qt[pairs[:,1],b])),b))[:8]
for family,candidates in discovery['models'].items():
    expected_conditions=[(b,0) for b in expected_source] if family=='SOURCE_ONLY' else [(0,b) for b in expected_context] if family=='CONTEXT_ONLY' else [(a['source_bit'],a['context_bit']) for a in expected_pools[family.split('_')[-1] if family.startswith('CONDITIONAL_') else 'TRUE']]
    assert [(a['source_bit'],a['context_bit']) for a in candidates]==expected_conditions
    for model in candidates:
        z,q=features(model);w=np.asarray(model['coefficient']);G=len(w);v=w.ravel()
        comp,projection=components(z,q,y,G)
        assert comp==model['graph_components']
        assert [19-len(cs) for cs in comp]==model['graph_ranks']
        if family.startswith('CONDITIONAL_') or family=='CONTEXT_ONLY':
            ii,jj=pairs.T;keep=y[ii]!=y[jj];i=ii[keep];j=jj[keep]
            cc,dd=y[i],y[j];gr=z[i];x=q[i]-q[j]
            b=np.log(p0[i,cc])+np.log(p0[j,dd])-np.log(p0[i,dd])-np.log(p0[j,cc])
            t=b+x*(w[gr,cc]-w[gr,dd]);val=float(np.logaddexp(0,-t).sum()+2*(v@v))
            gradient=(4*w).copy();a=x/(1+np.exp(np.clip(t,-700,700)))
            np.add.at(gradient,(gr,cc),-a);np.add.at(gradient,(gr,dd),a)
            assert model['conditional_info']['full_pairs']==len(pairs)
            for group_components,coeff in zip(comp,w):
                for block in group_components:assert abs(float(coeff[block].sum()))<1e-7
        else:
            if family=='SOURCE_ONLY':X=np.column_stack((1-z,z));projection=np.eye(38)
            elif family=='ADDITIVE':X=np.column_stack((z-.5,q-.5));projection=np.eye(38)
            else:X=np.column_stack(((1-z)*(q-.5),z*(q-.5)))
            logits=np.log(p0)+X@w;m=logits.max(axis=1);ex=np.exp(logits-m[:,None]);ps=ex/ex.sum(axis=1)[:,None]
            val=float((m+np.log(ex.sum(axis=1))-logits[np.arange(len(y)),y]).sum()+2*(v@v))
            gradient=(projection@(X.T@(ps-np.eye(19)[y])).ravel()+4*v).reshape(G,19)
        assert model['applied_projection_rank']==int(round(np.trace(projection)))
        objective_error=max(objective_error,abs(val-model['objective']));assert abs(val-model['objective'])<1e-8
        gradient_error=max(gradient_error,float(np.max(np.abs(gradient))));assert np.max(np.abs(gradient))<=1e-5
        assert model['hessian_min']>=4-1e-7
        model_count+=1
    chosen=min(candidates,key=lambda x:(round(x['objective'],9),x['source_bit'],x['context_bit']))
    assert chosen==models['selected'][family]
assert model_count==discovery['fits']<=56
def output_shifts(source,context):
    values=[]
    for name in models['arms'][1:]:
        model=models['selected'][name];rs=rep[model['representation']]
        z=(int(rs[source-44032])>>model['source_bit'])&1;q=(int(rs[context-44032])>>model['context_bit'])&1
        w=np.asarray(model['coefficient'])
        a=(q-.5)*w[0] if name=='CONTEXT_ONLY' else w[z] if name=='SOURCE_ONLY' else (z-.5)*w[0]+(q-.5)*w[1] if name=='ADDITIVE' else (q-.5)*w[z]
        values.append(a)
    return values
with np.load(H/'PREDICTIONS.npz',allow_pickle=False) as ar:predictions=ar['probability'];pred_meta=ar['meta']
actual=[];record=[];histories=[];words=set()
for ys in docs.values():
    word=''
    for value in ys:
        if value==r.EOS or chr(value).isspace():words.add(word);word=''
        else:word+=chr(value)
for d,ys in r.documents(r.B).items():
    word='';begin=0;word_at={}
    for pos,value in enumerate(ys):
        if value==r.EOS or chr(value).isspace():
            for k in range(begin,pos+1):word_at[k]=word
            word='';begin=pos+1
        else:word+=chr(value)
    s=(r.START,r.START,'',())
    for pos,value in enumerate(ys):
        base,structured,pc=r.structured(raw,ss,s,value);ps=[.5*(base+structured)]*len(models['arms'])
        enabled=r.available(s) and r.han(value)
        if enabled:
            cc=r.fields(value)[0]
            for k,a in enumerate(output_shifts(s[1],ord(s[3][-1][-1])),1):
                scale=np.exp(a-a.max());ps[k]=.5*base+.5*structured*scale[cc]/float(pc@scale)
            if len(histories)<2:histories.append(s)
        actual.append(ps);record.append([d,pos,value,int(enabled),int(word_at[pos] not in words)])
        s=r.advance(s,value)
actual=np.asarray(actual);record=np.asarray(record)
assert np.array_equal(record,pred_meta)
log_error=float(np.max(np.abs(np.log2(actual)-np.log2(predictions))));assert log_error<1e-11
assert len(actual)==24040 and np.all(actual>0) and np.all(actual<=1)
cost=load(H/'COST.json');primary=models['selected']['CONDITIONAL_TRUE']
assert load(H/'DEPLOYMENT_TRUE.json')==primary and cost['stored_primary_reload_exact']
assert cost['primary_additional_deployment_bytes']==(H/'DEPLOYMENT_TRUE.json').stat().st_size
for row in cost['common_cached_baseline_files']:assert Path(row['path']).stat().st_size==row['bytes'] and sha(row['path'])==row['sha256']
assert cost['equivalent_queries']==int(record[:,3].sum()) and cost['equivalent_probability_max_error']<1e-15
for i in range(11172):
    jamo=(i//588)*1024+((i//28)%21)*32+i%28
    for bit in (primary['source_bit'],primary['context_bit']):
        v=(book['jong_values'][jamo&31]>>bit)&1 if bit<23 else (book['jung_values'][(jamo>>5)&31]>>(bit-23))&1 if bit<37 else (book['cho_values'][jamo>>10]>>(bit-37))&1
        assert v==((codes[i]>>bit)&1)
han_mass_error=0.;zero_delta_error=0.
for s in histories:
    sums=np.zeros(len(models['arms']));minimum=1.
    shifts=output_shifts(s[1],ord(s[3][-1][-1]));scales=[np.exp(a-a.max()) for a in shifts]
    _,mh,mc,_=r.prior(raw,s,44032)
    for value in range(44032,55204):
        base,structured,pc=r.structured(raw,ss,s,value);cc=r.fields(value)[0]
        ps=[.5*(base+structured)]+[.5*base+.5*structured*a[cc]/float(pc@a) for a in scales]
        sums+=ps;minimum=min(minimum,*ps)
        zero_delta_error=max(zero_delta_error,abs((.5*base+.5*structured*(1/float(pc.sum())))-ps[0]))
    han_mass_error=max(han_mass_error,float(np.max(np.abs(sums-mh))));assert minimum>0
assert han_mass_error<1e-11 and zero_delta_error<1e-12
loss=-np.log2(actual);total=loss.sum(axis=0);ids=sorted(r.B)
bydoc=np.array([loss[record[:,0]==d].sum(axis=0) for d in ids]);result=load(H/'RESULT.json')
assert np.max(np.abs(total-np.asarray(result['bits'])))<1e-8
primary=models['arms'].index('CONDITIONAL_TRUE');refs=[k for k in range(len(models['arms'])) if k!=primary]
bootstrap=bydoc[np.random.default_rng(20261008).integers(0,13,(2000,13))].sum(axis=1)
ci=np.quantile(bootstrap[:,refs].min(axis=1)-bootstrap[:,primary],[.025,.975])
assert np.max(np.abs(ci-np.asarray(result['strongest_doc_ci'])))<1e-8
gate=all((total[k]-total[primary])/24040>=.002 for k in refs) and ci[0]>0
assert bool(gate)==result['quality_gate']
for mask,name in [(record[:,4]==1,'new_input_word'),(record[:,3]==1,'response_active')]:
    assert int(mask.sum())==result['groups'][name]['symbols']
    assert np.max(np.abs(loss[mask].sum(axis=0)-result['groups'][name]['bits']))<1e-8
for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256']
for n,v in load(H/'MODEL_FREEZE.json')['files'].items():assert sha(H/n)==v
out={'verdict':'PASS_INDEPENDENT_UNICODE_COMPUTATION','offset_max_error':offset_error,'prediction_log2_max_error':log_error,
  'objective_max_error':objective_error,'gradient_max':gradient_error,'Han_mass_max_error':han_mass_error,
  'zero_delta_max_error':zero_delta_error,'dense_histories':len(histories),'dense_han_values':len(histories)*11172,
  'models_checked':model_count,'raw_symbols_checked':len(actual),'fits_repeated':0,'new_document_claim':False,
  'seconds_internal':time.perf_counter()-start}
p=H/'AUDIT.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
