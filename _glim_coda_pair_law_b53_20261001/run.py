import core,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;o=core.old

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=o.dataset();assert meta==prior['metadata'];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prior['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];arc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False);tables={}
    for name in ('U','c1','c2','u','RECENT','PAIR'):
        t=o.Table.__new__(o.Table)
        for k in ('address','total','key','count'):setattr(t,k,arc[name+'_'+k])
        tables[name]=t
    books=o.codebooks();book=np.asarray(books['TRUE'],dtype=np.uint64);expected=np.arange(11172)%28!=0;assert np.array_equal((book&np.uint64((1<<23)-1))!=0,expected);assert all(bool((x>>40)&1)==(not c) for x,c in zip(books['JAMO'],expected));phi,valid=core.source(data,ta,book);vp,vvalid=core.source(data,va,book);targets=[v for p in core.PAIRS for v in p];pairwords=book[np.asarray(targets)-0xac00];assert len(set(map(int,pairwords)))==8
    predictions=o.base_predictions(data,vr,tables);base_bpc={n:float((-np.log2(p)).mean()) for n,p in predictions.items()};entries=[];archive={};costs={name:core.charge(4 if name.endswith('FREE4') else 1) for name in core.NAMES}
    for parent in ('BASE','RECENT','PAIR'):
        pf=core.probabilities(data,ta,tables,targets,parent);pv=core.probabilities(data,va,tables,targets,parent);archive[parent+'_fit_pairs']=pf;archive[parent+'_select_pairs']=pv;E=core.events(data,ta,pf,phi,valid);V=core.events(data,va,pv,vp,vvalid)
        for name in core.NAMES:
            root=name.startswith('ROOT');free=name.endswith('FREE4');sup=core.support(E,root,free);entry=dict(parent=parent,name=name,support=sup,cost_bits=costs[name])
            if sup['eligible']:
                coef,mom=core.learn(core.groups(E,root,free));Gv=core.groups(V,root,free);gain=sum(core.scalar(b,t,f,v) for (b,t,f,doc),v in zip(Gv,coef));cap=core.capacity(Gv);upper=sum(e['upper_bits'] for e in cap);opt=core.oracle(Gv) if upper>=costs[name] else None;entry.update(coefficients=coef,moments=mom,select_gain_bits=gain,select_whole_bpc=base_bpc[parent]-gain/len(vr),net_bits=gain-costs[name],capacity=cap,capacity_upper_bits=upper,oracle=opt,net_upper_bits=(sum(x['tangent_upper_bits'] for x in opt) if opt is not None else upper)-costs[name],full_cost_positive=gain>costs[name]+1e-9)
            else:entry.update(coefficients=None,select_gain_bits=None,full_cost_positive=False)
            entries.append(entry)
    for e in entries:
        rootname=e['name'].replace('TRUE','ROOT');r=next(x for x in entries if x['parent']==e['parent'] and x['name']==rootname);e['source_extra_gain_bits']=None if e['select_gain_bits'] is None or r['select_gain_bits'] is None else e['select_gain_bits']-r['select_gain_bits'];e['selected']=bool(e['name'].startswith('TRUE') and e['full_cost_positive'] and e['source_extra_gain_bits']>1e-9)
    # Fixed actual-context full Read, including inactive and invalid source; forced laws and each actual trained law.
    examples=[]
    for mask in (vvalid&(vp==1),vvalid&(vp==-1),data['q'][va]==0):examples.append(int(va[np.flatnonzero(mask)[0]]))
    nonactive=vr[(data['q'][vr]<0)&((data['c1'][vr]<0xac00)|(data['c1'][vr]>0xd7a3))];examples.append(int(nonactive[0]));checks=[];ys=np.arange(0xac00,0xd7a4,dtype=np.uint64)
    for ci,row in enumerate(examples):
        f,ok=core.source(data,np.asarray([row]),book);p=core.probabilities(data,np.asarray([row]),tables,ys,'RECENT')[0];archive['dense_parent_'+str(ci)]=p;nonhan=core.probabilities(data,np.asarray([row]),tables,[32,65,o.EOS],'RECENT')[0];laws=[('forced_'+str(v),False,[v]) for v in (-1.,0.,1.)]+[(e['name'],e['name'].startswith('ROOT'),e['coefficients']) for e in entries if e['parent']=='RECENT' and e['coefficients'] is not None]
        for key,root,coef in laws:
            out=core.read(p,int(f[0]),coef,root);assert np.all(out>0) and abs(out.sum()-p.sum())<1e-12;name=str(ci)+'_'+key;archive['dense_'+name]=out;checks.append(dict(key=name,row=row,phi=int(f[0]),root=root,coefficients=coef,nonhan_parent=nonhan.tolist(),outside_mass=1-float(p.sum())))
    np.savez(H/'PROBABILITIES.npz',**archive);main=next(e for e in entries if e['parent']=='RECENT' and e['name']=='TRUE_SHARED');status='PAIR_RESIDUAL_SIGNAL_EXPLORATORY' if main['selected'] else 'PAIR_SIGNAL_COST_MISS' if main['select_gain_bits'] is not None and main['source_extra_gain_bits']>0 else 'PAIR_SHARED_NO_SOURCE_GAIN' if main['select_gain_bits'] is not None else 'INCONCLUSIVE_INPUT_SUPPORT'
    result=dict(status=status,metadata=meta,fit_whole=len(tr),fit_active=len(ta),select_whole=len(vr),select_active=len(va),fit_source_valid=int(valid.sum()),select_source_valid=int(vvalid.sum()),pairs=[list(p) for p in core.PAIRS],pair_codewords=pairwords.tolist(),coda_equivalence_all_11172=True,base_whole_select_bpc=base_bpc,entries=entries,checks=checks,archive_sha256=o.sha(H/'PROBABILITIES.npz'),original_B52_result_sha256=o.sha(R/'_glim_shared_field_learning_b52_20261001/RESULT.json'),costs=dict(pair_word_array_bytes=pairwords.nbytes,shared_coefficient_bytes=8,free4_coefficient_bytes=32,pair_descriptor_bits=467,source_descriptor_bits=16,canonical_codebook_array_bytes=book.nbytes,canonical_codebook_python_host_bytes=__import__('sys').getsizeof(books['TRUE'])+sum(__import__('sys').getsizeof(x) for x in books['TRUE']),parent_array_bytes=sum(getattr(t,k).nbytes for t in tables.values() for k in ('address','total','key','count')),pair_probability_archive_bytes=(H/'PROBABILITIES.npz').stat().st_size,source_phi_valid_arrays_bytes=sum(x.nbytes for x in (phi,valid,vp,vvalid))),claim='Exposed inner SELECT closed-pair current-coda diagnostic, not matched SHUFFLE/TOKEN/novelstem/general LM/GLIM unique/physical efficiency evidence.')
    (H/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ('status','fit_source_valid','select_source_valid','entries','costs')}))
if __name__=='__main__':main()
