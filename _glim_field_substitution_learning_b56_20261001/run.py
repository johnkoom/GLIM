import core,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;o=core.o
def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);b55=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());assert json.loads((R/'_glim_field_substitution_input_b55_20261001/AUDIT.json').read_text())['result_sha256']==o.sha(R/'_glim_field_substitution_input_b55_20261001/RESULT.json');prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=o.dataset();assert meta==prior['metadata']==b55['metadata'];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prior['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];arc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False);tables={}
    for name in ('U','c1','c2','u','RECENT','PAIR'):
        table=o.Table.__new__(o.Table)
        for k in ('address','total','key','count'):setattr(table,k,arc[name+'_'+k])
        tables[name]=table
    codec=core.old.Codec(o.codebooks()['TRUE']);eligible=[e for e in b55['programs'][0]['entries'] if e['support']['eligible']];entries=[]
    for e in eligible:
        p=e['program'];E=core.event(data,ta,codec,p,tables);V=core.event(data,va,codec,p,tables);assert len(E['ix'])==e['support']['N']
        for parent in ('BASE','RECENT','PAIR'):
            for kind in ('ROOT','TRUE'):
                root=kind=='ROOT';v,mom=core.statistic(E,parent,root);g=core.group(V,parent,root);gain=core.law.scalar(*g[:3],v);cap=core.law.capacity([g])[0];opt=core.law.oracle([g])[0] if cap['upper_bits']>=core.cost() else None;upper=opt['tangent_upper_bits'] if opt else cap['upper_bits'];entries.append(dict(index=e['index'],program=p,parent=parent,kind=kind,moments=mom,v=v,select_symbols=len(V['ix']),select_gain_bits=gain,capacity=cap,oracle=opt,net_upper_bits=upper-core.cost()))
    models={parent:{kind:core.choose(entries,parent,kind) for kind in ('ROOT','TRUE')} for parent in ('BASE','RECENT','PAIR')};bp=o.base_predictions(data,vr,tables);baseline={name:float((-np.log2(p)).mean()) for name,p in bp.items()}
    for parent in models:
        for kind,choice in models[parent].items():choice['selected_whole_bpc']=baseline[parent]-choice['selected_gain_bits']/len(vr)
    # Four fixed contexts include both actual coda values and invalid source; no target-dependent context selection.
    phi,valid=codec.source(data,va);contexts=[int(va[np.flatnonzero(valid&(phi==v))[0]]) for v in (-1,1)]+[int(va[np.flatnonzero(data['q'][va]==0)[0]])]+[int(vr[np.flatnonzero(data['q'][vr]<0)[0]])];prob={};checks=[];ys=np.arange(0xac00,0xd7a4,dtype=np.uint64);fieldcases=[next(e for e in eligible if e['program']['field']==k) for k in range(3)]
    for parent in ('BASE','RECENT','PAIR'):
        bests=[next(e for e in entries if e['parent']==parent and e['kind']==kind and e['index']==models[parent][kind]['best_index']) for kind in ('ROOT','TRUE')]
        for ci,row in enumerate(contexts):
            dense=core.law.probabilities(data,np.asarray([row]),tables,ys,parent)[0];key=parent+'_'+str(ci);prob['parent_'+key]=dense;f=int(codec.source(data,np.asarray([row]))[0][0]);nonhan=core.law.probabilities(data,np.asarray([row]),tables,[32,65,o.EOS],parent)[0]
            laws=[(e['index'],e['program'],e['kind']=='ROOT',e['v'],'learned_'+e['kind']) for e in bests]+[(bests[1]['index'],bests[1]['program'],False,v,'forced_'+str(v)) for v in (-1.,0.,1.)]+[(e['index'],e['program'],False,.25,'field_'+str(e['program']['field'])) for e in fieldcases]
            for index,program,root,v,label in laws:
                first,second=codec.pairs(program);theta=v*(1 if root and f else f);q=core.old.read(dense,first,second,theta);assert np.all(q>0) and abs(q.sum()-dense.sum())<1e-12;name=key+'_'+label;prob[name]=q;checks.append(dict(key=name,parent_key=key,parent=parent,row=row,index=index,program=program,root=root,v=v,phi=f,outside_mass=1-float(dense.sum()),nonhan_parent=nonhan.tolist()))
    np.savez(H/'LEGAL_PROBABILITIES.npz',**prob);main=models['RECENT']['TRUE'];status='FIELD_RELATION_RESIDUAL_EXPLORATORY' if main['selected_index'] is not None else 'FIELD_COEFFICIENT_LIMITATION' if main['oracle_positive'] else 'FIELD_COST_CEILING' if main['net_upper_max']<0 else 'INCONCLUSIVE_BOUND';result=dict(status=status,metadata=meta,fit_whole=len(tr),fit_active=len(ta),select_whole=len(vr),select_active=len(va),eligible_count=len(eligible),registered_count=759,entries=entries,models=models,baseline_whole_bpc=baseline,checks=checks,archive_sha256=o.sha(H/'LEGAL_PROBABILITIES.npz'),original_B55_result_sha256=o.sha(R/'_glim_field_substitution_input_b55_20261001/RESULT.json'),costs=dict(program_rule_bits=core.cost(),coefficient_float_bytes=8,field_fragments_bytes=544,canonical_book_bytes=codec.book.nbytes,inverse_dictionary_host_bytes=b55['costs']['inverse_dictionary_host_bytes'],parent_array_bytes=sum(getattr(t,k).nbytes for t in tables.values() for k in ('address','total','key','count')),legal_probability_archive_bytes=(H/'LEGAL_PROBABILITIES.npz').stat().st_size),claim='Exposed innerSELECT fixed137scalarfieldlaw/ROOT/fulloriginalsymbols; no newindependentdocs/matchedownership/physicalefficiency/generalLM/Transformer proof.')
    (H/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ('status','eligible_count','models','costs')}))
if __name__=='__main__':main()
