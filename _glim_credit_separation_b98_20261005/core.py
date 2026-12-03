import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,math,pickle,hashlib,time,importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_info
H=Path(__file__).resolve().parent;ROOT=H.parent;B97=ROOT/'_glim_family_gate_b97_20261005'
s=importlib.util.spec_from_file_location('b98_ancestor',B97/'core.py');a=importlib.util.module_from_spec(s);sys.modules[s.name]=a;s.loader.exec_module(a)
b=a.b;p=b.p;FIT=b.FIT;DIAG=b.DIAG;KINDS=('SHARED','UNIFORM','FIXED','B96_FROZEN')
def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(name,x):(H/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for n,v in lock['code'].items():assert sha(H/n)==v,n
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for e in load(B97/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
    a.verify();assert all(t['num_threads']==1 for t in threadpool_info())
def distributions():
    models=load(B97/'MODEL.json');primary=next(m for m in models if m['kind']=='GATE_SHARED');pi=np.array(primary['pi'])
    fixed=np.array(next(m for m in models if m['kind']=='GATE_FIXED')['pi']);old=np.array(next(m for m in load(a.B96/'MODEL.json') if m['kind']=='SHARED')['pi'])
    gate=pi[9:].sum();out={}
    for name,source in zip(KINDS,(pi,np.ones(len(pi)),fixed,old)):
        v=pi.copy();v[9:]=gate*source[9:]/source[9:].sum();assert np.array_equal(v[:9],pi[:9]);assert abs(v.sum()-1)<1e-13
        assert abs(v[9:].sum()-gate)<1e-13;out[name]=v
    assert np.max(abs(out['SHARED']-pi))<1e-16
    return out
def doc_counts():
    with np.load(b.B71/'TRAIN_ROWS.npz') as z:ds=z['doc'];ys=z['y']
    docs={};total={name:{} for name,_ in p.LAYERS};nchars=0
    for doc in FIT:
        raw={name:{} for name,_ in p.LAYERS};state=p.State();seq=ys[ds==doc];assert int(seq[-1])==p.EOS
        for y in map(int,seq):
            on=p.active(state)
            for name,_ in p.LAYERS:
                if name in ('u','RECENT') and not on:continue
                address=p.address(state,name);raw[name].setdefault(address,Counter())[y]+=1
            state=p.advance(state,y);nchars+=1
        docs[doc]=raw
        for name,table in raw.items():
            for address,c in table.items():total[name].setdefault(address,Counter()).update(c)
    original=pickle.loads((a.B96/'FIT_PARENT.pkl').read_bytes());assert total==original
    (H/'DOC_COUNTS.pkl').write_bytes(pickle.dumps(docs,protocol=5));return docs,total,nchars
class SubtractParent:
    def __init__(self,total,held):
        self.total=total;self.held=held;self.totals={name:{addr:sum(c.values()) for addr,c in table.items()} for name,table in total.items()}
        self.held_totals={name:{addr:sum(c.values()) for addr,c in table.items()} for name,table in held.items()}
    def scalar(self,state,y):
        prob=p.UNIFORM;on=p.active(state)
        for name,alpha in p.LAYERS:
            if name in ('u','RECENT') and not on:continue
            addr=p.address(state,name);allc=self.total[name].get(addr,{});held=self.held[name].get(addr,{})
            count=allc.get(y,0)-held.get(y,0);n=self.totals[name].get(addr,0)-self.held_totals[name].get(addr,0)
            assert 0<=count<=n;prob=(count+alpha*prob)/(n+alpha)
        assert prob>0;return prob
def parents(bank,docs,total):
    records=load(b.B77/'TRAIN_RECORDS.json');full=p.Parent([total]);lodo=np.full(len(records),np.nan);rebuilt=np.full(len(records),np.nan)
    held=None;state=None;current=None;charpos=0
    for i,r in enumerate(records):
        if r['doc'] not in FIT:continue
        if current!=r['doc']:current=r['doc'];state=p.State();charpos=0;held=SubtractParent(total,docs[current])
        assert r['pos']==charpos and int(bank['doc'][i])==r['doc'] and int(bank['pos'][i])==r['pos']
        lf=ll=0.
        for y in [*map(ord,r['w']),r['d']]:
            lf+=math.log(full.scalar(state,y,0));ll+=math.log(held.scalar(state,y));state=p.advance(state,y)
        rebuilt[i]=lf;lodo[i]=ll;charpos+=len(r['w'])+1
    fit=np.isin(bank['doc'],FIT);error=float(np.max(abs(rebuilt[fit]-bank['base'][fit])));assert error<1e-10
    np.savez(H/'PARENT_LOGPROBS.npz',full=rebuilt,lodo=lodo)
    save('PARENT_BUILD.json',dict(FIT_rows=int(fit.sum()),max_full_parent_logprob_error=error,LODO_docs=len(docs),D_changed=False,DIAG_parent_changed=False))
    return lodo
def prediction(bank,ix,base,pi):
    n=len(ix);out={k:np.empty(n) for k in ('lp','gen_match','copy_match','gen_invalid','copy_invalid','none','gen_target_mass','valid_gen_mass')}
    for start in range(0,n,256):
        sl=slice(start,min(start+256,n));rows=ix[sl];valid=bank['valid'][rows];hit=bank['hit'][rows]
        vg=valid[:,9:]@pi[9:];vc=valid[:,1:9]@pi[1:9];hg=hit[:,9:]@pi[9:];hc=hit[:,1:9]@pi[1:9]
        rg=pi[9:].sum()-vg;rc=pi[1:9].sum()-vc;fallback=1-vg-vc;match=hg+hc
        assert np.all(rg>=-1e-14) and np.all(rc>=-1e-14) and np.all(fallback>0)
        with np.errstate(divide='ignore'):lp=np.logaddexp(base[sl]+np.log(fallback),bank['bd'][rows]+np.log(match))
        rratio=np.exp(base[sl]-lp);dratio=np.zeros(len(lp));has=match>0
        dratio[has]=np.exp(bank['bd'][rows][has]-lp[has])
        values={'lp':lp,'gen_match':dratio*hg,'copy_match':dratio*hc,'gen_invalid':rratio*rg,'copy_invalid':rratio*rc,'none':rratio*pi[0],'gen_target_mass':hg,'valid_gen_mass':vg}
        for k,v in values.items():out[k][sl]=v
        assert np.max(abs(sum(values[k] for k in ('gen_match','copy_match','gen_invalid','copy_invalid','none'))-1))<1e-10
    return out
def summary(pred,mask=None):
    if mask is None:mask=np.ones(len(pred['lp']),dtype=bool)
    return {'rows':int(mask.sum()),**{name+'_sum':float(v[mask].sum()) for name,v in pred.items()}}
def gen_gradient(bank,ix,base,pi,pred):
    post=np.zeros(len(pi)-9)
    for start in range(0,len(ix),256):
        sl=slice(start,min(start+256,len(ix)));rows=ix[sl];rr=np.exp(base[sl]-pred['lp'][sl]);hit=bank['hit'][rows]
        has=np.any(hit,axis=1);dd=np.zeros(len(rows));dd[has]=np.exp(bank['bd'][rows][has]-pred['lp'][sl][has])
        post+=pi[9:]*(rr.sum()-bank['valid'][rows,9:].T@rr+hit[:,9:].T@dd)
    family=float((pred['gen_match']+pred['gen_invalid']).sum());assert abs(post.sum()-family)<1e-8
    g=(pi[9:]/pi[9:].sum())*family-post;shared=np.zeros(53)
    for i,prog in enumerate(b.PROGRAMS):
        for col in (i//56,37+prog[1],45+prog[2]):shared[col]+=g[i]
    return dict(action_data_gradient=g.tolist(),shared_feature_data_gradient=shared.tolist(),family_posterior=family,
                max_abs_action_data_gradient=float(np.max(abs(g))),max_abs_shared_data_gradient=float(np.max(abs(shared))),
                l2_shared_data_gradient=float(np.linalg.norm(shared)),penalty_included=False,parameter_updates=0)
def run_analysis(bank,lodo,dist):
    fit=np.flatnonzero(np.isin(bank['doc'],FIT));diag=np.flatnonzero(np.isin(bank['doc'],DIAG));sets={'FIT_FULL':(fit,bank['base'][fit]),'FIT_LODO':(fit,lodo[fit]),'DIAG':(diag,bank['base'][diag])}
    predictions={};summaries={};contrasts={};archive={}
    for dataset,(ix,base) in sets.items():
        predictions[dataset]={};summaries[dataset]={};contrasts[dataset]={};archive[dataset+'_rows']=ix
        for name,pi in dist.items():
            pred=prediction(bank,ix,base,pi);predictions[dataset][name]=pred
            summaries[dataset][name]={'all':summary(pred),'generated_noncopy':summary(pred,bank['noncopy'][ix]),'outside_generated_noncopy':summary(pred,~bank['noncopy'][ix]),'BPC':float(-pred['lp'].sum()/math.log(2)/bank['symbols'][ix].sum())}
            for k,v in pred.items():archive[dataset+'_'+name+'_'+k]=v
        for name in KINDS[1:]:
            diff=(predictions[dataset]['SHARED']['lp']-predictions[dataset][name]['lp'])/math.log(2);docs=bank['doc'][ix];members=DIAG if dataset=='DIAG' else FIT
            perdoc=np.array([diff[docs==doc].sum() for doc in members]);rng=np.random.default_rng(9801)
            ci=np.quantile(perdoc[rng.integers(0,len(members),size=(1000,len(members)))].sum(axis=1),[.025,.975])
            contrasts[dataset][name]={'gain_bits':float(diff.sum()),'document_CI':ci.tolist(),'per_document':[{'doc':d,'gain_bits':float(v)} for d,v in zip(members,perdoc)],'generated_noncopy_gain_bits':float(diff[bank['noncopy'][ix]].sum())}
    parent_change={}
    for name in KINDS:
        full=predictions['FIT_FULL'][name];held=predictions['FIT_LODO'][name]
        parent_change[name]={k+'_delta':float((held[k]-full[k]).sum()) for k in ('gen_match','copy_match','gen_invalid','copy_invalid','none')}
        parent_change[name]['generated_noncopy_gen_match_delta']=float((held['gen_match']-full['gen_match'])[bank['noncopy'][fit]].sum())
    with np.load(B97/'DIAG_PREDICTIONS.npz') as z:restore=float(np.max(abs(predictions['DIAG']['SHARED']['lp']-z['GATE_SHARED'])))
    assert restore<1e-10
    quality=contrasts['DIAG']['UNIFORM']['gain_bits']>=1 and contrasts['DIAG']['UNIFORM']['document_CI'][0]>0
    gradients={dataset:gen_gradient(bank,fit,sets[dataset][1],dist['SHARED'],predictions[dataset]['SHARED']) for dataset in ('FIT_FULL','FIT_LODO')}
    gf=np.array(gradients['FIT_FULL']['shared_feature_data_gradient']);gl=np.array(gradients['FIT_LODO']['shared_feature_data_gradient'])
    gradients['comparison']=dict(max_abs_shared_gradient_change=float(np.max(abs(gl-gf))),l2_shared_gradient_change=float(np.linalg.norm(gl-gf)),
                                 cosine=float(np.dot(gf,gl)/(np.linalg.norm(gf)*np.linalg.norm(gl))) if np.linalg.norm(gf)*np.linalg.norm(gl)>0 else None)
    save('GEN_DATA_GRADIENT.json',gradients);np.savez(H/'PREDICTIONS.npz',**archive)
    return dict(status='LIMITED_GEN_SELECTION_SIGNAL' if quality else 'NO_GAIN_IN_FIXED_GATE_GEN_SELECTION_SCOPE',quality_gate=bool(quality),summaries=summaries,contrasts=contrasts,parent_credit_change=parent_change,parent_R_LODO_minus_full_bits=float((lodo[fit]-bank['base'][fit]).sum()/math.log(2)),GEN_gradient_comparison=gradients['comparison'],max_B97_DIAG_restore_error=restore,fit_parameter_updates=0,EVAL_content_read=False,stage2_checklist_percent=83,goal_percent=0,scope='Frozen conditional interventions and FIT-only LODO responsibility diagnostic; exposed TRAIN-internal DIAG; no refit, independent quality or ownership claim')
