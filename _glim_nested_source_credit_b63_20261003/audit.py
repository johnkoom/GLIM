import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,statistics
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,LinearConstraint
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b62_ref',R/'_glim_pair_credit_reproducibility_b62_20261003/audit.py');base=importlib.util.module_from_spec(s);s.loader.exec_module(base);o=base.o;ref=base.ref
s=importlib.util.spec_from_file_location('b63_trial',H/'core.py');trial=importlib.util.module_from_spec(s);s.loader.exec_module(trial)
RADIX=1<<21;PARENTS=('BASE','RECENT','PAIR')

def close(a,b,tol=1e-6):assert abs(a-b)<tol,(a,b)
def gain(b,z,t,w):
    exp=np.exp(w);den=z+b*exp;return math.fsum(map(float,np.log2(np.where(t,exp/den,1/den))))

def check(b,z,t,phi,group,fold,frames,saved):
    allowed=np.isin(group,frames);maxerr=0.
    for k in (0,1):
        GG=[];HH=[];NN=[];ww=[];privateROOT=[];privatePURE=[]
        for j,frame in enumerate(frames):
            g=[];h=[];n=[]
            for src in (-1,1):
                ix=np.flatnonzero((group==frame)&(fold==k)&(phi==src));G=math.fsum(float(z[i]) if t[i] else -float(b[i]) for i in ix);H_=math.fsum(float(b[i])*float(z[i]) for i in ix);N=len(ix);g.append(G);h.append(H_);n.append(N);ev=ix[::2];od=ix[1::2];close(G,math.fsum(float(z[i]) if t[i] else -float(b[i]) for i in ev)+math.fsum(float(z[i]) if t[i] else -float(b[i]) for i in od),1e-9);close(H_,math.fsum(float(b[i])*float(z[i]) for i in ev)+math.fsum(float(b[i])*float(z[i]) for i in od),1e-9);assert len(ev)+len(od)==N
            row=saved['pair_states'][k][j];assert row['frame']==frame and row['N']==n;w=np.asarray(row['w'])
            for src in range(2):
                close(g[src],row['G'][src]);close(h[src],row['H'][src]);d=g[src]-(h[src]+.5)*w[src];assert -1<=w[src]<=1;assert abs(d)<1e-8 if -1<w[src]<1 else d>=-1e-8 if w[src]==1 else d<=1e-8;maxerr=max(maxerr,abs(g[src]-row['G'][src]),abs(h[src]-row['H'][src]))
            beta=(w[0]+w[1])/2;gamma=(w[1]-w[0])/2;close(beta,row['beta'],1e-12);close(gamma,row['gamma'],1e-12);assert abs(beta)+abs(gamma)<=1+1e-12;close((beta*beta+gamma*gamma)/2,float(w@w)/4,1e-12);GG.append(g);HH.append(h);NN.append(n);ww.append(w);privateROOT.append(max(-1.,min(1.,sum(g)/(sum(h)+1))));privatePURE.append(max(-1.,min(1.,(g[1]-g[0])/(sum(h)+1))))
        G=np.asarray([math.fsum(x[i] for x in GG) for i in range(2)]);H_=np.asarray([math.fsum(x[i] for x in HH) for i in range(2)]);N=[sum(x[i] for x in NN) for i in range(2)];row=saved['folds'][k];assert row['N']==N and row['train_N']==sum(N);close(G[0],row['G'][0]);close(G[1],row['G'][1]);close(H_[0],row['H'][0]);close(H_[1],row['H'][1]);w=np.asarray(row['w']);root=max(-1.,min(1.,float(G.sum()/(H_.sum()+1))));pure=max(-1.,min(1.,float((G[1]-G[0])/(H_.sum()+1))));close(root,row['shared_ROOT_v'],1e-10);close(pure,row['shared_PURE_v'],1e-10)
        for src in range(2):
            d=G[src]-(H_[src]+.5)*w[src];assert -1<=w[src]<=1;assert abs(d)<1e-8 if -1<w[src]<1 else d>=-1e-8 if w[src]==1 else d<=1e-8
        close((w[0]+w[1])/2,row['beta'],1e-12);close((w[1]-w[0])/2,row['gamma'],1e-12);assert abs(row['beta'])+abs(row['gamma'])<=1+1e-12;close((row['beta']**2+row['gamma']**2)/2,float(w@w)/4,1e-12);held=allowed&(fold!=k);ix=np.flatnonzero(held);assert row['held_N']==len(ix);lookup={frame:j for j,frame in enumerate(frames)};privateW=np.asarray([ww[lookup[int(group[i])]][int(phi[i]>0)] for i in ix]);proot=np.asarray([privateROOT[lookup[int(group[i])]] for i in ix]);ppure=np.asarray([privatePURE[lookup[int(group[i])]]*phi[i] for i in ix]);weights=dict(SHARED_BOTH=w[(phi[held]>0).astype(int)],PRIVATE_BOTH=privateW,SHARED_ROOT=root,SHARED_PURE=pure*phi[held],PRIVATE_ROOT=proot,PRIVATE_PURE=ppure)
        for name,weight in weights.items():close(row['gain_bits'][name],gain(b[held],z[held],t[held],weight))
        def q(g,h,v):return math.fsum(float(gg)*float(vv)-.5*(float(hh)+.5)*float(vv)**2 for gg,hh,vv in zip(np.asarray(g).ravel(),np.asarray(h).ravel(),np.asarray(v).ravel()))
        gv=np.asarray(GG).reshape(-1,2);hv=np.asarray(HH).reshape(-1,2);wv=np.asarray(ww).reshape(-1,2);values=dict(SHARED_BOTH=q(G,H_,w),SHARED_ROOT=q(G,H_,np.full(2,root)),SHARED_PURE=q(G,H_,pure*np.asarray([-1,1])),PRIVATE_BOTH=q(gv,hv,wv),PRIVATE_ROOT=q(gv,hv,np.repeat(privateROOT,2).reshape(-1,2)),PRIVATE_PURE=q(gv,hv,np.asarray(privatePURE)[:,None]*np.asarray([-1,1])))
        for name,value in values.items():close(value,row['surrogate'][name])
        assert values['SHARED_BOTH']>=max(values['SHARED_ROOT'],values['SHARED_PURE'])-1e-8 and values['PRIVATE_BOTH']>=max(values['PRIVATE_ROOT'],values['PRIVATE_PURE'])-1e-8
        close(values['SHARED_ROOT'],float(G.sum()*root-.5*(H_.sum()+1)*root**2),1e-9);close(values['SHARED_PURE'],float((G[1]-G[0])*pure-.5*(H_.sum()+1)*pure**2),1e-9)
    assert saved['N']==int(allowed.sum())
    for name,total in saved['gains'].items():close(total,math.fsum(row['gain_bits'][name] for row in saved['folds']))
    return maxerr

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(x['path']))==x['sha256'] for x in lock['files']);r=json.loads((H/'RESULT.json').read_text());b62=R/'_glim_pair_credit_reproducibility_b62_20261003';b58=R/'_glim_prequential_field_credit_b58_20261002';old=json.loads((b62/'RESULT.json').read_text());supports=json.loads((b62/'SUPPORT.json').read_text());sup={e['index']:e for e in supports};controls={(e['parent'],e['kind'],e['index']):e for e in old['entries']}
    for key,p in (('original_B62_result_sha256',b62/'RESULT.json'),('original_B62_audit_sha256',b62/'AUDIT.json'),('frozen_support_sha256',b62/'SUPPORT.json'),('original_B58_result_sha256',b58/'RESULT.json'),('reused_probability_archive_sha256',b58/'PROBABILITIES.npz'),('native_partitions_sha256',R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz'),('read_checks_sha256',H/'READ_CHECKS.npz')):assert r[key]==o.sha(p)
    assert r['original_B62_result_sha256']==json.loads((b62/'AUDIT.json').read_text())['result_sha256'];data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());source=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in source['programs'][0]['entries'] if e['support']['eligible']];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];assert [len(tr),len(ta)]==[r['fit_whole'],r['fit_active']];docmap={int(k):v for k,v in old['document_folds'].items()};order=sorted(set(map(int,data['doc'][tr])));assert docmap=={d:i%2 for i,d in enumerate(order)};parts=np.load(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz',allow_pickle=False);evs=ref.ref.make_events(data,ta,eligible);q=ref.ref.make_query(data,tr,evs);arc=np.load(b58/'PROBABILITIES.npz',allow_pickle=False);assert np.array_equal(q,arc['query']);probs,tables=ref.replay(data,tr,q);parentarc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(ct,tot) in tables.items():o.verify_table(ct,parentarc,name)
    maxprob=0.
    for par in PARENTS:
        error=float(np.max(np.abs(probs[par]-arc['PRE_'+par])));assert error<1e-14;maxprob=max(maxprob,error)
    lookup={(e['parent'],e['index']):e for e in r['entries']};assert len(lookup)==len(r['entries'])==411;maxstate=0.;witnesses=[];seen=set();slsqp=[]
    for e in evs:
        k=e['program']['field'];first=(e['first']-0xac00).astype(int);second=(e['second']-0xac00).astype(int);group=parts['frame_'+str(k)][first];assert np.array_equal(group,parts['frame_'+str(k)][second]);fold=np.asarray([docmap[int(d)] for d in data['doc'][e['rows']]]);frames=[g['frame'] for g in sup[e['index']]['groups'] if g['eligible']];aa=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['first']);bb=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['second'])
        for par in PARENTS:
            p,z_=probs[par][aa],probs[par][bb];b,z=p/(p+z_),z_/(p+z_);row=lookup[par,e['index']];assert row['program']==e['program'] and row['support_eligible']==sup[e['index']]['eligible'];maxstate=max(maxstate,check(b,z,e['t'],e['phi'],group,fold,frames,row))
            for kind,label in (('ROOT','ROOT'),('TRUE','PURE')):
                control=controls[par,kind,e['index']]
                for prefix in ('SHARED','PRIVATE'):close(row['gains'][prefix+'_'+label],control['gains'][prefix])
                for j in (0,1):close(row['folds'][j]['shared_'+label+'_v'],control['folds'][j]['shared_v'],1e-10)
            if par=='RECENT' and frames and k not in seen:
                seen.add(k);changed=e['t'].copy();changed[fold==1]=1-changed[fold==1];a=trial.estimate(b,z,e['t'],e['phi'],group,fold,frames);c=trial.estimate(b,z,changed,e['phi'],group,fold,frames);assert a['pair_states'][0]==c['pair_states'][0] and a['folds'][0]['w']==c['folds'][0]['w'];witnesses.append(dict(field=k,index=e['index'],shared_and_private=True))
                for j in (0,1):
                    g=np.asarray(row['folds'][j]['G']);h=np.asarray(row['folds'][j]['H']);M=np.asarray([[1.,-1.],[1.,1.]])
                    def fun(x):w=M@x;return float(-g@w+.5*np.sum((h+.5)*w*w))
                    def jac(x):return M.T@(-g+(h+.5)*(M@x))
                    result=minimize(fun,np.zeros(2),jac=jac,constraints=[LinearConstraint(M,[-1,-1],[1,1])],method='SLSQP',options=dict(ftol=1e-12,maxiter=200));expected=np.asarray([row['folds'][j]['beta'],row['folds'][j]['gamma']]);assert result.success and np.max(np.abs(result.x-expected))<2e-6;slsqp.append(dict(field=k,index=e['index'],fold=j,max_error=float(np.max(np.abs(result.x-expected)))))
    for par in PARENTS:
        es=[e for e in r['entries'] if e['parent']==par and e['support_eligible']];d=r['summaries'][par];assert d['supported_laws']==len(es)==44 and d['supported_by_field']==[sum(e['program']['field']==k for e in es) for k in range(3)] and d['SHARED_BOTH_coefficient_count']==len(es)*4 and d['PRIVATE_BOTH_coefficient_count']==sum(len(e['pair_states'][0])*4 for e in es) and d['PRIVATE_ROOT_coefficient_count']==sum(len(e['pair_states'][0])*2 for e in es)
        for name in es[0]['gains']:close(d['median_'+name+'_gain_per_event'],statistics.median([e['gains'][name]/e['N'] for e in es]),1e-12)
        for a,b in (('SHARED_BOTH','SHARED_ROOT'),('SHARED_BOTH','SHARED_PURE'),('SHARED_BOTH','PRIVATE_ROOT'),('PRIVATE_BOTH','PRIVATE_ROOT'),('PRIVATE_BOTH','PRIVATE_PURE')):close(d['median_'+a+'_minus_'+b+'_per_event'],statistics.median([(e['gains'][a]-e['gains'][b])/e['N'] for e in es]),1e-12)
    d=r['summaries']['RECENT'];a=d['median_SHARED_BOTH_gain_per_event']>0;b=d['median_SHARED_BOTH_minus_SHARED_ROOT_per_event']>0;c=d['median_SHARED_BOTH_minus_SHARED_PURE_per_event']>0;assert r['criteria']==dict(SHARED_BOTH_positive=a,SHARED_BOTH_above_ROOT=b,SHARED_BOTH_above_PURE=c);assert r['compact_gap_closed']==(d['median_SHARED_BOTH_minus_PRIVATE_ROOT_per_event']>=0) and r['status']==('LIMITED_NESTED_SHARED_SOURCE' if a and b and c else 'NO_GAIN_IN_NESTED_SHARED_SOURCE_SCOPE');n=1000;phi=np.tile(np.where(np.arange(n)%2==0,1.,-1.),2);fold=np.repeat(np.arange(2),n);group=np.zeros(2*n,dtype=np.uint64);rank=(np.arange(2*n)//2)%10;baseprob=np.full(2*n,.5)
    for name,plus,minus in (('COMMON',8,8),('PURE',8,2),('MIXED',8,6),('NULL',5,5)):check(baseprob,baseprob,(rank<np.where(phi>0,plus,minus)).astype(float),phi,group,fold,[0],r['synthetic'][name])
    assert r['synthetic']['COMMON']['gains']['SHARED_BOTH']>r['synthetic']['COMMON']['gains']['SHARED_PURE'] and r['synthetic']['PURE']['gains']['SHARED_BOTH']>r['synthetic']['PURE']['gains']['SHARED_ROOT'] and max(abs(v) for v in r['synthetic']['NULL']['gains'].values())<1e-9;read=np.load(H/'READ_CHECKS.npz',allow_pickle=False);offset=np.arange(11172);p=np.arange(1,11175,dtype=float);p/=p.sum();maxdense=0.
    for checkrow in r['checks']:
        row=lookup['RECENT',checkrow['index']];assert checkrow['program']==row['program'];k=row['program']['field'];stride=(588,28,1)[k];size=(19,21,28)[k];first=np.flatnonzero(offset//stride%size==row['program']['a']);second=first+(row['program']['b']-row['program']['a'])*stride;out=p.copy()
        if checkrow['mode']=='SHARED':theta=row['folds'][0]['beta']+checkrow['phi']*row['folds'][0]['gamma']
        else:coeff={x['frame']:x for x in row['pair_states'][0]};theta=np.asarray([coeff[int(g)]['beta']+checkrow['phi']*coeff[int(g)]['gamma'] if int(g) in coeff else 0. for g in parts['frame_'+str(k)][first]])
        exp=np.exp(theta);den=p[first]*exp+p[second];mass=p[first]+p[second];out[first]=mass*p[first]*exp/den;out[second]=mass*p[second]/den;err=float(np.max(np.abs(out-read[checkrow['key']])));maxdense=max(maxdense,err);assert err<1e-15 and abs(out.sum()-1)<1e-12 and np.all(out>0) and np.array_equal(out[-2:],p[-2:]);assert np.max(np.abs(out[first]+out[second]-mass))<1e-15
    cost=r['costs'];count=sum(2*sum(len(xs) for xs in e['pair_states']) for e in r['entries']);assert cost['private_BOTH_band_coefficient_count']==count and cost['private_BOTH_coefficient_payload_bytes']==count*8 and cost['private_BOTH_GHN_payload_bytes']==count*24 and cost['shared_BOTH_band_coefficient_count']==411*4 and cost['shared_BOTH_coefficient_payload_bytes']==411*4*8 and cost['reused_query_payload_bytes']==q.nbytes and cost['reused_PRE_probability_payload_bytes']==sum(p.nbytes for p in probs.values()) and cost['native_partitions_payload_bytes']==sum(parts[k].nbytes for k in parts.files) and cost['frozen_support_file_bytes']==(b62/'SUPPORT.json').stat().st_size and cost['reused_archive_file_bytes']==(b58/'PROBABILITIES.npz').stat().st_size and cost['read_diagnostic_archive_bytes']==(H/'READ_CHECKS.npz').stat().st_size;assert len(witnesses)==3 and len(slsqp)==6 and len(r['checks'])==18;out=dict(status='PASS',all411_source_GHN_KKT_surrogate_gain_controls=True,Counter_PRE_all_queries_six_tables=True,ROOT_PURE_nested_prior_bound_identity=True,GHN_composition=True,held_label_isolation=witnesses,SLSQP_beta_gamma_witnesses=slsqp,all18_dense_legal_Read=True,synthetic_common_pure_mixed_NULL=True,frozen_support_storage_hashes_criteria=True,max_probability_error=maxprob,max_state_error=maxstate,max_dense_error=maxdense,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
