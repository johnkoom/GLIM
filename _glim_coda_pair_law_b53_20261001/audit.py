"""Independent Counter parents, Unicode coda, direct normalized pair ratios."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b31_counter',R/'_glim_normalized_residual_b31_20261001/audit.py');ref=importlib.util.module_from_spec(s);s.loader.exec_module(ref);o=ref.ref
PAIRS=((ord('은'),ord('는')),(ord('이'),ord('가')),(ord('을'),ord('를')),(ord('과'),ord('와')))

def parent(data,rows,tables,targets,name):
    targets=np.asarray(targets,dtype=np.int64);out=np.full((len(rows),len(targets)),o.UNIFORM)
    for field,alpha in (('U',1),('c1',16),('c2',16),('u',32),('RECENT',32),('PAIR',32)):
        if field=='RECENT' and name=='BASE' or field=='PAIR' and name!='PAIR':continue
        counts,totals=tables[field];address=np.zeros(len(rows),dtype=np.int64) if field=='U' else o.address(data,field)[rows];keep=np.ones(len(rows),dtype=bool) if field in ('U','c1','c2') else data['q'][rows]>=0
        ct=np.asarray([[counts.get((int(a),int(y)),0) for y in targets] for a in address]);n=np.asarray([totals.get(int(a),0) for a in address]);out[keep]=(ct[keep]+alpha*out[keep])/(n[keep,None]+alpha)
    return out

def coda(data,rows):
    glyph=data['c1'][rows];ok=(data['q'][rows]>0)&(glyph>=0xac00)&(glyph<=0xd7a3);f=np.zeros(len(rows),dtype=np.int8)
    for i in np.flatnonzero(ok):f[i]=1 if (int(glyph[i])-0xac00)%28 else -1
    return f,ok

def events(data,rows,P,f,ok):
    result=[]
    for k,(a,b) in enumerate(PAIRS):
        ix=np.asarray([i for i,row in enumerate(rows) if ok[i] and int(data['y'][row]) in (a,b)],dtype=np.int64);conditional=P[ix,2*k]/(P[ix,2*k]+P[ix,2*k+1]);target=np.asarray([int(data['y'][rows[i]])==a for i in ix],dtype=float);result.append((ix,conditional,target,f[ix],data['doc'][rows[ix]]))
    return result

def support(E,root,free):
    pair=[len(x[0]) for x in E];cells=[[sum(int(z)==v for z in f) for v in (-1,1)] for _,b,t,f,d in E];cdocs=[[len({int(di) for fi,di in zip(f,d) if int(fi)==v}) for v in (-1,1)] for _,b,t,f,d in E];count=[sum(row[v] for row in cells) for v in (0,1)];docs=[len({int(di) for _,b,t,f,d in E for fi,di in zip(f,d) if int(fi)==v}) for v in (-1,1)];passed=sum(pair)>=2048 and all(n>=128 for n in pair) and (root or all(n>=512 for n in count) and all(n>=2 for n in docs));passed=passed and (not free or all(n>=512 for n in pair) and (root or all(n>=128 for row in cells for n in row) and all(n>=2 for row in cdocs for n in row)))
    return dict(pair_counts=pair,coda_counts=count,coda_documents=docs,pair_coda_counts=cells,pair_coda_documents=cdocs,unique_symbols=sum(pair),eligible=bool(passed))

def group(E,root,free):
    groups=[[x] for x in E] if free else [E];out=[]
    for g in groups:
        b=np.concatenate([x[1] for x in g]);t=np.concatenate([x[2] for x in g]);f=np.ones(len(b)) if root else np.concatenate([x[3] for x in g]);doc=np.concatenate([x[4] for x in g]);out.append((b,t,f,doc))
    return out

def moment(b,t,f,d):
    G=math.fsum(float(fi)*(float(ti)-float(bi)) for bi,ti,fi in zip(b,t,f));H=math.fsum(float(fi)**2*float(bi)*(1-float(bi)) for bi,fi in zip(b,f));parts=[]
    for v in (0,1):
        keep=np.flatnonzero(d%2==v);parts.append([len(keep),math.fsum(float(f[i])*(float(t[i])-float(b[i])) for i in keep),math.fsum(float(f[i])**2*float(b[i])*(1-float(b[i])) for i in keep)])
    assert abs(parts[0][1]+parts[1][1]-G)<1e-8 and abs(parts[0][2]+parts[1][2]-H)<1e-8
    return dict(G=G,H=H,N=len(b),half=parts)

def gain(b,t,f,v):
    posterior=b*np.exp(f*v)/(1-b+b*np.exp(f*v));ratio=np.where(t,posterior/b,(1-posterior)/(1-b));return math.fsum(map(float,np.log2(ratio)))

def ceiling(b,t,f):
    g=math.fsum(float(fi)*(float(ti)-float(bi)) for bi,ti,fi in zip(b,t,f));terms=[]
    for bi in b:
        p=1/(1+(1-float(bi))/float(bi)*math.e);q=1/(1+(1-float(bi))/float(bi)/math.e);terms.append(min(p*(1-p),q*(1-q)))
    K=math.fsum(terms);v=max(-1.,min(1.,g/K)) if K else float(np.sign(g));return dict(G=g,K=K,upper_bits=(g*v-K*v*v/2)/math.log(2)+1e-6)

def optimize(b,t,f):
    def d(v):return float(np.sum(f*(t-b*np.exp(f*v)/(1-b+b*np.exp(f*v)))))
    lo=-1.;hi=1.
    if d(lo)<=0:v=lo
    elif d(hi)>=0:v=hi
    else:
        for _ in range(60):
            mid=(hi+lo)/2
            if d(mid)>0:lo=mid
            else:hi=mid
        v=(lo+hi)/2
    return dict(v=v,gain_bits=gain(b,t,f,v),tangent_upper_bits=gain(b,t,f,v)+max(d(v)*(-1-v),d(v)*(1-v),0)/math.log(2)+1e-6)

def close(a,b,tol=1e-6):assert abs(a-b)<tol,(a,b)

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());assert o.sha(H/'PROBABILITIES.npz')==r['archive_sha256'];data,words,meta=o.reconstruct();assert meta==r['metadata'];prev=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prev['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prev['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];assert [len(tr),len(ta),len(vr),len(va)]==[r[k] for k in ('fit_whole','fit_active','select_whole','select_active')];tables=ref.build(data,tr);arc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(counts,totals) in tables.items():o.verify_table(counts,arc,name)
    f,ok=coda(data,ta);vf,vok=coda(data,va);assert int(ok.sum())==r['fit_source_valid'] and int(vok.sum())==r['select_source_valid'];books=o.books();from glim_encoder import decode_syllable
    for i,word in enumerate(books['TRUE']):
        assert decode_syllable(word)==chr(0xac00+i);assert (int(word[-23:],2)!=0)==(i%28!=0);assert bool(int(books['JAMO'][i][-41]))==(i%28==0)
    assert r['coda_equivalence_all_11172'];assert [[a,b] for a,b in PAIRS]==r['pairs'];assert [int(books['TRUE'][v-0xac00],2) for p in PAIRS for v in p]==r['pair_codewords'];archive=np.load(H/'PROBABILITIES.npz',allow_pickle=False);ys=[y for p in PAIRS for y in p];baseline=ref.base_p(data,vr,tables)
    for name,p in baseline.items():close(float((-np.log2(p)).mean()),r['base_whole_select_bpc'][name],1e-12)
    for name in ('BASE','RECENT','PAIR'):
        pf=parent(data,ta,tables,ys,name);pv=parent(data,va,tables,ys,name);assert np.allclose(pf,archive[name+'_fit_pairs'],atol=1e-15,rtol=0) and np.allclose(pv,archive[name+'_select_pairs'],atol=1e-15,rtol=0);E=events(data,ta,pf,f,ok);V=events(data,va,pv,vf,vok)
        for e in (x for x in r['entries'] if x['parent']==name):
            root=e['name'].startswith('ROOT');free=e['name'].endswith('FREE4');sup=support(E,root,free);assert e['support']==sup;D=4 if free else 1;cost=1+3+16+3+8*58+1+max(D*math.log2(3)+math.log2(len(ta)),D*math.log2(len(ta))/2);close(cost,e['cost_bits'],1e-12)
            if not sup['eligible']:assert e['coefficients'] is None and e['select_gain_bits'] is None and not e['selected'];continue
            G=group(E,root,free);Vg=group(V,root,free);coeff=[]
            for g,saved in zip(G,e['moments']):
                m=moment(*g);assert m['N']==saved['N'];close(m['G'],saved['G']);close(m['H'],saved['H']);assert np.allclose(m['half'],saved['half'],atol=1e-6,rtol=0);coeff.append(max(-1.,min(1.,m['G']/(m['H']+1))))
            assert np.allclose(coeff,e['coefficients'],atol=1e-12,rtol=0);gains=[gain(b,t,fi,v) for (b,t,fi,d),v in zip(Vg,coeff)];g=sum(gains);close(g,e['select_gain_bits']);close(r['base_whole_select_bpc'][name]-g/len(vr),e['select_whole_bpc'],1e-12);close(g-cost,e['net_bits']);assert e['full_cost_positive']==(g>cost+1e-9);caps=[ceiling(b,t,fi) for b,t,fi,d in Vg]
            for c,sc in zip(caps,e['capacity']):
                for k in c:close(c[k],sc[k])
            upper=sum(x['upper_bits'] for x in caps);close(upper,e['capacity_upper_bits']);assert (e['oracle'] is not None)==(upper>=cost)
            if e['oracle'] is not None:
                opt=[optimize(b,t,fi) for b,t,fi,d in Vg]
                for a,b in zip(opt,e['oracle']):
                    for k in a:close(a[k],b[k])
                upper=sum(x['tangent_upper_bits'] for x in opt)
            close(upper-cost,e['net_upper_bits'])
    for e in r['entries']:
        rr=next(x for x in r['entries'] if x['parent']==e['parent'] and x['name']==e['name'].replace('TRUE','ROOT'));extra=None if e['select_gain_bits'] is None or rr['select_gain_bits'] is None else e['select_gain_bits']-rr['select_gain_bits'];assert extra==e['source_extra_gain_bits'];assert e['selected']==bool(e['name'].startswith('TRUE') and e['full_cost_positive'] and extra>1e-9)
    main=next(e for e in r['entries'] if e['parent']=='RECENT' and e['name']=='TRUE_SHARED');status='PAIR_RESIDUAL_SIGNAL_EXPLORATORY' if main['selected'] else 'PAIR_SIGNAL_COST_MISS' if main['select_gain_bits'] is not None and main['source_extra_gain_bits']>0 else 'PAIR_SHARED_NO_SOURCE_GAIN' if main['select_gain_bits'] is not None else 'INCONCLUSIVE_INPUT_SUPPORT';assert status==r['status']
    pair_indices=np.asarray([y-0xac00 for y in ys]);unaffected=np.ones(11172,dtype=bool);unaffected[pair_indices]=False;maxerr=0.;cached={}
    for case in r['checks']:
        row=case['row'];key=int(case['key'].split('_')[0]);p=parent(data,np.asarray([row]),tables,np.arange(0xac00,0xd7a4),'RECENT')[0];assert np.allclose(p,archive['dense_parent_'+str(key)],atol=1e-15,rtol=0);phi=int(coda(data,np.asarray([row]))[0][0]);assert phi==case['phi'];q=p.copy();coef=case['coefficients']
        for k,(a,b) in enumerate(PAIRS):
            a-=0xac00;b-=0xac00;theta=coef[k if len(coef)==4 else 0]*(1 if case['root'] and phi else phi);first=p[a];second=p[b];den=first*math.exp(theta)+second;q[a]=(first+second)*first*math.exp(theta)/den;q[b]=(first+second)*second/den;close(q[a]+q[b],first+second,1e-15)
            if int(data['y'][row]) in (a+0xac00,b+0xac00):
                b0=first/(first+second);t=float(int(data['y'][row])==a+0xac00);expected=t*theta-math.log((1-b0)+b0*math.exp(theta));actual=math.log(q[int(data['y'][row])-0xac00]/p[int(data['y'][row])-0xac00]);close(actual,expected,1e-12)
        saved=archive['dense_'+case['key']];assert np.all(saved>0);close(float(saved.sum()),float(p.sum()),1e-12);assert np.array_equal(saved[unaffected],p[unaffected]);err=float(np.max(np.abs(saved-q)));maxerr=max(maxerr,err);assert err<1e-15;nonhan=parent(data,np.asarray([row]),tables,[32,65,o.EOS],'RECENT')[0];assert np.allclose(nonhan,case['nonhan_parent'],atol=1e-15,rtol=0);close(float(saved.sum())+case['outside_mass'],1,1e-12)
        if phi==0 or all(v==0 for v in coef):assert np.allclose(saved,p,atol=1e-15,rtol=0)
    c=r['costs'];assert c['pair_word_array_bytes']==64 and c['shared_coefficient_bytes']==8 and c['free4_coefficient_bytes']==32 and c['pair_descriptor_bits']==467 and c['source_descriptor_bits']==16 and c['canonical_codebook_array_bytes']==11172*8;assert c['parent_array_bytes']==sum(arc[n+'_'+k].nbytes for n in tables for k in ('address','total','key','count'));assert c['pair_probability_archive_bytes']==(H/'PROBABILITIES.npz').stat().st_size;assert c['source_phi_valid_arrays_bytes']==2*(len(ta)+len(va));assert r['original_B52_result_sha256']==o.sha(R/'_glim_shared_field_learning_b52_20261001/RESULT.json');audit=dict(status='PASS',Counter_all_six_parents=True,coda_Unicode_JAMO_and_codec_all_11172=True,all_12_model_support_training_cost_gain_Compose_and_bounds=True,whole_SELECT_BPC=True,full_joint_cases=len(r['checks']),full_joint_max_error=maxerr,all_nonpair_nonhan_EOS_and_invalid_preserved=True,costs_checked=True,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit))
if __name__=='__main__':main()
