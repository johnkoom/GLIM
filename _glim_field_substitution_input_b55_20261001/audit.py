"""Independent Unicode role substitutions, direct posterior and Counter support."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,itertools,json,math
from collections import Counter
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b26_string_reference',R/'_glim_bit_mask_tree_b26_20261001/audit.py');o=importlib.util.module_from_spec(s);s.loader.exec_module(o)
SIZES=(19,21,28);FAMILY=[dict(field=k,a=a,b=b) for k,K in enumerate(SIZES) for a,b in itertools.combinations(range(K),2)]

def coords(books,arm):
    from glim_encoder import decode_syllable
    values=[]
    for word in books[arm]:
        i=ord(decode_syllable(word))-0xac00;values.append((i//588,i%588//28,i%28))
    assert len(set(values))==11172;return np.asarray(values,dtype=np.int16)

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());assert o.sha(H/'PAIR_MAPS.npz')==r['maps_sha256'] and o.sha(H/'READ_FIXTURES.npz')==r['fixtures_sha256'];data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));rows=tr[data['q'][tr]>=0];assert len(tr)==r['fit_whole'] and len(rows)==r['fit_active'];assert r['family']==FAMILY and len(FAMILY)==759;books=o.books();maps=np.load(H/'PAIR_MAPS.npz',allow_pickle=False);fixtures=np.load(H/'READ_FIXTURES.npz',allow_pickle=False);p=fixtures['parent'];g=np.arange(11172);expected=((1+g%97)*(1+g%11)).astype(float);expected/=expected.sum();assert np.array_equal(expected,p);proofcount=0;readcount=0;maxerr=0.;doc=data['doc'][rows];y=data['y'][rows];source=data['c1'][rows];valid=(data['q'][rows]>0)&(source>=0xac00)&(source<=0xd7a3);han=(y>=0xac00)&(y<=0xd7a3)
    for arm,saved in zip(('TRUE','SHUFFLE'),r['programs']):
        assert arm==saved['arm'];C=coords(books,arm);inverse={tuple(map(int,c)):i for i,c in enumerate(C)};phi=np.zeros(len(rows),dtype=np.int8);phi[valid]=np.where(C[source[valid]-0xac00,2]!=0,1,-1);assert np.all(phi[~valid]==0);targetC=np.full((len(rows),3),-1,dtype=np.int16);targetC[han]=C[y[han]-0xac00];eligible=[]
        if arm=='TRUE':
            native=np.arange(11172);assert np.array_equal(C[:,0],native//588) and np.array_equal(C[:,1],native%588//28) and np.array_equal(C[:,2],native%28)
            for i,code in enumerate(books['TRUE']):assert bool(int(code[-23:],2))==(C[i,2]!=0) and bool(int(books['JAMO'][i][-41]))==(C[i,2]==0)
        for i,(program,entry) in enumerate(zip(FAMILY,saved['entries'])):
            assert entry['index']==i and entry['program']==program;k,a,b=program['field'],program['a'],program['b'];first=np.flatnonzero(C[:,k]==a);new=C[first].copy();new[:,k]=b;second=np.asarray([inverse[tuple(map(int,row))] for row in new]);savedmap=maps[arm+'_'+str(i)];assert np.array_equal(savedmap[:,0],first) and np.array_equal(savedmap[:,1],second);assert len(first)==11172//SIZES[k];assert np.array_equal(C[first][:,[j for j in range(3) if j!=k]],C[second][:,[j for j in range(3) if j!=k]]);back=C[second].copy();back[:,k]=a;assert np.array_equal(back,C[first]);proofcount+=len(first)*2
            changed=valid&((targetC[:,k]==a)|(targetC[:,k]==b));ix=np.flatnonzero(changed);ct=Counter((int(phi[j]),int(targetC[j,k]),int(doc[j])) for j in ix);counts=[];dcounts=[]
            for sv in (-1,1):
                for tv in (a,b):counts.append(sum(n for (s,t,d),n in ct.items() if s==sv and t==tv));dcounts.append(sum(s==sv and t==tv for s,t,d in ct))
            N=sum(counts);sc=[sum(counts[:2]),sum(counts[2:])];tc=[counts[0]+counts[2],counts[1]+counts[3]];passed=N>=2048 and min(sc)>=512 and min(tc)>=512 and min(counts)>=128 and min(dcounts)>=2;stats=dict(N=N,cells=counts,cell_docs=dcounts,source_counts=sc,target_counts=tc,eligible=bool(passed));assert stats==entry['support'];eligible.append(passed)
            if arm=='TRUE':
                for v in (-1.,0.,1.):
                    fraction=1/(1+p[second]/p[first]*math.exp(-v));mass=p[first]+p[second];q=p.copy();q[first]=mass*fraction;q[second]=mass*(1-fraction);assert np.all(q>0) and abs(q.sum()-1)<1e-12;assert np.max(np.abs(q[first]+q[second]-mass))<1e-15;other=np.ones(11172,dtype=bool);other[first]=False;other[second]=False;assert np.array_equal(q[other],p[other]);b0=p[first]/mass;logratio_a=v-np.log(1-b0+b0*math.exp(v));logratio_b=-np.log(1-b0+b0*math.exp(v));assert np.max(np.abs(np.log(q[first]/p[first])-logratio_a))<1e-12 and np.max(np.abs(np.log(q[second]/p[second])-logratio_b))<1e-12;readcount+=1
                    key=str(i)+'_'+str(v)
                    if key in fixtures:
                        err=float(np.max(np.abs(q-fixtures[key])));assert err<1e-15;maxerr=max(maxerr,err)
                    if v==0:assert np.allclose(q,p,atol=1e-15,rtol=0)
        counts=r['counts'][arm];assert counts['registered']==759 and counts['eligible']==sum(eligible) and counts['fit_source_values']==[int((phi==v).sum()) for v in (-1,1)];assert counts['byfield']=={name:sum(eligible[i] and FAMILY[i]['field']==k for i in range(759)) for k,name in enumerate(('CHO','JUNG','JONG'))}
    assert r['status']=='INPUT_AND_LEGAL_OPERATOR_READY';costs=r['costs'];assert costs['field_fragment_arrays_bytes']==68*8 and costs['book_array_bytes']==11172*8 and costs['mate_max_pair_array_bytes']==594*16 and costs['fixture_dense_read_bytes']==11172*16 and costs['support_record_count']==1518;assert costs['archive_pairmaps_bytes']==(H/'PAIR_MAPS.npz').stat().st_size and costs['archive_fixtures_bytes']==(H/'READ_FIXTURES.npz').stat().st_size;assert r['original_B54_result_sha256']==o.sha(R/'_glim_coda_pair_transfer_b54_20261001/RESULT.json');out=dict(status='PASS',all_1518_native_pairmaps_match_Unicode=True,pair_glyph_visits=proofcount,all_1518_Counter_support_records=True,all_2277_reference_full_Read_mass_and_target_ratios=True,stored_fixture_max_error=maxerr,canonical_JAMO_equivalence_and_codec_roundtrip=True,source_invalid_phi0=True,cost_arrays_and_archives=True,no_natural_training_or_quality_claim=True,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
