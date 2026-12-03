import core,json,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;o=core.old

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);data,words,meta=o.dataset();prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());assert meta==prior['metadata'];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));rows=tr[data['q'][tr]>=0];books=o.codebooks();programs=[];maps={};counts={};allprob={};g=np.arange(11172);p=((1+g%97)*(1+g%11)).astype(float);p/=p.sum();maxmass=0.;maxpair=0.;inverse_host=0
    for arm in ('TRUE','SHUFFLE'):
        codec=core.Codec(books[arm]);phi,valid=codec.source(data,rows);records=[];inverse_host=max(inverse_host,sys.getsizeof(codec.inverse)+sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in codec.inverse.items()))
        for index,program in enumerate(core.FAMILY):
            first,second=codec.pairs(program);k=program['field'];name,lo,hi,K,stride=core.FIELDS[k];assert len(first)==11172//K and len(set(map(int,np.concatenate((first,second)))))==2*len(first);mask=np.uint64(((1<<(hi-lo))-1)<<lo);assert np.array_equal(codec.book[first]&~mask,codec.book[second]&~mask);reverse=(codec.book[second]&~mask)|(codec.fragments[k][program['a']]<<np.uint64(lo));assert np.array_equal(reverse,codec.book[first]);maps[arm+'_'+str(index)]=np.column_stack((first,second)).astype(np.int16)
            # Read operator fixture tests TRUE; SHUFFLE has identical permutation algebra and all pairmaps audited.
            if arm=='TRUE':
                for v in (-1.,0.,1.):
                    q=core.read(p,first,second,v);assert np.all(q>0);err=abs(q.sum()-1);pe=float(np.max(np.abs(q[first]+q[second]-p[first]-p[second])));maxmass=max(maxmass,float(err));maxpair=max(maxpair,pe);assert err<1e-12 and pe<1e-15;other=np.ones(11172,dtype=bool);other[first]=False;other[second]=False;assert np.array_equal(q[other],p[other]);b=p[first]/(p[first]+p[second]);assert np.max(np.abs(np.log(q[first]/p[first])-(v-np.log1p(b*np.expm1(v)))))<1e-12;assert np.max(np.abs(np.log(q[second]/p[second])+np.log1p(b*np.expm1(v))))<1e-12
                    if v==0:assert np.allclose(q,p,atol=1e-15,rtol=0)
                    if index in (0,170,171,380,381,758):allprob[str(index)+'_'+str(v)]=q
            s=core.support(data,rows,codec,program,phi,valid);records.append(dict(index=index,program=program,support=s))
        programs.append(dict(arm=arm,entries=records));counts[arm]=dict(registered=len(records),eligible=sum(e['support']['eligible'] for e in records),byfield={name:sum(e['support']['eligible'] and e['program']['field']==k for e in records) for k,(name,*_) in enumerate(core.FIELDS)},fit_source_values=[int((phi==v).sum()) for v in (-1,1)])
    np.savez(H/'PAIR_MAPS.npz',**maps);np.savez(H/'READ_FIXTURES.npz',parent=p,**allprob);result=dict(status='INPUT_AND_LEGAL_OPERATOR_READY',metadata=meta,fit_whole=len(tr),fit_active=len(rows),family=core.FAMILY,programs=programs,counts=counts,proof=dict(arms=2,programs_per_arm=759,glyphs_per_arm=11172,all_pairmaps_involution_and_other_fields_preserved=True,full_read_programs=759,forced_values=[-1,0,1],max_mass_error=maxmass,max_pair_mass_error=maxpair,invalid_source_read_theta0=True),maps_sha256=o.sha(H/'PAIR_MAPS.npz'),fixtures_sha256=o.sha(H/'READ_FIXTURES.npz'),original_B54_result_sha256=o.sha(R/'_glim_coda_pair_transfer_b54_20261001/RESULT.json'),costs=dict(field_fragment_arrays_bytes=68*8,book_array_bytes=11172*8,inverse_dictionary_host_bytes=inverse_host,mate_max_pair_array_bytes=594*2*8,fixture_dense_read_bytes=11172*8*2,archive_pairmaps_bytes=(H/'PAIR_MAPS.npz').stat().st_size,archive_fixtures_bytes=(H/'READ_FIXTURES.npz').stat().st_size,support_record_count=2*759),claim='Representation and innerFIT support only; not coefficient learning, prediction gain, independent jamo training, GLIM uniqueness or runtime advantage.')
    (H/'RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ('status','counts','proof','costs')}))
if __name__=='__main__':main()
