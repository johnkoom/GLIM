"""Independent all-corner maximum and occurrence-aware exclusion accounting."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;B77=ROOT/'_glim_binding_partition_b77_20261004';B79=ROOT/'_glim_joint_binding_b79_20261004';B80=ROOT/'_glim_certified_binding_b80_20261004';B81=ROOT/'_glim_context_guard_b81_20261004'
read=lambda p:json.loads(p.read_text(encoding='utf8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lock=read(H/'LOCK.json')
for n,v in lock['inputs'].items():assert sha(ROOT/n)==v,n
for n,v in lock['code'].items():assert sha(H/n)==v,n
result=read(H/'RESULT.json');count=next(m for m in read(B77/'MODEL.json') if m['kind']=='COUNT_ROUTE');lookup={tuple(k):np.array(w) for k,w in zip(count['keys'],count['weights'])}
han=lambda w:bool(w) and all(0xac00<=ord(ch)<=0xd7a3 for ch in w)
checks={};gainby={};corners=0
with np.load(H/'ORACLE_POINT_LIKELIHOODS.npz') as saved,np.load(H/'ACCESS.npz') as access:
    for split,symbols in [('TRAIN',44734),('EVAL',40088)]:
        rows=read(B77/(split+'_RECORDS.json'));p=[];reader_valid=[];time=[];hits=[];past=[];sources=[];doc=None
        for r in rows:
            if r['doc']!=doc:doc=r['doc'];past=[];sources=[]
            assert [w for k,w in sources[-8:][::-1]]==r['sources']
            actual_hit=np.array([j<len(r['sources']) and r['sources'][j]==r['w'] for j in range(8)]);assert actual_hit.tolist()==r['hit'];hits.append(actual_hit)
            readers=[i for i in range(max(0,len(past)-3),len(past)) if han(past[i])];reader_valid.append(bool(readers));eligible=np.zeros(8,bool)
            for j,(i,w) in enumerate(sources[-8:][::-1]):eligible[j]=any(i<q for q in readers)
            assert not eligible[0];time.append(eligible)
            weights=lookup.get(tuple(r['countkey']),np.array(count['global'])).copy();valid=np.array(r['valid']);assert valid.tolist()==[j<len(r['sources']) for j in range(8)];weights[0]+=weights[1:][~valid].sum();weights[1:][~valid]=0;p.append(weights)
            if han(r['w']):sources.append((len(past),r['w']));sources=sources[-8:]
            past.append(r['w'])
        p=np.array(p);hit=np.array(hits);time=np.array(time);reader_valid=np.array(reader_valid)
        assert sum(len(r['w'])+1 for r in rows)==symbols
        with np.load(B77/(split+'_L.npz')) as z:L=z['L']
        maximum=L.max(axis=1);T=np.exp(L-maximum[:,None]);root=(p*T).sum(axis=1);rootll=maximum+np.log(root);assert np.allclose(rootll,saved[split+'__COUNT_ROUTE'],atol=1e-10)
        baseline=p[:,0]*T[:,0];copy=p[:,1:].sum(axis=1);positive=hit.any(axis=1);kinds=['TRUE','TIME_ONLY','GLYPH','SINGLE_FIELD','SHUFFLE','JAMO']+(['TRUE_SWAP'] if split=='EVAL' else [])
        with np.load(B79/(split+'_MATCHES.npz')) as matches:
            maxima={}
            for kind in kinds:
                M=matches[kind];assert not M[:,:,0].any();best=root.copy();corners+=1+M.shape[1]*8
                for programme in range(M.shape[1]):
                    for j in range(8):
                        E=np.where(M[:,programme,j],baseline+copy*T[:,j+1],root);best=np.maximum(best,E)
                ll=maximum+np.log(best);maxima[kind]=ll;name=split+'__'+kind;assert np.allclose(ll,saved[name],rtol=0,atol=1e-10);allowed=M.any(axis=1);assert np.array_equal(allowed,access[name]);assert not np.any(allowed&~time);gainby[name]=float(((ll-rootll)/math.log(2)).sum())
                assert abs(gainby[name]-result[split+'_'+kind+'_upper_gain_bits'])<1e-8
                if kind=='TRUE':
                    reasons={'NOT_IN_SOURCE_POOL':0,'NO_VALID_READER':0,'NO_OLDER_CORRECT_SOURCE':0,'NO_FIELD_MATCH':0,'REACHABLE':0}
                    for i in range(len(rows)):
                        label='NOT_IN_SOURCE_POOL' if not positive[i] else 'NO_VALID_READER' if not reader_valid[i] else 'NO_OLDER_CORRECT_SOURCE' if not (hit[i]&time[i]).any() else 'NO_FIELD_MATCH' if not (hit[i]&allowed[i]).any() else 'REACHABLE';reasons[label]+=1
                    s=result[split+'_TRUE'];assert reasons==s['access_reason_counts'];assert sum(reasons.values())==len(rows)
                    gain=(ll-rootll)/math.log(2);nearest=hit[:,0];older=hit[:,1:].any(axis=1);only=nearest&~older;unseen=np.array([r['unseen_pool'] for r in rows]);docids=np.array([r['doc'] for r in rows])
                    assert s['copy_positive_chunks']==int(positive.sum()) and s['copy_positive_symbols']==sum(len(r['w'])+1 for r,v in zip(rows,positive) if v)
                    assert s['nearest_hit_chunks']==int(nearest.sum()) and s['nearest_only_hit_chunks']==int(only.sum()) and s['nearest_and_older_duplicate_hit_chunks']==int((nearest&older).sum()) and s['older_hit_chunks']==int(older.sum())
                    assert math.isclose(s['upper_gain_bits_vs_COUNT'],float(gain.sum()),abs_tol=1e-8);assert math.isclose(s['unseen_pool_upper_gain_bits'],float(gain[unseen].sum()),abs_tol=1e-8)
                    assert np.abs(gain[only]).max(initial=0)<1e-9 and np.abs(gain[~positive]).max(initial=0)<1e-9
                    assert abs(s['nearest_only_upper_gain_bits'])<1e-8 and abs(s['noncopy_word_upper_gain_bits'])<1e-8
                    for d,v in s['per_doc_upper_gain_bits'].items():assert math.isclose(v,float(gain[docids==int(d)].sum()),abs_tol=1e-8)
                    assert math.isclose(s['optimistic_loss_lower_bound_bits'],float(-ll.sum()/math.log(2)),abs_tol=1e-8);assert math.isclose(s['optimistic_loss_lower_bound_per_symbol'],float(-ll.sum()/math.log(2)/symbols),abs_tol=1e-12)
                    assert math.isclose(s['noncopy_word_COUNT_loss_bits'],float(-rootll[~positive].sum()/math.log(2)),abs_tol=1e-8)
                if kind=='TIME_ONLY':assert np.array_equal(allowed,time)
        assert np.array_equal(maxima['TRUE'],maxima['SINGLE_FIELD']) and np.array_equal(maxima['TRUE'],maxima['JAMO'])
        valid=np.array([r['valid'] for r in rows]);best=root.copy()
        for j in range(8):best=np.maximum(best,np.where(valid[:,j],baseline+copy*T[:,j+1],root))
        free=maximum+np.log(best);assert np.allclose(free,saved[split+'__FREE_POOL'],atol=1e-10);assert all(np.all(v<=free+1e-10) for v in maxima.values());assert math.isclose(result[split+'_FREE_POOL']['upper_gain_bits_vs_COUNT'],float(((free-rootll)/math.log(2)).sum()),abs_tol=1e-8)
        checks[split]=dict(symbols=symbols,chunks=len(rows),TRUE_SINGLE_JAMO_same_corner_ceiling=True,nearest_source_always_ineligible=True,exclusive_access_reason_total=len(rows),noncopy_fullword_likelihood_invariant=True)
        if split=='EVAL':
            for label,folder in [('B79',B79),('B80',B80),('B81',B81)]:
                with np.load(folder/'PREDICTIONS.npz') as pred:
                    assert np.allclose(pred['COUNT_ROUTE'],rootll,atol=1e-10)
                    for k in pred.files:
                        if k=='COUNT_ROUTE':continue
                        owner='TRUE' if k in ('GLOBAL_TRUE','TRUE_SHUF_GUARD','GUARD_REMOVED9') else k;actual=pred[k];assert np.all(actual<=maxima[owner]+1e-10),(label,k);s=result['current_model_bounds'][label+'__'+k];assert math.isclose(s['remaining_target_aware_upper_gap_bits'],float(((maxima[owner]-actual)/math.log(2)).sum()),abs_tol=1e-8)
assert result['status']=='OUTPUT_SCOPE_CEILING_VERIFIED' and read(H/'SMOKE.json')['status']=='PASS'
audit=dict(status='PASS',independent_all_expert_corner_maxima=True,corners_per_row_summed_over_split_kinds=corners,checks=checks,current_frozen_models_bounded=True,result_sha256=sha(H/'RESULT.json'),reused_B81_audit_sha256=sha(B81/'AUDIT.json'))
(H/'AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf8');print(json.dumps(audit))
