"""Read-only decomposition of saved document losses and report-field checks."""
import core as c
import numpy as np

c.verify()
lock=c.load(c.H/'SAVED_REVIEW_LOCK.json')
for row in lock['files']:assert c.sha(row['path'])==row['sha256']
r=c.load(c.H/'RESULT.json');out={}
for scope in ['nested','development']:
    score=r[scope];bits=np.asarray(score['bits']);n=score['symbols']
    assert np.allclose((bits[:3]-bits[3])/n,score['support_vs_reference_bpc'],rtol=0,atol=1e-12)
    ds=np.asarray([score['doc_bits'][d] for d in sorted(score['doc_bits'],key=int)])
    rng=np.random.default_rng(11502);boot=ds[rng.integers(0,len(ds),size=(2000,len(ds)))].sum(axis=1)
    strongest=boot[:,:3].min(axis=1)-boot[:,3]
    ci=np.quantile(strongest,[.025,.975]);passed=bool(np.all((bits[:3]-bits[3])/n>=.002) and ci[0]>0)
    assert passed==score['quality_gate']
    out[scope]={'scope':'Saved-score exploratory decomposition; no new fit or scoring.',
                'support_minus_loss_reference_gain_bits':dict(zip(c.NAMES[:3],(bits[:3]-bits[3]).tolist())),
                'pairwise_gain_ci_bits':{name:np.quantile(boot[:,i]-boot[:,3],[.025,.975]).tolist() for i,name in enumerate(c.NAMES[:3])},
                'bootstrap_strongest_reference_counts':{name:int(np.sum(np.argmin(boot[:,:3],axis=1)==i)) for i,name in enumerate(c.NAMES[:3])},
                'strongest_ci_matches':bool(np.allclose(ci,score['strongest_doc_ci'],rtol=0,atol=1e-7))}
assert r['new_input_signal_proven']==r['selection_gate']==(r['nested']['quality_gate'] and r['development']['quality_gate'])
assert r['status']==('LIMITED_SELECTION_GAIN' if r['selection_gate'] else 'NO_GAIN_IN_PREFIX_SELECTION_SCOPE')
assert r['stage2_percent']==83 and r['goal_percent']==0 and r['independent_final_test'] is False and r['fit_models']==13
for row in lock['files']:assert c.sha(row['path'])==row['sha256']
out['status']='PASS_SAVED_REPORT_FIELDS_AND_DOCUMENT_DECOMPOSITION'
c.save('SAVED_SCORE_REVIEW.json',out)
print(out)
