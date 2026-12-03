import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,hashlib,math
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
lock=json.loads((H/'SAVED_FIT_LOCK.json').read_text())
for e in lock['files']:assert hashlib.sha256(Path(e['path']).read_bytes()).hexdigest()==e['sha256']
fit=[0,9,13,24,28,32,38,49,53,69,80,84,88]
with np.load(R/'_glim_role_policy_b96_20261004'/'BANK.npz') as z:
 mask=np.isin(z['doc'],fit);docs=z['doc'][mask].copy();nc=z['noncopy'][mask].copy();symbols=z['symbols'][mask].copy()
with np.load(R/'_glim_frozen_four_completion_b107_20261006'/'FIT_PREDICTIONS.npz') as z:lf=z['FIELD_RELATION'].copy();lg=z['GLOBAL_OPERATOR'].copy()
assert len(lf)==len(docs)==4718 and int(nc.sum())==71 and int(symbols.sum())==20694
with np.load(R/'_glim_exact_learning_b106_20261006'/'FIT_PREDICTIONS.npz') as z:assert np.array_equal(z['FIELD_RELATION'],lf) and np.array_equal(z['GLOBAL_OPERATOR'],lg)
gain=(lf-lg)/math.log(2)
# Verify the repaired empty-valid rule and finite normalization, not an LM claim.
fixtures=[(np.array([1e6,-1e6]),np.array([False,False])),(np.array([1e6,0.,-1000.]),np.array([False,True,True]))]
for logits,valid in fixtures:
 top=float(np.max(logits[valid])) if valid.any() else 0.;w=np.exp(np.where(valid,logits-top,-np.inf));den=w.sum();q=np.divide(w,den,out=np.zeros_like(w),where=den>0)
 assert np.isfinite(q).all() and abs(q.sum()-float(valid.any()))<1e-12 and np.all(q[~valid]==0)
result=dict(status='PASS_IMMUTABLE_SAVED_FIT_LOSS_AND_EMPTY_VALID_RULE_SCOPE',rows=len(docs),symbols=int(symbols.sum()),noncopy_rows=int(nc.sum()),FIT_FIELD_minus_GLOBAL_bits=math.fsum(gain),noncopy_gain_bits=math.fsum(gain[nc]),outside_gain_bits=math.fsum(gain[~nc]),per_document=[dict(doc=v,gain_bits=math.fsum(gain[docs==v])) for v in fit],source_FIT_parent_predictions_byte_value_equal=True,empty_valid_guard_checked=True,new_prediction_calls=0,fit_updates=0,DIAG_scored=False,full_propagation_tables_complete=False,scope='Read original frozen stored FIT scores and BANK FIT masks only; no probability-table reconstruction or full raw/grouped diagnostic certificate; does not prove causal overconfidence or independent generalization')
(H/'SAVED_FIT_REVIEW.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({k:result[k] for k in ['status','FIT_FIELD_minus_GLOBAL_bits','noncopy_gain_bits','outside_gain_bits']}))
