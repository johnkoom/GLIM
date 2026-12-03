"""Explain saved losses only; no predictions, learning, or data changes."""
import core as c
import numpy as np

c.verify()
lock=c.load(c.H/'SAVED_REVIEW_LOCK.json')
for row in lock['files']:assert c.sha(row['path'])==row['sha256']
r=c.load(c.H/'RESULT.json');bits=np.asarray(r['bits']);ds=np.asarray([r['doc_bits'][d] for d in sorted(r['doc_bits'],key=int)])
rng=np.random.default_rng(11602);boot=ds[rng.integers(0,len(ds),size=(2000,len(ds)))].sum(axis=1)
pairs=[('FIXED_vs_R',0,1),('SUPPORT_vs_R',0,3),('SUPPORT_vs_FIXED',1,3),('SUPPORT_vs_GLOBAL',2,3)]
out={'status':'PASS_SAVED_SCORE_SCOPE','pairwise':{name:{'gain_bits':float(bits[i]-bits[j]),'document_bootstrap_ci_bits':np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist()} for name,i,j in pairs},
     'support_bins':{k:{'symbols':v['symbols'],'support_vs_fixed_gain_bits':v['bits'][1]-v['bits'][3],'support_vs_global_gain_bits':v['bits'][2]-v['bits'][3]} for k,v in r['support_bins'].items()},
     'scope':'Post-result decomposition of saved document losses; unchanged primary gate, no new scoring or fit.'}
for row in lock['files']:assert c.sha(row['path'])==row['sha256']
c.save('SAVED_SCORE_REVIEW.json',out);print(out)
