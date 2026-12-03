"""Adapt frozen run/audit source text to the predeclared parent-exclusion diagnostic."""
import ast
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_sparse_relation_write_b127_20261007'
def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
run=(OLD/'run.py').read_text(encoding='utf-8')
run=once(run,'OLD=c.old.old.old.OLD','OLD=c.OLD')
run=once(run,'gb=c.parent.base_prob(g,prop);cb=c.parent.base_prob(conf,prop)','gb=c.parent.base_prob(g,prop);cb=c.parent.base_prob(conf,prop);gb=c.credit_parents(docs,g,gb,cb,conf)')
run=once(run,"name=mode+'_'+policy+'_'+kind","name='RLOO_'+mode+'_'+policy+'_'+kind")
run=run.replace("'_glim_partial_output_merge_b126_20261007'","'_glim_sparse_relation_write_b127_20261007'")
run=once(run,'range(19)','range(31)').replace('c.NAMES[19:]','c.NAMES[31:]')
run=once(run,'q[:,19+i],q[:,27+i]','q[:,31+i],q[:,39+i]')
audit=(OLD/'audit.py').read_text(encoding='utf-8').replace('b127_','b128_')
needle="gb=np.array([ref.prior(pr,r[4],r[2]) for r in g]);cb=np.array([ref.prior(pr,r[4],r[2]) for r in c]);bb=np.array([ref.prior(full,r[4],r[2]) for r in b])"
audit=once(audit,needle,needle+'\n'+(H/'audit_parent_insert.py.in').read_text(encoding='utf-8'))
audit=once(audit,"m=models[mode+'_'+policy+'_'+kind]","m=models['RLOO_'+mode+'_'+policy+'_'+kind]")
audit=once(audit,"with np.load(ROOT/'_glim_partial_output_merge_b126_20261007'/'PREDICTIONS.npz')","with np.load(ROOT/'_glim_sparse_relation_write_b127_20261007'/'PREDICTIONS.npz')")
audit=once(audit,'range(19)','range(31)').replace('names[19:]','names[31:]').replace('pred[:,19:]','pred[:,31:]')
audit=once(audit,'actual[:,19+i],actual[:,27+i]','actual[:,31+i],actual[:,39+i]')
audit=once(audit,'range(31) if i not in (22,30)','range(43) if i not in (34,42)')
audit=once(audit,"r['equivalent_JAMO_reference_excluded']==30","r['equivalent_JAMO_reference_excluded']==42")
audit=once(audit,'default_rng(12701)','default_rng(12801)').replace('sample[:,22,None]','sample[:,34,None]')
audit=once(audit,'bpc[i]-bpc[22]','bpc[i]-bpc[34]')
audit=once(audit,"'LIMITED_SPARSE_RELATION_WRITE_GAIN' if gate else 'NO_GAIN_IN_SPARSE_RELATION_WRITE_SCOPE'","'LIMITED_PARENT_EXCLUDED_CREDIT_GAIN' if gate else 'NO_GAIN_IN_PARENT_EXCLUDED_CREDIT_SCOPE'")
audit=once(audit,"'scope':'Independent MERGE-only versus MERGE/DROP and WHOLE versus PARTIAL replay; inherited19 refs B126 audit chain'","'scope':'Six independent excluded-parent count and prior reconstructions plus sparse relation replay; inherited31 refs B127 audit chain'")
audit=once(audit,"'merge_evaluations_checked':pairchecks","'credit_parent_fits_checked':6,'parent_count_cells_checked':parentcells,'excluded_prior_values_checked':int(gb.size),'parent_prior_max_logerror':parenterr,'full_OOF':False,'merge_evaluations_checked':pairchecks")
for name,s in [('run.py',run),('audit.py',audit)]:
    ast.parse(s);assert not (H/name).exists();(H/name).write_text(s,encoding='utf-8')
print('SOURCES_ASSEMBLED_NO_NATURAL_EXECUTION')
