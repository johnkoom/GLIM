"""Post-result frozen-model scope repair: runtime gate zero and missing CV."""
import core as c
import json,math

c.verify();before=c.load(c.H/'MODEL_FREEZE.json')
for n,v in before.items():assert c.sha(c.H/(n+'.json'))==v
post=c.load(c.H/'POSTCHECK_LOCK.json')
for x in post['files']:assert c.sha(x['path'])==x['sha256']
c.make_codec();perm=c.load(c.H/'PERMUTATION.json')
projected={name:{} for name,a in c.parent.LAYERS}
state=(c.START,ord('가'),('가',),())
table=c.compile_hist({ord('가'):100,ord('개'):100})
models={m:{c.context(m,state[1],perm):table} for m in ['STATIC','TOKEN','TRUE','JAMO','SHUFFLE']}
tests=[]
for y,label in [(ord('까'),'C_missing'),(ord('갸'),'C_present_CV_missing')]:
    b=c.prior(projected,state,y);cc,v,t=c.FIELDS[y-0xac00]
    nc=table['C'].get(cc,0);ncv=table['CV'].get((cc,v),0)
    assert ncv==0 and table['glyph'].get(y,0)==0
    if label=='C_missing':assert nc==0
    else:assert nc>0
    pc=(nc+64*b[2]/b[1])/(table['N']+64)
    pv=(ncv+64*b[3]/b[2])/(nc+64)
    actual_pt=c.structured(table,y,b)/(b[1]*pc*pv)
    assert abs(actual_pt-b[0]/b[3])<1e-14
    if nc==0:assert abs(pv-b[3]/b[2])<1e-14
    tests.append({'kind':label,'glyph':chr(y),'T_prior_fallback_checked':True})
original=c.GATE
try:
    c.GATE=0.
    gate_cases=[]
    for y in [ord('가'),ord('까'),ord('갸'),32,c.EOS]:
        values=c.predict(models,projected,state,y,perm)
        assert all(v==values[0] for v in values)
        gate_cases.append(y)
finally:c.GATE=original
empty={m:{} for m in models}
for y in [ord('가'),ord('갸')]:
    values=c.predict(empty,projected,state,y,perm)
    assert all(v==values[0] for v in values)
for n,v in before.items():assert c.sha(c.H/(n+'.json'))==v
c.verify()
c.save('POSTCHECK.json',{'status':'PASS_FROZEN_RUNTIME_FALLBACK_SCOPE','timing':'post-result supplementary check',
                        'synthetic_counts_only':True,'missing_branch_tests':tests,
                        'runtime_gate_zero_queries':gate_cases,'empty_context_runtime_checked':True,
                        'natural_refit_or_rescore':False,'all_frozen_hashes_unchanged':True,
                        'original_audit_counter_scope':'unseen_C_CV_fallback_cases counts C-missing occurrences only; no separate CV-only count'})
print(json.dumps({'postcheck':'PASS','missing_branches':2,'runtime_gate_zero_queries':5,'natural_refit':False}))
