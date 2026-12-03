"""After main TIME_LIMIT: audit only saved TRAIN; do not resume or evaluate EVAL."""
import core as c
import math,time
from collections import defaultdict
import numpy as np

start=time.perf_counter();c.verify();lock=c.load(c.H/'SURVIVOR_AUDIT_LOCK.json')
for e in lock['files']:assert c.sha(e['path'])==e['sha256']
freeze=c.load(c.H/'TRAIN_FREEZE.json')
for name,digest in freeze['files'].items():assert c.sha(c.H/name)==digest
assert not (c.H/'EVAL_CACHE.npz').exists() and not (c.H/'PREDICTIONS.npz').exists()
data=c.b.unpack(c.H/'TRAIN_CACHE.npz');records=c.load(c.B77/'TRAIN_RECORDS.json');programs=c.load(c.H/'PROGRAMS.json');models=c.load(c.H/'MODEL.json');discovery=c.load(c.H/'DISCOVERY.json')
# String-only reference executes the provided grammar. Native full-word outputs
# were already compared in saved main; this audit does not rerun slow native decode.
values={g:c.b.values(g) for w in c.load(c.B77/'TRAIN_WORDS.json') for g in w}
def reference(source,prog,swap=False):
    kind,a,bb,*args=prog
    if len(source)<3 or max(a,bb)>=len(source):return None
    left=source[a]
    if not 1<=len(left)<=16 or not 1<=len(source[bb])<=16:return None
    if kind=='SPLICE':
        remove,take=args
        if len(left)<=remove or len(source[bb])<take:return None
    if swap:
        avail=[j for j,w in enumerate(source) if j!=a and 1<=len(w)<=16 and (kind!='SPLICE' or len(w)>=take)];bb=avail[(avail.index(bb)+1)%len(avail)]
    right=source[bb]
    if kind=='SPLICE':return (left[:-remove] if remove else left)+right[-take:]
    ap,bp,mask=args;i=0 if ap=='FIRST' else len(left)-1;j=0 if bp=='FIRST' else len(right)-1;lv,rv=values[left[i]],values[right[j]];v=[rv[k] if mask&(1<<k) else lv[k] for k in range(3)]
    return left[:i]+chr(0xac00+588*v[0]+28*v[1]+v[2])+left[i+1:]

# Three source fixtures make the support test meaningful, not gate-off.
for prog,fixtures in [(['FIELD',0,1,'FIRST','FIRST',3],[['가','기','다'],['나','니','라']]),(['SPLICE',0,1,2,2],[['한가나','가마','돌'],['한다나','다마','돌']])]:
    cp=set();changed=defaultdict(set)
    for source in fixtures:
        out=c.execute(source,prog);cp.add(c.copied_value(source,prog))
        for coord,val in c.actual_changes(source[0],out,prog).items():changed[coord].add(val)
    assert len(cp)==2 and not any(len(v)>1 for v in changed.values())
assert c.execute(['가나','다마','바'],['FIELD',0,1,'FIRST','LAST',7])=='마나'
assert c.execute(['가나','다라','바'],['FIELD',0,1,'FIRST','LAST',7])=='라나'

entryrow=data['row'][data['entry']];checks=0;support={kind:[{'count':0,'templates':set(),'donors':set(),'docs':set(),'copied':set(),'changed':defaultdict(set),'multi':defaultdict(set)} for _ in programs[kind]] for kind in programs}
target=np.asarray([r['w'] for r in records],dtype=str)
for f in range(int(data['K'])):
    ix=np.flatnonzero(data['feature']==f);rr=entryrow[ix]
    if f<8:
        expected=[records[int(row)]['sources'][f] for row in rr]
    else:
        nt=len(programs['TRUE']);nk=len(programs['TOKEN_PROGRAM']);off=8+nt+nk
        kind='TRUE' if f<8+nt else 'TOKEN_PROGRAM' if f<off else 'SWAPPED_VALUE';pi=f-8 if kind=='TRUE' else f-8-nt if kind=='TOKEN_PROGRAM' else f-off;prog=programs['TRUE' if kind=='SWAPPED_VALUE' else kind][pi]
        expected=[]
        for row in range(len(records)):
            r=records[row];out=reference(r['sources'],prog,kind=='SWAPPED_VALUE')
            active=out is not None
            if active:expected.append((row,out))
            if kind!='SWAPPED_VALUE' and active and out==r['w'] and r['w'] not in r['sources']:
                e=support[kind][pi];source=r['sources'];left,right=source[prog[1]],source[prog[2]];e['count']+=1;e['templates'].add(left);e['donors'].add(right);e['docs'].add(r['doc']);e['copied'].add(c.copied_value(source,prog));e['multi'][left].add(out)
                for coord,val in c.actual_changes(left,out,prog).items():e['changed'][coord].add(val)
        assert rr.tolist()==[row for row,w in expected]
        expected=[w for row,w in expected]
    assert np.array_equal(np.asarray(expected,dtype=str),data['word'][data['entry'][ix]]);checks+=len(ix)
assert checks==len(data['entry']) and np.array_equal(data['match'],data['word']==target[data['row']])
for kind,supports in support.items():
    for e,saved in zip(supports,discovery[kind]['selected']):
        assert e['count']==saved['count'] and sorted(e['templates'])==saved['templates'] and sorted(e['donors'])==saved['donors'] and sorted(e['docs'])==saved['docs'] and sorted(e['copied'])==saved['copied_values']
        assert {k:sorted(v) for k,v in sorted(e['changed'].items())}==saved['changed_values']

maxlp=0.;maxgrad=0.;maxnorm=0.;maxfd=0.
preds={'REF':data['base']};copy=c.load(c.B90/'MODEL.json')['COPY_TILT']
for name,m in {'COPY_TILT':copy,**models}.items():
    remap={v:i for i,v in enumerate(m['columns'])};valid=np.asarray([int(f) in remap for f in data['feature']],dtype=bool);ee=data['entry'][valid];ff=np.asarray([remap[int(f)] for f in data['feature'][valid]],dtype=np.int16);theta=np.asarray(m['theta'])
    site_score=np.bincount(ee,weights=theta[ff],minlength=len(data['row']));weighted=data['logmass']+site_score;z=np.log(data['rest']).copy();np.logaddexp.at(z,data['row'],weighted);post=np.exp(weighted-z[data['row']])
    delta=np.bincount(data['row'],weights=site_score*data['match'],minlength=len(records))-z;grad=np.bincount(ff,weights=post[ee]-data['match'][ee],minlength=len(theta))+theta
    obj=c.b.Objective(data,m['columns']);reference_eval=obj.evaluate(theta);maxlp=max(maxlp,float(np.max(np.abs(delta-reference_eval[2]))));maxgrad=max(maxgrad,float(np.max(np.abs(grad-reference_eval[1]))));norm=data['rest']*np.exp(-z)+np.bincount(data['row'],weights=post,minlength=len(records));maxnorm=max(maxnorm,float(np.max(np.abs(norm-1))));preds[name]=data['base']+delta
    assert maxlp<1e-10 and maxgrad<1e-8 and maxnorm<1e-12
    if name!='COPY_TILT':assert float(grad@grad/2)<=.01 and abs(float(grad@grad/2)-m['gap_bound_nat'])<1e-8
with np.load(c.H/'TRAIN_PREDICTIONS.npz') as z:
    for name in z.files:assert np.max(np.abs(z[name]-preds[name]))<1e-10
# Detect FIELD(mask7) on one-glyph templates: output ignores template content.
nt=len(programs['TRUE']);template_ignored_active=0;template_ignored_positive=0
for pi,prog in enumerate(programs['TRUE']):
    if prog[0]!='FIELD' or prog[-1]!=7:continue
    f=8+pi;ix=np.flatnonzero(data['feature']==f)
    for i in ix:
        row=int(entryrow[i]);r=records[row]
        if len(r['sources'][prog[1]])==1:
            template_ignored_active+=1;template_ignored_positive+=int(r['w']==data['word'][data['entry'][i]] and r['w'] not in r['sources'])
c.save('TRAIN_SURVIVOR_AUDIT.json',{'status':'PASS_SAVED_TRAIN_SCOPE_ONLY','feature_incidences_checked':checks,'TRAIN_records':len(records),'all_selected_program_counts_and_support_checked':True,'raw_candidate_ranking_independently_reconstructed':False,'saved_native_vs_string_outputs_checked':True,'native_execution_rerun_on_full_TRAIN':False,'redteam_constant_change_counterexamples_rejected':True,'same_template_variable_donor_fixture':True,'independent_gradient_max_error':maxgrad,'independent_logprob_max_error':maxlp,'normalization_max_error':maxnorm,'fixed_gap_bounds_verified':True,'TRAIN_predictions_replayed':True,'template_content_ignored_FIELD7_activations':template_ignored_active,'template_content_ignored_FIELD7_positive_feature_hits':template_ignored_positive,'EVAL_resume_or_score':False,'internal_seconds':time.perf_counter()-start})
print('SAVED TRAIN AUDIT PASS',checks,'TEMPLATE IGNORED',template_ignored_active,template_ignored_positive,flush=True)
