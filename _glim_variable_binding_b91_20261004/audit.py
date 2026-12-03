import core as c
import math,time,pickle
from collections import defaultdict
import numpy as np

start=time.perf_counter();c.verify();freeze=c.load(c.H/'TRAIN_FREEZE.json')
for name,digest in freeze['files'].items():assert c.sha(c.H/name)==digest
programs=c.load(c.H/'PROGRAMS.json');models=c.load(c.H/'MODEL.json');discovery=c.load(c.H/'DISCOVERY.json');known=set(c.load(c.B77/'TRAIN_WORDS.json'))
pairwords=c.load(c.H/'PAIR_WORDS.json');ids={w:i+1 for i,w in enumerate(pairwords)}
with np.load(c.H/'PAIR_CODES.npz') as z:radix=int(z['radix']);pairs=set(map(int,z['codes']))

# The red team's two copied-value-but-constant-change counterexamples.
fprog=['FIELD',0,1,'FIRST','FIRST',3];sprog=['SPLICE',0,1,2,2]
for prog,fixtures in [(fprog,[['가','기','다'],['나','니','라']]),(sprog,[['한가나','가마','돌'],['한다나','다마','돌']])]:
    copied=set();changed=defaultdict(set)
    for source in fixtures:
        out=c.execute(source,prog);assert out==c.reference_execute(source,prog);copied.add(c.copied_value(source,prog))
        for coord,val in c.actual_changes(source[0],out,prog).items():changed[coord].add(val)
    assert len(copied)==2 and not any(len(v)>=2 for v in changed.values())
vprog=['FIELD',0,1,'FIRST','LAST',7]
assert c.execute(['가나','다마','바'],vprog)=='마나' and c.execute(['가나','다라','바'],vprog)=='라나'
assert c.execute(['가나','다마','바'],vprog,True)=='바나'

# Independent discovery: explicit string substitutions, rather than the main
# required-field mask inference. All candidate counts and supports reconstructed.
book={}
def record(prog,source,r):
    key=tuple(prog);e=book.setdefault(key,{'count':0,'templates':set(),'donors':set(),'docs':set(),'copied':set(),'changed':defaultdict(set),'by_template':defaultdict(set)})
    e['count']+=1;e['templates'].add(source[prog[1]]);e['donors'].add(source[prog[2]]);e['docs'].add(r['doc']);e['copied'].add(c.copied_value(source,prog));e['by_template'][source[prog[1]]].add(r['w'])
    for coord,val in c.actual_changes(source[prog[1]],r['w'],prog).items():e['changed'][coord].add(val)
trainrecords=c.load(c.B77/'TRAIN_RECORDS.json');paircheck=set()
for r in trainrecords:
    source=r['sources'];target=r['w']
    if len(source)<3:continue
    for a,left in enumerate(source):
        if not c.eligible_word(left):continue
        for bb,right in enumerate(source):
            if bb!=a and c.eligible_word(right):paircheck.add(ids[left]*radix+ids[right])
    if not c.b.han(target) or target in source:continue
    for a,left in enumerate(source):
        if not c.eligible_word(left):continue
        if len(left)==len(target):
            for ap in ('FIRST','LAST'):
                i=c.pos(left,ap)
                if left[i]==target[i] or left[:i]!=target[:i] or left[i+1:]!=target[i+1:]:continue
                lv=c.b.values(left[i])
                for bb,right in enumerate(source):
                    if bb==a or not c.eligible_word(right):continue
                    for bp in ('FIRST','LAST'):
                        rv=c.b.values(right[c.pos(right,bp)])
                        for mask in range(1,8):
                            vv=[rv[k] if mask&(1<<k) else lv[k] for k in range(3)];glyph=chr(0xac00+vv[0]*588+vv[1]*28+vv[2])
                            if left[:i]+glyph+left[i+1:]==target:record(['FIELD',a,bb,ap,bp,mask],source,r)
        for remove in (0,1,2):
            if len(left)<=remove:continue
            prefix=left[:len(left)-remove]
            for take in (1,2,3):
                if len(prefix)+take!=len(target):continue
                for bb,right in enumerate(source):
                    if bb!=a and c.eligible_word(right) and len(right)>=take and prefix+right[-take:]==target:record(['SPLICE',a,bb,remove,take],source,r)
assert pairs==paircheck and len(ids)+1==radix
eligible=[k for k,e in book.items() if e['count']>=2 and len(e['templates'])>=2 and len(e['donors'])>=2 and len(e['docs'])>=2 and len(e['copied'])>=2 and any(len(v)>=2 for v in e['changed'].values())]
for arm in ('TRUE','TOKEN_PROGRAM'):
    possible=eligible if arm=='TRUE' else [k for k in eligible if k[0]=='SPLICE' or k[-1]==7]
    selected=sorted(possible,key=lambda k:(-book[k]['count'],k))[:24];assert [list(k) for k in selected]==programs[arm]
    assert len(possible)==discovery[arm]['eligible_candidates']
    for key,saved in zip(selected,discovery[arm]['selected']):
        e=book[key];assert e['count']==saved['count'] and sorted(e['templates'])==saved['templates'] and sorted(e['donors'])==saved['donors'] and sorted(e['docs'])==saved['docs'] and sorted(e['copied'])==saved['copied_values']
        assert {k:sorted(v) for k,v in sorted(e['changed'].items())}==saved['changed_values']
        assert sum(len(v)>1 for v in e['by_template'].values())==saved['same_template_multiple_output_groups']

def independent(data,theta,columns):
    remap={int(v):i for i,v in enumerate(columns)};selected=np.asarray([int(f) in remap for f in data['feature']],dtype=bool);entry=data['entry'][selected];feature=np.asarray([remap[int(f)] for f in data['feature'][selected]],dtype=np.int32)
    score=np.bincount(entry,weights=theta[feature],minlength=len(data['row']));weighted=data['logmass']+score;z=np.log(data['rest']).copy();np.logaddexp.at(z,data['row'],weighted)
    post=np.exp(weighted-z[data['row']]);grad=np.bincount(feature,weights=post[entry]-data['match'][entry],minlength=len(columns))+theta
    delta=np.bincount(data['row'],weights=score*data['match'],minlength=len(data['base']))-z
    norm=data['rest']*np.exp(-z)+np.bincount(data['row'],weights=post,minlength=len(z))
    return delta,grad,float(np.max(np.abs(norm-1)))

maxlp=0.;maxgrad=0.;maxnorm=0.;maxfd=0.;maxmass=0.;recordschecked=0;refpred=None
with (c.B89/'PARENTS.pkl').open('rb') as f:raw=pickle.load(f)
D=c.p.boundary_distribution();parent=c.b.AggregateParent(raw,sorted(D));model,lookup=c.b.models();reg=c.load(c.B71/'REGISTRY.json');fold={doc:i for i,docs in enumerate(reg['parent_docs']) for doc in docs}
for split in ('TRAIN','EVAL'):
    data=c.b.unpack(c.H/(split+'_CACHE.npz'));records=c.load(c.B77/(split+'_RECORDS.json'));context,symbols=c.b.contexts(split);byrow=[{} for _ in records]
    for e,f in zip(data['entry'],data['feature']):
        row=int(data['row'][e]);assert int(f) not in byrow[row];byrow[row][int(f)]=str(data['word'][e])
    for row,r in enumerate(records):
        source=r['sources'];expected={j:w for j,w in enumerate(source)};feature=8;hit=False;newhit=False
        for kind in ('TRUE','TOKEN_PROGRAM','SWAPPED_VALUE'):
            plist=programs['TRUE'] if kind=='SWAPPED_VALUE' else programs[kind]
            for prog in plist:
                out=c.reference_execute(source,prog,kind=='SWAPPED_VALUE');assert out==c.execute(source,prog,kind=='SWAPPED_VALUE')
                if out is not None:expected[feature]=out
                if kind=='TRUE' and out==r['w'] and r['w'] not in source:
                    hit=True;newhit|=c.novel_pair(source[prog[1]],source[prog[2]],ids,radix,pairs)
                feature+=1
        assert expected==byrow[row] and bool(data['generated'][row])==hit and bool(data['newgenerated'][row])==newhit
        nov=len(source)>=3 and any(c.novel_pair(l,rr,ids,radix,pairs) for a,l in enumerate(source) if c.eligible_word(l) for bb,rr in enumerate(source) if a!=bb and c.eligible_word(rr))
        assert bool(data['newpair'][row])==nov;recordschecked+=1
    assert np.array_equal(data['match'],data['word']==np.asarray([r['w'] for r in records],dtype=str)[data['row']])
    if split=='TRAIN':assert not data['newpair'].any()
    for row in sorted(set(np.linspace(0,len(records)-1,32,dtype=int))):
        r=records[row];s=context[(r['doc'],r['pos'])];mode=1-fold[r['doc']] if split=='TRAIN' else 'CHAR_MIX'
        # Deterministic bounded compiler check includes COPY and every program word at the probe.
        words=sorted(set(byrow[row].values()));query=parent.query(s,words,mode)
        for word in words:
            direct=c.p.Parent.word(parent,s,word,mode,sorted(D));aggregate=math.exp(query[word]);maxmass=max(maxmass,abs(aggregate-direct['mass']));assert maxmass<1e-12
    preds={'REF':data['base']};copy=c.load(c.B90/'MODEL.json')['COPY_TILT'];arms={'COPY_TILT':copy,**models}
    for name,m in arms.items():
        theta=np.asarray(m['theta']);cols=m['columns'];delta,gradient,norm=independent(data,theta,cols);maxnorm=max(maxnorm,norm);obj=c.b.Objective(data,cols);out=obj.evaluate(theta);maxlp=max(maxlp,float(np.max(np.abs(delta-out[2]))));maxgrad=max(maxgrad,float(np.max(np.abs(gradient-out[1]))));preds[name]=data['base']+delta
        assert maxlp<1e-10 and maxgrad<1e-8 and maxnorm<1e-12
        if split=='TRAIN' and name!='COPY_TILT':
            assert float(gradient@gradient/2)<=.01 and abs(float(gradient@gradient/2)-m['gap_bound_nat'])<1e-8
            t=np.linspace(-.2,.3,len(theta));g=obj.evaluate(t)[1]
            # Prespecified eight evenly spaced coefficient probes include COPY and programs.
            for j in sorted(set(np.linspace(0,len(theta)-1,min(8,len(theta)),dtype=int))):
                plus=t.copy();minus=t.copy();plus[j]+=1e-5;minus[j]-=1e-5;fd=(obj.evaluate(plus)[0]-obj.evaluate(minus)[0])/2e-5;maxfd=max(maxfd,abs(fd-g[j]))
            assert maxfd<1e-5
    fname='TRAIN_PREDICTIONS.npz' if split=='TRAIN' else 'PREDICTIONS.npz'
    with np.load(c.H/fname) as archive:
        for name in archive.files:assert np.max(np.abs(preds[name]-archive[name]))<1e-10
    if split=='EVAL':refpred=preds

result=c.load(c.H/'RESULT.json');ev=c.b.unpack(c.H/'EVAL_CACHE.npz');recreated=c.results(ev,refpred,result['EVAL'],programs)
assert recreated['status']==result['status'] and recreated['gates']==result['gates']
for name,score in recreated['scores'].items():
    for key,val in score.items():assert abs(val-result['scores'][name][key])<1e-8
for key in ('overall_strongest_doc_CI_bits','newpair_strongest_doc_CI_bits'):assert np.max(np.abs(np.asarray(recreated[key])-result[key]))<1e-8
with np.load(c.B77/'PREDICTIONS.npz') as old:assert np.max(np.abs(old['COUNT_ROUTE']-refpred['REF']))<1e-10
with np.load(c.B90/'PREDICTIONS.npz') as old:assert np.max(np.abs(old['COPY_TILT']-refpred['COPY_TILT']))<1e-10
credit=c.credit(ev,models['TRUE']);saved=c.load(c.H/'CREDIT.json')
for layer,values in credit['layers'].items():
    for key,value in values.items():assert abs(value-saved['layers'][layer][key])<1e-8
c.save('AUDIT.json',{'status':'PASS','all_record_features_checked':recordschecked,'independent_string_candidate_support_reconstruction':True,'all_TRAIN_past_pair_reconstruction':True,'copied_value_constant_change_counterexamples_rejected':True,'fixed_template_variable_donor_fixture':True,'whole_output_native_jamo_string_equal':True,'direct_30boundary_compiler_max_mass_error':maxmass,'independent_incidence_logprob_max_error':maxlp,'independent_incidence_gradient_max_error':maxgrad,'normalization_max_error':maxnorm,'nonstationary_eight_coeff_probe_max_error':maxfd,'all_full_predictions_scores_CI_ref_replayed':True,'fixed_credit_replayed':True,'internal_seconds':time.perf_counter()-start})
print('AUDIT PASS',recordschecked,'RECONSTRUCTED RAW CANDIDATES',len(book),flush=True)
