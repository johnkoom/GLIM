"""One registered synthetic learner integration, never reads natural corpus."""
from pathlib import Path
import json,math,hashlib,time,itertools
from core import EOS,walk
from features import GlyphBits
from learner import fit,refit,frozen_loss,validate_rows

H=Path(__file__).resolve().parent;ROOT=H.parent;start=time.perf_counter()
book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text(encoding='utf-8-sig'))
encoder=GlyphBits(book,'TRUE')
han=lambda y:44032<=y<=55203
TAIL=1/588;PRIOR=1/19;HM=.9;NONHAN=0x110000-2048+1-11172
def write(name,obj):
    with (H/name).open('x',encoding='utf-8') as file:json.dump(obj,file,indent=2)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
bit=next(b for b in range(23) if len({(v>>b)&1 for v in book['jong_values']})==2)
tz=next(t for t,v in enumerate(book['jong_values']) if ((v>>bit)&1)==0)
to=next(t for t,v in enumerate(book['jong_values']) if ((v>>bit)&1)==1)
letters=[chr(44032+tz),chr(44032+to)];targets=[chr(44032+588),chr(44032+1176)]

def generate(n,repeats,rotation=0,reverse=False):
    patterns=list(itertools.product((0,1),repeat=n));patterns=patterns[rotation:]+patterns[:rotation]
    episodes=[];target_offsets=[];offset=0
    for _ in range(repeats):
        for values in patterns:
            words=['x']+[letters[v] for v in values]+[letters[0],letters[0]]
            prefix=' '.join(words)+' ';target_offsets.append(offset+len(prefix))
            episode=prefix+targets[(sum(values)%2)^reverse]+' ';episodes.append(episode);offset+=len(episode)
    text=''.join(episodes);prefix='';history=[];recent=0;rows=[]
    for y in [ord(ch) for ch in text]+[EOS]:
        eligible=recent>=2 and not prefix and len(history)==2 and all(history)
        parent=HM/11172 if han(y) else (1-HM)/NONHAN
        rows.append({'y':y,'observed_code':encoder.encode_observed(y),
          'parent_word_start_eligible':bool(eligible),'c':(y-44032)//588 if han(y) and eligible else -1,
          'fixed_probability':parent,'lexical_probability':parent,'han_mass':HM,'prior_c':PRIOR,'tail':TAIL})
        if y==EOS:prefix=''
        elif chr(y).isspace():history=(history+[prefix])[-2:];prefix=''
        else:prefix+=chr(y)
        if han(y):recent=min(2,recent+1)
    return rows,target_offsets

# Independent raw-string event replay; no production incremental clock calls.
def independent_groups(document,descriptor=None,static=None):
    words=[];events=[];prefix='';result=[]
    def event(word):
        if not word:return 3
        if not all(han(ord(ch)) for ch in word):return 2
        return (book['native58'][ord(word[-1])-44032]//2**descriptor['bit'])%2
    for row in document:
        valid=len(words)>=2 and all(words[-2:]) and all(han(ord(ch)) for w in words[-2:] for ch in w)
        if static:
            pair=[(book['native58'][ord(w[-1])-44032]//2**bit)%2 for w in words[-2:]] if valid else None
            group=None if pair is None else pair[-1] if static=='SOURCE' else pair[0] if static=='CONTEXT' else 2*pair[0]+pair[1]
        else:
            mode=descriptor['mode'];used=events if mode=='RECURRENT' else events[-(1 if mode=='ONE_STEP' else 2):]
            q=0
            for ev in used:
                if ev!=3:q=(descriptor['table']//2**(3*q+ev))%2
            group=q if valid else None
        result.append(group);y=row['y']
        if y==EOS:prefix=''
        elif chr(y).isspace():
            words.append(prefix)
            if not static:events.append(event(prefix))
            prefix=''
        else:prefix+=chr(y)
    return result

def independent_counts(documents,descriptor=None,static=None):
    hist=[[0]*19 for _ in range(4 if static=='PAIR' else 2)]
    for document in documents:
        for row,q in zip(document,independent_groups(document,descriptor,static)):
            if row['c']>=0 and q is not None:hist[q][row['c']]+=1
    return hist

def independent_prob(row,hist):
    if row['c']<0 or hist is None or not sum(hist):return row['fixed_probability']
    pc=(hist[row['c']]+64/19)/(sum(hist)+64)
    return .5*(row['fixed_probability']+.9*pc/588)

train=[generate(3,4,i)[0] for i in range(4)];assert sum(map(len,train))<=2500
write('TRAIN_ROWS.json',train)
selected={};models={};evals=0
for mode in ('RECURRENT','ONE_STEP','TWO_STEP'):
    selected[mode]=fit(train,58,mode);evals+=selected[mode]['candidate_evaluations']+1
    models[mode]=refit(selected[mode],train)
    assert models[mode]['counts']==independent_counts(train,models[mode]['descriptor'])
assert evals<=1635
base={'descriptor':{'payload_width':58,'bit':0,'table':0,'mode':'RECURRENT'}}
models['CONST']=refit(base,train)
models['ROOT']=refit(base,train);models['ROOT']['counts']=[[0]*19 for _ in range(2)]
for mode in ('ONE_STEP','TWO_STEP'):
    truncated={'descriptor':dict(selected['RECURRENT']['descriptor'],mode=mode)}
    models['FIXED_'+mode]=refit(truncated,train)
for name in ('SOURCE','CONTEXT','PAIR'):
    models[name]={'static':name,'counts':independent_counts(train,static=name)}
write('SELECTED.json',selected)
write('FROZEN_MODELS.json',models);freeze_hash=sha(H/'FROZEN_MODELS.json')
write('FREEZE.json',{'models_sha256':freeze_hash,'training_sha256':sha(H/'TRAIN_ROWS.json'),
  'test_rows_generated_after_freeze':True,'teacher_delta_or_state_labels_supplied':False,
  'selection_exposed_synthetic_development':True,'candidate_credit_evaluations':evals})

scores={};audit_error=0.;root_error=0.;clone_error=0.;target_state_classes={}
for scene,reverse in (('POSITIVE',False),('REVERSED_TARGET',True)):
    data=[generate(5,1,reverse=reverse),generate(7,1,reverse=reverse)]
    docs=[v[0] for v in data];assert sum(map(len,docs))<=4000
    write(scene+'_ROWS.json',{'documents':docs,'target_offsets':[v[1] for v in data]})
    assert sha(H/'FROZEN_MODELS.json')==freeze_hash
    scores[scene]={}
    for name,model in models.items():
        rowscore=[]
        production=None if 'static' in model else frozen_loss(model,docs)
        cursor=0
        for document,targets_at in data:
            groups=independent_groups(document,model.get('descriptor'),model.get('static'))
            probabilities=[independent_prob(row,None if q is None else model['counts'][q]) for row,q in zip(document,groups)]
            loss=math.fsum(-math.log2(p) for p in probabilities)
            target_loss=math.fsum(-math.log2(probabilities[i]) for i in targets_at)
            if production:
                candidate=production['probability'][cursor:cursor+len(document)];cursor+=len(document)
                audit_error=max(audit_error,abs(math.fsum(-math.log2(p) for p in candidate)-loss))
                assert all(abs(a-b)<=1e-12 for a,b in zip(candidate,probabilities))
            if name=='ROOT':root_error=max(root_error,max(abs(p-row['fixed_probability']) for p,row in zip(probabilities,document)))
            if name=='RECURRENT' and scene=='POSITIVE':
                target_state_classes[str(len(targets_at))]=sorted({groups[i] for i in targets_at})
            rowscore.append({'rows':len(document),'loss_bits':loss,'bpc':loss/len(document),
              'targets':len(targets_at),'target_bits':target_loss,'bits_per_target':target_loss/len(targets_at)})
        scores[scene][name]=rowscore
    # Same native predicate via JAMO decode, same frozen program/counts.
    clone=[];descriptor=models['RECURRENT']['descriptor'];cb=descriptor['bit']
    for doc in docs:
        copied=[]
        for row in doc:
            r=dict(row);y=row['y']
            if han(y):
                z=y-44032;j=(z//588)*1024+(z//28%21)*32+z%28
                c=j//1024%32;v=j//32%32;t=j%32
                value=book['jong_values'][t] if cb<23 else book['jung_values'][v] if cb<37 else book['cho_values'][c]
                shift=cb if cb<23 else cb-23 if cb<37 else cb-37
                r['observed_code']=(1<<58)|(((value>>shift)&1)<<cb)
            copied.append(r)
        clone.append(copied)
    cloned=frozen_loss(models['RECURRENT'],clone)['probability']
    original=frozen_loss(models['RECURRENT'],docs)['probability']
    clone_error=max(clone_error,max(abs(a-b) for a,b in zip(cloned,original)))
    assert clone_error<=1e-12

# One learned active output group's full alphabet normalization.
hist=next(h for h in models['RECURRENT']['counts'] if sum(h)>0)
mass=math.fsum(.5*(HM/11172+HM*(hist[z//588]+64/19)/(sum(hist)+64)/588) for z in range(11172))+(1-HM)
assert abs(mass-1)<=1e-12 and audit_error<=1e-9 and root_error<=1e-12
assert sha(H/'FROZEN_MODELS.json')==freeze_hash
controls=[name for name in models if name!='RECURRENT']
gates=[]
for d in range(2):
    rec=scores['POSITIVE']['RECURRENT'][d]
    bestb=min(scores['POSITIVE'][name][d]['bpc'] for name in controls)
    bestt=min(scores['POSITIVE'][name][d]['bits_per_target'] for name in controls)
    counter=scores['REVERSED_TARGET']['RECURRENT'][d]['bits_per_target']-scores['REVERSED_TARGET']['TWO_STEP'][d]['bits_per_target']
    gates.append({'document':d,'bpc_gain_vs_best_control':bestb-rec['bpc'],
      'target_bits_gain_vs_best_control':bestt-rec['bits_per_target'],
      'reversed_target_loss_increase_vs_two_step':counter,
      'relation_selection_signal_passed':bestt-rec['bits_per_target']>=.1 and counter>=.05,
      'passed':bestb-rec['bpc']>=.002 and bestt-rec['bits_per_target']>=.1 and counter>=.05})
write('SCORES.json',scores)
write('NUMERICAL_AUDIT.json',{'scope':'Selected frozen synthetic models, independent string replay/count/NLL',
  'max_nll_error_bits':audit_error,'root_fallback_max_probability_error':root_error,
  'matched_JAMO_max_probability_error':clone_error,'normalization_mass':mass,
  'normalization_groups_checked':1,'models_freeze_hash_unchanged':True})
passed=all(g['passed'] for g in gates)
result={'scientific_verdict':'PASS_SYNTHETIC_LEARNER_LONGER_PREFIX_SCOPE' if passed else 'NO_GAIN_IN_REGISTERED_SYNTHETIC_LEARNER_SCOPE',
  'gates':gates,'fit_calls':3,'candidate_credit_evaluations':evals,
  'input_fixture_bit':bit,'letters':letters,'targets':targets,
  'selected_recurrent_descriptor':models['RECURRENT']['descriptor'],
  'target_state_classes':target_state_classes,'natural_corpus_reads':0,
  'natural_quality_proved':False,'GLIM_exclusive_principle_proved':False,
  'whole_lm_cost_measured':False,'whole_goal_achieved':False,
  'next_action':'PREPARE_NATURAL_INTEGRATION_CONTRACT' if passed else 'INSPECT_TRACE_FAILURE_MECHANISM_NO_RETUNE',
  'seconds_child_internal':time.perf_counter()-start}
write('RESULT.json',result);print(json.dumps(result))
