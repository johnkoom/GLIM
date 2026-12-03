"""Retain original one-shot evidence; verify selected Credit without refitting."""
from pathlib import Path
import json,hashlib,math,time,ast
from datetime import datetime,timezone,timedelta
H=Path(__file__).resolve().parent;ROOT=H.parent;t0=time.perf_counter()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
    with (H/name).open('x',encoding='utf-8') as file:json.dump(obj,file,indent=2,ensure_ascii=False)
start=read(H/'DIAGNOSTIC_START.json')
for entry in start['files']:assert digest(Path(entry['path']))==entry['sha256']
freeze=read(H/'FREEZE.json')
assert digest(H/'FROZEN_MODELS.json')==freeze['models_sha256']
assert digest(H/'TRAIN_ROWS.json')==freeze['training_sha256']
watch=read(H/'DIAGNOSTIC_WATCH.json');result=read(H/'RESULT.json')
assert watch['status']=='COMPLETED' and watch['exit_code']==0
assert watch['seconds_total']<45 and watch['combined_peak_sampled_working_set_bytes']<128*1024**2
assert (H/'DIAGNOSTIC.log').stat().st_size<=2*1024**2
assert sum(p.stat().st_size for p in H.rglob('*') if p.is_file())<=8*1024**2
selected=read(H/'SELECTED.json');models=read(H/'FROZEN_MODELS.json');train=read(H/'TRAIN_ROWS.json')
assert result['candidate_credit_evaluations']==sum(v['candidate_evaluations']+1 for v in selected.values())==683
assert len(train)==4 and sum(map(len,train))<=2500
# Reuse the registered independent raw-string parser, not production walk.
# Extract function definitions only; the diagnostic top-level fit is never run.
tree=ast.parse((H/'diagnostic.py').read_text(encoding='utf-8-sig'))
names={'independent_groups','independent_prob'}
functions=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
namespace={'book':read(ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json'),
  'han':lambda y:44032<=y<=55203,'EOS':0x110000,'bit':result['input_fixture_bit']}
exec(compile(functions,'registered_independent_parser','exec'),namespace)
groups=namespace['independent_groups'];probability=namespace['independent_prob']
credit_error=0.
for mode,model in models.items():
    if mode not in ('RECURRENT','ONE_STEP','TWO_STEP'):continue
    descriptor=model['descriptor'];bydoc=[];classes=[]
    for doc in train:
        qq=groups(doc,descriptor);classes.append(qq);hist=[[0]*19 for _ in range(2)]
        for row,q in zip(doc,qq):
            if row['c']>=0 and q is not None:hist[q][row['c']]+=1
        bydoc.append(hist)
    assert bydoc==selected[mode]['counts_by_document']
    docloss=[]
    for i,(doc,qq) in enumerate(zip(train,classes)):
        omitted=[[sum(bydoc[j][q][c] for j in range(len(train)) if j!=i) for c in range(19)] for q in range(2)]
        docloss.append(math.fsum(-math.log2(probability(row,None if q is None else omitted[q])) for row,q in zip(doc,qq)))
    credit_error=max(credit_error,abs(math.fsum(docloss)-selected[mode]['loss_bits']))
    assert all(abs(a-b)<=1e-9 for a,b in zip(docloss,selected[mode]['doc_bits']))
assert credit_error<=1e-9
rec=selected['RECURRENT'];parity=next(v for v in rec['search_trace'] if v['descriptor']['bit']==1 and v['descriptor']['table']==10)
assert rec['descriptor']['table']==3
trace={'source':'Saved registered candidate trace; no new Credit, fit or heldout score',
  'selected_descriptor':rec['descriptor'],
  'selected_transition_rows':[[1,1,0],[0,0,0]],
  'selected_uses_han_input_bit_value':False,
  'selected_credit_bits':rec['loss_bits'],'parity_trace':parity,
  'parity_minus_selected_credit_bits':parity['loss_bits']-rec['loss_bits'],
  'equal_candidate_output_supports':parity['state_supports']==[256,256],
  'independent_selected_document_excluded_credit_max_error_bits':credit_error,
  'causal_interpretation':'Current full-raw loss and shared Read jointly favor phase over parity; individual factors not isolated'}
write('TRACE_DIAGNOSTIC.json',trace)
prior=ROOT/'_glim_learned_word_clock_candidate_20261009'/'CLOSURE.json'
prior_closure=read(prior)
for entry in prior_closure['files']:assert digest(Path(entry['path']))==entry['sha256']
goal=ROOT/'GLIM_DEFAULT_GOAL.md';assert digest(goal)=='827ac251b17928ec14df16370f4fb75c34bd30ac83432fe45ca8def35499c221'
decision={'execution':'ONE_SYNTHETIC_ATTEMPT_COMPLETED',
  'scientific_verdict':result['scientific_verdict'],
  'whole_raw_gate_passed':False,'relation_selection_signal_passed':False,
  'implementation_numerical_audit_passed':True,
  'next_action':'CLOSE_CURRENT_SCOPE_AND_DESIGN_CHANGED_RELATION_CREDIT_READ_MECHANISM',
  'natural_integration_ready':False,'natural_execution_authorized':False,
  'automatic_retry':False,'whole_goal_achieved':False,
  'sequential_stages':{'1':'100%(4/4)','2':'83%(5/6)','3':'0% waiting','4':'0% waiting','5':'0% waiting','6':'0% waiting'}}
write('DECISION.json',decision)
elapsed=time.perf_counter()-t0
write('RETENTION_AUDIT.json',{'status':'PASS_CURRENT_ARTIFACT_AND_BUDGET_OBSERVATION_SCOPE',
  'watch_frozen_entries_verified':len(start['files']),
  'prior_preparation_entries_verified':len(prior_closure['files']),
  'prior_preparation_closure_sha256':digest(prior),'goal_sha256':digest(goal),
  'recorded_total_less_than_child_cap':True,'final_log_bytes':(H/'DIAGNOSTIC.log').stat().st_size,
  'postrun_verification_seconds_separate':elapsed,
  'independent_selected_credit_max_error_bits':credit_error,
  'governor_general_limitations_retained':True,
  'new_natural_or_candidate_evaluations':0})
report=ROOT/'GLIM_어절경계전이_합성학습_결과_2026-10-09.md'
files=[{'path':str(p),'sha256':digest(p),'bytes':p.stat().st_size} for p in sorted(H.rglob('*')) if p.is_file()]
files.append({'path':str(report),'sha256':digest(report),'bytes':report.stat().st_size})
write('CLOSURE.json',{'status':'REGISTERED_SYNTHETIC_BUNDLE_CLOSED_NO_NATURAL_RUN',
  'issued_at_kst':datetime.now(timezone(timedelta(hours=9))).isoformat(),
  'scientific_verdict':result['scientific_verdict'],'files':files,
  'natural_execution_authorized':False,'whole_goal_achieved':False})
print(json.dumps({'closure':'COMPLETED','files':len(files),'trace':trace,
  'postrun_verification_seconds_separate':elapsed},ensure_ascii=True))
