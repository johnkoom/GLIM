"""Close source preparation; no imports of research modules or scoring."""
from pathlib import Path
import hashlib,json
from datetime import datetime,timezone,timedelta
H=Path(__file__).resolve().parent;ROOT=H.parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,value):
    with (H/name).open('x',encoding='utf-8') as file:json.dump(value,file,indent=2,ensure_ascii=False)
final=read(H/'STATIC_BUILD_FINAL.json')
for item in final['source_files']:assert digest(Path(item['path']))==item['sha256']
first=read(H/'STATIC_BUILD.json');second=read(H/'STATIC_BUILD_REPAIR.json')
for metadata,snapshot in ((first,'bank.before-parent-freeze.py'),(second,'bank.before-second-const-check.py')):
    item=next(v for v in metadata['source_files'] if v['path'].endswith('bank.py'))
    assert digest(H/snapshot)==item['sha256']
prior=ROOT/'_glim_word_clock_learning_diagnostic_20261009'/'CLOSURE.json'
closure=read(prior)
for item in closure['files']:assert digest(Path(item['path']))==item['sha256']
goal=ROOT/'GLIM_DEFAULT_GOAL.md';assert digest(goal)=='827ac251b17928ec14df16370f4fb75c34bd30ac83432fe45ca8def35499c221'
assert final['static_seconds_cumulative']<10
assert sum(p.stat().st_size for p in H.rglob('*') if p.is_file())<=1024**2
assert final['imports']==final['fits']==final['credits']==final['rollouts']==final['probability_queries']==0
decision={'preparation':'IMPLEMENTED_SOURCE_AND_MATH_REVIEW_UNEXECUTED',
  'scientific_status':'INCONCLUSIVE_NOT_NUMERICALLY_TESTED',
  'changed_mechanism':'Freeze first program, learn separate persistent program with conditional Read in fixed phase parent scope',
  'generic_joint_state_capacity':4,'output_count_groups':6,
  'parent_parameters_frozen_in_phase_only':True,
  'parent_provenance_runner_implemented':False,
  'constant_copy_recalibration_risk_documented':True,
  'inputblind_and_parent_role_alias_risks_documented':True,
  'static_compile_seconds_cumulative':final['static_seconds_cumulative'],
  'imports':0,'fits':0,'credits':0,'rollouts':0,'natural_reads':0,
  'natural_execution_ready':False,'natural_execution_authorized':False,
  'next_action':'VERIFY_CHANGED_READ_AND_FROZEN_PARENT_SCOPE_BEFORE_LEARNING_CONTRACT',
  'whole_goal_achieved':False,
  'sequential_stages':{'1':'100%(4/4)','2':'83%(5/6)','3':'0% waiting','4':'0% waiting','5':'0% waiting','6':'0% waiting'}}
write('DECISION.json',decision)
write('RETENTION_AUDIT.json',{'status':'PASS_PREPARATION_ARTIFACT_RETENTION_SCOPE',
  'final_source_entries_verified':len(final['source_files']),
  'prior_learning_closure_entries_verified':len(closure['files']),
  'prior_learning_closure_sha256':digest(prior),'goal_sha256':digest(goal),
  'previous_two_source_versions_retained':True,'dynamic_research_module_calls':0})
report=ROOT/'GLIM_분리관계상태_구현준비와반례_2026-10-09.md'
files=[{'path':str(p),'sha256':digest(p),'bytes':p.stat().st_size} for p in sorted(H.rglob('*')) if p.is_file()]
files.append({'path':str(report),'sha256':digest(report),'bytes':report.stat().st_size})
write('CLOSURE.json',{'status':'SOURCE_PREPARATION_BUNDLE_CLOSED_UNEXECUTED',
  'issued_at_kst':datetime.now(timezone(timedelta(hours=9))).isoformat(),
  'scientific_status':decision['scientific_status'],'files':files,
  'natural_execution_authorized':False,'whole_goal_achieved':False})
print(json.dumps({'closure':'COMPLETED','files':len(files),'decision':decision},ensure_ascii=True))
