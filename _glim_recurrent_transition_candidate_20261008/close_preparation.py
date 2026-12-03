"""Save preparation evidence only. No model import, fit, corpus read, or score."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
H=Path(__file__).resolve().parent;R=H.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
    p=H/n;assert not p.exists();p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
build=json.loads((H/'STATIC_BUILD_REPAIR.json').read_text(encoding='utf-8'))
for n,s in build['current_source_sha256'].items():assert sha(H/n)==s
named=[R/'GLIM_DEFAULT_GOAL.md',R/'_glim_transition_graph_review_20261008'/'CLOSURE.json',
 R/'_glim_transition_graph_review_20261008'/'MATH_AND_DIRECTION.md',
 R/'_glim_transition_sharing_proposal_20261008'/'DECISION_RESULT.json',
 R/'_glim_transition_sharing_proposal_20261008'/'AUTHORIZATION.json',
 R/'GLIM4_P_CONTINUOUS_SEARCH_CYCLE15_PROGRAM_SEARCH_REDUCTION_2026-08-29.md',
 R/'_glim_role_output_b134_20261007'/'core.py',R/'_glim_joint_role_stage_b135_20261007'/'core.py',
 R/'_glim_joint_role_stage_b135_20261007'/'run.py',R/'_glim_joint_role_stage_b135_20261007'/'CONTRACT.md',
 R/'_glim_conditional_fields_b114_20261006'/'core.py',R/'_glim_conditional_fields_b114_20261006'/'CONTRACT.md',
 R/'GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md']
save('EVIDENCE.json',{'scope':'Named authority and sources read, no raw natural rows or new learner execution',
 'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in named]})
save('DECISION.json',{'previous_goal_turn':'progress','current_action':'Prepared a new transition-learning core from verified archived graph limitations',
 'candidate':'Discrete edits of total partial-glyph-bit state transitions with document-excluded emission credit',
 'implemented':['input bit predicates','finite transition trees','clone/reconnect proposals','whole-stream state rollout',
 'document-excluded C counts','discrete loss credit','proposal search','frozen score-before-transition API'],
 'verification':'AST/compile only, including ONE_STEP static comparison repair',
 'fits':0,'new_scored_symbols':0,'natural_input_opened':False,'gpu':False,
 'ready_for_execution':False,'missing':['natural parent row adapter','independent audit','watch/run driver',
 'fixed effect and resource contract','new explicit execution authorization'],
 'goal_status':'active','whole_goal_achieved':False,'stages':['100% (4/4)','83% (5/6)','0% waiting','0% waiting','0% waiting','0% waiting']})
files=sorted(p for p in H.iterdir() if p.is_file());assert sum(p.stat().st_size for p in files)<1024**2
save('CLOSURE.json',{'utc':datetime.now(timezone.utc).isoformat(),'scope':'Code preparation closed; no learning run',
 'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
 'source_static_seconds':build['cumulative_static_seconds'],'ready_for_execution':False})
print('CODE_PREPARATION_CLOSED',len(files))
