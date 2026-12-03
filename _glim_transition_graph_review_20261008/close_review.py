"""Close static graph review; no model training or probability evaluation."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
H=Path(__file__).resolve().parent;R=H.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
    p=H/n;assert not p.exists();p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
graph=json.loads((H/'GRAPH_READ.json').read_text(encoding='utf-8'))
for p,s in graph['source_hashes'].items():assert sha(p)==s,p
named=[R/n for n in ['GLIM_조건부관계템플릿_B85_CPU결과_2026-10-04.md',
 'GLIM_상대규칙공유_B86R_수리와자연결과_2026-10-04.md','GLIM_비트조건_관계호출_B87_CPU결과_2026-10-04.md',
 'GLIM_관계조회_B133_같은통계와다른후속관계_2026-10-07.md',
 'GLIM4_01_DEFERRED_HYPOTHESIS_BITSET_AUTOMATON_사전설계.md']]
save('READ_EVIDENCE.json',{'scope':'Reports and design read only; historical raw runs not reaudited',
 'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in named]})
save('DECISION.json',{'scope':'STATIC_ARCHIVED_GRAPH_MECHANISM_REVIEW','previous_goal_turn':'progress',
 'new_evidence':['Same seven observed glyph-boundary states in native and JAMO',
 'Two distinct learned self-loops retain source identity',
 'Shared absorbing fallback erases identity on an unobserved glyph path'],
 'direction':'Learn state successor decisions from partial-field input and observed predictive evidence',
 'status':'NECESSARY_DESIGN_CONDITIONS_ESTABLISHED_NOT_AN_EXECUTION_CONTRACT',
 'candidate_implemented':False,'new_fit_count':0,'new_scored_symbols':0,'natural_failure_proved':False,
 'native_exclusive_advantage_proved':False,'whole_goal_achieved':False,'goal_status':'active',
 'stage1':'100% (4/4)','stage2':'83% (5/6)','stage3_to_6':'0% waiting',
 'followup_execution_authorized':False,'prior_result_unchanged':True})
files=sorted(p for p in H.iterdir() if p.is_file())
assert sum(p.stat().st_size for p in files)<1024**2
save('CLOSURE.json',{'utc':datetime.now(timezone.utc).isoformat(),'scope':'Read-only mechanism review closed',
 'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
 'static_read_seconds':graph['static_read_seconds'],'no_training_or_scoring':True,
 'memory_peak_not_measured':True,'research_walltime_not_measured':True})
print('STATIC_REVIEW_CLOSED',len(files))
