import json,hashlib
from pathlib import Path
h=Path(__file__).resolve().parent;r=h.parent
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for n in ('LOCK.json','DIAGNOSTIC_LOCK.json'):
    for e in read(h/n)['files']:assert sha(e['path'])==e['sha256'],e['path']
assert read(h/'SMOKE.json')['status']=='PASS'
assert read(h/'FAILURE_DIAGNOSTIC.json')['status']=='PASS_FIXED_PARAMETER_CHECKS'
for n in ('MODEL.json','TRAIN_FREEZE.json','RESULT.json','LOG_PROBABILITIES.npz','AUDIT.json'):assert not (h/n).exists()
watches=[read(p) for p in sorted(h.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
elapsed=sum(w['seconds'] for w in watches);peak=max(max(w['peak_working_set_bytes'],w['peak_pagefile_bytes'],w['max_sampled_private_bytes']) for w in watches)
assert elapsed<120 and peak<512*1024**2 and len(watches)==3
entry='**2026-10-04 B86 현재 기록:** [source별 기준분포 위의 상대규칙공유](GLIM_상대규칙공유_B86_원리와학습중단_2026-10-04.md)는 B85 FIT-only SOURCE_EXACT/학습class를 고정하고 latent-action odds 보정공유를구현했다. 제공된역할·neutralbase4×3합성hidden2000행에서절대group표보다1471.168647bit/BASE보다414.835553bit양성(부품만). 자연WATCH02는마지막NONE_MASS의localgradient인증assert에서종료,MODELfreeze/새HIDDEN·EVAL점수/AUDIT없음으로 INCONCLUSIVE_OPTIMIZATION. 실패optimizer마지막값/message유실·ftol원인단정금지. 계약대로재학습/문턱완화없이 fixed FIT2051행0/linspaceparameter미분오차1.206135e−7/scalar확률오차≤5.684342e−14 PASS;실패지점복원아님. 기록-before-assert core_v2 AST동치검사만·자연미실행. [같은레드팀한명](GLIM_B86_상대규칙공유_레드팀_2026-10-04.md)원리·코드·실제실패검토완료. WATCH3회1실패누적18.159076초/120·peak261840896B/512MiB. 상대latentodds공유이며새역할발견/GLIM고유품질/총비용절감/자연성능실패아님. 다음수리는실패상태관측과정지원인분리부터,새품질판정미완료. ①100%,②83%(5/6)체크리스트,③~⑥0대기,목표0%·원래goal활성.\n\n'
for n in ('GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md','GLIM_단계2_레드팀_운영갱신_2026-10-04.md'):
    p=r/n;text=p.read_text(encoding='utf8');assert not text.startswith('**2026-10-04 B86');p.write_text(entry+text,encoding='utf8')
files=sorted(p for p in h.iterdir() if p.is_file() and p.name!='CLOSURE.json')
files += [r/n for n in ('GLIM_상대규칙공유_B86_원리와학습중단_2026-10-04.md','GLIM_B86_상대규칙공유_레드팀_2026-10-04.md')]
closure=dict(status='INCONCLUSIVE_OPTIMIZATION',batch_complete=True,goal_still_active=True,stage2_checklist_percent=83,later_stages_zero_waiting=True,
    synthetic_given_role_offset_sharing_PASS=True,natural_model_frozen=False,natural_evaluation_scored=False,
    natural_audit_run=False,solver_restart_after_failure=False,failed_solver_parameters_lost=True,failed_solver_stopping_cause_unconfirmed=True,
    attempts=len(watches),failed_attempts=sum(w['exit_code']!=0 for w in watches),seconds=elapsed,peak_memory_bytes=peak,
    same_single_redteam_review_complete=True,artifacts=[dict(path=str(p),sha256=sha(p)) for p in files])
(h/'CLOSURE.json').write_text(json.dumps(closure,ensure_ascii=False,indent=2),encoding='utf8')
for e in read(h/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
print(json.dumps(dict(status=closure['status'],seconds=elapsed,peak=peak,all_hashes_verified=True)))
