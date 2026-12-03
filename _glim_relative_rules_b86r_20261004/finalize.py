import json,hashlib
from pathlib import Path
h=Path(__file__).resolve().parent;r=h.parent;b=r/'_glim_relative_rules_b86_20261004'
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for n in ('REPRO_LOCK.json','REPAIR_LOCK.json'):
    for e in read(h/n)['files']:assert sha(e['path'])==e['sha256'],e['path']
for e in read(b/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
result=read(h/'RESULT.json');assert result['status']=='NO_GAIN_IN_RELATIVE_RULE_SCOPE'
assert read(h/'AUDIT.json')['status']=='PASS' and read(h/'NUMERICAL_SMOKE.json')['status']=='PASS'
assert sha(h/'MODEL.json')==read(h/'TRAIN_FREEZE.json')['MODEL_sha256']
for arm in result['certificates']:
    c=read(h/('FIT_CHECKPOINT_'+arm+'.json'));assert c['certificate']==result['certificates'][arm] and c['stationarity_PASS']
watches=[read(p) for p in sorted(h.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
original=read(b/'CLOSURE.json');newseconds=sum(w['seconds'] for w in watches);total=original['seconds']+newseconds
peak=max([original['peak_memory_bytes']]+[max(w['peak_working_set_bytes'],w['peak_pagefile_bytes'],w['max_sampled_private_bytes']) for w in watches])
assert total<120 and peak<=512*1024**2 and len(watches)==4 and all(w['exit_code']==0 for w in watches)
entry='**2026-10-04 B86R 현재 기록:** [상대규칙공유 수리·자연결과](GLIM_상대규칙공유_B86R_수리와자연결과_2026-10-04.md)는 원본NONE_MASS를FIT에서같은설정으로재현해 relativeobjective종료/.0014387255gradient>.001 충돌을기록했다(최초유실값복원이아님). 행별고정부모logloss를뺀중심화는목적·gradient·과학기준불변/ftol실효종료변경, 마지막grad2.528826e−5로검사통과;6arm상태/체크포인트를assert전저장. 원래class/parent/입력/seed/gate를고정한자연단회평가 JOINT HIDDEN+3.802376/EVAL+36.129709bit vsSOURCE_EXACT이나 sourceclass만+4.894967/+49.123676, 문서최강대조CI둘다0포함으로 NO_GAIN_IN_RELATIVE_RULE_SCOPE. 모두같은eligible/fallback범위·OOV변화는고정charBASE의NONE질량만. 실제gradient/직접scalar정규화·출력/원문점수/CI AUDIT PASS·frozenreplay0·globaloptimum아님. [같은레드팀한명](GLIM_B86R_수리와자연결과_레드팀_2026-10-04.md)최종검토완료. 원본B86미인증/LOCK/closure불변;원본포함7watch1실패/42.158821초120이내/peak287174656B512MiB. 같은fixedclass offsetノブ반복종료;다음은조건별상대관계증거로공유·호출을학습하는새연결을구체화하며미실행. GLIM고유품질/총비용/Transformer성공아님.①100%,②83%(5/6)체크리스트,③~⑥0대기,목표0%·원래goal활성.\n\n'.replace('ノブ','노브')
for n in ('GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md','GLIM_단계2_레드팀_운영갱신_2026-10-04.md'):
    p=r/n;text=p.read_text(encoding='utf8');assert not text.startswith('**2026-10-04 B86R');p.write_text(entry+text,encoding='utf8')
paths=sorted(p for p in h.iterdir() if p.is_file() and p.name!='CLOSURE.json')
paths+=[r/n for n in ('GLIM_상대규칙공유_B86R_수리와자연결과_2026-10-04.md','GLIM_B86R_수리와자연결과_레드팀_2026-10-04.md')]
closure=dict(status='CLOSED_NO_GAIN_IN_RELATIVE_RULE_SCOPE',goal_still_active=True,stage2_percent=83,later_stages_zero_waiting=True,
    original_B86_hashes_preserved=True,scientific_model_and_gates_unchanged=True,effective_ftol_behavior_changed=True,
    total_original_plus_repair_seconds=total,new_child_seconds=newseconds,total_attempts=original['attempts']+len(watches),
    original_failure_count=original['failed_attempts'],new_failure_count=0,peak_memory_bytes=peak,
    all_six_checkpoints_and_final_fit_certificates_verified=True,natural_evaluation_and_audit_complete=True,
    same_single_redteam_final_review_complete=True,no_new_natural_fit_after_evaluation=True,new_class_learner_not_implemented=True,
    artifacts=[dict(path=str(p),sha256=sha(p)) for p in paths])
(h/'CLOSURE.json').write_text(json.dumps(closure,ensure_ascii=False,indent=2),encoding='utf8')
for e in read(h/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
print(json.dumps(dict(status=closure['status'],seconds=total,peak=peak,all_manifest_hashes_verified=True)))
