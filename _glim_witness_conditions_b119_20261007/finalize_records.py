"""Derive outcome/cost/closure records. No learner, natural input or score changes."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parent
load = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
write = lambda p, obj: Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
report = ROOT/'GLIM_상충관측_조건출생_B119_결과와표현한계_2026-10-07.md'
goal_card = ROOT/'GLIM_중복검토반영_연구재개_GOAL_2026-10-07.md'
roadmap = ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md'
for p in (H/'COST.json', H/'DECISION.json', H/'CLOSURE.json'):
    assert not p.exists(), f'Preserve existing outcome: {p}'

verified = []
for name in ('LOCK.json','POSTHOC_LANGUAGE_LOCK.json','POSTHOC_LANGUAGE_AUDIT_LOCK.json'):
    manifest = load(H/name)
    for entry in manifest['files']:
        assert digest(entry['path']) == entry['sha256'], entry['path']
    verified.append({'manifest':name,'sha256':digest(H/name),'files':len(manifest['files'])})
freeze = load(H/'MODEL_FREEZE.json')
assert digest(H/'MODEL.json') == freeze['model_sha256']
result = load(H/'RESULT.json')
audit = load(H/'AUDIT.json')
language = load(H/'LANGUAGE_DIAG.json')
proof = load(H/'LANGUAGE_AUDIT.json')
assert result['status'] == 'NO_GAIN_IN_WITNESS_CONDITION_SCOPE'
assert not result['quality_gate'] and result['stage2_percent'] == 83
assert audit['status'] == language['status'] == proof['status'] == 'PASS'
assert language['new_natural_fits'] == 0 and language['model_changed'] is False
assert language['affine_parity_representable'] is False

watch_names = ('WATCH_01_run.json','WATCH_02_audit.json','WATCH_03_language_diag.json','WATCH_04_language_audit.json')
watches = [load(H/name) for name in watch_names]
for w in watches:
    assert w['exit_code'] == 0 and w['stopped_for'] is None
total_seconds = sum(w['seconds'] for w in watches)
audit_seconds = sum(w['seconds'] for w in watches[1:])
peak = max(max(w['peak_working_set_bytes'],w['max_sampled_private_bytes'],w['peak_pagefile_bytes']) for w in watches)
limits = load(H/'LOCK.json')['limits']
assert total_seconds < limits['total_child_seconds'] and audit_seconds < limits['audit_seconds']
assert peak < limits['memory_bytes']
algo = load(H/'ALGORITHM_COST.json')
confirmation = load(H/'CONFIRMATION.json')
true_rows = confirmation['ERROR_TRUE']
assert len(true_rows) == 64 and all(c['gain_bits'] < 0 for c in true_rows)
assert all(min(c['support_propose']) >= 16 and min(c['support_confirm']) >= 16 for c in true_rows)
conditions = {
    name:{'candidates':len(rows), 'accepted':sum(bool(c['accepted']) for c in rows),
          'max_raw_confirmation_gain_bits':max(c['gain_bits'] for c in rows)}
    for name,rows in confirmation.items()
}
witnesses = sum(row['witnesses'] for row in algo.values())
assert witnesses == 205
cost = {
    'schema':'glim.b119.cost.v1',
    'watch_records':[{'file':name,**w} for name,w in zip(watch_names,watches)],
    'total_child_elapsed_seconds':total_seconds,
    'audit_child_elapsed_seconds':audit_seconds,
    'maximum_recorded_memory_bytes':peak,
    'limits':limits, 'failed_execution_count':0, 'main_reruns':0,
    'actual_witness_evaluations':witnesses, 'candidate_birth_records_checked':320,
    'new_natural_fits_after_primary_result':0,
    'full_research_wall_time_measured':False,
    'preparation_reporting_redteam_and_watch_parent_included':False,
    'whole_LM_equal_quality_cost_advantage_measured':False,
    'power_measured':False,
    'artifact_size_before_derived_records':sum(p.stat().st_size for p in H.rglob('*') if p.is_file())
}
write(H/'COST.json',cost)
decision = {
    'schema':'glim.b119.decision.v1',
    'registered_status':result['status'], 'quality_gate':False,
    'unit_execution_status':'COMPLETE', 'whole_goal_status':'active',
    'stage2_percent':83, 'stage2_checklist':'5/6', 'ultimate_goal_percent':0,
    'independent_final_evaluation':False,
    'selected_native58_condition':None, 'adopted_candidate_count':0,
    'confirmation_summary':conditions,
    'native_candidates_support_pass_but_all_raw_gain_negative':True,
    'JAMO_TOKEN_same_partition':True,
    'posthoc_codec_status':'EXACT_AFFINE_EXPRESSION_IMPOSSIBLE_FOR_SELECTED_PARTITION',
    'posthoc_scope':'All legal syllables for the specified coda bit1 partition; not observed-only corpus or all Boolean functions',
    'proof_coda_indices':proof['coda_indices'],
    'proof_NATIVE_XOR':proof['native58_xor'], 'proof_target_XOR':proof['target_label_xor'],
    'all_native_candidate_failures_single_cause_established':False,
    'GLIM_information_absence_established':False,
    'shared_point_gain_is_condition_learning':False,
    'preexecution_revisions_natural_run_count':0,
    'B118_executed':False,
    'redteam':'Same continuous read-only agent; proof and interpretation confirmed',
    'next_question':'Compare legal-field and nonlinear Boolean condition languages with existing mask/field-partition ancestors and matched read costs before a new bounded natural run',
    'next_natural_run_executed':False,
    'report_path':str(report)
}
write(H/'DECISION.json',decision)

head = (
    '**2026-10-07 B119 최신:** [상충관측 조건출생 결과와 표현 한계]'
    '(D:/글림파일들/GLIM_상충관측_조건출생_B119_결과와표현한계_2026-10-07.md). '
    '중복 검토 반영 GOAL 재개. 오류 관측에서 최대64조건을 직접 제안했으나 TRUE64개는 '
    '다른 학습 문서에서 벌점 전 이득 전부 음수·지원량 통과·채택0. '
    'ERROR_TRUE=INPUT_TRUE=SHARED6.380670BPC, JAMO=TOKEN6.378078은 같은 종성bit1 분할. '
    'SHARED의 기존고정 대비 개발 점수 개선은 활성 위치와 빈도 공유 변경이 혼재해 조건학습 효과 아님. '
    'NO_GAIN_IN_WITNESS_CONDITION_SCOPE. 사후 코덱 전합법 검사 및 별도 반례 검산: '
    '선택 종성 분할은 canonical58의 임의 affine XOR로 정확 표현 불가 '
    '(종성9/11/12/13 코드XOR0·목표XOR1, rank17→18). '
    '정보부재·자료에 등장한 음절만의 표현불가·모든 TRUE 실패의 단독원인 주장 아님. '
    '주 감사/표현 감사PASS, WATCH4합28.755025/60초·감사19.860776/30초·peak177618944B/256MiB·실패0·자연재실행0. '
    '다음은 기존 AND마스크/필드분할 계보와 비선형 조건의 표현길이·읽기비용 대조. '
    '①100%·②83%(5/6)·③~⑥0%대기·최종0% GOAL활성.\n\n'
)
old_body = roadmap.read_bytes()
assert not old_body.startswith(head.encode('utf-8'))
roadmap.write_bytes(head.encode('utf-8')+old_body)
assert roadmap.read_bytes()[len(head.encode('utf-8')):] == old_body
goal_suffix = (
    '\n## B119 종료 기록\n\n'
    '실행·자연 결과 감사·사후 코덱 반례 검산 완료. '
    'NO_GAIN_IN_WITNESS_CONDITION_SCOPE; TRUE 조건 채택0. '
    '자모 대조의 한 종성 분할은 canonical58의 affine XOR 언어 밖임을 확인했다. '
    '정보 부재나 전체 실패의 단독 원인으로 확대하지 않는다. '
    '총 자식 실행28.755025/60초·감사19.860776/30초·실패0·재실행0. '
    '전체 GOAL 활성, ①100%·②83%(5/6)·③~⑥0%대기·최종0% 유지. '
    '[결과 보고서](D:/글림파일들/GLIM_상충관측_조건출생_B119_결과와표현한계_2026-10-07.md).\n'
)
assert b'B119 ' not in goal_card.read_bytes().split('## 순차 위치'.encode('utf-8'))[-1]
goal_card.write_bytes(goal_card.read_bytes()+goal_suffix.encode('utf-8'))

memory_dir = Path(r'C:\Users\kenlu\.codex\memories\extensions\ad_hoc\notes')
memory_dir.mkdir(parents=True,exist_ok=True)
memory_note = memory_dir/'2026-10-07-glim-b119-witness-language-bound.md'
assert not memory_note.exists()
memory_note.write_text(
    '# GLIM B119 조건 출생과 표현 언어 한계\n\n'
    '사용자의 중요한 발견 자동 저장 지시에 따른 추가 메모. 2026-10-07 중복 검토 반영 GOAL 활성.\n'
    '- B119 오류 기반 직접 조건 제안: canonical58 64후보 모두 확인 문서에서 벌점 전 이득 음수, 양쪽 지원량 통과, 채택0. 자연 판정 NO_GAIN_IN_WITNESS_CONDITION_SCOPE. ERROR_TRUE=INPUT_TRUE=SHARED6.380670BPC.\n'
    '- JAMO/TOKEN6.378078은 동일 종성 번호 bit1 분할. 전체 합법 음절에서는 canonical58의 어떤 affine XOR로도 이 분할을 정확 표현할 수 없음. 초중성0, 종성9/11/12/13 코드XOR0·labelsXOR1, 상수 상쇄, rank17→18. 별도 검산 PASS. 정보 부재·관측 자료만의 표현불가·모든 TRUE 실패의 단독원인 아님.\n'
    '- 다음 질문은 합법 필드 관계/비선형 Boolean 조건의 길이와 읽기 비용. BitFlow AND마스크·HCPI·필드분할 과거 계보를 비교하고 별도 한정 계약 전에 새 자연 실행 없음. B118 초안 미실행 유지.\n'
    '- WATCH4합28.755025/60초, 감사19.860776/30초, peak177618944B/256MiB, 실패0·주재실행0. 개발자료 노출·독립 최종 아님. ①100%,②83%(5/6),③~⑥0%대기,최종0% GOAL활성 유지.\n'
    '근거: D:\\글림파일들\\GLIM_상충관측_조건출생_B119_결과와표현한계_2026-10-07.md 및 _glim_witness_conditions_b119_20261007의 RESULT/AUDIT/LANGUAGE_AUDIT/COST/DECISION/CLOSURE.\n',
    encoding='utf-8')

for p in (report,H/'COST.json',H/'DECISION.json',memory_note):
    s = p.read_text(encoding='utf-8')
    assert not any(0x3400<=ord(c)<=0x9fff for c in s), f'CJK ideograph in authored artifact: {p}'
assert not any(0x3400<=ord(c)<=0x9fff for c in head+goal_suffix)
for name in ('LOCK.json','POSTHOC_LANGUAGE_LOCK.json','POSTHOC_LANGUAGE_AUDIT_LOCK.json'):
    for entry in load(H/name)['files']:
        assert digest(entry['path']) == entry['sha256']
closure_files = [p for p in H.iterdir() if p.is_file()] + [report,goal_card,roadmap]
closure = {
    'schema':'glim.b119.closure.v1', 'status':'COMPLETE',
    'registered_status':result['status'], 'whole_goal_status':'active',
    'natural_audit_status':audit['status'], 'language_audit_status':proof['status'],
    'verified_locks':verified,
    'model_sha256_matches_pre_score_freeze':True,
    'roadmap_previous_body_sha256':hashlib.sha256(old_body).hexdigest(),
    'roadmap_previous_body_preserved_verbatim':True,
    'roadmap_new_prefix_bytes':len(head.encode('utf-8')),
    'redteam_review_completed':True,
    'new_authored_text_language_check':'PASS',
    'files':[{'path':str(p),'sha256':digest(p)} for p in closure_files],
    'memory_note_path':str(memory_note)
}
write(H/'CLOSURE.json',closure)
size = sum(p.stat().st_size for p in H.rglob('*') if p.is_file())
assert size < limits['artifact_bytes']
print(json.dumps({'status':'COMPLETE','total_child_seconds':total_seconds,
    'audit_seconds':audit_seconds,'peak_memory_bytes':peak,
    'artifacts_bytes':size,'closure_files':len(closure_files),
    'locks_verified':sum(v['files'] for v in verified),'report':str(report)},ensure_ascii=False))
