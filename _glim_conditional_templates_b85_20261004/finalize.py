"""Save B85 closure and update status without changing experimental artifacts."""
import json
import hashlib
from pathlib import Path

h = Path(__file__).resolve().parent
r = h.parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text(encoding='utf8'))
for n in ('LOCK.json', 'PATCH_LOCK.json'):
    for e in read(h/n)['files']:
        assert sha(e['path']) == e['sha256'], e['path']
for n in ('RECOVERY_LOCK.json', 'DIAGNOSTIC_LOCK.json'):
    for name, digest in read(h/n)['files'].items():
        assert sha(h/name) == digest, name
assert read(h/'AUDIT.json')['status'] == 'PASS'
assert sha(h/'RESULT.json') == read(h/'RECOVERY.json')['result_sha256']
assert read(h/'RESULT.json')['status'] == 'NO_GAIN_IN_CONDITIONAL_TEMPLATE_SCOPE'
watches = [read(p) for p in sorted(h.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
seconds = sum(w['seconds'] for w in watches)
assert seconds <= 120 and len(watches) == 7
peak = max(max(w['peak_working_set_bytes'],w['max_sampled_private_bytes'],w['peak_pagefile_bytes']) for w in watches)
assert peak <= 512*1024**2
entry = '**2026-10-04 B85 当前 기록:** [조건부 관계템플릿·숨긴 조합 전이](GLIM_조건부관계템플릿_B85_CPU결과_2026-10-04.md)는 FIT-only legal char/word BASE 위에서 source/context class4×4·6교대·prior64의 일반 공동표를 학습했다. HIDDEN2037행/8804기호 JOINT−35.734380bit, EVAL9080행/40088기호+5.402926bit(GLOBAL대비). 같은 membership ADDITIVE_LEARNED보다−35.976396/−58.353965bit이고 최강대조 문서CI 둘 다전구간음수로 NO_GAIN_IN_CONDITIONAL_TEMPLATE_SCOPE. FIT 공동추가+608.026808bit가 숨긴 조합/다른문서로전이안됨; coverage같은행에서도 sourceexact보다−90.214115/−242.603181bit. 합성4×3 hidden80행 양성은부품에한정. 원본EM200미인증을평가전동일목적Newton으로수리; freeze와npz저장후int64JSON실패는 saved reporttail 복원·재학습/자연예측재실행없음·원본보존. AUDIT frozen replay오차0/직접gradient/정규화/1065codec PASS, lastmembership변경0/0·π인증(class전역최적아님). WATCH7회2실패포함15.858050초/120·peak359260160B/512MiB. [같은레드팀한명](GLIM_B85_조건부템플릿_레드팀_2026-10-04.md)이최종검토·범위종료동의; 총비용/GLIM고유품질/독립새평가/Transformer성공아님. 다음은조건별후속규칙선택공유의새가설을구체화하며아직새후보미실행. ①100%,②83%(5/6)체크리스트,③~⑥0대기,목표0%·원래goal활성。\n\n'
entry = entry.replace('当前', '현재').replace('。', '.')
for name in ('GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md', 'GLIM_단계2_레드팀_운영갱신_2026-10-04.md'):
    p = r/name
    text = p.read_text(encoding='utf8')
    assert not text.startswith('**2026-10-04 B85')
    p.write_text(entry+text, encoding='utf8')
paths = sorted(p for p in h.iterdir() if p.is_file() and p.name != 'CLOSURE.json')
paths += [r/name for name in ('GLIM_조건부관계템플릿_B85_CPU결과_2026-10-04.md',
                              'GLIM_B85_조건부템플릿_레드팀_2026-10-04.md')]
closure = dict(status='CLOSED_NO_GAIN_IN_CONDITIONAL_TEMPLATE_SCOPE',
    goal_still_active=True, stage2_checklist_percent=83,
    later_stages_zero_waiting=True, watched_attempts=len(watches),
    failed_attempts=sum(w['exit_code'] != 0 for w in watches),
    total_child_seconds=seconds, peak_memory_bytes=peak,
    same_single_redteam_final_review_completed=True,
    original_code_locks_model_and_prediction_hashes_verified=True,
    natural_fit_repeated_after_evaluation=False,
    next_candidate_implemented=False,
    artifacts=[dict(path=str(p),sha256=sha(p)) for p in paths])
(h/'CLOSURE.json').write_text(json.dumps(closure,ensure_ascii=False,indent=2),encoding='utf8')
for e in read(h/'CLOSURE.json')['artifacts']:
    assert sha(e['path']) == e['sha256'], e['path']
print(json.dumps(dict(status=closure['status'],attempts=len(watches),seconds=seconds,peak=peak,all_manifest_hashes_verified=True)))
