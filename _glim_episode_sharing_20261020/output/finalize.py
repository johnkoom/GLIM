import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
c=json.loads((ROOT/'CONTRACT.json').read_text(encoding='utf-8'));lock=json.loads((ROOT/'LOCK.json').read_text(encoding='utf-8'))
assert lock['contract_sha256']==sha(ROOT/'CONTRACT.json')
assert all(sha(ROOT/n)==h for n,h in c['sources'].items())
assert all(sha(Path(n))==h for n,h in c['inputs'].items())
a=json.loads((HERE/'AUDIT_RESULT.json').read_text(encoding='utf-8'))
assert a['verdict']=='NO_GAIN_IN_EPISODIC_SHARING_DEVELOPMENT_SCOPE'
run=json.loads((HERE/'WATCH.json').read_text(encoding='utf-8'));audit=json.loads((HERE/'AUDIT_WATCH.json').read_text(encoding='utf-8'))
assert run['status']==audit['status']=='COMPLETE' and len(run['jobs'])==45
checks=[json.loads((ROOT/n).read_text(encoding='utf-8')) for n in ('CHECK.json','CHECK_BEFORE_BOUNDARY_GUARD.json','CHECK_FINAL.json')]
tool_walls=[.9672826,1.4207719,1.4479346,1.4277269]
cost={'run_wall_seconds':run['wall_seconds'],'audit_wall_seconds':audit['wall_seconds'],
      'preparation_check_tool_wall_seconds':tool_walls,
      'preparation_successful_check_internal_wall_seconds':[r['wall_seconds'] for r in checks],
      'recorded_wall_sum_with_check_tool_calls_seconds':run['wall_seconds']+audit['wall_seconds']+sum(tool_walls),
      'recorded_cpu_lower_bound_seconds':run['child_cpu_seconds_lower_bound']+run['supervisor_cpu_seconds']+audit['child_cpu_seconds_lower_bound']+audit['supervisor_cpu_seconds']+sum(r['cpu_seconds'] for r in checks),
      'max_sampled_aggregate_rss_bytes':max(run['peak_sampled_aggregate_rss'],audit['peak_sampled_aggregate_rss']),
      'excluded':'first failed check CPU/RSS, writing, setup tools/gaps, redteam and finalization not fully measured; not total energy or continuous research wall',
      'inherited_training_cost':'frozen JAMO48 and JAMO128 were reused; historical prior training not remeasured'}
with (HERE/'TOTAL_COST.json').open('x',encoding='utf-8') as f:json.dump(cost,f,indent=2)
post='''# 루미·전략 레드팀 사후 검토

판정: 고정된 문서 에피소드 기록 공유 레시피를 종료한다. 상시 GOAL은 active로 유지한다. 효과 관문을 통과하지 못했고 새 미노출 확인으로 이동하지 않는다.

45개 새 프로세스와 별도 감사가 완료됐다.88개 노출 문서106147사건을36회 평가한3821292개 확률 대조이며 독립 자료가382만개인 것은 아니다. 독립 원래 dense anchor 및 별도 명시적 분수 기록 참조와 최대차8.32667e-15다. 저장 모델 해시와 theta에서 재구성한K, 양수·열합1을 검사했다. 계약 입력18개·소스11개·계약 해시가 현재 파일과 일치한다.

기존 FROZEN5.307401803BPC, 온라인BASE5.644985238이다. 온라인화만으로0.337583435BPC 악화했다. Native1103은5.717438757,2801은5.765736172로 온라인BASE에도 추가 손실이다. Shuffle1103은5.765818557,2801은5.718415776이며 seed별 Native/Shuffle 우열이 뒤집힌다. 구조적 이득의 재현은 없다. Free와Diagonal도Frozen을 넘지 못했다.

학습8개 중Diagonal2개만 수렴했고 다른6개는 등록한24회 최대 반복으로 종료됐다. 제한 예산에서 실제 산출된 모델의 결과이며 이 함수군의 전역 최적해나 모든 에피소드 학습의 실패가 아니다. Native/Diagonal은 계수당 평균ridge 때문에 a의 유효 벌점도.0001/59 대.0001로 다르다. 작은 차이를 비트 공유만의 인과 효과로 확정하지 않는다.

48배경에서80개의 별도 문서로 규칙을 배우고128배경으로 통합한 것은 사전 고정돼 있으며 평가 누출은 아니다. 다만 배경 분포 변화·고정 절반 혼합·낮은 prior농도·제한 최적화 중 어느 것이 손실의 주원인인지 이 판만으로 분리하지 못했다. 각 후보가 강한 동결 모델을 무손실로 포함하는 함수군도 아니므로 최적화가 나쁜 적응을 완전히 끌 수 없다. 이것은 후속 원리 설계의 주의점이지 이 고정 판의 tau/혼합/seed/ridge/최적화 수리 재실행 허가가 아니다.

추론은codec별1회이므로 시간 차이를 안정적인 속도 승리로 쓰지 않는다. 공통 동결 배경의 과거 학습비는 새 비용에 포함되지 않는다. 새 준비·학습·변환·저장·재로딩·추론·감사와 감독 비용 및 미계측 범위는 TOTAL_COST.json에 기록했다. 준비 검산의 내부 시간과 도구 전체 시간을 구분해 중복 합산하지 않는다.

단계① 기존 완료 판정,② 구현2/2·효과0/2,③~⑥대기다. 전체달성률은 산정하지 않는다. 구현 검산이나 종료를 연구 성공으로 세지 않고 같은 레시피 수리 반복 없이 다른 근거 있는 원리로 진행한다.
'''
(HERE/'POSTREVIEW.md').write_text(post,encoding='utf-8')
report=(HERE/'REPORT.md').read_text(encoding='utf-8').replace('사후 루미·레드팀 검토 대기.','사후 루미·레드팀 검토 완료. POSTREVIEW.md와 TOTAL_COST.json 참조. 고정 레시피 종료, 상시GOAL active 유지.')
(HERE/'REPORT.md').write_text(report,encoding='utf-8')
files=['AUDIT_RESULT.json','WATCH.json','AUDIT_WATCH.json','REPORT.md','POSTREVIEW.md','TOTAL_COST.json']
with (HERE/'CLOSURE.json').open('x',encoding='utf-8') as f:json.dump({'status':'CLOSED_NO_GAIN_IN_EPISODIC_SHARING_DEVELOPMENT_SCOPE','contract_sha256':sha(ROOT/'CONTRACT.json'),'artifacts':{n:sha(HERE/n) for n in files},'sources_and_inputs_unchanged':True,'persistent_goal_must_remain_active':True,'automatic_repair_or_rerun':False,'scope':'fixed K family, fixed .5 mixture/tau1, meta48-to128 consolidation, exposed development, finite optimization'},f,indent=2)
print(json.dumps({'status':'CLOSED','persistent_goal':'active','cost':cost}))
