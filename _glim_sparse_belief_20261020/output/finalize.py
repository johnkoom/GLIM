import json,hashlib,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
c=json.loads((ROOT/'CONTRACT.json').read_text(encoding='utf-8'))
lock=json.loads((ROOT/'LOCK.json').read_text(encoding='utf-8'))
assert lock['contract_sha256']==sha(ROOT/'CONTRACT.json')
assert all(sha(ROOT/p)==h for p,h in c['sources'].items())
assert all(sha(Path(p))==h for p,h in c['inputs'].items())
a=json.loads((HERE/'AUDIT_RESULT.json').read_text(encoding='utf-8'))
assert a['verdict']=='NO_GAIN_IN_PRUNED_BELIEF_DEVELOPMENT_SCOPE'
run=json.loads((HERE/'WATCH.json').read_text(encoding='utf-8'))
audit=json.loads((HERE/'AUDIT_WATCH.json').read_text(encoding='utf-8'))
assert run['status']==audit['status']=='COMPLETE' and len(run['jobs'])==54
cost={'run_wall_seconds':run['wall_seconds'],'audit_wall_seconds':audit['wall_seconds'],
      'preparation_watch_wall_seconds':[60.0781637,23.7338366],
      'recorded_wall_sum_seconds':run['wall_seconds']+audit['wall_seconds']+60.0781637+23.7338366,
      'recorded_cpu_lower_bound_seconds':run['child_cpu_seconds_lower_bound']+run['supervisor_cpu_seconds']+audit['child_cpu_seconds_lower_bound']+audit['supervisor_cpu_seconds']+59.75+.125+23.46875+.078125,
      'max_sampled_aggregate_rss_bytes_including_preparation':877342720,
      'excluded':'writing, tool startup/gaps, some preparation, finalization and redteam costs not fully measured; not total energy or continuous research wall',
      'inherited_training_cost':'previous frozen model training not remeasured; current scope frozen whole-inference lifecycle'}
with (HERE/'TOTAL_COST.json').open('x',encoding='utf-8') as f:json.dump(cost,f,indent=2)
post='# 루미·전략 레드팀 사후 검토\n\n'
post+='54회 실행과 독립 dense 참조 감사 완료. 88개 노출 문서·106147개 사건을 반복한 것이며 5731938개가 독립 자료는 아니다. 입력16개·소스13개 및 계약 해시가 일치한다. 확률 최대차5.56e-16은 정확 경로 또는 같은 절단 참조와의 차이다.\n\n'
post+='JAMO_GLIM_PRUNE6.808초 대 가장 빠른 정확 JAMO_INTEGER_EXACT_ACTIVE7.174초. 약5.11% 절감으로 등록20% 관문에 미달했다. 품질 악화0.00056676BPC, 문서 paired95%상한0.00108874로 허용0.002는 통과했다. native 추가 비용 이득은 없다.\n\n'
post+='JAMO route 실제 계산394682→138335로 약64.95% 감소했다. support·조회·계산·캐시 hit를 구분하며 계산 절감을 전체 처리비 절감으로 확대하지 않는다. 정확 활성 대조도 캐시와0상태 생략을 사용하므로 더 느린 DENSE를 기준으로 바꾸지 않는다.\n\n'
post+='준비 cap와 수정 검산 포함 기록 경과 합527.7198711초, CPU하한518.59375초. 미측정 비용은 TOTAL_COST.json에 명시한다. 학습 포함 총비용이나 GLIM 독점 학습 이득이 아니다.\n\n'
post+='판정: 고정epsilon.001 가지를 종료한다. epsilon·절단 규칙·같은 평가자료의 미세 수리 재탐색을 하지 않는다. 상시 연구 GOAL은 active이며 단계② 구현2/2·효과0/2, 후속 단계 대기, 전체달성률 산정불가를 유지한다.\n'
(HERE/'POSTREVIEW.md').write_text(post,encoding='utf-8')
report=(HERE/'REPORT.md').read_text(encoding='utf-8').replace('사후 루미·레드팀 검토 대기.','사후 루미·레드팀 검토 완료. POSTREVIEW.md 및 TOTAL_COST.json 참조. 고정 epsilon 후보 종료, 상시 GOAL active 유지.')
(HERE/'REPORT.md').write_text(report,encoding='utf-8')
artifacts={p.name:sha(p) for p in (HERE/'AUDIT_RESULT.json',HERE/'WATCH.json',HERE/'AUDIT_WATCH.json',HERE/'TOTAL_COST.json',HERE/'POSTREVIEW.md',HERE/'REPORT.md')}
with (HERE/'CLOSURE.json').open('x',encoding='utf-8') as f:json.dump({'status':'CLOSED_NO_GAIN_IN_PRUNED_BELIEF_DEVELOPMENT_SCOPE','contract_sha256':sha(ROOT/'CONTRACT.json'),'sources_and_inputs_unchanged':True,'artifacts':artifacts,'persistent_goal_must_remain_active':True,'automatic_repair_or_rerun':False},f,indent=2)
print(json.dumps({'status':'CLOSED','persistent_goal':'active','cost':cost}))
