"""Post-run arithmetic and closure only. No model training or rerun."""
import hashlib,json,statistics
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
c=json.loads((ROOT/'CONTRACT.json').read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(sha(ROOT/n)==h for n,h in c['sources'].items())
assert all(sha(Path(n))==h for n,h in c['inputs'].items())
assert sha(ROOT/'CONTRACT.json')==json.loads((ROOT/'LOCK.json').read_text(encoding='utf-8'))['contract_sha256']
a=json.loads((OUT/'AUDIT_RESULT.json').read_text(encoding='utf-8'))
w=json.loads((OUT/'WATCH.json').read_text(encoding='utf-8'))
aw=json.loads((OUT/'AUDIT.watch.json').read_text(encoding='utf-8'))
assert w['status']=='COMPLETE' and len(w['jobs'])==45 and aw['exit_code']==0
assert a['verdict']=='NO_GAIN_IN_REGISTERED_TOTAL_COST_SCOPE'
prep=[json.loads((ROOT/n).read_text(encoding='utf-8')) for n in ('MODEL_CHECK.watch.json','MODEL_CHECK_REPAIRED.watch.json')]
cost={'campaign_and_audit_supervised_wall_sum':w['wall_seconds']+aw['wall_seconds'],
      'campaign_and_audit_recorded_cpu_lower_bound':w['cpu_seconds_lower_bound']+w['supervisor_cpu_seconds']+max(aw['sampled_child_cpu_seconds'],a['audit_cpu_self_seconds']),
      'campaign_supervisor_cpu':w['supervisor_cpu_seconds'],
      'preparation_recorded_cpu_lower_bound':sum(r['sampled_child_cpu_seconds'] for r in prep),
      'preparation_recorded_wall_sum':1.241653+sum(r['wall_seconds'] for r in prep),
      'peak_sampled_aggregate_rss_bytes':max(w['peak_rss'],aw['aggregate_sampled_peak_rss']),
      'missing_cpu':'first radix preparation; preparation supervisors; audit supervisor; source review/editing/postreview; final unsampled process tails',
      'wall_scope':'sum of supervised execution intervals, not continuous research elapsed time'}
cost['all_recorded_cpu_lower_bound']=cost['campaign_and_audit_recorded_cpu_lower_bound']+cost['preparation_recorded_cpu_lower_bound']
cost['all_recorded_execution_wall_sum']=cost['campaign_and_audit_supervised_wall_sum']+cost['preparation_recorded_wall_sum']
with (OUT/'TOTAL_COST.json').open('x',encoding='utf-8') as f:json.dump(cost,f,indent=2)
report=(OUT/'REPORT.md').read_text(encoding='utf-8').replace('사후 전략 레드팀 검토는 아직 별도 완료해야 한다.','사후 루미·전략 레드팀 검토 완료. 등록 환경의 비용 이득 없음으로 이 후보를 종료한다. 아래 비용 한계와 분모를 함께 적용한다.')
report+='''

## 최종 검토와 종료

같은 88문서의 106,147평가 사건을 45개 실행에서 비교한 총 4,776,615개 확률 비교가 모두 일치했다. 독립 자료 477만 건이 아니다. 세 학습 규모의 원문 count 해시도 일치했다. 입력·실행 소스·계약 봉인은 재확인했다.

최대 규모의 GLIM RADIX는 정수 DICT보다 작업 경과 3.434배, 작업 CPU 3.449배였다. 같은 GLIM DICT 대비 저장량도 약29.8% 늘었다. GLIM 학습·마무리 중앙값은 DICT 2.159초에서 RADIX 14.991초, 예측은 0.794초에서 2.629초였다. 라벨 공유로 줄인 표현보다 경로 갱신·공유 관리의 비용이 컸다는 해석과 일치한다. 개별 연산별 프로파일을 측정한 것은 아니므로 원인을 그보다 세밀하게 확정하지 않는다.

감독 CPU가 213.8125초로 컸다. 실행 중 반복한 재귀 출력 감시가 상당한 부담을 만들었다. 따라서 시간 비율은 이 감시 환경의 관측이며 비감시 실행·다른 언어·하드웨어 일반 성능으로 확대하지 않는다. 자식 작업 CPU 역시 증가했으므로 경과 차이를 감시 간섭만으로 설명하지 않는다. 결과를 본 뒤 감시기나 구현을 바꿔 같은 판을 재실행하지 않는다.

캠페인+감사의 감독 실행 경과 합은 453.123132초, 기록 CPU 하한은 657.328125초다. 준비 실패 및 수정 검산의 CPU 하한0.78125초와 별도 준비 실행 경과 합2.160902초도 보존했다. 모든 기록을 합친 CPU 하한658.109375초, 실행 경과 합455.284034초다. 첫 radix 준비·감사 감독기 등 일부 CPU는 미측정이며 호출 사이 시간·코드 검토 시간을 포함한 연속 연구 총시간이 아니다. 표집 최대 합산 RSS는 약403.5MiB였다. 총비용을 정확한 완전 계측값으로 주장하지 않는다.

이번 구현은 채택하지 않는다. 온라인 count를 공유 압축하는 이 후보의 비용 가설을 종료하며 자동 재실행하지 않는다. 이는 글림 전체·비트 기반 관계학습·다른 실행 원리의 불가능성 판정이 아니다. 다음 후보는 같은 장부를 다시 포장하는 수리보다 학습·조회에서 수행해야 하는 작업 자체를 줄이는 원리인지 먼저 검토한다. 새 후보의 효과는 아직 확인하지 않았다.

제한 실행 GOAL의 실험·독립감사·사후검토는 완료했다. 최종 Transformer 초과 목표는 미완료이며 단계② 효과관문0/2는 변하지 않는다.
'''
(OUT/'REPORT.md').write_text(report,encoding='utf-8')
closure={'status':'CLOSED_NO_GAIN','redteam':'progress_metric_review: postreview complete; limited no-gain verdict supported',
         'runs':45,'unique_evaluation_documents':88,'unique_evaluation_events':106147,
         'probability_comparisons':sum(x['probabilities_checked'] for x in a['checks']),
         'probability_max_error':max(x['max_error'] for x in a['checks']),
         'sources_inputs_contract_unchanged':True,'auto_rerun':False,'cost':cost,
         'output_bytes_before_closure':sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),
         'artifact_hashes':{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}}
with (OUT/'CLOSURE.json').open('x',encoding='utf-8') as f:json.dump(closure,f,indent=2)
print(json.dumps({'status':closure['status'],'cost':cost}))
