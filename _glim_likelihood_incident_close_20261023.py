"""Reporting-only closure of an already stopped campaign. No model execution."""
import json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent;HERE=ROOT/'_glim_online_likelihood_state_20261023';OUT=HERE/'campaign_output'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
def main():
    c=json.loads((HERE/'CONTRACT.json').read_text());lock=json.loads((HERE/'LOCK.json').read_text())
    start=json.loads((OUT/'START.json').read_text());stop=json.loads((OUT/'ORPHAN_STOP.json').read_text())
    assert not (OUT/'RESULT.json').exists() and not (OUT/'FIT_0.json').exists()
    checks={'contract':sha(HERE/'CONTRACT.json')==lock['contract_sha256'],
            'sources':{p:sha(p)==h for p,h in c['sources'].items()},'inputs':{p:sha(p)==h for p,h in c['inputs'].items()}}
    okay=checks['contract'] and all(checks['sources'].values()) and all(checks['inputs'].values())
    write('HASH_AFTER.json',{**checks,'all_match':okay})
    prep=json.loads((OUT/'00_prepare.stdout').read_text().splitlines()[-1]);live=json.loads((OUT/'LIVE.json').read_text())
    partial=[json.loads(s) for s in (OUT/'PROGRESS.jsonl').read_text().splitlines()]
    cost={'recorded_prepare_cpu_lower':prep['cpu'],'orphan_fit_cpu_snapshot_lower':stop['cpu_snapshot'],
          'recorded_child_cpu_lower':prep['cpu']+stop['cpu_snapshot'],'supervisor_cpu_seconds':None,
          'supervisor_cpu_reason':'supervisor died before its terminal CPU summary; not zero',
          'start_to_orphan_stop_wall_seconds':stop['time']-start['time'],
          'goal_origin_to_orphan_stop_wall_seconds':stop['time']-c['budget_wall_origin_epoch'],
          'last_supervisor_sampled_combined_peak_rss_lower':live['sampled_combined_peak_rss'],
          'orphan_rss_snapshot':stop['rss_snapshot'],'preparation_cpu_budget_charge_not_measurement':900,
          'full_research_cost':'not fully measured; earlier preparation/rehearsals/reused priors/reasoning separate',
          'output_bytes':sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())}
    write('TOTAL_COST.json',cost)
    write('WATCH.json',{'status':'SUPERVISOR_FAILURE_ORPHAN_TERMINATED','reported_by':'reporting-only incident closure after verified child termination',
          'completed_stages':1,'total_planned_stages':8,'fit0_completed_documents':partial[-1]['completed'],'fit0_completed_events':partial[-1]['events'],
          'partial_online_learning':True,'quality_evaluation_started':False,'independent_audit_started':False,
          'scientific_stage_retries':0,'orphan_terminated':True,'hashes_unchanged':okay})
    write('CLOSURE.json',{'classification':'CLOSED_INCONCLUSIVE_SUPERVISOR_FAILURE','candidate_sealed':True,
          'terminal':True,'automatic_rerun':False,'quality_failure':False,'persistent_goal_complete':False,'redteam_postreview_pending':True})
    (OUT/'SUPERVISOR_FAILURE.txt').write_text('Source: exec session 13741 returned exit_code=1.\nwatch_campaign.py line54: os.replace(LIVE.tmp, LIVE.json)\nPermissionError: [WinError 5] Access is denied.\nSupervisor pid8184 terminated; fit0 child25804 remained live and was independently verified, killed and waited.\nConcurrent read of LIVE.json occurred shortly before failure; exact lock owner and duration are unverified.\n',encoding='utf-8')
    lines=['# 온라인 오차교정 실행 종료 — 감독기 오류로 효과 미결','',
        '**판정: CLOSED_INCONCLUSIVE_SUPERVISOR_FAILURE. 품질 실패가 아니다.**',
        f'계획8과정 중 준비1개 완료. 첫 학습률 .01에서 {partial[-1]["completed"]}문서/{partial[-1]["events"]}사건의 문서내 상태 갱신을 기록한 뒤 중단했다.',
        'TRAIN 전체 학습률 선정, 개발 예측, 독립 감사, 주관문 평가는 실행되지 않았다.',
        '', '감독기의 LIVE.tmp→LIVE.json 원자 교체가 Windows WinError5로 실패했다. 감독기 종료 뒤 학습 자식이 남았다.',
        '자식 명령/경로를 확인한 뒤 kill과 wait를 수행했다. 일반 파일 읽기와의 일시 공유 잠금이 원인일 가능성은 있으나 잠금 주체는 미확인이다.',
        '확인된 설계 결함은 상태 보고 예외가 예산 감독을 종료시키며 자식을 수거하지 않았다는 점이다.',
        '',f'기록 자식CPU 하한{cost["recorded_child_cpu_lower"]:.6f}초, 감독 시작~자식 중단{cost["start_to_orphan_stop_wall_seconds"]:.6f}초다.',
        '감독 CPU 최종 계측은 유실되어 미확인이며0으로 세지 않는다. 준비CPU900초는 실측이 아닌 예산 차감이다.',
        f'계약/소스89/입력20 해시 유지: {okay}. 원시 기록·부분학습 로그를 보존하고 같은 판을 수리·재실행하지 않는다.',
        '', '다음은 같은 알고리즘의 재시작이 아니다. 공통 감독의 비치명적 상태보고와 예외 시 자식 수거를 검증된 부품으로 만들고, 전략 원리 비교로 돌아간다.',
        '레드팀 사후검토는 POSTREVIEW.md에 별도로 남긴다. 효과 증거는 바뀌지 않았다.',
        '', '| 순차 단계 | 상태 |','|---|---|','| ① 비트 표현·기본 연산 | 기존 완료 |',
        '| ② 관계 학습·선택 | 구현2/2·효과0/2 |','| ③ LM 통합 | 선행 효과 관문 대기 |',
        '| ④ 구조·총비용 이득 | 선행 단계 대기 |','| ⑤ 일반화·확장 | 선행 단계 대기 |',
        '| ⑥ Transformer 초과 | 선행 단계 대기 |','', '전체 달성률 산정불가. 지속 연구 GOAL은 active·미완료다.']
    with (OUT/'REPORT.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps({'classification':'CLOSED_INCONCLUSIVE_SUPERVISOR_FAILURE','hashes_unchanged':okay,'cost':cost}))


if __name__=='__main__':main()
