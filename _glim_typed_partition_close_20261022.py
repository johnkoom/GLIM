"""Post-run arithmetic and reporting only. No fitting or prediction replay."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
HERE=ROOT/'_glim_research_reset_20261022';OUT=HERE/'campaign_output'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    with path.open('x',encoding='utf-8') as file:json.dump(value,file,indent=2,allow_nan=False)
c=read(HERE/'CONTRACT.json');lock=read(HERE/'LOCK.json');watch=read(OUT/'WATCH.json');audit=read(OUT/'AUDIT.json');result=read(OUT/'RESULT.json')
assert watch['status']=='COMPLETE' and len(watch['completed'])==19 and watch['hashes_unchanged']
assert audit['status']=='PASS' and sha(HERE/'CONTRACT.json')==lock['contract_sha256']
assert all(sha(HERE/p)==h for p,h in c['sources'].items())
assert all(sha(Path(p))==h for p,h in c['inputs'].items())
arms=list(audit['arms']);fits={name:read(OUT/f'{name}.FIT.json') for name in arms}
bpc=result['bpc'];cache_gain=bpc['BASE']-bpc['CACHE'];native_gain=bpc['BASE']-bpc['NATIVE_FBF']
cost={'campaign_wall_seconds':watch['wall_seconds'],'campaign_cpu_lower':watch['child_cpu_lower']+watch['supervisor_cpu'],
      'sampled_combined_peak_rss':watch['sampled_peak_rss'],
      'output_files_bytes_before_postreview':sum(p.stat().st_size for p in OUT.iterdir() if p.is_file()),
      'preparation':{'math_initial':read(HERE/'MATH_CHECK.before-stable-sigmoid.json'),
                     'math_final':read(HERE/'MATH_CHECK.json'),
                     'integration_initial':{k:read(HERE/'rehearsal_output/RESULT.json')[k] for k in ('wall_seconds','cpu_seconds')},
                     'integration_final':{k:read(HERE/'rehearsal_output_v2/RESULT.json')[k] for k in ('wall_seconds','cpu_seconds')},
                     'synthetic_prior_bridge':{k:read(HERE/'BRIDGE_PROFILE.json')[k] for k in ('wall_seconds','cpu_seconds')},
                     'natural_resource_watch':read(HERE/'RESOURCE_WATCH.json'),
                     'raw_audit_watch':read(HERE/'RAW_WATCH.json')},
      'historical_prior_asset_records':[{'path':p,'wall_seconds':read(Path(p))['wall_seconds'],'cpu_seconds':read(Path(p))['cpu_self_seconds']} for p in c['fold_manifests']],
      'historical_final_prior_path':c['final_prior'],
      'limitations':['Some original prior counts/conversion and final prior creation costs are outside this run.',
                     'Preparation checks have mixed clock scopes and incomplete CPU/RSS sampling; do not sum overlapping child and supervisor clocks.',
                     'Code writing, compilation, search, agent reasoning and postreview costs are not fully metered.',
                     'Total research cost and speed superiority are not established.']}
write(OUT/'TOTAL_COST.json',cost)
maxerr=max(r['independent_prediction_error'] for r in audit['arms'].values())
lines=['# 연결 분할 학습 통합 개발 결과','',
       '**판정: 등록한 글림 고유 개선 관문 미달. 일반적인 문서 내 기억 효과는 컸고, 비트 구조의 추가 기여는 확인하지 못했다.**','',
       '학습·평가·독립감사·보고 19과정을 모두 완료했다. WATCH COMPLETE, AUDIT PASS, 종료 후 계약/소스/입력 해시 일치를 확인했다. 오류나 자원 미달로 끝난 판은 아니다.','',
       '| 방식 | 전체 원문 BPC |','|---|---:|']
for name,value in bpc.items():lines.append(f'| {name} | {value:.9f} |')
lines += ['',f'Native는 BASE보다 {native_gain:.9f} BPC 좋지만 CACHE 대비 개선은 {bpc["CACHE"]-bpc["NATIVE_FBF"]:.9f}로 등록 .02에 미달했다. NO_BIT가 Native보다 {bpc["NATIVE_FBF"]-bpc["NO_BIT_FBF"]:.9f}, SHUFFLE이 {bpc["NATIVE_FBF"]-bpc["SHUFFLE_FBF"]:.9f} 좋았다.',
          f'BASE→CACHE의 개선은 {cache_gain:.9f} BPC다. 이 차이는 BASE→Native 개선량의 {100*cache_gain/native_gain:.2f}%에 해당한다. 이는 점수 차이의 산술 비교이며 cache가 나머지 구조 효과의 인과적 원인이라는 분해 증명은 아니다.',
          '', '## 무엇을 배웠나','',
          '관측한 원문을 문서 안에서 다시 사용하는 것은 강한 개발 신호였다. FBF의 과거 기록 공유는 CACHE보다 조금 좋았지만, 등록한 실질 문턱을 넘지 못했다. 비트 없는 동일 경로가 더 좋아 글림 모양 구조의 효과로 귀속할 수 없다. 고정 유형 대비 Native의 약 .00358 BPC 개선도 전체 목표의 성공으로 세지 않는다.',
          '반복 노출 88문서106147사건의 개발 결과다. bootstrap의 동시95% 하한은 사전 비교 규칙을 구현하지만 과거 적응적 탐색 편향을 없애지 않는다. 미노출 확인·독립 재현·Transformer 비교를 실행한 것은 아니다.','',
          '## 정확성과 학습 범위','',
          f'원래 dense29와 배경 원문확률 최대차 {audit["prior_max_error"]:.3g}, 독립 dict 경로와 최종 확률 최대차 {maxerr:.3g}, GLIM/PACKED/INTEGER 확률차0이다. 최종 EVAL 행의 문서ID·사건수·합산bits를 독립 참조와 대조했다. 이는 공유 특징추출을 입력으로 받은 실행 감사이며 전체 모델 재학습의 독립 재현은 아니다.',
          '학습형 Native/Shuffle/Free/NoBit/Direct는 24iteration 상한이다. CACHE/Untyped/Random은 혼합계수 최적화 수렴으로 종료했다. FREE의 차원과 평균제곱 규제 및 제한된 최적화가 달라 모델족 최적성능 비교로 해석하지 않는다. 같은 고정 레시피의 판별 결과다.','',
          '## 비용과 다음 경계','',
          f'통합 감독 경과 {watch["wall_seconds"]:.3f}초, 기록 CPU 하한 {cost["campaign_cpu_lower"]:.3f}초, 표집 합산 최대RSS {watch["sampled_peak_rss"]}바이트다. 준비/기존prior/미계측비용은 TOTAL_COST에 구분했다. 이 숫자를 전체 연구 총비용이나 속도 이득으로 해석하지 않는다.',
          '고정된 두 글자 문맥·두 유형·FBF·학습 한도의 이번 판은 종료한다. 같은 자료에서 seed/계수/반복/유형수/경로 길이를 수리해 자동 재실행하지 않는다. 미래 오차 학습 전체나 글림 전체가 불가능하다고 결론내리지 않는다. 다음 후보는 실제로 달라지는 학습 상태와 일반 기억 대조를 넘을 인과 근거를 다시 선정해야 한다.','',
          '| 순차 단계 | 현재 |','|---|---|','| ① 비트 표현 | 기존 완료 판정 유지 |','| ② 관계 학습 | 구현2/2·효과0/2 |','| ③ 통합 알고리즘 | 대기 |','| ④ 구조·연산 이점 | 대기 |','| ⑤ 일반화·확장 | 대기 |','| ⑥ Transformer 초과 | 대기 |','',
          '전체 달성률 산정 불가. 실험 완주는 효과 관문 통과가 아니며 지속 GOAL은 미완료다. 최종 전략 레드팀 검토는 POSTREVIEW.md를 따른다.']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
write(OUT/'POSTRUN_HASH_CHECK.json',{'contract':True,'sources':len(c['sources']),'inputs':len(c['inputs']),'unchanged':True})
print(json.dumps({'verdict':result['verdict'],'cache_gain':cache_gain,'native_gain':native_gain,'native_over_cache':bpc['CACHE']-bpc['NATIVE_FBF'],'native_over_no_bit':bpc['NO_BIT_FBF']-bpc['NATIVE_FBF']}))
