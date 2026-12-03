"""Audit saved evidence only; never fit or predict."""
import hashlib, json, math
from pathlib import Path

p = Path(__file__).resolve().parent
o = p / 'output'
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

r, freeze, contract = read(o/'RESULT.json'), read(o/'FREEZE.json'), read(p/'CONTRACT.json')
watch, guard = read(o/'WATCH.json'), read(o/'RECURSIVE_OUTPUT_GUARD.json')
errors = []
for name, digest in contract['sources'].items():
    if sha(p/name) != digest: errors.append('source:' + name)
if sha(o/'documents.jsonl') != freeze['input_sha256']: errors.append('input_hash')
for stage in freeze['stages']:
    d = o / ('stage_' + str(stage['size']))
    if sha(d/'COUNTS.json') != stage['count_sha256']: errors.append('counts_hash')
    for family, digest in stage['model_sha256'].items():
        if sha(d/(family+'.json')) != digest: errors.append('model_hash:' + family)
max_error, denominators = 0.0, {}
for size, splits in r['stages'].items():
    for split, data in splits.items():
        reference = [(x['doc'], x['events']) for x in data['scores']['NATIVE']]
        denominators[size + ':' + split] = {'documents':len(reference), 'events':sum(x[1] for x in reference)}
        for family, rows in data['scores'].items():
            if [(x['doc'],x['events']) for x in rows] != reference: errors.append('alignment')
            calculated = math.fsum(x['raw_bits'] for x in rows)/sum(x['events'] for x in rows)
            max_error = max(max_error, abs(calculated-data['bpc'][family]))
if max_error > 1e-12: errors.append('bpc_reconstruction')
if watch['status'] != 'COMPLETE' or guard['reason'] is not None: errors.append('resource_terminal')
audit = {'status':'PASS' if not errors else 'FAIL', 'errors':errors,
         'method':'saved losses and hashes only; no fit, prediction or download',
         'denominators':denominators, 'max_bpc_reconstruction_error':max_error,
         'new_fits':r['new_fits'], 'complete_gradients':sum(f['fit']['complete_gradient_available'] for f in r['fits']),
         'convergence_proven':sum(f['fit']['convergence_proven'] for f in r['fits']),
         'recorded_cpu_with_guard':watch['sampled_cpu_including_supervisor']+guard['cpu_seconds'],
         'main_peak_rss_bytes':watch['sampled_aggregate_peak_rss'], 'guard_rss_included':False,
         'guard_added_during_run':True, 'whole_goal_complete':False}
write(o/'POST_RUN_AUDIT.json',audit)
assert not errors, errors

lines = ['# 세 학습 규모 통합 캠페인 사후 보고', '',
 '판정: 등록한 최대 규모의 품질 문턱 실패. 실행과 사후 산술·해시 검산은 완료했어.', '',
 '루미와 레드팀의 판단은 일치해. 관계 모델은 고정 원문 기준선보다 좋지만, 이번 Native 표현은 독립 자모·정수보다 나빠. 자료량만 늘려 추월한다는 근거도 얻지 못했어.', '',
 '| 학습 문서 | 학습 사건 | 글림 | 자모 | 정수 | 압축 비트 | 고정 Write | B114 |',
 '|---:|---:|---:|---:|---:|---:|---:|---:|']
events={16:22326,48:67635,128:181760}
for n in (16,48,128):
    b=r['stages'][str(n)]['CONF']['bpc']
    lines.append('| '+str(n)+' | '+str(events[n])+' | '+' | '.join(f'{b[k]:.6f}' for k in ('NATIVE','JAMO','INTEGER','PACKED_BITS','NATIVE_CONST','B114_FIXED'))+' |')
lines += ['', 'BPC는 낮을수록 좋아. 최대 규모 Native−JAMO는 +0.003827BPC, 문서 부트스트랩 구간은 [+0.001501,+0.006182]야. Native−INTEGER는 +0.001620BPC, 구간은 [+0.000173,+0.003201]야. 고정 Write와의 차이는 +0.0000217BPC이고 구간이 0을 포함해. 추가 Write 효과는 확인하지 못했어.', '',
 '자료는 학습128·개발24·확인64문서야. 확인 분모는 75,679사건이며 모든 팔의 문서·분모가 같아. 15학습 모두 완전한 기울기를 확보했지만 수렴을 증명한 학습은 없어. 최대 규모는 시간 제한 안에서 7~8회 갱신했어. 이번 비교는 제한 예산 성능이며 최적 수렴 성능 비교는 아니야.', '',
 '같은 Native 함수를 정수·압축 관측으로 실행한 문서 손실 차이는 0이야. 이는 함수 재현이고 독립 학습 우위는 아니야. dense/sparse 비교는 동결 모델의 전체 기울기 1회 진단이라 전체 학습 속도 우위로 확대하지 않아.', '',
 f"주 감독 경과 {watch['wall_seconds']:.3f}초. 보조 감독을 포함한 기록 CPU {audit['recorded_cpu_with_guard']:.6f}초. 주 감독 최대 RSS {watch['sampled_aggregate_peak_rss']}바이트. 보조 감독 RSS는 포함되지 않았어. 원 감독의 비재귀 출력 감시 결함 때문에 실행 중 재귀 감독을 추가했고 학습 소스·모델·판정 문턱은 바꾸지 않았어. 감시는 표본 측정이며 운영체제 강제 할당량은 아니야.", '',
 '자료는 고정 공개 한국어 위키피디아 행 범위에서 선택했어. 길이·한글·중복 조건을 적용한 표본이므로 한국어 전체의 대표 표본으로 보지 않아. 지정한 과거 자료와 새 묶음 내부의 중복을 검사했으며 모든 과거 실험과의 중복 배제를 증명하지 않아. 저장소 SHA 전후 일치는 데이터 서버 캐시가 해당 버전에 결속됐다는 증명이 아니야. 전체 본문을 읽었지만 학습은 TRAIN에 한정했고 DEV/CONF 채점은 모델 동결 뒤에만 했어.', '',
 '모든 모델은 실수 확률과 계수를 써. 외부 임베딩은 없지만 순수 비트 연산만으로 학습한 모델은 아니야. 공통 관계장부의 준비는 Native 기반이며 표현별 전체 배포 비용과 동일 함수·유효 용량의 인과 비교는 남아 있어. Transformer 비교도 하지 않았어.', '',
 '이번 판은 종료하고 같은 확인 자료에 상한·seed·계수를 바꿔 재실행하지 않아. 종성 기억의 재사용 이득은 자산으로 남겨. 다음 큰 판단은 더 넓은 문맥의 관계를 학습할 단위가 필요한지, 그 단위가 전체 예측과 총비용을 함께 개선할 수 있는지야. 전체 GOAL은 계속 활성 상태로 유지해.', '',
 '| 순차 단계 | 달성률 | 상태 |', '|---|---:|---|',
 '| ① | 100%(4/4) | 완료 |', '| ② 관계 학습·선택 | 83%(5/6) | 진행 |',
 '| ③ | 0% | 대기 |', '| ④ | 0% | 대기 |', '| ⑤ | 0% | 대기 |', '| ⑥ | 0% | 대기 |', '',
 '달성률은 체크리스트이며 성능 또는 성공 확률이 아니야.']
(o/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
write(o/'CLOSURE.json', {'status':'CLOSED','scientific_verdict':r['scientific_verdict'], 'quality_gate':False,'audit':'PASS','redteam_postreview':'AGREES_WITH_SCOPED_FAILURE','automatic_retry':False,'whole_goal_complete':False})
(o/'REDTEAM_POSTRUN.md').write_text('# 레드팀 사후 검토\n\n기존 사용자 지정 레드팀 glim_campaign_redteam_20261014의 읽기·산술 감사 결론: 등록 품질 문턱 실패 판정에 동의. 입력·소스·15모델·3통계 해시 일치. 분모 정렬과 저장 손실 BPC 재구성 확인. 자료량별 Native 추월 근거 없음. 추가 Write 이득 미확인. 제한 예산·표본·공통 장부 비용·보조 감독 RSS 한계를 유지. 점수기·학습기 재실행 없음. 전체 GOAL 완료 아님.\n',encoding='utf-8')
for name in ('CURRENT_RUN.json','PREPARED.json'):
    v=read(p/name);v.update(status='CLOSED',scientific_verdict=r['scientific_verdict'],post_run_audit='PASS',whole_goal_complete=False,automatic_retry=False)
    write(p/name,v)
audit['final_recursive_output_bytes']=sum(x.stat().st_size for x in o.rglob('*') if x.is_file())
write(o/'POST_RUN_AUDIT.json',audit)
assert sum(x.stat().st_size for x in o.rglob('*') if x.is_file()) < contract['disk_bytes']
print(json.dumps(audit,ensure_ascii=True))
