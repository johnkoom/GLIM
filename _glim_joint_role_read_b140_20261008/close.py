"""Close immutable synthetic evidence without changing learner or roadmap gates."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    p=H/name;assert not p.exists(),p
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
r=load(H/'RESULT.json');a=load(H/'AUDIT.json');assert a['verdict']=='PASS'
assert (H/'REDTEAM_POSTRUN.md').exists()
watch=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(watch)==2 and all(w['exit_code']==0 and w['stopped_for'] is None for w in watch)
child_seconds=sum(w['seconds'] for w in watch);assert child_seconds<=30
peak=max(max(w['peak_working_set_bytes'],w['max_sampled_private_bytes'],w['peak_pagefile_bytes']) for w in watch)
prep=load(H/'PREP_COST.json');verdict=r['proposed_verdict'];passed=r['matched_quality_gate']
decision={'schema':'glim.b140.decision.v1','verdict':verdict,'audit':'PASS','quality_gate_pass':passed,
    'mechanical_result':'PASS_CAUSAL_JOINT_EVIDENCE_AND_FULL_RAW_LIKELIHOOD',
    'main_attempts':1,'audit_attempts':1,'stage2_checklist':'5/6','stage2_percent':83,
    'stages_3_to_6':'WAIT','goal_unmet':True,'natural_adoption':False,'native_exclusive_quality_proven':False,
    'next_action':'Design natural learned-library transfer contract; no automatic run.' if passed else
                  'Close registered quality route without retuning; retain exact count evidence and fallback bound as scoped components.',
    'partial_or_failed_artifacts_changed':False}
save('DECISION.json',decision)
cost={'main_child_seconds':watch[0]['seconds'],'audit_child_seconds':watch[1]['seconds'],'total_child_seconds':child_seconds,
      'prepare_seconds':prep['seconds'],'measured_prepare_plus_children_seconds':prep['seconds']+child_seconds,
      'peak_recorded_memory_bytes':peak,'artifact_bytes_at_cost_freeze_excluding_closure':0,
      'main_attempts':1,'audit_attempts':1,'cap_retries':0,'new_source_global_fits':0,'common_parent_fits':1,
      'programs':58,'natural_runs':0,'gpu_runs':0,'paid_calls':0,
      'unmeasured':['agent implementation/review/report wall and token cost','setup/import before prepare timer','report/closure preparation cost'],
      'not_end_to_end_speed_benchmark':True}
report=ROOT/'GLIM_새단어결합역할조회_B140_합성원문결과_2026-10-08.md'
assert not report.exists()
table='\n'.join(f'| {name} | {r["bpc"][i]:.9f} | {r["matched_bpc"][i]:.9f} | {r["outside_bits"][i]/r["outside_raw_symbols"]:.9f} | {(r["matched_bits"][i]-r["matched_bits"][0])/r["matched_raw_symbols"]:+.9f} |' for i,name in enumerate(r['models']))
text=f'''# B140 새 단어의 결합 역할 조회: 합성 원문 결과

판정은 **{verdict}**다. 독립 감사는 PASS다. 등록한 품질 문턱은 {'통과' if passed else '실패'}했다. 기계적 연결 통과와 품질 판정을 분리한다.

## 무엇을 바꿨나

B139는 이미 역할을 아는 source만 읽었다. B140은 새 source의 기본 성향과 반응 역할을 같이 추정한다. source마다 문맥0/1/UNKNOWN과 literal0/1의6개 정수 count를 기록한다. 이 count에서 동결57프로그램의 결합 증거와 인과 SOURCE_KT의 증거를 계산한다. 정답 전 예측을 저장하고 어절을 채점한 뒤 count를 한 번 갱신한다.

기대 LM 장점은 한 문맥에서 모호한 기본 성향·역할을 보존하고, 다른 문맥을 관측할 때 공유 반응을 읽는 것이다. canonical GLIM은 단어·문맥·문자빈도·literal의 가역 주소로 이어진다. 내부 비트 구조로 의미 관계를 발견하거나 품질이 좋아졌다는 검사는 아니다.

Bayes 전문가 혼합, KT 기본 경로, odds 반응은 기존 원리다. B19의 잠재 후보 책임, B117/GACTM의 우도 혼합, RPPER의 현재 확률과 후속 상태 차이를 계승했다. 이번은 결합 모호성을 유지하는 causal Read와 전체 원문 확률의 연결 검사다. 새 수학이나 역사상 최초의 알고리즘이라고 부르지 않는다.

## 실제 채점과 품질

새 source12개×192문서={r['docs']}문서의 실제 'context source target' 원문을 모두 채점했다. 전체 {r['raw_symbols']}기호와 {r['word_events']}어절·경계 사건이다. 원문의 앞선 context/source, 공백, 빈 어절, ASCII, EOS도 손실에 포함했다. Unicode scalar 전체와 모든 whitespace 경계의 양의 확률은 공통 G와 B로 연결했다. surrogate는 제외했다.

첫9source는 .2/.5/.8 부모×NONE/ROLE0/ROLE1이다. 밖의3source는 .37/.63 NONE 또는16문서마다 역할이 바뀐다. 진짜 source 부모·역할은 예측기 MODEL에 주지 않았다. θ와 알려진 context 역할은 B139에서 동결해 계승했다. true family는 합성 generator가 사용하는 library에 한정된다.

등록 문턱은 가족내 원문 전체에서 모든6대조보다 최소 .002BPC 이득이다. seed와 가설군·θ·prior·grid·길이·문턱을 수리하지 않았다. BPC는 원문 Unicode 기호와 EOS를 분모로 쓴 이번 합성 정의다. 토크나이저나 다른 보고서의 BPC와 직접 비교하지 않는다.

| 예측기 | 전체 BPC | 가족내 BPC | 외부3source BPC | 가족내 JOINT 이득 BPC |
|---|---:|---:|---:|---:|
{table}

FACTOR_UPDATE는 관측 후 가족후험의 부모×역할 상관을 주변곱으로 지운다. MAP_READ는 Read만 최대후험 프로그램으로 확정한다. PRIOR_READ는 같은 초기 가족prior와 인과 KT를 사용한다. 세 KT대조도 같은 G·K·경계와 인과 count를 쓴다. 각 숫자는 단일 고정 seed의 합성 적응 결과이며 신뢰구간·자연 전이가 아니다.

## 독립 검산과 손해상한

독립 감사는 core/run을 import하지 않았다. 모든 {a['causal_ticket_checks']}개 예측 전 ticket과 실제 원문 우도를 다른 순차 posterior 갱신으로 재계산했다. 최종 count식의 증거, count 장부의 덧셈 합성, 전역 FIT 부모, prefix 연결, 경계 정규화도 확인했다. source 장부 {a['joint_count_composition_books']}개, 합법 prefix 정규화 {a['legal_prefix_normalizations']}개, 한글11172개 가역 주소의 유일성, surrogate2048개 거부를 검사했다. 빈 어절 {a['empty_words_scored']}개와 ASCII가 든 어절 {a['ascii_words_scored']}개가 실제 채점됐다.

JOINT는 prior.5인 인과 SOURCE_KT를 포함한다. 같은 G·경계와 고정 반응library에서 혼합 원문 우도는 SOURCE_KT 우도의.5배 이상이다. 따라서 source별 모든 원문 prefix에서 누적손해가1bit를 넘지 않는다. 감사가 검사한 최대값은 {a['max_every_raw_symbol_prefix_regret_bits']:.12f}bit다. 전체 문서에서 주소 수와 무관한1bit 상한은 아니다. 이 상한은 품질 승리나 보호 안전성을 뜻하지 않는다. 장부는 source수와 함께 커지며 고정크기라고 부르지 않는다. count 덧셈 합성은 JOINT에 한정하며 순서 의존적인 FACTOR_UPDATE는 합쳐 복원하지 않는다.

별도 유리수 반례의 첫 예측은 결합과 주변곱 모두.5다. 다른 문맥의 출력0 관측 뒤 다음 예측은 결합.82,투영.66이다. 이 숫자는 B139 θ의 측정값이 아니라 정확한 두 부모×두 역할 반례다.

## 비용과 종료

main {watch[0]['seconds']:.9f}초,audit {watch[1]['seconds']:.9f}초,합 {child_seconds:.9f}/30초다. 각각1회이며 cap 재시도0이다. 준비 측정 {prep['seconds']:.9f}초를 더한 측정 합은 {prep['seconds']+child_seconds:.9f}초다. 기록 메모리 최대 {peak}바이트다. 실험 폴더는 closure 제외 COST 동결 시 {{ARTIFACT}}바이트다. 보고서는 폴더 밖에 따로 보존한다. 준비 import 일부와 구현·레드팀·보고의 전체 비용은 미측정이며0으로 세지 않는다. 전체 LM 속도 비교가 아니다. GPU·유료·자연 실행0이다.

{'품질 관문을 통과했어도 library가 자연 자료에서 학습된 것은 아니다. 다음은 자연 library와 새로운 단어군·문서에 대한 target-blind 계약 설계까지다. 자동 실행 권한으로 바꾸지 않는다.' if passed else '등록 품질 경로는 실패로 닫는다. 이 seed·θ·prior·grid·η를 손봐서 재시도하지 않는다. 결합 count의 정확성·전체 원문 연결·KT 손해상한은 부품 증거로 보존한다. 이 고정 합성library를 자연실행으로 자동 확대하지 않는다.'}

미확인은 신규 context 역할 발견, 자연 관계library의 학습, 적응 없는 처음 보는 단어군·문서 재현, GLIM 내부 구조의 품질·총비용 이점이다. UNKNOWN context는 기본경로로만 읽는다.

## 순차 단계도

| 순서 | 단계 | 체크리스트 달성율 | 현재 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 구조 | 100% (4/4) | 완료 |
| ② | 관계 학습·선택 | 83% (5/6) | 현재 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |

83%는 체크리스트다. 성능·성공 확률·목표까지 거리로 해석하지 않는다. 최종 목표는 미달성이며 실행 GOAL은 계속 진행한다. ②의 남은 관문은 자연 관계 발견·선택의 예측 이득을 처음 보는 단어군·문서에서 재현하는 것이다. 부품 검산만으로 ③을 시작하거나 뒤 단계 달성율을 올리지 않는다.
'''
# Cost is explicitly frozen before closure. Stabilize its own serialized size once.
cost_path=H/'COST.json';cost_path.write_text(json.dumps(cost,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for _ in range(8):
    total=sum(p.stat().st_size for p in H.iterdir() if p.is_file())
    if cost['artifact_bytes_at_cost_freeze_excluding_closure']==total:break
    cost['artifact_bytes_at_cost_freeze_excluding_closure']=total
    cost_path.write_text(json.dumps(cost,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
else:raise AssertionError('Cost size did not stabilize')
report.write_text(text.replace('{ARTIFACT}',str(total)),encoding='utf-8')
files=[{'path':str(p),'sha256':sha(p)} for p in sorted(H.iterdir()) if p.is_file()]
files.append({'path':str(report),'sha256':sha(report)})
save('CLOSURE.json',{'schema':'glim.b140.closure.v1','verdict':verdict,'files':files,'roadmap_excluded_mutable':True})
for e in load(H/'CLOSURE.json')['files']:assert sha(e['path'])==e['sha256']
final=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert final<=64*1024**2
print(json.dumps({'verdict':verdict,'closure_files':len(files),'folder_bytes_including_closure':final,'child_seconds':child_seconds,'stage2_percent':83}))
