# B42: 자연 원문의 공동 Fork 관계 선택

**후속 읽기검산 종결:** `_glim_joint_forks_b42_audit_completion_20261001`의 별도45초 계약에서 smoke0.381857초+독립감사12.689991초=13.071847초로 TRUE1,190조건/47,120joint를 모두 검산했다. 비용문턱초과0/최고24.004868bit<55.111021bit, original 모델/결과/계수/rank 불변, 전체PASS다. 원래20초중단과97.026201초를보존했으며 별도후속포함총110.098048초다. 아래 최초 미완료 기록은 당시 상태이며 최신 상태는COVERAGE_AUDIT.json/CLOSURE.json을우선한다. 고정FIT계수 family에서shortlist누락만의설명은배제됐다. 새로운 SELECT최적계수 전체공간에 대한 부정은 아니다.

2026-10-01. **본실험 NO_GAIN_IN_SCOPE, 본실험 전체 독립 감사 PASS.** 별도 TRUE 전수 coverage 계산은 완료했으나 그 독립 감사는 TIME_LIMIT으로 미완료다. 두 검증 상태를 합치지 않는다. goal은 active다.

## LM 이점과 확인한 연결

`ordered canonical GLIM 부분조건 → 여러 합법 출력 Fork의 관계 증거 공유 → source 조건을 한 번 기록·조회 → 독립 문서 예측 개선`의 학습·선택 연결을 검사했다. B41의 제공된 source/합성 law 양성을 자연 원문에서 확인하는 단계② 진단이다. 조건 공유의 ideal code-length penalty와 실제 실행 비용은 별개다.

B38 source FIRST/LAST/INNER2, 기존 부모 RECENT,16개 output pool, source registry, 분할, min512, 한 번의 Newton/clip±1, 원래 CAL/DEV/gate를 유지했다. 같은 source 조건에 최대2Fork를 공동 선택하도록 바꿨다. source 없는 ROOT와 모든8입력대조에 동일하게 허용했다. support group 합집합 C와 모든 D=C×k계수 및 subset 주소를 과금했고 single에는 flag1bit만 추가했다. B40 OUT Credit과 섞지 않았다.

State는 순서 보존 packed bits, Write는 고정 부모의 N/G/H 누적, Compose는 그 통계의 가산 합성, Read는 합법 출력 경로의 Fork logratio 합, Credit은 FIT 계수+별도 SELECT 증거와 비용, LegalOutput은 canonical codec이다. fixed-parent 합성 범위이며 임의 적응 parent나 통합 일반 LM 완성을 주장하지 않는다.

GROW106,721기호 중 innerFIT84,822(활성67,390), innerSELECT21,899(활성17,785); DEV24문서65,234기호/작성자키2개다. 새 어절 위치42,824/값5,811, 비어 있지 않은 새 어절 위치31,042다. 이미 노출된 개발 DEV이며 최종 HOLDOUT이 아니다.

## 본실험: 전체 검산 완료

| 모델 | source 후보 | 적격 single 규칙 | 적격 joint 규칙 | 정밀평가 joint 수 | 채택 |
|---|---:|---:|---:|---:|---|
| CURRENT_SINGLE | 178 | 1,539 | 10,362 | 6 | 미선택 |
| CURRENT_JOINT | 508 | 3,417 | 21,487 | 5 | 미선택 |
| TRUE_SINGLE | 356 | 3,090 | 20,853 | 4 | 미선택 |
| TRUE_JOINT | 1,190 | 7,564 | 47,120 | 3 | 미선택 |
| SHUFFLE_JOINT | 1,190 | 11,836 | 74,061 | 0 | 미선택 |
| TOKEN_JOINT | 1,190 | 18,140 | 130,377 | 1 | 미선택 |
| JAMO_JOINT | 1,418 | 3,163 | 14,853 | 3 | 미선택 |
| UNDIR_JOINT | 1,190 | 8,272 | 52,368 | 0 | 미선택 |

총 single57,021/joint371,481개를 FIT에서 등록·순위화했고 각 모델 상위24개, 합계192개를 innerSELECT에서 정확 평가했다. 그중 joint22개( TRUE_JOINT3개 )다. 모든 규칙이 미선택되어 추가 관계 보정은0이다. ROOT 역시 미선택이다.

| 전체 원문 모델 | BPC |
|---|---:|
| BASE | 6.081752434 |
| RECENT | 6.046183790 |
| PAIR | 6.047119249 |
| TRUE_JOINT 및 모든 신규 대조 | 6.046183790 |

TRUE의 정밀평가 최고 single은 B.LAST19/query1: 이득15.692192bit < 비용35.426918bit다. 정밀평가 최고 joint는 같은 source와 query1/2: 이득20.083250bit < 비용55.111021bit다. 공동 선택이 허용되고 실제 후보가 평가됐지만 비용을 상쇄할 관계 증거가 부족했다. 비용을 낮춰 사후 채택하지 않았다. 전체·새 어절층의 RECENT 대비 이득0, 문서 CI[0,0], quality gate 미통과다.

Counter/문자열 독립 감사에서 부모·source registry·모든 FIT rank·single/pair 비용·상위24선택·ROOT·refit·CAL·전체 DEV·CI·gate·UNDIR swap·비용을 재계산했다. 4문맥×9모델=36전체 합법 공동분포의 양수성·정규화·바깥질량 보존도 통과했다. 사전 합성 검사의 shared-source 양성/NULL/부모중복/nested logratio/고정 부모 Compose도 PASS다.

## 추가 전수 coverage: 잠정 계산, 독립 검산 미완료

원래 모델·평가를 바꾸지 않고 TRUE1,190 source 후보의 적격 joint47,120개에 대해 원래 innerFIT 계수를 그대로 innerSELECT에서 평가했다. main 계산상 기준 초과0개, 최고 B.LAST19/query1/6 이득24.004868bit < 비용55.111021bit였다. SELECT 계수 재최적화나 CAL/DEV 재채점은 하지 않았다.

**이 전수 결론은 전체 독립 감사 PASS가 아니다.** 별도 audit20초 상한에서 멈춰 완결된 COVERAGE_AUDIT.json이 없다. 따라서 shortlist만의 실패라는 설명을 부정할 계산 신호는 얻었으나 전수결론 확정은 보류한다. 본실험의 독립 PASS와 NO_GAIN 판정은 그대로 유효하다. 최적 계수·모든 출력 Fork·모든 입력 family·모든 관계 알고리즘의 불가능성으로 확대하지 않는다.

## 실행 기록과 총비용

main29.988126초+독립audit36.345630초=66.333756초에 본실험을 완료했다. 추가 coverage 첫 시도2.100539초는 MEMORY_LIMIT이었다. NumPy import가 thread1 설정보다 먼저였던 순서 오류만 정정하고 원본 코드/lock/WATCH_03을 보존했다. 정정 뒤 main8.563613초에서 메모리 한도 안으로 복귀했다. 추가 독립audit20.028293초는 TIME_LIMIT으로 종료했다. 실패까지 누적 **97.026201초/원래120초**다. coverage audit의 개별20초 한도는 소진됐으므로 같은 묶음에서 재실행하지 않았다.

성공한 본실험 audit 최대 pagefile343,650,304byte, 정정한 coverage172,400,640byte, 미완료coverage audit210,382,848byte다. 첫 실패의542,769,152byte는512MiB 한도 초과로 보존한다. 실행 오류와 자연 성능 실패를 구분한다.

총비용 기록에는 inner/grow 부모배열5,627,056/6,915,168byte, prefix index1,647,960/1,990,552byte, codec2,280,263byte, relation배열32,919,680byte, endpoint cache9,021,760byte, 내부cache4,510,880byte가 포함된다. TRUE source payload559,925byte와 Python 항목 비용 추정2,696,064byte를 구분했다. rank archive 파일 총7,856,384byte와 output subsets 파일도 별도로 보존했다. 이 크기는 실제 선택 패널티의 bit 비용과 같지 않으며 학습/추론 속도 우위·전력 이득·Transformer 비교를 측정하지 않았다.

외부 모델·GPU·봉인 알고리즘·B25 CAL/TEST form·B10 HOLDOUT은 미사용했다. 원본 CONTRACT/LOCK/INNER_SELECTION/MODEL/RESULT/AUDIT/rank/WATCH를 보존했다. RESULT hash `32100c533170c59200196248a99ee0b2e9816c86450465dd7634a81797122b4c`; coverage 전후 모델/결과 hash는 불변이다.

## 판정과 다음 방향

**맞음:** 동일 source의 분산된 출력 증거를 공동으로 선택·합법 실행하는 구현은 합성 양성과 독립 검산을 통과했다. 자연 원문의 이번 고정 후보·선택에서는 추가 이득0이다.

**틀림:** 공동 선택 부품을 만들었으니 자연 관계 학습이 개선됐다는 해석. 이번 무이득을 GLIM의 계산공학적 불가능성으로 확대하는 해석.

**미확인:** 작은 source bit 조건이 서로 다른 자연 단어의 유용한 관계를 얼마나 보존하는지, 비용 감소 또는 품질 개선으로 이어지는지. 전수 coverage의 전체 독립 검산도 미완료다.

다음은 새 자연 실험을 바로 추가하기보다 원래 결과를 고정한 읽기 검산의 미완료 범위를 명확히 한다. 이를 완료한 뒤 **FIT에서 발견한 관계가 독립 문서에서 유지되는가**를 후보 표현/학습 계수/선택 순위 문제로 구분한다. 출력3Fork 이상, 새 bit 위치, min지원량·비용 완화만으로 같은 실패를 반복하지 않는다. 관계를 공유할 단어·문맥 집단을 실제 증거로 발견하는 문제가 다음 연구 질문이며 아직 새 학습기나 성공 원리로 확정하지 않는다.

| 순차 단계 | 달성률 | 상태 |
|---|---:|---|
| ① 비트 입출력 | 100% (4/4) | 완료 |
| ② 관계 학습·선택 | 83% (5/6) | 현재 |
| ③ 통합 관계 알고리즘 | 0% | 대기 |
| ④ GLIM 구조·연산 이점 | 0% | 대기 |
| ⑤ 일반 예측·확장성 | 0% | 대기 |
| ⑥ Transformer 초과 | 0% | 대기 |

분야별 구성: bit State/공동 Fork Read/Credit 부품 검산 완료. 자연 관계 전이 관문 미통과, coverage 독립 감사 미완료. 목표완성도0%이며 달성률은 기존 체크리스트다.
