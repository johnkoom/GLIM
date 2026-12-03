# B40: 문서 밖 부모 Credit의 자연 비교

2026-10-01 추가 갱신. **NO_GAIN_IN_SCOPE, 전체 독립 감사 PASS.** 최초 감사의60초 TIME_LIMIT 기록은 보존했고, 후속 읽기 검산 계약에서 원래 학습 결과를 변경하지 않고 전체 검산을 완료했다. goal 활성 유지.

## 후속 검산의 완료

별도 `verification_20261001/CONTRACT.md`와 VERIFICATION_LOCK에 코드·기존 결과·입력을 잠근 후 빠른 독립 감사를 실행했다. 56.041882초/60초,peak working438,722,560byte/pagefile461,389,824byte로512MiB 이내였다. 두protocol16모델의 모든 적격 moment/선택/refit/CAL/DEV/CI/quality gate,문서 제외,teacher 비용,72개 전체 공동분포와 UNDIR 교환을 통과했다. source N/T를 공유한 집계6,128회/cache hit8,314회이며 teacher b/b²는 따로 계산했다.

원래 child114.612123초와 후속56.041882초를 합친 비용은 **170.654005초**다. 모든 작업이 최초120초 안에서 끝났다고 보고하지 않는다. 기존 PARTIAL/WATCH/LOCK/MODEL/RESULT는 그대로이며 새 AUDIT/FAST_AUDIT/VERIFICATION_LOCK/별도WATCH가 완료 근거다. AUDIT의 RESULT hash가 원래 `9e8432b69b06d151c2d1e0e580af987e8d549120b570159d7d3dc8e490d58c73`와 일치한다.

## LM 이점과 실험 범위

`ordered GLIM 부분주소 → 여러 단어에 공유하는 조건 → 자기 문서를 기억하지 않은 부모의 관계 오차 → 다른 문서 예측에서 선택 호출`을 검사했다. B39가 보여준 자기 관측의 수치적 영향을 자연 예측 이득으로 연결할 수 있는지가 질문이었다.

source State/끝점/INNER2,8모델,16합법 Fork,지원min512,최대4계수,고정곡률 보정·shortlist24,비용·CAL·원문·문서·새 어절 층 문턱은 B38 그대로 유지했다. 교차 부모는 외부 teacher가 아니라 원래 FIT의 빈도 부모다.

작성자별 고정 id순으로 문서를 두 fold에 배정했다. IN은 자기 fold 부모, OUT은 반대 fold 부모에서 학습 오차를 읽었다. 두 protocol은 같은 두 부모와 같은 전체 관측을 쓴다. 그러나 두 fold의 기호 수는 정확히 같지 않아 개별 관측에 같은 크기/분포의 teacher가 배정되는 완벽한 대조라고 부르지 않는다.

| 학습 집단 | fold0 | fold1 |
|---|---:|---:|
| innerFIT 문서 | 26 | 25 |
| innerFIT 원문 기호 | 39,638 | 45,184 |
| innerFIT 활성 | 31,389 | 36,001 |
| GROW 문서 | 33 | 32 |
| GROW 원문 기호 | 50,223 | 56,498 |
| GROW 활성 | 40,046 | 45,129 |

innerSELECT 예측 부모는 원래 전체 innerFIT RECENT, CAL/DEV는 원래 전체 GROW RECENT였다. Credit teacher만 바꿨다. 선택은 INNER_SELECTION에 먼저 기록한 후 CAL/DEV 확률을 계산했다. teacher와 추론 부모의 차이는 이 실험의 한계이며, 교차 학습을 쓰면 자동으로 좋아진다고 가정하지 않았다.

## 본 실행 결과와 부분 독립 확인

각 protocol에서 적격57,021쌍을 moment로 검사하고8모델×24쌍=192쌍을 innerSELECT에서 정밀 평가했다. 두 protocol 합계114,042적격쌍·384정밀쌍이다. 모두 ROOT/관계 조건 미선택으로 본 실행 DEV BPC는 **6.046183790**, 기존 RECENT·B38과 같았다. 이 수는 노출 탐색 DEV 결과이고 최종 HOLDOUT 증거가 아니다.

| TRUE 최고 후보 | 별도 문서 이득 | 비용 | 선택 |
|---|---:|---:|---|
| IN B.LAST bit19 | 15.990624bit | 34.426918bit | 미달 |
| OUT B.LAST bit19 | 20.017427bit | 34.426918bit | 미달 |

OUT의 해당 후보 이득은 IN보다 약4.026804bit 커졌지만 비용을 넘지 못했다. 과거 A 조건도 IN3쌍/OUT5쌍이 정밀 shortlist에 포함됐고 최고 이득1.005029/1.813300bit였다. ROOT도 IN4.206376/OUT7.135921bit<비용22.625209bit로 미선택이었다. 조건 미선택이므로 CAL에서 유효 관계가 사라진 결과는 아니다.

**맞음:** 자기 문서를 제외한 Credit은 이 후보의 계수를 바꿨고 일부 innerSELECT 증거를 키웠다. 이번 TRUE 선택은 기준을 넘지 못했다.

**틀림:** B39의 감쇠를 제거하면 이번 자연 성능이 개선됐다는 해석, 혹은 최초의 중단된 감사만으로 전체 통과를 주장하는 표현.

**미확인:** 모든 내부 조건·다른 학습기·출력 가지에서 교차 Credit이 무용하다는 결론. 이번에도 shortlist 탐색이며, 전체 적격쌍의 SELECT 전수 검사는 아니다. 이번 구현·선택·점수의 전체 감사는 후속 검산에서 완료했다.

## 첫 감사의 완료·미완료 범위와 당시 후속 준비

독립 코드는 raw Unicode Counter로 두fold 부모/원래 full 부모를 재구성하고 모든 teacher archive·문서 제외·정규화·색인을 확인했다. IN/OUT에서 CURRENT_SINGLE,CURRENT_JOINT,TRUE_SINGLE,TRUE_JOINT,SHUFFLE_JOINT,TOKEN_JOINT,JAMO_JOINT의14모델은 모든 적격 moment/rank·shortlist·refit·CAL·raw 점수 검사를 완료했다. stdout에 각 완료 경계를 보존했다.

첫 감사는60초 한도에서 종료됐다. 당시 **UNDIR의 전체 검산, 최종 모든 metric/CI/quality gate,72공동분포 검사,마지막 비용 종합검산**은 완료되지 않았다. 당시 AUDIT.json/PASS는 없었으며 AUDIT_PARTIAL.json과 WATCH 종료 상태를 보존했다. 위 후속 검산에서 이 항목들을 모두 완료했다.

원래 감사나 자연 학습을 다시 시작하지 않았다. IN/OUT에서 동일한 source의 N/관측합T를 중복 집계하는 비용을 줄이는 `fast_moments.py/audit_fast.py`를 준비했다. 자연 입력 없는6query fixture에서 직접 합계 참조와 최대오차6.999e-13,cache source변경·관측 불일치 거부를 통과했다. **이 작은 smoke는 B40 전체 감사의 대용이 아니다.** 이 준비 이후 별도 계약·hash 잠금과 위 후속 읽기 검산을 완료했다.

## 비용·실행 상태

inner 두teacher 부모 배열 합계6,063,664byte, GROW 두teacher 합계7,453,024byte, teacher prefix색인도 추가됐다. 원래 full 부모/색인,codec2,280,263byte,관계 검사 배열53,112,160byte,끝점cache9,021,760byte,내부cache4,510,880byte,State/codebook/객체/임시공간이 더 필요했다. 속도·저장량 우위는 비교하지 않았다.

준비1.783566초,main52.098630초,audit60.029297초(60초 상한에서 watchdog중지),자연 입력 없는 optimizer smoke0.341279초+수정 검증0.359352초, child 누적 **114.612123초**였다. 원래 총120초는 넘지 않았지만 **audit의 개별60초 한도에 도달해 중단됐다.** main peak working261,079,040byte,pagefile283,152,384byte; 감사 peak working327,176,192byte,pagefile349,696,000byte였다. 첫 smoke는 thread 환경을 명시하지 않아 원본 attempt1.py/로그를 보존했고, 환경을 thread1로 고친 동일 fixture는 PASS·working31,637,504byte/pagefile53,145,600byte였다. 첫 smoke의pagefile424,161,280byte도512MiB 이내였으나 thread1 설정을 확인한 실행으로 세지 않는다. 시간 초과를 자연 알고리즘 실패 또는 봉인으로 바꾸지 않는다.

원본은 `_glim_crossfit_credit_b40_20261001`의 CONTRACT/FOLDS/PREPARE/LOCK/core/run/audit/INNER_SELECTION/MODEL/RESULT/teacher archives/WATCH/AUDIT_PARTIAL/검산 개선 코드/OPTIMIZER_SMOKE/VERIFICATION_PLAN에 있다. B40 RESULT hash `9e8432b69b06d151c2d1e0e580af987e8d549120b570159d7d3dc8e490d58c73`, MODEL hash `aecf265140124fde575b2a1daa508c7e3ef44848a35634b1b731dbe4eb3078d1`.

| 순차 단계 | 달성률 | 상태 |
|---|---:|---|
| ① 비트 입출력 | 100% (4/4) | 완료 |
| ② 관계 학습·선택 | 83% (5/6) | 현재 |
| ③ 통합 관계 알고리즘 | 0% | 대기 |
| ④ GLIM 구조·연산 이점 | 0% | 대기 |
| ⑤ 일반 예측·확장성 | 0% | 대기 |
| ⑥ Transformer 초과 | 0% | 대기 |

분야별 구성: 교차 부모의 학습·Read는 실제 실행,자연 이득은 미달,후속 전체 검산은 완료. 목표완성도0% 유지. 다음은 한 source 조건의 예측 증거가 여러 출력 Fork에 나뉘었을 때 단일Fork 선택과 공동 규칙 선택이 달라지는지 확인하는 것이다.
