# B41: 공동 Fork 관계 증거와 source 규칙 공유

2026-10-01. **PASS_COMPONENT, 독립 감사 PASS.** 같은 source 조건의 약한 출력 관계 두 개를 공동 규칙으로 선택할 수 있는 필요조건을 확인했다. 자연어 성능·GLIM 고유성·새 발명 판정은 아니다. goal 활성 유지.

## LM 이점과 검사 대상

`ordered GLIM의 부분조건 → 여러 합법 출력 분기의 공동 학습 → 같은 조건의 저장·호출 공유 → 전체 codeword 예측 증거로 선택`을 검사했다. B36/B40의 select/refit/log_ratio는 한 query만 채택하지만 B34 Read는 여러 Fork를 실행할 수 있다. 실행기의 기능이 선택기의 학습 단위에 연결되는지를 검사한 것이다. B40 자연 실패의 원인으로 확정하지 않는다.

source는 canonical State로 packed한 가나다/가라다의 내부 frame bit44다. shift/mask로0/1이 갈라졌다. 조건과 출력 질의를 인공 제공했으며 문맥 발견을 수행하지 않았다. 실제 codec root의 양child Fork **1/10584**에 각각55:45 대칭 약한 관계를 만들었다. FIT20,000관측,SELECT8,000관측,각 Fork의 FIT group5,000·SELECT group2,000이었다. sample 크기는 합성 반례를 구성하는 사전 정의이며 자연 결과로 맞춘 값이 아니다.

parent는 모든11,172음절에 양수 확률을 주고 한글 총질량0.98/바깥bucket0.02를 유지했다. 바깥bucket은 비한글 전체의 합친 한 범주이며 모든 Unicode를 별도로 예측하는 완성 LM이 아니다.

## 공동 선택 결과

고정 parent의 G/H에서 theta=clip(G/(H+1),±1)를 배우고 NONE/single둘/joint를 SELECT 증거로 비교했다. 등록 비용 M1190,Nfit20000,Q최소6은 B36 식과 맞춰 보수적으로 고정했다.

| 규칙 | 정확 SELECT 이득 | 선택 비용 | 판정 |
|---|---:|---:|---|
| 왼child Fork만 | 28.901691bit | 32.259346bit | 미선택 |
| 오른child Fork만 | 28.901691bit | 32.259346bit | 미선택 |
| 같은 source 조건+양Fork | 57.803383bit | 47.020989bit | 선택,순증거10.782393bit |

single의 이득은 B36 원래 single 비용31.259346bit에도 미달했다. 새 single 비용은 원래 식+single/multi flag1bit다. 공동 비용은 source 주소를 한 번 기록하되 Fork subset·크기·4계수와 종료 비용을 모두 낸다. 기존 threshold를 결과 뒤에 낮추지 않았다. 같은 source를 두 모델로 따로 기록하면 반복되는 주소 비용을 공동 규칙에서 공유한 것이다.

비용은 이상적인 log 길이의 선택 패널티다. 실제 파일·조회·학습·codec·cache·임시공간 비용을 줄였다는 뜻이 아니다. 독립된 두 출력 관계가 항상 같은 source를 공유하거나 비용을 넘는다는 보장도 아니다.

## 출력 분포·NULL·부모 중복 검산

joint 규칙의 전체11,172음절 확률은 양수·정규화였고 바깥bucket0.02를 그대로 보존했다. 각 target 경로에 있는 Fork별 원래 조건부 b의 logratio를 합한 값이 실제 Codec Read의 logratio와 최대차이5.552e-16으로 일치했다. root+양child의 nested 보정에서도5.482e-16으로 일치했다. 따라서 조상 보정이 자식의 전체 질량을 바꾸는 경우도 단순한 분포 곱셈 오류로 처리하지 않았다.

관계가 없는50:50 NULL은 NONE,부모가 이미55:45를 설명하는 조건도 NONE이었다. theta0은 부모를 복원했고 source bit를 바꾸면 이득이−172.843306bit로 반전됐다. 이는 인공 law에서 주어진 source 조건을 실제로 읽었다는 범위다. fixed-parent의 정수 N/G/H는 두 chunk의 합과 같았고 +1 prior는 합친 뒤 한 번 적용했다. 적응적인 온라인 parent/책임도의 임의 chunk 합성으로 확대하지 않는다.

독립 감사는 main/학습 core를 import하지 않고 codec 배열과 문자열 bit를 읽어 source State·정수 빈도·계수·비용·선택을 재구성했다. dense prefix 곱셈으로 joint/nested 전체 확률을 계산한 결과 최대차이1.084e-19였다.

**맞음:** 한 source 조건의 증거가 출력 가지 여러 곳에 나뉜 경우, single 선택이 탈락시킨 관계를 정당한 공동 비용으로 선택할 수 있다. 기존 Read는 실행 가능했지만 기존 학습기는 이 공동 선택을 하지 않았다.

**틀림:** 이번 수치가 자연어 BPC 개선, GLIM만의 원리,실제 저장·연산 우위,Transformer 초과라는 해석.

**미확인:** 자연 원문에서 이런 공유 규칙이 존재하고 독립 문서에서 도움이 되는지. [B42 자연 공동Fork 설계](GLIM_공동Fork_관계선택_B42_후보설계_2026-10-01.md)로 해당 연결을 검사한다.

## 실행·순차 단계

main1.336654초+audit0.420060초,child 누적1.756714초로30초·256MiB 이내 완료했다. 최대working40,124,416byte,pagefile62,640,128byte다. 자연 FIT/CAL/DEV/HOLDOUT은 읽지 않았으며 외부 모델/GPU/봉인 알고리즘 재실행은 없다. 원본은 `_glim_joint_forks_b41_20261001`의 CONTRACT/LOCK/run/audit/RESULT/PROBABILITIES/AUDIT/WATCH에 보존했다. RESULT hash `72a3abb8c3c2bf8ee90b33d85df2da13ac51579f19b14eb8a1068b345b633365`.

| 순차 단계 | 달성률 | 상태 |
|---|---:|---|
| ① 비트 입출력 | 100% (4/4) | 완료 |
| ② 관계 학습·선택 | 83% (5/6) | 현재 |
| ③ 통합 관계 알고리즘 | 0% | 대기 |
| ④ GLIM 구조·연산 이점 | 0% | 대기 |
| ⑤ 일반 예측·확장성 | 0% | 대기 |
| ⑥ Transformer 초과 | 0% | 대기 |

분야별 구성: 여러 Fork를 공유source 조건으로 학습·선택·합법 실행하는 합성 부품은 통과. 자연 관계 전이 관문은 남았고 목표완성도0%다.
