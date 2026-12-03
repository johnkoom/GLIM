# GLIM4-P 연속탐색 Cycle 173 — PENCIL 상징 감소와 raw 이중레일 폐쇄

작성일: 2026-08-30  
상태: `NO_NEW_HYPOTHESIS`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL

문자에서 직접 나온 GLIM bit와 합법 실행 계보를 상태 안에 인과적으로 남기면서,
동적 의미·문맥 관계를 쓰고 합성하고 선택 읽는 일반 예측기관을 찾는다.

이번 질문은 두 가지였다.

1. raw GLIM literal rail과 learned relation rail을 분리하면 기존 실패와 다른가.
2. PENCIL의 생성-삭제 원리를 이용해 큰 장부를 작은 상징 상태로 줄일 수 있는가.

## 외부 양성의 정확한 성공 원인

PENCIL은 긴 CoT를 계속 누적하지 않고 생성과 reduction을 번갈아 수행한다. 공식 구현의
reduction은 다음 토큰 규칙이다.

```text
[CALL] B [SEP] C [RETURN]  ->  C
```

공식 Einstein 파이프라인은 puzzle의 clue/solution만 만든 뒤 별도 solver가 풀이 단계와
special token을 생성한다. 모델은 이 표식이 포함된 trace를 autoregressive next-token loss로
학습한다. base model은 25M Transformer다.

따라서 확인된 성공원인은 다음이다.

- 안전하게 지울 구간과 남길 반환값이 teacher-generated trace에 명시된다.
- supplied call/return algebra가 중간 계산의 수명을 결정한다.
- Transformer가 표식과 반환 내용을 예측한다.
- 이미 계산된 부분을 실제로 삭제해 context와 계산량을 줄인다.

이는 짧은 기억으로 긴 **공급된 계산 절차**를 실행하는 양성이지, raw 자연언어 next-loss가
스스로 의미 관계와 안전한 삭제 법칙을 발명했다는 증거가 아니다.

## 글림 이식 후보의 6개 기구

가장 강한 형태를 `GLIM4-P/PSR`(predictively safe reduction)로 적으면 다음과 같다.

```text
State:       raw GLIM literal/proof tape를 reduction normal form으로 유지
Write:       새 legal literal을 append한 뒤 안전한 rewrite를 적용
Compose:     N(N(A) ++ N(B)) = N(A ++ B)를 만족하는 합동적 normalize
Read:        현재 raw query가 보존된 literal 또는 증명 결과를 선택 읽기
Credit:      next-bit NLL + tape length; 삭제 전후 미래손실 차이로 rewrite credit
LegalOutput: GLIM-C가 legal branch만 exact normalize
```

형식은 완성되지만 핵심 `안전한 rewrite의 탄생`이 비어 있다.

## 환원 감사

### teacher/solver가 rewrite를 제공하는 경우

PENCIL과 동일하다. 의미 관계·scope·return value가 외부 풀이기에 의해 공급되므로
GLIM-P가 raw bit에서 관계를 낳은 것이 아니다. 일반 next-token predictor가 아니라
`GLIM-C + supervised execution trace imitator`다.

### Transformer/vector selector가 rewrite를 고르는 경우

삭제와 반환을 결정하는 실제 예측기관은 vector Transformer다. raw GLIM bit는 입력 표기 또는
보조 rail로 남을 뿐, 목표의 고유 State/Write/Read를 소유하지 않는다.

### fixed local rewrite인 경우

lossless literal macro와 adaptor/grammar reduction으로 환원된다. Cycle9의 canonical GLIM macro는
TRUE `4.484532`, TOKEN `4.096946`, SHUFFLE `4.477842` BPC로 실패했다. 공급된 call/return 문법은
일반 의미 관계의 동적 탄생을 설명하지 않는다.

### raw next-loss만으로 rewrite를 학습하는 경우

두 history를 같은 reduced state로 합치려면 모든 이후 suffix에서 같은 예측분포를 유지하는
right congruence가 필요하다. 이는 Cycle16의 predictive quotient/causal-state 계열이다.
임의 relation fact가 미래 query에서 다시 요구될 수 있으면 안전 삭제를 미리 증명할 수 없고,
독립 fact의 exact 복원에는 그 조건부 정보량이 그대로 필요하다.

삭제 후 miss를 exception map으로 복구하면 Cycle88의
`local structural router + target exception ledger`로 돌아간다. 즉 압축된 key 비용과 별개로
value 정보하한이 남는다.

## raw 이중레일 대조

`raw literal rail + learned relation/pointer rail`도 새 primitive가 아니다.

- 직접 `phi -> K` 주입 50M은 baseline `3.13008665`, candidate `3.13797541` BPC로 `-0.00788876` 실패.
- GLIM3-687 body low-rank operator는 TRUE가 SHUFFLE/TOKEN보다 각각 `-0.01655/-0.02026` 열세.
- GLIM3-700 KPS와 GLIM3-701 TAPES는 generic recurrence가 양성을 소유했고 canonical GLIM operator는
  TOKEN을 이기지 못했다.
- HBR-KT의 deployed Read는 word-ID class lookup으로 환원되어 offline GLIM partition이 사라졌다.

raw bit를 옆 rail에 보존하는 것만으로는 그 bit가 관계 Write·query Read·credit을 인과적으로
소유하지 않는다.

## 판정

```text
맞음:
  안전한 상징 reduction은 큰 중간 기억을 줄이는 실제 공학 원리다.
  raw literal과 계산 결과를 구분하는 이중레일은 표현 보존에 유용하다.

틀림:
  PENCIL이 자연 next-loss만으로 삭제 의미를 발명했다.
  raw GLIM rail을 붙이면 relation selector도 자동으로 GLIM 고유 기구가 된다.

미확인:
  teacher, vector selector, full ledger 없이 현재 raw GLIM state만으로 검증 가능한
  자연언어용 erasure certificate가 존재한다.
```

최종 판정은

`NO_NEW_HYPOTHESIS__PENCIL_REDUCTION_USES_TEACHER_GENERATED_CALL_RETURN_TRACES_AND_A_TRANSFORMER_SELECTOR__RAW_SAFE_ERASURE_BIRTH_MISSING`

이다. code/CPU/GPU는 열지 않는다.

## 다음 비동형 조건

다음 입력은 단순 cache pruning이나 learned forgetting이 아니라, 현재 raw GLIM tape 안의 증거만으로
특정 span을 지워도 legal next distribution과 inverse Read가 보존됨을 검사하는
`online erasure certificate`여야 한다. certificate·검사기·예외·query side information을 모두 센
total MDL, bounded Compose, 자연질량 `>=5%`, 그리고 matched TRUE가 SHUFFLE/TOKEN보다
`>=0.03 BPC`인 사전등록식이 함께 있어야 한다.

## 1차 자료

- PMLR 2025 paper page: https://proceedings.mlr.press/v267/yang25ac.html
- Official implementation: https://github.com/chr26195/PENCIL
- Official reduction code: https://github.com/chr26195/PENCIL/blob/main/pencil_utils.py

