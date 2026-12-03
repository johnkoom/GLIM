# GLIM4-P 생존 스택 통합·동결 감사

작성일: 2026-08-30  
상태: `NO_NEW_HYPOTHESIS__FRONTIER_FROZEN`  
새 Cycle 번호: 없음  
코드·학습·CPU/GPU: 실행 안 함

## 판정

Cycle309·313·317·321은 서로 다른 유효 부품을 찾았지만, 단순 조립으로 GLIM-P가 되지는 않는다.
현재 남은 것은 **supplied-schema 비벡터 의미기억 실행기**이며, raw GLIM bitstream에서 의미 동작을
자생시키는 학습법은 없다. 따라서 Cycle322 Tsetlin-controller 수리판을 열지 않는다.

## 사용자 지시 잠금

```text
목표:
  문자-비트 직접 치환과 합법 실행·조립을 인과적으로 보존하면서,
  동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 일반 예측기관.

반드시 지킬 것:
  State/Write/Compose/Read/Credit/LegalOutput,
  TRUE/SHUFFLE/TOKEN, 자연 적용질량, GLIM 고유성, 실제 공학비용을 분리 검증.

하면 안 되는 것:
  닫힌 실패 수리, supplied schema를 자생 의미로 확대, 벡터·SNN·장부·program search 재명명,
  작은 응용 과제 우회, 새 이름·번호만 추가, 대박 가설 없는 코드·GPU 실행.

이번에 허가된 범위:
  기존 생존 부품 통합, 반례 감사, 다음 비동형 재개조건 확정.
```

## 생존 스택

```text
raw GLIM bitstream
  -> [미해결: semantic action birth + delayed predictive credit]
  -> DRT/DPL: referent·condition·scope·accessible query
  -> Event Calculus: active fluents + sparse temporal changes
  -> TMS: source·justification·retraction dependency
  -> GLIM-C: exact legal branch probability and execution
```

Tsetlin clause learner는 첫 화살표를 메우지 않는다. 고정 binary literal과 즉시 target 아래의
전역 clause parameter를 학습할 뿐, discourse occurrence별 address/value와 query route를 쓰지 않는다.

## 여섯 메커니즘 통합 감사

| 메커니즘 | 생존 부품이 주는 것 | 완성 여부 |
|---|---|---|
| State | DRS + active fluent map + TMS dependency graph | schema가 주어진 뒤에만 성립 |
| Write | supplied DRT constructor와 event effect가 address/value 기록 | raw birth 없음 |
| Compose | supplied update relation·delta·dependency 실행 | raw segment의 scope/coreference 의존성 미해결 |
| Read | supplied pronoun/query의 accessible point read | raw query grounding·선택 없음 |
| Credit | TM의 즉시 clause feedback, TMS의 dependency reachability | 먼 미래오차의 action-birth credit 없음 |
| LegalOutput | GLIM-C prefix-free legal normalization | 충족 |

완전히 충족된 칸은 `LegalOutput` 하나뿐이다. 나머지는 의미 schema를 입력받은 뒤의 조건부 양성이다.

## 단순 결합이 실패하는 이유

1. DRT의 `NEW/BIND/ASSERT/RETRACT/QUERY`는 학습 출력이 아니라 supplied semantic action이다.
2. Event Calculus와 TMS는 이미 이름 붙은 fluent·event·proposition·source의 실행과 정정만 담당한다.
3. Tsetlin clause는 corpus-global law이며 여러 discourse binding을 독립 보존하는 working memory가 아니다.
4. Tsetlin에 delayed eligibility를 붙이면 GRBE credit-only 수리, rollout/search를 붙이면 RAPI·REINFORCE,
   action label을 주면 supplied-schema route로 환원된다.
5. full GLIM 문자열은 TOKEN과 정보동형이다. GLIM 고유성은 proper-part·legal execution·OOV 조립이
   source와 query 양쪽에서 실제 원인이 될 때만 생긴다.

따라서 Cycle322의 현 문구는 `BLOCKED_NO_MECHANISM`이며 실행 후보가 아니다.

## 유효 진전과 한계

### 실제 진전

- 시간 전체 장부 대신 active fact + sparse change로 current state를 유지할 수 있다.
- full replay 대신 dependency-local correction이 가능하다.
- supplied dynamic semantics 아래 address/value 분리, scope와 accessible Read가 형식적으로 가능하다.
- 고정 Boolean vocabulary 아래 dense embedding 없는 local clause LawFit이 가능하다.

### 아직 없는 것

```text
raw GLIM evidence
  -> typed semantic action(op, address, value, source, query)
  -> context state transition
  -> later legal-choice loss의 국소적이고 식별 가능한 Credit
```

이 세 줄을 하나의 학습 불변량으로 연결하는 계산법이 없다.

## 다시 열 수 있는 단 하나의 비동형 조건

새 후보는 다음 불변량을 **코드 전에** 보여야 한다.

> 동일 raw GLIM evidence에서 여러 address-value 관계를 독립 보존하고, 미래 query의 GLIM
> proper-part/legal trace가 같은 address를 재생성하며, 그 query에서 발생한 legal-choice 오차가
> 해당 과거 Write action에만 도달하는 closed source-write-query-credit 경로가 존재한다.

필수 관문:

1. source와 query 두 witness가 모두 canonical GLIM proper-part 또는 legal execution에 인과 의존한다.
2. TOKEN/SHUFFLE이 동일 feature·parameter·evidence budget으로 그 경로를 모사하지 못하는 이유가 있다.
3. action vocabulary·parser·entity ID·relation label을 외부에서 공급하지 않는다.
4. occurrence 전부, 모든 program, 모든 binding alternative를 열거하지 않는다.
5. `S(A++B)=Compose(S(A),S(B))` 또는 incoming-state transformer 합성으로 순서·binding을 보존한다.
6. 서로 다른 두 address와 두 value를 교차시킨 반례에서 query가 정확한 하나만 읽는다.
7. Credit가 GRBE eligibility/BPTT, REINFORCE rollout, RAPI enumeration의 이름 변경이 아니다.
8. natural train-only evidence에서 적용질량 `>=5%`, 예상 TRUE-control 이득 `>=0.03 BPC` 하한이 있다.
9. parameter, sequence-local working ledger, external corpus index의 bytes를 따로 세고 총비용 경로가 있다.
10. LegalOutput은 GLIM-C에서 확률질량 1과 legal-only support를 유지한다.

하나라도 없으면 새 Cycle, 코드, 학습, CPU/GPU를 열지 않는다.

## 현재 허용 행동

- 새 번호 없는 문헌·수학·자연자료 감사에서 위 closed path의 실재 증거만 찾는다.
- 기존 DRT/Event Calculus/TMS/Tsetlin 부품은 재실험하지 않고 참고 구현 후보로만 보존한다.
- 비동형 조건을 통과한 단일 종이 후보가 생기면 여섯 식과 가장 싼 반례를 먼저 사전등록한다.

## 최종 상태

```text
판정: NO_NEW_HYPOTHESIS
생존: supplied-schema DRT -> Event Calculus -> TMS -> GLIM-C execution stack
보조: fixed-literal Tsetlin local clause LawFit
미해결: raw GLIM-owned semantic action birth + query regeneration + delayed local Credit
실행하지 않은 것: Cycle322, 코드, 학습, CPU/GPU
재개조건: closed source-write-query-credit path가 위 10개 관문을 종이에서 통과
```

## 핵심엔진 발명 후속 감사

`GLIM4_P_CORE_ENGINE_INVENTION_AUDIT_2026-08-30.md`에서 discrete-provenance derivative,
anticipatory classifier, paired Write/Read slot automata 세 후보를 성공원리에서 도출해 감사했다.
세 후보 모두 supplied-program Credit, supplied action/effect+ledger, 기존 paired-cell delayed-credit로
환원돼 `NO_NEW_HYPOTHESIS`를 유지한다.

후속 최근 문헌 감사에서도 register/symbolic automata는 neural black-box 또는
membership/equivalence-query teacher와 supplied predicate를 요구했다. 따라서 새 state container가
아니라 passive raw next-loss에서 semantic counterexample predicate를 만드는 교사 없는 식별 연산이
빠진 부품이라는 경계를 추가했고, 실행 상태는 그대로 동결한다.

이후 GLIM4-A 최종 산출물을 대조해 100M exact evidence ledger가 `78,156,364 B`, integrated
read p95 `6.533 us`로 성립했음을 반영했다. 따라서 저장·exact-key Read는 더 이상 blocker가 아니다.
남은 단일 blocker는 `Select(query, ledger)`의 teacher-free semantic row 선택과 그 delayed binding
Credit다. 동일 blocker가 세 goal turn 연속 확인돼 실행 후보 없이 동결한다.
