# GLIM4-P 연속 이론탐색 35차 — register·operator·parse 합성 환원

작성일: 2026-08-29  
상태: `CYCLE_35_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_35
```

## 1. Register/nominal automaton

유한 제어와 K개 원문 register는 벡터나 전체 history ledger 없이 K개의 활성 이름을 정확히
bind할 수 있다. 그러나 raw corpus에서 가능한 관측은 현재 값과 register의 equality/freshness다.
token identity를 일대일 재부호화해도 equality pattern은 보존되므로 matched TOKEN과 동형이다.
GLIM component를 register 값으로 삼으면 morphology/phase guard가 되지만 이는 이미 nominal
Horn, parameterized string, morphology connection, GAST 계열이다.

판정: `BLOCKED_REPEAT__BOUNDED_EQUALITY_CACHE_OR_NOMINAL_BINDING`.

## 2. GLIM 경로 변환 연산자

과거 값을 복사하지 않고 두 GLIM 경로 사이의 XOR/edit/group operator를 기억해 현재 값에
적용하는 구상은 형식상 Write/Compose/Read가 선명하다. 하지만 fixed `GLIM58(b) XOR
GLIM58(y)` successor operator를 운반한 bit analogical transport는 exact bigram 대비 이득이
`0`이었다. predicate XOR, Cayley, primitive-program recurrence도 이미 controls에 대한 큰
GLIM 소유권을 실패했다.

판정: `BLOCKED_REPEAT__ANALOGICAL_OPERATOR_TRANSPORT_ALREADY_FAILED`.

## 3. Morphology-anchored parse frontier

확률 parse forest/weighted pushdown은 가능한 stack 전체를 주변화해 단일 잘못된 PUSH/POP을
피할 수 있다. 그러나 grammar gain 자체는 code permutation에 불변이다. canonical GLIM
morphology를 control flow로 쓰는 예외도 GAST 자연판에서 적용질량 `0.0270%`, gain
`-0.000016 BPC`로 직접 반증됐다. GLIM phase/jong을 자연 의미 괄호로 다시 가정하지 않는다.

판정: `BLOCKED_GENERIC_BODY_AND_REPEAT__MORPHOLOGY_GUARD_DID_NOT_BECOME_NATURAL_PARSE`.

## 결론

세 구상 모두 six-mechanism 표는 채울 수 있지만 새 정보보관 대수가 아니다. 새 후보로 이름을
붙이거나 knob를 바꿔 코드·GPU를 열지 않는다. 이론 탐색은 계속한다.

## 문헌

- Register automata synthesis: https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.CSL.2026.8
- Streaming string register transducers: https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.FSTTCS.2020.55
- Grammar induction from words: https://aclanthology.org/C16-1003/
- Unsupervised PCFG with morphology/context: https://aclanthology.org/P19-1234/

## 로컬 근거

- `GLIM4_P_PAPER_DERIVED_BIT_NATIVE_CANDIDATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE33_PARAMETERIZED_STRING_BINDING_REDUCTION_2026-08-29.md`
- `GLIM4_01_BIT_ANALOGICAL_TRANSPORT_100K.json`
- `GLIM4_02_XOR_AND_MODEL_STATE_REDUCTION_AUDIT_2026-08-27.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE32_PROBABILISTIC_PARSE_FOREST_REDUCTION_2026-08-29.md`
- `GLIM4_02_GAST_NATURAL_SCOPE_POST_AUDIT_2026-08-27.md`
