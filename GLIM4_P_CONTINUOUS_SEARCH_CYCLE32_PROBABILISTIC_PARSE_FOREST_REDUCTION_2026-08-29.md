# GLIM4-P 연속 이론탐색 32차 — 확률 parse-forest 예측기 환원

작성일: 2026-08-29  
상태: `CYCLE_32_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_32
```

## 성공원인에서 세운 후보

GAST처럼 한 push/pop program을 고르지 않고 가능한 discrete parse stack 전체를 semiring으로
주변화한다. terminal은 token ID가 아니라 raw GLIM choice leaf이며, 문장별 forest만 유지한다.

```text
State:       finite grammar weights + current GLIM literal parse forest
Write:       새 GLIM terminal leaf를 모든 합법 shift/reduce derivation에 추가
Compose:     span hyperedge의 semiring inside 합성
Read:        Earley prefix가 허용하는 다음 legal GLIM branch 질량
Credit:      inside/outside likelihood와 MDL
LegalOutput: GLIM-C branch intersection
```

## 양성 근거

고전 structured language model은 hidden hierarchical structure와 headword를 써서 trigram보다
perplexity와 오류율을 낮췄다. 따라서 parse state가 단순 n-gram 밖 정보를 가질 수 있다는
성공원인은 사실이다. https://arxiv.org/abs/cs/0001023

## 소유권 반례

1. parse tree, headword 관계, rule likelihood는 문자 code를 일대일 치환해도 보존된다.
2. GLIM leaf provenance를 남겨도 장거리 gain은 generic probabilistic grammar가 만든다.
3. production이 GLIM 초중종을 semantic category로 직접 쓰면 GAST의 폐기된 표면-control 가설이다.
4. category를 raw distribution에서 유도하면 양방향 quotient/latent grammar이고, headword identity를
   보존하면 lexical table이다.
5. context-free stack은 coreference·담화·crossing relation의 임의 binding을 읽지 못한다.

즉 `State/Write/Compose/Read/Credit/LegalOutput`은 완성되지만 비동형 **GLIM 소유 상태**는 없다.

## 판정

`BLOCKED_GENERIC_BODY__PARSE_GAIN_IS_CODE_INVARIANT`

PCFG 수·beam·nonterminal·GLIM terminalization을 바꾸는 실험은 열지 않는다. 이 계열은
`일반 predictive brain + GLIM-C` 설계에는 쓸 수 있으나 현재 GLIM 고유 P 목표는 못 채운다.
