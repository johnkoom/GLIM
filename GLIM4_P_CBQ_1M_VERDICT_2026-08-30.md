# GLIM4-P/CBQ 1M CPU 자연증거 판정

작성일: 2026-08-30  
판정: `CBQ_CODA_FAR_BEHAVIOR_SEALED_FAIL_1M`

## 실행 무결성

- frozen cache `train[0:1,000,000]`, `val[0:200,000]`을 사용했다.
- GLIM58 인코더는 기존 구현과 표본 6글자에서 bit-exact 일치했다.
- 5-fold source-type holdout 위반 0, eval target 중복 0이었다.
- 외부 모델·의미 label·parser·형태소분석기·embedding·GPU는 0이다.
- 사전등록된 horizon 4, coda literal, local condition, KT(1/2), 1/2 mixture,
  SHUFFLE 16개를 변경하지 않았다.

## 결과

```text
train events                         12,085
eval events                           2,463
eval-char normalized event mass      1.2315%

TRUE - TOKEN                         -0.00103546 BPC
TRUE - best SHUFFLE                  -0.00008795 BPC

fold TRUE-TOKEN scoped BPC:
  -0.09695, -0.02677, -0.08225, -0.11909, -0.10902
```

질량은 요구 `5%`의 약 1/4이고, TRUE는 TOKEN과 best SHUFFLE 모두보다 나빴다. 5개 source-type
fold가 전부 음수라 특정 fold의 불운으로 설명되지 않는다. coda rail을 지우면 TOKEN loss로
bit-identical 복귀했고 coda-specific row는 실제 생성됐으므로 inactive-module 실패도 아니다.

## 해석

Jee et al.(2022)의 `r=-0.13` type-level form/context distance 상관은 자연 한국어에서 약한
systematicity가 있음을 지지하지만, 이 실험의 `GLIM coda -> 4어절 뒤 첫 글자` next-choice
법칙으로는 전환되지 않았다. LSA 의미거리 상관을 일반 예측 BPC로 승격하면 틀리다.

## 봉인 범위

다음 재튜닝은 하지 않는다.

- horizon 2/8 또는 여러 horizon 혼합
- 단일음절 경계 확대
- onset/vowel/rhyme 조합
- smoothing, mixture, frequency bin, fold 변경
- SHUFFLE seed 추가

봉인 범위는 `monosyllabic source coda literal -> fixed far character behavior quotient`다.
한국어 form-context systematicity 전체의 불가능 증명은 아니다.

## 다음 비동형 조건

새 후보는 거리상관이 아니라 raw corpus에서 GLIM proper-part가 반복 가능한 **행동 예외코드**를
줄인다는 직접 MDL 증거를 먼저 내야 한다. 적용질량과 next-choice gain이 문헌 자체에 없으면
동일 계열 CPU probe를 다시 열지 않는다.

원본 결과: `glim4_p_cbq_1m_results.json`

## SHA256

- cache: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- prereg: `cc0341d542fc408cfe6fdbf7facce9129c4800a6f2150a15dc0504ee5a4ce09b`
- code: `7cc3f2ab9cf575ea4193cbc010eed1a886004b58bd153bd13b291940342aaa7a`

