# GLIM4-01 CEPS 단일 자연실험 사전등록

작성일: 2026-08-26  
상태: `SEALED__ONE_NATURAL_EXPERIMENT_ONLY`

## 가설 하나

GLIM 최소문법의 forced bit를 건너뛰고 59개 choice-state 사건만 고정크기 recurrent
predictive-state에 흘리면, 11,185-way flat 문자 모델과 비슷한 문자당 연산으로 훨씬 작은
모델을 만들면서 GLIM4-01 order64의 10M 품질을 보존할 수 있다. canonical assignment가
같은 길이·빈도대의 codeword shuffle보다 좋아야 GLIM program 소유권으로 인정한다.

## 고정 데이터

- cache: `glim_61_corpus_cache_50m.npz`
- cache SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- train: 앞 10,000,000 characters
- untouched validation: 앞 200,000 characters
- support: 합법 한글 11,172 + special 13 = 11,185
- context: 64 characters, 겹치지 않는 window 한 pass
- seed: `4012601`

## 팔

1. `CEPS_TRUE`: canonical GLIM program assignment
2. `CEPS_SHUFFLE`: 각 observed Hangul의 choice-event 길이를 정확히 보존하고, 그 길이 안에서
   train-frequency 순서를 8구간으로 나눈 뒤 codeword를 cyclic derangement
3. `FLAT_FULL`: 같은 hidden 256 GRU가 11,185-way 문자 softmax를 직접 예측

CEPS 두 팔은 같은 model/init/window 순서/optimizer/parameter 수를 쓴다. SHUFFLE은 전체
legal codeword bijection, observed codeword multiset, 문자별 choice 길이를 보존해야 한다.

## 고정 모델·학습

- recurrent body: 1-layer GRU, hidden 256, input 32
- CEPS parameter rows: choice-state 59개뿐; 문자별 input/output row 금지
- CEPS 확률: branch BCE 합을 문자 수로 나눈 exact character NLL
- FLAT_FULL 확률: 11,185-way exact softmax
- optimizer: AdamW, lr `1e-3`, weight decay `1e-2`
- batch 32, window 64 characters, gradient clip 1.0, AMP
- epochs: 1; width/layer/lr 재시험 금지

## 실행 전 exact gate

- legal words 11,185, minimal states 240, choice states 59
- 모든 codeword roundtrip 및 prefix-free
- CEPS step0에서 모든 legal character probability `1/11185`, 최대오차 `<=1e-12`
- CEPS 팔간 step0 logit·parameter tensor identity 오차 0
- SHUFFLE moved rate `>=0.98`, 문자별 choice 길이 mismatch 0
- probability normalization max error `<=1e-10`

하나라도 실패하면 자연실험을 실행하지 않는다.

## 승격문

모두 통과해야 한다.

1. `CEPS_TRUE BPC <= 4.096600` — 같은 10M GLIM4-01 order64 수준 보존
2. `CEPS_SHUFFLE - CEPS_TRUE >= 0.05 BPC` — canonical program 소유권
3. `CEPS_TRUE - FLAT_FULL <= 0.10 BPC`
4. CEPS parameter bytes `<= 10%` of FLAT_FULL
5. 분석 MAC/character `<= 1.10x` FLAT_FULL, 실측 inference time/character `<= 2.0x`
6. finite, strict checkpoint reload, score 재현오차 `<=1e-8`

실패하면 CEPS의 hidden·층·학습률·choice embedding을 조정하지 않는다. 결과 직후
`기본가설 방향 + GLIM 공학구조 + 전체 실패사 + 비용병목`을 다시 감사하고 다음 가설
하나만 정한다.

## 주장 경계

CEPS가 통과해도 GRU 자체를 GLIM 발명이라고 부르지 않는다. 인정 범위는
`GLIM choice-program과 generic predictive-state의 exact interface`, canonical assignment
소유분, 그리고 같은 품질에서 실제 측정된 자원차이뿐이다.
