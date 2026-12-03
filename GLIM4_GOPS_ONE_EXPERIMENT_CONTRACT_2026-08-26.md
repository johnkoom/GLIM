# GLIM4 GOPS 단일 자연실험 사전등록

작성일: 2026-08-26  
상태: `SEALED__ONE_NATURAL_EXPERIMENT_ONLY`

## 가설 하나

학습에서 완전히 가린 한글도 canonical GLIM program으로 문자경계 상태입력을 조립하면,
그 효과가 generic GRU predictive state에 들어가 OOV 직후뿐 아니라 4~8개 뒤 known target까지
남는다. 같은 용량 TOKEN/빈도대 SHUFFLE program에서는 이 인과효과가 작아야 한다.

## 알고리즘 불변량

```text
z(x) = LayerNorm(W * phi(x) + special(x))
h_t = GRU(h_(t-1), z(x_t))
```

- Hangul 문자별 learned input row 0.
- state update는 문자당 정확히 1회.
- OOV 입력은 `z_alpha=(1-alpha)z_UNK+alpha*z(x)`.
- `alpha=0`은 direct UNK와 bit-exact, `alpha=1`은 direct raw program과 bit-exact.
- TRUE/TOKEN/SHUFFLE는 code buffer만 다르고 모든 trainable tensor·초기값·schedule 동일.
- output은 같은 known-vocabulary joint softmax이며 GLIM 소유권에 포함하지 않는다.

## 봉인 데이터·fresh split

- cache: `glim_61_corpus_cache_50m.npz`
- cache SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- split count: first 10M train + full validation
- model train pool: first 40M; holdout raw ID는 전부 UNK로 remap
- 기존 604/666/667 holdout 전부 제외
- train>=5, val>=16이며 fresh 후보가 9개 이상 남은 초성군만 사용
- 초성군별 `(train count 오름차순, val count 내림차순, token id)` 첫 9개
- 그룹별 위치 `0/3/6=cal`, `1/4/7=dev`, `2/5/8=final`
- 예상 cal/dev/final: `45/45/45`, 상호·과거시험 overlap 0
- horizon 8 안에 다른 holdout이 없는 causal 위치만 사용
- cal/dev 최대 2,048, final 최대 4,096 positions; seed `4_040_001`

## 고정 모델·학습

- 2-layer GRU, hidden/input 64
- known output vocabulary 1,817
- train steps 1,200, batch 16, sequence 64
- AdamW lr `6e-4`, weight decay `1e-2`, gradient clip 1.0
- alpha grid: `0,.02,.05,.10,.20,.35,.50,.75,1.0`
- cal의 lag1~8 평균 NLL로 팔별 alpha 하나를 고정
- dev gate 통과 전 final loss 계산 금지

## exact gate

- 세 팔 parameter count·trainable tensor 초기값 최대오차 0
- all-UNK step0 logits 최대오차 0
- alpha endpoint logits 최대오차 `<=1e-6`
- 한 문자당 GRU update 1, OOV 문자별 learned row 0
- fresh split `45/45/45`, 모든 overlap 0
- final raw holdout train 노출 0, future target 사용 0

## dev와 final 통과문

dev에서 모두 통과해야 final을 한 번 연고, final에서도 같은 문을 요구한다.

1. TRUE selected alpha `>0`
2. lag1~8 평균 TRUE gain over UNK `>=0.05 BPC`, paired CI95 lower `>0`
3. lag1~8 TRUE gain - TOKEN gain `>=0.03 BPC`, CI lower `>0`
4. lag1~8 TRUE gain - SHUFFLE gain `>=0.03 BPC`, CI lower `>0`
5. lag4~8 평균 TRUE gain `>=0.01 BPC`, CI lower `>0`
6. lag4~8 TRUE ownership이 TOKEN·SHUFFLE 각각 `>=0.005 BPC`, CI lower `>0`

하나라도 실패하면 final을 열지 않거나 GOPS를 종료한다. hidden·층·lr·alpha grid·horizon을
조정해 재시험하지 않는다. 결과 뒤에는 기본가설·GLIM 공학구조·전체 실패사를 다시 감사한다.

## 주장 경계

통과 범위는 fresh unseen Hangul input이 persistent recurrent state를 통해 여러 known target에
미치는 open-world 조립 우위다. closed full-LM, unseen output, Transformer 전체 우위는 별도다.
