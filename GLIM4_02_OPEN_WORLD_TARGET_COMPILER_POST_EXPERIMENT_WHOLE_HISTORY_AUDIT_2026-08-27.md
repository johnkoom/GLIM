# GLIM4-02 미관측 target 조립기 실험 후 전체 역사 감사

작성일: 2026-08-27  
판정: `KILL_UNSEEN_TARGET_SEMANTIC_COMPOSITION__REVISE_ENGINE_OWNERSHIP`

## 봉인 결과

- TRUE unseen-target BPC: `18.827866`.
- 빈도대·choice 길이 일치 SHUFFLE: `18.439840`.
- `SHUFFLE - TRUE = -0.388025 BPC`: canonical GLIM이 더 나빴다.
- 64 holdout 문자 macro 차이 `-0.673573`, bootstrap 95% CI
  `[-1.255459, -0.109003]`, 양수 문자 `43.75%`.
- 저빈도/고빈도 절반도 각각 `-1.953433/-0.328931 BPC`.
- 11,172 legal leaf mass 최대오차 `4.44e-16`.
- 양팔 head `726,115` params, 같은 초기상태·schedule·frozen body, strict reload 오차 `0`.
- holdout positive target와 raw input identity 학습노출은 모두 `0`.

코드·split·전단사·확률정규화 문은 통과했고 성능문 네 개는 모두 반대 방향으로 실패했다.

## 근본 실패 원인

### 1. 입력 OOV와 출력 OOV는 정보가 다르다

648/667에서는 미관측 글자가 **입력으로 주어졌기 때문에** GLIM 구조를 읽어 다음 상태에
쓸 수 있었다. 이번에는 정답 글자가 아직 관측되지 않았다. 문맥만 보고 `에`, `결`, `들` 같은
미관측 lexical identity를 골라야 하는데 초중종·획 구조는 그 단어관계를 알려 주지 않는다.

즉 compiler는 주어진 새 글자를 조립할 수 있지만, 관측되지 않은 새 글자의 의미주소를
발명할 수는 없다.

### 2. 합법성은 선택정보가 아니다

GLIM tree는 모든 확률을 합법 음절에만 배분했고 정규화도 정확했다. 그러나 합법 후보
11,172개 중 문맥이 요구하는 하나를 고르는 관계는 별도다. `LegalOutput`을 해결해도
`Read(query,state)`가 생기지 않는다는 기존 실패법칙이 그대로 재현됐다.

### 3. canonical 이웃은 lexical 이웃이 아니다

TRUE head는 seen train loss에서 SHUFFLE보다 약간 좋았지만 미관측 leaf에서는 크게 나빴다.
형태가 가까운 음절이 같은 문맥에서 쓰인다는 보장이 없기 때문이다. 빈도와 경로길이를 맞춘
무작위 tree는 오히려 branch 증거를 더 고르게 흩어 희귀 leaf smoothing이 좋아졌다.

### 4. 더 큰 몸통으로 고칠 문제가 아니다

holdout target의 surface와 lexical relation을 한 번도 주지 않은 계약에서는 몸통 폭을
늘려도 새 target identity에 연결할 정보가 추가되지 않는다. hidden/LR/step을 바꿔 재시험하면
같은 정보부족을 노브로 가리는 것이다.

## 전체 역사와 합친 세 번째 기본가설 심판

1. GAST/PCBR: GLIM 표면비트는 자연 semantic key/control이 아니었다.
2. GTRS: 고정 관계법칙을 정확히 실행했지만 자연 write/query를 학습하지 않았다.
3. 이번 판: GLIM compiler는 아직 보지 못한 lexical target을 문맥에서 만들어내지 못했다.

세 결과가 같은 원인을 가리킨다.

```text
GLIM 표면구조는 의미관계를 추가하지 않는다.
의미관계는 말뭉치에서 학습하는 일반 predictive engine이 만들어야 한다.
```

## 수정된 발명 목표

GLIM 전용 semantic key를 다시 찾지 않는다. 새 엔진의 성공문은 다음으로 바꾼다.

1. 일반 관계를 주소-내용으로 보존하고 현재 query로 선택한다.
2. collision과 불확실성을 state 자체가 추적한다.
3. GLIM은 raw executable stream과 exact legal joint output을 담당한다.
4. GLIM 소유권은 OOV 입력조립 또는 실제 update/storage/hardware 절감에서만 센다.

다음 후보는 GTRS의 순서운반에 posterior uncertainty를 결합한 관계필터를 수식으로 먼저
환원한다. Bayesian Layer/Kalman/RLS/SHiPPO와 같은 함수족이면 코드 전에 폐기한다. 다른
상태 불변량이 남을 때만 실험 하나를 연다.

## 산출물 SHA256

- 계약: `26E3F0A5678FBB1EBB5C6567E7E543236FAD22EDD0B94FCB2DC4F128033A8657`
- 코드: `95223529868D522F916F176D4A78FF631F4EE8279E85E42FC232B04E05C165E1`
- 결과: `2F078060863C7907403C37A60538BAA6B7B8070B906457BF0A5E2303E614F633`
- 모델: `8F4D7203A204F8A91F9EB27C0B6E7C0B5808C9235D5297A8DE8CCD4CB930ADBD`
