# GLIM4-02 GAST 합성 후 전체 실패사 재감사

작성일: 2026-08-27  
판정: `SYNTHETIC_MECHANISM_PASS__NATURAL_BRAIN_NOT_OPEN__ALLOW_TRAIN_ONLY_SCOPE_AUDIT`

## 봉인 결과

- TRUE heldout depth 4..7: exact `1.0000`, target `0.429089 BPC`.
- SHUFFLE/TOKEN/NO_STACK: exact `0`, target `6.022368 BPC`.
- FIFO: exact `0.059659`, target `10.388953 BPC`.
- TRUE가 숨긴 `(11,28)` phase-bit, `PUSH=0`, `POP=1`,
  `TOP_CHO_BELOW_JUNG`를 whole-stream next-symbol NLL만으로 복구했다.
- ZERO_PUSH/ZERO_POP/MARKER_PERMUTE는 각각 `+5.593279 BPC`, FIFO는
  `+9.959865 BPC` 악화했다.
- payload swap exact `1.0`, test marker surface disjoint, depth별 exact `1.0`,
  underflow `0`, mass/finite/hash gate 전부 통과했다.

결과 SHA256: `A1A671350634AC2781E59EC282799DD37D1C229848C3F7A053C0B1A6F145C92A`.

## 실제로 새로 확인된 것

1. anonymous vector가 아니라 raw GLIM attribute를 분리 stack frame으로 보존하면 nested
   relation collision이 없다.
2. monotone union과 달리 POP이 과거를 제거하므로 상태포화가 없다.
3. hard router에 순간손실 교사를 주지 않고, 완성 rule program 15,600개를 whole-stream
   likelihood로 비교해 write/read 장거리 신용을 함께 줄 수 있다.
4. train depth 1..3에서 고른 동일 rule이 parameter 추가 없이 depth 4..7을 실행했다.
5. 초성과 중성을 서로 다른 stack frame에서 가져와 하나의 legal candidate 분포로 조립했다.

따라서 이번 합성판은 PCBR의 고정 4-cell 복사보다 구조적으로 한 단계 전진했다.

## 과장하면 틀리는 부분

### 1. weighted structure marginalization은 아직 구현하지 않았다

이론 탈출구는 가능한 stack 경로 전체의 주변화였지만, 실제 GAST는 작은 후보집합을 전부
실행한 뒤 한 deterministic program을 고른 exact program search다. 자기교사 0점은 피했지만
자연 규모의 조합폭을 해결한 것은 아니다.

### 2. 시험지가 canonical GLIM 정답규칙으로 만들어졌다

control marker는 `jong_present`로 미리 guard됐고, 숨은 두 canonical bit가 PUSH/POP을
정하도록 생성했다. operator 사전에도 정답 `TOP_CHO_BELOW_JUNG`가 들어 있었다. TRUE 우위는
조작 인과문을 정확히 통과했지만, 자연 한국어에 같은 규칙이 있다는 증거는 아니다.

SHUFFLE/TOKEN은 train에서도 유효 target POP을 하나도 만들지 못하고 do-nothing program을
골랐다. 큰 `+5.59 BPC` 마진은 자연 소유효과 크기가 아니라 합성 구조 분리의 크기다.

### 3. 출력 범위는 64 payload + OTHER다

각 payload는 legal Hangul이고 독립 초중종 BCE는 쓰지 않았지만, 11,172자 전체 자연
joint decoder를 검증한 것은 아니다.

### 4. runtime memory는 깊이에 따라 증가한다

rule parameter는 고정이지만 stack은 frame당 58 bit씩 늘어난다. 이건 장부가 아니라 현재
sequence working memory지만, 고정상태·O(1) memory 알고리즘이라는 주장은 못 한다.

### 5. 일반 의미연산은 아직 없다

GAST가 복구한 것은 LIFO와 한 개 attribute 조립연산이다. 자연 의미가 LIFO stack과 작은
GLIM operator 사전으로 충분하다는 증거는 없고, PCBR 자연 실패의 `postfix != semantic
address` 경고도 그대로 살아 있다.

## 전체 계보와의 판정

- PLSB: fixed layout transport/composition PASS. GAST는 variable depth LIFO와 rule induction을
  추가했다.
- GRBE: variable layout에서 learned binding 실패. GAST는 BPTT 대신 complete-program
  likelihood search로 합성 binding을 해결했다.
- PCBR: direct register는 합성 PASS, 자연 cache는 FAIL. GAST도 자연 적용량을 증명하기 전
  같은 실수를 반복하면 안 된다.
- DHBA: fixed union 포화. GAST는 pop으로 제거하며 stack depth만큼 관계용량이 증가한다.
- RWKV/xLSTM: 자연 통계 몸통 성능은 여전히 비교하지 않았다.
- WPDA/attribute grammar: 일반 원리는 기존이다. 세계 최초 알고리즘 주장은 금지한다.

## 다음 한 단계

자연 GPU 모델을 열지 않는다. 먼저 train corpus만 둘로 나눠 다음 상한을 재는 CPU audit
한 번만 허용한다.

```text
작은 GLIM phase-clause + LIFO attribute operator program을 앞 train fold에서 고른 뒤,
뒤 train fold의 모든 다음글자 위치에서 local joint 대비 보수 full-stream gain을 잰다.
```

필수문:

- gold 형태소·구문·역할 label, 외부 parser/teacher 금지.
- target 위치를 미리 고르지 않고 모든 자연 next-character를 분모로 센다.
- TRUE/빈도·길이 SHUFFLE/TOKEN 같은 후보수·같은 비용.
- local joint 대비 full-stream `>=0.10 BPC`, TRUE-control `>=0.05 BPC`, 적용질량 `>=5%`가
  train-only cross-fit에서 동시에 없으면 GAST 자연축 종료.

이 상한을 통과하기 전 자연 학습·GPU·스케일링은 금지한다.

## 산출물

- 계약 SHA256: `9A243A34D52A46B9A1B74BFD9C8E0731B10DAA32C544446C45049C88E2122F50`
- 코드 SHA256: `EAB5DD1EAA369AB65C562D8E3D21C0A234C7819A68C1FC6DD1D7E21C61A1A716`
- 결과 SHA256: `A1A671350634AC2781E59EC282799DD37D1C229848C3F7A053C0B1A6F145C92A`
- 이론감사 SHA256: `8B9B11F21CD1CC14837434B7E1DE2676818C24D51312F4BA905022349878084B`
