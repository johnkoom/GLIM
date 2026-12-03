# GLIM3-647 MOCC 사전설계

## 발명 질문

닫힌 어휘에서 GLIM58은 token ID와 정보량이 같다. 그렇다면 학습에서 완전히 가린
한글 음절을 입력으로 처음 만났을 때, 조립식 GLIM 주소만 다음 글자 예측에 일반화하는가?

## 세 팔

모든 팔은 동일한 `58→hidden` 투영, special embedding, Transformer body, joint head,
파라미터 수와 초기값을 쓴다. 다른 것은 고정 입력 주소표뿐이다.

- TRUE: 실제 GLIM58 음절 주소
- TOKEN: token ID마다 독립 고정 58-bit 랜덤 주소
- SHUFFLE: 학습 빈도대 안에서 GLIM58 주소 소유권을 순열

평가 음절은 train 입력·target에서 모두 UNK로 바꾼다. heldout에서는 그 음절 하나를
raw 주소로 처음 보여주고, 바로 다음의 알려진 글자 BPC를 같은 모델의 UNK 입력과 비교한다.

## 우연 제거

학습 전에도 미학습 주소가 임의 출력을 만들 수 있다. 같은 평가 위치에서 step0과
학습 후를 모두 재고 다음 차분만 소유권으로 인정한다.

```text
gain_arm       = BPC(UNK input) - BPC(raw unseen address)
excess_control = gain_TRUE - gain_control
learned_excess = excess_control(final) - excess_control(step0)
```

## 1시드 사망 게이트

일반 OOV군과 초성 ㅋ 가획군 각각에서 모두 만족해야 3시드·4배로 간다.

```text
TRUE final raw gain paired CI lower > 0
learned TRUE-TOKEN excess >= 0.05 BPC and paired CI lower > 0
learned TRUE-SHUFFLE excess >= 0.05 BPC and paired CI lower > 0
일반 remapped heldout BPC가 최선 control보다 0.05 이상 나쁘지 않음
```

holdout 음절 목록은 두 규모 모두 첫 10M 통계로 고정한다. 1배는 10M source
pool·300 step, 4배는 40M pool·1,200 step으로 사전 고정한다.
외부 pretrained model·weight·embedding·teacher는 쓰지 않는다. 이 판은 OOV 입력 뒤
다음-known-char 전이만 주장하며, 11,172-way OOV 출력이나 전체 LM 우승은 주장하지 않는다.
