# GLIM 151 - GSI-HRM 자연어 동결본체 소유권 판

## 질문

GLIM150에서 T4096 MQAR를 크게 이긴 자기색인 계층 기억이 실제 한국어
다음글자 예측에서도 이득을 내는가? 그 이득이 token-ID exact cache가 아니라
GLIM 조립주소 구조의 몫인가?

## 고정 조건

- 본체: `glim_148_xl136_muon50m.pt`, 완전 동결
- 본체 학습 데이터와 같은 50M train 영역에서 기억기만 1,000스텝 학습
- heldout 2M 영역의 고정 128창에서 판정
- 본체 파라미터·말뭉치·출력 joint softmax는 변경하지 않음
- 기억 잔차 세기는 0 초기화: step 0에서 본체와 정확히 동일

## 팔

```text
A  frozen XL136 body only
B  token-ID exact unigram+bigram GSI-HRM
D  true GLIM compositional-address unigram+bigram GSI-HRM
E  frequency-matched shuffled GLIM address GSI-HRM
```

각 문맥 키는 이미 관측된 다음 글자를 값으로 쓴다. 현재 질의 뒤의 글자는
절대 쓰지 않는다.

## 승격 계약

```text
A_BPC - D_BPC >= 0.050
B_BPC - D_BPC >= 0.020
E_BPC - D_BPC >= 0.020
```

첫 항만 통과하면 일반 cache 이득이고 GLIM 소유권은 아니다. 세 항을 모두
통과할 때만 joint 50M 재학습 후보로 승격한다.
