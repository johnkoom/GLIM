# GLIM3-649 COVOC 사전설계

## 발명 질문

648은 못 본 한글을 입력으로 이해했다. 같은 조립주소를 출력 codebook으로 쓰면,
train에서 완전히 가린 한글 음절 자체도 처음부터 joint vocabulary에서 생성할 수 있는가?

## 세 팔

모든 팔은 실제 GLIM 구조 입력, 같은 Transformer body, 58차 query head, 파라미터와
초기값을 쓴다. 출력의 고정 58-bit row 소유권만 다르다.

- TRUE: 실제 GLIM58 출력 codebook
- TOKEN: token ID별 독립 랜덤58 출력 codebook
- SHUFFLE: 학습 빈도대 안에서 GLIM58 row를 순열

비한글 row는 세 팔에 동일한 고정 랜덤주소를 쓴다. heldout 음절은 train input과
target에서 UNK로 바꾸고 train softmax에서도 제외한다. heldout val target에서만
처음 output vocabulary에 다시 연다.

## 판정

step0 우연을 같은 token별 paired 차이로 제거한다. 일반 OOV와 초성 ㅋ target군이
각각 모두 만족해야 3시드·4배로 간다.

```text
TRUE unseen-target BPC <= log2(vocab)-0.25
final TRUE advantage over TOKEN >= 0.50 BPC, paired CI lower > 0
final TRUE advantage over SHUFFLE >= 0.50 BPC, paired CI lower > 0
step0 차감 learned advantage도 각각 >= 0.50, CI lower > 0
finite, same params, heldout train raw exposure 0
```

폐쇄어휘 bithead 재시험이 아니다. 그 판들은 모든 target row를 학습했고 GLIM이 새
정보를 주지 않았다. 649는 처음 보는 target row 조립이라는 정보론적으로 열린 슬롯만
시험한다. 외부 pretrained model·weight·embedding·teacher는 없다.
