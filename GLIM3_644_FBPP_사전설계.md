# GLIM3-644 FBPP 사전설계

## 문제

618 예측동치 오토마톤은 GLIM이 shuffle을 평균 `+0.03755 BPC` 이겼지만,
랜덤 투영마다 상태 수가 `1,193~4,511`로 달라져 코드 효과와 용량 효과가 섞였다.
Unicode도 대체로 더 좋았다. 따라서 승리가 아니라 `PARK_RANDOM_PROJECTION_CONFOUND`였다.

## 새 알고리즘: Fixed-Budget Predictive Partition

과거 문맥별로 induction split에서 관측된 향후 4글자의 코드 비트 평균을 만든다.
랜덤 투영이나 신경망 없이 다음 결정론적 분할을 반복한다.

1. 현재 leaf에서 support-weighted 분산이 가장 큰 `horizon x bit` 좌표를 고른다.
2. 그 좌표의 support-weighted median으로 leaf를 둘로 가른다.
3. `support x variance`가 가장 큰 leaf를 다음에 가른다.
4. 정확히 K개 state가 되면 멈춘다.

GLIM·빈도대 셔플·Unicode 모두 **정확히 같은 K개 state**를 쓴다. state별 다음 글자
분포는 별도 fit split에서만 세고, 마지막 20%에서 joint character BPC를 잰다.
출력에는 코드 trie를 쓰지 않아 상태 귀납 효과만 남긴다.

## 기존과 다른 점

- 618의 랜덤 hyperplane/sign hash와 가변 state count를 제거한다.
- cache/nearest-neighbor/신경 잔차가 아니라 코드가 정의한 미래 예측동치 automaton이다.
- 독립 bit 출력이 아니라 state별 정규화된 joint character 분포다.
- embedding, 역전파, pretrained weight/teacher가 없다.

## 게이트

2M chars, vocab 384, context 3, horizon 4, state budget 1,024.

```text
unigram - TRUE >= +0.50 BPC
SHUFFLE - TRUE >= +0.030 BPC
UNICODE - TRUE >= +0.030 BPC
```

GLIM 소유권 두 문턱 중 하나라도 실패하면 확대하지 않는다. 통과할 때만 shuffle
3시드와 4배 데이터 유지율을 본다.
