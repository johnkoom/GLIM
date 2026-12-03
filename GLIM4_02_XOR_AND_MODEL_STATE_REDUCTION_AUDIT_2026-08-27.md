# GLIM4-02 XOR 관계·학습상태 환원 감사

작성일: 2026-08-27  
판정: `REJECT_XOR_FEATURE_AND_KNOWN_MODEL_STATE_RECOMBINATION`

## 1. 인접 XOR는 실제로 쓰였지만 canonical GLIM 소유가 아니다

`GLIM4_01_RELATIONAL_XOR_BIT_FLOW_LOCAL.py`는 최근 8개 codeword의 같은 위치 bit끼리
XOR/both-valid 열을 추가한 뒤 기존 C5X residual tree가 그 열을 선택하게 했다.

- 25K TRUE `7.045601`, SHUFFLE `7.259410 BPC`; relation split 105개.
- 100K TRUE `6.832397`, SHUFFLE `7.045658 BPC`; relation split 537개.
- 400K TRUE `6.760585`, SHUFFLE `6.982127 BPC`; relation split 1,920개.

그러나 저장된 `matched_c5x_true_character_bpc=6.860812`가 세 규모에서 동일하다. 따라서
25K/400K의 C5X 대비 차이는 규모가 맞는 scaling 대조가 아니다.

독립 relation-column 인과감사에서는 XOR 열을 섞을 때 TRUE가 `+0.040071 BPC` 나빠졌지만,
SHUFFLE은 `+0.073847 BPC` 나빠졌다. canonical 소유차는 `-0.033775 BPC`다. 즉 XOR 관계는
예측에 쓰였으나 실제 한글 배치보다 임의 코드 배치에서 더 유용했다.

## 2. 모든 pair XOR로 넓혀도 새 관계법은 생기지 않았다

8개 슬롯의 인접 7 edge를 전체 28 edge로 확장한 complete graph는 비인접 edge 252개를
실제로 골랐고 relation 제거·shuffle CI도 양수였다. 하지만 TRUE `6.828552`로 인접판
`6.828498`보다 `0.000054 BPC` 나빴다.

따라서 edge 수·XNOR·AND·3항 XOR를 늘리는 후속은 관계 후보를 더 나열하는 변형일 뿐이다.
또한 이 계열은 학습 가능한 sequence body가 아니라 고정 최근창 위 residual tree다.

## 3. 기존 XOR/작용자 몸통과도 중복된다

- 628 Cayley는 true GLIM이 shuffle을 평균 `+0.01014 BPC` 이겼지만, 629에서 bit 순서와
  비가환 곱을 제거해도 같았다. 실제 최소 신호는 payload 길이 등가류였다.
- 692 primitive-program recurrence는 TRUE `5.613167`, SHUFFLE `5.603917 BPC`로 패했다.
- 687 tensor-programmed recurrence도 SHUFFLE/TOKEN이 TRUE보다 `+0.01655/+0.02026 BPC`
  좋았다.
- Boolean recurrence, bit-tape router, relation-attention kernel도 각 봉인문을 실패했다.

따라서 XOR/비가환/Boolean 관계를 state transition에 다시 넣는 것은 새 축이 아니다.

## 4. state-as-model도 현재 제안식은 새 발명이 아니다

runtime의 작은 MLP/선형모델 가중치를 매 bit 갱신하는 발상은 TTT, DeltaNet, Titans 계열의
`hidden state is a model` 원리와 겹친다. 제안했던 합성과제도 다음으로 분해됐다.

```text
marker -> source associative recall
+ fixed canonical GLIM unseen-composition compiler
```

앞은 기존 fast-weight/attention/TTT가 풀 수 있고, 뒤는 PLSB/714가 이미 증명했다. proper
fast-weight 대조군 없이 vector state만 놓으면 strawman이고, proper 대조군을 놓으면 새
GLIM state law의 검증이 아니다. 그래서 코드·GPU 실행 전에 기각했다.

## 5. 살아 있는 신호의 정확한 위치

- MTT 678: 33만-param full LM에서 TRUE가 ADDITIVE/TOKEN/SHUFFLE을 평균
  `+0.02566/+0.02890/+0.03574 BPC` 이겼다.
- 679: 80만-param에서 GLIM 소유권 `+0.03784/+0.04322`는 남았지만 BASE 대비 utility는
  `+0.03553 BPC`로 scale gate를 실패했다.
- QOR: xLSTM 동결몸에서 canonical 종성유무 소유분 `+0.00487 BPC`.

이들은 모두 희귀 출력의 조립·출력 질량 규제 신호다. 장거리 의미기억이나 query/state
algebra의 승리가 아니다.

## 6. 다음 실험 허가조건

다음 후보는 아래 셋을 동시에 만족하기 전 구현하지 않는다.

1. XOR/Boolean circuit, RNN/SSM, outer-product fast weight, attention/cache, explicit slot,
   predictive-state table로 그대로 환원되지 않는 상태 불변량.
2. canonical GLIM이 그 불변량의 계산량·표본효율을 SHUFFLE/TOKEN보다 낫게 만드는 이유.
3. 기존 관계몸통도 풀 수 있는 합성과제가 아니라, 같은 상태비용에서 그 불변량만 통과하는
   collision-controlled causal task.

## 근거

- `GLIM4_01_RELATIONAL_XOR_BIT_FLOW_SCALE_25K.json`
- `GLIM4_01_RELATIONAL_XOR_BIT_FLOW_SMALL.json`
- `GLIM4_01_RELATIONAL_XOR_BIT_FLOW_SCALE_400K.json`
- `GLIM4_01_RELATIONAL_XOR_CAUSAL_ABLATION_100K.json`
- `GLIM4_01_COMPLETE_XOR_RELATION_GRAPH_SMALL.json`
- `GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_판정.md`
- `GLIM3_629_CAYLEY_STRUCTURE_ABLATION_판정.md`
- `GLIM3_687_GTPR_판정.md`
- `GLIM3_692_PPSR_판정.md`
- `GLIM3_678_MTT_4X3_판정.md`
- `GLIM3_679_STMT_4X_판정.md`
- `GLIM3_634_XLSTM_QOR_OUTPUT_OWNERSHIP_판정.md`
- `GLIM4_02_LEARNING_STATE_MACHINE_PRE_EXPERIMENT_CORRECTION_2026-08-27.md`
