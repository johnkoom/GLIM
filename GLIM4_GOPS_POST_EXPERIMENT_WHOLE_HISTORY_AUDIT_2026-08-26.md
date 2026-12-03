# GLIM4 GOPS 단일실험 후 전체감사

작성일: 2026-08-26  
판정: `KILL_GOPS__STATIC_FORM_IS_NOT_PERSISTENT_SEMANTIC_STATE`

## 1. 봉인 실험 판정

GOPS는 정확계약과 구현계약은 지켰지만 자연 개발시험을 실패했다.

- exact gate: `PASS`
- code SHA256: `cf63d85259f4e00b66274759753c1bd10ba5c73bb90e1bb9f07f92af533186f6`
- cache SHA256: `c731cecf6e6c6b1918d874d315913c48f2a13722fb318a50e5223a09069b4e6d`
- TRUE/TOKEN/SHUFFLE trainable params: 각각 `171,072`
- cal/dev/final 문자: `45/45/45`, 모든 기존 시험지와 overlap `0`
- dev 위치: `1,451`; final 위치 `1,524`는 dev 실패로 손실을 계산하지 않았다.

개발시험 핵심값:

| 항목 | 값 | 판정 |
|---|---:|---|
| cal TRUE 선택 alpha / gain | `0.75 / +0.087763 BPC` | calibration에서만 양성 |
| dev TRUE lag1~8 gain | `-0.000721`, CI `[-0.011973,+0.010081]` | 실패 |
| dev TRUE lag1 gain | `+0.021005` | 작고 국소적 |
| dev TRUE lag2 / lag3 gain | `-0.004577 / -0.027019` | 즉시 붕괴 |
| dev TRUE lag4~8 gain | `+0.000965`, CI `[-0.001159,+0.003059]` | 지속상태 없음 |
| TRUE-TOKEN lag1~8 ownership | `+0.022058`, CI `[+0.011214,+0.033110]` | 문턱 미달, TOKEN 손상 영향 |
| TRUE-SHUFFLE lag1~8 ownership | `-0.000721`, CI `[-0.011827,+0.009957]` | 소유권 없음 |
| standard BPC TRUE/TOKEN/SHUFFLE | `5.061022 / 5.043306 / 5.214105` | TOKEN이 TRUE보다 우수 |

사전등록한 개발문 7개 중 `true_alpha_gt_zero` 하나만 통과했다. 최종 판정은
`KILL_GOPS_DEV_GATE_FAIL_FINAL_UNTOUCHED`다. 폭·층·alpha·학습량을 바꾼 재시험은 금지한다.

## 2. 직접 실패원인

GOPS는 미관측 글자의 GLIM 조립형식을 한 번 recurrent state에 넣으면 그 효과가 여러
다음 예측에 남는다고 가정했다. 결과는 이 가정을 반증했다.

GLIM 58비트가 주는 것은 글자의 초·중·종 **형식**이지 그 글자의 어휘 의미가 아니다.
형식은 바로 다음 글자의 형태·형태소 통계에는 도움을 줄 수 있지만, 학습되지 않은 의미를
만들어 장거리 상태로 보존할 수는 없다. 의미정보가 없는 perturbation을 GRU에 오래 남기는
것은 기억이 아니라 잡음 운반이다.

calibration의 `+0.087763`은 독립 dev에서 `-0.000721`로 사라졌다. 따라서 alpha 선택 실패는
단순 노브 문제가 아니라 GLIM 형식신호가 문맥·시기에 따라 불안정하고 장거리 predictive
state가 아니라는 증거다.

TRUE-TOKEN 양수는 TRUE가 강해서가 아니라 TOKEN raw OOV 투입이 특히 lag1에서
`-0.138944 BPC`로 상태를 망친 영향이 크다. TRUE가 SHUFFLE을 이기지 못했으므로 canonical
GLIM 소유권으로 해석할 수 없다.

## 3. 기본가설 재감사

다음 기본가설은 유지된다.

```text
GLIM은 의미정보 자체가 아니라 합법성, 미관측 조립, primitive 공유를 제공하는 실행형
조립언어다. 장거리 의미상태는 별도의 일반 sequence 문제다.
```

그러나 다음 확장은 틀렸다.

```text
정적 GLIM form을 generic state에 한 번 실행하면 미관측 글자의 장거리 의미상태가 생긴다.
```

따라서 program layer와 predictive-state layer의 경계는 더 엄격해져야 한다.

- program layer: exact legality, 초·중·종 조립, cold-start prior만 소유한다.
- predictive-state layer: 관측 문맥에서 학습된 의미·연결 통계만 소유한다.
- 정적 form을 state에 넣은 효과를 의미기억이라고 부르지 않는다.

## 4. GLIM 공학구조 및 전체 실패사와의 합치

1. 닫힌 어휘에서 full GLIM code는 token ID와 같은 정보다. 700/701과 704~706에서 몸통,
   작용자, 출력좌표, 시간 macro, 학습경로의 대격차 소유권은 없었다.
2. 부분주소·장부 계보는 exact token memory를 안정적으로 이기지 못했다. 구조를 저장장부로
   바꾸면 크기와 조회비만 커졌다.
3. CEPS는 합법문법을 압축했지만 lexical irregularity를 잃어 flat head보다
   `+0.171282 BPC` 나빴고 실제 latency는 `2.32068x`였다.
4. program-logit oracle도 9.164% parameter에서 full head보다 `+1.196659 BPC` 나빠,
   문법압축과 lexical logit 압축이 다름을 확인했다.
5. GOPS는 마지막 열린 질문인 fresh OOV form의 persistent state를 직접 시험했고,
   lag4~8 효과와 canonical ownership이 모두 0 근처였다.
6. 648/667의 성공은 반증되지 않았다. 승격 범위는 계속 `미관측 입력 직후 한 예측`과
   cold-start prior+causal exact-memory다. 이를 장거리 의미엔진으로 확대하면 틀리다.

## 5. 다음 후보를 여는 조건

지금 바로 자연실험을 하나 더 여는 것은 금지한다. compiler를 bit-serial operator,
GRU를 RWKV/SSM/attention, 폭을 더 크게 바꾸는 안은 정보부족을 계산형식으로 가리는
재탕이다.

다음 단일 후보는 코드 전에 아래 중 하나를 구성적으로 보여야 한다.

1. **문맥에서 새로 획득한 정보**를 GLIM 부분구조가 TOKEN/SHUFFLE보다 적은 상태·표본으로
   결합한다는 train-only 하한과 충분한 자연 적용질량.
2. 같은 BPC를 유지하면서 GLIM program layer가 실제 저장량·latency·energy를 크게 줄이는
   측정 가능한 실행구조.
3. 기존 648/667보다 넓은 open-world 사건에서 canonical composition이 독립 시험지로
   재현되는 정확 계약.

그 전 단계는 GPU 실험이 아니라 새 정보원과 불변량을 찾는 이론·공학 감사다.

## 6. 고정 연구 절차

```text
정확 가설 1개
-> 비중복·불변량·반증조건 사전등록
-> 자연 실험 정확히 1개
-> 기본가설 방향 + GLIM 공학구조 + 전체 실패사 종합감사
-> 감사에서 살아남은 경우에만 다음 가설 1개
```

이번 사이클은 GOPS 종료와 전체감사까지 완료했다. 다음 자연실험은 아직 승인 가능한
구조가 없다.

## 근거

- `GLIM4_GOPS_40M_SEED4040001_20260826.json`
- `GLIM4_GOPS_ONE_EXPERIMENT_CONTRACT_2026-08-26.md`
- `GLIM4_OPEN_WORLD_PREDICTIVE_STATE_GAP_AUDIT_2026-08-26.md`
- `GLIM4_BASE_HYPOTHESIS_DIRECTION_AUDIT_2026-08-26.md`
- `GLIM4_01_CEPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_01_PROGRAM_LOGIT_ORACLE_POST_AUDIT_2026-08-26.md`
- `GLIM3_648_SOCC_판정.md`
- `GLIM3_667_ICPF_4X3_판정.md`
- `GLIM3_681_CLOSED_VOCAB_NO_GO_공학감사.md`
