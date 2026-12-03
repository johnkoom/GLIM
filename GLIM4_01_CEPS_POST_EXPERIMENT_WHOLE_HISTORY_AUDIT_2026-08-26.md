# GLIM4-01 CEPS 단일실험 후 기본가설·공학구조·전체 실패사 감사

작성일: 2026-08-26  
판정: `KILL_CEPS__PROGRAM_SIGNAL_REAL_BUT_NOT_SAME_QUALITY_EFFICIENCY`

## 단일 자연실험 결과

| 항목 | 결과 | 판정 |
|---|---:|---|
| CEPS TRUE BPC | `4.517979` | 실패 |
| 길이·빈도대 SHUFFLE BPC | `4.579603` | 기준 |
| SHUFFLE-TRUE | **`+0.061624`** | canonical program 신호 PASS |
| 11,185-way FLAT_FULL BPC | `4.346697` | 기준 |
| TRUE-FLAT_FULL | **`+0.171282`** | 품질 FAIL |
| GLIM4-01 order64 10M BPC | `4.096600` | 기준 |
| TRUE-order64 | **`+0.421379`** | 압축품질 FAIL |
| CEPS / FLAT parameter bytes | `0.960MB / 13.821MB` | `6.94%`, PASS |
| CEPS / FLAT 분석 MAC | `0.9189x` | PASS |
| 같은 3060 Ti 실측 latency | **`2.3207x`** | FAIL |
| strict reload BPC 오차 | `0` | PASS |

GLIM program 배치는 진짜 신호를 냈다. choice 길이를 문자마다 똑같이 고정하고 빈도대 안에서
전부 이동했는데도 TRUE가 `0.061624 BPC` 좋았다. 그러나 그 구조공유로 얻은 양보다
문자별 lexical 자유도를 없애며 잃은 `0.171282 BPC`가 더 컸다.

## 근본 실패 원인

### 1. 절약한 parameter는 공짜 정보가 아니었다

FLAT의 11,185개 output row는 단순 낭비가 아니라 불규칙한 문자별 다음분포를 저장한다.
CEPS는 이를 59개 choice-state row로 묶었다. canonical GLIM이 무작위 묶음보다 좋기는 했지만,
같은 grammar branch에 놓인 문자들의 미래분포가 같지는 않아 lexical residual을 잃었다.

이는 GACTM의 `문법적 right-language 동일 != 예측분포 동일` 실패와 같은 법칙이다.

### 2. 병렬 head를 직렬 state update로 바꿨다

forced bit를 모두 제거해도 자연 corpus에서 평균 `12.7995 choice/character`가 남았다.
CEPS는 그때마다 GRU 상태를 갱신했고 FLAT은 문자당 한 번 갱신한 뒤 11,185 logits를 병렬
행렬곱했다. MAC 수는 CEPS가 8.1% 적었지만 GPU 실측은 `2.3207x` 느렸다.

즉 현재 하드웨어에서는 **작은 직렬 프로그램 13회가 큰 병렬 행렬곱 1회보다 느리다**.
parameter 압축을 latency·energy 압축으로 자동 환산하면 틀리다.

### 3. 장거리 상태와 출력 프로그램의 시계를 섞었다

predictive-state가 문자 의미시간에 한 번 움직인 것이 아니라, 현재 글자를 조립하는 choice마다
움직였다. 같은 hidden이 `과거 문맥 기억`과 `현재 출력 prefix 추적`을 동시에 맡아 장거리
capacity 일부를 문법 실행에 소비했다. 층을 파일상 분리했지만 시간축은 완전히 분리하지
못했다.

## 기본가설 재판정

```text
GLIM은 실행 가능한 조립언어이고 장거리 predictive state는 별도 문제다.
```

이 방향은 **유지**한다. canonical 신호 `+0.061624`가 있어 program layer 자체가 빈 껍데기는
아니다. 다만 다음 보조가설은 틀렸다.

```text
합법 choice program만으로 닫힌어휘 lexical head를 대체하면
같은 품질의 저장·속도 이득이 자동으로 생긴다.
```

수정된 경계는 다음이다.

- persistent predictive-state는 문자/의미 사건마다 한 번만 갱신한다.
- GLIM program execution은 그 state를 바꾸지 않는 별도 output clock이어야 한다.
- known lexical 분포를 보존할 수 있다는 압축 근거가 없으면 program layer는 합법성·OOV
  조립 범위만 담당한다.
- parameter 감소, MAC 감소, latency 감소, BPC 보존은 각각 따로 증명한다.

## 전체 실패사와의 합치

- GACTM: 240-state 문법압축은 정확했지만 token bigram보다 `0.681623 BPC` 나빴다.
- 674~679: factor/hybrid output은 canonical 신호가 있었지만 dense lexical head를 못 이겼고
  4배 scaling에서 utility가 `+0.03775 BPC`로 줄었다.
- 700/701: generic recurrence는 강했지만 GLIM program 작용자 소유분은 거의 0이었다.
- 707: 6개 exact chain-rule 혼합도 closed output lexical 분포를 복원하지 못했다.
- GLIM4-01 order64: 문맥을 보존해 품질은 높지만 10M 이후 거대한 suffix 장부가 필요했다.
- 648/667: unseen-input 조립 이득은 여전히 유효하며 이번 실패로 반증되지 않았다.

반복 법칙은 다음이다.

```text
문법 압축 != 예측분포 압축
MAC 압축 != 현재 GPU latency 압축
GLIM 소유신호 != 전체 언어성능 우위
```

## 다음 실험을 열기 전 단일 구조 질문

다음 자연모델을 바로 만들지 않는다. 먼저 봉인 FLAT_FULL의 learned output 분포가 canonical
GLIM program 위에서 SHUFFLE보다 실제로 더 희소하게 압축되는지 **oracle 감사 하나**로 묻는다.

```text
같은 retained coefficient 수에서
canonical GLIM program reconstruction의 heldout KL/BPC가
길이·빈도대 SHUFFLE보다 충분히 작은가?
```

이 분리가 없으면 `slow state + fast stateless program decoder`도 674~679/GACTM 재탕이므로
자연실험을 열지 않는다. 분리가 있으면 persistent state를 문자당 한 번만 갱신하고 program
decoder는 state를 동결한 채 실행하는 후보 하나만 사전등록한다.

## 근거 산출물

- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_01_CEPS_ONE_EXPERIMENT_CONTRACT_2026-08-26.md`
- `GLIM4_01_CEPS_ONE_EXPERIMENT_AUDIT_20260826.json`
- `GLIM4_01_CEPS_MATCHED_INFERENCE_BENCH_20260826.json`
- arm code SHA256: `0df54c8a5183b1a090eacbe563f4685596f374e68701bb3a641f1a5825326b6c`
