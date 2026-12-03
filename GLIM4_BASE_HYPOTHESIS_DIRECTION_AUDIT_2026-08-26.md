# GLIM4 기본가설 방향 재감사

작성일: 2026-08-26  
실험: 없음  
판정: `BASE_HYPOTHESIS_PARTLY_WRONG__REVISE_BEFORE_RESUME`

## 기존 기본가설

```text
canonical GLIM 비트흐름 자체가
작은 고정상태에서 임의 길이의 필요한 과거를 선택하고,
닫힌어휘 자연언어에서도 큰 예측성능 우위를 만든다.
```

이 묶음은 한 가설이 아니라 서로 독립인 세 주장이다.

1. GLIM 부호가 예측정보를 더 준다.
2. 고정 유한상태가 임의 길이의 의미문맥을 선택할 수 있다.
3. 그 선택법이 canonical GLIM에만 쉽다.

현재 증거로 1과 3은 닫힌어휘에서 반증 또는 미입증이고, 2는 대상 과정이 작은 유한
예측몫을 가진다는 추가 전제가 없으면 성립하지 않는다.

## 근본 판정

### 1. GLIM은 의미정보의 추가 원천이 아니다

닫힌어휘에서 복호 가능한 `phi(character)`는 character ID와 같은 정보를 가진다.
token 기계는 고정 encoder로 GLIM 비트를 만든 뒤 같은 기계를 실행할 수 있다. 따라서
GLIM 배열만으로 일반 의미 예측의 정보론적 우위를 주장할 수 없다.

실제 관측도 일치한다.

- 700 KPS: generic tensor recurrence는 강했지만 TOKEN이 TRUE보다 `0.01634 BPC` 우수.
- 701 TAPES: 실제 GLIM 원시작용자를 학습해도 TOKEN이 TRUE보다 `0.00535 BPC` 우수.
- 704~706: 출력좌표·시간 macro·학습경로의 GLIM 소유분은 약 `0.02~0.03 BPC`.

따라서 **GLIM 모양이 장거리 의미를 직접 찾는다**는 기본가설은 틀렸다.

### 2. 고정상태와 임의 길이 과거를 동시에 요구한 방식이 과도했다

`M` bit 상태는 `2^M`개의 history class만 구별한다. 임의 길이에서 어떤 과거든 나중에
필요할 수 있는 일반 자연언어를 exact하게 보존하려면 외부기억, 증가상태, 또는 손실압축이
필요하다. 고정상태로 가능한 것은 유한 predictive summary뿐이다.

기존 목표는 이 summary가 작다는 자연자료 증거 없이, pointer·ledger·dense weighted state를
동시에 배제했다. 그 결과 남은 후보가 DFA/NFA형 symbolic quotient뿐이 된 것은 실험운이
나빠서가 아니라 목표공간을 그렇게 잘랐기 때문이다.

### 3. `+0.10 BPC`를 발명 전 선증명하도록 한 문도 순환적이었다

중복실험 방지용 하한은 필요하다. 그러나 아직 존재하지 않는 학습법의 자연 full-LM 효과를
코드 전에 `+0.10`으로 증명하라는 조건은 새 정보원을 찾는 진단 자체까지 막는다. 사전문은
`구성적 분리 + synthetic exact test + 한 번의 자연 반증시험`이어야 하고, 자연 BPC는 그 한
번의 시험 결과로 판정해야 한다.

## 살아남은 GLIM 고유 사실

1. **실행문법:** 합법 GLIM language는 77,253-node trie를 240-state grammar DAG로 줄이고,
   실제 확률선택은 평균 약 16.97회/글자다.
2. **미관측 조립:** 648/667의 unseen-input 사건에서 TRUE가 TOKEN/SHUFFLE보다 반복 우수했다.
3. **국소 구조공유:** executable bitflow와 관계문법은 TRUE 소유신호를 보였지만 장거리
   의미상태의 소유권은 보이지 않았다.

즉 GLIM의 검증된 힘은 **의미 추가**가 아니라 `합법성 + 조립 + 연산공유`다.

## 수정할 기본가설

```text
GLIM은 장거리 의미기억 그 자체가 아니라 실행 가능한 조립언어다.
GLIM 고유 이득은 합법 joint 생성, 미관측 조립, primitive 연산공유에서 얻고,
장거리 predictive state는 별도의 일반 sequence 문제로 설계한다.
둘의 결합이 같은 품질을 더 적은 비용으로 만들 때만 절약분을 긴 문맥에 재투자한다.
```

따라서 앞으로는 `GLIM만으로 의미기억까지 모두 해결`하는 단일 마법상자를 찾지 않는다.
대신 두 층의 계약을 먼저 만든다.

1. **GLIM program layer:** exact parser/grammar, compositional OOV, primitive sharing을 보존.
2. **predictive-state layer:** 어떤 과거를 버리고 남기는지 명시하며, GLIM 고유라고 미리
   주장하지 않는다.

최종 GLIM 소유권은 아래 중 하나로만 인정한다.

- 같은 BPC에서 실제 저장·latency·energy 감소
- 같은 비용에서 절약분 재투자 후 BPC/장문맥 우위
- open-world/unseen 사건의 안정적 품질 우위

## 연구규칙 수정

- `장부·pointer·dense·STE 금지`를 목표 정의로 두지 않고 **중복·비용 감사항목**으로 둔다.
- 후보 하나를 이론·synthetic gate로 먼저 닫은 뒤 자연 실험은 정확히 한 번만 한다.
- 자연 실험 실패 후에는 후보 숫자조정이 아니라 이 기본가설까지 다시 감사한다.

## 다음 단계

새 목표를 승인받기 전 코드·GPU 실험은 열지 않는다. 다음 설계는
`GLIM program layer와 predictive-state layer의 정보·비용 경계`를 수식으로 먼저 고정해야 한다.

## 근거

- `GLIM3_681_CLOSED_VOCAB_NO_GO_공학감사.md`
- `GLIM3_700_KPS_FUSED_CUDA_판정.md`
- `GLIM3_701_TAPES_판정.md`
- `GLIM3_704_706_근본공학감사.md`
- `GLIM4_01_FIXED_STATE_THEORY_AUDIT_2026-08-26.md`
- `GLIM4_01_FIXED_STATE_GLIM_SEPARATION_NO_GO_2026-08-26.md`
- `GLIM_GACTM_CTW_판정.md`
- `GLIM4_01_TRANSFORMER_MATCHED_SCALING_판정.md`

