# GLIM4-P/RPC adapter 실제 interface preflight 감사

날짜: 2026-08-31  
판정: `TOY_INTERFACE_READY__TWO_NATURAL_LOOP_CONTRACT_CONFLICTS_FIXED_ON_PAPER__NO_RUN`

## 1. 확인한 실제 파일

```text
frozen corpus:
  GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz
  SHA256 DDCDDC20FD229E6F2786448DA2664BB84B3F05D447FEBAEBF4C2D20E46FAF015

RFL source:
  GLIM4_P_RFL_TRUE_SHUFFLE_TOKEN_1M_ORACLE.py
  SHA256 20F73CB62AFEB4DF5BCE5B1303571A51DF504C30E296BFC1BCBB7A36EB7D809D

scale-matched GLIM builder source:
  GLIM4_01_TRUE_FAR_HELDOUT_SCALE_LOCAL.py
  SHA256 362FBBB61C0E5A8FFA5A1A16138CF900D04C92314119758EB9F225C57A48E4A0

GLIM executable interface source:
  GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_LOCAL.py
  SHA256 4793AA07ED063504F24714165B33AB2455100CE1003A73FA9BDDDD7052EC1634
```

adapter toy source/result/verdict는 모두 아직 존재하지 않아 overwrite 위험이 없다.

## 2. 재사용 가능한 실제 interface

```text
GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_LOCAL:
  strict_load
  legal_log2_distribution
  append_code
  prompt_state

GLIM4_P_RFL_TRUE_SHUFFLE_TOKEN_1M_ORACLE:
  RelationSummary
  summarize_events
  compose
  relation_rows
  build_word_programs

GLIM4_01_TRUE_FAR_HELDOUT_SCALE_LOCAL:
  g713.train_tables_variable을 규모별 train prefix에 적용하는 검증된 경로
```

RFL 결과와 40M GLIM4-01 결과의 문자 inventory는 둘 다 vocab `1,817`, Hangul `1,804`, special `13`이며
code와 length SHA가 각각 아래처럼 동일하다.

```text
codes   10128558B155E47597706525E78DCF032A20BC97920C366C8C4F627AB9843417
lengths FE366EAFBE644A08FFD1ADF685AEF64B4C2F168EF737A493A9770F217F3DDA4A
```

따라서 canonical program 정의는 일치한다. natural scorer에서 문자 배열 순서·surface mapping도 별도 전수
검사해 묵시적으로 가정하지 않는다.

## 3. 충돌 1 — reset과 OOV의 혼동

기존 RFL `token_events`는 다음 둘을 모두 `None`으로 만든다.

```text
문장 reset 문자: .!?。！？\n
16글자 초과 한글 word
```

하지만 RPC raw semantics에서 긴 word와 validation unseen word는 `OOV sentinel`이며 문장 reset이 아니다.
기존 함수를 그대로 쓰면 OOV 양옆의 d2 관계와 Compose seam 이력이 사라진다.

natural loop의 고정 사건표현:

```text
RESET = -2
OOV   = -1
KNOWN = 0..V-1
```

고정 처리:

1. 비한글 separator는 raw score에는 포함하지만 relation slot을 소비하지 않는다.
2. reset 문자만 relation run을 끊는다.
3. unseen/긴 한글 word는 OOV 한 slot을 소비한다.
4. d1/d2 edge는 source와 target이 둘 다 KNOWN일 때만 count한다.
5. OOV가 사이에 있으면 d1은 없지만 두 칸 전 KNOWN의 d2 위치는 보존한다.
6. Compose head/tail은 OOV slot을 포함한 마지막/처음 두 lexical slot을 보존한다.

toy에 추가할 반례:

```text
[A, OOV, B]
  d1 A->B count = 0
  d2 A->B count = 1

[A, RESET, B]
  d1 A->B count = 0
  d2 A->B count = 0
```

두 sequence를 같게 처리하면 실패다.

## 4. 충돌 2 — 40M fallback checkpoint의 scale 누출

존재하는 `GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_40M.npz`는 40M train checkpoint다.

```text
checkpoint SHA256 C297F54D0DEDA71B5204583A23BD20DBA70F4C22AE1680A85BDB54B2C93C0CF4
checkpoint bytes 737,155,368
```

이를 1M/10M RPC에 붙이면 fallback은 해당 규모보다 많은 corpus를 본 상태가 되어 quality와 storage scaling을
오염한다. 따라서 다음을 잠근다.

```text
adapter toy:
  locked synthetic q만 사용. 40M checkpoint load 금지.

natural N scale:
  frozen cache train[:N]으로 g713.train_tables_variable을 새로 build.
  q와 relation rows 모두 같은 train prefix만 본다.
  40M checkpoint는 interface 참고용이며 점수·비용 대조에 사용 금지.
```

규모별 기존 검증 table bits는 1M=`24`, 10M=`25`, 100M=`27`이다. 50M은 실행 전 자원 preflight에서
`27`을 기본값으로 잠그되, validation을 본 뒤 바꾸지 않는다.

## 5. validation과 calibration 고정

RFL 재감사와 맞추기 위해 natural full loop는 frozen validation의 마지막 200,000 raw characters를 cold
start로 점수화한다. 기존 first-200K Transformer/GLIM 결과는 split이 달라 직접 비교하지 않는다.

```text
train counts/fallback: train[:N]
scalar calibration: train[:N-100K]으로 state build, train[N-100K:N]으로 scalar만 결정
final evaluation state: train[:N] 전체로 다시 build
validation: val[-200K:]
online validation update: 없음
```

## 6. toy 구현 import 경계

첫 승인 대상 toy는 corpus, 40M checkpoint, GPU를 읽지 않는다. 다음만 사용한다.

```text
Python standard library
actual canonical programs를 재검사하기 위한 existing deterministic GLIM encoder import
locked synthetic pi와 q
five representation arms
RESET/OOV seam counterexample
```

따라서 toy의 목적은 확률·Compose·표현 불변성 검증뿐이며 자연 성능 수치를 만들지 않는다.

## 7. 현재 판정

```text
맞음:
  toy를 작성할 interface와 고정 정답표가 준비됨.
  actual canonical code hashes가 기존 RFL/GLIM4-01 사이에서 일치함.

틀림:
  기존 RFL token_events를 수정 없이 natural loop에 재사용 가능함.
  40M GLIM checkpoint를 1M fallback으로 써도 공정함.

미확인:
  승인 뒤 toy 코드가 모든 locked vector를 실제 통과하는가.
```
