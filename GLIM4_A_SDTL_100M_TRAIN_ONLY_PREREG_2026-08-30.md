# GLIM4-A/SDTL 100M train-only topology oracle 사전등록

날짜: 2026-08-30  
상태: `PREREGISTERED__AUTONOMOUS_TRAIN_ONLY_TOPOLOGY_ORACLE`

## 목표

TCL이 줄이지 못한 64-bit live key 배열을 주소별로 저장하지 않고, 실제 학습 bitstream이 만든
order-64 overlap graph의 succinct navigation topology로 바꿀 수 있는지 먼저 계산한다.

```text
SDTL = Succinct De-Bruijn Transition Ledger
NEW_TRAINING = NO
VALIDATION = NOT_READ
GPU = NO
```

## 성공원인에서 나온 새 불변량

LCC key는 임의의 독립 64-bit 집합이 아니다. 양의 count branch마다

```text
k --b--> ((k << 1) | b)
```

라는 63-bit overlap edge가 있다. TCL은 이 관계로 count value만 줄였지만 key는 row마다
8 byte를 유지했다. SDTL은 같은 overlap을 주소 navigation과 membership에 재사용한다.

BOSS 계열은 edge-BWT와 rank/select bitvector로 de Bruijn graph의 정확 navigation을
`4m+o(m)` bit에 표현하고, source label을 위한 dummy path를 더하면 주어진 k-mer label의
검색도 지원한다. weighted count는 별도 exact value stream이 필요하므로 TCL stream을 그대로
사용한다.

## 이번 oracle의 범위

실제 BOSS codec을 아직 만들지 않는다. 봉인된 TRUE/SHUFFLE/TOKEN LCC 장부만 읽고 다음을
정확히 센다.

1. live row의 양의 0/1 branch edge 수.
2. 그 edge가 도착하지만 live source row는 아닌 destination 수.
3. 원 edge로 들어오는 branch가 없는 live source 수.
4. source label을 복원하기 위한 binary prefix-trie dummy edge 수.
5. sink `$` edge까지 포함한 augmented edge/node 수.

정렬된 source key의 인접 XOR에 대해 `bit_length(xor)=64-LCP`이므로 prefix-trie edge 수는

```text
64 + sum_i bit_length(source[i-1] XOR source[i])
```

로 exact 계산한다.

## 보수적 저장 투영

```text
BOSS core        = ceil(4 * augmented_edges / 8) bytes
rank/select 여유 = 25% of BOSS core
node marker      = ceil(augmented_nodes / 8) bytes
value            = 이미 bit-exact 검증된 TCL value bytes
other            = order20 table + overflow/code metadata에서 raw key를 뺀 bytes
```

node marker는 실제 구현에서 생략 가능해도 전부 비용에 넣는다. 이 수치는 build 자격을 묻는
보수적 투영이지 실제 codec bytes나 latency 실측이 아니다.

## Gate

generic exact-codec build 자격은 모두 만족해야 한다.

1. 세 arm 모두 destination/source/duplicate accounting invariant가 맞는다.
2. `augmented_edges / original_edges <= 4.0`.
3. projected total bytes가 현재 TCL total의 `<=0.50x`.
4. projected topology bytes가 raw uint64 key bytes의 `<=0.50x`.

GLIM 고유 승격에는 추가로 TRUE의 projected topology bits/live-row가 SHUFFLE과 TOKEN보다
각각 최소 `0.03 bit/row` 작아야 한다. 이것이 실패하면 SDTL은 generic binary-stream exact
storage backend일 뿐 GLIM-P나 의미학습기로 부르지 않는다.

## 여섯 메커니즘과 주장 경계

```text
State       = BOSS navigation topology + TCL exact counts + order20 + GLIM grammar
Write       = LCC와 같은 raw order64 successor count; 봉인 때 graph compile
Compose     = segment boundary 63 events replay 후 graph union/count sum
Read        = raw 64-bit query를 BOSS label search하고 exact count를 rank로 선택
Credit      = LCC local count likelihood; 변경 없음
LegalOutput = canonical prefix-free GLIM grammar의 exact normalization
```

예측함수, BPC, 의미상태는 바뀌지 않는다. 이 oracle이 통과해야 실제 exact codec과 random-read
latency 검증을 열 수 있다. variable-order backoff를 붙이는 것은 봉인된 PPM/CTW 반복이므로 금지한다.

## 입력·산출물

- 입력: `GLIM4_LCC_{TRUE,SHUFFLE,TOKEN}_100M_PACKED_20260826.npz`
- TCL 근거: `GLIM4_A_TCL_100M_TRAIN_ONLY_RESULT_20260830.json`
- 코드: `GLIM4_A_SDTL_100M_TRAIN_ONLY_ORACLE.py`
- 결과: `GLIM4_A_SDTL_100M_TRAIN_ONLY_RESULT_20260830.json`

## 문헌

- Bowe et al. 2012, *Succinct de Bruijn Graphs*, DOI `10.1007/978-3-642-33122-0_18`.
- Boucher et al. 2015, *Variable-Order de Bruijn Graphs*, arXiv `1411.2718`.
- Pandey et al. 2017, *deBGR*, DOI `10.1093/bioinformatics/btx261`.

