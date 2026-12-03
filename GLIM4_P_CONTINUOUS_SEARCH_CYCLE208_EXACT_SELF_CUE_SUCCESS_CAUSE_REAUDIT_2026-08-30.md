# GLIM4-P 연속탐색 Cycle 208 — Exact Self-Cue 성공원인 재감사

날짜: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__EXACT_SELF_CUE_RECALL_IS_STRONG_BUT_GENERIC`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

- 미해결 병목: raw GLIM occurrence가 source-side Write와 target-side query에 공동 주소를 스스로 만드는가.
- 직접 검사: 과거 exact address, turn address, repeated-span pointer, partial GLIM pointer의 실제 대조 결과.
- 우회 방지: retrieval 총이득을 GLIM 소유권으로 합산하지 않고 TRUE−SHUFFLE/TOKEN 증분만 본다.

## 성공 사례의 인과 원인

### 121B — trigger-only exact address

정답주소를 discrete output socket에 주면 oracle은 `100%`, 실제 aligned selector는 `27.6042%`, base는
`0%`였다. 이 성공은 soft logit보다 exact discrete 방출이 안정적이라는 증거다. 그러나 selector가 이미 고른
주소를 출력한 것이므로 address birth 증거는 아니다.

### 144 — turn-addressed event

문서·발화차례·화자·역할 주소가 주어졌을 때 aligned accuracy `100%`, shifted turn과 deranged speaker는
각각 `0%`였다. address/content 분리와 exact selective Read는 확인됐다. 단, 주소는 과제에서 명시했다.

### 611 — exact chunk memory

exact GLIM 5-gram은 독립 확률모델로 살아남았다. 후속 616에서 GLIM58 Hamming similarity memory는
SHUFFLE과 같았고 exact address만 살아남았다. 즉 literal equality는 강하고 bit distance를 semantic cue로
쓰는 것은 실패했다.

### GLIM4-01 Structural Episode Pointer

말뭉치에서 직전 GLIM 경로가 재등장한 위치를 찾아 phrase를 따라가는 pointer는 TRUE base를
`4.343205 -> 4.211289 BPC`, 즉 `+0.131916` 개선했다. 그러나 gain은 SHUFFLE `+0.129662`, TOKEN
`+0.130087`였고 TRUE 고유 gain margin은 `+0.002254/+0.001829`뿐이었다.

canonical 후보를 하나로 제한한 수리판도 TRUE gain `+0.086761`, canonical 추가분 `+0.006292`였으며
SHUFFLE/TOKEN 대비 gain margin은 `+0.002523/-0.001409`였다.

## 귀납 결론

```text
명시 exact cue -> 정확 selective Read와 방출: 확인
surface span 재등장 -> 강한 generic continuation cache: 확인
GLIM partial form -> matched control을 이기는 nonlocal cue: 미확인
GLIM Hamming/bit distance -> semantic address: 반증
```

따라서 Cycle207의 target cue를 `같은 literal GLIM span의 재등장`으로 채우면 작동은 하지만 새로운
GLIM-P가 아니다. fixed-vocabulary full code는 token ID equality와 전단사이고, partial canonical rail의
고유 증분은 현재 관문 `>=0.03 BPC`보다 한 자릿수 작다.

## 여섯 메커니즘

```text
State:       bounded raw bit ring + exact/canonical posting/pointer rows
Write:       observed GLIM path와 source position 저장
Compose:     posting union 또는 pointer-cache merge
Read:        exact/partial path equality로 과거 follower 선택
Credit:      immediate follower next-bit NLL
LegalOutput: 기존 GLIM-C legal branch mixture
```

여섯 칸은 구현 가능하지만 상태 불변량이 generic exact cache다. GLIM 고유 relation birth가 아니다.

## 다음 비동형 조건

다음 후보는 literal 재등장 없이 source cue를 target cue로 운반해야 한다. 명시 position/turn, Hamming
similarity, posting/pointer, partial-suffix bucket, 후보 전수열거 중 하나로 환원되면 탈락한다.

## 내부 근거

- `GLIM_001_600_귀납총분석_2026-08-15.md`
- `GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_45M.json`
- `GLIM3_616_GLIM_PATTERN_COMPLETION_MEMORY.json`
- `GLIM4_01_STRUCTURAL_EPISODE_POINTER_10M.json`
- `GLIM4_01_MINIMUM_DESCRIPTION_EPISODE_POINTER_10M.json`
