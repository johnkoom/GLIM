# GLIM4-A SDTL prefix18 read TRUE 1M 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

## 성공·실패 원인 기반 가설

Cycle190은 native absolute p95 `2.3715us`를 달성했지만, 64회 rank 때문에 binary search 대비
`13.1072x`였다. 모든 query의 첫 18-bit interval은 같은 packed topology에서 완전히 결정되므로
`2^18`개의 `(start,end)` 조립표로 이를 저장하면 online rank가 64회에서 46회로 줄어든다.
관측 비용에 선형이면 예상 상대비는 `13.1072 * 46/64 = 9.421x`다.

## 고정 범위

- 기존 SDTL과 count는 불변
- prefix 길이: 18 고정, 재탐색 금지
- sidecar: int32 start/end 두 배열, 이론 payload `2,097,152 B`
- query: 새 seed `418806`, live/absent 각 32,768, 9회 native batch
- CPU only

## 생존 gate

1. query membership과 모든 live count exact
2. p95 `<=10 us/query`
3. 동일 native binary search p95의 `<=10x`
4. base+sidecar deployed bytes `<=0.70x` 기존 장부
5. base+sidecar address bytes `<=0.50x` raw key
6. base manifest SHA-256 불변

실패하면 prefix-table 인접 길이 재탐색 없이 `KILL_PREFIX_INTERVAL_TABLE_FAMILY`다.

## 주장 한계

exact generic ledger read 최적화이며 prediction/BPC와 GLIM 고유성 주장이 아니다.
