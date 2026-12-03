# GLIM4-A SDTL→RPPER TRUE 100M 통합검증 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

SDTL colex-order RPPER artifact가 standalone 전수 exact를 통과했다. 마지막 gate는 실제 64-bit key를
prefix18+46 rank로 찾은 value index가 RPPER의 exact KT rational을 돌려주는지다.

고정 query는 seed 418811, live 32,768개(overflow 382개 강제 포함)+absent 32,768개다. expected는 원
ELCC sorted key/count에서 직접 계산한다. warm 뒤 65,536 query batch를 9회 측정한다.

gate:

- live/absent membership 전부 exact
- 32,768 live reduced numerator/denominator 전부 source와 exact
- RPPER source manifest가 SDTL base manifest와 exact 연결
- end-to-end address+posterior p95 `<=15us/query`

실패 시 block·prefix·query mix·threshold를 바꾸지 않는다.
