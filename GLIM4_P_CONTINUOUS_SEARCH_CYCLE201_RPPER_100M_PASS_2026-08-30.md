# GLIM4-P 연속탐색 Cycle 201 — RPPER exact posterior codec 100M

날짜: 2026-08-30  
판정: `STANDALONE_PASS__SUPERSEDED_BY_CYCLE202_INTEGRATION_PASS`

RPP tier 실패의 원인이 posterior palette 부재가 아니라 fixed tag overhead임을 보존해 block rANS로
분리했다. 4,131만 row의 exact KT posterior를 전수 복원하면서 value `65.36MB -> 38.19MB`,
SDTL+prefix 전체 `105.33MB -> 78.16MB`를 달성했다. 원 504.18MB 장부의 15.50%다.

모든 standalone locked gate를 통과했다. 첫 artifact의 source-key order 문제는 Cycle202에서 동일 codec을
SDTL colex order로 재구축하고 address→posterior를 직접 검증해 해소했다. prediction 함수·BPC·semantic
relation law는 불변이다.
