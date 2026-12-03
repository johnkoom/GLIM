# GLIM4-A RPPER posterior row-read 추가검증 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

RPPER 본 실행의 p95 `9.076us`는 block rANS에서 palette rank를 얻는 데까지 측정했다. 사전등록의
`full posterior row read`를 엄밀히 닫기 위해 같은 seed 714101, 8,192 random row, 9회에서 rank decode 뒤
packed 40-bit palette의 numerator/denominator 반환까지 같은 timer 안에 포함한다.

gate는 source count에서 직접 계산한 기약 KT rational과 8,192개 전부 exact, p95 `<=75us`다. codec·block·
model·query를 바꾸지 않으며 address lookup 속도 주장에는 사용하지 않는다.
