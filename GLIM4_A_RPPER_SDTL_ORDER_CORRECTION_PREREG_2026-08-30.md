# GLIM4-A RPPER SDTL-order wiring correction 사전등록

날짜: 2026-08-30  
상태: correction 실행 전 고정

첫 RPPER artifact는 source `keys.npy` 정렬 순서의 count row를 압축했다. value codec의 크기와 exact
roundtrip은 유효하지만 SDTL `Read`가 반환하는 value index는 colex order라 직접 결합할 수 없다.

가설·codec을 바꾸지 않고 source만 봉인된
`GLIM4_A_SDTL_MATRIX_SBWT_TRUE_100M_20260830/{zero16,one16,overflow_*}`로 교정한다.
block512, scale20, common65535, escape, 모든 packing/gate는 원 RPPER와 동일하다.

교정 artifact에서 전 row posterior exact와 `<=40MB` value, `<=80MB` combined를 다시 통과한 뒤에만
SDTL address→RPPER posterior 통합 검증을 연다. 실패 시 원 결과는 standalone value-codec 성공으로만 남기고
통합 PASS를 철회한다.
