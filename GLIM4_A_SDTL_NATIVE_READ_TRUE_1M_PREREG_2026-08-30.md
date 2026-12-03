# GLIM4-A SDTL native read TRUE 1M 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

## 성공원인 기반 가설

Matrix-SBWT TRUE 1M은 exactness와 bytes gate를 통과했지만 Python scalar p95가 binary search보다
31.08배 느렸다. 주소당 연산은 고정 64회의 rank이고 format 자체의 동적 탐색은 없다. 따라서
동일 packed format을 LLVM native loop로 실행하면 interpreter overhead가 제거되어 batch lookup이
실용 범위에 들어온다는 가설을 검증한다.

## 고정 범위

- 입력: `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_20260830`
- 비교: 동일 CPU, 동일 query batch의 Numba Matrix-SBWT와 Numba sorted-key binary search
- query: seed `418805`, live `32,768` + absent `32,768`, 고정 shuffle
- warm-up 뒤 9회 batch 측정
- 장부 파일, bit law, count, prediction function은 변경하지 않는다.

## 생존 gate

1. live/absent membership 전수 exact
2. 모든 live query의 zero/one count exact
3. 9회 batch p95 `<= 10 us/query`
4. Matrix-SBWT batch p95 `<= 10x` native binary-search p95
5. 측정 전후 manifest SHA-256 불변

하나라도 실패하면 `KILL_CURRENT_NATIVE_READ_PATH`다. gate 변경, query 축소, 결과 후 튜닝은 금지한다.

## 주장 한계

CPU read-path smoke일 뿐이며 BPC, GLIM 고유성, 10M/50M 확장, end-to-end 생성속도를 주장하지 않는다.
