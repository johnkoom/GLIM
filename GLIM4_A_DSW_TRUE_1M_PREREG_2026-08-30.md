# GLIM4-A Direct Sorted Writer TRUE 1M 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

## 중복 감사

기존 LCC/ELCC Write는 고정크기 open-address hash이고 충돌 한도를 넘은 사건을 drop한다. SDTL은
그 결과를 사후 변환한다. 저장소의 과거 외부정렬·radix·direct-SBWT 학습 산출물을 검색했으나
`(context64,next-bit)` 정렬집계로 정확 장부를 직접 작성한 계열은 없었다.

## 성공원인 기반 가설

SDTL 성공원인은 64-bit context들이 독립 파라미터가 아니라 겹치는 stream 사건이라는 점이다.
Write도 같은 사건열을 직접 정렬·run aggregate하면 dense hash의 빈 slot과 collision drop 없이
SDTL-compatible exact count ledger를 만들 수 있다.

## 고정 1M smoke

- TRUE canonical GLIM, train chars `1,000,000`, seed `714101`, 동일 frozen cache
- 모든 bit 이후 `(rolling64,next bit)`를 한 번 emit
- uint64 key quicksort 한 번, run-length zero/one 집계, count=1 row exact 삭제
- order20/global count도 같은 single pass에서 작성
- GPU/벡터 임베딩/teacher/quality 튜닝 0

## 생존 gate

1. long event 수와 집계 count 총합이 `train_bits-64`로 exact 보존
2. dropped event `0`
3. 기존 hash가 설명한 live counts + dead singleton + reported drop과 direct 전체 사건 수가 exact 일치
4. direct live key strictly sorted unique, 모든 total `>=2`, overflow sidecar full count exact
5. order20/global counts가 기존 ELCC TRUE 1M과 exact 일치
6. 기존 hash live key가 direct live set에 전부 존재하고 direct count가 component-wise 작아지지 않음
7. observed peak RSS `<=2 GiB`, elapsed `<=5분`

통과하면 동일 direct source를 SDTL로 변환한다. 실패하면 sort kind/chunk/order를 결과 뒤 바꾸지 않고
현재 in-memory writer를 봉인한다. 이 실험은 Write 정확성/효율이며 BPC·의미학습 성공 주장이 아니다.
