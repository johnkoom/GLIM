# B47 source-query 공유계수 자연 잔여 CPU 결과

2026-10-01 · **NO_GAIN_IN_SCOPE / 독립 AUDIT PASS**. goal활성.

LM경로: canonical source와 currentquery frame → 문맥에 따라 뒤집히는 공유계수 → 계수/규칙 중복 감소 → 전체품질/총비용. 이번은 원래 RECENT 위에서 같은좌표 맞음/다름으로 묶은 규칙이 자연 SELECT의 증거로 비용을 넘는지 검사했다.

## 전수 결과

원래 innerFIT51문서67,390active / SELECT14문서17,785active, 동일 부모/16Fork를 사용했다. source FIRST/LAST/INNER2와 query FIRST/LAST의 같은좌표를 읽는다. 모두 FIT계수, 단일/최대2Fork의 **전수**정확SELECTgain이며 shortlist 없음. 9모델 합계164,669적격규칙 전부미선택이다. 서로 겹치는조건/출력사건을 포함하므로 독립관계164,669개가 아니다.

| 모델 | 등록predicate | 적격 single / joint | 최고 net규칙의 gain / cost bit | 결과 |
|---|---:|---:|---:|---|
| ROOT | 1 | 16 / 120 | 3.867986 / 28.625209 | 미선택 |
| SOURCE_FREE2 | 348 | 2,938 / 19,752 | 15.692192 / 38.653115 | 미선택 |
| QUERY_FREE2 | 116 | 968 / 6,371 | 10.313282 / 37.068153 | 미선택 |
| CURRENT | 348 | 1,247 / 6,085 | 9.045022 / 37.068153 | 미선택 |
| TRUE | 696 | 2,509 / 12,263 | 9.045022 / 38.068153 | 미선택 |
| SHUFFLE | 696 | 4,257 / 22,212 | 6.987553 / 38.068153 | 미선택 |
| TOKEN | 696 | 9,412 / 60,313 | 6.573945 / 38.068153 | 미선택 |
| JAMO | 816 | 275 / 1,159 | 10.727444 / 38.297635 | 미선택 |
| TRUE_FREE4 | 696 | 2,509 / 12,263 | 13.062948 / 52.523437 | 미선택 |

TRUE 최고는 B.LAST21 × U.FIRST21 / query1의 **9.045022bit < 38.068153bit**였다. CURRENT 동일입력의같은예측이며 registry주소비용은1bit작다. TRUE_FREE4 최고는다른predicate B.INNER2 49 × U.LAST49 / query6로 **13.062948bit < 52.523437bit**다. 이 두최고값을동일predicate의효율비교라고하지않는다. 동일predicate/지원조건별1계수vs4계수의모든배열은아카이브에있다. 전체codec모델채택/원문BPC수정없고CAL/DEV재평가없음.

SOURCE/QUERY/FREE4도미선택. source/query/phi양쪽512지원과presentcell512문턱, missing source기권, emptyquery경계0, 같은주소header1회과금, programtype와출력subset/전체계수cost를고정했다. B42비용과동일식이라고하지않는다.부모는원래FIT관측을포함하므로독립teacher가아니다.

## 검산과 비용

독립 Counter부모/문자열source/query/접두부원문slice, q*2+s별도group주소, observed−prediction G / Σb−Σb² H, 모든N/G/H/계수/지원/SELECT gain/단일공동score/선택을검산했다. CURRENT348조건의TRUE중복값일치, 원래MODEL/RESULT불변도PASS다.

smoke0.379327+main39.216582+audit43.774041=**83.369950초/120초**, peak276,799,488byte/512MiB. 공통codec2,280,263B, 기존부모archive5,633,062B/조회tablearray3,573,360B, prefixarchive617,406B, 관계배열11,271,240B, 최대입력view배열46,846,250B, 전수scanarchive16,749,360B다. canonical wordpackedpayload559,925B/prefixpacked729,808B이며 실제host메모리와같다고하지않는다. 이후효율평가에서는변환/기존색인/hostobject/장부/출력까지포함해야한다.

## 판정과 다음 질문

맞음: sharedsigned계수는자연문서에서계산가능하고허용전체규칙을실제로비교했다. 틀림: same-coordinate XOR만주면문맥반전을설명해자연이득을낸다는이번가설. 제한은현자료·부모·registry·FIT추정·계수box·비용이다. 글림전체의불가능성이나계수공유전체의불가능성아니다.

다음 B48은동일고정TRUEfamily에답을본SELECT최적계수의이득상한을계산해,현재FIT계수추정실패와조건식의설명력부족을구분한다. oracle결과를학습성능/독립확인으로채택하지않는다.

| 순차 단계 | 달성율 | 상태 |
|---|---:|---|
| ① 비트 입출력 | 100% (4/4) | 완료 |
| ② 관계 학습·선택 | 83% (5/6) | 현재 |
| ③ 통합 알고리즘 | 0% | 대기 |
| ④ 구조·연산 이점 | 0% | 대기 |
| ⑤ 일반 예측·확장성 | 0% | 대기 |
| ⑥ Transformer 초과 | 0% | 대기 |

목표완성도0%. checklist달성율이며성공확률아니다. 증거 `_glim_source_query_natural_b47_20261001/CONTRACT.md`, LOCK, RESULT, AUDIT, PREFIXES, SCAN, WATCH.
