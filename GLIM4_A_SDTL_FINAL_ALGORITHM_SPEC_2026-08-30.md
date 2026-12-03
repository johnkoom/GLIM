# GLIM4-A/SDTL 최종 알고리즘 명세

날짜: 2026-08-30  
상태: `STORAGE_READ_SCALE_PASS_1M_10M_50M_100M`

## 핵심

GLIM 문자 codeword를 그대로 이어 붙인 bitstream에서 64-bit history와 다음 bit count를 학습한다.
history key들을 독립 uint64 배열로 보관하지 않고, 서로 63-bit를 공유하는 binary de Bruijn
topology의 Matrix-SBWT로 저장한다. mutable count mode는 4/8/16/32-bit TVC를 쓰고, frozen deployment
mode는 동일 KT posterior의 기약분수를 RPPER block-rANS palette로 저장한다. 첫 18-bit interval을
조립표로 저장해 online address read를 46회 rank로 줄인다.

## 여섯 메커니즘

- `State`: padded Matrix-SBWT X0/X1/live + TVC count 또는 frozen RPPER posterior + order20 backoff + prefix18 interval.
- `Write`: rolling 64-bit context의 관측 next bit count를 더하고 count=1 dead row를 exact 삭제한 뒤 topology와 value를 분리한다.
- `Compose`: 부분 count를 key별 합하고 chunk 경계 최대 63-bit 사건을 재생한 뒤 동일 topology를 재구축한다.
- `Read`: prefix18 interval에서 시작해 남은 46 bit rank 뒤 TVC count 또는 RPPER exact KT posterior를 읽고,
  miss면 order20으로 backoff한다.
- `Credit`: 관측 next bit의 smoothed local count log-likelihood.
- `LegalOutput`: canonical GLIM prefix-free trie에서 합법 terminal mass만 exact 정규화한다.

## actual scale

| train | live rows | 기존 장부 | SDTL+prefix18 | 비율 | address/raw-key | native p95 | binary 대비 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1M | 2,273,994 | 35.69MB | 21.41MB | 59.97% | 21.43% | 1.498us | 7.906x |
| 10M | 11,395,788 | 145.16MB | 65.68MB | 45.24% | 12.81% | 1.617us | 5.239x |
| 50M | 28,502,323 | 350.44MB | 144.05MB | 41.11% | 9.49% | 1.947us | 4.843x |
| 100M | 41,313,682 | 504.18MB | 78.16MB** | 15.50% | 9.55% | 6.533us** | 미측정** |

모든 scale에서 저장 후 live key 전수 exact를 확인했다. 50M/100M overflow도 전수 full-count exact다.
기존 TVC 100M full address+count read는 p95 `2.541us`였다. `**` SDTL-order RPPER는 live/absent
65,536 mixed query에서 exact address+posterior p95 `6.533us`다. 마지막 열의 binary-search 상대비는
같은 posterior codec을 붙인 binary 기준을 측정하지 않아 미확인이다.

## 한계

SDTL은 주소와 count의 exact 공학 backend다. LCC prediction function 자체를 개선하지 않고,
TRUE/SHUFFLE/TOKEN 중 TRUE만 더 압축되는 canonical ownership도 실패했다. 따라서 GLIM 고유
의미 알고리즘이나 Transformer 승리 판정은 아니다. 다음 공학 과제는 dense hash 없는 direct
sort/aggregate Write이고, 연구 과제는 ledger 밖의 새 residual prediction law다.

## direct Write 후속

DSW는 TRUE 1M에서 long 사건 `20,535,201`개를 drop 0으로 보존하고 hash drop 2,553건을 회수해
SDTL과 exact 연결됐다. 다만 split-rail scale 구현은 결과 배열 동치와 4.38초를 달성했어도 peak
RSS 824.4MB로 사전 0.60GiB gate를 실패했다. 따라서 direct Write는 1M proof까지만 인정하며
10M scalable-memory 완료로 쓰지 않는다.

## 100M value codec

TVC는 count를 4/8/16/32-bit class로 나누고 2-bit tag와 512-row cumulative rank로 random access한다.
100M fixed count 165.26MB를 65.36MB로 줄였고, SDTL+prefix18 전체는 105.33MB로 원 장부의
20.89%다. 41,313,682 count pair를 재로딩 후 전수 exact 복원했다.

RPPER frozen mode는 서로 다른 count pair가 같은 KT probability를 내는 경우를 기약분수 palette로 합친다.
251,238개 palette를 512-row block rANS로 저장해 value를 `38.19MB`, 전체를 `78.16MB`로 줄였다.
전 row posterior와 8,192 random numerator/denominator를 exact 검증했다. count pair 자체는 보존하지 않으므로
online update는 delta count에 쓰고 offline rebuild해야 한다. SDTL colex-order artifact에서 전 row exact와
65,536 mixed address query를 통과해 통합 배포 PASS가 확인됐다.
