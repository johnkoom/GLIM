# GLIM4-01 Canonical-Gated Alignment Wave 사전설계

편집파동은 10M에서 `+0.086423 BPC`였지만 거의 모든 위치가 활성화되고 TOKEN이
`0.019071 BPC` 더 좋아 탈락했다. 원인은 파동이 GLIM 구조를 고르는 장치가 아니라
범용 반복복사 상태로 포화된 것이다.

새 파동은 최근 두 글자의 초·중·종 coarse GLIM 부분주소로 매 시점의 offset을 먼저
검문한다. `이전 종성+현재 초성`, `모음 흐름`, `현재 초성+중성`, `현재 중성+종성` 중
하나 이상이 같은 offset만 상태를 이어 간다. 완전히 같은 두 글자 문맥은 제외한다.
통과한 offset 안에서만 phase/raw-bit 일치 `+2`, phase 일치·raw 차이 `+0`, phase 차이
`-2`, offset 한 칸 이동 `-1`의 정수 파동을 유지한다. 예측은 최소 점수 12인 hard top-4
후속 비트 투표다. 주소 비교와 상태는 equality, shift, add/subtract, max, top-k뿐이다.

- base train 10M, order64 table `2^25`, 최근 2,048bit, 최소거리 64bit.
- calibration `val[1,000,000:1,002,500]`, test `val[1,002,500:1,012,500]`.
- TRUE/SHUFFLE/TOKEN은 같은 codeword 멀티셋, 상태량, 조회량, alpha를 쓴다.
- 통과: TRUE gain `>=0.05 BPC`, gain이 SHUFFLE보다 `>=0.01`, TOKEN보다 `>=0.02`,
  canonical gate와 exact-pair 제외가 실제 활성, controls moved/pair multiset/finite 통과.
- 통과하면 더 큰 독립 test 뒤 40M을 연다. 실패하면 점수·문턱 숫자 튜닝을 반복하지 않는다.

