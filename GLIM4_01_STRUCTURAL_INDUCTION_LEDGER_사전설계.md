# GLIM4-01 Structural Induction Ledger 사전설계

## 목적

최근 64-bit 엔진은 고정한다. 최근 64글자 안에서 현재 두 글자와 초·중·종 구조가
부분적으로 같은 과거 위치만 직접주소로 찾고, 그 위치의 다음 글림 실행어를 투표시킨다.
학습 말뭉치 전체를 XNOR top-k 검색하지 않으며 완전한 두 글자 일치는 제외한다.

## 기존 실패축과 차이

- global `[현재, 이전 XOR 현재]` nearest-neighbor memory가 아니다.
- 128/256-bit 연속 접미사를 새 exact key로 저장하지 않는다.
- 고정 lag 숲, analogical XOR transport, vector embedding, attention을 사용하지 않는다.
- 상태는 최근 64개 문자와 초·중·종 부분주소의 causal inverted lookup뿐이다.

## 주소

현재 두 글자와 과거 두 글자 사이에서 다음 일곱 부분주소를 독립 조회한다.

1. 현재 글자 초성
2. 현재 글자 중성
3. 현재 글자 종성
4. 이전 종성 + 현재 초성 경계
5. 이전 중성 + 현재 중성 흐름
6. 현재 초성 + 중성
7. 현재 중성 + 종성

각 주소는 자신의 일치 위치에 총 투표량 1을 균등 배분한다. 여러 주소가 같은 과거 위치를
가리키면 투표가 합쳐진다. 값은 그 위치 다음 문자의 GLIM code/length 쌍이다.

## 대조와 게이트

- TRUE, 빈도대 SHUFFLE, 전역 TOKEN에 동일한 64글자·7주소·조회량을 적용한다.
- 완전한 두 글자 일치는 모든 arm에서 제외한다.
- calibration에서 각 arm에 동일 alpha grid를 독립 제공한다.
- test에서 exact bigram 대비 `>=0.05 BPC`, CI95 양수.
- TRUE가 SHUFFLE보다 `>=0.02`, TOKEN보다 `>=0.05 BPC`, 두 CI95 양수.
- 통과 전 모델 제작·100M 실행·GLIM4-02 승격 금지.

이 판은 고성능 완성 판정이 아니라 기존 실패축과 다른 장거리 선택 원리가 존재하는지 보는
알고리즘 생존 게이트다.
