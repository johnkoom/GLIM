# GLIM4-02 BITPS 단일 mechanism 봉인계약

작성일: 2026-08-28  
상태: `SEALED_BEFORE_CODE`

## 질문 하나

현재 GLIM 후보-prefix와 문맥주소의 tensor product를 값 bit별 관계상태에 쓰면, 무작위로
배치된 여러 `주소 -> 글자` 관계에서 현재 주소가 요구한 글자를 합법 GLIM 경로로 읽을 수
있고, 같은 상태의 prefix/address/content/query 절제는 실패하는가?

## 자료

- 실제 prefix-free GLIM legal code를 쓴다.
- cue pool과 value pool은 서로 겹치지 않는 한글 각 32자로 고정한다.
- 한 episode는 서로 다른 cue 6개와 value 6개를 무작위 일대일 대응시킨다.
- pair 순서와 query pair는 매 episode 무작위다.
- train/test seed와 mapping은 완전히 분리한다.
- target value는 cue와 독립 무작위이므로 glyph에서 정답 source를 역산할 수 없다.

## 모델

- cue 주소 `h`: cue의 GLIM `(phase,bit)` 흐름을 공유 Householder 작용자로 순차 실행한다.
- branch 상태 `r(p)`: 현재까지 실행된 value prefix를 별도 공유 Householder 작용자로 실행한다.
- 결합주소 `z=r(p) tensor h`.
- 관측 pair의 각 선택 bit `b`에서 `Cb += z`.
- query의 각 선택 branch에서 `score_b=Cb^T z`를 next-bit NLL로 학습한다.
- 학습대상은 공유 작용자와 read metric이며 별도 주소·role 정답은 주지 않는다.

## 사전고정

- seed `402_828_01`
- cue/value pool 각 32
- pairs per episode `6`
- train episodes `2,048`, test episodes `512`
- address width `12`, prefix width `12`
- batch `64`, steps `300`
- optimizer `AdamW`, learning rate `2e-3`
- 한 번만 실행하며 폭·step·LR 재탐색 금지

## 필수 감사

1. 순차 update와 임의 split 삼각 Compose 최대오차 `<=1e-9`.
2. legal leaf probability mass error `<=1e-8`.
3. optimizer steps `300`, 유한 gradient, 마지막 test NLL이 step0보다 `>=0.20 bit/choice` 개선.
4. aligned test exact-character accuracy `>=0.90`.
5. `ADDRESS_PERMUTE`, `CONTENT_PERMUTE`, `PREFIX_CONSTANT`, `QUERY_REMOVE`, `RESET` 각각
   aligned보다 exact-character accuracy가 `>=0.50` 낮다.
6. 서로 다른 합법 prefix의 read score가 실제로 달라지는 비율 `>=0.90`.
7. train/test episode SHA가 다르고 target-cue 독립성 감사가 통과한다.

모두 통과해야 mechanism만 인정한다. 자연어 성능, GLIM 소유권, Transformer 우위는 이 판의
주장이 아니다. 실패하면 BITPS를 닫고 노브를 바꾸지 않는다.

