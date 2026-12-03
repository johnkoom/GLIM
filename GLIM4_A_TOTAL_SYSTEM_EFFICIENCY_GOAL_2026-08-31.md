# GLIM4-A 총시스템 효율 GOAL

날짜: 2026-08-31  
상태: `USER_APPROVED_GOAL__ACTIVE`

## 사용자 전환

대규모 장부를 허용하되 GLIM bit의 구조를 사용해 효율적으로 저장·학습·조회하고, 작은 학습 파라미터와
직접 실행으로 Transformer보다 총용량·속도·전력을 개선하는 방향으로 전환한다.

## 목표

GLIM4-A를 대규모 GLIM bit 구조장부 기반의 소형 비벡터 언어모델로 완성한다.

1. canonical 문자→비트 실행과 prefix-free 합법 출력을 끝까지 보존한다.
2. drop-free 분산 합성형 exact Writer를 완성한다.
3. 장부·색인·컴파일러·필수 런타임 버퍼를 포함한 총 배포용량을 센다.
4. 동일 held-out·장치의 BPC, 장문맥, end-to-end chars/s, joule/character를 T64와 비교한다.
5. 1M 반증 관문 통과 뒤에만 10M→50M→100M으로 확대한다.

## 반드시 지킬 것

- 파라미터만 세지 않고 장부 포함 총시스템 비용을 센다.
- DSRW/BSEW의 rail·shard·sort·threshold 수리판을 재실행하지 않는다.
- 분산 합성 결과는 single-pass exact DSW와 byte-identical해야 한다.
- count=1 row는 전역 합성 전에 삭제하지 않는다.
- order64/order20의 모든 chunk 경계 사건을 exact 재생한다.
- BPC·장문맥·속도·메모리·전력을 서로 대체 증거로 쓰지 않는다.
- 외부 pretrained model, weight, embedding, teacher를 사용하지 않는다.

## 이번에 허가된 범위

- DCL의 종이 설계, 합성 증명, 중복 감사, 1M 사전등록
- 코드·CPU/GPU 실행은 사전등록 공개 뒤 별도 명시 승인 필요

## 성공 정의

최종 승리는 다음의 Pareto 비교로만 판정한다.

```text
total deployed bytes
  = parameter/checkpoint
  + exact ledger
  + address/rank/select index
  + backoff/compiler table
  + mandatory runtime buffer
```

- 품질: 같은 held-out의 BPC와 장문맥 평가
- 저장: 위 총 배포용량
- 속도: 합법 문자확률 또는 생성의 end-to-end chars/s
- 전력: 같은 장치의 joule/character

GLIM4-A가 한 축을 개선하면서 다른 축을 악화했다면 전체 승리라고 부르지 않는다.

