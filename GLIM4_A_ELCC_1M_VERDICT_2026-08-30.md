# GLIM4-A / ELCC 1M 판정

날짜: 2026-08-30  
판정: `KILL_GLIM4_A_ELCC_STAGE`

## 고정 실험

- 현재 100M frozen-vocab cache의 앞 1,000,000글자를 학습했다.
- TRUE / frequency-matched SHUFFLE / TOKEN은 같은 표 크기와 같은 평가 위치를 사용했다.
- 외부 모델·가중치·임베딩·teacher와 GPU는 사용하지 않았다.
- 코드 SHA-256: `1fdba4ae35bdf898adf9a79cf17161a5a0bba8bf13578569f73a3c8a0cd0b3ba`
- 사전등록 SHA-256: `64f9c21ebdc150a5db0b43bd2bb4e10bfd11bb5146d0f95c8f137e23f05c9212`
- 결과 SHA-256: `3d4a420740c57d040832dd385d27ff66ebf3f744e69320789c6f07ed03669e12`

## 결과

| arm | projected BPC | 배포 장부 bytes |
|---|---:|---:|
| TRUE | 4.788095877 | 35,694,345 |
| SHUFFLE | 4.997226090 | 36,255,849 |
| TOKEN | 4.839873940 | 35,786,409 |

- SHUFFLE - TRUE: `+0.209130 BPC`, CI95 `[+0.091705,+0.325681]` — 통과.
- TOKEN - TRUE: `+0.051778 BPC`, CI95 `[-0.060246,+0.164356]` — 실패.
- mmap/완전적재 결과 오차는 모두 `0`이었다.
- TRUE mmap p95 / 완전적재 p95는 `1.0350x`로 2배 제한 안쪽이었다.
- 장부 생성 시 hash drop rate는 `0.0001243`이었다.
- Windows peak working-set 계측값은 `null`로 남아 RAM 수치는 미확인이다.

## 해석

글림 구조는 무작위 셔플보다 분명히 유효했다. 그러나 TOKEN 대조군과의 우위가 1M 표본에서
안정적이라고 증명되지 않았다. 따라서 고정 64-bit 빈도 장부 A를 10M/50M/100M으로 그대로
확장하거나 table 크기·문턱을 튜닝하지 않는다.

이번 실패는 장부 일반의 실패가 아니다. 실패한 것은 `고정 64-bit context -> next-bit count`를
독립 예측기로 쓰는 단일 구조다. 후속 후보는 성공했던 두 원인을 동시에 보존해야 한다.

1. LCC의 정확 문맥 기억과 합법 GLIM 출력.
2. GLIM55D의 서로 다른 자산을 숨은 상태에 섞지 않고 최종 출력에서 결합한 원리.

장부를 학습기 내부에 단순 가산하는 GLIM55B/55C/60A 계열과 Transformer body surprise
residual(GLIM3-640), 부분주소 장부(GLIM3-659~662)는 봉인된 실패축으로 취급한다.

## 다음 제약

- 장부는 예외·증거 기억, 학습기는 공유 규칙 일반화를 담당한다.
- 둘은 GLIM 합법 출력 확률에서 독립 결합하며 hidden-vector feedback을 금지한다.
- TRUE/SHUFFLE/TOKEN 소유권과 장부 없는 학습기 대비 순증가를 동시에 증명해야 한다.
- 새 `State/Write/Compose/Read/Credit/LegalOutput`이 나오기 전 코드를 만들지 않는다.

