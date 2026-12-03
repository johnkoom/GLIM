# GLIM4-02 BITPS 실험 후 전체역사 감사

작성일: 2026-08-28  
판정: `MECHANISM_FAIL__PREFIX_MOVED_BUT_BINDING_WAS_NOT_USED__CLOSE_LINEAR_SUPERPOSITION_BRANCH_MEMORY`

## 결과

| 항목 | 값 | 판정 |
|---|---:|---|
| 순차-Compose 최대오차 | `1.95e-14` | 합성대수 PASS |
| prefix read 변화율 | `0.9910` | 후보분기 read PASS |
| step0 -> final choice BPC | `0.989319 -> 0.880896` | 학습은 움직였으나 문턱 실패 |
| aligned bit accuracy | `0.675484` | 관계회상 실패 |
| aligned exact character | `0/512` | 실패 |
| address permute BPC | `0.882842` | aligned와 사실상 동일 |
| content permute BPC | `0.882857` | aligned와 사실상 동일 |
| query remove BPC | `0.882437` | aligned와 사실상 동일 |
| prefix constant BPC | `1.049882` | prefix 문법신호는 사용 |
| RESET BPC | `1.000000` | 기억 없는 기준 |

legal mass error `3.00e-8`은 float32 누적오차로 등록선 `1e-8`을 조금 넘었다. 그러나 핵심
실패는 이것이 아니다. 정밀도만 바꿔도 주소·내용 절제가 그대로라 판정은 변하지 않는다.

## 근본 실패 원인

BITPS는 `z=prefix tensor address`를 값 bit별로 **더하기만** 했다. 외적 하나는 관계를
표현하지만, 여러 관계를 같은 고정 벡터에 합친 뒤에는 key가 충분히 분리되지 않으면 서로
간섭한다.

이번 판에서 한 episode의 6개 주소와 각 글자의 여러 prefix가 144차원 상태에 동시에
겹쳤다. 학습은 어려운 `cue -> value` 결합 대신 모든 episode에 공통인 GLIM prefix의 bit
빈도를 먼저 배웠다. 그 결과 prefix를 없애면 나빠졌지만 주소·내용·query를 바꿔도 거의
안 나빠졌다.

```text
prefix 문법은 읽음
주소-내용 관계는 읽지 않음
```

이는 optimizer 부족이 아니라 상태식의 식별성 부족이다. 정확 credit가 있어도 이미 합산된
관계에서 어느 write가 정답이었는지 복구하지 못한다. key 폭을 키워 거의 직교시키면 합성
copy는 살릴 수 있지만, 동시 관계 수만큼 용량을 늘리는 기존 associative-memory 해법으로
돌아간다. 새 압축 불변량이 아니다.

## 과거 성공·실패와 합친 판정

- `GTRS`는 명시적으로 분리된 주소축이라 합성 binding을 보존했다. BITPS는 그 축을 작은
  합산상태로 압축하는 순간 binding을 잃었다.
- `HCPI`의 자연 prefix 신호는 실제였다. 이번 결과도 prefix 사용은 재현했지만, 그것이
  관계기억을 자동으로 만드는 것은 아니었다.
- `CPTRM/GBSR`의 큰 이득 대부분이 generic recurrence였던 이유와 같다. relation tensor라는
  이름만으로 address-content 선택이 보장되지 않는다.
- `PCBR/CELC`처럼 운반 또는 변화는 있었지만 query 절제가 무너지지 않았다. 따라서 F3
  `binding/query 부재`와 F9 `credit로 잃은 state를 복구 못함`이 다시 재현됐다.

## 닫는 범위

다음은 재시험하지 않는다.

- joint width, decay, step, learning rate만 늘리는 BITPS.
- outer-product를 값별 벡터에 단순 합산하고 dot-product로 읽는 branch memory.
- legal mass만 고정해 같은 성능판을 다시 실행하는 것.

## 기본가설 갱신

`알려진 부품을 포함하면 무조건 기각`이라는 옛 기준을 완화한 것은 유지한다. 이번 실패는
새 인과배치도 검증할 가치가 있음을 보여줬지만, **prefix별 다른 read**만으로는 부족하다는
새 반례다.

다음 후보는 코드 전에 추가로 증명해야 한다.

```text
동시 관계 수가 늘어도 address-content 식별성이 왜 유지되는가?
```

구체적으로는 relation을 합산하기 전에 충돌을 제거하는 새 보존식, 또는 자연자료에서 관계가
작은 수의 재사용 가능한 법칙으로 줄어든다는 train-only 증거가 필요하다. 이 증거 없이
normalization, slot, 폭, sparsity를 붙이면 fast-weight/attention/table 재탕이다.

## 최종 판정

BITPS는 합성식과 후보분기 read는 만들었지만 사고기관의 핵심인 binding을 쓰지 못했다.
따라서 이 계열은 닫고 자연 LM으로 확대하지 않는다.

