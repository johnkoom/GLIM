# GLIM4-01 DHBA component-pair 전체 실패사 종합판정

작성일: 2026-08-26  
판정: `KILL_DHBA_COMPONENT_PAIR__MONOTONE_UNION_IS_NOT_DEFERRED_SELECTION`

## 단일 실험 결과

| 항목 | 결과 | 판정 |
|---|---:|---|
| scalar/packed state·vote·probability mismatch | `0 / 0 / 0` | PASS |
| legal mass 최대오차 | `2.89e-15` | PASS |
| TRUE / SHUFFLE / TOKEN legal BPC | `8.670233 / 9.290753 / 10.693057` | ownership PASS |
| SHUFFLE-TRUE | `+0.620520`, CI95 `[+0.593594,+0.647445]` | PASS |
| TOKEN-TRUE | `+2.022824`, CI95 `[+1.995947,+2.049701]` | PASS |
| order64 legal BPC | `5.338653` | 기준 |
| TRUE-order64 | **`+3.331580 BPC`** | KILL |
| 같은 split full-character bigram BPC | `5.209780` | 사후 원인분해 기준 |
| TRUE-full-character bigram | **`+3.460453 BPC`** | local joint KILL |
| persistence 파괴-TRUE | **`-0.065974`**, CI95 `[-0.070129,-0.061820]` | KILL |
| TRUE node / model | `204 / 18,294 bytes` | 크기 PASS |

규칙 136개는 GLIM component 배열의 소유신호를 강하게 잡았다. 그러나 장기 union을 없앤
직전글자 대조가 TRUE보다 `0.065974 BPC` 더 좋았다. 따라서 이 결과는 장기 지연선택의
성공이 아니라 **국소 초·중·종 quotient는 유효하고, 누적 장기상태는 해롭다**는 증거다.

## 구조적 실패 원인

이 구현의 start node는 문장 안에서 한 번 켜지면 reset까지 꺼지지 않는다. 미래 GLIM
증거가 가설을 지우는 원래 DHBA 핵심이 실제 회로에서는 다음 식으로 퇴화했다.

```text
seen_t = seen_(t-1) OR components_t
active_(a,b) = seen_(t-1)[a] AND current_t[b]
```

즉 상태는 순서·횟수·거리·부정증거를 모두 버린 monotone 존재집합이다. 문장이 조금만
길어져도 여러 history가 거의 같은 `seen`으로 합쳐지고, 현재 `b`가 오면 오래된 `a`가
무차별 재점화된다. 이것은 미래증거에 의한 경로소멸이 아니라 **포화된 OR 장부**다.

18KB라는 압축률도 성능 압축이 아니다. order64보다 `3.331580 BPC`의 예측정보를 버리고
작아진 것이다. 따라서 `40,295x 작음`을 효율 승리로 해석하면 틀리다.

봉인 결과를 본 뒤 원인만 분해한 기존 full-character bigram은 같은 split에서
`5.209780 BPC`였다. order64보다도 `0.128873 BPC` 좋다. 따라서 `3.33 BPC` 절대격차의
주원인은 장거리 부족이 아니라, DHBA의 phase별 독립표가 **현재 글자 전체와 다음 글자의
초→중→종 joint**를 보존하지 못한 것이다. 장기 union의 순효과는 별도로 `-0.065974`다.
즉 이번 판은 local joint와 long selection을 둘 다 실패했다.

## 전체 실패사와의 일치

- CELC도 far64 union이 약 98%였지만 calibration weight가 0이었다. 오래 켜져 있다는
  사실은 필요한 과거가 선택됐다는 뜻이 아니었다.
- 102/103은 write 또는 active state가 생겨도 retain/read와 다음상태 인과가 무너졌다.
- Parallel Role Tapes는 정확한 role history를 더 보존하고도 `+0.009777 BPC`뿐이었다.
- field-conv와 sequential joint는 TRUE/TOKEN 소유격차가 컸지만 절대 언어 joint와
  장기문맥에서 bigram을 못 따라갔다.
- recurrent lattice, Boolean MUX, bit tape router는 고정 binary 상태를 만들었어도 자연
  예측상태를 학습하지 못했다.
- 반대로 order64 실행 bitflow는 순서를 버리지 않아 40M에서 `3.888265 BPC`까지 갔지만
  737,155,368-byte 장부가 필요했다.

따라서 반복된 근본법칙은 하나다.

```text
GLIM 구조 소유신호 != 쓸 과거의 선택 != 높은 절대 언어성능
```

이번 판은 첫 항은 강하게 통과했지만, local joint를 먼저 잃었고 둘째 항도 역효과였다.
그 결과 셋째 항을 크게 실패했다.

## 닫는 축

- component 존재 union의 K·threshold·reset·규칙길이 조정
- `seen(a) AND current(b)` 후보 추가
- 같은 monotone set에 decay·가중치만 붙이는 변형
- 큰 ownership 수치만 보고 장기기억 성공으로 부르는 주장

## 다음 후보를 열 조건

다음 구조는 코드 전에 아래를 동시에 보여야 한다.

1. 새 GLIM 증거가 맞지 않는 과거 가설을 실제로 **소멸**시켜 state 포화를 막는다.
2. 순서 또는 역할 결속을 보존하지만 row·pointer·최근창·dense hidden으로 환원되지 않는다.
3. 직전문맥 대조보다 장기상태가 좋아질 train-only 하한 `>=0.05 BPC`가 있다.
4. 같은 용량 TRUE가 SHUFFLE/TOKEN보다 좋아질 보수 하한 `>=0.10 BPC`가 있다.
5. order64와의 예상 열세 `<=0.10 BPC` 근거가 있다.

추가로 출력은 phase별 독립 Bernoulli가 아니라 `flag→초→중|초→종|초,중`의 exact
prefix-conditioned joint여야 한다. 이 조건은 과거 sequential-joint 판정과 이번
full-character bigram 원인분해가 동시에 요구한다.

현재 바로 실험 가능한 다음 후보는 없다. 다음 단계는 번호 추가가 아니라 이 다섯 문을
통과하는 **비단조 가설소멸 불변량**을 먼저 구성하는 것이다.

## 산출물

- 실행계약: `GLIM4_01_DHBA_ONE_EXPERIMENT_CONTRACT_2026-08-26.md`
- 코드 SHA256: `a9217d408c0e0e7d17cf2cb7a3aa46e5cd1836440a17d65e22989f91eb3eb1ef`
- 결과 SHA256: `6e741464b3ba005c35a4ac2aef994cb14f319c69cb48ce4fdc79a9a524e5b32b`
- 모델 SHA256: `2619195255242031d0b90efa506cf77de11849c479f5cbdde80462c5e6e08d95`
