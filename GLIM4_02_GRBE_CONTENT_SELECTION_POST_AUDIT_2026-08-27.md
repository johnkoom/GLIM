# GLIM4-02 GRBE 내용선택 실패 후 전체계보 감사

작성일: 2026-08-27  
판정: `TRANSPORT_AND_COMPOSITION_PASS__CONTENT_SELECTION_AND_LOCAL_BINDING_FAIL`

## 단일실험 판정

위치가 고정되지 않은 marker-source 합성과제에서 GRBE 내용선택은 실패했다.

| 항목 | 결과 |
|---|---:|
| TRUE heldout target BPC | 6.972119 |
| FROZEN_BODY BPC | 6.673324 |
| SHUFFLE BPC | 21.604833 |
| RESET BPC | 13.290174 |
| ZERO_MARKERS-TRUE | +0.009401 |
| SWAP_MARKERS-TRUE | +0.083581 |
| ZERO_CHO_SOURCE-TRUE | +0.653729 |
| ZERO_JUNG_SOURCE-TRUE | +0.513033 |
| TRUE firing rate | 43.45% |
| strict reload BPC error | 0 |

TRUE가 SHUFFLE과 RESET보다 좋은 것은 canonical 성분조립과 상태운반이 작동한다는
증거다. 그러나 학습 몸통이 동결 몸통보다 `0.298794 BPC` 나쁘고 marker 제거·교환의
영향이 거의 0이므로, 관련 source를 marker 내용으로 골랐다는 주장은 반증됐다.

## 확인된 근본원인

현재 GRBE의 상태입력과 eligibility는 과거 사건을 선형 가산한다. 지연 오차는 살아 있는
과거 흔적 전체에 배분되지만 `marker가 역할을 열고 그 다음 source만 그 역할에 결속된다`는
곱셈 상태변수가 없다. 고정배치 첫 시험에서는 서로 다른 감쇠시간과 위치가 이 결합을
대신했고, 위치·역할을 섞자 train 개선만 남고 heldout은 악화했다.

코드상 원인은 다음 두 식이다.

```text
current = W_in events + W_rec spike + bias
eligibility = local_decay * old_eligibility + current_event
```

즉 marker와 source의 합은 남지만 `marker x source`의 순서조건부 결합은 별도 상태로
남지 않는다. recurrent cross-neuron Jacobian loop도 의도적으로 버리므로 그 결합을
뒤늦은 오차가 정확히 찾아갈 경로가 없다.

## 전체 실패사 대조

- 102B/C/F/I의 pending role/value는 marker-source 결합을 사람이 고정한 구조였지만
  자연 역할선택·의미마진을 통과하지 못했다.
- 155의 eligibility ledger는 주어 일부에서만 이득이 있었고 목적어·셔플·일반화 문을
  통과하지 못했다.
- 220A의 future residual은 전달과 순서효과는 있었지만 source 선택을 통과하지 못했다.
- 375Q는 full BPTT에서도 target/source-owner derangement를 이기지 못해 자연 지연오차
  자체가 올바른 source를 식별하지 못하는 경우를 확인했다.
- 47~53·68, 441·452·453, 626의 outer-product/fast-weight/associative 계열은 합성 또는
  자연 품질·GLIM 소유권을 통과하지 못했다.
- 473의 2차 상호작용, 700/701의 tensor-program recurrence도 canonical GLIM이 TOKEN을
  이기지 못했다.

따라서 단순 `marker-gated slot`, outer product, 2차 trace, WTA/top-k를 다음 발명으로
붙이면 기존 계보의 재탕이다. 합성 marker는 GLIM 고유 정보도 아니어서 TOKEN 기계가
같은 기능을 그대로 모사할 수 있다.

## 다음에 허용되는 진단

새 후보 구현 전에 딱 한 가지 원인을 분리한다. 같은 모델·자료·초기값에서 exact BPTT
상한이 marker 인과문을 통과하는지 본다.

- exact BPTT도 실패: 상태표현 자체가 내용결속을 못하므로 GRBE 계열 종료.
- exact BPTT만 성공: 표현은 충분하고 현재 local eligibility 근사가 결합 credit를
  잃는 것이므로, 일반 fast-weight가 아닌 exact/저메모리 온라인 Jacobian 인수분해가
  새 수학적 후보가 될 수 있다.

이 진단 전에는 자연어 학습, sparse 튜닝, width/decay/LR 변경을 금지한다.

## 봉인 산출물

- 계약 SHA256: `7002D49219084BB799E0B0D05E949FA939D7873FFC9466AD2F1DD656E9E6CCC0`
- 선택시험 코드 SHA256: `79729343A8D386702D87AE1D824A32138624E07947B6B823FE000B8391F6769F`
- GRBE 몸통 코드 SHA256: `7FBF680B73E55799C67058C89A15ECEEC4DA96CE76A3F1578355F02C1DF21F60`
- audit SHA256: `B54384BA9821690E6F3C7BDFD5A5543F124CEAB4487C6F7ABF1F9004F1532D7B`
- 결과 SHA256: `2CF7857DB321CBA23FE09ACB9C16E3F80F72997DC12ADF795E08BB5C3755FA98`
- checkpoint SHA256: `9BAE0D4DBB0EAAB8F81B9B361FA8BF214028C3E2AED2E7A6EC461C203934FCFC`
