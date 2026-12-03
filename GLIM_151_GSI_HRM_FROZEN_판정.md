# GLIM 151 판정

## 결론

```text
NO_NATURAL_LANGUAGE_GAIN
```

| 팔 | heldout BPC | 본체 대비 |
|---|---:|---:|
| A frozen XL136 | 2.877820 | - |
| B token-ID exact GSI | 2.875251 | +0.002569 |
| D true GLIM GSI | 2.875756 | +0.002064 |
| E shuffled GLIM GSI | 2.876080 | +0.001739 |

GLIM true는 token exact보다 `0.000505 BPC` 나빴고, shuffle보다
`0.000325 BPC` 좋았을 뿐이다. 세 승격 게이트를 전부 실패했다.

## 중요한 관찰

- 이전 동일 글자 hit: 58.96%
- 이전 동일 bigram hit: 24.97%
- bigram hit 위치의 본체 BPC: 3.7229
- token exact가 그 위치에서 줄인 값: 0.0087 BPC
- 전체 이득: 0.0026 BPC

즉 재등장 자체는 많지만 자연어의 같은 표면 키는 다음 값이 하나로 정해지지
않는다. GLIM150 합성 MQAR의 `키 하나 -> 값 하나` 조건이 자연어에서는 깨졌다.
자기색인은 저장 간섭을 해결했지만 문맥 의미의 다의성을 해결하지 못했다.

## 다음 가설

주소는 글자만으로 만들면 안 된다. `최종 문맥상태 h_t`와 GLIM 초·중·종
부분주소를 곱한 상황주소가 필요하다. 단, 이는 HOLA의 일반 q/k cache와
구분되도록 true component와 matched shuffle을 반드시 맞대야 한다.

원본: `glim_151_gsi_hrm_frozen_results.json`
