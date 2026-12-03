# GLIM4-P/RPC word-to-character adapter toy 판정

날짜: 2026-08-31  
판정: `PASS_ADAPTER_TOY__ADVANCE_TO_NATURAL_1M_PREVIEW`

## 실행 범위

- 합성 adapter toy, CPU 1회
- 자연 corpus 읽기 0회
- checkpoint 읽기 0회
- GPU 호출 0회
- 관측 실행시간: 9.49초

```powershell
& 'D:\글림파일들\.python312\python.exe' -X utf8 `
  'D:\글림파일들\GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY.py' `
  --result 'D:\글림파일들\GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY_RESULT_20260831.json'
```

## 결과

| 검증 | 결과 |
|---|---:|
| 고정 gate | 20/20 PASS |
| 실패 gate | 0 |
| 최대 known-word leaf 오차 | `5.551115123125783e-17` |
| known-word NLL 오차 | `0` |
| 최대 direct/sequential path 오차 | `2.7755575615628914e-17` |
| OOV를 사이에 둔 A→B d2 | `1` |
| RESET을 사이에 둔 A→B d2 | `0` |

- source SHA-256: `703569279c245771e6a8a5db40367a38bc49c91f69685ae751a010b2eb2eada5`
- result SHA-256: `40f880089a45bb4be7df73e6ec576ae7eca4484a88891401f92ee0258a112b5f`

## 판정 의미

확인된 것은 다음뿐이다.

- 동일 word 분포를 가역 경로로 풀면 GLIM/TOKEN/JAMO/임의 이진 경로의 known-word likelihood가 동일하다.
- raw-character word/ESC 혼합의 확률합과 경로곱이 보존된다.
- OOV는 lexical slot을 소비하고 관계를 보존하며, RESET은 관계를 끊는다.
- 2·3분할 Compose가 direct 집계와 같다.

확인되지 않은 것은 자연 corpus BPC, GLIM 고유 이득, 스케일링, Transformer 경쟁력이다. 따라서 이 결과는
자연 1M full-loop 후보의 구현 전제만 통과시킨 것이며 자연 1M 실행 승인은 포함하지 않는다.

## 다음 gate

자연 1M 후보는 같은 `train[:1M]`에서 relation memory와 character fallback을 모두 다시 만들고,
고정 validation 200K에서 BPC 분해·OOV·저장량·학습/추론시간·peak RSS를 기록하는 정확한 실행안을 먼저 잠근다.
