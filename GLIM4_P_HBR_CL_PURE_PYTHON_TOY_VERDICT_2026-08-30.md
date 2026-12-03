# GLIM4-P/HBR-CL 순수 Python 독립 대수 toy 판정

작성일: 2026-08-30  
판정: `PASS_ALGEBRA_TOY__PARTITION_FITTER_STILL_UNVALIDATED`

## 실행 사실

```text
실행 횟수: 1
Python: 3.12.13, isolated mode
elapsed: 24.894513300037943 s
Docker: 0
GPU module: 0
network code path: 0
natural data file: 0
```

## 등록 관문 결과

| 관문 | 결과 |
|---|---:|
| query MAP exact rising-factorial 대 log 식 | 1,000 / 1,000 exact |
| unsimplified factorial weight 대 `u` 식 | 1,000 / 1,000 exact |
| sparse trie `M` 대 전수 `sum u` | 6,400 nodes exact |
| bounded State/Compose | 10,000 cases identity·associativity exact |
| prefix-free legal mixture | 1,000 trees exact; float 최대오차 `1.1102230246251565e-16` |
| predict-before-Write | 1,000 / 1,000 pass |

결과 JSON의 schema, candidate, seed, code SHA, 모든 gate, 실행시간을 별도 PowerShell parse로 다시
검증했고 모두 참이었다.

## 산출물 봉인

```text
code:
  D:\글림파일들\GLIM4_P_HBR_CL_PURE_PYTHON_TOY.py
code SHA-256:
  5989fdb945cef1633ccd2666441ebdd3f496f78fef21b23695a5492b1269fbdd

result:
  D:\글림파일들\.hbr_cl_pure_python_toy\glim4_p_hbr_cl_pure_python_toy_results.json
result SHA-256:
  3b8802e14dc1c7c536643c66f330c40a17c98327d21dfec65384ceffa41b75b7
```

## 객관적 판정

```text
맞음:
  Cycle132의 post-fit query MAP, edge ratio, sparse Read, bounded Compose, legal mixture 대수는
  사전등록한 exact toy 반례 19,400개/노드에서 모순이 없었다.

틀림:
  이 PASS가 HBR-CL 자연 성능이나 Transformer 우위를 증명한다.
  이 PASS만으로 GPU 1M으로 바로 갈 수 있다.

미확인:
  nested layered partition fitter의 정확성·결정성, TRUE>SHUFFLE/TOKEN, BPC, 압축, 속도,
  RSS, 전력, Transformer 우위.
```

Windows peak working-set 측정은 `null`이어서 RSS 근거로 쓰지 않는다. Python `tracemalloc` peak
`940,328 bytes`만 기록됐으며 전체 process RAM을 대신하지 않는다.

다음 병목은 **Cycle132의 shared typed/layered partition을 실제로 만드는 fitter**다. 이를 검증하기 전에는
자연 1M·GPU를 실행하지 않는다. Docker/graph-tool을 다시 쓸지, 별도 fitter를 정의할지는 새 메커니즘
감사와 새 명시승인 대상이다.

