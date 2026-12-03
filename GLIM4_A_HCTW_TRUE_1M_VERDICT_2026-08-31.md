# GLIM4-A/HCTW TRUE 1M 판정

날짜: 2026-08-31  
판정: `SEALED_FAIL_RESOURCE_JOB_MEMORY`  
자연 데이터 실행 횟수: `1`  
재실행: `금지`

## 권위 산출물

- code: `GLIM4_A_HCTW_TRUE_1M.py`
- code SHA-256: `d10d9761bc523161f6c5bf9b30712a32cb596807a0922f3bf1b116c750df0736`
- result: `GLIM4_A_HCTW_TRUE_1M_RESULT_20260831.json`
- result SHA-256: `d73a35862abeedd46c9df02a38a2bfa4161e0c53cc02b315aee7b8c0c249967a`
- output artifact: 없음

## 코드 전 검증

- import와 `--help`: PASS
- `py_compile`: PASS
- occurrence-major direct Write 대 depth-transposed Write: order20/64 exact
- 실제 compiled HCTW kernel: 422 bit, order64 358 events exact
- DCL Compose microaudit: 2구간 21,780건 + 3구간 6,656건 PASS
- all-bit event array, `argsort`, Patricia, hash/probe 경로: 정적 0

## 자연 TRUE 1M 실측

첫 logical worker가 `MemoryError`로 종료했다. runner 판정은
`HCTW_TRUE_1M_CLOSED`였다.

| 항목 | 고정 gate | 실측 | 판정 |
|---|---:|---:|---|
| Job memory | `<469,762,048 B` | `469,934,080 B` | FAIL, `+172,032 B` |
| worker/process peak | 참고 | `463,200,256 B` | 기록 |
| supervisor peak | `<67,108,864 B` | `35,844,096 B` | PASS |
| conservative combined | `<536,870,912 B` | `505,778,176 B` | PASS |
| runner elapsed | `<=60 s` | `11.9904775 s` | 종료 시점까지 PASS |
| GPU | `0` | 비활성화 | PASS |

worker state, rail, final artifact는 완성되지 않았다. 결과 JSON에서 runner 완료값이 필요한
일부 gate가 `false`인 것은 해당 값을 관측하기 전에 종료됐기 때문이며, 별도의 정확성 실패로
세지 않는다.

## 주장 경계

- 맞음: 이 HCTW 구현은 사전등록한 448 MiB Job hard gate를 넘었다.
- 맞음: data-free Writer/Compose 불변량은 통과했다.
- 틀림: HCTW의 한글 character-depth 전치 수학이 반증됐다는 주장.
- 미확인: natural 1M event exactness, Catalan SHA, DSW 11-array exactness, 실제 rail 크기와 시간.
- 미확인: predictor 품질, BPC, Transformer 대비 기울기.

따라서 HCTW의 수학적 불변량이 아니라 이 코드·프로세스 계약이 공학적으로 실패했다. 하지만
사전등록은 resource gate 하나라도 실패하면 닫도록 고정했으므로 `HCTW_TRUE_1M`은 종료한다.

## 봉인 범위

- 같은 코드 재실행 금지
- Job gate 상향, worker 수·segment 크기·Numba cache·sort 방식 변경 후 같은 이름 재실행 금지
- 10M·50M·100M 진입 금지
- Transformer 비교표 생성 금지: 비교할 HCTW predictor checkpoint와 품질값이 없음

후속 후보는 HCTW를 파라미터 조정해 되살리지 말고, heavy runner와 worker가 동시에 상주하지
않아도 exact Compose 증거를 남기는 새 process-state 불변량부터 별도 이름으로 감사해야 한다.
