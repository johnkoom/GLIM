# GLIM3 636–637 부분주소 메모리 판정

## 결론

**기각 — 현재 형태는 GLIM 고유 슈퍼 알고리즘이 아니다.**

동결 GLIM120 위에서 초·중·종 부분주소 장부를 joint log-probability에 붙였지만,
token-ID exact 장부와 빈도대 보존 셔플을 동시에 이기지 못했다.

## 636: 고정 백오프 사다리

팔은 같은 GLIM120 몸통과 같은 평가창을 사용했다.

- A: frozen GLIM120
- B: token-ID exact backoff
- D: B + 종성/초종 부분주소 계단
- E: D와 같은 용량의 빈도대 tuple shuffle

10M·40M 장부, 3시드 모두 calibration이 B/D/E의 전역 log-pool 가중치를 0으로
선택했다. 따라서 모든 heldout BPC는 A와 같았고 GLIM 소유권도 0이었다.

## 636A: target-open oracle 상한

40M 장부, 65,536 heldout token에서:

| 항목 | exact token memory | Jamo partial memory |
|---|---:|---:|
| body BPC | 2.14201 | 2.14201 |
| memory 단독 BPC | 5.54799 | 6.08732 |
| memory 승리 token 비율 | 11.16% | 11.60% |
| target-open oracle BPC | 2.00732 | 2.00742 |
| oracle gain | +0.13469 | +0.13459 |

일부 token에서 장부가 크게 이길 가능성은 있었지만, Jamo oracle도 exact-token
oracle보다 낫지 않았다. 이 결과는 라우터 실험을 열 근거일 뿐 배포 가능한 결과나
GLIM 소유권 증거가 아니다.

## 637: target-free 선택 라우터

라우터는 정답을 보지 않는 11개 특징만 사용했다: exact/부분주소 count, body/memory
entropy와 margin, top-1 일치, body-to-memory KL. 각 팔은 같은 12파라미터 선형
분류기를 썼다.

calibration은 라우터 학습 16창과 threshold/weight 선택 16창으로 분리했고 test
128창은 봉인했다.

### 10M 평균

- A-D: **-0.000133 BPC** — D가 body보다 약간 나쁨
- B-D: **+0.000011 BPC**
- E-D: **+0.000096 BPC**
- ownership CI 양성 시드: **0/3**

### 40M 평균

- A-D: **0**
- B-D: **0**
- E-D: **0**
- ownership CI 양성 시드: **0/3**

라우터 train AUC는 약 0.71–0.74로 죽은 분기가 아니었다. 그러나 별도 tune 절반에서
40M 3시드 모두 route를 사용하지 않는 선택률 0이 최선이었다. oracle의 11% 승리
token은 count/entropy/margin만으로 heldout에 일반화되지 않았다.

## 판정 경계

이번 결과가 기각하는 것은 다음 조합이다.

1. 두 글자 문맥의 고정 `R1 → R2T → R2CT → R2 exact` 사다리
2. 관측 후속 count의 Witten–Bell 장부
3. count·entropy·margin 기반 target-free 선형 라우터
4. frozen GLIM120, 10M/40M, 3시드 조건

가변 길이의 부분키, 실제 OOV 음절 조립, 장기 문맥에서 동적으로 생성되는 주소
메모리까지 기각한 것은 아니다. 다만 다음 판은 이 숫자를 미세조정하면 안 된다.
그 경우 exact-token cache 재탕일 가능성이 가장 높다.

## 산출물

- `GLIM3_636_GLIM120_JAMO_PARTIAL_MEMORY_OWNERSHIP_LOCAL.py`
- `GLIM3_636_GLIM120_JAMO_PARTIAL_MEMORY_OWNERSHIP_LOCAL.json`
- `GLIM3_636A_MEMORY_ROUTER_ORACLE_DIAGNOSTIC_LOCAL.py`
- `GLIM3_636A_MEMORY_ROUTER_ORACLE_DIAGNOSTIC_LOCAL.json`
- `GLIM3_637_GLIM120_SELECTIVE_JAMO_MEMORY_ROUTER_LOCAL.py`
- `GLIM3_637_GLIM120_SELECTIVE_JAMO_MEMORY_ROUTER_LOCAL.json`

최종 판정:

```text
GLIM3_637_NO_GLIM_OWNED_SELECTIVE_GAIN
DO_NOT_PROMOTE
```
