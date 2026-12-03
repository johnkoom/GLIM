# GLIM3 631 판정 - GLIM64 CPU 계층형 LM

## 최종 판정

```text
GLIM64 packed input: PASS
GLIM jong hierarchical softmax on PyTorch CPU: KILL
overall: GLIM3_631_CPU_HIERARCHY_TRADEOFF
```

GLIM58을 `uint64` 한 칸에 넣어 종성 길이를 mask/shift로 추출하는 입력 경로는 매우 빠르다. 반면 종성 길이 13그룹 hierarchical softmax는 이론상 MAC을 3.63배 줄였지만, 실제 CPU에서는 dense softmax보다 2.1~2.5배 느렸다.

## 설계

```text
입력: 한 글자 = uint64 한 단어
몸체: 동일 frozen GLIM3-101 context state

A: 2,561-way dense softmax
B: true 종성길이 13-group -> 선택된 group의 leaf softmax
C: 빈도대 보존 shuffled 종성길이 -> 동일 크기 계층
```

계층형 확률은 정확히 정규화된다.

```text
P(y|h) = P(g(y)|h) * P(y|g(y),h)
```

독립 비트 출력이 아니며 전체 음절의 공동확률을 보존한다.

## 품질

동일 frozen context에서 출력 head만 65,536 train token으로 학습했다.

| 출력 | heldout BPC |
|---|---:|
| 기존 body101 참고값 | 3.57345 |
| 새 dense rank-64 | **4.10061** |
| true 종성 계층 | 4.15243 |
| shuffled 종성 계층 | 4.20427 |

- true 계층은 shuffle보다 **+0.05184 BPC** 좋았다. CI `[+0.03662, +0.06733]`.
- dense는 true 계층보다 **+0.05182 BPC** 좋았다. CI `[+0.03883, +0.06468]`.

즉 종성 그룹의 언어 구조는 다시 확인됐지만, 강제 계층 정규화가 dense 출력보다 동일 크기의 품질세금을 냈다.

## CPU 실측

Windows, PyTorch CPU, 1 thread, autoregressive batch 1, head-only.

| 구현 | tok/s | dense 대비 |
|---|---:|---:|
| dense eager | 11,001 | 1.00x |
| 동적 계층 eager | 4,522 | 0.41x |
| dense TorchScript | 11,812 | 1.00x |
| padded 계층 TorchScript | 5,645 | 0.48x |
| group-prepacked 계층 | 약 5,050 | 0.42x |

이론 계산량:

```text
dense:        196,672 MAC/token
hierarchical:  54,201 MAC/token
비율:             3.63x 감소
```

계산은 줄었지만 작은 leaf weight gather, 동적 group 선택, 작은 GEMV 실행비가 절약분보다 컸다. dense 행렬은 약 0.8MB라 CPU cache에 들어가고, BLAS GEMV가 이미 매우 잘 최적화되어 있다.

## packed 입력 실측

1,000,000개 `uint64`에서 종성 길이를 mask/shift로 추출:

```text
153M~190M characters/second
약 5.3~6.6 ns/character
```

입력 비트 해석은 병목이 아니다. Python에서 58개의 float로 펼치는 기존 코드만 버리면 된다.

## 어휘 확장 합성 벤치

실제 13그룹 비율을 유지하고 head 크기만 키웠다.

| vocab | rank | dense tok/s | prepacked 계층 tok/s | 속도비 |
|---:|---:|---:|---:|---:|
| 2,561 | 64 | 11,729 | 4,733 | 0.40x |
| 11,172 | 64 | 4,460 | 1,858 | 0.42x |
| 11,172 | 256 | 1,336 | 511 | 0.38x |
| 65,536 | 64 | 606 | 236 | 0.39x |

현재 PyTorch 구현에서는 어휘를 키워도 교차점이 생기지 않았다. 합성 속도 실험이며 품질 주장은 아니다.

## 결론

GLIM을 이용한 CPU LM은 설계할 수 있지만 **hierarchical softmax를 Python/PyTorch로 붙이는 방식은 답이 아니다.**

살릴 것:

1. corpus와 입력을 `uint64`로 영구 저장
2. mask/XOR/popcount 기반 자모 특징 추출
3. 630의 종성 길이 신호를 작은 residual/group bias로 사용

네이티브 커널 없이는 보류할 것:

1. 동적 leaf softmax
2. 매 토큰 weight gather
3. padded group 행렬

다음 구현 조건은 `group별 연속 weight + switch 한 번 + 실제 크기의 AVX2/AVX-512 GEMV + int8`인 C++ 커널이다. 그것도 dense와 같은 품질을 유지해야만 CPU LM 승리다.

## 파일

- `GLIM3_631_CPU_HIERARCHICAL_LM_LOCAL.py`
- `GLIM3_631_CPU_HIERARCHICAL_LM_LOCAL.json`
- `GLIM3_631_CPU_HIERARCHICAL_PREPACKED_BENCH.json`
- `GLIM3_631_CPU_CROSSOVER_BENCH.py`
- `GLIM3_631_CPU_CROSSOVER_BENCH.json`

