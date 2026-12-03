# GLIM3 700 fixed-slot debug report

## V1 중단

동일 T128/H512/L7 10-step runtime probe에서:

- TF `0.4504s`
- KPS TRUE `24.5604s`
- ratio `54.5324x`

원인은 KPS 수학의 MAC가 아니라 Python이 각 layer에서 시간 128개를 순차 einsum으로
호출한 GPU launch overhead다. 이 상태로 1,000-step 본판은 금지했다.

## V2 고정

KPS affine 전이의 결합법칙과 Kronecker 합성 폐쇄성을 사용해 recurrence를 inclusive
parallel prefix-scan으로 교체한다.

```text
(K2,b2) ○ (K1,b1) = (K2K1, K2b1+b2)
K=(A⊗B⊗C), K2K1=(A2A1)⊗(B2B1)⊗(C2C1)
```

T128은 128개 직렬 단계 대신 7개 병렬 단계가 된다. 모델 수식·파라미터·초기값·
GLIM 프로그램·평가계약은 바꾸지 않는다. V2는 sequential reference와 수치동일성부터
다시 감사한다.

V2 10-step ratio는 `10.4495x`, sequential equivalence error는 `2.22e-16`이었다.
CUDA profile은 매 forward마다 68개 고정 program을 재컴파일한 경로에서
`where/copy/bmm` 수천 회가 발생함을 확인했다.

## V3 고정 program cache

각 layer/lane의 두 analytic bit-generator와 모든 component program operator를 모델
생성 때 한 번만 컴파일해 buffer로 고정한다. 학습 중에는 0-init role gate만 열며
token/component별 학습표는 없다. 원시 bit 순서와 3-mode Kronecker scan은 그대로다.

V3 10-step ratio는 `4.32375x`였다. profile에서 parallel scan의 slice/cat 그래프를
일반 autograd가 역전하며 `slice_backward 1,092회`, `bmm 840회`를 만든 것이 남은
병목으로 확인됐다.

## V4 custom adjoint

forward는 같은 parallel scan을 쓰되 중간 autograd 그래프를 저장하지 않는다. backward는
`lambda_t = grad_t + K_(t+1)^T lambda_(t+1)` 역방향 Kronecker scan으로 계산하고,
각 시점 factor gradient만 한 번의 batched local mode-product로 구한다. 작은 float64
reference에서 일반 autograd와 gradient exact를 먼저 요구한다.
