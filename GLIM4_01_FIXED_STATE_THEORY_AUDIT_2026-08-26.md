# GLIM4-01 고정상태 이론감사

상태: `THEORY_ONLY__NO_NEXT_EXPERIMENT`

## 결론

Predictive Error Clock 뒤에 곧바로 PSR, 복소위상, role-SSM을 붙이는 안은 새 후보가
아니다. 기존 실험과 겹칠 뿐 아니라, lossless GLIM 재부호화만으로 정확 예측상태의
차원을 줄일 수 없다는 불변량에 걸린다.

## 정리 1 — 고정상태의 한계

상태가 `M` bit이면 가능한 상태는 최대 `2^M`개다. 임의 길이 history는 무한히 많으므로
서로 다른 두 history가 반드시 같은 상태에 들어간다. 두 history의 다음글자 분포가
다르면 그 모델은 둘을 동시에 정확히 예측할 수 없다.

따라서 고정상태에서 임의 길이로 정확히 보존할 수 있는 것은 모든 과거가 아니다.

- GLIM parser의 역할/위상
- 모델이 선택한 유한한 predictive summary
- 그 summary의 갱신 불변량

이 셋만 정확 계약으로 둘 수 있다. “필요한 과거를 전부 정확 보존”은 pointer, 외부기억,
무한정밀도 중 하나 없이는 불가능하다.

## 정리 2 — lossless 코드의 predictive-rank 불변성

문자 alphabet을 `A`, prefix-free GLIM code를 `phi:A->B*`라 하자. 문자경계의 history
`u`와 future `v`에 대한 Hankel 행렬은

```text
H_A[u,v] = P(uv)
H_phi[phi(u),phi(v)] = P(uv)
```

이다. `phi`가 일대일이고 복호 가능하므로 code-aligned 행과 열은 단순 재명명이다.
따라서 exact Hankel rank와 exact predictive-state 최소차원은 바뀌지 않는다. GLIM
parser의 유한 상태를 끼워도 경계 안쪽 상태가 추가될 뿐, 문자경계의 의미상태가 공짜로
작아지지 않는다.

결과적으로 OOM/PSR/WFA를 GLIM bit에 그대로 적용하는 것은 좋은 범용 순차모델 후보일
수는 있어도 GLIM 고유 압축 증명은 아니다.

## 정리 3 — GLIM이 소유할 수 있는 유일한 칸

닫힌 어휘에서 full code는 token ID와 정보가 같다. 차이가 생길 수 있는 곳은 full code를
그대로 쓰지 않고 canonical 부분구조로 parameter/state를 묶는 **근사 quotient**뿐이다.

```text
Q_true(history) = canonical GLIM 부분역할로 묶은 상태
Q_control       = 같은 크기·빈도·용량의 shuffled/token quotient
```

TRUE가 더 좋으려면 같은 quotient 안 history들의 미래분포가 실제로 더 가까워야 한다.
그렇지 않으면 묶음은 정보손실이고, 데이터가 늘수록 token control이 따라잡는다. 624의
소유분 감소, 636/637의 partial-memory 실패, 707~713의 flat-state 우위가 이 경우다.

## 이번 후보 감사

### Predictive Error Clock

- 정확복원, 8-event span 70 bit, TRUE `+0.478419 BPC`는 성립했다.
- 하지만 EVENT-RAW 이득이 SHUFFLE/TOKEN보다 `0.082635/0.169064 BPC` 작았다.
- 범용 오류압축이지 canonical quotient가 아니다. 종료한다.

### GLIM predictive-state/OOM

- state를 미래 GLIM test의 확률로 정의하면 의미가 고정되고 임의 길이 update는 가능하다.
- 그러나 exact test family의 최소 rank는 정리 2 때문에 재부호화로 줄지 않는다.
- partial test로 줄이면 350Q/Hankel, GACTM, 부분주소 계보의 근사 quotient 문제가 된다.
- 따라서 그 이름만으로 다음 실험을 열지 않는다.

### 복소위상·unitary role lane

- role/phase를 섞지 않고 안정하게 운반할 수는 있다.
- 621 GNASS, 625~627 위상기억, 683 triadic temporal-basis 설계와 축이 겹친다.
- 안정한 운반은 증명해도 어떤 과거가 예측에 필요한지는 증명하지 못한다. 현재 후보에서
  제외한다.

## 다음 실험을 열 수 있는 수식

새 quotient `Q`가 나오면 코드 전에 다음 하한을 채운다.

```text
예상 전체 이득 하한
  = 적용질량 m
  * matched-control 대비 quotient의 heldout 조건부 log-loss 차이 delta
  + 같은 연산예산에서 절약분을 본체에 재투자한 보수 이득 c
```

`m*delta+c >= 0.10 BPC`가 아니면 실험하지 않는다. 또한 다음을 모두 증명해야 한다.

1. 상태 크기와 parameter 수가 corpus 크기와 무관하다.
2. GLIM 역할/문법 phase는 상태주소에서 절대 섞이지 않는다.
3. 학습은 memory 주소를 발명하지 않고 predictive quotient만 선택한다.
4. TOKEN/SHUFFLE가 같은 예산으로 quotient를 모사할 수 없는 이유가 있다.
5. 출력은 최소 GLIM grammar를 통해 exact-normalized joint로 생성한다.
6. 장부·pointer·STE·dense hidden의 이름 변경이 아니다.

현재 이 여섯 조건과 `0.10 BPC` 하한을 동시에 만족하는 단일 후보는 아직 없다. 그래서
다음 번호·코드·GPU를 열지 않는다. 이것은 포기가 아니라 꽝 제조기 전원 차단이다.

## 문헌 경계

PSR/OOM/WFA의 일반 연결과 spectral learning은 기존 연구다.

- <https://www.jmlr.org/papers/v16/thon15a.html>
- <https://proceedings.mlr.press/v70/balle17a.html>
