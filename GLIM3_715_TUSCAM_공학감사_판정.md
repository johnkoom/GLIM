# GLIM3-715 TUSCAM 공학감사 판정

판정: `KILL_BEFORE_CODE_LEDGER_ISOMORPHISM`

코드·GPU 실행 없음.

## 동형 증명

TUSCAM의 읽기는 다음 고정 특징 장부다.

```text
psi_k(x) = 1[d_masked(x, addr_k) <= theta]
score(y|x) = sum_k psi_k(x) * val_k[y]
```

`val_k[y]`는 관측 `x -> y` 후속 카운터이므로, 이는 고정 특징별 후속분포를 합산하는
successor ledger다. `theta=0`과 역할 마스크는 660 partial-key successor ledger이고,
`theta>0`은 그 키를 Hamming-ball kernel로 평활한 변형이다. CAM/BMMA는 조회 구현과
속도를 바꾸지만 추정기의 정보·확률 함수는 바꾸지 않는다.

또한 제안된 상태는 현재 글자 `X`만 조건으로 쓴다. 무한 표본에서 이 계열이 얻을 수 있는
최저 교차엔트로피는 `H(Y|X)`이며 exact token bigram의 정보 상한을 넘지 못한다.
유한 표본의 구조 공유 이득만 가능하고, 장문 문맥을 보존하는 새 상태변수는 없다.

## 기존 실측 경계

- 660 TRUE 이득은 generic `+0.01037 BPC`, challenge `+0.03194 BPC`였다.
- 660 소유권은 TOKEN/SHUFFLE 대비 generic `+0.00843/+0.00729 BPC`였다.
- challenge에서는 SHUFFLE이 TRUE보다 `0.00616 BPC` 좋았다.
- 681은 exact/부분주소 기억에서 exact token 기억만 강하고 부분주소는 token 대조에
  패배했다고 이미 닫았다.

따라서 715의 `+0.10 BPC` 사전 상한과 비중복 문을 통과할 근거가 없다.

## 영향도 감사의 문제

제안식 `Pr[f(x) != f(x xor e_j)]`은 관측 말뭉치만으로 직접 식별되지 않는다. GLIM bit를
뒤집은 `x xor e_j`가 불법 글자가 될 수 있고, 그 반사실 입력의 다음글자 함수 `f`도
관측되지 않는다. 별도 모델을 세우면 사전 무학습 감사가 아니므로 3.1은 현재 형태로
유효한 무료 인과 검사가 아니다.

## 봉인 범위

K·theta·mask·hard-location 수·BMMA 타일·평활을 조정하지 않는다. 장문 suffix를 키에
붙이면 638/691 계열 context ledger로 돌아가므로 715의 구조적 구제가 아니다.

근거:

- `GLIM3_715_TUSCAM_제안서.md`
- `GLIM3_660_PKSL_판정.md`
- `GLIM3_681_CLOSED_VOCAB_NO_GO_공학감사.md`

