# GLIM4-02 잠재 관계발견 정보하한과 연구경로 감사

작성일: 2026-08-27  
판정: `CLOSE_ARBITRARY_RELATION_COMPRESSION__OPEN_UNSEEN_TARGET_ROUTE`

## 1. 임의 관계기억의 하한

주소가 `m`개이고 각 주소의 값이 `r`가지라면 가능한 관계표는 `r^m`개다. 모든 주소를
정확히 되읽는 상태는 이 표들을 서로 구별해야 하므로 최소 상태정보는

```text
b >= log2(r^m) = m log2(r) bits
```

다. GLIM 주소를 XOR, 회전, 행렬, spike, group action으로 바꿔도 임의 관계의 수는 줄지
않는다. 상태를 더 작게 만들려면 오류를 허용하거나, 자연자료의 관계가 실제로 작은
규칙집합·저랭크·희소구조를 가진다는 별도 가정이 필요하다.

## 2. 예측상태의 재부호화 불변성

복호 가능한 문자 부호 `phi`를 쓰면 과거 `h`와 `phi(h)`는 같은 정보를 가진다. 두 과거가
모든 미래분포에서 같은지 여부와 exact Hankel rank는 일대일 재부호화로 바뀌지 않는다.
따라서 canonical GLIM만으로 exact causal-state 수가 작아진다는 주장은 틀리다.

GLIM이 바꿀 수 있는 것은 세 가지뿐이다.

1. 제한된 모델에서의 근사·표본 편향.
2. 학습에 없던 합법 조합까지 정의하는 open-world compiler.
3. 실제 bit-event 하드웨어 비용.

## 3. GTRS 결과의 정확한 위치

GTRS는 주소-내용 binding, 비가환 순서 운반, 합법 joint 출력을 정확히 실행했다. 그러나
정답법칙과 같은 고정 action으로 만든 합성세계였고 optimizer step은 0이었다. 이는 위 하한을
깨지 않는다. 자연 관계의 write/query/action을 발견한 증거가 아니므로 같은 구조를 키우지
않는다.

## 4. 과거 자연자료와의 합치

- `GLIM3_350Q`: rank-32 Hankel soft state가 AUC `0.63047`로 빈도 `0.74951`, CCTC
  `0.79766`보다 나빴고 column derangement와도 분리되지 않았다.
- `GLIM3_618`: 예측동치 압축은 unigram을 이겼지만 GLIM 우위가 투영 seed에 흔들렸고
  Unicode가 대체로 더 좋았다.
- PCBR/GAST/GAST 자연감사는 glyph bit를 semantic key/control로 쓰는 길을 닫았다.
- KPS/TAPES/GBSR는 generic relation body는 작동했지만 canonical TRUE 소유권을 못 냈다.

따라서 latent 관계를 다시 GLIM 표면비트에서 직접 발견한다는 실험은 재시험 금지다.

## 5. 다음 한 판을 허용하는 이유

로컬에서 검증된 GLIM 고유 양성은 `GLIM3_648/667`의 **미관측 입력 조립**이다. 반면
workspace 전체 검색에서 미관측 음절을 **출력 target으로 생성**한 봉인시험은 없었다.
이 경우에는 훈련 어휘 밖의 함수값을 compiler가 정의하므로 단순 일대일 재부호화와 다르다.

다음 판은 의미기억을 또 발명했다고 주장하지 않는다. 먼저 다음 필요조건 하나만 묻는다.

```text
동일한 frozen context state와 동일한 prefix-tree 비용에서,
학습에서 완전히 가린 target 음절의 joint 확률을
canonical GLIM program이 빈도대 SHUFFLE보다 크게 높이는가?
```

TRUE가 최소 `0.10 BPC`, 문자별 bootstrap CI 하한 `> 0`, exact legal mass error
`<= 1e-10`을 동시에 못 내면 unseen-target predictive-program 경로도 닫는다. 통과할 때만
그 다음에 관계상태와 결합한다.

## 문헌 경계

- exact/approximate predictive-state compression은 PSR/CPSR 계열이다.
- bounded recurrent memory와 exact recall에는 상태-회상 tradeoff가 있다.
- Bayesian/Delta/linear-attention 기억은 관계충돌을 다루지만 generic memory다.

따라서 다음 판의 소유권은 오직 `unseen legal target composition`에 한정한다.

