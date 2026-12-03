# GLIM4-02 GAST 단일 합성 인과검증 계약

작성일: 2026-08-27  
상태: `SEALED_ONE_SYNTHETIC_ONLY`

## 가설

`GAST = GLIM Attribute-Stack Transducer`

GLIM 글자 흐름에서 작은 Boolean phase clause가 `PUSH/POP/NOOP` 프로그램을 만들고,
PUSH는 직전 raw GLIM attribute를 stack frame에 보존한다. POP은 top frame을 읽어 다음 합법
GLIM 글자 공동분포를 만든 뒤 frame을 제거한다.

```text
stack_(t+1), read_t = Execute(stack_t, clause(GLIM_t), raw_GLIM_(t-1))
P(y_t | history) = JointLegalGLIM(local_t, read_t)
```

push/pop/query 정답은 학습자료에 주지 않는다. 후보 clause와 action mapping은 모든 위치의
next-symbol joint NLL와 작은 프로그램 MDL만으로 선택한다. target을 본 뒤 source 주소를
붙이는 PCBR식 교사는 없다.

## 검증하는 새 불변량

1. `PUSH(u); PUSH(v)` 뒤 POP은 `v`, 다음 POP은 `u`를 읽는다.
2. unrelated nested block을 넣어도 같은 top read는 바뀌지 않는다.
3. POP 뒤 frame이 제거돼 장기 union 포화가 없다.
4. stack 깊이만큼 관계용량이 증가하고 rule parameter는 깊이와 무관하다.
5. raw 초·중 attribute를 합법 GLIM 출력으로 공동 조립한다.

## 합성 시험지

- legal Hangul 58-bit frame과 executable grammar를 그대로 쓴다.
- payload는 초성 8 x 중성 8 조합이며 train/test 조합을 분리한다.
- control marker 표면형도 train/test를 분리하고, canonical GLIM의 숨은 두 bit clause만
  공유한다.
- train nesting depth는 1..3, test는 4..7이다.
- 각 POP 뒤 target은 top payload의 초성과 바로 아래 frame의 중성을 조립한다. 동일 payload와
  decoy를 섞어 target 값만으로 source 위치를 역산할 수 없게 한다.
- 모델 선택 때 query 위치·depth·action·source label을 읽지 않는다.

## 대조군

- `TRUE_GAST`
- 같은 codeword 길이·빈도대의 `SHUFFLE_GAST`
- random injective 58-bit `TOKEN_GAST`
- 같은 compiler/parameter의 `TRUE_NO_STACK`
- 같은 frame budget을 쓰는 `TRUE_FIFO`

인과절제는 `ZERO_PUSH`, `ZERO_POP`, `REVERSE_STACK`, `RESET_EACH_BLOCK`,
`MARKER_PERMUTE`, `PAYLOAD_SWAP`을 한 번만 계산한다.

## 봉인 문

- train/test split, mapping, 후보 clause 목록, MDL weight는 score 전에 고정한다.
- TRUE heldout exact >= 0.90.
- TRUE target BPC가 SHUFFLE/TOKEN/NO_STACK/FIFO보다 각각 >= 1.00 낮다.
- depth 4..7 각 depth exact >= 0.85.
- ZERO_PUSH, ZERO_POP, REVERSE_STACK 각각 >= 2.00 BPC 악화.
- marker permute와 payload swap은 기대한 출력변경 exact >= 0.95.
- legal mass error <= 1e-9, finite, stack underflow/overflow 0, target leakage 0.
- 후보 수·feature 수·confidence·smoothing 재탐색과 두 번째 합성판은 금지한다.

## 중복·주장 경계

weighted pushdown과 attribute grammar라는 일반 범주는 기존이다. 이번 후보의 프로젝트상 새
계약은 `GLIM phase-clause program induction + raw GLIM attribute stack + unlabeled whole-stream
likelihood + exact legal joint output`이다.

PASS는 자연 한국어에 유용한 latent stack이 존재한다는 뜻이 아니다. PASS 뒤 전체 실패사를
다시 감사하고, train-only 자연 oracle이 full-LM 보수 `0.10 BPC` 적용질량을 보이지 않으면
자연 학습을 열지 않는다.
