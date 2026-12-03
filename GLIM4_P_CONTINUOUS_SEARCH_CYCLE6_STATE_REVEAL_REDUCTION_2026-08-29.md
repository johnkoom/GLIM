# GLIM4-P 연속 이론탐색 6차 — state reveal 이전 가능성

작성일: 2026-08-29  
상태: `CYCLE_6_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_6
```

## 논문에서 가져온 성공 원리

*Learning State-Tracking from Code Using Linear RNNs*는 permutation action과 변수 상태를
REPL `print` trace로 교대시켰다. 즉 hidden state가 가끔 정답 상태로 직접 관측되는
`deterministic state reveal`이 있었고, state-tracking 가능한 linear RNN이 이 조건에서
Transformer보다 강했다. 불확실한 action에서는 probabilistic finite-state belief를
추적해야 하며 단순 linear state가 약해진다.

## 후보 — Reveal-Normalized GLIM Bit Tracker

```text
State:
  pi_t(s) = posterior over discrete predictive states s

Write(bit a_t):
  pi^-_(t+1) = T_(g_t,a_t) pi_t

Reveal(r_t):
  pi_(t+1)(s) = 1[s consistent with r_t] pi^-_(t+1)(s) / Z

Compose(A,B):
  T_(A o B) = T_B T_A

Read(branch b):
  p(b) = sum_s O_b(s,g_t) pi_t(s)

Credit:
  exact next-choice NLL through transition, reveal normalization and read

LegalOutput:
  b in Legal(g_t)
```

## GLIM에 옮길 때의 결정적 실패

GLIM stream에서 결정적으로 드러나는 것은 다음뿐이다.

- 현재 compiler/trie state
- 초성·중성·종성의 이미 관측된 선택
- 문자 경계와 합법/강제 transition

이것은 `g_t`에 이미 들어 있는 **철자 실행상태**다. 담화 referent, 사실관계, 구문역할,
화자의 의도 같은 semantic predictive state의 정답 reveal이 아니다.

MTT가 성공한 이유는 먼저 관측한 `C`가 같은 글자 안의 `J`, `T`를 실제로 제한했기
때문이다. 그 인과는 문자 경계 안에서 끝난다. 이를 장거리 semantic state reveal로 확대하면
고정 glyph 구조가 의미를 드러낸다는 폐기 가정을 되살린다.

semantic reveal을 얻으려면 variable print, parser label, entity state annotation 또는 외부
teacher를 데이터에 추가해야 한다. 이는 raw natural next-symbol 목표 밖이며 외부가 정답
state를 공급한 GTRS synthetic 문제와 같은 약점이다.

## 환원 판정

```text
orthographic reveal : GLIM-C가 이미 정확히 소유
semantic reveal     : raw GLIM stream에는 없음
belief state        : HMM/PFA/WFA/PSR의 posterior vector
compose/read         : 기존 probabilistic automaton

VERDICT = BLOCKED_NO_NATURAL_STATE_REVEAL
```

이 주기의 탈락은 활성 GOAL의 종료가 아니다. 다음 주기는 의미를 정확히 보존하려 하지 않고
`predictive obligation`만 보존하는 event-driven memory가 기존 PSR/error-clock과 다른
국소 Write-Credit 불변량을 가질 수 있는지 검사한다.

## 근거

- https://arxiv.org/abs/2602.14814
- `GLIM3_678_MTT_4X3_판정.md`
- `GLIM4_02_GTRS_POST_MECHANISM_WHOLE_HISTORY_AUDIT_2026-08-27.md`
