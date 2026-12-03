# GLIM4-02 GIRH 단일실험 후 전체 역사 감사

작성일: 2026-08-27  
판정: `KILL_GIRH_COMPUTE_GATE`

## 봉인 결과

| 항목 | RAW every-bit | GIRH info-patch | 문 |
|---|---:|---:|---|
| held-out BPC | `6.989899` | `7.177935` | 실패: `+0.188036` |
| test global updates | `2,059,776` | `50,329` | 통과: `0.024434x` |
| warm inference | `5,264,156 bit/s` | `9,188,840 bit/s` | 실패: `1.745549x` |
| legal leaf mass error | `0` | `0` | 통과 |
| parameters | `75,693` | `75,693` | 동일 |
| strict reload BPC error | `0` | `0` | 통과 |

동일 초기 state SHA256, 동일 split, 동일 RTX 3060 Ti, 동일 optimizer와 학습량을
썼다. train/test의 모든 canonical bit와 모든 글자 경계를 보존했고 trie는 prefix-free다.

## 정확히 무엇이 나아졌나

REPP event-jump는 중간 bit 경로를 삭제해 RAW보다 `+3.246224 BPC` 나빴다. GIRH는 모든
bit를 local state에 남겨 악화를 `+0.188036 BPC`까지 줄였다. 따라서 “관측을 버린 것이
REPP 대실패의 핵심 원인”이라는 이전 분석은 지지됐다.

또한 비싼 global 갱신을 `97.56%` 줄이고도 GIRH global은 local-only보다
`0.798949 BPC` 좋았다. sparse global이 완전히 장식품이었던 것은 아니다.

## 왜 봉인 문은 실패했나

### 품질

RAW에서 global을 없애면 `+2.459952 BPC`, GIRH에서 없애면 `+0.798949 BPC` 나빠졌다.
즉 다음 글자를 위해 매 bit에서 쌓이는 slow-state 정보가 실제로 컸다. GIRH는 평균 약
두 글자를 local hidden 32 하나로 압축한 뒤에야 global hidden 128에 전달한다. 모든 bit를
읽었다는 사실만으로 그 여러 전이의 관계가 하나의 마지막 local vector에 충분히 보존되지는
않는다.

더 근본적으로, frozen order-20 bit surprise는 “철자상 예상 밖”을 재지만 “나중에 의미
관계로 필요할 write”를 재지 않는다. 낮은 surprise 전이도 문법·지시·주제에는 중요할 수
있고 높은 surprise 전이는 장기기억에 불필요할 수 있다. 따라서 정보량 시계와 의미 credit의
목적함수가 어긋났다.

### 속도

global 호출 수는 약 `40.93x` 줄었지만 실제 속도는 `1.75x`뿐이었다. local GRU, legal head,
모든-bit 입출력은 그대로이고, variable patch를 pack/scatter/gather하는 비용도 추가됐다.
반대로 RAW global GRU는 GPU의 큰 dense 연산으로 잘 묶인다. 갱신 횟수비를 곧바로 실제
속도비로 세면 틀리다는 것이 확인됐다. 학습에서는 GIRH epoch가 약 `3.89s`, RAW가 약
`2.37s`로 오히려 느렸다.

## 전체 실패사와 합친 근본 판정

GIRH는 REPP의 관측삭제는 고쳤지만 새 충분상태 대수를 만들지 않았다. 결국 generic
local/global GRU에 update schedule만 얹은 fast/slow hierarchy다. 이전 GLIM 실패들과 같은
핵심 벽은 다음이다.

1. raw bit를 모두 보는 것과 주소-내용 관계를 보존하는 것은 다르다.
2. 여러 bit 전이를 한 vector로 줄일 때 합성 가능한 충분통계가 없으면 정보가 섞인다.
3. surprise boundary는 현재 문맥이 필요한 과거를 고르는 learned query가 아니다.
4. sparse irregular 연산은 dense GPU에서 계산량 감소만큼 빨라지지 않는다.

따라서 `GIRH = 새 GLIM 사고기관`은 틀리고, 현재 구현을 B·hidden·patch 길이로 튜닝하는
것도 봉인 계약상 금지한다. 완화된 품질로 쓰는 공학 후보는 될 수 있지만 현재 목표인
Transformer를 이길 GLIM 고유 알고리즘의 다음 축은 아니다.

## 다음 후보가 코드 전에 해결해야 할 식

다음은 update 시계를 다시 고르는 실험이 아니어야 한다. 여러 GLIM bit 전이를 순서와
관계를 잃지 않고 합성하는 `S(segment)`와, 현재 흐름으로 그 안의 필요한 관계를 읽는
`Read(query, S)`를 먼저 제시해야 한다.

```text
S(A ++ B) = Compose(S(A), S(B))
Read(q, S) preserves address-content binding
cost(Compose) is sublinear in raw bit length
```

이 세 조건을 동시에 못 보이면 GPU 실험을 열지 않는다. RWKV/SSM scan, attention/fast
weight, 단순 장부, fast/slow GRU의 이름만 바꾼 경우도 사전 환원에서 닫는다.

## 근거와 봉인 SHA256

- 계약: `81826E5693764B26B0177D6ED45021FDE77F8287DFB653D467A40F554CBF544E`
- 코드: `613A21913986383D3E6C548E96B4AE3D90B0D7A1A40ACA3A6D0B1B71FACAE795`
- 결과: `33FB466C880A825F05EF769DE47F47CCF6D2BD79C07937D5AD5FF7C7B86DC1E0`
- 모델: `70D72D33D738AC6D081776B958B238EAC8FBD910CB413CFF207029BF37D9C8EC`
- `GLIM4_02_REPP_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-27.md`
- `GLIM4_02_SUCCESS_FAILURE_ROOT_CAUSE_AUDIT_2026-08-27.md`
- `GLIM4_02_INFORMATION_RATE_HIERARCHY_PRE_EXPERIMENT_REDUCTION_2026-08-27.md`

