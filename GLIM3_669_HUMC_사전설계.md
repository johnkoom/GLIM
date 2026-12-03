# GLIM3-669 Hierarchical UNK-Mass Composer 사전설계

668의 실패 원인은 known-token joint softmax를 건드린 것이다. 669는 body의 known-token
확률을 정확히 보존하고, body가 `<unk>`에 준 질량만 162개 미관측 한글 안에서 초·중·종
composer로 재분배한다.

`p(known)=p_body(known)`, `p(unseen c)=p_body(<unk>)*q_component(c|h)`.

- 기존/666/667 문자를 모두 제외한 새 cal/dev/final 54/54/54자.
- body와 composer 학습에서 162개 raw target은 모두 제외·UNK remap.
- composer는 known Hangul target만 학습하고 TRUE/TOKEN/빈도대 SHUFFLE 동일 용량.
- cal은 temperature, dev는 uniform-expert alpha, fresh final은 뒤에 한 번만 평가.
- 1x gate: uniform 대비 `+0.50`, TOKEN/SHUFFLE 각각 `+0.10 BPC`, CI 양수,
  clean-stream 정확 환산 `+0.002 BPC`.
- 통과 전 4배·3시드 금지.

Claim boundary: open-vocabulary unseen Hangul 출력용 계층 softmax다.

## 스모크 후 봉인값

- code SHA256: `a101ed1080a41abda93bf74b6b07f27bfe63958ba2f02e710ee83154b6a846d3`
- cal/dev/final chars SHA256: `f19d596b6b68180379292a94a47387d31a514836fb0eb76f840e22d8db7631f7` / `c8521e3f039dd077b66ddf57d9b64def16c45e1a31354e90d000ffe55f311c36` / `94d0b72a5086467ceba95c8fda257c92cfcfb82d2f40b3510ed31a309aac6037`
- final occurrence count: `2390`; old/666/667/상호 overlap 전부 0
- body 225,216 params; composer arm별 2,129 params, 초기 파라미터 오차 0
- holdout remap leak 0, known-token probability change 0 by construction, finite
- smoke: `HIERARCHICAL_UNK_COMPOSER_SMOKE_PASS`, final loss 미평가
