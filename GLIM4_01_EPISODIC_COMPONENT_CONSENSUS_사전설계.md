# GLIM4-01 Episodic Component Consensus 사전설계

## 먼저 확정한 구조 원리

완성 글자에 대한 모든 계산은 한글을 임의 ID로 다시 붙여도 보존된다. 따라서 exact
word lookup, exact successor copy, 긴 raw suffix만으로는 TRUE가 TOKEN을 본질적으로
이길 수 없다. 실제 structural advantage가 생길 수 있는 자리는 서로 다른 글자를
`초성·중성·종성`으로 나눠 통계를 공유하고 다시 합법 글자로 조립하는 연산뿐이다.

기존 부분주소는 글자 모양이 비슷한 문맥을 곧바로 같은 의미로 간주해 실패했다. 이번
가설은 역할을 분리한다.

1. 의미상 비교할 episode는 같은 **완전한 이전 word bit-path**로만 찾는다.
2. 이미 관측한 현재 word prefix와 같은 과거 successor만 남긴다.
3. 과거 successor들의 다음 완성 글자가 서로 다를 때만 초·중·종 표를 따로 합의한다.
4. 세 표를 곱해 과거에 없던 합법 글자도 조립한다.

즉 exact episode address는 “어디를 볼지”만 정하고, canonical GLIM component는 “서로
다른 과거를 어떻게 합칠지”를 정한다. 과거 raw bit를 그대로 복사하지 않는다.

## 고정 알고리즘

- 주소: `(이전 word의 전체 GLIM bit-path, 현재 word의 관측 완료 prefix bit-path)`.
- 상태: 최근 4,096 word transition, 주소당 최근 8개, source gap 최소 64글자.
- 값: 후보 다음 글자의 `cho/jung/jong` component count 세 개.
- 분포: 각 component의 training-corpus prior에 후보 count를 1 pseudo-observation으로
  더한 뒤 세 normalized marginal을 곱한다. 모든 19x21x28 조합은 합법 한글이다.
- 구조 전용 판정에서는 현재 target 완성 codeword가 후보에 하나라도 있으면 제외한다.
  따라서 exact copy나 token n-gram 적중은 점수에 들어오지 않는다.
- 후보 완성 codeword는 둘 이상 달라야 한다. 세 target component가 후보들 사이에
  각각 존재하면 `composed unseen`으로 센다.
- 모든 equality, 주소, prefix, 값은 GLIM code bits와 length로 실행한다. embedding,
  hidden vector, attention, 외부 모델은 없다.

## 대조군에서 달라져야 하는 이유

TRUE/SHUFFLE/TOKEN은 완성 codeword의 일대일 재배정이라 exact 주소 적중, prefix 적중,
후보 token 집합, target-unseen 사건이 모두 같다. 오직 후보 글자들 사이의 component
공유관계만 바뀐다. 따라서 TRUE의 component loss가 낮다면 그 차이는 generic episode
copy가 아니라 canonical GLIM 조립에서만 생긴다.

## 단 한 번의 기각 시험

- base corpus 10M에서 arm별 component prior를 만든다.
- 검증 `val[1.4M:1.5M]`은 100K warmup, `val[1.5M:1.7M]` 200K만 점수화한다.
- TRUE/SHUFFLE/TOKEN의 query와 storage는 완전히 동일하다.
- 사전 통과선:
  1. target-unseen 점수 사건 10,000개 이상.
  2. TRUE component consensus가 arm prior보다 `>=0.10 bit/char` 개선.
  3. 그 개선이 SHUFFLE과 TOKEN보다 각각 `>=0.10 bit/char` 큼.
  4. TRUE composed-unseen coverage가 두 대조군보다 각각 `>=0.05` 높음.
  5. query-event hash 동일, source/cap/causality/finite 전부 통과.

하나라도 실패하면 이 가설을 폐기하고 alpha, 후보 수, 주소 길이 변형을 반복하지 않는다.
통과할 때만 봉인 order64 base의 exact legal joint에 결합하는 다음 한 번의 모델 시험을
허용한다.
