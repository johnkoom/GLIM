# GLIM3 696 GBSR 사전설계

**GBSR = GLIM Bit-addressed Successor Recurrence**

## 핵심 연산

각 층은 현재 hidden을 현재 글자 주소에 저장하지 않는다. 이미 관측된 인접 사건
\`x[i-1] -> x[i]\`를 GLIM 초·중·종 부분주소별 관계 기억에 쓴다.

\`\`\`text
M[r,m,t] = decay[r,m] * M[r,m,t-1]
           + code_r(x[t-1]) outer value_r(h[t])

read_r[t] = code_r(x[t]) contract M[r,:,t]
\`\`\`

- \`r = G/C/J/T\`: 전체 흐름과 초성·중성·종성 부분주소
- \`m\`: 2~256 token을 덮는 로그 반감기 기저
- 값은 미래 정답이나 teacher가 아니라 시점 t에 이미 관측된 \`h[t]\`
- 현재 주소는 과거의 같은/부분 같은 주소 뒤에 실제로 관측된 후속 문맥값을 읽는다.
- C/J/T read의 쌍곱을 joint binder로 합치고 최종 출력은 joint token softmax다.

입력은 모든 GBSR 팔에서 동일한 canonical raw GLIM58 사영이다. 학습 token embedding과
position embedding을 쓰지 않고, 시간은 recurrence의 로그 기저가 담당한다.

## 이전 실패와의 비동형성

- 692 PPSR처럼 GLIM 원시명령으로 상태전이 행렬을 곱하지 않는다.
- 693~695처럼 \`현재 주소 -> 현재 hidden 평균\`을 쓰지 않는다. 주소와 값이 한 칸
  어긋난 관측 후속 관계다.
- 486~489처럼 동결 몸통 끝의 attention/cache 잔차가 아니다. 매 층의 주 문맥 연산이다.
- 496처럼 T x T 주의행렬이나 hard pointer를 만들지 않는다.
- exact token n-gram 장부가 아니라 C/J/T 부분주소가 공유하는 고정크기 recurrent state다.

## 동일조건 팔

- TF: 동일 데이터·schedule의 causal Transformer.
- GI: 같은 GBSR 몸통이지만 C/J/T 주소는 모두 sentinel. generic successor state만 남긴다.
- TRUE: canonical GLIM C/J/T 부분주소.
- TOKEN: 전체 한글 행을 무작위 완전이동한 부분주소.
- SHUFFLE: 학습빈도 8등분 안에서 완전이동한 부분주소.

TOKEN/SHUFFLE도 같은 token의 과거와 현재에는 같은 이동 주소가 붙으므로 exact 재등장
기억은 보존된다. TRUE 우위는 canonical 부분구조 공유에서만 날 수 있다. 모든 GBSR
팔은 파라미터, 초기화, 입력 GLIM58, 연산량이 같고 step0 logits가 정확히 같아야 한다.

## 1시드 관문

\`\`\`text
abs(params_TRUE / params_TF - 1) <= 0.5%
wall(TRUE) / wall(TF) <= 1.25
TF - TRUE >= 0.15 BPC
GI - TRUE >= 0.15 BPC
min(TOKEN, SHUFFLE) - TRUE >= 0.10 BPC
\`\`\`

finite, causal prefix, step0 exact, 실제 role 경로, provenance를 모두 통과해야 한다.
하나라도 실패하면 code 폭·반감기·FFN·gate를 조정하지 않고 계열을 종료한다.
통과할 때만 3시드와 데이터 4배 유지율을 연다.

외부 pretrained model, weight, embedding, teacher는 사용하지 않는다.
