# GLIM4-P 연속탐색 Cycle 168 — consolidation replay와 generative-law birth의 분리

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__CONSOLIDATION_TRAINS_A_SUPPLIED_VECTOR_GENERATOR_AND_RETAINS_EPISODIC_RESIDUALS`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU_EXPERIMENT = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE
```

## 사용자 지시·활성 GOAL 잠금

```text
목표:
  GLIM 문자-비트와 합법 실행·조립이 embedding 전처리로 소실되지 않은 채
  동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 predictor를 찾는다.

반드시 지킬 것:
  episodic store, semantic model, retrieval index, replay compute를 모두 비용에 포함하고
  State/Write/Compose/Read/Credit/LegalOutput과 TRUE/SHUFFLE/TOKEN을 분리한다.

하면 안 되는 것:
  replay·sleep·consolidation이라는 이름을 shared content law의 생성 메커니즘으로 오인하거나,
  VAE/Transformer latent vector를 무벡터 GLIM 의미상태로 바꿔 부르지 않는다.

이번에 허가된 범위:
  새 consolidation 문헌의 이론감사만 한다. 코드·CPU 학습·GPU는 열지 않는다.
```

Cycle167은 고용량 attractor도 총 hidden unit·synapse·pattern을 세면 relation-count ledger가 남는다는
회계 관문을 고정했다. 이번 질문은 hippocampus의 빠른 episodic memory를 cortex의 느린 semantic law로
consolidate하면 Cycle166의 `joint generative content law`가 자생하는지다.

## 기존 실패계열 중복 차단

- HTM/SDR는 Cycle122가 동일 active-dendrite 원문까지 감사해 sparse context-segment ledger로 닫았다.
- surprise-gated Write는 F5, GBSL, GIRH, deferred causal consolidation에서 의미 중요도와 불일치했다.
- replay/cache는 exact address가 주어지면 성공하지만 autonomous address/query birth가 없었다.
- recurrent/dynamic SPN과 online probabilistic-circuit structure learning은 Cycle47/RPC에서 이미 닫혔다.

따라서 이번 문헌은 새 memory medium 후보가 아니라 `episodic residual -> reusable semantic law` 변환의
실제 인과기구가 있는지만 본다.

## 새 문헌의 실제 양성

2026 Nature Communications의 `Hippocampo-neocortical interaction as compressive
retrieval-augmented generation`은 다음 구조를 구현한다.

```text
hippocampal memory bank:
  specific episodic memories를 압축해 저장하고 관련 memory를 working context로 retrieval

neocortical generative network:
  replay된 episodes를 학습해 일반 semantic knowledge와 schema를 형성

recall:
  compressed episodic trace + semantic generator -> reconstructed episode/prediction
```

논문은 predictable schema로 재구성 가능한 정보와 episode-unique/surprising detail을 분리해 저장하면
episodic memory 부담이 줄고, consolidation이 진행될수록 semantic generator가 더 많은 구조를 담당한다고
보인다. 이 `shared law + unpredictable residual` 분리는 GLIM에도 보존할 가치가 있는 양성 원리다.

출처: https://www.nature.com/articles/s41467-026-74357-6

선행 2024 Nature Human Behaviour 모델은 이 구분을 더 구체적으로 구현한다.

```text
fast teacher  = Modern Hopfield autoassociative network
slow student  = Variational Autoencoder generative network
semantic code = latent-variable vector
residual      = poorly predicted sensory details
training      = hippocampal replay의 teacher-student reconstruction
inference     = latent-space vector arithmetic와 decoder reconstruction
```

출처: https://www.nature.com/articles/s41562-023-01799-z

## replay는 law constructor가 아니다

문헌의 압축은 다음 인과사슬에서 나온다.

```text
이미 정한 generative model class(Transformer 또는 VAE)
  + episodic examples/replay
  + reconstruction/prediction training
  -> model parameters가 common statistical structure를 근사
  -> model이 설명 못한 details만 episodic store에 잔류
```

여기서 replay는 표본을 다시 공급하는 학습 schedule이다. 어떤 변수·관계·query를 shared semantic law로
묶을지 결정하는 표현력은 Transformer/VAE latent model이 가진다. replay 자체에는

```text
raw bits -> address
raw bits -> content transform
current context -> inverse query
```

를 정의하는 새 대수가 없다.

따라서 VAE/Transformer를 제거하고 replay만 남기면 episodic examples를 반복하는 장부다. episodic bank를
제거하고 generator만 남기면 기존 vector LM/generative model이다. 둘을 붙였다는 사실은 새 GLIM law birth가
아니다.

## total memory·compute 회계

정직한 총계는 다음이다.

```text
L_total
  = L(generative-model parameters)
  + L(episodic compressed traces)
  + L(unpredicted residual details)
  + L(retrieval index/query representation)
  + replay/consolidation compute
```

2026 모델은 Transformer-based LLM과 RAG를 사용하고 stored trace가 vector form일 수 있음을 명시한다.
2024 모델은 MHN memory unit, VAE latent vectors, stored sensory residual을 사용한다. 압축률은 generator가
실제로 설명한 규칙성만큼 생기며, unpredictable detail 정보는 없어지지 않는다.

이는 Cycle155/156의

```text
form/shared law + behavior exceptions + data residual + model/search
```

MDL과 같은 경계다. 새 문헌은 이 분해가 생물학적·계산적 memory 모델에서도 유효하다는 독립 양성이지만,
GLIM proper-part가 semantic generator를 더 짧게 만든다는 증거는 아니다.

## GLIM 이식 종이후보의 환원

가능한 이식은 다음이다.

```text
GLIM Consolidator:
  raw GLIM event를 episodic bit store에 쓰고,
  replay로 shared GLIM rule bank를 학습하며,
  rule이 설명한 event는 store에서 제거한다.
```

하지만 `shared GLIM rule bank를 학습`하는 연산을 채우면 기존 삼분기로 돌아간다.

```text
dense/latent generator     -> Transformer/VAE/RNN/SSM vector body
context별 rule/exception   -> CTW/PPM/table/episodic ledger
symbolic rule search       -> Boolean/ILP/anti-unification/program synthesis
probabilistic circuit      -> fixed routing 또는 growing SPN/PSDD circuit
```

replay frequency, sleep phase, residual threshold, deletion schedule은 어느 갈래의 상태대수도 바꾸지 않는다.
따라서 튜닝 후보로 열지 않는다.

## 여섯 메커니즘·근본·형식·공학 판정

```text
State:
  episodic memory bank + vector generative network + retrieval/working context다.

Write(address,value):
  one-shot episodic write는 가능하지만 address와 conceptual code는 MHN/RAG/latent encoder가 제공한다.
  raw GLIM next-loss에서 address/value가 공동 출생하지 않는다.

Compose(S_A,S_B):
  memories를 합쳐 재학습할 수는 있으나 parameter update는 순서·optimizer에 의존한다.
  S(A++B)=Compose(S(A),S(B))인 exact bounded summary가 없다.

Read(query,state):
  RAG retrieval 또는 autoassociative nearest-pattern read 뒤 generator가 복원한다.
  current GLIM legal query가 한 relation value를 직접 선택하는 read가 아니다.

Credit:
  replay reconstruction/prediction loss는 semantic model 학습에 유효하다.
  그러나 GLIM-specific address/content/query law의 credit는 없다.

LegalOutput:
  2026은 token LLM, 2024는 sensory decoder다. GLIM legal joint distribution은 제공하지 않는다.

근본 구조:
  raw GLIM bit는 vector encoder 앞 input으로만 둘 수 있어 목표의 소실 금지에 걸린다.

형식:
  schema와 residual 분리는 타당하지만 residual-free exact recall은 보장하지 않고 distortion을 인정한다.

공학:
  episodic bank가 줄 수는 있으나 Transformer/VAE, vector index, replay compute를 함께 센 실측이 필요하다.
```

## 판정과 새 필요조건

```text
맞음:
  fast episodic store와 slow generative schema를 분리하고, predictable content는 생성하며
  unpredictable residual만 저장하는 것이 memory를 줄이는 유효 원리다.

틀림:
  replay/consolidation 자체가 semantic relation law를 발명한다는 주장.
  vector generator와 episodic RAG를 GLIM bit memory로 이름만 바꾸면 새 알고리즘이라는 주장.

미확인:
  raw GLIM proper-part와 next-loss만으로 semantic law constructor가 생겨
  total MDL을 matched TOKEN/SHUFFLE보다 줄이는지.

판정:
  NO_NEW_HYPOTHESIS__CONSOLIDATION_TRAINS_A_SUPPLIED_VECTOR_GENERATOR_AND_RETAINS_EPISODIC_RESIDUALS
```

다음 consolidation 후보는 replay schedule이 아니라 **law constructor 자체**를 먼저 제시해야 한다.

```text
LawBirth(raw GLIM events, next-loss)
  -> reusable address/content/query law

필수:
  vector embedding/teacher/pretrained model 없음
  State/Write/Compose/Read/Credit/LegalOutput 완결
  law + episodic residual + retrieval index + replay compute의 total MDL
  natural nonlocal mass >= 5%
  TRUE - best(SHUFFLE,TOKEN) >= 0.03 BPC
```

이 식이 없는 sleep/replay/consolidation 후보의 코드·CPU·GPU는 계속 닫는다.
