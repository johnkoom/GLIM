# B88: 강한 부모를 보존하는 동적 전체 어절 프로그램 확률 연결

현재 묶음은 data-free 법칙·학습 gradient의 구현 진단이다. 자연 corpus·새 자연학습·GPU·독립 성능 평가 없음. 목표를 이 부품으로 축소하지 않는다.

## LM 장점과 원인 경로

canonical 과거 어절의 전체 내부 필드 → 재사용 가능한 필드 프로그램이 여러 입력 값에서 서로 다른 전체 어절 생성 → 강한 부모의 원문 확률을 유지한 조건부 경쟁 → 고정 literal 사전 밖 출력도 같은 프로그램으로 학습·호출 → 이후 자연 미노출 단어/문서 전이·문맥 축적·통합·총비용·Transformer 비교.

B87 종료 결과를 seed/shortlist/bit수로 다시 맞추지 않는다. B85~B87의 unigram geometric NONE+128literal 배경과 B77의 autoregressive 원문+COPY 배경이 다르다. 분할/학습량이 다르므로 그 BPC 차이로 모델 표현의 인과 효과를 확정하지 않는다. 다음 자연 검사의 부모는 강한 기준선과 같은 조건이어야 하며 θ=0이면 그 부모의 확률에 그대로 복귀해야 한다.

범용 finite-support exponential tilt다. 새 수학·관계 발견·의미역할·GLIM 소유권 발명이 아니다. B83/84의 한 다음글자 필드 tilt, B86의 고정 latent128action odds, B76의 single-glyph TRAIN지원 검사와 달리, history별로 다른 **전체 어절 출력값** 위에서 부모의 실제 관측 확률을 보정한다. 같은 일반 수식을 쓴다는 것과 닫힌 실험의 재실행은 구분한다. passive automata/register 학습·HCTW/DCL/ELCC/suffix/cache/AREM/BCTM 봉인은 재개하지 않는다.

## 실제 계약

- State: 과거 전체 어절 canonical58 tuple, 프로그램 설명, θ, 부모 API. 미분 계수는 확률 통계이며 입력 embedding이 아니다. 현재 테스트의 State는 제공된 값이며 자연 관계 State 발견 성공이 아니다.
- Write: 현재 부모·과거 source로 정답 전에 출력 집합/확률을 만들고 관측 뒤 negative logloss gradient를 프로그램 θ에 배분한다. 실제 온라인 optimizer/자연 규칙 선택은 이번에 구현하지 않는다.
- Compose: 서로 다른 프로그램 출력을 distinct word로 모으고, 한 출력에 해당하는 여러 f_p의 θ를 합한다. 이는 multiplicative tilt의 정확 합성이지 독립 latent-copy 질량합이나 사건 의미 합성의 증명이 아니다.
- Read: 프로그램 p가 source 전체 어절의 첫 또는 끝 글자의 전체 초/중/종성 필드 하나를 합법 값으로 교체한다. identity도 지원한다. invalid position/source는 불발한다. 주소 역할·프로그램 목록은 fixture에서 제공하며 자동 학습했다고 하지 않는다.
- Credit: f_p(w,h)=1 iff p의 정의된 출력값이 w. 각 p는 현재 h에 최대 한 출력을 가진다. grad_p=P_Q(w=output_p|h)−1[w_target=output_p]; 불발 프로그램 grad0. 조건별 프로그램 호출 학습·어느 source/절차를 선택하는가는 후속 미구현.
- LegalOutput: 부모 R(w,d|h)는 모든 non-whitespace word·whitespace/EOS 경계를 덮는 normalized joint. X(h)는 유한 distinct 프로그램 출력 word. a(x)=sum_{p:output_p=x}θ_p. Z=1+sum_x R(word=x|h)*(exp(a(x))−1). Q(w,d|h)=R(w,d|h)*exp(a(w))/Z, a=0 outside X. R(word=x|h)는 모든 경계를 합한 **정확 주변질량**이며 현재 실제 자연 부모 API에는 아직 연결하지 않았다. 임의 정답행 점확률을 주변질량으로 대체하면 틀리다.

정규화된 비음수 부모 확률·유한 프로그램 집합이면 Z>0이며 θ=0에 원래 부모. X밖의 신규 word/비한글/EOS도 지원에 남지만 R/Z로 변한다. 부모가0을 주는 출력에 새 질량을 만들 수는 없다. 프로그램은 현재 target으로 활성/생성하지 않는다. word와 boundary score를 임의 독립 분포로 새로 바꾸지 않는다. 단어 주변질량의 정확한 나머지는 부모 API도 제공해야 한다. 구현은 rest+각word의 양의 logsumexp로 계산하고 1+signed delta의 상쇄를 피한다.

R과 프로그램 특징이 고정이면 NLL Hessian은 Cov_Q(f)+ridge I로 양의 준정부호다. 따라서 θ 학습은 convex이며 positive ridge이면 strict convex다. 프로그램·부모 공동 선택의 전역성으로 확대하지 않는다. 자연 양성도 생성한 단어를 맞힌 결과인지 거짓 프로그램의 질량을 줄인 결과인지 분리해야 한다. 동일 COPY 출력 집합의 같은 tilt를 강한 대조로 둔다.

## 부품 진단 입력·판정

코드에 고정한 작은 finite joint 부모만 사용한다. (1) 한글 전체 필드 대체와 identity 중복, (2) 새 source 값으로 같은 프로그램 재호출, (3) invalid source/위치와 non-Han/EOS escape를 검사한다. 프로그램은 제공되며 이 fixture에서 선택·학습한 자연 의미 규칙이라고 하지 않는다.

독립 Unicode arithmetic field 대조와 canonical encode/decode 대조, joint 모든 atom 합1, 모든 경계의 정확 word marginal, θ0 부모복귀, 중복 output의 distinct합산 대 product 수식, gradient finite difference, 불발 gradient0, native 전체 어절 유지, past-only 호출을 확인한다. 성공조건: 최대 normalization/θ0 오류1e−12, gradient 차1e−6, canonical/Unicode 출력 일치. 실패는 IMPLEMENTATION_MISMATCH 또는 계약 반례이며 자연 NO_GAIN이 아니다.

부모 질량 누락·잘못된 점확률 사용의 음성 반례를 함께 기록한다. aliasing과 bulk marginal의 공유 비용은 구현·계측 전 미측정이다. 전역 θ 일치와 fixture normalization이 일반 LM의 부모 API/termination을 검증한 것이 아니다.

CPU 누적15초·128MiB·thread1, 최대3 fixture / 5program / 7joint atoms, grid·seed·자연 training 없음. fixture 수나 오류 허용을 결과에 따라 확대하지 않는다. 부모/규칙 유한합만 점검하며 실제 LM 총비용·글림 고유 품질·②완료를 주장하지 않는다. ①100%,②83%,③~⑥0대기·최종목표0, 원래goal활성.
