# B96 — 전체 후보의 거리 독립 호출 학습

LM 장점: canonical 조립 연산의 학습 증거는 위치 간 공유하고 source/donor 위치 선호는 실제 전체 어절 손실로 학습한다. 경로는 B95 관측 분절 → 정답 전 전체 후보 → shared operator/source/donor Read → 관측 후 posterior Credit → 동결 TRAIN 내부 DIAG 손실이다. 전역 역할 선호이며 문맥별 의미 역할 발견까지 구현한다고 주장하지 않는다.

## 고정 입력·격리

기존 TRAIN만 사용한다. B71 registry parent_docs[0] FIT=[0,9,13,24,28,32,38,49,53,69,80,84,88], parent_docs[1] DIAG=[2,11,22,26,30,34,47,51,55,78,82,86,90]. 코드/계약/목록을 실행 전에 고정한다. 자료는 이미 노출된 연구용 TRAIN이므로 독립 최종시험이 아니다. source/history는 TRAIN_ROWS 원문과 전수 대조한다.

R은 FIT13문서만으로 U/c1/c2/u/RECENT의 기존 B89(alpha1/16/16/32/32) count를 새로 만든다. old MODEL/COUNT_ROUTE/lp/BOUNDARY/PARENTS는 학습·평가에 쓰지 않는다. FIT는 이 부모의 in-sample이고 OOF가 아니다. 경계 D는 모든 Unicode whitespace29+EOS30에 FIT count+1 평활한다. DIAG 자료가 bank 생성/채점 입력으로 읽힌 사실은 숨기지 않되 그 target는 후보/부모/경계/모델fit/관문에 사용하지 않는다. FIT model을 저장·freeze한 뒤 DIAG 품질 수치를 계산한다.

## State/Compose/Read/Credit/LegalOutput

State=과거 완료된 strict-Han8어절의 canonical58 코드와 원문 부모 상태. Compose 함수는 history만 받아 COPY8와 사전 FIELD28×56/SPLICE9×56=2072개 전체 호출을 만든다. FIRST/LAST/mask1..7/remove0..2/take1..3/거리0..7/a!=b, source len1..16/최소3 source는 B91대로다. discovery/17그룹 선택/정답 한글·길이 조건 없음. 유효하지 않은 호출은 R로 복귀하며 NONE도 항상 R이다.

action a의 분포는 invalid/NONE이면 R(w,d), valid이면 1[w=output(a)]D(d). 고정 action 전체의 softmax 확률 π_a를 두어 Q(w,d)=R(w,d)*sum_invalid π_a + D(d)*sum_matching_valid π_a. 같은 출력의 action 확률을 합친다. 비한글/빈 chunk/어떤 whitespace/EOS/오답 호출도 전체 원문 채점과 분모에 포함한다. 완전한 어절+경계 latent 호출이며 글자마다 호출을 바꾸지 않는다. 이 공동분포의 prefix 책임량을 구현한 온라인 생성기는 아직 별개다.

모든 arm의 초기 unnormalized NONE1, COPY합.25, program합.25. COPY_ONLY는 program을 NONE으로 접어서 NONE1.25, COPY합.25. 초기 score는 고정 b이고 δ0에서 시작한다.

SHARED score=b+operator37δ+source8δ+donor8δ, COPY8별도. FIXED는 모든2072 호출별 δ+COPY8. DISTANCE_ONLY는 operatorδ0 고정·source8/donor8+COPY8. COPY_ONLY는 COPY8만. NONEδ0 고정. 같은 실제 action score delta s=Fδ에 **λ1/2*sum_a(s_a²)**를 적용해 함수 공간의 벌점을 맞춘다. 계수 수마다 ridge를 별도로 매겨 실효 벌점이 달라지는 방식은 사용하지 않는다. 제한은 표현공간·자유도 차이이며 모델 용량이 같다는 주장은 하지 않는다.

Credit: 관측 후 전체 -log Q + action-score ridge를 최소화한다. logit 미분은 expected-action count minus posterior-action count, F.T로 공유 계수에 모은다. target가 후보에 없던 행도 NONE/invalid 책임량을 통해 모든 호출에 영향을 준다. 유효하나 틀린 호출은 likelihood0이다. 모든 후보는 정답 전에 이미 생성돼 있으며 맞는 donor 하나만 hard label로 고르지 않는다.

SciPy L-BFGS-B unconstrained δ: maxiter80,maxfun250,maxls30,gtol.0005,ftol1e-12,모든 arm 동일. **bounds 없음**, projected-gradient 문턱을 쓰지 않는다. 최종 maxabs raw gradient<=.001이어야 local convergence 인증, 전역최적 보증 아님. 각 callback 파라미터·loss를 저장하고 모든 최종 arm을 assertion 전에 저장한다. 미수렴이면 INCONCLUSIVE_OPTIMIZATION, DIAG 품질승패 판정 없음. θ0 복귀/normalization/미분/중복/invalid/비관계 Credit 검산을 포함한다.

## 고정 판정과 자원

DIAG 전체 글자+실제 경계+EOS 분모로 BPC/총bit 손실, 문서별 이득, 생성비복사/비관계/미등록 FIT word를 따로 보고한다. LIMITED_GAIN은 SHARED가 R/COPY_ONLY/FIXED/DISTANCE_ONLY 모두보다 전체 DIAG손실이 낮고, SHARED-R/COPY/FIXED/DISTANCE 네 비교 모두의 문서 bootstrap1000(seed9601)95%하한>0, DIAG 비복사 생성 target 지원>=20사건/5문서일 때다. 표본 미달 INCONCLUSIVE_TRANSFER_SAMPLE, 충분하지만 실패 NO_GAIN_IN_SHARED_ROLE_POLICY_SCOPE. 양성도 GLIM 고유 소유권·새 최종시험·Transformer 성공이 아니다. 자모/토큰 독립 학습과 총비용 우위는 별개 후속 주장 범위다.

CPU child 누적120초/main90+audit30,512MiB/thread1,실패 포함. 코드/계약/입력 hash를 실행 전 고정, model/cache는 audit 전에 hash 고정. EVAL내용읽기/새corpus/GPU/외부teacher/유료/봉인해제/같은B93 EVAL 재선택·재학습·재평가0. 예산초과는 실패 상태와 checkpoint를 보존한다. 문서/준비/레드팀은 child시간과 별도다. 진단 실패를 추가 감사/seed/ridge/grammar 노브 반복으로 처리하지 않는다.

①100%(4/4),②83%(5/6),③–⑥0%대기,최종목표0%,원래goal 유지.
