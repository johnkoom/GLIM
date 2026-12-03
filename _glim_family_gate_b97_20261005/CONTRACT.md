# B97 — 가족 호출량과 내부 비트 재료 선택을 분리

LM 장점: 가변 출력이 필요한 때의 생성 호출량과 생성 시 canonical 필드/재료 선택을 서로 다른 책임량으로 학습해 전체 원문 손실을 줄인다. 경로는 B96 전체후보 호출 → 가족량/내부선택 분리 → 실제 우도Credit → FITfreeze → 노출TRAIN 내부DIAG 탐색측정이다.

## 고정·변경·자원

B96의 TRAIN FIT13/DIAG13/R/D/10382행×2081action BANK/2072문법/COPY8/NONE을 그대로 사용한다. 기존 BANK는 모든 history 후보를 정답 전에 생성하고 실제 canonical/Unicode와21,604,942cell 전수 검산을 통과했다. 입력은 B96 immutable CLOSURE/직접hash로 검증한다. 새 discovery/후보선택/문법/거리/부모/경계 변경0, EVAL/보호자료/newcorpus/GPU/teacher/유료/봉인해제0.

변경은 (a)확률의 정확한 가족×내부 분해, (b)가족 gate와 centered 내부 score에 별도 벌점을 적용하는 prior 가정이다. (a)만으로 성능이 바뀌지 않는 것을 검산한다. (b)는 구현 수리나 새로운 의미 원리로 주장하지 않는다. FIT 부모는 여전히 in-sample이다.

CPU child45초/512MiB/thread1(main30+audit15), 실패 포함. 준비/문서/레드팀은 child시간과 별도다. 실행 전 계약·코드·입력hash 고정, 결과/audit 이전 model/cachehash 고정. 제한 도달 시 원본/체크포인트 보존, seed/λ/문법 노브 반복 없음.

## State/Compose/Read/Credit/LegalOutput

State/Compose는 B96의 past strict-Han8어절 canonical code+부모 상태와 history-only generator다. None/invalid action은 R, 유효 COPY/GEN은 완전한 합법word와 모든whitespace29+EOS의 고정D를 공급한다. invalid도 내부 softmax에 남겨 R로 복귀하며 유효만 다시 정규화하지 않는다. 중복 word의 확률은 합친다. 현재 target/그 한글여부/후보hit는 Read 입력이 아니다.

NONE logit0을 기준으로 가족 γ=softmax(0,log.25+ηCOPY,log.25+ηGEN). COPY내부 ρCOPY=softmax(score8), GEN내부 ρGEN=softmax(score2072), πNONE=γNONE/πCOPY=γCOPYρCOPY/πGEN=γGENρGEN. COPY_ONLY는 GEN을 NONE으로 접어 gate 기준 log(.25/1.25)+ηCOPY다. 초기 내부는 uniform, GATE_FROZEN_B96만 B96 SHARED의 FIT학습 내부조건부 확률을 동결해서 사용한다. η0 초기 가족 NONE2/3,COPY1/6,GEN1/6; COPY_ONLY NONE5/6,COPY1/6.

Q=R*sum_invalid π + D*sum_target_matching π, 모든비한글/빈chunk/실제경계/EOS/오답/비관계 위치를 채점한다. σ=내부score−해당가족전체score평균으로 centered prior를 정한다. 벌점=1/2 sum(η²)+1/2 sum(COPY σ²)+1/2 sum(GEN σ²), λ1. FIXED와SHARED는 실제 centered 호출score에 같은 함수벌점이다. 고정 내부 arm은 σ를 학습하지 않고 gate벌점만 둔다. 같은 기하학·같은 모델 용량이라는 주장은 아니다.

가족gate 데이터미분=Nγfamily−sum posterior_family. 내부미분=ρaction*sum posterior_family−sum posterior_action, centered 벌점미분 σ를 더하고 공유F.T로 모은다. B96의 Nπ−posterior를 내부에 그대로 쓰면 틀린다. NONE 공통shift는0으로 고정한다. 내부의 상수이동은softmax/centered벌점에영향없어 계수 비식별성이 남으며 action분포와rawgradient로 인증한다. 전역최적 보증 없음.

L-BFGS-B unconstrained 동일maxiter80/maxfun250/maxls30/gtol.0005/ftol1e-12, 최종rawgradient<=.001. 모든callback/최종모델을assertion전에보존, 미수렴은INCONCLUSIVE_OPTIMIZATION/DIAG품질판정0. model을FIT에서freeze한뒤DIAG점수를계산한다.

## 사전 arms·관문

- GATE_ONLY: COPY/GEN내부uniform고정, gate2개만학습.
- GATE_SHARED: gate2+COPY8/operator37/source8/donor8내부학습.
- GATE_FIXED: gate2+COPY8/2072개별호출내부학습.
- COPY_ONLY: GEN제거, gate1+COPY8내부학습.
- GATE_FROZEN_B96: B96 SHARED조건부 COPY/GEN분포고정, gate2개만학습.

GATE_FROZEN_B96나GATE_ONLY의이득만으로관계선택개선이라고부르지않는다. GATE_SHARED가고정내부분포대조보다추가이득이있어야그근거다. B96원래모델도참고점수로재계산하지만낡은R/D/DIAG를다른독립시험처럼취급하지않는다.

모든10382행에서 B96 π를 γ/ρ로분해해 재구성한π/Q가원래와같은지확인한다. gate/내부/centered벌점미분의별도유한차분, 전체rawgradient/점수/CI/합법분모/중복/invalid·없는정답의음성Credit를검산한다. GEN prior gate와평균실제유효 GEN질량을따로기록한다.

표본은B96같은DIAG비복사생성가능82사건/12문서(사전20사건/5문서)다. LIMITED_GAIN은GATE_SHARED가R/COPY_ONLY/GATE_ONLY/GATE_FIXED/GATE_FROZEN_B96보다총손실1bit이상낮고문서bootstrap1000(seed9701)95%하한>0일때. sample미달INCONCLUSIVE_TRANSFER_SAMPLE,충분하지만실패NO_GAIN_IN_SEPARATED_FAMILY_ROLE_SCOPE. 자료는이미노출된TRAIN내부의반복개발평가이므로양성도탐색적이며독립새문서·구조소유권·Transformer성공으로승격하지않는다. 같은DIAG로λ/seed/arm/문턱을고르거나B93 EVAL을재선택·재학습·재평가하지않는다.

①100%(4/4),②83%(5/6),③–⑥0%대기,최종목표0%,원래goal 유지.
