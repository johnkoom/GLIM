# B41: 같은 source 조건의 여러 합법 출력 Fork를 공동 선택

2026-10-01. 작은 CPU 필요조건 진단. LM 이점 경로는 ordered GLIM의 source 부분조건 하나가 여러 합법 출력 분기를 함께 설명할 때, 그 조건의 저장·검색을 공유하고 전체 codeword의 예측 증거로 학습하는 것이다. 단계②에서 단일 Fork 선택기의 표현·증거 결합 한계를 판별한다.

기존 B36/B40 select/refit/log_ratio는 하나의 query만 채택한다. B34 Read는 여러 Fork 보정을 실행할 수 있으나 공동 학습/선택의 자연 검사는 아니다. 현재 질문은 각 Fork의 증거가 개별 비용에 못 미쳐도 같은 조건을 공유한 공동 규칙은 정당한 비용을 넘어설 수 있는가다. B40의 자연 실패 원인으로 미리 확정하지 않는다.

source는 canonical ordered State의 가나다/가라다 중간 frame bit44이다. 조건을 인공 제공한 부품 진단이며 문맥 발견·자연 성능·GLIM 고유성 검사가 아니다. 출력은 frozen canonical codec root의 두 실제 child Fork다. 양Fork와4개 coefficient를 모두 비용에 포함한다. old M1190,Nfit20000,Q최소6을 고정한다.

FIT은 source 각10000관측,각 Fork5000씩,source0에서 right55%/source1에서45%인 정수 빈도다. SELECT는 source 각4000관측,각 Fork2000씩,같은55/45 빈도다. 값은 공동 증거 필요조건을 구성하는 합성 반례의 사전 정의이며 자연 표본 결과로 고른 수가 아니다. 각 child의 양갈래에 양수 한글 부모 질량을 배분하고 총한글0.98/바깥bucket0.02를 보존한다. 선택되는 실제 글자는 각 branch의 첫 합법 leaf다. 두 Fork는 서로 다른 root 자식이므로 동시에 한 target 경로에 나타나지는 않으나 한 규칙의 전체 글자 예측 증거에 함께 기여한다.

Credit은 고정 parent 조건부 b에서 G/H를 적립하고 theta=clip(G/(H+1),±1)를 유지한다. candidate subsets는 NONE,왼child만,오른child만,둘 모두다. 관측 source의 same bit를 공유하며 Fork별 theta2개다. source 없는 ROOT는 대칭 빈도에서0이다.

모델 비용: source 주소 (C-1)log2M; Fork subset은 single/multi prefix1bit + single일 때 log2Q, multi일 때 log2(Q-1)+log2choose(Q,k). parameter 비용은 max(sumC*log2(3)+log2N,sumC*0.5log2N), inherited 종료1bit다. single은 B36 원래비용+single/multi flag1bit이며 비용을 사후 낮추지 않는다. joint는 같은 source 주소를 한번만 기록하되 모든 Fork와계수의 비용을 낸다. 단순히 예전 threshold를 낮춘 실험이 아니다. 이 비용은 이상적 log 길이의 선택 패널티이며 실제 저장·속도 이득의 증명은 아니다.

필요조건 PASS: 각 single gain은 B36 원래비용과 새single비용 양쪽에 미달, joint exact SELECT gain은 위joint비용 초과, NIL/이미부모가맞는조건은 미선택. Read는 전체11172한글의 양수·총질량·NULL복원·branch밖 유지·경로 logratio 합과 dense출력 일치. root+양child의 nested 보정에서도 원래 조건부 b의 logratio 합이 실제 joint Read와 일치해야 한다. 정수 N/G/H의 고정-parent chunk합성,출처 bit 교환,공유source 캐시를 검산한다.

독립 감사는 원래 code를 import하지 않고 저장 codec 배열/문자열 canonical 비트에서 부모·정수 빈도·계수·비용·선택을 재구성한다. dense prefix 곱셈으로 전출력 확률과 경로 합을 검산한다. 자연 FIT/CAL/DEV/HOLDOUT을 읽거나 학습하지 않는다.

CPU main15초+audit15초,실패포함합계30초,256MiB,thread1. 코드/계약/codec/encoder/기존비용식 hash 잠금 후 실행한다. 양성은 학습·합법출력의 합성 필요조건이며 자연 성능/소유권/새 발명으로 승격하지 않는다. ①100%,②83%,③~⑥0%·대기,목표0% 유지.
