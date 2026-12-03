# 같은 단계② 레드팀의 읽기 검토

검토자 /root/glim_stage2_redteam. 두 차례 모두 코드·기록 읽기만 했다. 실행·수정은 하지 않았다.

첫 검토에서 B26의 OR 어절 요약 실험을 추가로 찾았다. OR/XOR의 순서불변·충돌 반례와 홀짝 혼동을 지적했다. 따라서 OR/XOR 누적을 새 주후보로 인정하지 않고 대조로 남겼다. B87 및 B135뿐 아니라 B26/DHBA/Cycle15를 계보에 추가했다.

새 함수 합성은 B26과 실제로 다르지만,4개의Boolean함수인2상태 유한 변환이다. 새 대수·GLIM독점원리를 주장하면 안 된다. 같은 first/last·길이·multiset을 가진 내부 순서 반례는 수학적으로 맞다.

지적1: min(mask,complement)를 제거 기준으로 쓰면 한 truth-table 좌표의 보수화가 함수 법칙을 바꾼다는 점을 놓친다. 동일 FIT mask만 제거하도록 수정했다. 미래 동치는 주장하지 않는다.

지적2: LENGTH_PARITY는 두 bit를 읽지 않는데132회 pair탐색·bit주소벌점을 붙이면 대조를 약화한다. 별도 fit_fixed_control의 단일 후보로 바꾸고 탐색·주소벌점을0으로 했다.

지적3: 모든 어절 함수는 마지막 상수 resetter와 이후NOT홀짝으로 환원된다. source가상수면이전어절을지운다. 이 범위를 PREPARATION에 명시했고, 독립 검사 코드에 reset/suffix 동치 검사를 준비했다. 실행하지 않았다.

SOURCE/CONTEXT/PAIR와 정규화된강한ADDITIVE, ROOT·SOURCE_FULL, 동일유효집단VALID_CONST가 필요하다. 현재ADDITIVE·부모통합·전체감사·실행계약은미구현이므로NOT_READY다. 예측을 먼저 하고 관측을 소비하는 순서는 소스상 일치한다. 자연어 상태·선택법의 런타임 통과를 확인한 것은 아니다.
