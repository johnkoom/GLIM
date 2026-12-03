# GLIM4-01 Counterfactual Structural Resonance 사전설계

exact pair XNOR memory는 bigram을 +0.3144 BPC 개선했지만 TOKEN과 동일했다. exact pair가
없는 18.2%에서는 canonical이 TOKEN보다 +0.1171 BPC 유의하게 좋았다.

새 구조는 두 기억을 분리한다.

- exact branch: 기존 bigram+raw-XNOR successor mixture alpha 0.5를 고정 성능 바닥으로 사용.
- structural branch: query와 **현재 GLIM64 frame이 완전히 같은 모든 memory 사건을 제외**한 뒤
  `[current, prev XOR current]` XNOR top-64에서 successor를 읽는다.
- 최종 structural alpha만 calibration에서 `[0,.125,.25,.5,.75,1]` 선택.

동일 현재문자 재검색을 금지하므로 structural branch는 다른 GLIM frame 사이 부분비트
공명만 사용할 수 있다. TOKEN도 같은 exclusion·예산·연산이다.

gate: exact branch 대비 TRUE +0.15 BPC, TOKEN-TRUE +0.15 BPC, paired CI 양수,
TRUE alpha 양수. 실패하면 raw weighted-Hamming structural attention 계열을 닫는다.
