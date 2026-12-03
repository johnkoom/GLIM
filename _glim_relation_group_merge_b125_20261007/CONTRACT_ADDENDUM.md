# B125 실행 전 레드팀 반영

자연 실행0, main WATCH0인 준비 단계에서 추가한다. 최초 LOCK와 core/audit는 `_01_before_policy_clarification` 사본으로 보존한다. 이후 최신 source와 이 추가 계약을 다시 잠그고 한 번만 실행한다. 결과를 보고 바꾸는 수리가 아니다.

1. 종성 없음의 합법 주소0은 정상 source다. 최근 한글 없음은 -1이며 비활성이다. PROP에서 관측되지 않은 종성값은 고정 pooled fallback. 그룹은 관측 source에서만 시작하며 seen_sources·fallback_sources를 기록한다. 문서 제외 뒤 count0인 학습 그룹은 chain prior로 R를 낸다. A 배포에서 count0인 주소는 pooled fallback으로 읽는다. A에서 MERGE 그룹 자체는 추가하지 않는다.
2. 합치기는 다른 그룹·R·tau·pooled count를 변경하지 않는다. 재사용하는 것은 원시 예측 gain이며 그룹 수 설명 벌점은 포함하지 않는다. scalar gain만 캐시한다. 감사는 영향 없는 사건 로그 불변과 캐시 gain 재계산을 추가 확인한다.
3. 원 계약의 S(28,K)는 fallback이 있을 때 분할 셀 수를 누락할 수 있다. **학습 그룹 K에 PROP 미관측 주소 집합이 있으면 1을 더한 K_eff로 S(28,K_eff)를 계산**한다. NONE 설명 벌점0. 전체28값 분할 회계이며 탐욕 경로의 실제 후보 수·유의 확률·최적 MDL 증명은 아니다. CONF 각 후보에 K_eff와 support/gain/document-sign 탈락 이유를 별도로 기록한다. fallback은 전체 pooled 장부를 쓰므로 희귀 fallback source 수16을 요구하지 않는다.
4. TRUE/JAMO의 canonical 종성 ordinal로 동률 순서를 맞춘다. JAMO는 Unicode로 독립 계산한다. 두 동치 모델의 합치기·CONF·최종 확률 동치를 검사한다. 같은 인덱스는 학습 의미벡터가 아니다.
5. 활성 사건이0이면 NONE, pair평가0. 합성 empty 대조를 추가하고 정수형 빈 색인을 명시한다. 자원 한도·자료·효과 문턱·자연 실행 횟수는 원 계약 그대로다.
