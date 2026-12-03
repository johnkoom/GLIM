# B141 원리와 계보

2026-10-08 공식 문서를 직접 열어 확인했다. [statsmodels ConditionalLogit](https://www.statsmodels.org/stable/generated/statsmodels.discrete.conditional_models.ConditionalLogit.html)은 그룹별 절편을 조건부 우도에서 제거한다. [SciPy Fisher 비중심 hypergeometric](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nchypergeom_fisher.html)의 조합 계수와 odds 가중치 식을 확인했다.

이 원리에서 B141 식을 유도했다. source별 성공 총수가 같을 때 기본 log odds는 조건부 분자와 분모에서 소거된다. 실제 사건 패턴을 비교하므로 집계표 확률의 분자 조합 계수를 더하지 않는다. 학습된 반응으로 원문을 예측하려면 FIT에서 절편을 다시 추정해야 한다. 절편 소거는 예측에서 기본 빈도가 불필요하다는 뜻이 아니다.

B87의 Fisher 정보 대용점수, B139의 제공된 부모를 사용한 실제 우도, B140의 동결 프로그램 증거와 다른 학습 계약이다. 가까운 계보에서 정확히 같은 구현을 확인하지 못했지만 전 역사 비중복 증명이 아니다. 알려진 수학과 자료구조의 새 적용 질문이며 GLIM 고유 발명으로 주장하지 않는다.
