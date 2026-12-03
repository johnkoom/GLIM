# 문서 품질·동결·비용 audit 부품

이전 합성 BUNDLE을 읽어 학습 없이 채점한다. FIT3문서와 CHECK2문서 문자열은 기존 계약 그대로다. 문서 ID는 FIT0/1/2, CHECK100/101로 구분한다. bundle 부모 count가 FIT의 재집계와 같은지 검사한 뒤 원본 bundle/codec/입력 digest를 동결 sidecar에 저장한다. 원본은 변경하지 않는다. 자연 자료/count/parent는 읽지 않는다. fit0회.

품질 기준은 NATIVE가 R/FIXED/LAST/HAN/SHUFFLE 각각보다 전체 원문0.002BPC 이상 좋고, 문서 재표집2000회 seed20261012에서 최강 대조 대비 이득의 2.5% 하한이0보다 큰 것이다. JAMO는 같은 정보 계산 일치 대조이므로 품질 승리 대상으로 넣지 않는다. 합성2문서의 bootstrap을 자연 통계 증거로 사용하지 않는다. artificial 동일/양성/음성 행으로 gate 로직을 검사하고 실제 합성 점수도 보존한다.

누락 행/출력 변경/중복 위치/문서 ID 겹침/모델 digest 변경을 거부한다. input 준비·codec/bundle 읽기·부모 확인·freeze 저장·재로딩·조회·audit의 wall time과 저장 bytes를 각각 기록한다. 기존 학습을 재실행하지 않아 이번 비용은 학습 제외 partial cost다. 비용 우위와 complete total cost를 주장하지 않는다.

CPU child1, 30초/256MiB, artifact8MiB/log2MiB, 1회/자동재실행 없음. 결과와 비용을 관문 전에 기록한다. 통과하면 자연 driver의 실행 계약에 필요한 실제 입력/노출/자원/종료를 구체화한다. 자연 실행은 이번 계약에 포함하지 않는다. 단계100/83/0/0/0/0 유지.
