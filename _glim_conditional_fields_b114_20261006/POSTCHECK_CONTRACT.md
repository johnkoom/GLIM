# B114 감사 범위 보강

MAIN/AUDIT 완료 후 단일 레드팀이 감사 표기 범위를 지적했다. 원래 AUDIT의 unseen_C_CV_fallback_cases는 실제 C미관측 사건 수이고, gate0은 예측함수의 runtime호출이 아닌 혼합식 대수확인이었다. 원본 감사/코드/LOCK/모델/부모/코덱/순열/결과를 수정하지 않는다.

남은 원래 AUDIT30초·총60초 안에서 별도 최대5초 CPU1thread256MiB syntheticCount 검사를 실행한다. 원문 학습·채점·문턱 변경은 없다. C미관측, C관측/CV미관측 두 경로에서 T조건부분포의Rprior 복귀를 실제 structured함수로 확인한다. predict함수의 모듈 상수 GATE를 메모리에서0으로만 바꿔5고정query에서R복귀를 확인하고 finally로원복한다. 저장된모델/파라미터에는변경없다. ctx통계가없는runtime복귀도확인한다. 실제runtime체크결과는POSTCHECK에따로기록하며최초감사가이미그검사를했다고소급표현하지 않는다.
