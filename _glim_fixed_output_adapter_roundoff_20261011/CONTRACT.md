# FIXED 비활성 문맥 수치 차이 진단

원본 `_glim_fixed_output_adapter_20261011`의 ERROR/START/code/log를 보존한다. 전체 한글 확률 및 질량 관문 다음 비활성 문맥의 float exact equality에서 실패했다. 실제 차이는 원본에서 저장하지 않아 아직 원인을 확정할 수 없다. 동일 fixed.py, 자료, 조건을 유지하고 비활성 문맥의 두 값을 관문 전에 저장한다. 이 조건은 다른 비한글 비교와 같은 절대 차이 1e-15를 사용한다. 차이가 더 크면 IMPLEMENTATION_MISMATCH로 남기며 추가 자동 재실행하지 않는다.

3개 고정 histogram/전체 한글 및 비한글/EOS 출력의 원래 비교를 함께 유지한다. 자연 자료/부모를 읽지 않고 저장 TRUE count 2개와 codec만 읽는다. coefficient fit/튜닝0. child1, 남은 시간29.5초 이내(감시 상한29초)/256MiB, artifact8MiB/log2MiB. 1회 진단. 새 언어 가설이나 성능 실험이 아니다. 단계100/83/0/0/0/0과 GOAL active 유지.
