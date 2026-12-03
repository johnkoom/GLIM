# GLIM3-650 Dense Open-Vocabulary Graft 판정

## 결론

**FAIL — token-ID 대조군을 이기지 못함.**

- TRUE unseen-ㅋ BPC `7.94174`로 active-vocab uniform `10.78627`은 크게 이김.
- TRUE vs SHUFFLE `+0.92402`, step0 차감 `+1.33606`.
- 그러나 TRUE vs TOKEN은 **`-0.30223`**. TOKEN random codebook이 더 좋았다.
- step0 차감 learned TRUE-TOKEN은 `+1.09260`이지만 최종 절대 순위가 반대라
  사전등록 final ownership gate 실패.
- known dense BPC는 TRUE `6.06197`, controls `6.05901/6.05939`로 보존.

구조 head가 학습한 ㅋ 변환은 존재하지만 calibration 표본에서 random codebook의
초기 행운을 안정적으로 넘지 못했다. 650 추가 시드·beta 확장·aux weight 튜닝은 금지한다.

코드 SHA256: `904063760b408d034ca94b35dab3eec241cfce2ad6c47a4c69887e3a508cd4c2`.
