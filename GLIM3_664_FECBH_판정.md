# GLIM3-664 Family/Exposure-Calibrated Body Handoff 판정

## 결론

**FAIL — ㅋ cold-start 실패는 exposure calibration으로 예측되지 않는다.**

- 648 계약 SHA, 동일 exact-memory, step0·endpoint, 누출 0, finite 통과.
- calibration은 ㅋ TRUE alpha를 exposure 0/1–3/4+ 모두 `1.0`으로 선택했다.
- test TRUE combined는 generic `4.68070`, ㅋ `4.09981`; 663보다
  `-0.00394/+0.00000 BPC`로 개선 없음.
- generic TRUE-TOKEN 우위 `+0.02983`로 0.03 문턱 미달, ㅋ 소유권도 그대로 실패.

노출 횟수 자체가 아니라 calibration 문자와 test 문자 사이의 구조적 이동이 병목이다.
family/exposure alpha 축을 닫는다. 다음은 occurrence 평균이 아니라 donor 문자별 gain을
균등화하고 공유 초·중·종 키의 하위 분위 신뢰도로 cold GLIM을 켜는 보수적 장부를 시험한다.

코드 SHA256: `11b1610eb6c1f57bd762c610a6070fcc966c3fcd112b9323e8eeedcd204638bb`.

