# GLIM3-654 Original-Loss Independent Row Experts 판정

## 결론

**FAIL — 649+652 출력 전문가 결합 계열을 닫는다.**

- combined TRUE `6.87131 BPC`, TOKEN 대비 `+0.68735`, SHUFFLE 대비 `-0.10363`.
- generic TRUE는 TOKEN 대비 `+0.86493`지만 SHUFFLE 대비 **`-1.28741`**.
- ㅋ TRUE는 TOKEN/SHUFFLE 대비 `+0.50978/+1.08015`로 생존했다.
- step0 차감 learned ownership은 TOKEN `+0.30748`, SHUFFLE `-0.11991`로 둘 다
  `+0.50` 게이트를 통과하지 못했다.
- known dense `5.90524`, 누출 0, 동일 파라미터 342,530, 독립 storage,
  initial/final/parameter finite 감사 모두 통과했다.

649와 652를 원래 손실·독립 body로 복구해도 generic row가 SHUFFLE에 다시 졌다.
따라서 653 실패를 단순 공유-gradient 문제로 볼 수 없고, 서로 다른 score geometry를
한 softmax에 beta로 접합하는 계열 자체가 안정적인 GLIM 소유권을 만들지 못했다.
beta grid 확장, loss weight, 추가 시드로 구조 실패를 튜닝하지 않는다.

코드 SHA256: `9e714120541fb13698576298348d8cbaffee7be4298f646a90252e6f7a68834d`.
