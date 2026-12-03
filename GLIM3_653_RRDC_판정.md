# GLIM3-653 Row-Routed Dual Composer 판정

## 결론

**FAIL — 두 출력 전문가의 공유-body 다중손실 조합을 봉인한다.**

- combined TRUE `7.07177 BPC`, TOKEN 대비 `+0.90738`, SHUFFLE 대비 `-0.24221`.
- generic TRUE는 TOKEN 대비 `+1.02772`지만 SHUFFLE 대비 **`-1.14382`**.
- ㅋ TRUE는 TOKEN/SHUFFLE 대비 `+0.78703/+0.65940`으로 두 게이트를 통과했다.
- step0 차감 learned ownership도 `+0.64746/+0.50800`으로 양수였으나 최종
  SHUFFLE 절대순위가 뒤집혀 승격 불가다.
- known dense `6.03730/6.03827/6.03903`, 누출 0, 동일 파라미터 78,562,
  비정상값 0으로 구현·보존 감사에는 이상이 없다.

649와 652를 한 body에 동시에 태우자 ㅋ address 신호는 유지됐지만, 652 단독에서
SHUFFLE 대비 `+1.51947`이던 generic C/J/T 신호가 `-1.14382`로 붕괴했다. 다만
653은 652의 component weight도 `0.25→0.125`로 바꿨으므로 원인을 gradient 간섭
하나로 단정할 수 없다. beta·loss weight 재튜닝은 하지 않는다. 다음 허용 검증은
649·652의 원래 손실과 독립 body를 그대로 보존해 추론 때만 합치는 한 판뿐이다.

코드 SHA256: `561284ad529ef760c284669aa57fb4aef0304e15dd16b1c760ec7a6aa33f60e9`.
