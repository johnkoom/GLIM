# GLIM3-706 GSH 판정

판정: `KILL_GSH_SCREEN_GATE_FAIL`

| arm | heldout BPC | TRUE 대비 |
|---|---:|---:|
| TF | 5.458463 | +0.530193 |
| BASE | **4.911435** | **-0.016835** |
| TRUE | 4.928270 | 0 |
| TOKEN | **4.923982** | **-0.004289** |
| SHUFFLE | 4.959790 | +0.031520 |

TRUE는 SHUFFLE만 `0.031520 BPC` 이겼다. 동일 최종 모델·학습량의 BASE가 TRUE보다
`0.016835 BPC` 좋고 paired CI95도 전부 음수다. TOKEN도 TRUE보다 `0.004289` 좋다.
따라서 canonical GLIM 구조가 dense 학습의 초기조건을 개선했다는 인과 증거가 없다.

파라미터 차이 TF 대비 `+0.2027%`, role step0/future error 0, final 750 step exact joint
CE, TRUE/BASE wall ratio `1.00017`로 기술 계약은 통과했다. 품질 실패이므로 3시드·4배
확장은 하지 않는다. homotopy 길이·곡선·loss scale·role 순서를 튜닝하지 않고 구조
curriculum 계열을 닫는다.

근거 SHA256:

- code: `d3b2e4fd6868f077420e2dba5f90b61e9281def0e34ada1a88b614bd1839df62`
- anchors: `5932b4b0c719a29e7906313d0706d0bbaf0ed1fd435fedf6abc3969b935f1c36`
- controls: `5a004e0cb90e27311972b22e72c14061e5cf418a3ca18ce8df84392eb343d54c`
