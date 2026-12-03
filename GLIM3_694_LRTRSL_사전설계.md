# GLIM3 694 LR-TRSL 사전설계

693의 68개 부분주소 상태격자는 TF보다 `+0.61216 BPC`였지만 wall time이 `4.09x`라
공정한 승자가 아니었다. 694는 같은 주소 원리를 유지하고 bank value 폭만 120에서
32로 줄인다. 절약한 파라미터는 FFN에 재배치해 총 파라미터를 맞춘다.

팔은 TF, GI, TRUE, SHUFFLE다. GI는 초·중·종 bank에 아무것도 쓰지 않으며 같은
연산·파라미터를 쓴다. TRUE-GI는 조립식 부분주소 격자의 인과, TRUE-SHUFFLE은 실제
한글 배치의 추가 소유권이다.

승격선:

- 파라미터 차이 절대값 `<=0.5%`
- wall time ratio TRUE/TF `<=1.25`
- `TF-TRUE >=0.15 BPC`
- `GI-TRUE >=0.15 BPC`
- TRUE가 SHUFFLE보다 나쁘지 않을 것

실패 시 bank 폭·FFN을 재탐색하지 않는다.

