# GLIM3-639 XL136 이진 구조잔차 body-transfer

봉인 GLIM136 H768 몸과 vocab head는 건드리지 않고, 768→58 증거 머리와
GLIM58 ±1 코드북 내적으로 만든 잔차만 출력 로짓에 더한다.

대조군은 같은 빈도대 안에서 GLIM58 행 소유권을 섞는다. true가 body와 shuffle을
모두 이겨야 글림 소유다. float 상한과 Q3 잔차를 함께 재며, 1M 사망검사를 통과할
때만 10M·3시드로 올린다.
