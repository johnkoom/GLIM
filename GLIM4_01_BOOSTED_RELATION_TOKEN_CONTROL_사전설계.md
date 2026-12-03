# GLIM4-01 boosted relation TOKEN control

## 목적

현재 최고 `GLIM4_01_BOOSTED_RELATION_LAWS_SMALL.json`의 성능이 GLIM 코드 배치 원리에서 나오는지 검증한다.

## 고정 계약

- 모델과 학습기: 4-round boosted isolated adjacent-XOR 모델을 그대로 사용한다.
- 데이터, 분할, 표본 수, 상태폭, 트리 하이퍼파라미터: 기존 100K 결과와 동일하게 고정한다.
- TOKEN 대조: GLIM `(code, length)` 멀티셋을 보존하고 한글 문자 전체에 전역 무작위 재배정한다.
- 빈도대 보존은 하지 않는다. 문자 ID나 임베딩은 입력하지 않는다.
- 기존 TRUE 결과 파일의 코드 SHA와 설정이 현재 실행과 정확히 맞지 않으면 중단한다.
- 출력은 새 파일만 만들고 기존 결과는 덮어쓰지 않는다.

## 사전 판정

- `TOKEN_BPC - TRUE_BPC >= 0.15`: GLIM 코드 배치 소유권 강한 통과.
- `0 < TOKEN_BPC - TRUE_BPC < 0.15`: 방향만 양수, 보류.
- `TOKEN_BPC <= TRUE_BPC`: GLIM 코드 배치 소유권 실패.

이 대조는 GLIM 배치 원리의 소유권을 검사하며, 임의의 토큰 모델 전체를 이겼다는 뜻은 아니다.
