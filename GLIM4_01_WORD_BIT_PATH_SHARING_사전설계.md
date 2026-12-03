# GLIM4-01 Word Bit-Path Sharing 사전설계

순서 없는 fragment graph는 절대 `+0.177164 BPC`를 얻었지만 TOKEN 대비 `+0.012238`에
그쳤다. 이번 판은 모델 제작 전 정보감사다. 공백·문장부호 뒤에서 다시 시작하는 raw GLIM
bit trie를 학습하고, test 단어 중 train에 없던 단어의 bit 경로가 기존 단어 경로와 얼마나
공유되는지 측정한다.

- 문자·단어 ID는 seen/OOV 감사에만 쓰고 trie key/value는 raw GLIM bit와 0/1 횟수다.
- TRUE, 빈도대 SHUFFLE, TOKEN의 코드쌍 멀티셋과 trie 규칙을 고정한다.
- exact seen-word 성능이 아니라 OOV 단어 BPC와 trie read 비율이 주 판정이다.
- TRUE OOV BPC가 SHUFFLE/TOKEN보다 각각 `>=0.10`, 전체 global-bit 바닥보다 `>=0.25`
  좋아야 ordered word-path 알고리즘 제작으로 진행한다.
- 실패하면 word-prefix trie/PPM 계열을 만들지 않는다.
