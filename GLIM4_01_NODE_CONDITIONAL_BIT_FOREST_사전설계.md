# GLIM4-01C2 문법노드 조건부 비트 결정숲 사전설계

## 실패에서 바꾼 한 가지

V2.1의 전역 Boolean clause는 65~230 bit 전 문맥을 실제로 읽었지만, grammar-node-only
기준보다 held-out 문자 BPC를 0.06855 악화시켰다. 원인은 현재 GLIM 문법 분기마다 다른
문맥 규칙을 하나의 전역 찬반 투표로 압축한 것이다.

## 등록 알고리즘

- 상태: 문자 시작 직전 마지막 256 raw GLIM bit.
- 문법: prefix-free GLIM trie의 현재 node. 강제 bit는 비용 0.
- 학습: node별로 raw lag bit 하나만 묻는 정수 leaf 결정숲을 만든다.
- 출력값: calibration split에서 센 leaf의 zero/one 정수 횟수.
- 추론: `history >> (lag-1) & 1` 분기와 정수 count 조회만 한다.
- float/log: split 후보 비교와 held-out BPC 보고 경계에서만 쓴다.

깊이 6, 최소 leaf 지지도, 별도 calibration 지지도를 강제한다. 따라서 전체 단어 bit열이나
token ID를 key로 저장하는 successor ledger가 아니다. 분기 lag가 65 이상인 leaf와
held-out leaf coverage를 따로 감사한다.

## 과거 실험과의 비중복

- 618: 3글자 문맥 ID를 미래 sketch와 랜덤 투영으로 상태화했다.
- 659/680: 부분주소 또는 token key로 후속 장부를 조회했다.
- 이번 판: ID·미래 sketch·랜덤 투영·후속 slot 없이 raw 과거 bit에 대한 Boolean 분기만 학습한다.

## 통과선

1. 상위 5,000 단어의 exact/model-state 충돌 0, weighted coverage 95% 이상.
2. TRUE 문맥 leaf가 grammar-node-only held-out BPC를 개선.
3. calibration/test leaf coverage가 25% 이상.
4. 실제 학습 split 중 lag 65 이상 존재.
5. 합법 생성, special 25% 미만, unique 10% 초과.

한 점 통과는 GLIM4-01 완성이 아니다. 통과할 때만 01D 소량학습 후보가 되고, 이후 같은
모델의 다점 규모곡선으로 간다.
