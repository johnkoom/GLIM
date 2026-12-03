# postcheck 런타임 초기화 수정

첫check는numpy를먼저import하고B26 helper의thread 환경설정을뒤에실행했다. 본/독립감사는처음부터1thread 환경으로시작했지만,postcheck도같은설정을library import전에명시하도록수정한다. 첫check의working/private/commit상한은모두통과했다. 실제BLAS연산을한증거는없으며메모리차이의원인을thread수로단정하지않는다.

원래check/POST_LOCK/POSTCHECK와watch03을보존한다. 모델/결과/학습·감사코드/데이터/조건/표본은바꾸지않는다. POST_LOCK의check코드해시만갱신하고남은누적예산에서같은읽기집계를재검증한다. 원래숫자항목과수정check숫자항목은정확히같아야한다.
