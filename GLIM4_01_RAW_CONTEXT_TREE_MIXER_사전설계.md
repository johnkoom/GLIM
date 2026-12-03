# GLIM4-01 Raw Context-Tree Mixer 사전설계

component event 확률을 글자 joint logit에 얹은 판은 10M에서 alpha 0으로 탈락했다.
구조를 별도 언어모델처럼 만든 것이 강한 raw bitflow와 충돌했다.

새 판은 몸통 자체를 바꾼다. 기존 order20/64 GLIM 비트 예측을 바닥으로 두고,
최근 `128/512/2048` raw 실행비트의 suffix context를 직접 추가한다. 대략 4/16/64글자다.
각 깊이는 다음 0/1 정수 횟수만 저장하고, count 비례 신뢰도로 짧은 문맥부터 긴 문맥까지
순서대로 섞는다. 별도 문자·jamo 확률, token vector, embedding은 없다.

한 번 나온 긴 context는 Bloom에만 기록하고 두 번째부터 exact table에 올린다. count는
16-bit saturating integer다. 10M은 table `2^24` + Bloom `2^28 bit`로 고정한다.
calibration 100K에서 base/mixer 확률 혼합 alpha `[0,.25,.5,.75,1]`를 고르고 다음
200K 전체 raw bit BPC를 판정한다.

이 판은 저렴한 몸통 생존검사다. TRUE raw gain `>=0.05 BPC`, alpha>0, drop `<0.10`,
incremental `<=512 MiB`, finite이고 TRUE가 두 대조보다 나빠지지 않아야 exact legal grammar
projection으로 간다. 최종 10M gate는 projected gain과 SHUFFLE/TOKEN margin 각각
`>=0.10 BPC`이며, 통과 전 40M·100M·모델·4-02는 금지한다.

