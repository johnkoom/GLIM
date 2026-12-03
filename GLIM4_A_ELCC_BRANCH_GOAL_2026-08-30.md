# GLIM4-A ELCC 분기 목표 잠금

작성일: 2026-08-30  
상태: `USER_SELECTED_A_BRANCH__AUTONOMOUS_EXECUTION`

## 사용자 선택

```text
A로 간다.
1M -> 10M -> 50M -> 100M 스케일을 검증한다.
승인 요구 없이 자율판단으로 계속한다.
```

## 분기 목표

큰 corpus-growing 빈도장부를 핵심 기억으로 허용한다. GLIM 문자→비트 실행과 prefix-free
합법 출력을 끝까지 보존하고, 장부는 trainable parameter와 분리해 총 학습상태 bytes로 정직하게
회계한다.

`ELCC = External Live Context Compaction`은 GLIM4-01/LCC의 예측함수를 바꾸지 않고 sorted
key와 zero/one count를 `.npy` mmap 배열로 외장화한다. 1M, 10M, 50M, 100M에서 품질,
TRUE/SHUFFLE/TOKEN, 저장량, peak RAM, 지연을 측정한다.

## 주장 경계

- A는 벡터·embedding·teacher를 쓰지 않는 raw GLIM bit 빈도기억이다.
- 외장장부는 장거리 의미관계나 새 GLIM-P 대수가 아니다.
- 1M→100M 스케일 실험은 가능하지만 Transformer 승리를 미리 주장하지 않는다.
- 기존 결과와 SHA가 같은 경우 재실행하지 않고 재사용한다.
- 새 실행은 현재 frozen 100M cache SHA
  `ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015`로 통일한다.

