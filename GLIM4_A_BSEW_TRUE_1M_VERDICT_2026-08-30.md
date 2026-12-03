# GLIM4-A BSEW TRUE 1M 판정

날짜: 2026-08-30  
판정: `KILL_BSEW_MEMORY_GATE_1M__10M_PROHIBITED`

## 결과

```text
long events                 20,535,201
event file bytes           164,281,608
live rows                    2,274,345
deployed bytes              35,698,557
elapsed                         6.090 s
peak RSS                   838,295,552 B
locked peak gate          <824,397,824 B
over gate                   13,897,728 B (1.686%)
```

512 fixed shard의 two-pass mmap Write는 bucket count/fill, event conservation, drop 0, global ordering,
order20/global count, hash collision accounting을 모두 통과했다. DSW reference의 11개 배열도 전부 exact였다.

그러나 peak RSS가 실패한 DSRW 실측보다 작아야 한다는 유일한 memory gate를 실패했다. 사전등록에 따라
10M 실행, shard 수·sort·threshold 변경, gate 완화는 금지한다.

마지막 directory rename은 Windows open-mmap handle 때문에 result 기록 뒤 실패했다. 이는 수치판정과
무관한 artifact finalization 문제이며 process 종료 뒤 이미 검증된 `final` 폴더만 원래 output 이름으로
확정한다. code에는 다음 실행을 위한 handle close를 추가했지만 이 후보를 재실행하지 않는다.

## 판정 경계

```text
맞음:
  bit shard external Write는 exact하고 drop이 없다.

틀림:
  1M에서 split-rail보다 peak memory가 작다는 가설.

미확인:
  다른 external-sort 구현이 10M 이상에서 유리한지.
```

현재 후보는 `KILL_BSEW_MEMORY_GATE_1M__10M_PROHIBITED`로 봉인한다. 이는 SDTL/TVC 장부 성공이나
LCC BPC를 취소하지 않으며, scalable direct Write 공학만 미완으로 남긴다.
