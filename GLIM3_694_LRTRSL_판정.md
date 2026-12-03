# GLIM3 694 LR-TRSL 판정

`KILL_LRTRSL_SCREEN_GATE_FAIL`

| arm | BPC | seconds |
|---|---:|---:|
| TF | 5.44777107 | 47.63 |
| GI | 4.83964157 | 184.74 |
| TRUE | **4.81045294** | 183.10 |
| SHUFFLE | 4.81711674 | 182.99 |

- `TF-TRUE +0.63731813`: 품질 대형 신호
- `GI-TRUE +0.02918863`: 부분주소 격자 몫이 등록선 `0.15` 실패
- `SHUFFLE-TRUE +0.00666380`: 실제 한글 배치 추가 몫은 작음
- TRUE/TF wall time `3.8446x`: `<=1.25x` 실패
- 파라미터 차이 `-0.0650%`, step0/causal/finite 통과

bank value 폭 축소만으로는 다중 FFT 호출 오버헤드가 줄지 않았다. 성능 대부분은
generic log-time state와 FFN 재배치에서 왔다. dense 68-bank 계열은 닫고, 부분주소를
짧은 고정 코드의 tensor-product state로 중첩하는 별도 압축기억만 허용한다.

