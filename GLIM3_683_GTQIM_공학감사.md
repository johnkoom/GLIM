# GLIM3-683 GTQIM 공학감사

## 판정

**CPU 설계 PASS / GPU HOLD.** 성능 증거는 아직 없다.

고정 plate는 `T256 / H480 / L7 / heads12 / d40 / basis8`, 각 G/C/J/T에 head 3개다.

| 항목 | Transformer | GTQIM | 차이 |
|---|---:|---:|---:|
| params | 20,439,360 | 20,412,501 | -0.1314% |
| 보수적 MAC/token/layer | 3,010,560 | 3,041,280 | +1.0204% |

둘 다 사전 문턱 `params ±0.5%`, `MAC ±5%`를 통과했다. GTQIM FF를 1280→1152로
줄여 triadic binder와 S4D basis 비용을 같은 예산 안에서 갚는다. micro4의 complex-state
activation 단순상한은 `440,401,920 bytes`; 실제 autograd는 더 크므로 block checkpoint와
micro4 이하가 구현 조건이다.

역사적 50→200M BPC 하락은 Transformer `0.4464`, GLIM43 `0.2124`; GLIM43의
Transformer 대비 gap 유지율은 `32.08%`뿐이다. 683은 200M에서도 TF 대비 `+0.150`,
50M gap 50% 유지, 하락폭 TF 이상을 모두 요구한다.

## 경계

이 감사가 증명한 것은 한 개의 동일예산 plate가 수학적으로 가능하다는 것뿐이다.
성능·새로움·GLIM 소유권은 증명하지 않았다. Grok의 실제 중복/반례 검토 전 GPU 금지다.

- code SHA256: `D79F831225F881AA7154F5487A2B096C5797C06367FAA0CF5E0BDCA05EC49068`
- result SHA256: `C2C3BAADBAAA3053C1A8536E0F2EBE547C74570B7DFD83B82013C89E1D159F75`
- 근거: `GLIM3_683_GTQIM_ENGINEERING_AUDIT.py`,
  `GLIM3_683_GTQIM_ENGINEERING_AUDIT.json`, `GLIM3_683_GTQIM_사전설계.md`
