# GLIM3-682 Open-Output Mass / Oracle 판정

## 결론

**KILL — relational open-output을 full-LM BPC 엔진으로 쓰지 않는다.**

모델 학습·평가 없이 봉인 656 split/position을 정확히 재현한 CPU 상한 감사다.

## 핵심 수치

- all 102 withheld chars: 15,246 / 2,000,000 tokens = `0.7623%`
- 위 102자를 uniform에서 완벽예측하는 비현실적 full-BPC 상한: `+0.08306`
- 실제 test 50자 상한: `+0.04023`
- generic 25 / k-stroke 25 상한: `+0.02043 / +0.01980`
- horizon 64 한 성분 편집 관계 오라클: generic `41.17%`, k-stroke `60.25%`, 합산 `50.56%`

관계 신호 자체는 있으나 전체 토큰 질량이 작다. 따라서 Transformer를 크게 이길 몸통의
주엔진이 될 수 없고, OOV 전용 보조 연구로만 남긴다.

## 감사

- cache/source/split ID와 봉인 position hash 전부 일치
- sealed position hashes: cal `52f001...c33`, generic `ffa05d...771`, k `7df2fc...edf`
- 학습·GPU 사용 없음
- 코드 SHA256: `F2D3AF5CF6B3BDC52D44454FCAF9EDD3CD2E94AE9DBA6B21211DD702410CFB10`
- 결과 SHA256: `135AF1E68921E71B7D94A701DD6C7322CD0F131544BA2A3A1455E340744789B3`

## 실행 장애의 근본원인

`.venv`는 죽은 것이 아니라 C:의 Python 3.12.10을 가리켰고, D: workspace sandbox가 그
실행을 막았다. 원본 런타임은 NumPy 2.3.5 / Torch 2.5.1+cu121로 정상이다. 또 656의
position seed는 dict 삽입순서상 cal/generic/k가 `SEED+31/+32/+33`이며, `<unk>`는
Hangul 분해 전에 `len==1` 검사가 필요했다. 세 원인을 수정한 뒤 fresh py_compile/run이
통과했다.

근거: `GLIM3_682_OPEN_OUTPUT_MASS_ORACLE_AUDIT.py`,
`GLIM3_682_OPEN_OUTPUT_MASS_ORACLE_AUDIT.json`,
`GLIM3_656_CTOVC_1X_SEED656101_20260823.json`.
