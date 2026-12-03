# GLIM4-P/HBR 1M CPU 단발 판정

작성일: 2026-08-30  
사전등록: `GLIM4_P_CONTINUOUS_SEARCH_CYCLE129_HBR_1M_PREREG_2026-08-29.md`  
판정: `BLOCKED_DEPENDENCY__NO_INSTALL`

## 결론

HBR 가설은 실패하지도 통과하지도 않았다. 실험은 시작되지 않았고 `UNTESTED`다.

사전등록한 degree-corrected nested multilayer SBM의 MDL/posterior 구현에 필요한
`graph_tool`이 번들 Python, `.python312`, `.venv_glim` 어디에도 없었다. 나머지 두 로컬
venv는 기준 Python이 사라져 실행 자체가 불가능했다.

사전등록 규칙에 따라 다음을 하지 않았다.

- dependency 설치
- WSL 실행
- 자체 SBM 또는 다른 clustering으로 대체
- 코드 작성, CPU 학습, GPU 실행, 노브 조정

frozen cache는 존재했고 SHA256은
`ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015`였다. GPU queue lock은
비어 있었다.

따라서 HBR 실패계열은 봉인하지 않는다. 정확한 `graph_tool` 환경 마련은 이번 승인 범위를
넘으므로, 새 사전등록과 명시승인 전에는 이 실험을 재개하지 않는다.

근거 결과: `glim4_p_hbr_1m_results.json`
