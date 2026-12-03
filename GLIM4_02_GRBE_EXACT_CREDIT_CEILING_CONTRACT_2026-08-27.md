# GLIM4-02 GRBE exact-credit 상한 진단 계약

작성일: 2026-08-27  
상태: `ONE_DIAGNOSTIC_ONLY`

## 질문

위치·역할을 섞은 기존 내용선택 자료에서 같은 GRBE 상태표현이 exact surrogate-BPTT로는
marker가 지정한 source를 배울 수 있는가?

## 고정 조건

- 자료·split·mapping·초기 state dict는 봉인된 내용선택 실험과 완전히 같다.
- H48, 80 epoch, batch64, AdamW, LR 0.002, clip1, weight decay 1e-4를 바꾸지 않는다.
- hard spike 전방값은 그대로 두고, backward에서 기존 GRBE pseudo derivative를 정확히 쓴다.
- TRUE/SHUFFLE/FROZEN_BODY를 같은 exact-BPTT 절차로 학습한다.
- width, decay, bias, LR, epoch, sparse penalty를 조정하지 않는다.
- 자연어 학습은 열지 않는다.

## 판정

기존 내용선택 문을 그대로 쓴다.

- TRUE가 SHUFFLE/FROZEN/RESET보다 각각 0.10 BPC 이상 우수.
- marker 제거·교환이 각각 1.00 BPC 이상 악화.
- 초성/중성 source 제거가 각각 1.00 BPC 이상 악화.
- heldout bit accuracy 75% 이상, finite, strict reload 오차 1e-9 이하.

전부 통과하면 현재 상태표현은 충분하고 local eligibility 근사의 credit 손실이 원인이다.
하나라도 실패하면 exact credit로도 선택하지 못하므로 GRBE 상태표현/과제 귀납편향이 원인이다.

어느 쪽이든 이 결과만으로 자연성능·GLIM 신규성·SNN 효율을 주장하지 않는다.

