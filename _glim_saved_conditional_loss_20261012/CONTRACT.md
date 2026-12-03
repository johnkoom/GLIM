# 저장 모델의 질량/내부선택 손실 분리

입력은 완료된 indexed relations encoding_repair 폴더의 SCORES.json, FIT_NATIVE.json, FIT_HAN.json만이다. 새 부모/원문/자료/학습/채점/후보 수정 없음. 저장 모델의 정확 likelihood를 질량과 내부 선택으로 분해하는 사후 개발 분석이다.

기존 stream은 문서 시작/whitespace/EOS에서 현재 어절 prefix를 비우고, strict-Han prefix의 최근4음절을 source로 사용한다. 같은 규칙을 저장 row의 doc/position/y에서 재생한다. target 관측 전에 source를 만든다. native/JAMO의 필드 동일성이 같았다는 기존 완주 검산을 재사용하여 Unicode C/V/T 동일성으로 native score를 재구성한다.

활성 한글 관측에서 gN=ln(Ratio Qnative/R), gH=ln(Qhan/R), native score a, HAN coefficient b를 사용한다. lnZN=a-gN, lnZH=b-gH. 원래 R의 한글 질량 m=expm1(lnZH)/expm1(b), Qnative 한글 질량 n=1-(1-m)/ZN. 전체 한글 관측 이득은 log2(n/m)+log2(Qnative(y|Han)/R(y|Han))로 분해한다. FIXED가 R의 Han 질량을 보존한다는 기존 출력 계약을 재사용한다. 같은 관측의 conditional FIXED 상대 이득을 함께 계산한다.

원래 source가 없으면 native/HAN=R, 두 이득0이어야 한다. 합법 질량0<m,n<1과 관측 이득 재결합 오차1e-7bit 이하, 저장native 한글합139.3501839283996bit와의 동치를 요구한다. 취소 오차 때문에 허용범위를 넘는 질량은 임의 clamp하지 않고 실패한다.

재사용 supervisor로 child10초/256MiB/1회, 입력 해시 종료 확인, 자동재실행0. 결과는 후보 내 조건부 양성 여부만 말하며 새 예측·인과 구조효과·일반화·완료 단계로 승격하지 않는다. 조건부에도 열세면 질량만의 개선을 우선 후보로 채택하지 않는다. 조건부 양성이 있어도 FIXED를 못 이기면 종료 후보는 그대로 유지한다.
