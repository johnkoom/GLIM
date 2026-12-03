# GLIM3-669 Hierarchical UNK-Mass Composer 판정

- 판정: `HIERARCHICAL_UNK_COMPOSER_FAIL`; 4배·3시드 금지.
- known-token probability change는 정확히 `0`; 기술 감사와 fresh split은 통과.
- fresh final 2,390회에서 TRUE는 uniform 대비 `-0.12940 BPC`.
- TRUE는 TOKEN보다 `+0.11032` 이겼지만 SHUFFLE에 `-0.30784` 패배.
- clean-stream 환산 `-0.000155 BPC`.
- 해석: true 초·중·종 출력 주소가 arbitrary token 주소보다는 낫지만, 문맥에서 미관측 완성글자 하나를 직접 고르는 일반화는 빈도대 셔플보다 못한다.

닫는 범위: 완성글자 후보 집합 위에서 component score를 한 번에 softmax하는 출력 조립.
다음 허용: rare/unseen 글자를 가변길이 `ESC+초+중+종` 시퀀스로 바꾸는 tokenizer-level 실험.
