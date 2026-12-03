# GLIM3-667 Irreducible Compositional Prior Floor 사전설계

666의 새 final에서 exact-ID memory가 GLIM 우위를 희석했으므로, 관측 기억이 있어도
GLIM body probability를 최소 40% 보존한다. 결합은 matched exact memory에만
`p=0.40*p_body+0.60*p_memory`, unmatched에는 `p_body`다.

- 기존 GLIM holdout과 666의 162자를 전부 제외한다.
- ㅋ 제외 18개 초성별 `train>=5`, `val>=16`인 미사용 문자 9개를 빈도 규칙으로 고른다.
- 초성별 정렬 위치 `0/3/6=cal`, `1/4/7=dev`, `2/5/8=final`; 54/54/54.
- cal은 arm별 alpha, dev는 고정 mix 0.60에서 shared min-count/beta만 선택한다.
- smoke는 final loss를 보지 않는다. full final은 그 뒤 최초 한 번만 평가한다.
- 666과 같은 `+0.50` body gain, TOKEN/SHUFFLE 각각 `+0.03` 및 paired CI 양수일 때만 pass.

Claim boundary: OOV-input next-known-character 전용 사전시험이며 full-LM 승격이 아니다.

## 스모크 후 봉인값

- code SHA256: `df530f457ba7c6e46e9f631d6a448630cf5526a0c38b9f7262e31aaf69238b1f`
- calibration/development/final chars SHA256: `9a1afe26ff117803a69ddc01b2435a345506234d2b3859d582e880bc8c8ac302` / `ef08d46bf3376c33c74036e9434f3f074b9f457ea845fb2ff16ad06a7a4cc9e2` / `6ffc7c43b6ab10b091c573efed7b03152b11e8ca115e3873cdc935bd6622c2d3`
- final positions SHA256: `d3b6b0384a229774f7e6dba818baf2245875c10db0f9b6e959498e39449d4718`
- 기존/666/상호 overlap: 전부 `0`
- smoke: `IRREDUCIBLE_PRIOR_FLOOR_SMOKE_PASS`, final loss 미평가
