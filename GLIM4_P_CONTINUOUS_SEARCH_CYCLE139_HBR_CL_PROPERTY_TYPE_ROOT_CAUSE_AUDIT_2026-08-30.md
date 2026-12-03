# GLIM4-P 연속탐색 Cycle 139 — HBR-CL property-type 원인 감사

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `ROOT_CAUSE_CONFIRMED__INT64_MAP_ONLY_V3_JUSTIFIED`

## 관측 사실

V2는 첫 `LayeredBlockState` 생성 중 아래 binding 오류로 fit 전에 끝났다.

```text
required = boost::checked_vector_property_map<long, ...>
provided = VertexPropertyMap value type int32_t
parameter = clabel (pclabel에서 전달됨)
```

exact pinned image의 설치 소스 `/usr/lib/python3.14/site-packages/graph_tool/inference/blockmodel.py`는
기본 `clabel`/`pclabel`을 `int64_t`로 만들며 `_check_params()`의 `int64_t` 목록에 `b`, `clabel`,
`pclabel`을 명시한다. 반면 V2는 `node_type`, context `type_map`, context `block_map`을 모두
`"int"`, 즉 `int32_t`로 만들었다.

공식 property-map 표도 `int == int32_t`, `long == int64_t`임을 확인한다.

- https://graph-tool.skewed.de/static/docs/stable/quickstart.html#property-maps
- https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.BlockState.html

exact image의 `layered_blockmodel.py`는 scalar `ec`와 `eweight`를 내부에서 `vector<int64_t>`로
변환한다. 따라서 `edge_layer` 변경은 필요하지 않다.

## 원인과 허용 수정

원인은 HBR-CL 수식이나 graph-tool fitter 실패가 아니라 V2 harness가 constraint/partition property의
고정 타입 계약을 어긴 것이다. 별도 V3에서 아래 세 곳만 `int64_t`로 바꾼다.

```text
build_toy_graph.node_type: int -> int64_t
context_projection.type_map: int -> int64_t
context_projection.block_map: int -> int64_t
```

schema V2→V3 외 알고리즘, graph, seed, fitter call, gate, digest, runtime, CPU/memory/network/GPU 조건은
바꾸지 않는다. 이 범위의 단발 V3는 새 원인 증거에 근거한 infrastructure retry이며 V2 반복이 아니다.
