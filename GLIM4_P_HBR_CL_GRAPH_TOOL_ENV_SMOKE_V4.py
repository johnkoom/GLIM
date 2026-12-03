from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import signal
import time
from collections import defaultdict
from pathlib import Path

import graph_tool
import graph_tool.all as gt


SCHEMA = "GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE_V4"
CANDIDATE = "GLIM4-P/HBR-CL"
SEED = 4_129_001
EXPECTED_VERSION = "3.2dev (commit a47274af, Fri Jul 17 16:10:20 2026 +0300)"
EXPECTED_IMAGE_DIGEST = (
    "tiagopeixoto/graph-tool@sha256:"
    "dce2c811ff1dcea8f796dd19ce36c885b8ac384a8d08691ea10ed49dc2d2dfd0"
)
HARD_WALL_SECONDS = 240

WORD = 0
SEGMENT = 1
LITERAL = 2
FORM = 0
CONTEXT = 1


class GateFailure(RuntimeError):
    pass


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise GateFailure(reason)


def timeout_handler(_signum: int, _frame: object) -> None:
    raise GateFailure("BLOCKED_ENV_SMOKE_HARD_WALL_240S")


def canonicalize(labels: list[int]) -> list[int]:
    remap: dict[int, int] = {}
    result: list[int] = []
    for label in labels:
        if label not in remap:
            remap[label] = len(remap)
        result.append(remap[label])
    return result


def int_values(values: object) -> list[int]:
    raw = getattr(values, "a", values)
    return [int(value) for value in raw]


def build_toy_graph() -> tuple[gt.Graph, object, object, object, list[tuple[int, int, int, int]]]:
    graph = gt.Graph(directed=False)
    graph.add_vertex(22)

    node_type = graph.new_vertex_property("int64_t")
    for index in range(8):
        node_type[graph.vertex(index)] = WORD
    for index in range(8, 14):
        node_type[graph.vertex(index)] = SEGMENT
    for index in range(14, 22):
        node_type[graph.vertex(index)] = LITERAL

    edge_layer = graph.new_edge_property("int")
    edge_multiplicity = graph.new_edge_property("int64_t")
    records: list[tuple[int, int, int, int]] = []

    form_neighbors = (
        ((0, 11), (1, 2), (3, 1)),
        ((1, 10), (0, 3), (2, 2)),
        ((2, 12), (3, 2), (0, 1)),
        ((3, 9), (2, 4), (1, 1)),
        ((4, 13), (5, 2), (7, 1)),
        ((5, 11), (4, 3), (6, 2)),
        ((6, 14), (7, 2), (4, 1)),
        ((7, 8), (6, 4), (5, 1)),
    )
    for word, neighbors in enumerate(form_neighbors):
        for literal, weight in neighbors:
            u, v = word, 14 + literal
            edge = graph.add_edge(u, v)
            edge_layer[edge] = FORM
            edge_multiplicity[edge] = weight
            records.append((u, v, FORM, weight))

    context_neighbors = (
        ((0, 12), (1, 9), (2, 2), (4, 1)),
        ((0, 8), (1, 13), (3, 3), (5, 1)),
        ((2, 14), (3, 10), (0, 2), (6, 1)),
        ((4, 15), (5, 11), (3, 2), (7, 1)),
        ((6, 16), (7, 12), (4, 3), (2, 1)),
        ((4, 7), (6, 9), (5, 4), (1, 2)),
    )
    for segment, neighbors in enumerate(context_neighbors):
        for word, weight in neighbors:
            u, v = 8 + segment, word
            edge = graph.add_edge(u, v)
            edge_layer[edge] = CONTEXT
            edge_multiplicity[edge] = weight
            records.append((u, v, CONTEXT, weight))

    return graph, node_type, edge_layer, edge_multiplicity, records


def validate_graph(
    graph: gt.Graph,
    node_type: object,
    edge_layer: object,
    edge_multiplicity: object,
) -> None:
    require(graph.num_vertices() == 22, "BLOCKED_TOY_VERTEX_COUNT")
    counts = defaultdict(int)
    for vertex in graph.vertices():
        counts[int(node_type[vertex])] += 1
    require(dict(counts) == {WORD: 8, SEGMENT: 6, LITERAL: 8}, "BLOCKED_TOY_NODE_TYPES")

    layers: set[int] = set()
    for edge in graph.edges():
        layer = int(edge_layer[edge])
        weight = int(edge_multiplicity[edge])
        source_type = int(node_type[edge.source()])
        target_type = int(node_type[edge.target()])
        layers.add(layer)
        require(weight > 0, "BLOCKED_NONPOSITIVE_EDGE_MULTIPLICITY")
        endpoints = {source_type, target_type}
        if layer == FORM:
            require(endpoints == {WORD, LITERAL}, "BLOCKED_FORM_EDGE_TYPE")
        elif layer == CONTEXT:
            require(endpoints == {SEGMENT, WORD}, "BLOCKED_CONTEXT_EDGE_TYPE")
        else:
            raise GateFailure("BLOCKED_UNKNOWN_EDGE_LAYER")
    require(layers == {FORM, CONTEXT}, "BLOCKED_TOY_LAYER_COUNT")


def fit_twice(
    graph: gt.Graph,
    node_type: object,
    edge_layer: object,
    edge_multiplicity: object,
) -> list[object]:
    states: list[object] = []
    for _ in range(2):
        gt.seed_rng(SEED)
        state = gt.minimize_nested_blockmodel_dl(
            graph,
            base_state=gt.LayeredBlockState,
            base_state_args=dict(
                ec=edge_layer,
                eweight=edge_multiplicity,
                pclabel=node_type,
                independent=True,
                deg_corr=True,
            ),
            simple_init=False,
            refine=True,
            epsilon=0.001,
        )
        states.append(state)
    return states


def type_cross_block_count(partition: list[int], types: list[int]) -> int:
    block_types: dict[int, set[int]] = defaultdict(set)
    for block, node_type in zip(partition, types, strict=True):
        block_types[block].add(node_type)
    return sum(len(values) > 1 for values in block_types.values())


def context_projection(
    node_types: list[int],
    bottom_partition: list[int],
    records: list[tuple[int, int, int, int]],
) -> tuple[gt.Graph, object, object, object]:
    graph = gt.Graph(directed=False)
    graph.add_vertex(len(node_types))
    type_map = graph.new_vertex_property("int64_t")
    block_map = graph.new_vertex_property("int64_t")
    for index, (node_type, block) in enumerate(zip(node_types, bottom_partition, strict=True)):
        vertex = graph.vertex(index)
        type_map[vertex] = node_type
        block_map[vertex] = block
    weight_map = graph.new_edge_property("int64_t")
    for source, target, layer, weight in records:
        if layer != CONTEXT:
            continue
        edge = graph.add_edge(source, target)
        weight_map[edge] = weight
    return graph, type_map, block_map, weight_map


def test_edge_ratio(
    node_types: list[int],
    bottom_partition: list[int],
    records: list[tuple[int, int, int, int]],
) -> dict[str, object]:
    graph, type_map, block_map, weight_map = context_projection(
        node_types, bottom_partition, records
    )
    state = gt.BlockState(
        graph,
        b=block_map,
        eweight=weight_map,
        pclabel=type_map,
        deg_corr=True,
    )
    blocks = int_values(state.get_blocks())

    vertex_degree = [0] * graph.num_vertices()
    adjacency: dict[tuple[int, int], int] = defaultdict(int)
    block_half_edges: dict[int, int] = defaultdict(int)
    block_pair_edges: dict[tuple[int, int], int] = defaultdict(int)
    for edge in graph.edges():
        source = int(edge.source())
        target = int(edge.target())
        weight = int(weight_map[edge])
        vertex_degree[source] += weight
        vertex_degree[target] += weight
        adjacency[tuple(sorted((source, target)))] += weight
        source_block = blocks[source]
        target_block = blocks[target]
        block_half_edges[source_block] += weight
        block_half_edges[target_block] += weight
        block_pair_edges[tuple(sorted((source_block, target_block)))] += weight

    max_error = 0.0
    samples: list[dict[str, float | int]] = []
    for case in range(100):
        query = 8 + ((37 * case + 11) % 6)
        word = (13 * case + 5) % 8
        query_block = blocks[query]
        word_block = blocks[word]
        require(query_block != word_block, "BLOCKED_TYPE_CONSTRAINT_COLLAPSED")

        edge_rs = block_pair_edges[tuple(sorted((query_block, word_block)))]
        edge_r = block_half_edges[query_block]
        edge_s = block_half_edges[word_block]
        degree_q = vertex_degree[query]
        degree_w = vertex_degree[word]
        adjacency_qw = adjacency[tuple(sorted((query, word)))]
        ratio = (
            (edge_rs + 1) * (degree_q + 1) * (degree_w + 1)
            / ((edge_r + 1) * (edge_s + 1) * (adjacency_qw + 1))
        )
        expected_delta = -math.log(ratio)
        observed_delta = float(
            state.modify_edge_dS(
                graph.vertex(query),
                graph.vertex(word),
                1,
                entropy_args={"dl": False},
            )
        )
        error = abs(observed_delta - expected_delta)
        max_error = max(max_error, error)
        if case < 8:
            samples.append(
                {
                    "case": case,
                    "query": query,
                    "word": word,
                    "expected_delta": expected_delta,
                    "observed_delta": observed_delta,
                    "abs_error": error,
                }
            )

    return {
        "edge_ratio_cases": 100,
        "edge_ratio_max_abs_error": max_error,
        "edge_ratio_samples": samples,
        "edge_ratio_api": "BlockState.modify_edge_dS(context_projection,u,v,dm=1,dl=False)",
    }


def gpu_is_visible() -> tuple[bool, list[str]]:
    evidence: list[str] = []
    for candidate in ("/dev/nvidiactl", "/dev/nvidia0", "/proc/driver/nvidia/gpus"):
        if Path(candidate).exists():
            evidence.append(candidate)
    for name in ("NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        value = os.environ.get(name, "")
        if value and value.lower() not in {"none", "void", "-1"}:
            evidence.append(f"{name}={value}")
    return bool(evidence), evidence


def container_interfaces() -> list[str]:
    root = Path("/sys/class/net")
    return sorted(path.name for path in root.iterdir()) if root.is_dir() else []


def peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    require(not path.exists(), "BLOCKED_RESULT_EXISTS")
    require(not temporary.exists(), "BLOCKED_TEMP_RESULT_EXISTS")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def run(output: Path, expected_digest: str) -> int:
    start = time.perf_counter()
    source = Path(__file__).read_bytes()
    code_sha256 = hashlib.sha256(source).hexdigest()
    version = str(graph_tool.__version__)
    gates: dict[str, object] = {}
    verdict = "BLOCKED_UNEXPECTED_EXCEPTION"
    error: str | None = None

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(HARD_WALL_SECONDS)
    try:
        require(output.parent.is_dir(), "BLOCKED_OUTPUT_DIRECTORY_MISSING")
        require(not output.exists(), "BLOCKED_RESULT_EXISTS")
        require(expected_digest == EXPECTED_IMAGE_DIGEST, "BLOCKED_IMAGE_DIGEST_CHANGED")

        openmp_enabled = bool(gt.openmp_enabled())
        require(openmp_enabled, "BLOCKED_OPENMP_DISABLED")
        gt.openmp_set_num_threads(1)
        configured_threads = int(gt.openmp_get_num_threads())

        interfaces = container_interfaces()
        network_inside = any(name != "lo" for name in interfaces)
        gpu_visible, gpu_evidence = gpu_is_visible()
        gates.update(
            {
                "graph_tool_version": version,
                "openmp_enabled": openmp_enabled,
                "configured_threads": configured_threads,
                "natural_files_opened": 0,
                "gpu_visible": gpu_visible,
                "gpu_evidence": gpu_evidence,
                "network_inside_container": network_inside,
                "network_interfaces": interfaces,
            }
        )
        require(version == EXPECTED_VERSION, "BLOCKED_GRAPH_TOOL_VERSION")
        require(configured_threads == 1, "BLOCKED_OPENMP_THREAD_COUNT")
        require(not gpu_visible, "BLOCKED_GPU_VISIBLE")
        require(not network_inside, "BLOCKED_CONTAINER_NETWORK_VISIBLE")

        graph, node_type, edge_layer, edge_multiplicity, records = build_toy_graph()
        validate_graph(graph, node_type, edge_layer, edge_multiplicity)
        states = fit_twice(graph, node_type, edge_layer, edge_multiplicity)
        partitions = [int_values(state.get_bs()[0]) for state in states]
        canonical_partitions = [canonicalize(partition) for partition in partitions]
        description_lengths = [float(state.entropy()) for state in states]
        bottom_state = states[0].levels[0]
        node_types = [int(node_type[graph.vertex(index)]) for index in range(graph.num_vertices())]
        cross_count = type_cross_block_count(partitions[0], node_types)
        layer_count = len({int(edge_layer[edge]) for edge in graph.edges()})
        independent_layers = bool(getattr(bottom_state, "independent", False))
        partition_equal = canonical_partitions[0] == canonical_partitions[1]
        description_length_abs_diff = abs(description_lengths[0] - description_lengths[1])
        gates.update(
            {
                "node_type_cross_block_count": cross_count,
                "layer_count": layer_count,
                "independent_layers": independent_layers,
                "fit_runs": len(states),
                "bottom_partitions": partitions,
                "canonical_bottom_partitions": canonical_partitions,
                "canonical_bottom_partition_equal": partition_equal,
                "description_lengths": description_lengths,
                "description_length_abs_diff": description_length_abs_diff,
            }
        )
        require(cross_count == 0, "BLOCKED_NODE_TYPE_CROSS_BLOCK")
        require(layer_count == 2, "BLOCKED_LAYER_COUNT")
        require(independent_layers, "BLOCKED_LAYER_MODEL_NOT_INDEPENDENT")
        require(len(states) == 2, "BLOCKED_FIT_RUN_COUNT")
        require(partition_equal, "BLOCKED_SAME_SEED_PARTITION_UNSTABLE")
        require(description_length_abs_diff <= 1e-10, "BLOCKED_SAME_SEED_DESCRIPTION_LENGTH_UNSTABLE")

        edge_ratio = test_edge_ratio(node_types, partitions[0], records)
        gates.update(edge_ratio)
        require(edge_ratio["edge_ratio_cases"] == 100, "BLOCKED_EDGE_RATIO_CASE_COUNT")
        require(
            float(edge_ratio["edge_ratio_max_abs_error"]) <= 1e-10,
            "BLOCKED_EDGE_RATIO_SCORE_MISMATCH",
        )

        elapsed_at_gate = time.perf_counter() - start
        gates["elapsed_seconds_at_gate"] = elapsed_at_gate
        require(elapsed_at_gate <= HARD_WALL_SECONDS, "BLOCKED_ENV_SMOKE_HARD_WALL_240S")
        verdict = "PASS_GRAPH_TOOL_ENV__READY_FOR_SEPARATE_NATURAL_1M_PREREG"
    except GateFailure as exc:
        verdict = str(exc)
        error = str(exc)
    except Exception as exc:  # The failure is sealed; no automatic repair or retry.
        error = f"{type(exc).__name__}: {exc}"
    finally:
        signal.alarm(0)

    elapsed = time.perf_counter() - start
    result = {
        "schema": SCHEMA,
        "candidate": CANDIDATE,
        "seed": SEED,
        "python_version": platform.python_version(),
        "graph_tool_version": version,
        "code_sha256": code_sha256,
        "image_digest": expected_digest,
        "docker_used": True,
        "cpu_only": True,
        "natural_files_opened": 0,
        "elapsed_seconds": elapsed,
        "peak_rss_bytes": peak_rss_bytes(),
        "gates": gates,
        "verdict": verdict,
        "error": error,
    }
    write_json_atomic(output, result)
    print(json.dumps({"verdict": verdict, "elapsed_seconds": elapsed}, sort_keys=True))
    return 0 if verdict.startswith("PASS_") else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-digest", required=True)
    args = parser.parse_args()
    return run(args.output.resolve(), args.expected_digest)


if __name__ == "__main__":
    raise SystemExit(main())
