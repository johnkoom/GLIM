"""GLIM4 GRB: shared Boolean rule brain plus exact LCC exception ledger.

The exact gate never reads natural validation.  The natural mode is sealed to one
fresh-tail run and refuses to overwrite any artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_LOCAL as c5x
import GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_LOCAL as composer
import GLIM4_01_RESIDUAL_WORD_BIT_LAW_LOCAL as rule_runtime
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as word_model
import GLIM4_LCC_ONE_EXPERIMENT_LOCAL as lcc


ROOT = Path(__file__).resolve().parent
SCHEMA = "GLIM4_GRB_ONE_EXPERIMENT_V1"
CONTRACT = ROOT / "GLIM4_GRB_ONE_EXPERIMENT_CONTRACT_2026-08-26.md"
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
DEFAULT_GATE = ROOT / "GLIM4_GRB_EXACT_GATE_20260826.json"
DEFAULT_RESULT = ROOT / "GLIM4_GRB_ONE_EXPERIMENT_100M_20260826.json"
DEFAULT_TRUE_FULL = ROOT / "GLIM4_LCC_TRUE_100M_PACKED_20260826.npz"
DEFAULT_SHUFFLE_FULL = ROOT / "GLIM4_LCC_SHUFFLE_100M_PACKED_20260826.npz"
DEFAULT_TRUE_GRB = ROOT / "GLIM4_GRB_TRUE_100M_PACKED_20260826.npz"
DEFAULT_SHUFFLE_GRB = ROOT / "GLIM4_GRB_SHUFFLE_100M_PACKED_20260826.npz"
FROZEN_C5X = ROOT / "GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_SCALE_1M.json"

ARMS = ("TRUE", "SHUFFLE")
RULE_TRAIN_CHARS = 1_000_000
RULE_CALIBRATION_CHARS = 25_000
RULE_INTERNAL_TEST_CHARS = 25_000
DROP_TOTAL = 2
FORMAT_VERSION = 1
GRB_EXTRA_KEYS = {
    "rule_model_zlib", "rule_nodes", "source_sha256", "format_version",
}
GRB_KEYS = lcc.PACKED_KEYS | GRB_EXTRA_KEYS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_npz_once(path: Path, arrays: dict[str, np.ndarray]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    np.savez(path, **arrays)


def encode_rule_model(serializable: dict[str, Any], minimum_support: int) -> np.ndarray:
    payload = {
        "schema": "GLIM4_GRB_C5X_RULE_MODEL_V1",
        "minimum_calibration_support": int(minimum_support),
        "model": serializable,
    }
    raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return np.frombuffer(zlib.compress(raw, level=9), dtype=np.uint8).copy()


def decode_rule_payload(blob: np.ndarray) -> dict[str, Any]:
    if blob.dtype != np.uint8 or blob.ndim != 1:
        raise RuntimeError("rule model blob dtype/shape mismatch")
    payload = json.loads(zlib.decompress(blob.tobytes()).decode("utf-8"))
    if payload.get("schema") != "GLIM4_GRB_C5X_RULE_MODEL_V1":
        raise RuntimeError("rule model schema mismatch")
    return payload


def _tree_dictionary(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for raw in rows:
        row = dict(raw)
        node = int(row.pop("grammar_node"))
        if node in result:
            raise RuntimeError(f"duplicate serialized grammar tree {node}")
        result[node] = row
    return result


def _calibration(payload: dict[str, Any]) -> dict[str, Any]:
    node = {
        int(row["grammar_node"]): (int(row["zero"]), int(row["one"]))
        for row in payload["node_counts"]
    }
    leaf = {
        (int(row["grammar_node"]), int(row["leaf"])):
        (int(row["zero"]), int(row["one"]))
        for row in payload["leaf_counts"]
    }
    global_counts = tuple(int(value) for value in payload["global_counts"])
    return {"node": node, "leaf": leaf, "global": global_counts}


def deserialize_rule_model(payload: dict[str, Any]) -> dict[str, Any]:
    model = payload["model"]
    base_lanes = model["base_lanes"]
    residual_lanes = model["residual_lanes"]
    return {
        "history_width": int(model["history_width"]),
        "max_back": int(model["max_back"]),
        "slot_bits": int(model["slot_bits"]),
        "columns": {
            name: np.asarray(base_lanes[name]["columns"], dtype=np.int64)
            for name in rule_runtime.BASE_LANES
        } | {
            name: np.asarray(residual_lanes[name]["columns"], dtype=np.int64)
            for name in rule_runtime.RESIDUAL_LANES
        },
        "base_trees": {
            name: _tree_dictionary(base_lanes[name]["trees"])
            for name in rule_runtime.BASE_LANES
        },
        "base_calibrations": {
            name: _calibration(base_lanes[name]["calibration"])
            for name in rule_runtime.BASE_LANES
        },
        "base_weights": np.asarray(
            [model["base_weights"][name] for name in rule_runtime.BASE_LANES],
            dtype=np.float64,
        ),
        "residual_trees": {
            name: _tree_dictionary(residual_lanes[name]["trees"])
            for name in rule_runtime.RESIDUAL_LANES
        },
        "residual_weights": np.asarray(
            [model["residual_weights"][name] for name in rule_runtime.RESIDUAL_LANES],
            dtype=np.float64,
        ),
        "minimum_calibration_support": int(payload["minimum_calibration_support"]),
    }


def runtime_rule_nodes(model: dict[str, Any]) -> np.ndarray:
    nodes: set[int] = set()
    for family in ("base_trees", "residual_trees"):
        for trees in model[family].values():
            nodes.update(int(node) for node in trees)
    return np.asarray(sorted(nodes), dtype=np.int32)


def node_prior_logit(model: dict[str, Any], grammar_node: int) -> float:
    calibration = model["base_calibrations"]["JOINT"]
    counts = calibration["node"].get(grammar_node, calibration["global"])
    return float(composer.counts_logit(counts))


def rule_residual(features: np.ndarray, grammar_node: int, model: dict[str, Any]) -> float:
    probability = rule_runtime.query_probability(features, grammar_node, model)
    probability = min(max(float(probability), 1.0e-12), 1.0 - 1.0e-12)
    return math.log(probability / (1.0 - probability)) - node_prior_logit(model, grammar_node)


def grammar_objects(specials: list[str]) -> tuple[Any, tuple[np.ndarray, ...], dict[str, Any]]:
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    grammar = word_model.LegalGrammar(specials)
    parents, edge_bits, _depths, terminal_nodes = trie
    child0 = np.full(len(parents), -1, dtype=np.int32)
    child1 = np.full(len(parents), -1, dtype=np.int32)
    for node in range(1, len(parents)):
        parent = int(parents[node])
        if int(edge_bits[node]) == 0:
            child0[parent] = node
        else:
            child1[parent] = node
    grammar_terminals = np.full(len(parents), -1, dtype=np.int32)
    for index, node in enumerate(terminal_nodes.tolist()):
        grammar_terminals[node] = index
    checks = {
        "node_count_equal": len(grammar.child0) == len(parents),
        "child0_equal": np.array_equal(np.asarray(grammar.child0, dtype=np.int32), child0),
        "child1_equal": np.array_equal(np.asarray(grammar.child1, dtype=np.int32), child1),
        "terminal_equal": np.array_equal(
            np.asarray(grammar.terminal, dtype=np.int32), grammar_terminals,
        ),
        "prefix_free": bool(legal_audit["prefix_free"]),
    }
    return grammar, trie, checks


def decode_packed_counts(packed: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    zero = packed["zero16"].astype(np.uint32)
    one = packed["one16"].astype(np.uint32)
    positions = packed["overflow_positions"].astype(np.int64)
    zero[positions] = packed["overflow_zero"]
    one[positions] = packed["overflow_one"]
    return zero, one


def pruned_arrays(
    full: dict[str, np.ndarray], serializable_model: dict[str, Any],
    minimum_support: int, source_checkpoint_sha: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    zero, one = decode_packed_counts(full)
    totals = zero.astype(np.uint64) + one.astype(np.uint64)
    keep = totals >= DROP_TOTAL + 1
    removed = ~keep
    if not removed.any() or not np.all(totals[removed] == DROP_TOTAL):
        raise RuntimeError("GRB removed rows are not exactly total=2")
    packed, packing = lcc.pack_live_rows(
        full["keys"][keep], zero[keep], one[keep],
        full["short_zero"], full["short_one"], full["stats"],
        full["codes"], full["lengths"], None,
    )
    blob = encode_rule_model(serializable_model, minimum_support)
    runtime = deserialize_rule_model(decode_rule_payload(blob))
    nodes = runtime_rule_nodes(runtime)
    packed |= {
        "rule_model_zlib": blob,
        "rule_nodes": nodes,
        "source_sha256": np.frombuffer(bytes.fromhex(source_checkpoint_sha), dtype=np.uint8).copy(),
        "format_version": np.asarray([FORMAT_VERSION], dtype=np.uint32),
    }
    audit = packing | {
        "source_rows": int(len(totals)),
        "removed_total2_rows": int(removed.sum()),
        "retained_rows": int(keep.sum()),
        "removed_rate": float(removed.mean()),
        "removed_exactly_total2": bool(np.all(totals[removed] == DROP_TOTAL)),
        "retained_exactly_ge3": bool(np.all(totals[keep] >= DROP_TOTAL + 1)),
        "rule_blob_bytes": int(blob.nbytes),
        "rule_nodes": int(len(nodes)),
        "source_sha256": source_checkpoint_sha,
    }
    return packed, audit, runtime


def strict_load_grb(path: Path, source_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as payload:
        found = set(payload.files)
        if found != GRB_KEYS:
            raise RuntimeError(f"GRB checkpoint key mismatch: {sorted(found)}")
        arrays = {name: payload[name] for name in lcc.PACKED_KEYS}
        extras = {name: payload[name] for name in GRB_EXTRA_KEYS}
    keys = arrays["keys"]
    if keys.dtype != np.uint64 or arrays["zero16"].dtype != np.uint16 or arrays["one16"].dtype != np.uint16:
        raise RuntimeError("GRB primary dtype mismatch")
    if len(keys) and np.any(keys[1:] <= keys[:-1]):
        raise RuntimeError("GRB keys are not sorted unique")
    if arrays["overflow_positions"].dtype != np.uint32:
        raise RuntimeError("GRB overflow position dtype mismatch")
    if arrays["overflow_zero"].dtype != np.uint32 or arrays["overflow_one"].dtype != np.uint32:
        raise RuntimeError("GRB overflow value dtype mismatch")
    if arrays["short_zero"].shape != (1 << g712.SHORT_ORDER,) or arrays["short_one"].shape != (1 << g712.SHORT_ORDER,):
        raise RuntimeError("GRB short table shape mismatch")
    if extras["format_version"].dtype != np.uint32 or extras["format_version"].tolist() != [FORMAT_VERSION]:
        raise RuntimeError("GRB format version mismatch")
    source_sha = extras["source_sha256"].tobytes().hex()
    if source_sha != sha256(source_path):
        raise RuntimeError("GRB source checkpoint hash mismatch")
    rule_payload = decode_rule_payload(extras["rule_model_zlib"])
    runtime = deserialize_rule_model(rule_payload)
    nodes = runtime_rule_nodes(runtime)
    if extras["rule_nodes"].dtype != np.int32 or not np.array_equal(extras["rule_nodes"], nodes):
        raise RuntimeError("GRB rule node index mismatch")
    zero, one = decode_packed_counts(arrays)
    if len(zero) and not np.all(zero.astype(np.uint64) + one.astype(np.uint64) >= 3):
        raise RuntimeError("GRB retained a row below total=3")
    audit = {
        "checkpoint_sha256": sha256(path),
        "checkpoint_bytes": path.stat().st_size,
        "source_sha256": source_sha,
        "retained_rows": int(len(keys)),
        "overflow_rows": int(len(arrays["overflow_positions"])),
        "rule_blob_bytes": int(extras["rule_model_zlib"].nbytes),
        "rule_nodes": int(len(nodes)),
    }
    return arrays, runtime, audit


def rule_training_args() -> SimpleNamespace:
    return SimpleNamespace(
        history_width=256,
        max_back=8,
        slot_bits=49,
        train_examples=1_200_000,
        calibration_examples=40_000,
        test_examples=60_000,
        candidate_features=64,
        max_depth=6,
        minimum_node_examples=256,
        minimum_leaf=64,
        minimum_gain=1.0,
        minimum_calibration_support=16,
        base_weight_fit_fraction=0.75,
        residual_minimum_gain=0.10,
        residual_regularization=4.0,
        maximum_leaf_value=4.0,
    )


def compact_rule_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    model = metrics["model"]
    return {
        "learned_choice_bit_bpc": metrics["learned_choice_bit_bpc"],
        "estimated_character_bpc": metrics["estimated_character_bpc"],
        "base_weights": model["base_weights"],
        "residual_weights": model["residual_weights"],
        "base_split_counts": metrics["base_split_counts"],
        "residual_split_counts": metrics["residual_split_counts"],
        "model_json_bytes": len(json.dumps(model, separators=(",", ":")).encode("utf-8")),
    }


def train_rules(
    train: np.ndarray, code_arms: dict[str, tuple[np.ndarray, np.ndarray]],
    grammar: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    args = rule_training_args()
    train_ids = train[:RULE_TRAIN_CHARS]
    calibration_ids = train[RULE_TRAIN_CHARS:RULE_TRAIN_CHARS + RULE_CALIBRATION_CHARS]
    test_start = RULE_TRAIN_CHARS + RULE_CALIBRATION_CHARS
    internal_test = train[test_start:test_start + RULE_INTERNAL_TEST_CHARS]
    descriptors = aligned.feature_descriptors(args.max_back, args.slot_bits)
    columns = composer.lane_columns(descriptors)
    metrics: dict[str, dict[str, Any]] = {}
    runtimes: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        codes, lengths = code_arms[arm]
        metrics[arm], runtimes[arm] = c5x.fit_arm(
            arm, train_ids, calibration_ids, internal_test,
            codes, lengths, grammar, descriptors, columns, args,
        )
    audit = {
        "train_sha256": array_sha256(train_ids),
        "calibration_sha256": array_sha256(calibration_ids),
        "internal_test_sha256": array_sha256(internal_test),
        "natural_validation_read": False,
        "arguments": vars(args),
    }
    return metrics, runtimes, audit


def feature_matrix_for_positions(
    ids: np.ndarray, codes: np.ndarray, lengths: np.ndarray,
    positions: np.ndarray, model: dict[str, Any],
) -> np.ndarray:
    rows = np.zeros(
        (len(positions), model["max_back"] * model["slot_bits"] * 2),
        dtype=np.uint8,
    )
    for row, raw_position in enumerate(positions.tolist()):
        position = int(raw_position)
        start = max(0, position - model["max_back"])
        previous = [
            (int(codes[int(ids[index])]), int(lengths[int(ids[index])]))
            for index in range(start, position)
        ]
        rows[row] = aligned.feature_vector_from_codewords(
            previous, model["history_width"], model["max_back"], model["slot_bits"],
        )
    return rows


def residual_matrix(
    ids: np.ndarray, codes: np.ndarray, lengths: np.ndarray,
    positions: np.ndarray, model: dict[str, Any], nodes: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    features = feature_matrix_for_positions(ids, codes, lengths, positions, model)
    values = np.zeros((len(positions), len(nodes)), dtype=np.float64)
    for row in range(len(positions)):
        for column, node in enumerate(nodes.tolist()):
            values[row, column] = rule_residual(features[row], int(node), model)
    return values, {
        "seconds": time.perf_counter() - started,
        "features_sha256": array_sha256(features),
        "residual_sha256": array_sha256(values),
        "nonzero_rate": float(np.count_nonzero(values) / values.size) if values.size else 0.0,
        "residual_abs_mean": float(np.abs(values).mean()) if values.size else 0.0,
        "residual_abs_max": float(np.abs(values).max(initial=0.0)),
    }


@njit
def score_grb_projected_losses(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    token_terminals: np.ndarray,
    selected_positions: np.ndarray,
    parents: np.ndarray,
    edge_bits: np.ndarray,
    depths: np.ndarray,
    legal_terminals: np.ndarray,
    keys: np.ndarray,
    zero16: np.ndarray,
    one16: np.ndarray,
    overflow_positions: np.ndarray,
    overflow_zero: np.ndarray,
    overflow_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
    node_to_rule: np.ndarray,
    rule_residuals: np.ndarray,
    use_rules: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    raw_losses = np.empty(len(selected_positions), dtype=np.float64)
    projected_losses = np.empty(len(selected_positions), dtype=np.float64)
    normalization_errors = np.empty(len(selected_positions), dtype=np.float64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    target_outside = 0
    missing_long = 0
    rule_uses = 0
    global_probability = (float(stats[4]) + 0.5) / (float(stats[3] + stats[4]) + 1.0)
    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            node_log2[0] = 0.0
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent]
                event_bits_seen = bits_seen + int(depths[parent])
                one_probability = global_probability
                selected_long = 0
                if event_bits_seen >= g712.LONG_ORDER:
                    key_position = np.searchsorted(keys, parent_rolling)
                    if key_position < len(keys) and keys[key_position] == parent_rolling:
                        local_zero, local_one = lcc.packed_counts(
                            key_position, zero16, one16, overflow_positions,
                            overflow_zero, overflow_one,
                        )
                        total = float(local_zero + local_one)
                        if total >= 3.0:
                            one_probability = (float(local_one) + 0.5) / (total + 1.0)
                            selected_long = 1
                if selected_long == 0:
                    if event_bits_seen >= g712.SHORT_ORDER:
                        short = int(parent_rolling & np.uint64(len(short_zero) - 1))
                        local_zero = float(short_zero[short])
                        local_one = float(short_one[short])
                        total = local_zero + local_one
                        if total >= 1.0:
                            one_probability = (local_one + 0.5) / (total + 1.0)
                    if event_bits_seen >= g712.LONG_ORDER:
                        missing_long += 1
                        rule_index = int(node_to_rule[parent])
                        if use_rules == 1 and rule_index >= 0:
                            clipped = one_probability
                            if clipped < 1.0e-12:
                                clipped = 1.0e-12
                            elif clipped > 1.0 - 1.0e-12:
                                clipped = 1.0 - 1.0e-12
                            value = math.log(clipped / (1.0 - clipped)) + rule_residuals[cursor, rule_index]
                            if value >= 0.0:
                                one_probability = 1.0 / (1.0 + math.exp(-value))
                            else:
                                exp_value = math.exp(value)
                                one_probability = exp_value / (1.0 + exp_value)
                            rule_uses += 1
                if one_probability < g712.PROBABILITY_FLOOR:
                    one_probability = g712.PROBABILITY_FLOOR
                elif one_probability > 1.0 - g712.PROBABILITY_FLOOR:
                    one_probability = 1.0 - g712.PROBABILITY_FLOOR
                probability = one_probability if bit == 1 else 1.0 - one_probability
                node_log2[node] = node_log2[parent] + math.log2(probability)
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)
            maximum = -1.0e300
            for terminal in legal_terminals:
                value = node_log2[int(terminal)]
                if value > maximum:
                    maximum = value
            scaled_sum = 0.0
            for terminal in legal_terminals:
                scaled_sum += 2.0 ** (node_log2[int(terminal)] - maximum)
            log2_mass = maximum + math.log2(scaled_sum)
            normalized_sum = 0.0
            for terminal in legal_terminals:
                normalized_sum += 2.0 ** (node_log2[int(terminal)] - log2_mass)
            normalization_errors[cursor] = abs(normalized_sum - 1.0)
            target_terminal = int(token_terminals[token])
            target_log2 = node_log2[target_terminal]
            if target_log2 > log2_mass + 1.0e-10:
                target_outside += 1
            raw_losses[cursor] = -target_log2
            projected_losses[cursor] = -target_log2 + log2_mass
            cursor += 1
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return (
        raw_losses[:cursor], projected_losses[:cursor], normalization_errors[:cursor],
        target_outside, missing_long, rule_uses,
    )


def exact_gate(args: argparse.Namespace) -> int:
    if not FROZEN_C5X.exists():
        raise FileNotFoundError(FROZEN_C5X)
    if not CONTRACT.exists():
        raise FileNotFoundError(CONTRACT)
    frozen = json.loads(FROZEN_C5X.read_text(encoding="utf-8"))
    serializable = frozen["arms"]["TRUE"]["model"]
    blob = encode_rule_model(serializable, 16)
    first = deserialize_rule_model(decode_rule_payload(blob))
    second_blob = encode_rule_model(serializable, 16)
    second = deserialize_rule_model(decode_rule_payload(second_blob))
    nodes = runtime_rule_nodes(first)
    rng = np.random.default_rng(4_014_001)
    feature_width = first["max_back"] * first["slot_bits"] * 2
    features = rng.integers(0, 2, size=(32, feature_width), dtype=np.uint8)
    sampled_nodes = nodes[np.linspace(0, len(nodes) - 1, min(32, len(nodes)), dtype=np.int64)]
    errors = []
    for row in range(len(features)):
        for node in sampled_nodes.tolist():
            a = rule_runtime.query_probability(features[row], int(node), first)
            b = rule_runtime.query_probability(features[row], int(node), second)
            errors.append(abs(a - b))
    specials: list[str]
    with np.load(args.cache, allow_pickle=True) as cache:
        chars = [str(value) for value in cache["chars"].tolist()]
    specials = [character for character in chars if not g712.is_hangul(character)]
    _grammar, _trie, grammar_checks = grammar_objects(specials)
    full, full_audit = lcc.strict_load_packed(args.true_full)
    zero, one = decode_packed_counts(full)
    totals = zero.astype(np.uint64) + one.astype(np.uint64)
    removed = totals == DROP_TOTAL
    no_evidence_node = next(node for node in range(len(_trie[0])) if node not in set(nodes.tolist()))
    zero_features = np.zeros(feature_width, dtype=np.uint8)
    no_evidence_residual = rule_residual(zero_features, no_evidence_node, first)
    checks = {
        "contract_exists": CONTRACT.exists(),
        "rule_roundtrip_error_le_1e_12": max(errors, default=0.0) <= 1.0e-12,
        "rule_blob_deterministic": np.array_equal(blob, second_blob),
        "grammar_nodes_bit_identical": all(grammar_checks.values()),
        "source_checkpoint_strict": full_audit["live_rows"] == len(full["keys"]),
        "source_has_total2_rows": bool(removed.any()),
        "drop_set_exactly_total2": bool(np.all(totals[removed] == DROP_TOTAL)),
        "keep_set_exactly_ge3": bool(np.all(totals[~removed] >= DROP_TOTAL + 1)),
        "no_evidence_residual_zero": no_evidence_residual == 0.0,
        "natural_validation_not_read": True,
    }
    report = {
        "schema": "GLIM4_GRB_EXACT_GATE_V1",
        "verdict": "PASS_GRB_EXACT_GATE" if all(checks.values()) else "FAIL_GRB_EXACT_GATE",
        "checks": checks,
        "grammar": grammar_checks,
        "source": full_audit,
        "capacity": {
            "source_rows": int(len(totals)),
            "total2_rows": int(removed.sum()),
            "retained_rows": int((~removed).sum()),
            "projected_primary_bytes": int((~removed).sum() * 12),
            "rule_nodes": int(len(nodes)),
            "rule_blob_bytes": int(blob.nbytes),
        },
        "exactness": {
            "rule_roundtrip_max_error": max(errors, default=0.0),
            "no_evidence_residual": no_evidence_residual,
        },
        "provenance": {
            "code_sha256": sha256(Path(__file__)),
            "contract_sha256": sha256(CONTRACT),
            "frozen_c5x_sha256": sha256(FROZEN_C5X),
            "true_full_sha256": sha256(args.true_full),
            "natural_validation_read": False,
        },
    }
    save_json_once(args.gate, report)
    print(json.dumps({"verdict": report["verdict"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 2


def natural_experiment(args: argparse.Namespace) -> int:
    if args.result.exists():
        raise FileExistsError("natural result already exists")
    checkpoint_exists = (args.true_grb.exists(), args.shuffle_grb.exists())
    if checkpoint_exists[0] != checkpoint_exists[1]:
        raise RuntimeError("only one GRB checkpoint exists; refusing an asymmetric resume")
    resume_existing_checkpoints = all(checkpoint_exists)
    gate = json.loads(args.gate.read_text(encoding="utf-8"))
    if gate.get("verdict") != "PASS_GRB_EXACT_GATE":
        raise RuntimeError("GRB exact gate did not pass")
    if gate["provenance"]["code_sha256"] != sha256(Path(__file__)):
        raise RuntimeError("GRB code changed after exact gate")
    if gate["provenance"]["contract_sha256"] != sha256(CONTRACT):
        raise RuntimeError("GRB contract changed after exact gate")

    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    train = payload["train"][:args.train_chars].astype(np.int32, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    code_arms, code_audits = lcc.code_tables(chars, train, args.seed)
    specials = [character for character in chars if not g712.is_hangul(character)]
    grammar, trie, grammar_checks = grammar_objects(specials)
    if not all(grammar_checks.values()):
        raise RuntimeError(f"grammar alignment failed: {grammar_checks}")

    full_paths = {"TRUE": args.true_full, "SHUFFLE": args.shuffle_full}
    grb_paths = {"TRUE": args.true_grb, "SHUFFLE": args.shuffle_grb}
    full_models: dict[str, dict[str, np.ndarray]] = {}
    full_audits: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        full_models[arm], full_audits[arm] = lcc.strict_load_packed(full_paths[arm])
        codes, lengths = code_arms[arm]
        if not np.array_equal(full_models[arm]["codes"], codes) or not np.array_equal(full_models[arm]["lengths"], lengths):
            raise RuntimeError(f"{arm} LCC code table does not match registered seed")

    rule_metrics, rule_models, rule_train_audit = train_rules(train, code_arms, grammar)
    build_audits: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        arrays, build_audits[arm], rebuilt = pruned_arrays(
            full_models[arm], rule_metrics[arm]["model"],
            rule_training_args().minimum_calibration_support,
            full_audits[arm]["checkpoint_sha256"],
        )
        nodes = runtime_rule_nodes(rule_models[arm])
        if not np.array_equal(nodes, runtime_rule_nodes(rebuilt)):
            raise RuntimeError(f"{arm} serialized rule nodes changed")
        probe_rng = np.random.default_rng(args.seed + (0 if arm == "TRUE" else 1))
        probe = probe_rng.integers(
            0, 2,
            size=rule_models[arm]["max_back"] * rule_models[arm]["slot_bits"] * 2,
            dtype=np.uint8,
        )
        query_error = 0.0
        for node in nodes[::max(1, len(nodes) // 32)].tolist():
            query_error = max(
                query_error,
                abs(
                    rule_runtime.query_probability(probe, int(node), rule_models[arm])
                    - rule_runtime.query_probability(probe, int(node), rebuilt)
                ),
            )
        build_audits[arm]["serialized_query_max_error"] = query_error
        if query_error > 1.0e-12:
            raise RuntimeError(f"{arm} rule serialization changed query")
        if resume_existing_checkpoints:
            with np.load(grb_paths[arm], allow_pickle=False) as existing:
                for name in ("rule_model_zlib", "rule_nodes", "source_sha256", "format_version"):
                    if not np.array_equal(existing[name], arrays[name]):
                        raise RuntimeError(f"{arm} resumed GRB checkpoint differs at {name}")
                if len(existing["keys"]) != len(arrays["keys"]):
                    raise RuntimeError(f"{arm} resumed GRB retained-row count differs")
        else:
            save_npz_once(grb_paths[arm], arrays)
        del arrays

    grb_models: dict[str, dict[str, np.ndarray]] = {}
    loaded_rules: dict[str, dict[str, Any]] = {}
    grb_audits: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        grb_models[arm], loaded_rules[arm], grb_audits[arm] = strict_load_grb(
            grb_paths[arm], full_paths[arm],
        )
        if not np.array_equal(grb_models[arm]["codes"], code_arms[arm][0]):
            raise RuntimeError(f"{arm} GRB code table mismatch")

    pre_validation_checks = {
        "grammar_nodes_bit_identical": all(grammar_checks.values()),
        "rule_train_used_only_train_partition": rule_train_audit["natural_validation_read"] is False,
        "true_removed_exactly_total2": build_audits["TRUE"]["removed_exactly_total2"],
        "shuffle_removed_exactly_total2": build_audits["SHUFFLE"]["removed_exactly_total2"],
        "true_retained_ge3": build_audits["TRUE"]["retained_exactly_ge3"],
        "shuffle_retained_ge3": build_audits["SHUFFLE"]["retained_exactly_ge3"],
        "true_rule_roundtrip_exact": build_audits["TRUE"]["serialized_query_max_error"] <= 1.0e-12,
        "shuffle_rule_roundtrip_exact": build_audits["SHUFFLE"]["serialized_query_max_error"] <= 1.0e-12,
        "source_hashes_strict": all(
            grb_audits[arm]["source_sha256"] == full_audits[arm]["checkpoint_sha256"]
            for arm in ARMS
        ),
    }
    if not all(pre_validation_checks.values()):
        raise RuntimeError(f"pre-validation GRB gate failed: {pre_validation_checks}")

    # This is the only line that opens the sealed natural tail.
    validation = payload["val"][-args.validation_chars:].astype(np.int64, copy=False)
    selected_positions = np.unique(
        np.linspace(1, len(validation) - 1, args.sample_positions, dtype=np.int64)
    )
    legal_codes, legal_lengths, _legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, legal_terminals = trie

    arm_reports: dict[str, Any] = {}
    losses: dict[str, dict[str, np.ndarray]] = {}
    for arm in ARMS:
        codes, lengths = code_arms[arm]
        terminals = g714.token_terminal_nodes(
            codes, lengths, legal_codes, legal_lengths, legal_terminals,
        )
        nodes = runtime_rule_nodes(loaded_rules[arm])
        node_to_rule = np.full(len(parents), -1, dtype=np.int32)
        node_to_rule[nodes] = np.arange(len(nodes), dtype=np.int32)
        residuals, residual_audit = residual_matrix(
            validation, codes, lengths, selected_positions, loaded_rules[arm], nodes,
        )

        score_started = time.perf_counter()
        full_raw, full_projected, full_norm, full_outside = lcc.score_packed_projected_losses(
            validation, codes, lengths, terminals, selected_positions,
            parents, edge_bits, depths, legal_terminals,
            full_models[arm]["keys"], full_models[arm]["zero16"], full_models[arm]["one16"],
            full_models[arm]["overflow_positions"], full_models[arm]["overflow_zero"],
            full_models[arm]["overflow_one"], full_models[arm]["short_zero"],
            full_models[arm]["short_one"], full_models[arm]["stats"],
        )
        prune_raw, prune_projected, prune_norm, prune_outside, prune_missing, _ = score_grb_projected_losses(
            validation, codes, lengths, terminals, selected_positions,
            parents, edge_bits, depths, legal_terminals,
            grb_models[arm]["keys"], grb_models[arm]["zero16"], grb_models[arm]["one16"],
            grb_models[arm]["overflow_positions"], grb_models[arm]["overflow_zero"],
            grb_models[arm]["overflow_one"], grb_models[arm]["short_zero"],
            grb_models[arm]["short_one"], grb_models[arm]["stats"],
            node_to_rule, residuals, 0,
        )
        grb_raw, grb_projected, grb_norm, grb_outside, grb_missing, rule_uses = score_grb_projected_losses(
            validation, codes, lengths, terminals, selected_positions,
            parents, edge_bits, depths, legal_terminals,
            grb_models[arm]["keys"], grb_models[arm]["zero16"], grb_models[arm]["one16"],
            grb_models[arm]["overflow_positions"], grb_models[arm]["overflow_zero"],
            grb_models[arm]["overflow_one"], grb_models[arm]["short_zero"],
            grb_models[arm]["short_one"], grb_models[arm]["stats"],
            node_to_rule, residuals, 1,
        )
        score_seconds = time.perf_counter() - score_started
        losses[arm] = {
            "FULL": full_projected,
            "PRUNE": prune_projected,
            "GRB": grb_projected,
        }
        arm_reports[arm] = {
            "FULL": lcc.summarize_projected(full_raw, full_projected, full_norm, full_outside),
            "PRUNE": lcc.summarize_projected(prune_raw, prune_projected, prune_norm, prune_outside),
            "GRB": lcc.summarize_projected(grb_raw, grb_projected, grb_norm, grb_outside),
            "storage": {
                "full_checkpoint_bytes": full_audits[arm]["checkpoint_bytes"],
                "grb_checkpoint_bytes": grb_audits[arm]["checkpoint_bytes"],
                "ratio": grb_audits[arm]["checkpoint_bytes"] / full_audits[arm]["checkpoint_bytes"],
                "removed_total2_rows": build_audits[arm]["removed_total2_rows"],
                "retained_rows": grb_audits[arm]["retained_rows"],
                "rule_blob_bytes": grb_audits[arm]["rule_blob_bytes"],
                "rule_nodes": grb_audits[arm]["rule_nodes"],
            },
            "rule": compact_rule_summary(rule_metrics[arm]),
            "rule_residual": residual_audit,
            "runtime": {
                "three_scores_seconds": score_seconds,
                "missing_long_queries": int(grb_missing),
                "prune_missing_long_queries": int(prune_missing),
                "rule_uses": int(rule_uses),
                "rule_use_rate_of_missing": float(rule_uses / grb_missing) if grb_missing else 0.0,
            },
        }

    true_rule_gain = losses["TRUE"]["PRUNE"] - losses["TRUE"]["GRB"]
    shuffle_rule_gain = losses["SHUFFLE"]["PRUNE"] - losses["SHUFFLE"]["GRB"]
    ownership = true_rule_gain - shuffle_rule_gain
    true_full_minus_grb = losses["TRUE"]["FULL"] - losses["TRUE"]["GRB"]
    comparisons = {
        "true_rule_gain_prune_minus_grb": lcc.bootstrap(true_rule_gain, args.seed + 11),
        "shuffle_rule_gain_prune_minus_grb": lcc.bootstrap(shuffle_rule_gain, args.seed + 12),
        "canonical_rule_ownership": lcc.bootstrap(ownership, args.seed + 13),
        "true_full_minus_grb": lcc.bootstrap(true_full_minus_grb, args.seed + 14),
    }
    true_storage_ratio = arm_reports["TRUE"]["storage"]["ratio"]
    true_degradation = -comparisons["true_full_minus_grb"]["mean"]
    checks = {
        "pre_validation_gate_all_true": all(pre_validation_checks.values()),
        "true_storage_ratio_le_0_82": true_storage_ratio <= 0.82,
        "true_grb_degradation_le_0_010": true_degradation <= 0.010,
        "true_rule_gain_ge_0_005": comparisons["true_rule_gain_prune_minus_grb"]["mean"] >= 0.005,
        "true_rule_gain_ci_positive": comparisons["true_rule_gain_prune_minus_grb"]["ci95"][0] > 0.0,
        "canonical_rule_ownership_ge_0_005": comparisons["canonical_rule_ownership"]["mean"] >= 0.005,
        "canonical_rule_ownership_ci_positive": comparisons["canonical_rule_ownership"]["ci95"][0] > 0.0,
        "normalization_error_le_1e_9": all(
            arm_reports[arm][mode]["normalization_error_max"] <= 1.0e-9
            for arm in ARMS for mode in ("FULL", "PRUNE", "GRB")
        ),
        "targets_all_legal": all(
            arm_reports[arm][mode]["target_outside_count"] == 0
            for arm in ARMS for mode in ("FULL", "PRUNE", "GRB")
        ),
        "all_finite": all(
            arm_reports[arm][mode]["finite"]
            for arm in ARMS for mode in ("FULL", "PRUNE", "GRB")
        ),
    }
    report = {
        "schema": SCHEMA,
        "verdict": "PASS_GRB_RULE_BRAIN" if all(checks.values()) else "KILL_GRB_RULE_BRAIN",
        "configuration": {
            "train_chars": int(len(train)),
            "rule_train_chars": RULE_TRAIN_CHARS,
            "rule_calibration_chars": RULE_CALIBRATION_CHARS,
            "fresh_validation_slice": f"last_{len(validation)}",
            "sample_positions": int(len(selected_positions)),
            "drop_total": DROP_TOTAL,
            "seed": args.seed,
            "external_pretrained_model_weight_embedding_teacher": False,
            "resumed_identical_pre_score_checkpoints": resume_existing_checkpoints,
        },
        "hypothesis": "shared boundary-aligned Boolean residual replaces count2 episodic rows",
        "checks": checks,
        "pre_validation_checks": pre_validation_checks,
        "arms": arm_reports,
        "comparisons": comparisons,
        "derived": {
            "true_storage_ratio": true_storage_ratio,
            "true_grb_degradation_bpc": true_degradation,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "provenance": {
            "code_sha256": sha256(Path(__file__)),
            "contract_sha256": sha256(CONTRACT),
            "gate_sha256": sha256(args.gate),
            "cache_sha256": sha256(args.cache),
            "validation_sha256": array_sha256(validation),
            "selected_positions_sha256": array_sha256(selected_positions),
            "code_audits": code_audits,
            "rule_train_audit": rule_train_audit,
            "full_checkpoints": {
                arm: full_audits[arm] for arm in ARMS
            },
            "grb_checkpoints": {
                arm: grb_audits[arm] for arm in ARMS
            },
            "natural_result_glob_count_before_save": len(list(ROOT.glob("GLIM4_GRB_ONE_EXPERIMENT_100M*.json"))),
            "prior_attempt_opened_validation_but_failed_before_first_score": resume_existing_checkpoints,
        },
        "claim_boundary": "One sealed rule-brain plus exception-ledger test; not Transformer, meaning, latency, or energy victory.",
    }
    if report["provenance"]["natural_result_glob_count_before_save"] != 0:
        raise RuntimeError("a GRB natural result already exists")
    save_json_once(args.result, report)
    print(json.dumps({
        "verdict": report["verdict"],
        "checks": checks,
        "true": {
            "full_bpc": arm_reports["TRUE"]["FULL"]["projected_bpc"],
            "prune_bpc": arm_reports["TRUE"]["PRUNE"]["projected_bpc"],
            "grb_bpc": arm_reports["TRUE"]["GRB"]["projected_bpc"],
            "storage_ratio": true_storage_ratio,
        },
        "comparisons": comparisons,
    }, indent=2))
    return 0 if all(checks.values()) else 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--natural", action="store_true")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--gate", type=Path, default=DEFAULT_GATE)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--true-full", type=Path, default=DEFAULT_TRUE_FULL)
    parser.add_argument("--shuffle-full", type=Path, default=DEFAULT_SHUFFLE_FULL)
    parser.add_argument("--true-grb", type=Path, default=DEFAULT_TRUE_GRB)
    parser.add_argument("--shuffle-grb", type=Path, default=DEFAULT_SHUFFLE_GRB)
    parser.add_argument("--train-chars", type=int, default=100_000_000)
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1_024)
    parser.add_argument("--seed", type=int, default=713_101)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.audit_only == args.natural:
        raise SystemExit("select exactly one of --audit-only or --natural")
    if args.audit_only:
        raise SystemExit(exact_gate(args))
    raise SystemExit(natural_experiment(args))


if __name__ == "__main__":
    main()
