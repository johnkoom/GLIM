#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train-only route compressibility audit for GLIM3 685 GRTG."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SOURCE = ROOT / "GLIM3_685_GRTG_ORACLE_AUDIT.json"
OUT = ROOT / "GLIM3_685_GRTG_ROUTE_ENTROPY_AUDIT.json"
HORIZON = 64
TRAIN_LIMIT = 10_000_000
ALPHA = 0.5
TARGET_BPC = 0.15
CHO, JUNG, JONG = 19, 21, 28
K_OPERATOR = CHO * (CHO - 1) + JUNG * (JUNG - 1) + JONG * (JONG - 1)
K_ROUTE = K_OPERATOR * 7


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest().upper()


def lag_bucket(lag: int) -> int:
    return int(lag - 1).bit_length()


class RecentDistinct:
    def __init__(self, size: int) -> None:
        self.p1 = np.full(size, -1, dtype=np.int64)
        self.p2 = np.full(size, -1, dtype=np.int64)
        self.v1 = np.full(size, -1, dtype=np.int16)
        self.v2 = np.full(size, -1, dtype=np.int16)

    def different(self, key: int, value: int, minimum: int) -> tuple[int, int]:
        if int(self.v1[key]) != value and int(self.p1[key]) >= 0 and int(self.p1[key]) >= minimum:
            return int(self.p1[key]), int(self.v1[key])
        if int(self.v2[key]) != value and int(self.p2[key]) >= 0 and int(self.p2[key]) >= minimum:
            return int(self.p2[key]), int(self.v2[key])
        return -1, -1

    def update(self, key: int, value: int, position: int) -> None:
        first_value = int(self.v1[key])
        if first_value == value:
            self.p1[key] = position
            return
        old_position = int(self.p1[key])
        old_value = first_value
        self.p2[key] = old_position
        self.v2[key] = old_value
        self.p1[key] = position
        self.v1[key] = value


def collect(
    ids: np.ndarray, mapping: np.ndarray
) -> tuple[Counter[tuple[int, int, int]], Counter[tuple[int, int, int, int]], dict[str, int]]:
    last_token = np.full(len(mapping), -1, dtype=np.int64)
    cj = RecentDistinct(CHO * JUNG)
    ct = RecentDistinct(CHO * JONG)
    jt = RecentDistinct(JUNG * JONG)
    operators: Counter[tuple[int, int, int]] = Counter()
    routes: Counter[tuple[int, int, int, int]] = Counter()
    exact = extra = hangul = 0
    changed = [0, 0, 0]

    for position, raw_target in enumerate(ids):
        token = int(raw_target)
        c, j, k = (int(x) for x in mapping[token])
        minimum = position - HORIZON
        if c >= 0:
            hangul += 1
            if int(last_token[token]) >= 0 and int(last_token[token]) >= minimum:
                exact += 1
            else:
                candidates = []
                source_position, source_value = jt.different(j * JONG + k, c, minimum)
                if source_position >= 0:
                    candidates.append((source_position, 0, source_value, c))
                source_position, source_value = ct.different(c * JONG + k, j, minimum)
                if source_position >= 0:
                    candidates.append((source_position, 1, source_value, j))
                source_position, source_value = cj.different(c * JUNG + j, k, minimum)
                if source_position >= 0:
                    candidates.append((source_position, 2, source_value, k))
                if candidates:
                    source_position, component, source_value, target_value = max(candidates)
                    lag = position - source_position
                    operator = (component, source_value, target_value)
                    route = operator + (lag_bucket(lag),)
                    operators[operator] += 1
                    routes[route] += 1
                    changed[component] += 1
                    extra += 1

            last_token[token] = position
            cj.update(c * JUNG + j, k, position)
            ct.update(c * JONG + k, j, position)
            jt.update(j * JONG + k, c, position)
        else:
            last_token[token] = position

    return operators, routes, {
        "tokens": len(ids),
        "hangul": hangul,
        "exact_copy_hangul": exact,
        "extra_routes": extra,
        "extra_route_rate_all": extra / len(ids),
        "changed_cho": changed[0],
        "changed_jung": changed[1],
        "changed_jong": changed[2],
    }


def cross_entropy(
    train_counts: Counter[tuple], test_counts: Counter[tuple], alphabet: int
) -> dict[str, float | int]:
    train_total = sum(train_counts.values())
    test_total = sum(test_counts.values())
    denominator = train_total + ALPHA * alphabet
    bits = 0.0
    unseen = 0
    for label, count in test_counts.items():
        fitted = train_counts.get(label, 0)
        if fitted == 0:
            unseen += count
        bits -= count * math.log2((fitted + ALPHA) / denominator)
    return {
        "train_events": train_total,
        "test_events": test_total,
        "train_seen_labels": len(train_counts),
        "test_seen_labels": len(test_counts),
        "test_unseen_events": unseen,
        "test_unseen_rate": unseen / max(test_total, 1),
        "heldout_cross_entropy_bits_per_route": bits / max(test_total, 1),
    }


def main() -> None:
    cache = np.load(CACHE, allow_pickle=True)
    train = cache["train"].astype(np.int64, copy=False)[:TRAIN_LIMIT]
    val = cache["val"].astype(np.int64, copy=False)
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    chars = [str(x) for x in cache["chars"].tolist()]
    true_mapping = np.full((len(chars), 3), -1, dtype=np.int16)
    for token, character in enumerate(chars):
        if len(character) == 1 and "가" <= character <= "힣":
            offset = ord(character) - 0xAC00
            true_mapping[token] = (offset // 588, (offset % 588) // 28, offset % 28)
    frequency = np.bincount(cache["train"], minlength=len(chars))
    rng = np.random.default_rng(source["configuration"]["shuffle_seed"])
    hangul = true_mapping[:, 0] >= 0
    band = np.floor(np.log2(np.maximum(frequency, 1))).astype(np.int16)
    donor = np.arange(len(chars), dtype=np.int32)
    for flag in (False, True):
        for bucket in np.unique(band[hangul == flag]):
            ids = np.flatnonzero((hangul == flag) & (band == bucket)).astype(np.int32)
            if len(ids) < 2:
                continue
            rng.shuffle(ids)
            donor[ids] = np.roll(ids, int(rng.integers(1, len(ids))))
    shuffled_mapping = true_mapping[donor].copy()
    if sha256_array(true_mapping) != source["mapping"]["true_sha256"]:
        raise RuntimeError("true mapping provenance mismatch")
    if sha256_array(shuffled_mapping) != source["mapping"]["shuffle_sha256"]:
        raise RuntimeError("shuffle mapping provenance mismatch")

    true_train_op, true_train_route, true_train_meta = collect(train, true_mapping)
    true_test_op, true_test_route, true_test_meta = collect(val, true_mapping)
    shuf_train_op, shuf_train_route, shuf_train_meta = collect(train, shuffled_mapping)
    shuf_test_op, shuf_test_route, shuf_test_meta = collect(val, shuffled_mapping)
    true_op = cross_entropy(true_train_op, true_test_op, K_OPERATOR)
    shuf_op = cross_entropy(shuf_train_op, shuf_test_op, K_OPERATOR)
    true_route = cross_entropy(true_train_route, true_test_route, K_ROUTE)
    shuf_route = cross_entropy(shuf_train_route, shuf_test_route, K_ROUTE)
    op_advantage = float(shuf_op["heldout_cross_entropy_bits_per_route"]) - float(
        true_op["heldout_cross_entropy_bits_per_route"]
    )
    route_advantage = float(shuf_route["heldout_cross_entropy_bits_per_route"]) - float(
        true_route["heldout_cross_entropy_bits_per_route"]
    )
    common_rate = min(
        float(true_test_meta["extra_route_rate_all"]),
        float(shuf_test_meta["extra_route_rate_all"]),
    )
    full_bpc_proxy = common_rate * route_advantage
    gates = {
        "mapping_provenance_exact": True,
        "train_only_counts": True,
        "full_heldout_2m": true_test_meta["tokens"] == 2_000_000,
        "true_operator_more_compressible": op_advantage > 0.0,
        "true_route_more_compressible": route_advantage > 0.0,
        "route_compressibility_proxy_ge_0_15_bpc": full_bpc_proxy >= TARGET_BPC,
    }
    verdict = (
        "PASS_GRTG_ROUTE_COMPRESSIBILITY_TO_MODEL_PREFLIGHT"
        if all(gates.values())
        else "KILL_GRTG_NO_LARGE_ROUTE_COMPRESSIBILITY_SIGNAL"
    )
    result = {
        "experiment": "GLIM3_685_GRTG_ROUTE_ENTROPY_AUDIT_V1",
        "verdict": verdict,
        "cpu_only": True,
        "model_training_or_evaluation": False,
        "configuration": {
            "horizon": HORIZON,
            "train_tokens": len(train),
            "heldout_tokens": len(val),
            "alpha": ALPHA,
            "operator_alphabet": K_OPERATOR,
            "route_alphabet": K_ROUTE,
        },
        "true": {
            "train": true_train_meta,
            "heldout": true_test_meta,
            "operator": true_op,
            "route": true_route,
        },
        "frequency_matched_shuffle": {
            "train": shuf_train_meta,
            "heldout": shuf_test_meta,
            "operator": shuf_op,
            "route": shuf_route,
        },
        "ownership": {
            "operator_ce_advantage_bits_per_route": op_advantage,
            "route_ce_advantage_bits_per_route": route_advantage,
            "common_extra_route_rate": common_rate,
            "full_bpc_compressibility_proxy": full_bpc_proxy,
            "target_bpc": TARGET_BPC,
        },
        "gates": gates,
        "claim_boundary": (
            "Nearest-gold-route label compressibility audit. The target is used only to label "
            "heldout routes, so this is not an inference algorithm or a BPC estimate."
        ),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
