#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU-only full-heldout reachability audit for GLIM3 685 GRTG."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
OUT = ROOT / "GLIM3_685_GRTG_ORACLE_AUDIT.json"
HORIZON = 64
SEED = 685_101
TARGET_BPC = 0.15
CHO = 19
JUNG = 21
JONG = 28


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest().upper()


def components(chars: list[str]) -> np.ndarray:
    result = np.full((len(chars), 3), -1, dtype=np.int16)
    for token, character in enumerate(chars):
        if len(character) != 1 or not ("가" <= character <= "힣"):
            continue
        offset = ord(character) - 0xAC00
        result[token] = (offset // 588, (offset % 588) // 28, offset % 28)
    return result


def frequency_matched_shuffle(
    base: np.ndarray, frequency: np.ndarray
) -> tuple[np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(SEED)
    is_hangul = base[:, 0] >= 0
    band = np.floor(np.log2(np.maximum(frequency, 1))).astype(np.int16)
    donor = np.arange(len(base), dtype=np.int32)
    groups = 0
    singleton = 0
    for hangul in (False, True):
        for bucket in np.unique(band[is_hangul == hangul]):
            ids = np.flatnonzero((is_hangul == hangul) & (band == bucket)).astype(np.int32)
            if len(ids) < 2:
                singleton += len(ids)
                continue
            rng.shuffle(ids)
            shift = int(rng.integers(1, len(ids)))
            donor[ids] = np.roll(ids, shift)
            groups += 1
    shuffled = base[donor].copy()
    changed_hangul = int(np.count_nonzero(np.any(shuffled[is_hangul] != base[is_hangul], axis=1)))
    return shuffled, {
        "groups": groups,
        "singleton_rows": singleton,
        "hangul_rows": int(is_hangul.sum()),
        "changed_hangul_rows": changed_hangul,
        "fixed_hangul_rows": int(is_hangul.sum()) - changed_hangul,
        "donor_sha256": sha256_array(donor),
    }


def scan(ids: np.ndarray, mapping: np.ndarray, vocab: int) -> dict[str, object]:
    exact_count = np.zeros(vocab, dtype=np.int32)
    cj_count = np.zeros(CHO * JUNG, dtype=np.int32)
    ct_count = np.zeros(CHO * JONG, dtype=np.int32)
    jt_count = np.zeros(JUNG * JONG, dtype=np.int32)
    total = len(ids)
    hangul_targets = 0
    exact_reach = 0
    one_edit_reach = 0
    extra_reach = 0
    route_c = route_j = route_t = 0
    extra_by_band: dict[int, list[int]] = {}

    def update(token: int, delta: int) -> None:
        exact_count[token] += delta
        c, j, k = (int(x) for x in mapping[token])
        if c < 0:
            return
        cj_count[c * JUNG + j] += delta
        ct_count[c * JONG + k] += delta
        jt_count[j * JONG + k] += delta

    for position, raw_target in enumerate(ids):
        target = int(raw_target)
        present = int(exact_count[target])
        exact = present > 0
        if exact:
            exact_reach += 1
        c, j, k = (int(x) for x in mapping[target])
        if c >= 0:
            hangul_targets += 1
            via_t = int(cj_count[c * JUNG + j]) > present
            via_j = int(ct_count[c * JONG + k]) > present
            via_c = int(jt_count[j * JONG + k]) > present
            one_edit = via_c or via_j or via_t
            if one_edit:
                one_edit_reach += 1
            if via_c:
                route_c += 1
            if via_j:
                route_j += 1
            if via_t:
                route_t += 1
            if one_edit and not exact:
                extra_reach += 1
        update(target, 1)
        if position >= HORIZON:
            update(int(ids[position - HORIZON]), -1)

    return {
        "tokens": total,
        "hangul_targets": hangul_targets,
        "hangul_target_rate": hangul_targets / total,
        "exact_copy_tokens": exact_reach,
        "exact_copy_rate": exact_reach / total,
        "one_edit_tokens": one_edit_reach,
        "one_edit_rate": one_edit_reach / total,
        "one_edit_extra_without_copy_tokens": extra_reach,
        "one_edit_extra_without_copy_rate": extra_reach / total,
        "route_availability_tokens": {
            "replace_cho": route_c,
            "replace_jung": route_j,
            "replace_jong": route_t,
        },
    }


def main() -> None:
    payload = np.load(CACHE, allow_pickle=True)
    train = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    vocab = len(chars)
    base = components(chars)
    if tuple(base[chars.index("가")]) != (0, 0, 0):
        raise RuntimeError("Hangul component self-test failed")
    frequency = np.bincount(train, minlength=vocab)
    shuffled, shuffle_audit = frequency_matched_shuffle(base, frequency)
    true = scan(val, base, vocab)
    control = scan(val, shuffled, vocab)
    uniform_bpc = math.log2(vocab)
    true_rate = float(true["one_edit_extra_without_copy_rate"])
    control_rate = float(control["one_edit_extra_without_copy_rate"])
    ceiling = true_rate * uniform_bpc
    ownership_mass = true_rate - control_rate
    gates = {
        "full_2m_heldout_scanned": int(true["tokens"]) == 2_000_000,
        "shuffle_changes_every_nonsingleton_hangul": shuffle_audit["fixed_hangul_rows"] == 0,
        "perfect_extra_reach_ceiling_ge_0_15_bpc": ceiling >= TARGET_BPC,
        "true_extra_reach_exceeds_shuffle": ownership_mass > 0.0,
    }
    if not gates["perfect_extra_reach_ceiling_ge_0_15_bpc"]:
        verdict = "KILL_GRTG_FULL_BPC_MASS_CEILING"
    elif not gates["true_extra_reach_exceeds_shuffle"]:
        verdict = "PARK_GRTG_REACHABILITY_NOT_GLIM_OWNED"
    else:
        verdict = "PASS_GRTG_TO_CAUSAL_SELECTOR_AUDIT"
    result = {
        "experiment": "GLIM3_685_GRTG_ORACLE_AUDIT_V1",
        "verdict": verdict,
        "cpu_only": True,
        "model_training_or_evaluation": False,
        "cache": CACHE.name,
        "cache_sha256": sha256_file(CACHE),
        "configuration": {
            "horizon": HORIZON,
            "vocabulary": vocab,
            "train_tokens_for_frequency_only": len(train),
            "heldout_tokens": len(val),
            "shuffle_seed": SEED,
            "uniform_bpc": uniform_bpc,
            "target_bpc": TARGET_BPC,
        },
        "mapping": {
            "true_sha256": sha256_array(base),
            "shuffle_sha256": sha256_array(shuffled),
            "shuffle_audit": shuffle_audit,
        },
        "true": true,
        "frequency_matched_shuffle": control,
        "oracle_ceiling": {
            "true_extra_perfect_from_uniform_full_bpc": ceiling,
            "true_minus_shuffle_extra_reach_rate": ownership_mass,
            "bits_per_reached_event_needed_for_0_15": TARGET_BPC / max(true_rate, 1e-12),
        },
        "gates": gates,
        "claim_boundary": (
            "Reachability and an intentionally impossible perfect-prediction ceiling only. "
            "No selector learnability, model BPC gain, generation, or scaling claim."
        ),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
