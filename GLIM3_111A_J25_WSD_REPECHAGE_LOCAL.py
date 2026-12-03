#!/usr/bin/env python3
"""GLIM3 111A: leak-free J25 WSD repechage for frozen 105B/110K signals."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any
import zipfile

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as exact104a
import GLIM3_110K_COUNTERFACTUAL_FUTURE_SHADOW_OPERATOR_LOCAL as shadow110k


CODE_VERSION = "GLIM3_111A_J25_WSD_REPECHAGE_LOCAL"
CARD_PATH = Path("GLIM3_111A_실험카드.md")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_ARCHIVE = Path(
    r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip"
)
DEFAULT_RESULTS = Path("glim3_111a_j25_wsd_repechage_results.json")

SEED = 111_101
AUDIT_SALT = "GLIM3_111A_AUDIT"
MAX_PAIRS = 1_024
MAX_PAIRS_PER_GROUP = 6
MIN_PAIRS = 512
MIN_GROUPS = 128
LEFT_CHARS = 48
RIGHT_CHARS = 24
HORIZONS = (0, 4, 12, 24)
BATCH_SIZE = 64
CONTROL_REPEATS = 32
BOOTSTRAP_REPEATS = 2_000

BASELINE_ARMS = ("101_endpoint_sign", "101_endpoint_q3_bits")
CANDIDATE_ARMS = (
    "105b_transition_sign",
    "105b_transition_q3_bits",
    "105b_endpoint_transition_sign_concat",
)
PRIMARY_ARM = "105b_endpoint_transition_sign_concat"
DIAGNOSTIC_ARM = "110k_occurrence_future_shadow_256_diag"


@dataclass(frozen=True)
class Occurrence:
    uid: str
    document_id: str
    source: str
    form: str
    pos: str
    sense: str
    sentence_length: int
    actual: str
    blank: str

    @property
    def group(self) -> tuple[str, str, str]:
        return self.form, self.pos, self.source


@dataclass(frozen=True)
class Pair:
    group: tuple[str, str, str]
    anchor: str
    positive: str
    negative: str


def stable_int(*parts: str) -> int:
    body = "\x1f".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(body).digest()[:8], "big")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def audit_document(document_id: str) -> bool:
    return stable_int(AUDIT_SALT, document_id) % 100 >= 80


def padded_window(sentence: str, begin: int, end: int) -> tuple[str, str]:
    left = sentence[max(0, begin - LEFT_CHARS) : begin].rjust(LEFT_CHARS)
    target = sentence[begin:end]
    right = sentence[end : end + RIGHT_CHARS].ljust(RIGHT_CHARS)
    actual = left + target + right
    blank = left + (" " * len(target)) + right
    return actual, blank


def collect_occurrences(
    archive_path: Path, char_to_id: dict[str, int]
) -> tuple[list[Occurrence], dict[str, Any]]:
    rows: list[Occurrence] = []
    audit_documents = set()
    counts: dict[str, int] = defaultdict(int)
    with zipfile.ZipFile(archive_path) as archive:
        entries = sorted(
            entry for entry in archive.namelist() if entry.lower().endswith(".json")
        )
        for entry_name in entries:
            source = Path(entry_name).name[:1]
            payload = json.loads(archive.read(entry_name).decode("utf-8-sig"))
            for document in payload.get("document", []):
                document_id = str(document.get("id", ""))
                if not audit_document(document_id):
                    continue
                audit_documents.add(document_id)
                for sentence_index, sentence in enumerate(document.get("sentence", [])):
                    text = str(sentence.get("form", ""))
                    for wsd_index, item in enumerate(sentence.get("WSD", [])):
                        counts["raw_audit_wsd"] += 1
                        form = str(item.get("form", ""))
                        pos = str(item.get("pos", ""))
                        sense = str(item.get("sense_id", ""))
                        begin = int(item.get("begin", -1))
                        end = int(item.get("end", -1))
                        if sense == "888":
                            counts["excluded_888"] += 1
                            continue
                        if not (2 <= len(form) <= 8):
                            counts["excluded_length"] += 1
                            continue
                        if not (0 <= begin < end <= len(text)) or text[begin:end] != form:
                            counts["excluded_bad_span"] += 1
                            continue
                        actual, blank = padded_window(text, begin, end)
                        if any(character not in char_to_id for character in actual + blank):
                            counts["excluded_oov"] += 1
                            continue
                        uid = f"{document_id}:{sentence_index}:{wsd_index}:{begin}:{end}"
                        rows.append(
                            Occurrence(
                                uid=uid,
                                document_id=document_id,
                                source=source,
                                form=form,
                                pos=pos,
                                sense=sense,
                                sentence_length=len(text),
                                actual=actual,
                                blank=blank,
                            )
                        )
    return rows, {
        **dict(counts),
        "audit_documents": len(audit_documents),
        "eligible_occurrences_before_pairing": len(rows),
    }


def choose_nearest(
    anchor: Occurrence, candidates: list[Occurrence], salt: str
) -> Occurrence | None:
    valid = [row for row in candidates if row.document_id != anchor.document_id]
    if not valid:
        return None
    valid.sort(
        key=lambda row: (
            abs(row.sentence_length - anchor.sentence_length),
            stable_int(salt, anchor.uid, row.uid),
        )
    )
    return valid[0]


def build_pairs(occurrences: list[Occurrence], max_pairs: int) -> tuple[list[Pair], dict[str, Any]]:
    grouped: dict[tuple[str, str, str], dict[str, list[Occurrence]]] = defaultdict(
        lambda: defaultdict(list)
    )
    by_uid = {row.uid: row for row in occurrences}
    for row in occurrences:
        grouped[row.group][row.sense].append(row)
    pairs: list[Pair] = []
    eligible_groups = 0
    for group, by_sense in sorted(grouped.items()):
        live = {
            sense: sorted(rows, key=lambda row: stable_int("row", row.uid))
            for sense, rows in by_sense.items()
            if len({row.document_id for row in rows}) >= 2
        }
        if len(live) < 2:
            continue
        eligible_groups += 1
        group_pairs: list[Pair] = []
        for sense, anchors in sorted(live.items()):
            negatives = [row for other, values in live.items() if other != sense for row in values]
            for anchor in anchors:
                positive = choose_nearest(anchor, live[sense], "positive")
                negative = choose_nearest(anchor, negatives, "negative")
                if positive is None or negative is None:
                    continue
                if positive.document_id == negative.document_id:
                    alternatives = [
                        row
                        for row in negatives
                        if row.document_id not in {anchor.document_id, positive.document_id}
                    ]
                    replacement = choose_nearest(anchor, alternatives, "negative2")
                    if replacement is not None:
                        negative = replacement
                if len({anchor.document_id, positive.document_id, negative.document_id}) != 3:
                    continue
                group_pairs.append(Pair(group, anchor.uid, positive.uid, negative.uid))
        group_pairs.sort(
            key=lambda pair: stable_int("group-pair", pair.anchor, pair.positive, pair.negative)
        )
        pairs.extend(group_pairs[:MAX_PAIRS_PER_GROUP])
    pairs.sort(key=lambda pair: stable_int("global-pair", pair.anchor, pair.positive, pair.negative))
    pairs = pairs[:max_pairs]
    same_surface = all(
        by_uid[pair.anchor].form == by_uid[pair.positive].form == by_uid[pair.negative].form
        and by_uid[pair.anchor].pos == by_uid[pair.positive].pos == by_uid[pair.negative].pos
        for pair in pairs
    )
    doc_disjoint = all(
        len(
            {
                by_uid[pair.anchor].document_id,
                by_uid[pair.positive].document_id,
                by_uid[pair.negative].document_id,
            }
        )
        == 3
        for pair in pairs
    )
    return pairs, {
        "eligible_groups_before_cap": eligible_groups,
        "scored_pairs": len(pairs),
        "scored_groups": len({pair.group for pair in pairs}),
        "same_surface_and_pos_fraction": 1.0 if same_surface else 0.0,
        "three_document_disjoint_fraction": 1.0 if doc_disjoint else 0.0,
    }


def int6_bitplanes(values: np.ndarray) -> np.ndarray:
    values_i16 = values.astype(np.int16, copy=False)
    encoded = np.bitwise_and(values_i16, 63).astype(np.uint8)
    shifts = np.arange(6, dtype=np.uint8)
    return ((encoded[..., None] >> shifts) & 1).reshape(len(values), -1).astype(np.bool_)


@torch.inference_mode()
def encode_representations(
    model: torch.nn.Module,
    occurrences: list[Occurrence],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    endpoint_q3 = np.zeros((len(occurrences), shadow110k.STATE_DIM), dtype=np.int8)
    transition_q3 = np.zeros_like(endpoint_q3)
    shadow_counter = np.zeros(
        (len(occurrences), len(HORIZONS), shadow110k.STATE_DIM), dtype=np.int16
    )
    groups: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(occurrences):
        groups[len(row.form)].append(index)
    batches = 0
    fixed_grid_mismatches = 0
    started = time.perf_counter()
    for form_length, indices in sorted(groups.items()):
        end_index = LEFT_CHARS + form_length - 1
        positions = [end_index + horizon for horizon in HORIZONS]
        for offset in range(0, len(indices), BATCH_SIZE):
            selected = indices[offset : offset + BATCH_SIZE]
            actual_ids = [
                [char_to_id[character] for character in occurrences[index].actual]
                for index in selected
            ]
            blank_ids = [
                [char_to_id[character] for character in occurrences[index].blank]
                for index in selected
            ]
            ids = torch.as_tensor(actual_ids + blank_ids, dtype=torch.long, device=device)
            with gen.autocast_context(device):
                _, states = model(ids, return_states=True)
            size = len(selected)
            actual = states[:size].float()
            blank = states[size:].float()
            actual_scaled = actual * 8.0
            blank_scaled = blank * 8.0
            fixed_grid_mismatches += int((actual_scaled != torch.round(actual_scaled)).sum().cpu())
            fixed_grid_mismatches += int((blank_scaled != torch.round(blank_scaled)).sum().cpu())
            actual_q = torch.round(actual_scaled).clamp(-32, 31).to(torch.int16)
            blank_q = torch.round(blank_scaled).clamp(-32, 31).to(torch.int16)
            endpoint = actual_q[:, end_index]
            before = actual_q[:, LEFT_CHARS - 1]
            transition = torch.floor_divide(endpoint - before, 2).clamp(-32, 31)
            deltas = torch.sign(actual_q[:, positions] - blank_q[:, positions])
            endpoint_q3[selected] = endpoint.cpu().numpy().astype(np.int8)
            transition_q3[selected] = transition.cpu().numpy().astype(np.int8)
            shadow_counter[selected] = deltas.cpu().numpy().astype(np.int16)
            batches += 1
            if batches % 20 == 0:
                done = sum(min(len(values), offset + BATCH_SIZE) for length, values in groups.items() if length <= form_length)
                print(f"[111A-STATE] batches={batches} current-form-len={form_length} rows~={done:,}/{len(occurrences):,}")
            del ids, states, actual, blank, actual_q, blank_q
    endpoint_sign = endpoint_q3 >= 0
    transition_sign = transition_q3 >= 0
    future_shadow = shadow110k.compile_keys(shadow_counter, future=True)
    arms = {
        "101_endpoint_sign": endpoint_sign,
        "101_endpoint_q3_bits": int6_bitplanes(endpoint_q3),
        "105b_transition_sign": transition_sign,
        "105b_transition_q3_bits": int6_bitplanes(transition_q3),
        "105b_endpoint_transition_sign_concat": np.concatenate(
            (endpoint_sign, transition_sign), axis=1
        ),
        DIAGNOSTIC_ARM: future_shadow,
    }
    return arms, {
        "rows": len(occurrences),
        "batches": batches,
        "seconds": time.perf_counter() - started,
        "fixed_grid_mismatches": fixed_grid_mismatches,
        "arm_bits": {name: int(values.shape[1]) for name, values in arms.items()},
    }


def preference_metrics(
    signatures: np.ndarray,
    pairs: list[Pair],
    uid_to_index: dict[str, int],
    mapping: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[tuple[str, str, str], list[float]]]:
    if mapping is None:
        mapping = np.arange(len(signatures), dtype=np.int64)
    outcomes = []
    gaps = []
    by_group: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for pair in pairs:
        anchor = signatures[int(mapping[uid_to_index[pair.anchor]])]
        positive = signatures[int(mapping[uid_to_index[pair.positive]])]
        negative = signatures[int(mapping[uid_to_index[pair.negative]])]
        positive_score = float(np.mean(anchor == positive))
        negative_score = float(np.mean(anchor == negative))
        outcome = 1.0 if positive_score > negative_score else (0.5 if positive_score == negative_score else 0.0)
        outcomes.append(outcome)
        gaps.append(positive_score - negative_score)
        by_group[pair.group].append(outcome)
    return {
        "paired_preference": float(np.mean(outcomes)),
        "mean_score_gap": float(np.mean(gaps)),
        "tie_fraction": float(np.mean(np.asarray(outcomes) == 0.5)),
    }, by_group


def cluster_bootstrap(
    by_group: dict[tuple[str, str, str], list[float]], seed: int
) -> dict[str, float]:
    keys = sorted(by_group)
    values = [np.asarray(by_group[key], dtype=np.float64) for key in keys]
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        selected = rng.integers(0, len(values), size=len(values))
        merged = np.concatenate([values[index] for index in selected])
        samples[repeat] = merged.mean()
    return {
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
    }


def derangement_mapping(
    occurrences: list[Occurrence], seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(occurrences):
        groups[row.group].append(index)
    mapping = np.arange(len(occurrences), dtype=np.int64)
    rng = np.random.default_rng(seed)
    movable = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        order = np.asarray(indices, dtype=np.int64)[rng.permutation(len(indices))]
        mapping[order] = np.roll(order, 1)
        movable += len(indices)
    changed = mapping != np.arange(len(mapping))
    return mapping, {
        "changed_fraction": float(changed.mean()),
        "movable_rows": movable,
        "injective": len(set(mapping.tolist())) == len(mapping),
        "surface_pos_source_preserved": all(
            occurrences[index].group == occurrences[int(mapping[index])].group
            for index in range(len(mapping))
        ),
    }


def packed_parity(signatures: np.ndarray, pairs: list[Pair], uid_to_index: dict[str, int]) -> int:
    packed = np.packbits(signatures, axis=1, bitorder="little")
    mismatch = 0
    for pair in pairs[:128]:
        left_index = uid_to_index[pair.anchor]
        for right_uid in (pair.positive, pair.negative):
            right_index = uid_to_index[right_uid]
            reference = int(np.sum(signatures[left_index] == signatures[right_index]))
            xor = np.bitwise_xor(packed[left_index], packed[right_index])
            packed_same = signatures.shape[1] - int(
                np.unpackbits(xor, bitorder="little")[: signatures.shape[1]].sum()
            )
            mismatch += int(reference != packed_same)
    return mismatch


def exact_address_audit(occurrences: list[Occurrence]) -> dict[str, Any]:
    address_to_form: dict[bytes, str] = {}
    collisions = 0
    for form in sorted({row.form for row in occurrences}):
        address = exact104a.exact_word_address(form)
        prior = address_to_form.get(address)
        if prior is not None and prior != form:
            collisions += 1
        address_to_form[address] = form
    return {
        "unique_forms": len(address_to_form),
        "collisions": collisions,
        "bits_per_syllable": exact104a.glim.TOTAL_BITS,
    }


def self_test() -> dict[str, Any]:
    source = np.asarray([[-32, -1, 0, 1, 31]], dtype=np.int8)
    bits = int6_bitplanes(source)
    if bits.shape != (1, 30):
        raise AssertionError("int6 bitplane width self-test failed")
    if int(bits.sum()) != sum((int(value) & 63).bit_count() for value in source[0]):
        raise AssertionError("int6 bitplane value self-test failed")
    if not audit_document("same-id") == audit_document("same-id"):
        raise AssertionError("audit split is not deterministic")
    return {"int6_bitplanes": True, "audit_split_deterministic": True}


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    verification = self_test()
    checkpoint = Path(args.checkpoint).resolve()
    archive = Path(args.archive).resolve()
    results_path = Path(args.results).resolve()
    card = CARD_PATH.resolve()
    for path in (checkpoint, archive, card):
        if not path.is_file():
            raise FileNotFoundError(path)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, metadata, char_to_id, _ = gen.load_checkpoint(checkpoint, device)
    print(f"[111A-MODEL] {device} BPC={metadata['validation_bpc']:.4f}")
    occurrences_all, data_audit = collect_occurrences(archive, char_to_id)
    pairs, pair_audit = build_pairs(occurrences_all, args.max_pairs)
    used_uids = sorted(
        {uid for pair in pairs for uid in (pair.anchor, pair.positive, pair.negative)}
    )
    all_by_uid = {row.uid: row for row in occurrences_all}
    occurrences = [all_by_uid[uid] for uid in used_uids]
    del occurrences_all, all_by_uid
    gc.collect()
    if not pairs:
        raise RuntimeError("no registered J25 WSD pairs")
    print(
        f"[111A-DATA] pairs={len(pairs):,} groups={pair_audit['scored_groups']:,} "
        f"occurrences={len(occurrences):,}"
    )
    uid_to_index = {row.uid: index for index, row in enumerate(occurrences)}
    arms, state_audit = encode_representations(model, occurrences, char_to_id, device)
    del model
    gc.collect()

    arm_results: dict[str, Any] = {}
    packed_mismatches = 0
    for arm_index, (name, signatures) in enumerate(arms.items()):
        metric, by_group = preference_metrics(signatures, pairs, uid_to_index)
        metric["cluster_bootstrap"] = cluster_bootstrap(by_group, SEED + 1_000 + arm_index)
        mismatch = packed_parity(signatures, pairs, uid_to_index)
        metric["packed_xnor_mismatches"] = mismatch
        packed_mismatches += mismatch
        arm_results[name] = metric

    control_rows = []
    strongest_candidate_preferences = []
    primary_preferences = []
    control_audit = None
    for repeat in range(CONTROL_REPEATS):
        mapping, audit = derangement_mapping(occurrences, SEED + 10_000 + repeat)
        if control_audit is None:
            control_audit = audit
        row = {}
        for name in CANDIDATE_ARMS:
            metric, _ = preference_metrics(arms[name], pairs, uid_to_index, mapping)
            row[name] = metric["paired_preference"]
        control_rows.append(row)
        strongest_candidate_preferences.append(max(row.values()))
        primary_preferences.append(row[PRIMARY_ARM])
    strongest_control_p95 = float(np.quantile(strongest_candidate_preferences, 0.95))
    primary_control_p95 = float(np.quantile(primary_preferences, 0.95))
    primary = arm_results[PRIMARY_ARM]
    strongest_baseline = max(arm_results[name]["paired_preference"] for name in BASELINE_ARMS)
    address_audit = exact_address_audit(occurrences)
    gates = {
        "enough_pairs": len(pairs) >= MIN_PAIRS,
        "enough_groups": pair_audit["scored_groups"] >= MIN_GROUPS,
        "same_surface_pos": pair_audit["same_surface_and_pos_fraction"] == 1.0,
        "three_document_disjoint": pair_audit["three_document_disjoint_fraction"] == 1.0,
        "primary_bootstrap_low_above_chance": primary["cluster_bootstrap"]["ci95_low"] > 0.5,
        "primary_beats_strongest_control_p95": primary["paired_preference"] > strongest_control_p95,
        "primary_beats_strongest_endpoint_by_0p01": primary["paired_preference"] - strongest_baseline >= 0.01,
        "primary_positive_score_gap": primary["mean_score_gap"] > 0.0,
        "fixed_grid_exact": state_audit["fixed_grid_mismatches"] == 0,
        "packed_xnor_exact": packed_mismatches == 0,
        "exact_address_collision_free": address_audit["collisions"] == 0,
        "v_squared_storage_zero": True,
    }
    core_signal = (
        gates["primary_bootstrap_low_above_chance"]
        and gates["primary_beats_strongest_control_p95"]
        and gates["primary_positive_score_gap"]
    )
    if all(gates.values()):
        verdict = "105B_NATURAL_WSD_RESURRECTION_PASS"
    elif core_signal and not gates["primary_beats_strongest_endpoint_by_0p01"]:
        verdict = "MEANING_SIGNAL_PRESENT_NO_ADDED_VALUE"
    else:
        verdict = "J25_WSD_REPECHAGE_FAIL"
    payload = {
        "code_version": CODE_VERSION,
        "experiment_card": {"path": str(card), "sha256": sha256_file(card)},
        "inputs": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "archive": str(archive),
            "archive_sha256": sha256_file(archive),
            "device": str(device),
        },
        "registration": {
            "audit_salt": AUDIT_SALT,
            "max_pairs": args.max_pairs,
            "max_pairs_per_group": MAX_PAIRS_PER_GROUP,
            "control_repeats": CONTROL_REPEATS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "primary_arm": PRIMARY_ARM,
            "diagnostic_not_original_110k": DIAGNOSTIC_ARM,
        },
        "verification": verification,
        "data_audit": data_audit,
        "pair_audit": pair_audit,
        "state_audit": state_audit,
        "address_audit": address_audit,
        "arms": arm_results,
        "controls": {
            "surface_only_theoretical_preference": 0.5,
            "strongest_candidate_control_p95": strongest_control_p95,
            "primary_control_p95": primary_control_p95,
            "first_control_audit": control_audit,
            "rows": control_rows,
        },
        "comparison": {
            "strongest_endpoint_preference": strongest_baseline,
            "primary_minus_strongest_endpoint": primary["paired_preference"] - strongest_baseline,
            "primary_minus_strongest_control_p95": primary["paired_preference"] - strongest_control_p95,
        },
        "gates": gates,
        "verdict": verdict,
        "claims": {
            "representation_only": True,
            "bpc_or_generation_tested": False,
            "original_110k_resurrected": False,
            "external_model": None,
            "v_squared_table": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(payload, results_path)
    print(f"[111A-VERDICT] {verdict}")
    print(json.dumps(payload["comparison"], ensure_ascii=False, indent=2))
    print(f"[111A-SAVE] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
