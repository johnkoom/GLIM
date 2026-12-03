#!/usr/bin/env python3
"""GLIM3 107B: frozen-101 one-bit 64-bit relation-key probe."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as d105
import GLIM3_106A_MULTICONTEXT_TRANSITION_FINGERPRINT_LOCAL as a106
import GLIM3_106B_END_TO_END_BINARY_MLP_COADAPT_LOCAL as b106
import GLIM3_107A_EXPLICIT_MEANING_EVENT_DELTA_LOCAL as a107


CODE_VERSION = "GLIM3_107B_FROZEN_BINARY_RELATION_KEY_LOCAL"
DEFAULT_CARD = Path("GLIM3_107B_실험카드.md")
DEFAULT_RESULTS = Path("glim3_107b_frozen_binary_relation_key_results.json")
DEFAULT_106A_RESULTS = Path("glim3_106a_multicontext_transition_fingerprint_results.json")
SEED = 1_072_201
KEY_BITS = 64
INPUT_Q3_DIVISOR = 16.0
TRAIN_STEPS = 1_000
PAIR_BATCH = 64
TRAIN_ANCHORS = 8
HELDOUT_ANCHORS = 8
CONTROL_REPEATS = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
NEGATIVE_MARGIN = 0.0


class BinaryRelationKey(nn.Module):
    """512 Q3 delta words -> one packed-eligible 64-bit relation key."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = g101.BitSliceLinear(512, KEY_BITS, bias=False)

    def forward(self, delta_q3: torch.Tensor) -> torch.Tensor:
        source = g101.fixed_word(delta_q3.float() / INPUT_Q3_DIVISOR)
        return g101.hard_sign(self.projection(source))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def parameter_digest(module: nn.Module) -> str:
    return k104.tensor_digest(tuple(module.parameters()))


def length_bin(length: int) -> int:
    if length <= 8:
        return 0
    if length <= 16:
        return 1
    if length <= 24:
        return 2
    return 3


def pair_split(pair: a107.MeaningPair) -> str:
    digest = hashlib.sha256(
        f"{SEED}/{pair.pattern}/{pair.left}/{pair.right}".encode("utf-8")
    ).digest()
    return "heldout" if int.from_bytes(digest[:8], "little") % 5 == 0 else "train"


def stratify(indices: list[int], pairs: list[a107.MeaningPair]) -> dict[tuple[str, int, int], list[int]]:
    rows: dict[tuple[str, int, int], list[int]] = defaultdict(list)
    for index in indices:
        pair = pairs[index]
        rows[(pair.pattern, length_bin(len(pair.left)), length_bin(len(pair.right)))].append(index)
    return dict(rows)


def build_control_mappings(
    train_indices: list[int], pairs: list[a107.MeaningPair]
) -> tuple[list[dict[int, int]], list[int], dict[str, Any]]:
    strata = stratify(train_indices, pairs)
    usable: dict[tuple[str, int, int], list[int]] = {}
    dropped = 0
    for key, indices in sorted(strata.items()):
        if len(indices) < 4:
            dropped += len(indices)
            continue
        probes = [
            a107.no_fixed_right_derangement(
                indices, pairs, SEED + 10_000 * repeat + len(indices) * 97 + sum(key[1:])
            )
            for repeat in range(CONTROL_REPEATS)
        ]
        if any(probe is None for probe in probes):
            dropped += len(indices)
            continue
        usable[key] = indices
    usable_indices = sorted(index for indices in usable.values() for index in indices)
    mappings: list[dict[int, int]] = [dict() for _ in range(CONTROL_REPEATS)]
    mapping_digests = [hashlib.sha256() for _ in range(CONTROL_REPEATS)]
    for key, indices in sorted(usable.items()):
        for repeat in range(CONTROL_REPEATS):
            permutation = a107.no_fixed_right_derangement(
                indices, pairs, SEED + 10_000 * repeat + len(indices) * 97 + sum(key[1:])
            )
            if permutation is None:
                raise AssertionError("registered 107B control derangement disappeared")
            for local, source_index in enumerate(indices):
                target_index = indices[int(permutation[local])]
                mappings[repeat][source_index] = target_index
                mapping_digests[repeat].update(int(source_index).to_bytes(4, "little"))
                mapping_digests[repeat].update(int(target_index).to_bytes(4, "little"))
    fixed = [sum(source == target for source, target in mapping.items()) for mapping in mappings]
    same_right = [
        sum(pairs[source].right == pairs[target].right for source, target in mapping.items())
        for mapping in mappings
    ]
    if any(fixed) or any(same_right):
        raise AssertionError("107B control retained fixed or same-right mappings")
    return mappings, usable_indices, {
        "raw_train_pairs": len(train_indices),
        "usable_train_pairs": len(usable_indices),
        "strata": len(usable),
        "dropped_small_or_unmatchable": dropped,
        "control_repeats": CONTROL_REPEATS,
        "fixed_points_each": fixed,
        "same_right_strings_each": same_right,
        "mapping_sha256_each": [digest.hexdigest() for digest in mapping_digests],
    }


def heldout_negative_mapping(
    heldout_indices: list[int], pairs: list[a107.MeaningPair]
) -> dict[int, int]:
    by_pattern: dict[str, list[int]] = defaultdict(list)
    for index in heldout_indices:
        by_pattern[pairs[index].pattern].append(index)
    mapping: dict[int, int] = {}
    leftovers: list[int] = []
    for pattern, indices in sorted(by_pattern.items()):
        permutation = a107.no_fixed_right_derangement(
            indices, pairs, SEED + 80_000 + len(indices)
        )
        if permutation is None:
            leftovers.extend(indices)
            continue
        for local, source_index in enumerate(indices):
            mapping[source_index] = indices[int(permutation[local])]
    if leftovers:
        combined = sorted(leftovers)
        permutation = a107.no_fixed_right_derangement(
            combined, pairs, SEED + 81_000
        )
        if permutation is None:
            raise RuntimeError("heldout negative mapping unavailable")
        for local, source_index in enumerate(combined):
            mapping[source_index] = combined[int(permutation[local])]
    if set(mapping) != set(heldout_indices):
        raise AssertionError("heldout negative mapping is incomplete")
    return mapping


@torch.inference_mode()
def encode_deltas(
    model: nn.Module,
    phrases: list[str],
    anchors: list[str],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    sequences = anchors + [anchor + phrase for anchor in anchors for phrase in phrases]
    encoded, audit = a106.encode_final_q3(model, sequences, char_to_id, device)
    anchor_state = np.stack([encoded[anchor].astype(np.int16) for anchor in anchors])
    deltas: dict[str, np.ndarray] = {}
    for phrase in phrases:
        endpoints = np.stack(
            [encoded[anchor + phrase].astype(np.int16) for anchor in anchors]
        )
        deltas[phrase] = endpoints - anchor_state
    all_delta = np.stack([deltas[phrase] for phrase in phrases])
    return deltas, {
        **audit,
        "phrases": len(phrases),
        "anchors": len(anchors),
        "delta_min": int(all_delta.min()),
        "delta_max": int(all_delta.max()),
        "delta_nonzero_fraction": float(np.mean(all_delta != 0)),
    }


def build_schedule(train_indices: list[int]) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(SEED + 500)
    source = np.asarray(train_indices, dtype=np.int64)
    schedule = []
    for _ in range(TRAIN_STEPS):
        indices = rng.choice(source, size=PAIR_BATCH, replace=len(source) < PAIR_BATCH)
        left_anchor = rng.integers(0, TRAIN_ANCHORS, size=PAIR_BATCH, dtype=np.int64)
        right_anchor = rng.integers(0, TRAIN_ANCHORS, size=PAIR_BATCH, dtype=np.int64)
        collision = left_anchor == right_anchor
        right_anchor[collision] = (right_anchor[collision] + 1) % TRAIN_ANCHORS
        schedule.append(
            {
                "indices": indices,
                "left_anchor": left_anchor,
                "right_anchor": right_anchor,
            }
        )
    return schedule


def batch_arrays(
    row: dict[str, np.ndarray],
    pairs: list[a107.MeaningPair],
    deltas: dict[str, np.ndarray],
    mapping: dict[int, int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    indices = row["indices"]
    right_indices = (
        indices
        if mapping is None
        else np.asarray([mapping[int(index)] for index in indices], dtype=np.int64)
    )
    left = np.stack(
        [
            deltas[pairs[int(index)].left][int(anchor)]
            for index, anchor in zip(indices, row["left_anchor"])
        ]
    )
    right = np.stack(
        [
            deltas[pairs[int(index)].right][int(anchor)]
            for index, anchor in zip(right_indices, row["right_anchor"])
        ]
    )
    return left, right


def contrastive_loss(
    projector: BinaryRelationKey,
    left_np: np.ndarray,
    right_np: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    left = torch.as_tensor(left_np, dtype=torch.float32, device=device)
    right = torch.as_tensor(right_np, dtype=torch.float32, device=device)
    left_key = projector(left)
    right_key = projector(right)
    positive = (left_key * right_key).mean(dim=-1)
    negative = (left_key * right_key.roll(1, dims=0)).mean(dim=-1)
    positive_loss = 0.5 * (1.0 - positive).mean()
    negative_loss = F.relu(negative - NEGATIVE_MARGIN).mean()
    loss = positive_loss + negative_loss
    return loss, {
        "loss": float(loss.detach().cpu()),
        "positive_similarity": float(positive.detach().mean().cpu()),
        "negative_similarity": float(negative.detach().mean().cpu()),
        "similarity_gap": float((positive.detach() - negative.detach()).mean().cpu()),
    }


def gradient_norm(loss: torch.Tensor, module: nn.Module) -> float:
    gradients = torch.autograd.grad(
        loss,
        list(module.parameters()),
        allow_unused=True,
        retain_graph=False,
        create_graph=False,
    )
    total = sum(
        float(gradient.detach().float().pow(2).sum().cpu())
        for gradient in gradients
        if gradient is not None
    )
    return math.sqrt(total)


def initial_audit(
    initial_state: dict[str, torch.Tensor],
    row: dict[str, np.ndarray],
    pairs: list[a107.MeaningPair],
    deltas: dict[str, np.ndarray],
    mapping: dict[int, int] | None,
    device: torch.device,
) -> dict[str, float]:
    projector = BinaryRelationKey().to(device)
    projector.load_state_dict(initial_state)
    left, right = batch_arrays(row, pairs, deltas, mapping)
    loss, metrics = contrastive_loss(projector, left, right, device)
    norm = gradient_norm(loss, projector)
    return {**metrics, "gradient_norm": norm}


def train_projector(
    *,
    label: str,
    initial_state: dict[str, torch.Tensor],
    schedule: list[dict[str, np.ndarray]],
    pairs: list[a107.MeaningPair],
    deltas: dict[str, np.ndarray],
    mapping: dict[int, int] | None,
    loss_scale: float,
    device: torch.device,
) -> tuple[BinaryRelationKey, dict[str, Any]]:
    projector = BinaryRelationKey().to(device)
    projector.load_state_dict(initial_state)
    optimizer = torch.optim.AdamW(
        projector.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for step, row in enumerate(schedule, start=1):
        left, right = batch_arrays(row, pairs, deltas, mapping)
        optimizer.zero_grad(set_to_none=True)
        raw_loss, metrics = contrastive_loss(projector, left, right, device)
        loss = float(loss_scale) * raw_loss
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"{label} non-finite loss at step {step}")
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for parameter in projector.parameters():
                parameter.clamp_(-1.0, 1.0)
        if step == 1 or step == TRAIN_STEPS or step % 200 == 0:
            record = {
                "step": step,
                **metrics,
                "scaled_loss": float(loss.detach().cpu()),
                "gradient_norm": float(torch.as_tensor(gradient).detach().cpu()),
            }
            history.append(record)
            print(
                f"[107B-TRAIN/{label}] {step}/{TRAIN_STEPS} "
                f"loss={metrics['loss']:.4f} gap={metrics['similarity_gap']:+.3f} "
                f"G={record['gradient_norm']:.3f}"
            )
    projector.eval()
    weight = g101.hard_sign(projector.projection.weight.detach()).cpu()
    return projector, {
        "history": history,
        "loss_scale": float(loss_scale),
        "elapsed_seconds": time.perf_counter() - started,
        "latent_parameter_count": sum(parameter.numel() for parameter in projector.parameters()),
        "forward_weight_bits": int(weight.numel()),
        "forward_weight_sha256": hashlib.sha256(
            weight.to(torch.int8).numpy().tobytes()
        ).hexdigest(),
        "positive_weight_fraction": float((weight > 0).float().mean()),
    }


@torch.inference_mode()
def project_all(
    projector: BinaryRelationKey,
    deltas: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, np.ndarray]:
    output: dict[str, np.ndarray] = {}
    for phrase in sorted(deltas):
        source = torch.as_tensor(deltas[phrase], dtype=torch.float32, device=device)
        output[phrase] = (projector(source).cpu().numpy() > 0)
    return output


def heldout_metrics(
    keys: dict[str, np.ndarray],
    pairs: list[a107.MeaningPair],
    heldout_indices: list[int],
    negative_mapping: dict[int, int],
) -> dict[str, Any]:
    positive: list[float] = []
    negative: list[float] = []
    for index in heldout_indices:
        pair = pairs[index]
        negative_pair = pairs[negative_mapping[index]]
        left = keys[pair.left]
        right = keys[pair.right]
        wrong = keys[negative_pair.right]
        anchors = left.shape[0]
        right_order = (np.arange(anchors) + 1) % anchors
        positive.append(float(np.mean(left == right[right_order])))
        negative.append(float(np.mean(left == wrong[right_order])))
    positive_np = np.asarray(positive, dtype=np.float64)
    negative_np = np.asarray(negative, dtype=np.float64)
    return {
        "pairs": len(positive),
        "positive_similarity_mean": float(positive_np.mean()),
        "negative_similarity_mean": float(negative_np.mean()),
        "mean_similarity_gap": float((positive_np - negative_np).mean()),
        "true_preferred_rate": float(np.mean(positive_np > negative_np)),
        "tie_rate": float(np.mean(positive_np == negative_np)),
    }


def key_quality(keys: dict[str, np.ndarray]) -> dict[str, Any]:
    rows = np.concatenate([keys[phrase] for phrase in sorted(keys)], axis=0)
    packed = np.packbits(rows, axis=1, bitorder="little")
    unique = len({row.tobytes() for row in packed})
    return {
        "keys": int(rows.shape[0]),
        "bits": int(rows.shape[1]),
        "positive_bit_fraction": float(rows.mean()),
        "unique_keys": unique,
        "unique_key_rate": unique / rows.shape[0],
    }


def make_key_scorer(
    keys: dict[str, np.ndarray]
) -> Callable[[list[d105.EvaluationRow]], np.ndarray]:
    def score(rows: list[d105.EvaluationRow]) -> np.ndarray:
        output = np.empty(len(rows), dtype=np.float64)
        for index, row in enumerate(rows):
            event = keys[row.event_phrase]
            query = keys[row.query_phrase]
            output[index] = float(np.mean(event == query))
        return output

    return score


def public_relation(evaluation: dict[str, Any]) -> dict[str, Any]:
    return a106.public_evaluation(evaluation)


@torch.inference_mode()
def frozen_parity_probe(
    model: nn.Module, ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    logits, states = model(ids, return_states=True)
    return logits.float().cpu(), states.float().cpu(), logits.argmax(dim=-1).cpu()


def percentile_higher(values: list[float], percentile: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), percentile, method="higher"))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    source_106a_path = Path(args.source_106a).resolve()
    device = k104.configure_device(args.cpu)
    k104.seed_all(SEED)
    print(f"[107B-DEVICE] {device}")

    source_106a = json.loads(source_106a_path.read_text(encoding="utf-8"))
    evaluation_anchors = [row["text"] for row in source_106a["anchors"]]
    if len(evaluation_anchors) != a106.ANCHORS:
        raise AssertionError("107B requires registered 106A anchors")
    model, char_to_id, _, _, checkpoint_anchor = b106.load_anchor_model(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    frozen_digest_before = a107.module_digest(model)
    excluded_phrases = a107.relation_phrase_set()
    required_chars = a107.ANCHOR_REGION_START + a107.ANCHOR_REGION_CHARS
    with corpus_path.open("r", encoding="utf-8") as source:
        corpus_prefix = source.read(required_chars)
    raw_pairs, extraction_audit = a107.extract_meaning_pairs(
        corpus_prefix[: a107.MEANING_REGION_CHARS], excluded_phrases
    )
    pairs = [
        pair
        for pair in raw_pairs
        if all(char_to_id.get(character, 0) != 0 for character in pair.left + pair.right)
    ]
    train_raw = [index for index, pair in enumerate(pairs) if pair_split(pair) == "train"]
    heldout_indices = [
        index for index, pair in enumerate(pairs) if pair_split(pair) == "heldout"
    ]
    control_mappings, train_indices, control_audit = build_control_mappings(
        train_raw, pairs
    )
    heldout_mapping = heldout_negative_mapping(heldout_indices, pairs)
    training_anchor_pool, anchor_audit = a107.choose_training_anchors(
        corpus_prefix[a107.ANCHOR_REGION_START : required_chars],
        char_to_id,
        excluded_phrases,
    )
    del corpus_prefix
    pair_anchors = training_anchor_pool[: TRAIN_ANCHORS + HELDOUT_ANCHORS]
    train_anchor_rows = pair_anchors[:TRAIN_ANCHORS]
    heldout_anchor_rows = pair_anchors[TRAIN_ANCHORS:]
    pair_phrases = sorted(
        {phrase for pair in pairs for phrase in (pair.left, pair.right)}
    )
    relation_plan = d105.build_relation_row_plan(False)
    relation_rows = relation_plan.rows_by_split["train"] + relation_plan.rows_by_split["dev"]
    relation_phrases = sorted(
        {phrase for row in relation_rows for phrase in (row.event_phrase, row.query_phrase)}
    )
    print(
        f"[107B-DATA] pairs={len(pairs)} train={len(train_indices)} "
        f"heldout={len(heldout_indices)} phrases={len(pair_phrases)}"
    )
    pair_deltas, pair_encode_audit = encode_deltas(
        model, pair_phrases, pair_anchors, char_to_id, device
    )
    relation_deltas, relation_encode_audit = encode_deltas(
        model, relation_phrases, evaluation_anchors, char_to_id, device
    )

    anchors_by_length: dict[int, list[str]] = defaultdict(list)
    for anchor in evaluation_anchors:
        anchors_by_length[len(anchor)].append(anchor)
    parity_sequences = max(anchors_by_length.values(), key=len)
    parity_ids = a107.strings_to_ids(parity_sequences, char_to_id, device)
    parity_before = frozen_parity_probe(model, parity_ids)
    schedule = build_schedule(train_indices)
    k104.seed_all(SEED + 1)
    initial_projector = BinaryRelationKey().to(device)
    initial_state = {
        name: value.detach().clone() for name, value in initial_projector.state_dict().items()
    }
    initial_digest = parameter_digest(initial_projector)
    del initial_projector
    aligned_initial = initial_audit(
        initial_state, schedule[0], pairs, pair_deltas, None, device
    )
    control_initial = [
        initial_audit(
            initial_state, schedule[0], pairs, pair_deltas, mapping, device
        )
        for mapping in control_mappings
    ]
    control_gradient_median = float(
        np.median([row["gradient_norm"] for row in control_initial])
    )
    if aligned_initial["gradient_norm"] <= 0 or control_gradient_median <= 0:
        raise RuntimeError("107B initial gradient is zero")
    aligned_loss_scale = control_gradient_median / aligned_initial["gradient_norm"]
    if not 0.1 <= aligned_loss_scale <= 10.0:
        raise RuntimeError(f"107B aligned gradient scale is abnormal: {aligned_loss_scale}")
    effective_gradient_mismatch = abs(
        aligned_loss_scale * aligned_initial["gradient_norm"] - control_gradient_median
    ) / control_gradient_median
    print(
        f"[107B-CAL] alignedG={aligned_initial['gradient_norm']:.5f} "
        f"control_med={control_gradient_median:.5f} scale={aligned_loss_scale:.4f}"
    )

    aligned_projector, aligned_training = train_projector(
        label="aligned",
        initial_state=initial_state,
        schedule=schedule,
        pairs=pairs,
        deltas=pair_deltas,
        mapping=None,
        loss_scale=aligned_loss_scale,
        device=device,
    )
    aligned_pair_keys = project_all(
        aligned_projector,
        {phrase: pair_deltas[phrase][TRAIN_ANCHORS:] for phrase in pair_deltas},
        device,
    )
    aligned_heldout = heldout_metrics(
        aligned_pair_keys, pairs, heldout_indices, heldout_mapping
    )
    aligned_relation_keys = project_all(aligned_projector, relation_deltas, device)
    aligned_relation_internal = a106.evaluate_system(
        relation_plan, make_key_scorer(aligned_relation_keys)
    )
    aligned_relation = public_relation(aligned_relation_internal)
    aligned_quality = key_quality(aligned_relation_keys)
    print(
        f"[107B-ALIGNED] heldout_gap={aligned_heldout['mean_similarity_gap']:+.4f} "
        f"pref={aligned_heldout['true_preferred_rate']:.3f} "
        f"relation={aligned_relation['train_lofo']['style_accuracy']['paraphrase']:.3f}/"
        f"{aligned_relation['dev']['style_accuracy']['paraphrase']:.3f}"
    )

    controls: list[dict[str, Any]] = []
    for repeat, mapping in enumerate(control_mappings):
        projector, training = train_projector(
            label=f"control_{repeat:02d}",
            initial_state=initial_state,
            schedule=schedule,
            pairs=pairs,
            deltas=pair_deltas,
            mapping=mapping,
            loss_scale=1.0,
            device=device,
        )
        pair_keys = project_all(
            projector,
            {phrase: pair_deltas[phrase][TRAIN_ANCHORS:] for phrase in pair_deltas},
            device,
        )
        heldout = heldout_metrics(pair_keys, pairs, heldout_indices, heldout_mapping)
        relation_keys = project_all(projector, relation_deltas, device)
        relation_internal = a106.evaluate_system(
            relation_plan, make_key_scorer(relation_keys)
        )
        relation = public_relation(relation_internal)
        quality = key_quality(relation_keys)
        controls.append(
            {
                "repeat": repeat,
                "initial": control_initial[repeat],
                "training": training,
                "heldout_explicit_pairs": heldout,
                "relation": relation,
                "key_quality": quality,
            }
        )
        print(
            f"[107B-CONTROL/{repeat:02d}] gap={heldout['mean_similarity_gap']:+.4f} "
            f"relation_dev={relation['dev']['style_accuracy']['paraphrase']:.3f}"
        )
        del projector

    heldout_control_gaps = [
        row["heldout_explicit_pairs"]["mean_similarity_gap"] for row in controls
    ]
    relation_control_dev = [
        row["relation"]["dev"]["style_accuracy"]["paraphrase"] for row in controls
    ]
    heldout_gap_p95 = percentile_higher(heldout_control_gaps, 0.95)
    relation_dev_p95 = percentile_higher(relation_control_dev, 0.95)
    aligned_train_relation = aligned_relation["train_lofo"]["style_accuracy"]["paraphrase"]
    aligned_dev_relation = aligned_relation["dev"]["style_accuracy"]["paraphrase"]

    frozen_digest_after = a107.module_digest(model)
    parity_after = frozen_parity_probe(model, parity_ids)
    parity = {
        "logit_max_abs_error": float((parity_before[0] - parity_after[0]).abs().max()),
        "state_max_abs_error": float((parity_before[1] - parity_after[1]).abs().max()),
        "argmax_mismatches": int((parity_before[2] != parity_after[2]).sum()),
        "tokens": int(parity_ids.numel()),
    }
    leakage_count = sum(
        any(
            a107.compact(phrase) in a107.compact(pair.left)
            or a107.compact(pair.left) in a107.compact(phrase)
            or a107.compact(phrase) in a107.compact(pair.right)
            or a107.compact(pair.right) in a107.compact(phrase)
            for phrase in excluded_phrases
        )
        for pair in pairs
    )
    gates = {
        "heldout_true_preferred_ge_065": aligned_heldout["true_preferred_rate"] >= 0.65,
        "heldout_gap_beats_control_p95_by_002": aligned_heldout["mean_similarity_gap"]
        - heldout_gap_p95
        >= 0.02,
        "train_lofo_relation_ge_058": aligned_train_relation >= 0.58,
        "dev_relation_ge_058": aligned_dev_relation >= 0.58,
        "dev_relation_beats_control_p95_by_004": aligned_dev_relation
        - relation_dev_p95
        >= 0.04,
        "key_bit_balance": 0.25 <= aligned_quality["positive_bit_fraction"] <= 0.75,
        "unique_key_rate_ge_090": aligned_quality["unique_key_rate"] >= 0.90,
        "frozen_body_digest_unchanged": frozen_digest_before == frozen_digest_after,
        "frozen_logit_exact": parity["logit_max_abs_error"] == 0.0,
        "frozen_state_exact": parity["state_max_abs_error"] == 0.0,
        "frozen_argmax_exact": parity["argmax_mismatches"] == 0,
        "evaluation_phrase_leakage_zero": leakage_count == 0,
        "all_control_fixed_points_zero": all(value == 0 for value in control_audit["fixed_points_each"]),
        "all_control_same_right_zero": all(
            value == 0 for value in control_audit["same_right_strings_each"]
        ),
        "effective_gradient_mismatch_le_010": effective_gradient_mismatch <= 0.10,
        "vocabulary_pair_storage_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "FROZEN_BINARY_RELATION_KEY_PASS"
        if gates["passed"]
        else "FROZEN_BINARY_RELATION_KEY_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Frozen official-101 64-bit binary relation-key probe only; no language-body "
            "adaptation, BPC/generation change, general meaning proof, or packed recurrent core."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_anchor": checkpoint_anchor,
            "source_106a": str(source_106a_path),
            "source_106a_sha256": sha256_file(source_106a_path),
        },
        "configuration": {
            "seed": SEED,
            "key_bits": KEY_BITS,
            "input_q3_divisor": INPUT_Q3_DIVISOR,
            "steps": TRAIN_STEPS,
            "pair_batch": PAIR_BATCH,
            "train_anchors": TRAIN_ANCHORS,
            "heldout_anchors": HELDOUT_ANCHORS,
            "control_repeats": CONTROL_REPEATS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "device": str(device),
        },
        "data": {
            "extraction": extraction_audit,
            "pairs_after_oov": len(pairs),
            "train_raw": len(train_raw),
            "heldout_pairs": len(heldout_indices),
            "controls": control_audit,
            "anchor_pool": anchor_audit,
            "train_anchor_sha256": hashlib.sha256(
                json.dumps(train_anchor_rows, ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "heldout_anchor_sha256": hashlib.sha256(
                json.dumps(heldout_anchor_rows, ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "pair_encoding": pair_encode_audit,
            "relation_encoding": relation_encode_audit,
            "evaluation_phrase_leakage_count": leakage_count,
        },
        "initialization": {
            "projector_parameter_digest": initial_digest,
            "aligned": aligned_initial,
            "controls": control_initial,
            "control_gradient_median": control_gradient_median,
            "aligned_loss_scale": aligned_loss_scale,
            "effective_gradient_mismatch": effective_gradient_mismatch,
        },
        "aligned": {
            "training": aligned_training,
            "heldout_explicit_pairs": aligned_heldout,
            "relation": aligned_relation,
            "key_quality": aligned_quality,
        },
        "controls": controls,
        "control_summary": {
            "heldout_gap_mean": float(np.mean(heldout_control_gaps)),
            "heldout_gap_p95_higher": heldout_gap_p95,
            "relation_dev_mean": float(np.mean(relation_control_dev)),
            "relation_dev_p95_higher": relation_dev_p95,
            "aligned_minus_heldout_gap_p95": aligned_heldout["mean_similarity_gap"]
            - heldout_gap_p95,
            "aligned_minus_relation_dev_p95": aligned_dev_relation - relation_dev_p95,
        },
        "frozen_101_parity": parity,
        "gates": gates,
        "complexity": {
            "projector_weight_bits": 512 * KEY_BITS,
            "projector_weight_bytes": 512 * KEY_BITS // 8,
            "relation_key_bits": KEY_BITS,
            "per_phrase_xnor_popcount_equivalent_bit_products": 512 * KEY_BITS,
            "vocabulary_pair_storage": 0,
            "all_pair_attention": 0,
            "persistent_logit_addition": 0,
            "frozen_101_extra_inference_cost": 0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "internalize or conditionally read the 64-bit relation key under language-preservation gates"
            if gates["passed"]
            else "close frozen-101 explicit-pair single-binary-projection path; do not integrate it"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[107B-SUMMARY] {result['control_summary']}")
    print(f"[107B-GATES] {gates}")
    print(f"[107B-VERDICT] {verdict}")
    print(f"[107B-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(a107.DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(a107.DEFAULT_CHECKPOINT))
    parser.add_argument("--source-106a", default=str(DEFAULT_106A_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
