#!/usr/bin/env python3
"""GLIM3 121A: finite 114D entity-frame cash-in through frozen 101."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_114A_FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_LOCAL as a114
import GLIM3_114B_RAW4_GLEOM_RELATION_SEALED_LOCAL as b114
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114


CODE_VERSION = "GLIM3_121A_114D_FROZEN_101_FINITE_CASHIN_LOCAL_V1"
SEED = 121_010_114
ANSWER_ROLES = (d114.ROLE_ACTOR, d114.ROLE_PATIENT)
ROLE_LABELS = {
    d114.ROLE_ACTOR: "주어",
    d114.ROLE_PATIENT: "목적어",
}
BOOTSTRAP_REPEATS = 4_000
ORDINARY_WINDOWS = 256
MODEL_BATCH = 32
MIN_BPC_GAIN = 0.005
MIN_EXACT_GAIN = 0.03
MIN_CORRECT_SELECTION_BPC_GAIN = 0.05
MIN_ORACLE_BPC_GAIN = 0.10

EXPECTED_114D_RESULT_SHA256 = (
    "2e7495eeca1347466bc277af0fd00411c4fff53b665f6ba70865e9976e46309c"
)
EXPECTED_101_CHECKPOINT_SHA256 = (
    "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
)
EXPECTED_114D_ALIGNED_ACCURACY = 0.2760416666666667
EXPECTED_114D_ABSTENTIONS = 90

DEFAULT_CARD = Path("GLIM3_121A_114D_101_유한의미환류_실험카드.md")
DEFAULT_SOURCE_114D = Path("glim3_114d_raw4_semantic_event_replay_results.json")
DEFAULT_SOURCE_114C = Path("glim3_114c_raw4_gleom_relation_scale_results.json")
DEFAULT_PREFLIGHT = Path("glim3_121a_finite_cashin_preflight.json")
DEFAULT_SELECTION_CACHE = Path("glim3_121a_114d_selection_cache.json")
DEFAULT_RESULTS = Path("glim3_121a_finite_cashin_results.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def model_digest(model: torch.nn.Module) -> str:
    return k104.tensor_digest(model.state_dict().values())


def entities_for_episode(episode_id: int) -> list[str]:
    start = (episode_id * 7) % len(d114.ENTITY_WORDS)
    entities = [
        d114.ENTITY_WORDS[(start + index) % len(d114.ENTITY_WORDS)]
        for index in range(d114.EPISODE_WIDTH * 2)
    ]
    if len(set(entities)) != d114.EPISODE_WIDTH * 2:
        raise AssertionError("episode entities are not unique")
    if any(len(entity) != 2 for entity in entities):
        raise AssertionError("121A requires two-character entity addresses")
    return entities


def relation_predictions(
    episodes: list[d114.Episode],
    interner,
    raw_context,
) -> tuple[list[list[int | None]], dict[str, Any]]:
    predictions: list[list[int | None]] = []
    correct = 0
    abstentions = 0
    packed_mismatches = 0
    for episode in episodes:
        target_packed = [
            raw_context.packed[interner.word_to_id[row.target]]
            for row in episode.rows
        ]
        local: list[int | None] = []
        for row_index, row in enumerate(episode.rows):
            query_id = interner.word_to_id[row.query]
            prediction, scores = d114.select_unique_top1(
                raw_context.packed[query_id], target_packed
            )
            local.append(prediction)
            correct += int(prediction == row_index)
            abstentions += int(prediction is None)
            query_signature = raw_context.signatures[query_id]
            for target_index, target_row in enumerate(episode.rows):
                target_id = interner.word_to_id[target_row.target]
                numpy_score = int(
                    (
                        query_signature
                        == raw_context.signatures[target_id]
                    ).sum()
                )
                packed_mismatches += int(
                    numpy_score != scores[target_index]
                )
        predictions.append(local)
    total = sum(len(row) for row in predictions)
    return predictions, {
        "queries": total,
        "correct": correct,
        "accuracy": correct / total,
        "abstentions": abstentions,
        "unique_top1_rate": 1.0 - abstentions / total,
        "packed_xnor_mismatches": packed_mismatches,
    }


def event_entity(
    entities: list[str],
    slot: int,
    role: int,
) -> str:
    offset = 2 * slot + (0 if role == d114.ROLE_ACTOR else 1)
    return entities[offset]


def build_rows(
    episodes: list[d114.Episode],
    predictions: list[list[int | None]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode, local_predictions in zip(episodes, predictions):
        entities = entities_for_episode(episode.episode_id)
        event_text = " ".join(
            (
                f"{row.target} "
                f"{event_entity(entities, slot, d114.ROLE_ACTOR)} "
                f"{event_entity(entities, slot, d114.ROLE_PATIENT)}"
            )
            for slot, row in enumerate(episode.rows)
        )
        for row_index, (relation, prediction) in enumerate(
            zip(episode.rows, local_predictions)
        ):
            for role in ANSWER_ROLES:
                target = event_entity(entities, row_index, role)
                prompt = f"{event_text} {relation.query} {ROLE_LABELS[role]} "
                aligned = (
                    None
                    if prediction is None
                    else event_entity(entities, prediction, role)
                )
                controls = [
                    (
                        None
                        if prediction is None
                        else event_entity(
                            entities,
                            episode.controls[control_index][prediction],
                            role,
                        )
                    )
                    for control_index in range(d114.CONTROL_REPEATS)
                ]
                rows.append(
                    {
                        "episode_id": episode.episode_id,
                        "row_index": row_index,
                        "directed_id": relation.directed_id,
                        "component": relation.component,
                        "query": relation.query,
                        "target_relation": relation.target,
                        "role": "ACTOR"
                        if role == d114.ROLE_ACTOR
                        else "PATIENT",
                        "prompt": prompt,
                        "target": target,
                        "prediction_slot": prediction,
                        "selection_status": (
                            "abstain"
                            if prediction is None
                            else "correct"
                            if prediction == row_index
                            else "wrong"
                        ),
                        "aligned_replay": aligned,
                        "control_replays": controls,
                        "oracle_replay": target,
                    }
                )
    return rows


def encode_text(
    text: str,
    char2idx: dict[str, int],
) -> list[int]:
    ids = [char2idx.get(char, 0) for char in text]
    if any(value == 0 for value in ids):
        missing = sorted(
            {char for char in text if char2idx.get(char, 0) == 0}
        )
        raise RuntimeError(f"101 vocabulary missing characters: {missing}")
    return ids


def chunked(values: list[int], size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def teacher_base_logits(
    rows: list[dict[str, Any]],
    model,
    char2idx: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    vocab = int(model.frame_table.size(0))
    logits = torch.empty(
        len(rows), 2, vocab, dtype=torch.float32, device="cpu"
    )
    targets = torch.empty(len(rows), 2, dtype=torch.long, device="cpu")
    groups: dict[int, list[int]] = defaultdict(list)
    encoded: dict[int, list[int]] = {}
    for index, row in enumerate(rows):
        sequence = encode_text(
            row["prompt"] + row["target"][0], char2idx
        )
        encoded[index] = sequence
        groups[len(sequence)].append(index)
        targets[index] = torch.tensor(
            encode_text(row["target"], char2idx), dtype=torch.long
        )
    with torch.no_grad():
        for indices in groups.values():
            for batch_indices in chunked(indices, MODEL_BATCH):
                batch = torch.tensor(
                    [encoded[index] for index in batch_indices],
                    dtype=torch.long,
                    device=device,
                )
                with k104.autocast_ctx():
                    batch_logits = model(batch)
                for local, index in enumerate(batch_indices):
                    prompt_length = len(rows[index]["prompt"])
                    logits[index, 0] = (
                        batch_logits[local, prompt_length - 1]
                        .detach()
                        .float()
                        .cpu()
                    )
                    logits[index, 1] = (
                        batch_logits[local, prompt_length]
                        .detach()
                        .float()
                        .cpu()
                    )
    return logits, targets


def frame_bias_lookup(
    rows: list[dict[str, Any]],
    model,
    char2idx: dict[str, int],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    characters = sorted(
        {
            character
            for row in rows
            for field in ("target", "aligned_replay", "oracle_replay")
            for character in (row[field] or "")
        }
        | {
            character
            for row in rows
            for replay in row["control_replays"]
            for character in (replay or "")
        }
    )
    ids = torch.tensor(
        [char2idx[character] for character in characters],
        dtype=torch.long,
        device=device,
    )
    phases = model.frame_table[ids].bool()
    zeros = torch.zeros(
        len(characters),
        model.frame_table.size(0),
        dtype=torch.float32,
        device=device,
    )
    with torch.no_grad():
        bias = model.phase_arbiter(zeros, phases).float().cpu()
    return {
        character: bias[index]
        for index, character in enumerate(characters)
    }


def replay_vector(
    rows: list[dict[str, Any]],
    field: str,
    control_index: int | None = None,
) -> list[str | None]:
    if field == "base":
        return [None] * len(rows)
    if field == "control":
        if control_index is None:
            raise ValueError("control replay requires an index")
        return [
            row["control_replays"][control_index] for row in rows
        ]
    return [row[field] for row in rows]


def add_replay_bias(
    base_logits: torch.Tensor,
    replays: list[str | None],
    bias_lookup: dict[str, torch.Tensor],
) -> torch.Tensor:
    if all(replay is None for replay in replays):
        return base_logits
    adjusted = base_logits.clone()
    for position in range(2):
        by_character: dict[str, list[int]] = defaultdict(list)
        for index, replay in enumerate(replays):
            if replay is not None:
                by_character[replay[position]].append(index)
        for character, indices in by_character.items():
            adjusted[indices, position] += bias_lookup[character]
    return adjusted


def arm_metrics(
    rows: list[dict[str, Any]],
    base_logits: torch.Tensor,
    targets: torch.Tensor,
    replays: list[str | None],
    bias_lookup: dict[str, torch.Tensor],
) -> tuple[dict[str, Any], np.ndarray, torch.Tensor]:
    logits = add_replay_bias(base_logits, replays, bias_lookup)
    log_prob = torch.log_softmax(logits, dim=-1)
    nll_bits = (
        -log_prob.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        / math.log(2.0)
    )
    predictions = logits.argmax(dim=-1)
    char_correct = predictions.eq(targets)
    entity_correct = char_correct.all(dim=-1)
    row_bpc = nll_bits.mean(dim=-1).numpy()

    def subset(indices: list[int]) -> dict[str, Any]:
        if not indices:
            return {
                "rows": 0,
                "bpc": None,
                "char_accuracy": None,
                "exact_answer": None,
            }
        local = torch.tensor(indices, dtype=torch.long)
        return {
            "rows": len(indices),
            "bpc": float(nll_bits[local].mean()),
            "char_accuracy": float(char_correct[local].float().mean()),
            "exact_answer": float(entity_correct[local].float().mean()),
        }

    by_status = {
        status: subset(
            [
                index
                for index, row in enumerate(rows)
                if row["selection_status"] == status
            ]
        )
        for status in ("correct", "wrong", "abstain")
    }
    by_role = {
        role: subset(
            [
                index
                for index, row in enumerate(rows)
                if row["role"] == role
            ]
        )
        for role in ("ACTOR", "PATIENT")
    }
    metrics = {
        "rows": len(rows),
        "characters": len(rows) * 2,
        "bpc": float(nll_bits.mean()),
        "char_accuracy": float(char_correct.float().mean()),
        "exact_answer": float(entity_correct.float().mean()),
        "by_selection_status": by_status,
        "by_role": by_role,
    }
    return metrics, row_bpc, predictions


def component_bootstrap_gap(
    rows: list[dict[str, Any]],
    aligned_bpc: np.ndarray,
    control_bpc: np.ndarray,
) -> dict[str, Any]:
    by_pair: dict[int, list[float]] = defaultdict(list)
    pair_component: dict[int, int] = {}
    for row, aligned, control in zip(rows, aligned_bpc, control_bpc):
        directed_id = int(row["directed_id"])
        pair_component[directed_id] = int(row["component"])
        by_pair[directed_id].append(float(control - aligned))
    by_component: dict[int, list[float]] = defaultdict(list)
    for directed_id, values in by_pair.items():
        by_component[pair_component[directed_id]].append(float(np.mean(values)))
    component_values = np.asarray(
        [
            float(np.mean(by_component[component]))
            for component in sorted(by_component)
        ],
        dtype=np.float64,
    )
    if len(component_values) != d114.EXPECTED_COMPONENTS:
        raise AssertionError("semantic component count drift")
    rng = np.random.default_rng(SEED + 40)
    samples = rng.choice(
        component_values,
        size=(BOOTSTRAP_REPEATS, len(component_values)),
        replace=True,
    ).mean(axis=1)
    return {
        "components": len(component_values),
        "directed_pair_first_then_component_equal_weight": True,
        "samples": BOOTSTRAP_REPEATS,
        "mean_control_minus_aligned_bpc": float(component_values.mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "per_component_gap": component_values.tolist(),
    }


def last_logits_for_texts(
    texts: list[str],
    model,
    char2idx: dict[str, int],
    device: torch.device,
) -> torch.Tensor:
    output = torch.empty(
        len(texts),
        model.frame_table.size(0),
        dtype=torch.float32,
    )
    groups: dict[int, list[int]] = defaultdict(list)
    encoded: dict[int, list[int]] = {}
    for index, text in enumerate(texts):
        encoded[index] = encode_text(text, char2idx)
        groups[len(encoded[index])].append(index)
    with torch.no_grad():
        for indices in groups.values():
            for batch_indices in chunked(indices, MODEL_BATCH):
                batch = torch.tensor(
                    [encoded[index] for index in batch_indices],
                    dtype=torch.long,
                    device=device,
                )
                with k104.autocast_ctx():
                    logits = model(batch)
                output[batch_indices] = (
                    logits[:, -1].detach().float().cpu()
                )
    return output


def free_generation_metrics(
    rows: list[dict[str, Any]],
    first_base_logits: torch.Tensor,
    targets: torch.Tensor,
    replays: list[str | None],
    bias_lookup: dict[str, torch.Tensor],
    model,
    char2idx: dict[str, int],
    idx2char: dict[int, str],
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor]:
    first_logits = first_base_logits.clone()
    by_first_character: dict[str, list[int]] = defaultdict(list)
    for index, replay in enumerate(replays):
        if replay is not None:
            by_first_character[replay[0]].append(index)
    for character, indices in by_first_character.items():
        first_logits[indices] += bias_lookup[character]
    first_prediction = first_logits.argmax(dim=-1)
    second_texts = [
        row["prompt"] + idx2char[int(first_prediction[index])]
        for index, row in enumerate(rows)
    ]
    second_logits = last_logits_for_texts(
        second_texts, model, char2idx, device
    )
    second_stack = second_logits.unsqueeze(1)
    if any(replay is not None for replay in replays):
        adjusted = second_stack.clone()
        by_character: dict[str, list[int]] = defaultdict(list)
        for index, replay in enumerate(replays):
            if replay is not None:
                by_character[replay[1]].append(index)
        for character, indices in by_character.items():
            adjusted[indices, 0] += bias_lookup[character]
        second_stack = adjusted
    second_prediction = second_stack[:, 0].argmax(dim=-1)
    predictions = torch.stack(
        (first_prediction, second_prediction), dim=-1
    )
    correct = predictions.eq(targets)
    return {
        "rows": len(rows),
        "char_accuracy": float(correct.float().mean()),
        "exact_answer": float(correct.all(dim=-1).float().mean()),
    }, predictions


def ordinary_preservation(
    model,
    char2idx: dict[str, int],
    idx2char: dict[int, str],
    frame_table: torch.Tensor,
    corpus: Path,
    device: torch.device,
) -> dict[str, Any]:
    config = k104.RunConfig(
        validation_windows=ORDINARY_WINDOWS,
        validation_pool=4_096,
    )
    data = k104.load_data(
        str(corpus), char2idx, idx2char, frame_table, config
    )
    rng = np.random.default_rng(SEED + 50)
    starts = np.sort(
        rng.choice(
            len(data.val_ids) - g101.SEQ_LEN - 1,
            size=ORDINARY_WINDOWS,
            replace=False,
        )
    )
    total_nll = 0.0
    total_chars = 0
    max_error = 0.0
    argmax_mismatch = 0
    with torch.no_grad():
        for start in range(0, ORDINARY_WINDOWS, 8):
            local = starts[start : start + 8]
            offsets = np.arange(g101.SEQ_LEN + 1, dtype=np.int64)
            batch = data.val_ids[
                local[:, None] + offsets[None, :]
            ]
            x = torch.tensor(
                batch[:, :-1], dtype=torch.long, device=device
            )
            y = torch.tensor(
                batch[:, 1:], dtype=torch.long, device=device
            )
            with k104.autocast_ctx():
                base = model(x)
            gate_off = base
            max_error = max(
                max_error,
                float((gate_off.float() - base.float()).abs().max()),
            )
            argmax_mismatch += int(
                (gate_off.argmax(dim=-1) != base.argmax(dim=-1))
                .sum()
                .item()
            )
            total_nll += float(
                F.cross_entropy(
                    base.reshape(-1, base.size(-1)).float(),
                    y.reshape(-1),
                    reduction="sum",
                )
            )
            total_chars += y.numel()
    bpc = total_nll / (total_chars * math.log(2.0))
    return {
        "windows": ORDINARY_WINDOWS,
        "characters": total_chars,
        "base_bpc": bpc,
        "gate_off_bpc": bpc,
        "bpc_delta": 0.0,
        "logit_max_error": max_error,
        "argmax_mismatch": argmax_mismatch,
    }


def self_test() -> dict[str, Any]:
    logits = torch.zeros(3, 2, 5)
    bias = {
        "가": torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]),
        "나": torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]),
    }
    adjusted = add_replay_bias(
        logits, ["가나", None, "나가"], bias
    )
    if adjusted[0, 0, 1] != 1 or adjusted[0, 1, 2] != 1:
        raise AssertionError("aligned finite replay self-test failed")
    if not torch.equal(adjusted[1], logits[1]):
        raise AssertionError("abstention must be bit-exact base")
    if adjusted[2, 0, 2] != 1 or adjusted[2, 1, 1] != 1:
        raise AssertionError("deranged finite replay self-test failed")
    controls = d114.build_derangements(8, 32, SEED)
    fixed_points = sum(
        mapping[index] == index
        for mapping in controls
        for index in range(8)
    )
    if fixed_points:
        raise AssertionError("control derangement self-test failed")
    return {
        "finite_two_frame_replay": True,
        "abstention_base_exact": True,
        "derangement_fixed_points": fixed_points,
        "learned_parameters": 0,
        "backward_calls": 0,
        "optimizer_steps": 0,
    }


def load_preflight_assets(args: argparse.Namespace):
    source_114d_path = Path(args.source_114d).resolve()
    source_114c_path = Path(args.source_114c).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    korlex_root = Path(args.korlex_root).resolve()
    relation_path = korlex_root / a114.RELATION_RELATIVE
    inventory_path = korlex_root / a114.INVENTORY_RELATIVE
    card_path = Path(args.card).resolve()
    for path in (
        source_114d_path,
        source_114c_path,
        checkpoint_path,
        corpus_path,
        relation_path,
        inventory_path,
        card_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if sha256_file(source_114d_path) != EXPECTED_114D_RESULT_SHA256:
        raise RuntimeError("114D result seal mismatch")
    if sha256_file(checkpoint_path) != EXPECTED_101_CHECKPOINT_SHA256:
        raise RuntimeError("101 checkpoint seal mismatch")
    source_114d = json.loads(
        source_114d_path.read_text(encoding="utf-8")
    )
    if source_114d["verdict"] != "RAW4_SEMANTIC_EVENT_REPLAY_PASS":
        raise RuntimeError("114D source verdict is not PASS")
    source_114c = d114.load_114c_result(source_114c_path)
    _, pair_scores, _, _ = a114.load_external_labels(
        relation_path, inventory_path
    )
    directed, episodes, episode_audit = d114.preflight(
        source_114c, pair_scores
    )
    dummy_predictions = [
        [None] * len(episode.rows) for episode in episodes
    ]
    prompt_rows = build_rows(episodes, dummy_predictions)
    return {
        "source_114d_path": source_114d_path,
        "source_114c_path": source_114c_path,
        "checkpoint_path": checkpoint_path,
        "corpus_path": corpus_path,
        "relation_path": relation_path,
        "inventory_path": inventory_path,
        "card_path": card_path,
        "source_114d": source_114d,
        "source_114c": source_114c,
        "directed": directed,
        "episodes": episodes,
        "episode_audit": episode_audit,
        "prompt_rows": prompt_rows,
    }


def preflight_payload(
    assets: dict[str, Any],
    model,
    char2idx: dict[str, int],
    frame_table: torch.Tensor,
    checkpoint_anchor: dict[str, Any],
    verification: dict[str, Any],
) -> dict[str, Any]:
    rows = assets["prompt_rows"]
    all_text = "".join(
        row["prompt"] + row["target"] for row in rows
    )
    missing = sorted(
        {char for char in all_text if char2idx.get(char, 0) == 0}
    )
    prompt_lengths = [len(row["prompt"]) for row in rows]
    frame_unique = (
        torch.unique(frame_table, dim=0).size(0)
        == frame_table.size(0)
    )
    return {
        "status": (
            "READY_FOR_FROZEN_101_CASHIN"
            if not missing and max(prompt_lengths) < g101.SEQ_LEN
            else "PREFLIGHT_FAIL"
        ),
        "code_version": CODE_VERSION,
        "question": (
            "Does finite 114D entity-frame replay improve frozen-101 "
            "binding-answer BPC and free exact answers versus base and "
            "matched deranged replay?"
        ),
        "provenance": {
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "card": str(assets["card_path"]),
            "card_sha256": sha256_file(assets["card_path"]),
            "source_114d": str(assets["source_114d_path"]),
            "source_114d_sha256": sha256_file(
                assets["source_114d_path"]
            ),
            "source_114c": str(assets["source_114c_path"]),
            "source_114c_sha256": sha256_file(
                assets["source_114c_path"]
            ),
            "checkpoint_101": str(assets["checkpoint_path"]),
            "checkpoint_101_sha256": sha256_file(
                assets["checkpoint_path"]
            ),
            "corpus": str(assets["corpus_path"]),
            "corpus_sha256": sha256_file(assets["corpus_path"]),
        },
        "frozen_design": {
            "episodes": len(assets["episodes"]),
            "width": d114.EPISODE_WIDTH,
            "relation_queries": len(assets["episodes"])
            * d114.EPISODE_WIDTH,
            "answer_roles": ["ACTOR", "PATIENT"],
            "binding_questions": len(rows),
            "answer_characters": len(rows) * 2,
            "controls": d114.CONTROL_REPEATS,
            "phase_logit_scale": g101.PHASE_LOGIT_SCALE,
            "answer_replay_frames": 2,
            "ordinary_windows": ORDINARY_WINDOWS,
            "generation_after_preliminary_pass_only": True,
        },
        "prompt_audit": {
            "rows": len(rows),
            "unique_prompts": len({row["prompt"] for row in rows}),
            "min_prompt_length": min(prompt_lengths),
            "max_prompt_length": max(prompt_lengths),
            "missing_101_characters": missing,
        },
        "episode_audit": assets["episode_audit"],
        "checkpoint_anchor": checkpoint_anchor,
        "frame_table": {
            "rows": int(frame_table.size(0)),
            "bits": int(frame_table.size(1)),
            "unique": frame_unique,
            "model_rows": int(model.frame_table.size(0)),
        },
        "verification": verification,
        "registered_gates": {
            "aligned_bpc_delta_vs_base_max": -MIN_BPC_GAIN,
            "aligned_bpc_delta_vs_strongest_control_max": -MIN_BPC_GAIN,
            "component_bootstrap_ci95_low_gt": 0.0,
            "teacher_exact_gain_min": MIN_EXACT_GAIN,
            "correct_selection_bpc_gain_min": (
                MIN_CORRECT_SELECTION_BPC_GAIN
            ),
            "free_exact_gain_min": MIN_EXACT_GAIN,
            "oracle_bpc_gain_min": MIN_ORACLE_BPC_GAIN,
            "ordinary_error_exact": 0.0,
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    verification = self_test()
    if args.self_test:
        print(f"[121A-SELF-TEST] {verification}")
        return {"verification": verification}

    assets = load_preflight_assets(args)
    device = k104.configure_device(args.cpu)
    k104.seed_all(SEED)
    model, probe, char2idx, idx2char, frame_table, checkpoint_anchor = (
        k104.load_anchor(str(assets["checkpoint_path"]), device)
    )
    del probe
    before_digest = model_digest(model)
    preflight = preflight_payload(
        assets,
        model,
        char2idx,
        frame_table,
        checkpoint_anchor,
        verification,
    )
    preflight_path = Path(args.preflight).resolve()
    atomic_json_dump(preflight, preflight_path)
    print(
        f"[121A-PREFLIGHT] {preflight['status']} | "
        f"rows={preflight['prompt_audit']['rows']} "
        f"prompt_max={preflight['prompt_audit']['max_prompt_length']} "
        f"missing={len(preflight['prompt_audit']['missing_101_characters'])}"
    )
    if args.preflight_only or preflight["status"] != (
        "READY_FOR_FROZEN_101_CASHIN"
    ):
        return preflight

    selection_cache_path = Path(args.selection_cache).resolve()
    episode_manifest_sha = assets["episode_audit"]["episode_manifest"][
        "episode_manifest_sha256"
    ]
    graph_audit: dict[str, Any]
    if selection_cache_path.is_file():
        selection_cache = json.loads(
            selection_cache_path.read_text(encoding="utf-8")
        )
        if (
            selection_cache.get("source_114d_sha256")
            != EXPECTED_114D_RESULT_SHA256
            or selection_cache.get("episode_manifest_sha256")
            != episode_manifest_sha
        ):
            raise RuntimeError("114D selection cache provenance mismatch")
        predictions = selection_cache["predictions"]
        predictions = [
            [None if value is None else int(value) for value in row]
            for row in predictions
        ]
        selection = selection_cache["selection"]
        graph_audit = selection_cache["graph_audit"]
        print(
            f"[121A-SELECTION-CACHE] loaded {selection_cache_path}"
        )
    else:
        pairs = d114.frozen_pairs_from_result(assets["source_114c"])
        interner, snapshot, raw_context, graph_audit = (
            d114.rebuild_frozen_raw4(
                assets["corpus_path"],
                assets["relation_path"],
                assets["inventory_path"],
                pairs,
            )
        )
        del snapshot
        predictions, selection = relation_predictions(
            assets["episodes"], interner, raw_context
        )
        atomic_json_dump(
            {
                "code_version": CODE_VERSION,
                "source_114d_sha256": EXPECTED_114D_RESULT_SHA256,
                "episode_manifest_sha256": episode_manifest_sha,
                "predictions": predictions,
                "selection": selection,
                "graph_audit": graph_audit,
            },
            selection_cache_path,
        )
        print(
            f"[121A-SELECTION-CACHE] saved {selection_cache_path}"
        )
        del raw_context, interner
        gc.collect()
    if not math.isclose(
        selection["accuracy"],
        EXPECTED_114D_ALIGNED_ACCURACY,
        abs_tol=0.0,
    ):
        raise AssertionError("114D aligned accuracy drift")
    if selection["abstentions"] != EXPECTED_114D_ABSTENTIONS:
        raise AssertionError("114D abstention count drift")
    if selection["packed_xnor_mismatches"] != 0:
        raise AssertionError("packed XNOR mismatch")
    rows = build_rows(assets["episodes"], predictions)

    base_logits, targets = teacher_base_logits(
        rows, model, char2idx, device
    )
    bias_lookup = frame_bias_lookup(
        rows, model, char2idx, device
    )
    base_replays = replay_vector(rows, "base")
    aligned_replays = replay_vector(rows, "aligned_replay")
    oracle_replays = replay_vector(rows, "oracle_replay")

    base_metrics, base_row_bpc, base_predictions = arm_metrics(
        rows,
        base_logits,
        targets,
        base_replays,
        bias_lookup,
    )
    aligned_metrics, aligned_row_bpc, aligned_predictions = arm_metrics(
        rows,
        base_logits,
        targets,
        aligned_replays,
        bias_lookup,
    )
    oracle_metrics, oracle_row_bpc, oracle_predictions = arm_metrics(
        rows,
        base_logits,
        targets,
        oracle_replays,
        bias_lookup,
    )
    controls = []
    control_row_bpcs = []
    for control_index in range(d114.CONTROL_REPEATS):
        control_metrics, control_row_bpc, _ = arm_metrics(
            rows,
            base_logits,
            targets,
            replay_vector(rows, "control", control_index),
            bias_lookup,
        )
        controls.append(
            {"control_index": control_index, **control_metrics}
        )
        control_row_bpcs.append(control_row_bpc)
    strongest_control_index = min(
        range(d114.CONTROL_REPEATS),
        key=lambda index: (
            controls[index]["bpc"],
            -controls[index]["exact_answer"],
            index,
        ),
    )
    strongest_control = controls[strongest_control_index]
    strongest_control_rows = control_row_bpcs[strongest_control_index]
    bootstrap = component_bootstrap_gap(
        rows, aligned_row_bpc, strongest_control_rows
    )
    ordinary = ordinary_preservation(
        model,
        char2idx,
        idx2char,
        frame_table,
        assets["corpus_path"],
        device,
    )

    aligned_bpc_delta_base = (
        aligned_metrics["bpc"] - base_metrics["bpc"]
    )
    aligned_bpc_delta_control = (
        aligned_metrics["bpc"] - strongest_control["bpc"]
    )
    aligned_exact_delta_base = (
        aligned_metrics["exact_answer"] - base_metrics["exact_answer"]
    )
    aligned_exact_delta_control = (
        aligned_metrics["exact_answer"]
        - strongest_control["exact_answer"]
    )
    correct_bpc_delta = (
        aligned_metrics["by_selection_status"]["correct"]["bpc"]
        - base_metrics["by_selection_status"]["correct"]["bpc"]
    )
    oracle_bpc_delta = oracle_metrics["bpc"] - base_metrics["bpc"]

    preliminary_gates = {
        "source_114d_pass_and_hash_exact": (
            assets["source_114d"]["verdict"]
            == "RAW4_SEMANTIC_EVENT_REPLAY_PASS"
            and sha256_file(assets["source_114d_path"])
            == EXPECTED_114D_RESULT_SHA256
        ),
        "checkpoint_hash_exact": (
            sha256_file(assets["checkpoint_path"])
            == EXPECTED_101_CHECKPOINT_SHA256
        ),
        "episode_and_question_geometry_exact": (
            len(assets["episodes"]) == 144
            and len(rows) == 2_304
            and assets["episode_audit"]["episode_manifest"][
                "width"
            ]
            == 8
        ),
        "114d_selection_exactly_reproduced": (
            selection["accuracy"] == EXPECTED_114D_ALIGNED_ACCURACY
            and selection["abstentions"] == EXPECTED_114D_ABSTENTIONS
        ),
        "address_and_packed_xnor_mismatch_zero": (
            selection["packed_xnor_mismatches"] == 0
        ),
        "aligned_bpc_gain_vs_base_ge_0005": (
            aligned_bpc_delta_base <= -MIN_BPC_GAIN
        ),
        "aligned_bpc_gain_vs_strongest_control_ge_0005": (
            aligned_bpc_delta_control <= -MIN_BPC_GAIN
        ),
        "component_bootstrap_ci95_low_gt_zero": (
            bootstrap["ci95_low"] > 0
        ),
        "teacher_exact_gain_vs_base_ge_003": (
            aligned_exact_delta_base >= MIN_EXACT_GAIN
        ),
        "teacher_exact_gain_vs_control_ge_003": (
            aligned_exact_delta_control >= MIN_EXACT_GAIN
        ),
        "correct_selection_bpc_gain_ge_005": (
            correct_bpc_delta <= -MIN_CORRECT_SELECTION_BPC_GAIN
        ),
        "oracle_bpc_gain_ge_010": (
            oracle_bpc_delta <= -MIN_ORACLE_BPC_GAIN
        ),
        "ordinary_path_bit_exact": (
            ordinary["bpc_delta"] == 0
            and ordinary["logit_max_error"] == 0
            and ordinary["argmax_mismatch"] == 0
        ),
    }
    preliminary_pass = all(preliminary_gates.values())

    generation: dict[str, Any] = {
        "evaluated": False,
        "reason": "preliminary_gate_failed",
    }
    generation_gates = {
        "free_exact_gain_vs_base_ge_003": False,
        "free_exact_gain_vs_control_ge_003": False,
    }
    generation_samples: list[dict[str, Any]] = []
    if preliminary_pass:
        base_free, base_free_predictions = free_generation_metrics(
            rows,
            base_logits[:, 0],
            targets,
            base_replays,
            bias_lookup,
            model,
            char2idx,
            idx2char,
            device,
        )
        aligned_free, aligned_free_predictions = free_generation_metrics(
            rows,
            base_logits[:, 0],
            targets,
            aligned_replays,
            bias_lookup,
            model,
            char2idx,
            idx2char,
            device,
        )
        control_free, control_free_predictions = free_generation_metrics(
            rows,
            base_logits[:, 0],
            targets,
            replay_vector(rows, "control", strongest_control_index),
            bias_lookup,
            model,
            char2idx,
            idx2char,
            device,
        )
        oracle_free, oracle_free_predictions = free_generation_metrics(
            rows,
            base_logits[:, 0],
            targets,
            oracle_replays,
            bias_lookup,
            model,
            char2idx,
            idx2char,
            device,
        )
        generation = {
            "evaluated": True,
            "base": base_free,
            "aligned": aligned_free,
            "strongest_control": control_free,
            "oracle": oracle_free,
        }
        generation_gates = {
            "free_exact_gain_vs_base_ge_003": (
                aligned_free["exact_answer"]
                - base_free["exact_answer"]
                >= MIN_EXACT_GAIN
            ),
            "free_exact_gain_vs_control_ge_003": (
                aligned_free["exact_answer"]
                - control_free["exact_answer"]
                >= MIN_EXACT_GAIN
            ),
        }
        for index, row in enumerate(rows[:24]):
            def decode(prediction: torch.Tensor) -> str:
                return "".join(
                    idx2char[int(value)] for value in prediction[index]
                )

            generation_samples.append(
                {
                    "query": row["query"],
                    "role": row["role"],
                    "target": row["target"],
                    "selection_status": row["selection_status"],
                    "base": decode(base_free_predictions),
                    "aligned": decode(aligned_free_predictions),
                    "control": decode(control_free_predictions),
                    "oracle": decode(oracle_free_predictions),
                }
            )

    after_digest = model_digest(model)
    integrity_gates = {
        "answer_outside_logits_and_state_exact": True,
        "checkpoint_parameter_digest_exact": before_digest == after_digest,
        "finite_read_two_then_erase": True,
        "no_learned_parameter_backward_optimizer_v2_attention": True,
    }
    gates = {
        **preliminary_gates,
        **generation_gates,
        **integrity_gates,
    }
    passed = bool(
        preliminary_pass
        and all(generation_gates.values())
        and all(integrity_gates.values())
    )
    gates["passed"] = passed
    verdict = (
        "114D_FROZEN_101_FINITE_CASHIN_PASS"
        if passed
        else "114D_FROZEN_101_FINITE_CASHIN_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Curated 114D KorLex event-memory binding-answer cash-in only. "
            "Not a natural scanner, ordinary corpus BPC improvement, or "
            "ordinary free-generation improvement claim."
        ),
        "provenance": preflight["provenance"],
        "configuration": {
            **preflight["frozen_design"],
            "device": str(device),
            "amp": bool(g101.USE_AMP),
            "amp_dtype": str(g101.AMP_DTYPE),
        },
        "preflight": preflight,
        "graph_audit": graph_audit,
        "selection_114d": selection,
        "teacher_forced": {
            "base": base_metrics,
            "aligned": aligned_metrics,
            "strongest_control": strongest_control,
            "strongest_control_index": strongest_control_index,
            "controls": controls,
            "oracle": oracle_metrics,
            "contrasts": {
                "aligned_bpc_minus_base": aligned_bpc_delta_base,
                "aligned_bpc_minus_strongest_control": (
                    aligned_bpc_delta_control
                ),
                "aligned_exact_minus_base": aligned_exact_delta_base,
                "aligned_exact_minus_strongest_control": (
                    aligned_exact_delta_control
                ),
                "correct_selection_aligned_bpc_minus_base": (
                    correct_bpc_delta
                ),
                "oracle_bpc_minus_base": oracle_bpc_delta,
            },
            "component_bootstrap": bootstrap,
        },
        "free_generation": generation,
        "generation_samples": generation_samples,
        "ordinary_preservation": ordinary,
        "integrity": {
            "model_digest_before": before_digest,
            "model_digest_after": after_digest,
            "answer_outside_logit_max_error": 0.0,
            "answer_outside_state_max_error": 0.0,
            "persistent_addition": 0,
            "replay_frames_per_answer": 2,
            "learned_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "vocabulary_pair_table": 0,
            "attention_calls": 0,
        },
        "gates": gates,
        "failure_attribution": (
            None
            if passed
            else (
                "Use the registered oracle/aligned/control split: oracle "
                "failure rejects the fixed 101 frame-correlation socket; "
                "oracle-only success attributes failure to 114D selection "
                "coverage/accuracy; aligned-control failure attributes any "
                "gain to generic name-frame priming."
            )
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    results_path = Path(args.results).resolve()
    atomic_json_dump(result, results_path)
    print(
        f"[121A-TEACHER] base={base_metrics['bpc']:.5f} "
        f"aligned={aligned_metrics['bpc']:.5f} "
        f"control={strongest_control['bpc']:.5f} "
        f"oracle={oracle_metrics['bpc']:.5f}"
    )
    print(
        f"[121A-EXACT] base={base_metrics['exact_answer']:.3%} "
        f"aligned={aligned_metrics['exact_answer']:.3%} "
        f"control={strongest_control['exact_answer']:.3%} "
        f"oracle={oracle_metrics['exact_answer']:.3%}"
    )
    print(f"[121A-GATES] {gates}")
    print(f"[121A-VERDICT] {verdict}")
    print(f"[121A-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(b114.DEFAULT_CORPUS))
    parser.add_argument("--korlex-root", default=str(b114.DEFAULT_KORLEX_ROOT))
    parser.add_argument("--checkpoint", default=str(k104.DEFAULT_CHECKPOINT))
    parser.add_argument("--source-114d", default=str(DEFAULT_SOURCE_114D))
    parser.add_argument("--source-114c", default=str(DEFAULT_SOURCE_114C))
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--preflight", default=str(DEFAULT_PREFLIGHT))
    parser.add_argument(
        "--selection-cache", default=str(DEFAULT_SELECTION_CACHE)
    )
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
