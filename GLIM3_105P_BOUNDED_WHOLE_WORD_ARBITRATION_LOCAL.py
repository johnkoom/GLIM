#!/usr/bin/env python3
"""GLIM3 105P: bounded whole-word arbitration over the proven 104F/I candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_104J_BODY_PREFIX_MUX_LOCAL as j104
import GLIM3_101_GENERATE_LOCAL as gen101


CODE_VERSION = "GLIM3_105P_BOUNDED_WHOLE_WORD_ARBITRATION_LOCAL"
DEFAULT_RESULTS = Path("glim3_105p_bounded_whole_word_arbitration_results.json")
DEFAULT_CARD = Path("GLIM3_105P_실험카드.md")
TRAIN_CHARS = 25_000_000
OFFICIAL_VAL_START = 45_000_000
OFFICIAL_VAL_END = 50_000_000
CONTEXT_CHARS = 96
EVAL_TRANSITIONS = 512
CANDIDATE_BUDGET = 32
CONTEXT_BATCH = 8
CONTROL_REPEATS = 32
SEED = 105_1611
BOOTSTRAP_REPEATS = 2_000
MIN_ACCURACY_GAP = 0.020
MIN_CONDITIONAL_GAP = 0.100


@dataclass(frozen=True)
class Transition:
    source_id: int
    target_id: int
    target_start: int
    target_word: str
    tail: bool


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def tensor_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    with torch.no_grad():
        for name, tensor in sorted(model.state_dict().items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def collect_transitions(
    val_text: str,
    artifacts: j104.TransferArtifacts,
) -> list[Transition]:
    transitions: list[Transition] = []
    previous: int | None = None
    for match in a104.WORD_OR_BOUNDARY.finditer(val_text):
        token = match.group(0)
        if token[0] in a104.BOUNDARY_CHARS or len(token) > a104.MAX_WORD_CHARS:
            previous = None
            continue
        word_id = artifacts.interner.word_to_id.get(token)
        if word_id is None:
            previous = None
            continue
        if (
            previous is not None
            and artifacts.branch_candidates[previous]
            and match.start() >= CONTEXT_CHARS
        ):
            transitions.append(
                Transition(
                    source_id=previous,
                    target_id=word_id,
                    target_start=match.start(),
                    target_word=token,
                    tail=bool(
                        artifacts.exact.outgoing_totals[previous]
                        <= c104.TAIL_MAX_TRANSITIONS
                    ),
                )
            )
        previous = word_id
    return transitions


def select_transitions(rows: list[Transition]) -> list[Transition]:
    rng = np.random.default_rng(SEED)
    by_tail = {
        True: [index for index, row in enumerate(rows) if row.tail],
        False: [index for index, row in enumerate(rows) if not row.tail],
    }
    selected: list[int] = []
    target_each = EVAL_TRANSITIONS // 2
    for tail in (True, False):
        pool = np.asarray(by_tail[tail], dtype=np.int64)
        count = min(target_each, len(pool))
        if count:
            selected.extend(rng.choice(pool, size=count, replace=False).tolist())
    if len(selected) < EVAL_TRANSITIONS:
        remaining = np.setdiff1d(
            np.arange(len(rows), dtype=np.int64),
            np.asarray(selected, dtype=np.int64),
            assume_unique=False,
        )
        need = min(EVAL_TRANSITIONS - len(selected), len(remaining))
        selected.extend(rng.choice(remaining, size=need, replace=False).tolist())
    rng.shuffle(selected)
    return [rows[index] for index in selected]


def expand_recurrent(recurrent, repeats: int):
    expanded = []
    for running_a, running_b, position in recurrent:
        expanded.append(
            (
                running_a.repeat_interleave(repeats, dim=0),
                running_b.repeat_interleave(repeats, dim=0),
                position,
            )
        )
    return expanded


@torch.inference_mode()
def score_candidate_batch(
    model,
    context_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
    candidate_lengths: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Return mean character log-prob for [batch, 32] whole words."""
    recurrent = None
    logits = None
    for position in range(context_ids.size(1)):
        with gen101.autocast_context(device):
            logits, recurrent, _ = model.step_token(context_ids[:, position], recurrent)
    if logits is None or recurrent is None:
        raise AssertionError("empty context")
    batch, budget, maximum = candidate_ids.shape
    logits = logits.repeat_interleave(budget, dim=0).float()
    recurrent = expand_recurrent(recurrent, budget)
    flat_ids = candidate_ids.reshape(batch * budget, maximum)
    flat_lengths = candidate_lengths.reshape(batch * budget)
    score = torch.zeros(batch * budget, device=device, dtype=torch.float32)
    for position in range(maximum):
        token = flat_ids[:, position]
        active = position < flat_lengths
        log_probability = torch.log_softmax(logits, dim=-1)
        selected = log_probability.gather(1, token.unsqueeze(1)).squeeze(1)
        score += torch.where(active, selected, torch.zeros_like(selected))
        with gen101.autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)
        logits = logits.float()
    return (score / flat_lengths.clamp_min(1)).reshape(batch, budget).cpu()


def build_candidate_tensor(
    rows: list[Transition],
    artifacts: j104.TransferArtifacts,
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    words: list[list[int]] = []
    candidate_word_ids = np.empty((len(rows), CANDIDATE_BUDGET), dtype=np.int32)
    maximum = 1
    for row_index, row in enumerate(rows):
        candidates = sorted(artifacts.branch_candidates[row.source_id])
        if len(candidates) != CANDIDATE_BUDGET:
            raise AssertionError("covered source did not retain fixed-32 budget")
        candidate_word_ids[row_index] = np.asarray(candidates, dtype=np.int32)
        for candidate in candidates:
            token_ids = [char_to_id.get(char, 0) for char in artifacts.interner.words[candidate]]
            if not token_ids or any(token_id == 0 for token_id in token_ids):
                raise RuntimeError("candidate word contains a checkpoint OOV character")
            words.append(token_ids)
            maximum = max(maximum, len(token_ids))
    ids = torch.ones((len(words), maximum), dtype=torch.long, device=device)
    lengths = torch.empty(len(words), dtype=torch.long, device=device)
    for index, token_ids in enumerate(words):
        ids[index, : len(token_ids)] = torch.as_tensor(token_ids, device=device)
        lengths[index] = len(token_ids)
    return (
        ids.reshape(len(rows), CANDIDATE_BUDGET, maximum),
        lengths.reshape(len(rows), CANDIDATE_BUDGET),
        candidate_word_ids,
    )


def permutation_controls(
    scores: np.ndarray,
    candidate_ids: np.ndarray,
    targets: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for repeat in range(CONTROL_REPEATS):
        rng = np.random.default_rng(SEED + 100 + repeat)
        selected = np.empty(len(scores), dtype=np.int32)
        changed = 0
        for row_index in range(len(scores)):
            order = rng.permutation(CANDIDATE_BUDGET)
            permuted_scores = scores[row_index, order]
            winner = int(np.argmax(permuted_scores))
            selected[row_index] = candidate_ids[row_index, winner]
            changed += int(order[winner] != winner)
        hit = selected == targets
        rows.append(
            {
                "repeat": repeat,
                "seed": SEED + 100 + repeat,
                "selected_accuracy": float(hit.mean()),
                "selected_hits": int(hit.sum()),
                "score_label_changed_fraction": changed / len(scores),
                "hit_mask": hit,
            }
        )
    return rows


def bootstrap_gap(aligned: np.ndarray, control: np.ndarray) -> dict[str, float]:
    rng = np.random.default_rng(SEED + 9_000)
    gaps = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        indices = rng.integers(0, len(aligned), size=len(aligned))
        gaps[repeat] = aligned[indices].mean() - control[indices].mean()
    return {
        "mean": float(aligned.mean() - control.mean()),
        "low_95": float(np.quantile(gaps, 0.025)),
        "high_95": float(np.quantile(gaps, 0.975)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    card_path = DEFAULT_CARD.resolve()
    code_path = Path(__file__).resolve()
    source_f, source_i, source_f_path, source_i_path = j104.load_registered_sources()
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(OFFICIAL_VAL_END)
    if len(text) < OFFICIAL_VAL_END:
        raise RuntimeError("corpus is shorter than the official holdout end")
    train_text, _ = a104.split_regions(text, TRAIN_CHARS, a104.VAL_CHARS)
    val_text = text[OFFICIAL_VAL_START:OFFICIAL_VAL_END]
    print("[105P] rebuilding locked 104I pointers and fixed-32 candidate rows")
    artifacts = j104.build_transfer_artifacts(train_text)
    all_rows = collect_transitions(val_text, artifacts)
    rows = select_transitions(all_rows)
    if len(rows) < EVAL_TRANSITIONS:
        raise RuntimeError(f"not enough covered transitions: {len(rows)}")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, checkpoint_metadata, char_to_id, _ = gen101.load_checkpoint(checkpoint_path, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    frozen_before = tensor_digest(model)

    all_scores = []
    all_candidate_ids = []
    for offset in range(0, len(rows), CONTEXT_BATCH):
        local = rows[offset : offset + CONTEXT_BATCH]
        contexts = [
            val_text[row.target_start - CONTEXT_CHARS : row.target_start]
            for row in local
        ]
        context_ids_np = np.asarray(
            [[char_to_id.get(char, 0) for char in context] for context in contexts],
            dtype=np.int64,
        )
        if np.any(context_ids_np == 0):
            raise RuntimeError("evaluation context contains checkpoint OOV")
        context_ids = torch.as_tensor(context_ids_np, device=device, dtype=torch.long)
        candidate_tensor, lengths, candidate_word_ids = build_candidate_tensor(
            local, artifacts, char_to_id, device
        )
        scores = score_candidate_batch(model, context_ids, candidate_tensor, lengths, device)
        all_scores.append(scores.numpy())
        all_candidate_ids.append(candidate_word_ids)
        if offset == 0 or offset + len(local) == len(rows) or offset % 128 == 0:
            print(f"[105P-SCORE] {offset + len(local)}/{len(rows)}")
    scores = np.concatenate(all_scores, axis=0)
    candidate_ids = np.concatenate(all_candidate_ids, axis=0)
    targets = np.asarray([row.target_id for row in rows], dtype=np.int32)
    oracle = (candidate_ids == targets[:, None]).any(axis=1)
    selected_positions = scores.argmax(axis=1)
    selected_ids = candidate_ids[np.arange(len(rows)), selected_positions]
    selected_hit = selected_ids == targets

    unigram_positions = artifacts.frequency_array[candidate_ids].argmax(axis=1)
    unigram_hit = candidate_ids[np.arange(len(rows)), unigram_positions] == targets
    exact_scores = np.zeros_like(candidate_ids, dtype=np.int64)
    for row_index, row in enumerate(rows):
        outgoing = artifacts.exact.outgoing[row.source_id]
        exact_scores[row_index] = np.asarray(
            [outgoing.get(int(candidate), 0) for candidate in candidate_ids[row_index]],
            dtype=np.int64,
        )
    exact_positions = exact_scores.argmax(axis=1)
    exact_hit = candidate_ids[np.arange(len(rows)), exact_positions] == targets

    controls_internal = permutation_controls(scores, candidate_ids, targets)
    control_rows = []
    for row in controls_internal:
        control_rows.append({key: value for key, value in row.items() if key != "hit_mask"})
    control_accuracy_p95 = float(
        np.quantile(
            np.asarray([row["selected_accuracy"] for row in controls_internal]),
            0.95,
            method="higher",
        )
    )
    conditional_denominator = max(int(oracle.sum()), 1)
    control_conditional = [
        float((row["hit_mask"] & oracle).sum() / conditional_denominator)
        for row in controls_internal
    ]
    control_conditional_p95 = float(np.quantile(control_conditional, 0.95, method="higher"))
    strongest_index = int(np.argmax([row["selected_accuracy"] for row in controls_internal]))
    strongest_hit = controls_internal[strongest_index]["hit_mask"]
    bootstrap = bootstrap_gap(selected_hit.astype(np.float64), strongest_hit.astype(np.float64))

    selected_accuracy = float(selected_hit.mean())
    conditional_accuracy = float((selected_hit & oracle).sum() / conditional_denominator)
    accuracy_gap = selected_accuracy - control_accuracy_p95
    conditional_gap = conditional_accuracy - control_conditional_p95
    frozen_after = tensor_digest(model)
    gates = {
        "source_104f_pass": source_f["verdict"] == "COVERAGE_MATCHED_CONTEXT_TRANSFER_PASS",
        "source_104i_pass": source_i["verdict"] == "ONDEMAND_POINTER_SCALING_COMPRESSION_PASS",
        "official_holdout_only": True,
        "evaluation_transitions_ge_512": len(rows) >= EVAL_TRANSITIONS,
        "every_row_fixed32": bool(np.all(np.asarray([len(artifacts.branch_candidates[row.source_id]) for row in rows]) == CANDIDATE_BUDGET)),
        "selected_accuracy_gap_ge_002": accuracy_gap >= MIN_ACCURACY_GAP,
        "conditional_selection_gap_ge_010": conditional_gap >= MIN_CONDITIONAL_GAP,
        "paired_bootstrap_gap_low_gt_0": bootstrap["low_95"] > 0.0,
        "beats_unigram_selector": selected_accuracy > float(unigram_hit.mean()),
        "beats_exact_count_selector": selected_accuracy > float(exact_hit.mean()),
        "frozen_checkpoint_digest_unchanged": frozen_before == frozen_after,
        "exact_word_address_collision_zero": len(artifacts.interner.address_to_id) == len(artifacts.interner.words),
        "no_vocabulary_pair_storage": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "BOUNDED_WHOLE_WORD_ARBITRATION_PASS"
        if gates["passed"]
        else "BOUNDED_WHOLE_WORD_ARBITRATION_FAIL"
    )
    examples = []
    for index in range(min(48, len(rows))):
        examples.append(
            {
                "source": artifacts.interner.words[rows[index].source_id],
                "target": rows[index].target_word,
                "selected": artifacts.interner.words[int(selected_ids[index])],
                "oracle_hit": bool(oracle[index]),
                "selected_hit": bool(selected_hit[index]),
                "top5": [
                    {
                        "word": artifacts.interner.words[int(candidate_ids[index, position])],
                        "mean_log_probability": float(scores[index, position]),
                    }
                    for position in np.argsort(-scores[index])[:5]
                ],
            }
        )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "A pass proves bounded whole-word selection utility on sampled official-holdout "
            "transitions only; it does not prove free-generation, BPC, broad meaning or coreference."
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
            "checkpoint_metadata": checkpoint_metadata,
            "source_104f_results": str(source_f_path),
            "source_104i_results": str(source_i_path),
        },
        "configuration": {
            "train_chars": TRAIN_CHARS,
            "official_holdout": [OFFICIAL_VAL_START, OFFICIAL_VAL_END],
            "context_characters": CONTEXT_CHARS,
            "evaluation_transitions": len(rows),
            "candidate_budget": CANDIDATE_BUDGET,
            "maximum_candidate_characters": int(max(len(word) for word in artifacts.interner.words)),
            "control_repeats": CONTROL_REPEATS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "backward_calls": 0,
            "device": str(device),
        },
        "selection": {
            "oracle_hits": int(oracle.sum()),
            "oracle_recall": float(oracle.mean()),
            "selected_hits": int(selected_hit.sum()),
            "selected_accuracy": selected_accuracy,
            "oracle_conditional_selection_accuracy": conditional_accuracy,
            "unigram_selector_accuracy": float(unigram_hit.mean()),
            "exact_count_selector_accuracy": float(exact_hit.mean()),
            "tail_rows": int(sum(row.tail for row in rows)),
        },
        "controls": {
            "description": "row-wise score-to-candidate-label permutations; exact candidate and score multisets retained",
            "rows": control_rows,
            "selected_accuracy_p95": control_accuracy_p95,
            "conditional_accuracy_p95": control_conditional_p95,
            "strongest_selected_accuracy_index": strongest_index,
            "aligned_minus_p95_selected_accuracy": accuracy_gap,
            "aligned_minus_p95_conditional_accuracy": conditional_gap,
            "paired_bootstrap_vs_strongest_control": bootstrap,
        },
        "examples_not_primary_evidence": examples,
        "integrity": {
            "frozen_digest_before": frozen_before,
            "frozen_digest_after": frozen_after,
            "exact_word_addresses": len(artifacts.interner.address_to_id),
            "word_address_collisions": len(artifacts.interner.words) - len(artifacts.interner.address_to_id),
            "pointer_payload_bytes": len(artifacts.pointer_payload),
            "vocabulary_pair_storage": 0,
            "persistent_logit_addition": 0,
            "candidate_rollout_bound": CANDIDATE_BUDGET * a104.MAX_WORD_CHARS,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "105Q free-generation escape arbitration with BPC/generation preservation"
            if gates["passed"]
            else "close whole-word arbitration; do not retune context length, score normalization, or candidate budget"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[105P-ORACLE] {int(oracle.sum())}/{len(rows)} = {oracle.mean():.4%}")
    print(f"[105P-SELECT] aligned={selected_accuracy:.4%} control-p95={control_accuracy_p95:.4%} gap={accuracy_gap:+.4%}")
    print(f"[105P-CONDITIONAL] aligned={conditional_accuracy:.4%} control-p95={control_conditional_p95:.4%} gap={conditional_gap:+.4%}")
    print(f"[105P-BASELINES] unigram={unigram_hit.mean():.4%} exact-count={exact_hit.mean():.4%}")
    print(f"[105P-BOOT] {bootstrap}")
    print(f"[105P-VERDICT] {verdict}")
    print(f"[105P-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(j104.DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(j104.DEFAULT_CHECKPOINT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
