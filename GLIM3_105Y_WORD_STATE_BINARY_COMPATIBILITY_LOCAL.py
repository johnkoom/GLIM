#!/usr/bin/env python3
"""GLIM3 105Y: frozen GLIM word-state compatibility for unseen targets."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104J_BODY_PREFIX_MUX_LOCAL as j104
import GLIM3_101_GENERATE_LOCAL as gen101
import GLIM3_105P_BOUNDED_WHOLE_WORD_ARBITRATION_LOCAL as p105
import GLIM3_105W_SHARED_BINARY_EXACT_COMPATIBILITY_LOCAL as w105


CODE_VERSION = "GLIM3_105Y_WORD_STATE_BINARY_COMPATIBILITY_LOCAL"
DEFAULT_RESULTS = Path("glim3_105y_word_state_binary_compatibility_results.json")
DEFAULT_CARD = Path("GLIM3_105Y_실험카드.md")
TEST_START = 55_000_000
TEST_END = 60_000_000
WORD_ENCODE_BATCH = 128
BOOTSTRAP_REPEATS = 2_000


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


@torch.inference_mode()
def compile_word_states(
    model,
    train_candidates: np.ndarray,
    test_candidates: np.ndarray,
    artifacts: j104.TransferArtifacts,
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, dict[str, Any]]:
    word_ids = np.unique(np.concatenate((train_candidates.ravel(), test_candidates.ravel())))
    output = torch.empty((len(word_ids), 512), dtype=torch.int8)
    by_length: dict[int, list[int]] = {}
    for local_index, word_id in enumerate(word_ids):
        word = artifacts.interner.words[int(word_id)]
        by_length.setdefault(len(word), []).append(local_index)
    encoded = 0
    unknown = 0
    for length, local_indices in sorted(by_length.items()):
        for offset in range(0, len(local_indices), WORD_ENCODE_BATCH):
            selected = local_indices[offset : offset + WORD_ENCODE_BATCH]
            words = [artifacts.interner.words[int(word_ids[index])] for index in selected]
            ids_np = np.asarray(
                [[char_to_id.get(character, 0) for character in word] for word in words],
                dtype=np.int64,
            )
            unknown += int((ids_np == 0).sum())
            if np.any(ids_np == 0):
                raise RuntimeError("word-state candidate contains checkpoint OOV")
            ids = torch.as_tensor(ids_np, device=device, dtype=torch.long)
            with gen101.autocast_context(device):
                _, states = model(ids, return_states=True)
            final_q3 = torch.clamp(
                torch.round(states[:, -1].float().cpu() * 8), -32, 31
            ).to(torch.int8)
            output[torch.as_tensor(selected, dtype=torch.long)] = final_q3
            encoded += len(selected)
    feature_to_word: dict[bytes, int] = {}
    collisions = 0
    for word_id, feature in zip(word_ids, output.numpy()):
        key = feature.tobytes()
        prior = feature_to_word.setdefault(key, int(word_id))
        collisions += int(prior != int(word_id))
    remap = np.full(len(artifacts.interner.words), -1, dtype=np.int32)
    remap[word_ids] = np.arange(len(word_ids), dtype=np.int32)
    train_local = remap[train_candidates]
    test_local = remap[test_candidates]
    if np.any(train_local < 0) or np.any(test_local < 0):
        raise AssertionError("word-state local remap failed")
    return output, train_local, test_local, {
        "compiled_words": len(word_ids),
        "encoded_words": encoded,
        "unknown_characters": unknown,
        "word_state_dimensions": 512,
        "word_state_q3": True,
        "word_state_collisions": collisions,
        "learned_per_vocabulary_rows": 0,
    }


def ste_sign(value: torch.Tensor) -> torch.Tensor:
    signed = torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))
    return value + (signed - value).detach()


class FloatEndpointDual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.context = nn.Linear(512, w105.HIDDEN_BITS, bias=False)
        self.candidate = nn.Linear(512, w105.HIDDEN_BITS, bias=False)
        self.context_norm = nn.LayerNorm(w105.HIDDEN_BITS)
        self.candidate_norm = nn.LayerNorm(w105.HIDDEN_BITS)

    def forward(self, context: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        query = F.normalize(self.context_norm(self.context(context)), dim=-1)
        keys = F.normalize(self.candidate_norm(self.candidate(candidates)), dim=-1)
        return torch.einsum("bd,bkd->bk", query, keys) * math.sqrt(w105.HIDDEN_BITS)


class BinaryEndpointDual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.context_weight = nn.Parameter(torch.empty(w105.HIDDEN_BITS, 512))
        self.candidate_weight = nn.Parameter(torch.empty(w105.HIDDEN_BITS, 512))
        nn.init.normal_(self.context_weight, std=1.0 / math.sqrt(512))
        nn.init.normal_(self.candidate_weight, std=1.0 / math.sqrt(512))

    def keys(
        self, context: torch.Tensor, candidates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = ste_sign(F.linear(context, ste_sign(self.context_weight)))
        keys = ste_sign(F.linear(candidates, ste_sign(self.candidate_weight)))
        return query, keys

    def forward(self, context: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        query, keys = self.keys(context, candidates)
        return torch.einsum("bd,bkd->bk", query, keys) / math.sqrt(w105.HIDDEN_BITS)


def gradient_norm(model: nn.Module) -> float:
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().pow(2).sum().cpu())
    return math.sqrt(total)


def train_arm(
    model: nn.Module,
    control: str,
    contexts: torch.Tensor,
    candidate_local: torch.Tensor,
    labels: torch.Tensor,
    word_states: torch.Tensor,
    orders: list[np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    model.to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=w105.LEARNING_RATE, weight_decay=1e-4
    )
    history: list[dict[str, Any]] = []
    changed = 0
    total_rows = 0
    for epoch, order in enumerate(orders, start=1):
        loss_sum = 0.0
        correct = 0
        seen = 0
        first_grad = None
        for offset in range(0, len(order), w105.TRAIN_BATCH):
            index_np = order[offset : offset + w105.TRAIN_BATCH]
            index = torch.as_tensor(index_np, device=device, dtype=torch.long)
            context = contexts[index].float() / 8.0
            local = candidate_local[index]
            candidates = word_states[local].float() / 8.0
            if control == "context":
                context = torch.roll(context, shifts=1, dims=0)
                changed += len(index_np)
                total_rows += len(index_np)
            elif control == "candidate":
                candidates = torch.roll(candidates, shifts=1, dims=1)
                changed += len(index_np)
                total_rows += len(index_np)
            target = labels[index]
            optimizer.zero_grad(set_to_none=True)
            logits = model(context, candidates)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            if first_grad is None:
                first_grad = gradient_norm(model)
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(index_np)
            correct += int((logits.argmax(dim=-1) == target).sum().detach().cpu())
            seen += len(index_np)
        history.append(
            {
                "epoch": epoch,
                "loss": loss_sum / seen,
                "accuracy": correct / seen,
                "first_batch_grad_norm": first_grad,
            }
        )
    return {
        "history": history,
        "control": control,
        "changed_row_fraction": changed / max(total_rows, 1) if control != "none" else None,
        "candidate_row_feature_multiset_preserved": control == "candidate",
    }


@torch.inference_mode()
def evaluate_arm(
    model: nn.Module,
    control: str,
    contexts: torch.Tensor,
    candidate_local: torch.Tensor,
    labels: torch.Tensor,
    word_states: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    rows: list[np.ndarray] = []
    for offset in range(0, len(contexts), w105.EVAL_BATCH):
        context = contexts[offset : offset + w105.EVAL_BATCH].float() / 8.0
        local = candidate_local[offset : offset + w105.EVAL_BATCH]
        candidates = word_states[local].float() / 8.0
        if control == "candidate":
            candidates = torch.roll(candidates, shifts=1, dims=1)
        target = labels[offset : offset + w105.EVAL_BATCH]
        logits = model(context, candidates)
        rows.append((logits.argmax(dim=-1) == target).cpu().numpy())
    return np.concatenate(rows)


@torch.inference_mode()
def binary_key_quality(
    model: BinaryEndpointDual, word_states_cpu: torch.Tensor, device: torch.device
) -> dict[str, Any]:
    model.eval()
    keys: list[np.ndarray] = []
    dummy = torch.zeros((1, 512), device=device)
    for offset in range(0, len(word_states_cpu), 512):
        candidates = word_states_cpu[offset : offset + 512].to(device).float().unsqueeze(0) / 8.0
        _, local = model.keys(dummy, candidates)
        keys.append((local[0] > 0).cpu().numpy().astype(np.uint8))
    bits = np.concatenate(keys, axis=0)
    probability = bits.mean(axis=0)
    entropy = -probability * np.log2(np.clip(probability, 1e-12, 1.0)) - (
        1.0 - probability
    ) * np.log2(np.clip(1.0 - probability, 1e-12, 1.0))
    packed = np.packbits(bits, axis=1)
    unique = len({row.tobytes() for row in packed})
    return {
        "mean_bit_entropy": float(entropy.mean()),
        "minimum_bit_entropy": float(entropy.min()),
        "unique_keys": unique,
        "unique_rate": unique / len(bits),
        "one_fraction": float(bits.mean()),
    }


def subgroup(hits: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    return {
        "rows": int(mask.sum()),
        "hits": int(hits[mask].sum()) if mask.any() else 0,
        "accuracy": float(hits[mask].mean()) if mask.any() else None,
    }


def unseen_bootstrap(
    aligned_hits: list[np.ndarray],
    control_hits: list[np.ndarray],
    mask: np.ndarray,
) -> dict[str, Any]:
    aligned = np.stack(aligned_hits).mean(axis=0)[mask]
    control_accuracies = [float(row[mask].mean()) for row in control_hits]
    strongest = int(np.argmax(control_accuracies))
    control = control_hits[strongest][mask].astype(np.float64)
    rng = np.random.default_rng(w105.SEEDS[0] + 211)
    gaps = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        index = rng.integers(0, len(aligned), size=len(aligned))
        gaps[repeat] = aligned[index].mean() - control[index].mean()
    return {
        "rows": len(aligned),
        "strongest_control_index": strongest,
        "mean": float(aligned.mean() - control.mean()),
        "low_95": float(np.quantile(gaps, 0.025)),
        "high_95": float(np.quantile(gaps, 0.975)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(TEST_END)
    train_text, _ = a104.split_regions(text, p105.TRAIN_CHARS, a104.VAL_CHARS)
    test_text = text[TEST_START:TEST_END]
    if len(test_text) != TEST_END - TEST_START:
        raise RuntimeError("corpus shorter than registered 105Y test segment")
    print("[105Y] rebuilding locked exact graph")
    artifacts = j104.build_transfer_artifacts(train_text)
    model, checkpoint_metadata, char_to_id, _ = gen101.load_checkpoint(checkpoint_path, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    frozen_before = p105.tensor_digest(model)

    train_rows, train_stats = w105.collect_reservoir(
        train_text, artifacts, False, w105.TRAIN_ROWS, w105.SEEDS[0], char_to_id
    )
    test_rows, test_stats = w105.collect_reservoir(
        test_text, artifacts, True, w105.TEST_ROWS, w105.SEEDS[0] + 1, char_to_id
    )
    train_sources = {row.source_id for row in train_rows}
    test_sources = {row.source_id for row in test_rows}
    source_overlap = train_sources & test_sources
    if source_overlap:
        raise AssertionError("source partition overlap")

    train_context_q3, train_encode = w105.encode_contexts(
        model, train_text, train_rows, char_to_id, device, "train"
    )
    test_context_q3, test_encode = w105.encode_contexts(
        model, test_text, test_rows, char_to_id, device, "105Y-test"
    )
    train_candidates, train_labels_np, train_counts = w105.build_candidate_arrays(
        train_rows, artifacts
    )
    test_candidates, test_labels_np, test_counts = w105.build_candidate_arrays(
        test_rows, artifacts
    )
    word_states_cpu, train_local_np, test_local_np, state_audit = compile_word_states(
        model,
        train_candidates,
        test_candidates,
        artifacts,
        char_to_id,
        device,
    )
    train_positive_targets = {row.target_id for row in train_rows}
    train_candidate_ids = set(map(int, np.unique(train_candidates)))
    positive_unseen = np.asarray(
        [row.target_id not in train_positive_targets for row in test_rows], dtype=np.bool_
    )
    candidate_unseen = np.asarray(
        [row.target_id not in train_candidate_ids for row in test_rows], dtype=np.bool_
    )
    exact_hit = test_counts.argmax(axis=1) == test_labels_np

    train_context = train_context_q3.to(device)
    test_context = test_context_q3.to(device)
    train_local = torch.as_tensor(train_local_np, device=device, dtype=torch.long)
    test_local = torch.as_tensor(test_local_np, device=device, dtype=torch.long)
    train_labels = torch.as_tensor(train_labels_np, device=device, dtype=torch.long)
    test_labels = torch.as_tensor(test_labels_np, device=device, dtype=torch.long)
    word_states = word_states_cpu.to(device)

    arm_specs = {
        "float_aligned": (FloatEndpointDual, "none"),
        "float_context_control": (FloatEndpointDual, "context"),
        "binary_aligned": (BinaryEndpointDual, "none"),
        "binary_context_control": (BinaryEndpointDual, "context"),
        "binary_candidate_control": (BinaryEndpointDual, "candidate"),
    }
    hit_store = {name: [] for name in arm_specs}
    seed_results: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    for seed in w105.SEEDS:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        float_base = FloatEndpointDual()
        binary_base = BinaryEndpointDual()
        models = {
            "float_aligned": float_base,
            "float_context_control": copy.deepcopy(float_base),
            "binary_aligned": binary_base,
            "binary_context_control": copy.deepcopy(binary_base),
            "binary_candidate_control": copy.deepcopy(binary_base),
        }
        rng = np.random.default_rng(seed)
        orders = [rng.permutation(w105.TRAIN_ROWS) for _ in range(w105.EPOCHS)]
        local: dict[str, Any] = {"seed": seed, "arms": {}}
        for name, (_, control) in arm_specs.items():
            arm = models[name]
            training = train_arm(
                arm,
                control,
                train_context,
                train_local,
                train_labels,
                word_states,
                orders,
                device,
            )
            hits = evaluate_arm(
                arm,
                control,
                test_context,
                test_local,
                test_labels,
                word_states,
                device,
            )
            hit_store[name].append(hits)
            local["arms"][name] = {
                "training": training,
                "test": {
                    "hits": int(hits.sum()),
                    "accuracy": float(hits.mean()),
                    "positive_target_unseen": subgroup(hits, positive_unseen),
                    "candidate_completely_unseen": subgroup(hits, candidate_unseen),
                },
            }
            print(
                f"[105Y/{seed}/{name}] test={hits.mean():.4%} "
                f"unseen={hits[positive_unseen].mean():.4%}"
            )
        quality = binary_key_quality(models["binary_aligned"], word_states_cpu, device)
        local["binary_candidate_key_quality"] = quality
        quality_rows.append(quality)
        seed_results.append(local)

    means = {
        name: float(np.mean([hits.mean() for hits in rows]))
        for name, rows in hit_store.items()
    }
    unseen_means = {
        name: float(np.mean([hits[positive_unseen].mean() for hits in rows]))
        for name, rows in hit_store.items()
    }
    full_context_gap = means["binary_aligned"] - means["binary_context_control"]
    full_candidate_gap = means["binary_aligned"] - means["binary_candidate_control"]
    strongest_unseen_control = max(
        unseen_means["binary_context_control"],
        unseen_means["binary_candidate_control"],
    )
    unseen_gap = unseen_means["binary_aligned"] - strongest_unseen_control
    exact_unseen = float(exact_hit[positive_unseen].mean())
    unseen_minus_exact = unseen_means["binary_aligned"] - exact_unseen
    control_pool = hit_store["binary_context_control"] + hit_store["binary_candidate_control"]
    bootstrap = unseen_bootstrap(
        hit_store["binary_aligned"], control_pool, positive_unseen
    )
    mean_entropy = float(np.mean([row["mean_bit_entropy"] for row in quality_rows]))
    mean_unique = float(np.mean([row["unique_rate"] for row in quality_rows]))
    frozen_after = p105.tensor_digest(model)
    per_seed_unseen_both = []
    for seed_index in range(len(w105.SEEDS)):
        aligned = hit_store["binary_aligned"][seed_index][positive_unseen].mean()
        context_control = hit_store["binary_context_control"][seed_index][positive_unseen].mean()
        candidate_control = hit_store["binary_candidate_control"][seed_index][positive_unseen].mean()
        per_seed_unseen_both.append(
            bool(aligned > context_control and aligned > candidate_control)
        )
    gates = {
        "full_binary_minus_context_control_ge_008": full_context_gap >= 0.08,
        "full_binary_minus_candidate_control_ge_008": full_candidate_gap >= 0.08,
        "positive_target_unseen_rows_ge_256": int(positive_unseen.sum()) >= 256,
        "unseen_binary_minus_strongest_control_ge_005": unseen_gap >= 0.05,
        "unseen_binary_minus_exact_ge_0005": unseen_minus_exact >= 0.005,
        "three_of_three_unseen_binary_beats_both_controls": all(per_seed_unseen_both),
        "unseen_bootstrap_low_gt_zero": bootstrap["low_95"] > 0.0,
        "candidate_key_entropy_ge_085": mean_entropy >= 0.85,
        "candidate_key_unique_rate_ge_090": mean_unique >= 0.90,
        "source_overlap_zero": len(source_overlap) == 0,
        "fixed16": train_candidates.shape == (w105.TRAIN_ROWS, w105.CANDIDATE_BUDGET)
        and test_candidates.shape == (w105.TEST_ROWS, w105.CANDIDATE_BUDGET),
        "exact_address_collision_zero": len(artifacts.interner.address_to_id)
        == len(artifacts.interner.words),
        "no_vocabulary_pair_storage": True,
        "frozen_digest_unchanged": frozen_before == frozen_after,
    }
    gates["passed"] = all(gates.values())
    float_unseen_gap = unseen_means["float_aligned"] - unseen_means["float_context_control"]
    if gates["passed"]:
        verdict = "UNSEEN_TARGET_WORD_STATE_BINARY_COMPATIBILITY_PASS"
    elif float_unseen_gap < 0.05:
        verdict = "UNSEEN_TARGET_WORD_STATE_FLOAT_ORACLE_FAIL"
    elif unseen_gap < 0.05:
        verdict = "UNSEEN_TARGET_WORD_STATE_BINARY_COMPILER_FAIL"
    else:
        verdict = "UNSEEN_TARGET_WORD_STATE_COMPATIBILITY_FAIL"

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Unseen-positive-target exact-candidate compatibility only; not broad relations, "
            "BPC/free generation, or packed GLIM101 recurrent core."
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
        },
        "configuration": {
            "train_segment": [0, p105.TRAIN_CHARS],
            "test_segment": [TEST_START, TEST_END],
            "train_rows": w105.TRAIN_ROWS,
            "test_rows": w105.TEST_ROWS,
            "candidate_budget": w105.CANDIDATE_BUDGET,
            "hidden_bits": w105.HIDDEN_BITS,
            "epochs": w105.EPOCHS,
            "seeds": list(w105.SEEDS),
            "device": str(device),
        },
        "dataset": {
            "train": train_stats,
            "test": test_stats,
            "train_source_ids": len(train_sources),
            "test_source_ids": len(test_sources),
            "source_overlap": len(source_overlap),
            "train_positive_target_ids": len(train_positive_targets),
            "train_candidate_ids": len(train_candidate_ids),
            "positive_target_unseen_rows": int(positive_unseen.sum()),
            "candidate_completely_unseen_rows": int(candidate_unseen.sum()),
            "train_context_encoding": train_encode,
            "test_context_encoding": test_encode,
            "word_state_audit": state_audit,
        },
        "baselines": {
            "random_16way_accuracy": 1.0 / w105.CANDIDATE_BUDGET,
            "exact_count_top1_accuracy": float(exact_hit.mean()),
            "exact_positive_target_unseen_accuracy": exact_unseen,
        },
        "seed_results": seed_results,
        "aggregate": {
            **means,
            "positive_target_unseen_means": unseen_means,
            "float_unseen_aligned_minus_control": float_unseen_gap,
            "full_binary_minus_context_control": full_context_gap,
            "full_binary_minus_candidate_control": full_candidate_gap,
            "unseen_binary_minus_strongest_control": unseen_gap,
            "unseen_binary_minus_exact": unseen_minus_exact,
            "per_seed_unseen_beats_both_controls": per_seed_unseen_both,
            "unseen_bootstrap_vs_strongest_control": bootstrap,
            "mean_candidate_key_entropy": mean_entropy,
            "mean_candidate_key_unique_rate": mean_unique,
        },
        "integrity": {
            "frozen_digest_before": frozen_before,
            "frozen_digest_after": frozen_after,
            "word_address_collisions": len(artifacts.interner.words)
            - len(artifacts.interner.address_to_id),
            "binary_parameter_bits": (512 + 512) * w105.HIDDEN_BITS,
            "binary_parameter_bytes": ((512 + 512) * w105.HIDDEN_BITS) // 8,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_embedding_rows": 0,
            "persistent_logit_addition": 0,
            "candidate_word_state_source": "frozen GLIM101 on-demand exact word spelling",
            "packed_match_inherited_from_105X": True,
            "packed_101_recurrent_core": False,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "105Z exact arbitration and BPC/binding/free-generation integration"
            if gates["passed"]
            else "close word-state candidate compatibility; do not integrate"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[105Y-MEANS] {means}")
    print(f"[105Y-UNSEEN] {unseen_means}")
    print(
        f"[105Y-GAPS] full_context={full_context_gap:+.4%} "
        f"full_candidate={full_candidate_gap:+.4%} unseen={unseen_gap:+.4%} "
        f"unseen_exact={unseen_minus_exact:+.4%}"
    )
    print(f"[105Y-VERDICT] {verdict}")
    print(f"[105Y-RESULTS] {results_path}")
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
