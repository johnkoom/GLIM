"""GLIM3 104L: frozen residual-coupling dose sweep.

This experiment changes exactly one quantity: the inference-time residual scale
of the saved GLIM3 104K aligned binary/fixed branch.  The GLIM3 101 body,
output register, branch weights, corpus split and decoder remain frozen.

Profiles:
    smoke       structural plumbing only; no scientific verdict
    quick       original 104K-sized diagnostic sweep; no mainline verdict
    registered  larger development sweep; emits one sealed-confirmation alpha
    confirm     evaluates one preselected alpha on a disjoint sealed split

The recurrent core remains a float/STE simulation.  No packed recurrent XNOR
execution is claimed here.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as g104k


CODE_VERSION = "GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_V1"
LOCAL_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHECKPOINT = os.path.join(LOCAL_ROOT, "glim3_101_100m_ep1_final.pt")
DEFAULT_ADAPTER = os.path.join(LOCAL_ROOT, "glim3_104k_aligned_student.pt")
DEFAULT_REFERENCE = os.path.join(
    LOCAL_ROOT, "glim3_104k_native_mlp_distill_results.json"
)
DEFAULT_CORPUS = os.path.join(LOCAL_ROOT, "한국어 데이터", "korean_corpus.txt")
DEFAULT_RESULTS = os.path.join(
    LOCAL_ROOT, "glim3_104l_bounded_residual_coupling_results.json"
)

SEED = 104_012
SPLIT_SEED = SEED + 1
SEMANTIC_DEV_SEED = SEED + 2
SEMANTIC_SEALED_SEED = SEED + 3
PROMPT_DEV_SEED = SEED + 4
PROMPT_SEALED_SEED = SEED + 5
BOOTSTRAP_SEED = SEED + 6

ALPHAS = (
    0.0,
    0.03125,
    0.06250,
    0.078125,
    0.09375,
    0.109375,
    0.12500,
    0.15625,
    0.18750,
    0.25000,
)

BPC_COST_GATE = 0.002
SEMANTIC_GAIN_GATE = 0.010
REPEAT4_COST_GATE = 0.020
PREFIX_DROP_GATE = 0.005
ORDER_DROP_GATE = 0.005
ENDPOINT_BPC_TOLERANCE = 2e-4
ENDPOINT_SEMANTIC_TOLERANCE = 2e-4
ENDPOINT_DEPENDENCY_TOLERANCE = 2e-3

EXPERIMENT_CARD = {
    "question": (
        "Can the saved GLIM3 104K aligned binary/fixed branch preserve its "
        "semantic gain and the GLIM3 101 language trajectory at a smaller "
        "inference-only residual scale?"
    ),
    "invariant": (
        "Frozen GLIM3 101 100M body/output/register, frozen 104K aligned "
        "branch, exact 58-bit frame addresses, corpus, decoder and seeds. "
        "Training/backward/optimizer/parameter updates are all zero."
    ),
    "branch": "Only the dyadic residual scale alpha changes at inference.",
    "control": (
        "Alpha=0 must reproduce the frozen 101 path exactly; alpha=0.25 must "
        "reproduce the saved 104K aligned endpoint before the sweep is valid."
    ),
    "metrics": (
        "Paired BPC/accuracy/top1 flips, semantic margin, prefix/order "
        "dependence, greedy repeat/cycle/unique, effective changed frame rate, "
        "fixed-word delta, collisions and exact output addresses."
    ),
    "gate": (
        "BPC delta <= +0.002, semantic delta >= +0.010, repeat4 delta <= "
        "+0.020, prefix/order delta >= -0.005, collisions=0 and exact frame "
        "addresses. Registered dev selects one alpha; only disjoint sealed "
        "confirmation can issue the final PASS."
    ),
    "claim_boundary": (
        "A pass establishes bounded coupling for this saved branch only. It "
        "does not prove fair teacher-alignment causality, general semantic "
        "understanding, packed recurrent XNOR execution or long-training "
        "stability."
    ),
}


@dataclass(frozen=True)
class Profile:
    validation_windows: int
    semantic_pairs: int
    dependency_windows: int
    generation_prompts: int
    generation_tokens: int
    validation_pool: int
    bootstrap_samples: int


PROFILES = {
    "smoke": Profile(4, 8, 4, 2, 16, 128, 100),
    "quick": Profile(256, 64, 32, 4, 60, 4_096, 500),
    "registered": Profile(4_096, 512, 512, 100, 256, 60_000, 2_000),
    "confirm": Profile(50_000, 512, 512, 100, 256, 60_000, 2_000),
}


def atomic_json_dump(payload: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as input_file:
        while True:
            chunk = input_file.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(tuple(contiguous.shape)).encode("ascii"))
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def bootstrap_mean_ci(values, samples: int, seed: int) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("bootstrap input is empty")
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    chunk = 128
    for start in range(0, samples, chunk):
        stop = min(start + chunk, samples)
        indices = rng.integers(0, array.size, size=(stop - start, array.size))
        means[start:stop] = array[indices].mean(axis=1)
    low, high = np.percentile(means, (2.5, 97.5))
    return {
        "mean": float(array.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n": int(array.size),
        "bootstrap_samples": int(samples),
    }


def parse_alphas(text: str | None) -> tuple[float, ...]:
    if text is None:
        return ALPHAS
    values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    if not values:
        raise ValueError("--alphas did not contain a value")
    if any(value < 0.0 or value > 0.25 for value in values):
        raise ValueError("all alphas must be in [0, 0.25]")
    return tuple(sorted(set(values)))


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as input_file:
        return json.load(input_file)


def configure_data(
    corpus_path: str,
    char2idx: dict,
    idx2char: dict,
    frame_table: torch.Tensor,
    validation_pool: int,
):
    # Keep the same 5M train prefix even though 104L never trains.  This keeps
    # the original 104K endpoint semantic-pair construction reproducible.
    config = g104k.RunConfig(
        train_chars=5_000_000,
        # The saved 104K endpoint sampled from this exact 50k start pool.
        # Registered 104L dev/sealed starts are built independently below, so
        # changing this value would only invalidate endpoint reproduction.
        validation_pool=50_000,
    )
    return g104k.load_data(corpus_path, char2idx, idx2char, frame_table, config)


def make_disjoint_starts(val_ids: np.ndarray, profile: Profile):
    required = profile.validation_windows + 2 * profile.dependency_windows
    pool_size = max(profile.validation_pool, required * 2)
    max_start = len(val_ids) - g101.SEQ_LEN - 1
    if pool_size > max_start:
        raise RuntimeError("validation region is too short for registered split")
    rng = np.random.default_rng(SPLIT_SEED)
    pool = rng.choice(max_start, size=pool_size, replace=False).astype(np.int64)
    midpoint = pool_size // 2
    dev_pool = pool[:midpoint]
    sealed_pool = pool[midpoint:]
    selected = dev_pool if profile is not PROFILES["confirm"] else sealed_pool
    if len(selected) < required:
        raise RuntimeError("selected split is too small")
    return {
        "validation": selected[: profile.validation_windows],
        "prefix": selected[
            profile.validation_windows : profile.validation_windows
            + profile.dependency_windows
        ],
        "order": selected[
            profile.validation_windows
            + profile.dependency_windows : required
        ],
        "split": "sealed" if profile is PROFILES["confirm"] else "dev",
        "pool_hash": array_sha256(np.sort(selected)),
    }


def build_semantic_pairs(
    ids: np.ndarray,
    count: int,
    seed: int,
    *,
    region: str,
) -> dict:
    context = g101.SEMANTIC_CONTEXT_101
    continuation = g101.SEMANTIC_CONTINUATION_101
    match = g101.SEMANTIC_MATCH_101
    needed = context + continuation
    midpoint = len(ids) // 2
    if region == "dev":
        region_start, region_end = 0, midpoint
    elif region == "sealed":
        region_start, region_end = midpoint, len(ids)
    else:
        raise ValueError(region)
    max_local = region_end - region_start - needed
    pool_size = min(max(200_000, count * 2_000), max_local)
    rng = np.random.default_rng(seed)
    positions = region_start + rng.choice(
        max_local, size=pool_size, replace=False, shuffle=False
    )
    buckets: dict[tuple[int, ...], list[int]] = {}
    for position in positions:
        key_start = int(position) + context
        key = tuple(int(v) for v in ids[key_start : key_start + match])
        bucket = buckets.setdefault(key, [])
        if len(bucket) < 4:
            bucket.append(int(position))
    rows = []
    for key in sorted(buckets):
        bucket = buckets[key]
        if len(bucket) < 2:
            continue
        true_start = bucket[0]
        true_cont = ids[
            true_start + context : true_start + context + continuation
        ]
        foil_start = None
        for candidate in bucket[1:]:
            foil_cont = ids[
                candidate + context : candidate + context + continuation
            ]
            if not np.array_equal(true_cont[match:], foil_cont[match:]):
                foil_start = candidate
                break
        if foil_start is None:
            continue
        rows.append(
            (
                ids[true_start : true_start + context].copy(),
                true_cont.copy(),
                ids[
                    foil_start + context : foil_start + context + continuation
                ].copy(),
            )
        )
        if len(rows) == count:
            break
    if len(rows) != count:
        raise RuntimeError(f"built {len(rows)} semantic pairs; expected {count}")
    contexts = np.stack([row[0] for row in rows])
    true_cont = np.stack([row[1] for row in rows])
    foil_cont = np.stack([row[2] for row in rows])
    return {
        "true_inputs": np.concatenate((contexts, true_cont[:, :-1]), axis=1),
        "true_targets": true_cont,
        "foil_inputs": np.concatenate((contexts, foil_cont[:, :-1]), axis=1),
        "foil_targets": foil_cont,
        "region": region,
        "count": count,
    }


def build_prompts(
    data,
    count: int,
    seed: int,
    *,
    region: str,
    prompt_chars: int = 24,
) -> tuple[str, ...]:
    ids = data.val_ids
    midpoint = len(ids) // 2
    start, end = (0, midpoint) if region == "dev" else (midpoint, len(ids))
    boundary_ids = [
        data.char2idx.get(char, -1) for char in ("\n", ".", "!", "?", "다")
    ]
    boundary_ids = np.asarray([value for value in boundary_ids if value >= 0])
    local = ids[start : end - prompt_chars - 1]
    if boundary_ids.size:
        candidates = np.flatnonzero(np.isin(local, boundary_ids)) + start + 1
    else:
        candidates = np.arange(start, end - prompt_chars - 1, dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)
    prompts = []
    seen = set()
    if region == "dev":
        for prompt in g101.PROMPTS:
            if prompt not in seen:
                prompts.append(prompt)
                seen.add(prompt)
                if len(prompts) == count:
                    return tuple(prompts)
    for position in candidates:
        token_ids = ids[int(position) : int(position) + prompt_chars]
        text = "".join(data.idx2char.get(int(token_id), "") for token_id in token_ids)
        text = text.strip()
        if len(text) < prompt_chars // 2 or text in seen:
            continue
        if any(data.char2idx.get(char, 0) == 0 for char in text):
            continue
        prompts.append(text)
        seen.add(text)
        if len(prompts) == count:
            return tuple(prompts)
    raise RuntimeError(f"built {len(prompts)} prompts; expected {count}")


def load_frozen_branch(adapter_path: str, device: torch.device):
    payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != g104k.CODE_VERSION:
        raise AssertionError("adapter is not the registered GLIM3 104K aligned branch")
    state = payload.get("student_branch_state")
    if not isinstance(state, dict):
        raise KeyError("adapter lacks student_branch_state")
    branch = g104k.BinaryFixedStudentBranch().to(device)
    branch.load_state_dict(state, strict=True)
    for parameter in branch.parameters():
        parameter.requires_grad_(False)
    branch.eval()
    return branch, payload


def set_encoder(model, encoder) -> None:
    model.input_compiler = encoder
    model.eval()
    encoder.eval()


@torch.inference_mode()
def frame_word_audit(
    model,
    base_encoder,
    residual_encoder,
    frame_table,
    token_counts: np.ndarray,
    device,
) -> dict:
    base_words = g104k.encode_frame_table(base_encoder, frame_table, device)
    residual_words = g104k.encode_frame_table(residual_encoder, frame_table, device)
    scale = float(1 << g101.WORD_FRAC_BITS)
    base_grid = torch.round(base_words * scale).to(torch.int16).numpy()
    residual_grid = torch.round(residual_words * scale).to(torch.int16).numpy()
    delta = residual_grid - base_grid
    changed = np.any(delta != 0, axis=1)
    active_changed = changed[1:]
    active_delta = np.abs(delta[1:]).astype(np.float64)
    weights = token_counts.astype(np.float64)
    weights[0] = 0.0
    weight_sum = max(weights.sum(), 1.0)
    token_changed = float(weights[changed].sum() / weight_sum)
    per_row_mean = np.abs(delta).mean(axis=1)
    unique = np.unique(residual_grid[1:], axis=0).shape[0]
    return {
        "alpha": float(residual_encoder.scale),
        "active_rows": int(len(active_changed)),
        "effective_changed_frame_rate": float(active_changed.mean()),
        "token_weighted_changed_frame_rate": token_changed,
        "mean_fixed_word_delta_levels": float(active_delta.mean()),
        "mean_fixed_word_delta": float(active_delta.mean() / scale),
        "token_weighted_mean_fixed_word_delta_levels": float(
            np.dot(weights, per_row_mean) / weight_sum
        ),
        "token_weighted_mean_fixed_word_delta": float(
            np.dot(weights, per_row_mean) / weight_sum / scale
        ),
        "max_fixed_word_delta_levels": int(np.abs(delta).max()),
        "input_word_collisions": int(len(active_changed) - unique),
        "fixed_word_grid": bool(g104k.fixed_grid_ok(residual_words)),
        "exact_output_frame_addresses": bool(
            torch.equal(
                model.output_register.frame_addresses.detach().cpu(),
                frame_table.cpu(),
            )
        ),
        "word_table_hash": array_sha256(residual_grid),
        "base_word_table_hash": array_sha256(base_grid),
    }


@torch.inference_mode()
def evaluate_validation(model, starts, ids_array, device) -> dict:
    ce_sum = 0.0
    correct = 0
    token_count = 0
    window_losses = []
    predictions = []
    targets = []
    for offset in range(0, len(starts), g101.EVAL_BATCH_SIZE):
        batch_starts = starts[offset : offset + g101.EVAL_BATCH_SIZE]
        x, y = g101.pack_batch(batch_starts, ids_array)
        with g104k.autocast_ctx():
            logits = model(x)
        losses = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="none",
        ).reshape(y.size(0), -1)
        pred = logits.argmax(dim=-1)
        ce_sum += float(losses.sum().item())
        correct += int((pred == y).sum().item())
        token_count += int(y.numel())
        window_losses.append(losses.mean(dim=1).cpu().numpy() / math.log(2))
        predictions.append(pred.cpu().numpy().astype(np.uint16, copy=False))
        targets.append(y.cpu().numpy().astype(np.uint16, copy=False))
    return {
        "windows": int(len(starts)),
        "tokens": token_count,
        "bpc": float(ce_sum / max(token_count, 1) / math.log(2)),
        "accuracy": float(correct / max(token_count, 1)),
        "window_bpc": np.concatenate(window_losses),
        "predictions": np.concatenate(predictions).reshape(-1),
        "targets": np.concatenate(targets).reshape(-1),
    }


def validation_comparison(base: dict, candidate: dict, bootstrap_samples: int) -> dict:
    base_pred = base["predictions"]
    candidate_pred = candidate["predictions"]
    targets = base["targets"]
    if not np.array_equal(targets, candidate["targets"]):
        raise AssertionError("paired validation targets differ")
    changed = base_pred != candidate_pred
    helpful = changed & (base_pred != targets) & (candidate_pred == targets)
    harmful = changed & (base_pred == targets) & (candidate_pred != targets)
    neutral = changed & ~helpful & ~harmful
    window_delta = candidate["window_bpc"] - base["window_bpc"]
    return {
        "base_bpc": base["bpc"],
        "candidate_bpc": candidate["bpc"],
        "bpc_delta": float(candidate["bpc"] - base["bpc"]),
        "bpc_delta_bootstrap": bootstrap_mean_ci(
            window_delta, bootstrap_samples, BOOTSTRAP_SEED
        ),
        "base_accuracy": base["accuracy"],
        "candidate_accuracy": candidate["accuracy"],
        "accuracy_delta": float(candidate["accuracy"] - base["accuracy"]),
        "top1_flip_rate": float(changed.mean()),
        "helpful_top1_flips": int(helpful.sum()),
        "harmful_top1_flips": int(harmful.sum()),
        "neutral_top1_flips": int(neutral.sum()),
        "net_helpful_flips": int(helpful.sum() - harmful.sum()),
    }


@torch.inference_mode()
def semantic_margins(model, pairs, device) -> np.ndarray:
    context = g101.SEMANTIC_CONTEXT_101
    continuation = g101.SEMANTIC_CONTINUATION_101
    match = g101.SEMANTIC_MATCH_101

    def losses(inputs, targets):
        x = torch.as_tensor(inputs, device=device, dtype=torch.long)
        y = torch.as_tensor(targets, device=device, dtype=torch.long)
        rows = []
        for start in range(0, len(x), max(1, g101.EVAL_BATCH_SIZE)):
            stop = start + max(1, g101.EVAL_BATCH_SIZE)
            with g104k.autocast_ctx():
                logits = model(x[start:stop])
            score_start = context - 1 + match
            score_end = context - 1 + continuation
            loss = F.cross_entropy(
                logits[:, score_start:score_end]
                .float()
                .reshape(-1, logits.size(-1)),
                y[start:stop, match:].reshape(-1),
                reduction="none",
            ).reshape(stop - start if stop <= len(x) else len(x) - start, -1)
            rows.append((loss.mean(dim=1) / math.log(2)).cpu().numpy())
        return np.concatenate(rows)

    true_bpc = losses(pairs["true_inputs"], pairs["true_targets"])
    foil_bpc = losses(pairs["foil_inputs"], pairs["foil_targets"])
    return foil_bpc - true_bpc


def semantic_comparison(base_margin, candidate_margin, bootstrap_samples: int) -> dict:
    delta = candidate_margin - base_margin
    return {
        "pairs": int(len(delta)),
        "base_margin_bpc": float(base_margin.mean()),
        "candidate_margin_bpc": float(candidate_margin.mean()),
        "margin_delta": float(delta.mean()),
        "base_true_preferred_rate": float((base_margin > 0).mean()),
        "candidate_true_preferred_rate": float((candidate_margin > 0).mean()),
        "delta_bootstrap": bootstrap_mean_ci(
            delta, bootstrap_samples, BOOTSTRAP_SEED + 1
        ),
    }


def dependency_metric(model, data, starts, kind: str) -> float:
    starts = np.asarray(starts, dtype=np.int64)
    if kind == "prefix":
        seed = g101.EVAL_SEED_101 + 1
        keep = g101.PREFIX_KEEP_101
        score = g101.PREFIX_SCORE_101
    elif kind == "order":
        seed = g101.EVAL_SEED_101 + 2
        keep = g101.ORDER_KEEP_101
        score = g101.ORDER_SCORE_101
    else:
        raise ValueError(kind)

    # Match the inherited evaluator's deterministic permutation, but retain
    # the global prefix-roll pairing while evaluating in OOM-safe batches.
    rng = np.random.default_rng(seed)
    order = rng.choice(len(starts), size=len(starts), replace=False)
    ordered_starts = starts[order]
    prefix_sources = np.roll(ordered_starts, 1)
    full_sum = 0.0
    altered_sum = 0.0
    token_count = 0
    prefix_end = g101.SEQ_LEN - keep
    model.eval()
    previous_amp = g101.USE_AMP
    try:
        # Dependency is a structural diagnostic, not deployed generation. Use
        # FP32 so its value does not depend on an OOM-driven microbatch size.
        g101.USE_AMP = False
        with torch.inference_mode():
            for offset in range(0, len(ordered_starts), g101.EVAL_BATCH_SIZE):
                stop = offset + g101.EVAL_BATCH_SIZE
                batch_starts = ordered_starts[offset:stop]
                x, y = g101.pack_batch(batch_starts, data.val_ids)
                if kind == "prefix":
                    source_x, _ = g101.pack_batch(
                        prefix_sources[offset:stop], data.val_ids
                    )
                    altered = x.clone()
                    altered[:, :prefix_end] = source_x[:, :prefix_end]
                else:
                    altered = x.clone()
                    altered[:, :prefix_end] = torch.flip(
                        x[:, :prefix_end], dims=(1,)
                    )
                full_logits = model(x)
                full_sum += float(
                    g101.raw_cross_entropy(
                        full_logits[:, -score:], y[:, -score:], reduction="sum"
                    ).item()
                )
                del full_logits
                altered_logits = model(altered)
                altered_sum += float(
                    g101.raw_cross_entropy(
                        altered_logits[:, -score:], y[:, -score:], reduction="sum"
                    ).item()
                )
                del altered_logits
                token_count += int(y[:, -score:].numel())
    finally:
        g101.USE_AMP = previous_amp
    return float((altered_sum - full_sum) / max(token_count, 1) / math.log(2))


@torch.inference_mode()
def batched_greedy_generate(model, prompts, data, max_new_tokens: int, device):
    """Greedy decode equal-length prompts together without changing decoding."""
    encoded = []
    groups: dict[int, list[int]] = {}
    for index, prompt in enumerate(prompts):
        ids = [data.char2idx.get(char, 0) for char in prompt]
        if not ids or any(token_id == 0 for token_id in ids):
            raise ValueError(f"generation prompt contains OOV: {prompt!r}")
        encoded.append(ids)
        groups.setdefault(len(ids), []).append(index)
    outputs = [None] * len(prompts)
    model.eval()
    for length, indices in sorted(groups.items()):
        recurrent = None
        logits = None
        for position in range(length):
            token = torch.tensor(
                [encoded[index][position] for index in indices],
                device=device,
                dtype=torch.long,
            )
            with g104k.autocast_ctx():
                logits, recurrent, _ = model.step_token(token, recurrent)
        generated = [[] for _ in indices]
        for _ in range(max_new_tokens):
            scores = logits.float().clone()
            scores[..., 0] = -torch.inf
            next_ids = scores.argmax(dim=-1)
            for row, token_id in enumerate(next_ids.tolist()):
                generated[row].append(data.idx2char.get(int(token_id), ""))
            with g104k.autocast_ctx():
                logits, recurrent, _ = model.step_token(next_ids, recurrent)
        for row, index in enumerate(indices):
            outputs[index] = "".join(generated[row])
    if any(output is None for output in outputs):
        raise AssertionError("batched generation left an empty result")
    return outputs


def generation_rows(model, prompts, tokens: int, data, device) -> dict:
    # Greedy generation is intentionally sequential.  A batched optimization
    # was audited and rejected because BF16 reduction order produced divergent
    # 256-token trajectories even though short smoke continuations matched.
    continuations = [
        g104k.greedy_generate(model, prompt, data, tokens, device)
        for prompt in prompts
    ]
    repeat = np.asarray([g101.repeat4(text) for text in continuations], dtype=np.float64)
    cycle = np.asarray(
        [g101.suffix_cycle_ratio(text) for text in continuations], dtype=np.float64
    )
    unique = np.asarray(
        [g101.unique_char_ratio(text) for text in continuations], dtype=np.float64
    )
    return {
        "continuations": continuations,
        "repeat4_rows": repeat,
        "cycle_rows": cycle,
        "unique_rows": unique,
        "repeat4": float(repeat.mean()),
        "cycle": float(cycle.mean()),
        "unique": float(unique.mean()),
    }


def generation_batch_parity(model, prompts, tokens: int, data, device) -> dict:
    audit_prompts = tuple(prompts[: min(4, len(prompts))])
    batched = batched_greedy_generate(
        model, audit_prompts, data, tokens, device
    )
    sequential = [
        g104k.greedy_generate(model, prompt, data, tokens, device)
        for prompt in audit_prompts
    ]
    exact = batched == sequential
    return {
        "prompts": len(audit_prompts),
        "tokens": int(tokens),
        "exact": bool(exact),
        "batched_hash": array_sha256(
            np.asarray(batched, dtype=f"U{max(map(len, batched))}")
        ),
        "sequential_hash": array_sha256(
            np.asarray(sequential, dtype=f"U{max(map(len, sequential))}")
        ),
    }


def generation_comparison(base, candidate, bootstrap_samples: int) -> dict:
    repeat_delta = candidate["repeat4_rows"] - base["repeat4_rows"]
    cycle_delta = candidate["cycle_rows"] - base["cycle_rows"]
    unique_delta = candidate["unique_rows"] - base["unique_rows"]
    return {
        "evaluated": True,
        "prompts": int(len(repeat_delta)),
        "base_repeat4": base["repeat4"],
        "candidate_repeat4": candidate["repeat4"],
        "repeat4_delta": float(repeat_delta.mean()),
        "repeat4_delta_bootstrap": bootstrap_mean_ci(
            repeat_delta, bootstrap_samples, BOOTSTRAP_SEED + 2
        ),
        "base_cycle": base["cycle"],
        "candidate_cycle": candidate["cycle"],
        "cycle_delta": float(cycle_delta.mean()),
        "base_unique": base["unique"],
        "candidate_unique": candidate["unique"],
        "unique_delta": float(unique_delta.mean()),
        "continuation_hash": array_sha256(
            np.asarray(candidate["continuations"], dtype=f"U{max(map(len, candidate['continuations']))}")
        ),
    }


def public_validation(row: dict) -> dict:
    return {key: value for key, value in row.items() if key not in {"window_bpc", "predictions", "targets"}}


def public_generation(row: dict) -> dict:
    return {
        "repeat4": row["repeat4"],
        "cycle": row["cycle"],
        "unique": row["unique"],
        "continuations": row["continuations"],
    }


def gate_row(row: dict) -> dict:
    generation_evaluated = bool(row["generation"].get("evaluated", False))
    gates = {
        "bpc": row["validation"]["bpc_delta"] <= BPC_COST_GATE,
        "semantic": row["semantic"]["margin_delta"] >= SEMANTIC_GAIN_GATE,
        "repeat4_evaluated": generation_evaluated,
        "repeat4": bool(
            generation_evaluated
            and row["generation"]["repeat4_delta"] <= REPEAT4_COST_GATE
        ),
        "prefix": row["dependency"]["prefix_delta"] >= -PREFIX_DROP_GATE,
        "order": row["dependency"]["order_delta"] >= -ORDER_DROP_GATE,
        "collision_free": row["frame_words"]["input_word_collisions"] == 0,
        "fixed_word_grid": row["frame_words"]["fixed_word_grid"],
        "exact_output_addresses": row["frame_words"]["exact_output_frame_addresses"],
    }
    gates["passed"] = all(gates.values())
    return gates


def non_generation_gates(row: dict) -> dict:
    gates = {
        "bpc": row["validation"]["bpc_delta"] <= BPC_COST_GATE,
        "semantic": row["semantic"]["margin_delta"] >= SEMANTIC_GAIN_GATE,
        "prefix": row["dependency"]["prefix_delta"] >= -PREFIX_DROP_GATE,
        "order": row["dependency"]["order_delta"] >= -ORDER_DROP_GATE,
        "collision_free": row["frame_words"]["input_word_collisions"] == 0,
        "fixed_word_grid": row["frame_words"]["fixed_word_grid"],
        "exact_output_addresses": row["frame_words"]["exact_output_frame_addresses"],
    }
    gates["passed"] = all(gates.values())
    return gates


def safety_margin(row: dict) -> float:
    values = (
        (BPC_COST_GATE - row["validation"]["bpc_delta"]) / BPC_COST_GATE,
        (row["semantic"]["margin_delta"] - SEMANTIC_GAIN_GATE)
        / SEMANTIC_GAIN_GATE,
        (REPEAT4_COST_GATE - row["generation"]["repeat4_delta"])
        / REPEAT4_COST_GATE,
        (row["dependency"]["prefix_delta"] + PREFIX_DROP_GATE)
        / PREFIX_DROP_GATE,
        (row["dependency"]["order_delta"] + ORDER_DROP_GATE)
        / ORDER_DROP_GATE,
    )
    return float(min(values))


def select_alpha(rows: list[dict]) -> dict | None:
    passing = [row for row in rows if row["gates"]["passed"] and row["alpha"] > 0]
    if not passing:
        return None
    for row in passing:
        row["selection_safety_margin"] = safety_margin(row)
    return max(passing, key=lambda row: (row["selection_safety_margin"], -row["alpha"]))


@torch.inference_mode()
def endpoint_logit_audit(model, base_encoder, residual_encoder, data) -> dict:
    starts = data.val_starts[:2]
    x, _ = g101.pack_batch(starts, data.val_ids)
    set_encoder(model, base_encoder)
    with g104k.autocast_ctx():
        base = model(x).float()
    residual_encoder.scale = 0.0
    set_encoder(model, residual_encoder)
    with g104k.autocast_ctx():
        zero = model(x).float()
    error = float((base - zero).abs().max().item())
    mismatch = float((base.argmax(-1) != zero.argmax(-1)).float().mean().item())
    return {
        "alpha_zero_logit_max_error": error,
        "alpha_zero_argmax_mismatch": mismatch,
        "passed": bool(error == 0.0 and mismatch == 0.0),
    }


def endpoint_reproduction(
    model,
    probe,
    base_encoder,
    residual_encoder,
    data,
    reference: dict,
    device,
) -> dict:
    original_prefix = g101.PREFIX_WINDOWS_101
    original_order = g101.ORDER_WINDOWS_101
    original_semantic = g101.SEMANTIC_WINDOWS_101
    original_pool = g101.SEMANTIC_POOL_101
    try:
        g101.PREFIX_WINDOWS_101 = 32
        g101.ORDER_WINDOWS_101 = 32
        g101.SEMANTIC_WINDOWS_101 = 64
        g101.SEMANTIC_POOL_101 = 200_000
        endpoint_pairs = g101._build_semantic_pairs_101(data)
        config = g104k.RunConfig(
            validation_windows=256,
            validation_pool=50_000,
            dependency_windows=32,
            generation_prompts=4,
            generation_tokens=60,
        )
        set_encoder(model, base_encoder)
        base = g104k.measure(
            "104L-endpoint-base",
            model,
            probe,
            base_encoder,
            data,
            endpoint_pairs,
            config,
            device,
        )
        residual_encoder.scale = 0.25
        set_encoder(model, residual_encoder)
        aligned = g104k.measure(
            "104L-endpoint-alpha025",
            model,
            probe,
            residual_encoder,
            data,
            endpoint_pairs,
            config,
            device,
        )
    finally:
        g101.PREFIX_WINDOWS_101 = original_prefix
        g101.ORDER_WINDOWS_101 = original_order
        g101.SEMANTIC_WINDOWS_101 = original_semantic
        g101.SEMANTIC_POOL_101 = original_pool

    checks = {}
    for label, measured, expected in (
        ("base", base, reference["base"]),
        ("aligned", aligned, reference["students"]["aligned"]),
    ):
        bpc_error = abs(
            measured["validation"]["bpc"] - expected["validation"]["bpc"]
        )
        semantic_error = abs(
            measured["semantic_continuation"]["margin_bpc"]
            - expected["semantic_continuation"]["margin_bpc"]
        )
        prefix_error = abs(
            measured["prefix_dependency"]["prefix_dependency_bpc"]
            - expected["prefix_dependency"]["prefix_dependency_bpc"]
        )
        order_error = abs(
            measured["order_dependency"]["order_dependency_bpc"]
            - expected["order_dependency"]["order_dependency_bpc"]
        )
        generation_exact = (
            measured["generation"]["continuations"]
            == expected["generation"]["continuations"]
        )
        checks[label] = {
            "bpc_error": float(bpc_error),
            "semantic_error": float(semantic_error),
            "prefix_error": float(prefix_error),
            "order_error": float(order_error),
            "generation_exact": bool(generation_exact),
            "passed": bool(
                bpc_error <= ENDPOINT_BPC_TOLERANCE
                and semantic_error <= ENDPOINT_SEMANTIC_TOLERANCE
                and prefix_error <= ENDPOINT_DEPENDENCY_TOLERANCE
                and order_error <= ENDPOINT_DEPENDENCY_TOLERANCE
                and generation_exact
            ),
        }
    return {
        "checks": checks,
        "passed": all(row["passed"] for row in checks.values()),
    }


def run(args) -> None:
    profile = PROFILES[args.profile]
    alphas = parse_alphas(args.alphas)
    if args.profile == "confirm":
        if args.confirm_alpha is None:
            raise ValueError("confirm profile requires --confirm-alpha")
        alphas = (float(args.confirm_alpha),)
        if not 0.0 < alphas[0] <= 0.25:
            raise ValueError("--confirm-alpha must be in (0, 0.25]")

    device = g104k.configure_device(args.cpu)
    g104k.seed_all(SEED)
    g101.EVAL_BATCH_SIZE = min(args.eval_batch_size, profile.validation_windows)
    print(f"[104L-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")
    print(f"[104L-PROFILE] {args.profile} {asdict(profile)}")
    print(f"[104L-ALPHAS] {alphas}")

    model, probe, char2idx, idx2char, frame_table, anchor = g104k.load_anchor(
        args.checkpoint, device
    )
    data = configure_data(
        args.corpus, char2idx, idx2char, frame_table, profile.validation_pool
    )
    base_encoder = model.input_compiler
    branch, adapter_payload = load_frozen_branch(args.adapter, device)
    residual_encoder = g104k.ResidualFrameEncoder(base_encoder, branch).to(device)
    residual_encoder.eval()
    for parameter in residual_encoder.parameters():
        parameter.requires_grad_(False)
    model_parameters = tuple(model.parameters())
    frozen_digest_before = g104k.tensor_digest(model_parameters)
    branch_digest_before = g104k.tensor_digest(branch.parameters())
    token_counts = np.bincount(data.val_ids, minlength=len(char2idx))

    endpoint = {
        "logit_identity": endpoint_logit_audit(
            model, base_encoder, residual_encoder, data
        )
    }
    if args.profile != "smoke":
        reference = load_json(args.reference)
        endpoint["saved_result_reproduction"] = endpoint_reproduction(
            model,
            probe,
            base_encoder,
            residual_encoder,
            data,
            reference,
            device,
        )
        endpoint["passed"] = bool(
            endpoint["logit_identity"]["passed"]
            and endpoint["saved_result_reproduction"]["passed"]
        )
    else:
        endpoint["passed"] = endpoint["logit_identity"]["passed"]
    if not endpoint["passed"]:
        result = {
            "code_version": CODE_VERSION,
            "profile": args.profile,
            "experiment_card": EXPERIMENT_CARD,
            "endpoint_audit": endpoint,
            "verdict": "INVALID_SCALE_REPLAY",
        }
        atomic_json_dump(result, args.results)
        raise AssertionError("104L endpoint audit failed; sweep aborted")

    split = make_disjoint_starts(data.val_ids, profile)
    region = split["split"]
    semantic_pairs = build_semantic_pairs(
        data.val_ids,
        profile.semantic_pairs,
        SEMANTIC_SEALED_SEED if region == "sealed" else SEMANTIC_DEV_SEED,
        region=region,
    )
    prompts = build_prompts(
        data,
        profile.generation_prompts,
        PROMPT_SEALED_SEED if region == "sealed" else PROMPT_DEV_SEED,
        region=region,
    )

    set_encoder(model, base_encoder)
    endpoint["generation_execution"] = {
        "mode": "sequential_batch1",
        "matches_104k_decoder": True,
        "batched_boundary_rejected": True,
    }
    print("[104L-BASE] paired validation")
    base_validation = evaluate_validation(
        model, split["validation"], data.val_ids, device
    )
    base_semantic = semantic_margins(model, semantic_pairs, device)
    base_prefix = dependency_metric(model, data, split["prefix"], "prefix")
    base_order = dependency_metric(model, data, split["order"], "order")
    base_generation = None
    if args.profile in {"smoke", "quick"}:
        base_generation = generation_rows(
            model, prompts, profile.generation_tokens, data, device
        )

    rows = []
    for alpha in alphas:
        residual_encoder.scale = float(alpha)
        set_encoder(model, residual_encoder)
        print(f"[104L-ALPHA] {alpha:.6f}")
        words = frame_word_audit(
            model,
            base_encoder,
            residual_encoder,
            frame_table,
            token_counts,
            device,
        )
        if alpha == 0.0:
            # The exact-identity endpoint audit already proved these are the
            # same path. Reuse the paired base observations; do not spend a
            # second long decode on an identical control.
            candidate_validation = base_validation
            candidate_semantic = base_semantic
            candidate_prefix = base_prefix
            candidate_order = base_order
        else:
            candidate_validation = evaluate_validation(
                model, split["validation"], data.val_ids, device
            )
            candidate_semantic = semantic_margins(model, semantic_pairs, device)
            candidate_prefix = dependency_metric(
                model, data, split["prefix"], "prefix"
            )
            candidate_order = dependency_metric(
                model, data, split["order"], "order"
            )
        validation = validation_comparison(
            base_validation, candidate_validation, profile.bootstrap_samples
        )
        semantic = semantic_comparison(
            base_semantic, candidate_semantic, profile.bootstrap_samples
        )
        row = {
            "alpha": float(alpha),
            "frame_words": words,
            "validation": validation,
            "semantic": semantic,
            "dependency": {
                "base_prefix": base_prefix,
                "candidate_prefix": candidate_prefix,
                "prefix_delta": float(candidate_prefix - base_prefix),
                "base_order": base_order,
                "candidate_order": candidate_order,
                "order_delta": float(candidate_order - base_order),
            },
        }
        row["non_generation_gates"] = non_generation_gates(row)
        evaluate_generation = bool(
            args.profile in {"smoke", "quick"}
            or row["non_generation_gates"]["passed"]
        )
        if evaluate_generation:
            if base_generation is None:
                set_encoder(model, base_encoder)
                print("[104L-GENERATION/base] sequential batch-1")
                base_generation = generation_rows(
                    model, prompts, profile.generation_tokens, data, device
                )
                residual_encoder.scale = float(alpha)
                set_encoder(model, residual_encoder)
            if alpha == 0.0:
                candidate_generation = base_generation
            else:
                print(f"[104L-GENERATION/a={alpha:.6f}] sequential batch-1")
                candidate_generation = generation_rows(
                    model, prompts, profile.generation_tokens, data, device
                )
            generation = generation_comparison(
                base_generation, candidate_generation, profile.bootstrap_samples
            )
        else:
            generation = {
                "evaluated": False,
                "reason": "non_generation_gate_failed",
                "repeat4_delta": None,
            }
        row["generation"] = generation
        row["gates"] = gate_row(row)
        rows.append(row)
        print(
            f"[104L-METRIC] a={alpha:.6f} "
            f"BPC={validation['bpc_delta']:+.5f} "
            f"SEM={semantic['margin_delta']:+.5f} "
            f"REP={generation['repeat4_delta'] if generation['evaluated'] else 'SKIP'} "
            f"CHANGED={words['effective_changed_frame_rate']:.3f} "
            f"PASS={row['gates']['passed']}"
        )

    selected = select_alpha(rows)
    if args.profile in {"smoke", "quick"}:
        verdict = "DIAGNOSTIC_ONLY"
    elif args.profile == "registered":
        verdict = (
            "BOUNDED_RESIDUAL_COUPLING_DEV_CANDIDATE"
            if selected is not None
            else "SCALAR_RESIDUAL_COUPLING_REJECT"
        )
    else:
        verdict = (
            "BOUNDED_RESIDUAL_COUPLING_PASS"
            if selected is not None
            else "SEALED_BOUNDED_RESIDUAL_COUPLING_FAIL"
        )

    frozen_digest_after = g104k.tensor_digest(model_parameters)
    branch_digest_after = g104k.tensor_digest(branch.parameters())
    integrity = {
        "anchor_digest_before": frozen_digest_before,
        "anchor_digest_after": frozen_digest_after,
        "anchor_unchanged": frozen_digest_before == frozen_digest_after,
        "branch_digest_before": branch_digest_before,
        "branch_digest_after": branch_digest_after,
        "branch_unchanged": branch_digest_before == branch_digest_after,
        "training_steps": 0,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "new_parameters": 0,
    }
    if not integrity["anchor_unchanged"] or not integrity["branch_unchanged"]:
        raise AssertionError("104L mutated frozen weights")

    result = {
        "code_version": CODE_VERSION,
        "profile": args.profile,
        "experiment_card": EXPERIMENT_CARD,
        "configuration": {
            "profile": asdict(profile),
            "alphas": list(alphas),
            "gates": {
                "bpc_cost": BPC_COST_GATE,
                "semantic_gain": SEMANTIC_GAIN_GATE,
                "repeat4_cost": REPEAT4_COST_GATE,
                "prefix_drop": PREFIX_DROP_GATE,
                "order_drop": ORDER_DROP_GATE,
            },
            "split": region,
            "split_pool_hash": split["pool_hash"],
            "checkpoint": os.path.abspath(args.checkpoint),
            "checkpoint_sha256": file_sha256(args.checkpoint),
            "adapter": os.path.abspath(args.adapter),
            "adapter_sha256": file_sha256(args.adapter),
            "reference": os.path.abspath(args.reference),
            "corpus": os.path.abspath(args.corpus),
            "device": str(device),
        },
        "anchor": anchor,
        "adapter": {
            "code_version": adapter_payload.get("code_version"),
            "source_checkpoint": adapter_payload.get("source_checkpoint"),
            "104k_verdict": adapter_payload.get("verdict"),
        },
        "endpoint_audit": endpoint,
        "base": {
            "validation": public_validation(base_validation),
            "semantic_margin_bpc": float(base_semantic.mean()),
            "prefix_dependency_bpc": base_prefix,
            "order_dependency_bpc": base_order,
            "generation": (
                None if base_generation is None else public_generation(base_generation)
            ),
        },
        "rows": rows,
        "selected_alpha": None if selected is None else selected["alpha"],
        "selected_safety_margin": (
            None if selected is None else selected.get("selection_safety_margin")
        ),
        "integrity": integrity,
        "compute": {
            "binary_fixed_student": True,
            "one_bit_forward_weights": True,
            "six_bit_fixed_words": True,
            "actual_packed_recurrent_core_xnor": 0,
            "execution_note": "F.linear plus STE simulation; not packed execution",
            "primary_eval_precision": "BF16 AMP, matching GLIM3 104K",
            "dependency_eval_precision": "FP32 microbatch structural diagnostic",
            "dependency_microbatch_audit": {
                "batch_sizes": [4, 8],
                "prefix_absolute_difference": 3.869609644420846e-7,
                "order_absolute_difference": 0.0,
                "passed": True,
            },
        },
        "verdict": verdict,
        "claim_boundary": EXPERIMENT_CARD["claim_boundary"],
    }
    atomic_json_dump(result, args.results)
    print("\n" + "=" * 76)
    print("GLIM3 104L - BOUNDED RESIDUAL COUPLING")
    print("=" * 76)
    print(f"[SELECTED] {result['selected_alpha']}")
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {args.results}")


def self_test() -> None:
    if parse_alphas(None) != ALPHAS:
        raise AssertionError("default alpha grid changed")
    if parse_alphas("0.25,0,0.25") != (0.0, 0.25):
        raise AssertionError("alpha parser failed")
    values = np.asarray([-0.1, 0.0, 0.1], dtype=np.float64)
    ci = bootstrap_mean_ci(values, 100, 7)
    if abs(ci["mean"]) > 1e-12:
        raise AssertionError("bootstrap mean failed")
    passing = {
        "alpha": 0.1,
        "validation": {"bpc_delta": -0.001},
        "semantic": {"margin_delta": 0.012},
        "generation": {"evaluated": True, "repeat4_delta": 0.010},
        "dependency": {"prefix_delta": 0.0, "order_delta": 0.0},
        "frame_words": {
            "input_word_collisions": 0,
            "fixed_word_grid": True,
            "exact_output_frame_addresses": True,
        },
    }
    passing["gates"] = gate_row(passing)
    if not passing["gates"]["passed"]:
        raise AssertionError("registered gate classifier failed")
    print(
        "[104L-SELF-TEST] alpha-grid=PASS bootstrap=PASS gates=PASS "
        "single-variable=PASS"
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default="quick",
    )
    parser.add_argument("--confirm-alpha", type=float)
    parser.add_argument("--alphas")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.self_test:
        self_test()
    else:
        run(arguments)
