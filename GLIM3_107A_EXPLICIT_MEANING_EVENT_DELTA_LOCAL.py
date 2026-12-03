#!/usr/bin/env python3
"""GLIM3 107A: explicit-meaning connective event-delta auxiliary."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as d105
import GLIM3_106A_MULTICONTEXT_TRANSITION_FINGERPRINT_LOCAL as a106
import GLIM3_106B_END_TO_END_BINARY_MLP_COADAPT_LOCAL as b106
import GLIM3_106C_KL_PRESERVED_BINARY_MLP_COADAPT_LOCAL as c106


CODE_VERSION = "GLIM3_107A_EXPLICIT_MEANING_EVENT_DELTA_LOCAL"
DEFAULT_CARD = Path("GLIM3_107A_실험카드.md")
DEFAULT_RESULTS = Path("glim3_107a_explicit_meaning_event_delta_results.json")
MEANING_REGION_CHARS = 100_000_000
ANCHOR_REGION_START = 100_000_000
ANCHOR_REGION_CHARS = 5_000_000
MIN_PHRASE_CHARS = 2
MAX_PHRASE_CHARS = 32
PAIR_BATCH = 8
SEED = 1_072_101
STEPS = 300
CE_BATCH = 12
CE_SEQUENCE = 64
CE_TRAIN_CHARS = 5_000_000
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
KL_WEIGHT = 4.0
AUX_GRADIENT_RATIO = 0.25
ANCHOR_LENGTH = 24
TRAINING_ANCHORS = 128
STATE_DELTA_DIVISOR = 8.0
NEGATIVE_MARGIN = 0.0
VALIDATION_WINDOWS = 1_024
SEMANTIC_PAIRS = 512
GENERATION_PROMPTS = 16
GENERATION_TOKENS = 128
BOOTSTRAP_REPEATS = 2_000
DEFAULT_CHECKPOINT = Path(k104.DEFAULT_CHECKPOINT)
DEFAULT_CORPUS = Path(k104.DEFAULT_CORPUS)
DEFAULT_106A_RESULTS = Path("glim3_106a_multicontext_transition_fingerprint_results.json")

ALLOWED_PHRASE = re.compile(
    rf"^[가-힣A-Za-z0-9][가-힣A-Za-z0-9 ]{{{MIN_PHRASE_CHARS - 1},{MAX_PHRASE_CHARS - 1}}}$"
)
SENTENCE_SPLIT = re.compile(r"[.!?\n]+")
MEANING_MARKER = re.compile(
    r"다시 말해|바꾸어 말하면|말한다|뜻한다|의미한다|지칭한다|부른다|칭한다"
)
SPACE = re.compile(r"\s+")
EDGE_JUNK = " \t\r\n,;:·-–—()[]{}<>\"'‘’“”"


@dataclass(frozen=True)
class MeaningPair:
    pattern: str
    left: str
    right: str
    source_sha256_16: str


PAIR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "restatement",
        re.compile(
            r"(?<![가-힣A-Za-z0-9])"
            r"(?P<left>[가-힣A-Za-z0-9]+(?: [가-힣A-Za-z0-9]+){0,5})\s*,?\s*"
            r"(?:다시 말해|바꾸어 말하면)\s*,?\s*"
            r"(?P<right>[가-힣A-Za-z0-9]+(?: [가-힣A-Za-z0-9]+){0,5})"
        ),
    ),
    (
        "term_definition_ran",
        re.compile(
            r"(?<![가-힣A-Za-z0-9])(?P<left>[가-힣A-Za-z0-9]{2,16}?)(?:이란|란)\s*"
            r"(?P<right>[가-힣A-Za-z0-9]+(?: [가-힣A-Za-z0-9]+){0,7}?)"
            r"(?:을|를)\s*(?:말한다|뜻한다|의미한다|지칭한다)"
        ),
    ),
    (
        "definition_named_term",
        re.compile(
            r"(?<![가-힣A-Za-z0-9])"
            r"(?P<right>[가-힣A-Za-z0-9]+(?: [가-힣A-Za-z0-9]+){0,7}?)"
            r"(?:을|를)\s*(?P<left>[가-힣A-Za-z0-9]{2,16}?)"
            r"(?:이라고|라고|이라)\s*(?:한다|부른다|칭한다)"
        ),
    ),
)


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


def normalize_phrase(text: str) -> str:
    return SPACE.sub(" ", text).strip(EDGE_JUNK)


def compact(text: str) -> str:
    return text.replace(" ", "")


def phrase_valid(text: str) -> bool:
    return bool(ALLOWED_PHRASE.fullmatch(text))


def pair_starts_with_subject_pronoun(compact_text: str) -> bool:
    return compact_text.startswith(
        ("나는", "우리는", "그는", "그녀는", "그들은", "사람들은", "그것", "이것", "그때")
    )


def extract_meaning_pairs(
    text: str,
    excluded_phrases: set[str] | None = None,
) -> tuple[list[MeaningPair], dict[str, Any]]:
    excluded = {compact(normalize_phrase(item)) for item in (excluded_phrases or set())}
    pairs: list[MeaningPair] = []
    seen: set[tuple[str, str]] = set()
    raw_by_pattern: Counter[str] = Counter()
    kept_by_pattern: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    sentence_ranges: set[tuple[int, int]] = set()
    for marker in MEANING_MARKER.finditer(text):
        start = max(text.rfind(boundary, 0, marker.start()) for boundary in ".!?\n") + 1
        ends = [
            position
            for boundary in ".!?\n"
            if (position := text.find(boundary, marker.end())) >= 0
        ]
        end = min(ends) if ends else len(text)
        if end - start <= 400:
            sentence_ranges.add((start, end))
    for start, end in sorted(sentence_ranges):
        sentence = normalize_phrase(text[start:end])
        if not sentence:
            continue
        for pattern_name, pattern in PAIR_PATTERNS:
            for match in pattern.finditer(sentence):
                raw_by_pattern[pattern_name] += 1
                left = normalize_phrase(match.group("left"))
                right = normalize_phrase(match.group("right"))
                if not phrase_valid(left) or not phrase_valid(right):
                    rejected["invalid_char_or_length"] += 1
                    continue
                left_compact = compact(left)
                right_compact = compact(right)
                if right_compact in {
                    "것",
                    "것을",
                    "것이다",
                    "그것",
                    "이것",
                    "그사람",
                    "사람",
                    "사람들",
                }:
                    rejected["generic_definition"] += 1
                    continue
                if pair_starts_with_subject_pronoun(right_compact):
                    rejected["pronoun_led_definition"] += 1
                    continue
                if (
                    left_compact == right_compact
                    or left_compact in right_compact
                    or right_compact in left_compact
                ):
                    rejected["copy_or_substring"] += 1
                    continue
                if any(
                    item
                    and (
                        item in left_compact
                        or left_compact in item
                        or item in right_compact
                        or right_compact in item
                    )
                    for item in excluded
                ):
                    rejected["evaluation_overlap"] += 1
                    continue
                key = (left, right)
                if key in seen:
                    rejected["duplicate"] += 1
                    continue
                seen.add(key)
                source = match.group(0)
                pairs.append(
                    MeaningPair(
                        pattern=pattern_name,
                        left=left,
                        right=right,
                        source_sha256_16=hashlib.sha256(
                            source.encode("utf-8")
                        ).hexdigest()[:16],
                    )
                )
                kept_by_pattern[pattern_name] += 1
    pair_digest = hashlib.sha256(
        json.dumps(
            [(row.pattern, row.left, row.right) for row in pairs],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    exact_buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, pair in enumerate(pairs):
        exact_buckets[(len(pair.left), len(pair.right))].append(index)
    eligible = {
        f"{left}/{right}": len(indices)
        for (left, right), indices in exact_buckets.items()
        if len(indices) >= PAIR_BATCH
    }
    audit = {
        "raw_by_pattern": dict(raw_by_pattern),
        "kept_by_pattern": dict(kept_by_pattern),
        "rejected": dict(rejected),
        "pairs": len(pairs),
        "pair_sha256": pair_digest,
        "exact_length_buckets": len(exact_buckets),
        "eligible_exact_length_buckets": len(eligible),
        "eligible_pairs": sum(eligible.values()),
        "eligible_bucket_sizes": eligible,
    }
    return pairs, audit


def audit_only(corpus: Path, limit: int) -> dict[str, Any]:
    with corpus.open("r", encoding="utf-8") as source:
        text = source.read(limit)
    pairs, audit = extract_meaning_pairs(text)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        if len(examples[pair.pattern]) < 10:
            examples[pair.pattern].append(asdict(pair))
    result = {
        "code_version": CODE_VERSION,
        "mode": "pair_audit_only",
        "source": {
            "corpus": str(corpus),
            "corpus_sha256": sha256_file(corpus),
            "characters_read": len(text),
        },
        "audit": audit,
        "examples": dict(examples),
    }
    print(json.dumps({"audit": audit, "examples": dict(examples)}, ensure_ascii=False, indent=2))
    return result


def tensor_mapping_digest(mapping: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(mapping.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def module_digest(*modules: torch.nn.Module) -> str:
    combined: dict[str, torch.Tensor] = {}
    for module_index, module in enumerate(modules):
        for name, value in module.state_dict().items():
            combined[f"{module_index}/{name}"] = value
    return tensor_mapping_digest(combined)


def autograd_norm(loss: torch.Tensor, parameters: list[torch.nn.Parameter]) -> float:
    gradients = torch.autograd.grad(
        loss,
        parameters,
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


def no_fixed_right_derangement(
    indices: list[int], pairs: list[MeaningPair], seed: int
) -> np.ndarray | None:
    rng = np.random.default_rng(seed)
    identity = np.arange(len(indices), dtype=np.int64)
    right = [pairs[index].right for index in indices]
    for _ in range(10_000):
        candidate = rng.permutation(len(indices))
        if np.any(candidate == identity):
            continue
        if any(right[row] == right[int(candidate[row])] for row in range(len(indices))):
            continue
        return candidate
    return None


def prepare_pair_buckets(
    pairs: list[MeaningPair], char_to_id: dict[str, int]
) -> tuple[
    list[MeaningPair],
    dict[tuple[int, int], list[int]],
    dict[tuple[int, int], list[int]],
    dict[int, int],
    dict[str, Any],
]:
    filtered = [
        pair
        for pair in pairs
        if all(char_to_id.get(character, 0) != 0 for character in pair.left + pair.right)
    ]
    raw: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, pair in enumerate(filtered):
        raw[(len(pair.left), len(pair.right))].append(index)
    usable: dict[tuple[int, int], tuple[list[int], np.ndarray]] = {}
    rejected_small = 0
    rejected_no_control = 0
    for bucket, indices in sorted(raw.items()):
        if len(indices) < PAIR_BATCH:
            rejected_small += len(indices)
            continue
        permutation = no_fixed_right_derangement(
            indices, filtered, SEED + bucket[0] * 1009 + bucket[1] * 9176
        )
        if permutation is None:
            rejected_no_control += len(indices)
            continue
        usable[bucket] = (indices, permutation)
    train: dict[tuple[int, int], list[int]] = {}
    heldout: dict[tuple[int, int], list[int]] = {}
    control_mapping: dict[int, int] = {}
    mapping_digest = hashlib.sha256()
    for bucket, (indices, permutation) in usable.items():
        bucket_hash = int.from_bytes(
            hashlib.sha256(f"{SEED}/{bucket[0]}/{bucket[1]}".encode("ascii")).digest()[:8],
            "little",
        )
        destination = heldout if bucket_hash % 5 == 0 else train
        destination[bucket] = indices
        for local_index, source_index in enumerate(indices):
            target_index = indices[int(permutation[local_index])]
            control_mapping[source_index] = target_index
            mapping_digest.update(int(source_index).to_bytes(4, "little"))
            mapping_digest.update(int(target_index).to_bytes(4, "little"))
    if len(train) < 8 or len(heldout) < 2:
        raise RuntimeError(
            f"insufficient pair buckets after controls: train={len(train)} heldout={len(heldout)}"
        )
    audit = {
        "raw_pairs": len(pairs),
        "oov_filtered_pairs": len(filtered),
        "oov_rejected_pairs": len(pairs) - len(filtered),
        "raw_exact_length_buckets": len(raw),
        "usable_exact_length_buckets": len(usable),
        "train_buckets": len(train),
        "heldout_buckets": len(heldout),
        "train_pairs": sum(map(len, train.values())),
        "heldout_pairs": sum(map(len, heldout.values())),
        "small_bucket_rejected_pairs": rejected_small,
        "no_derangement_rejected_pairs": rejected_no_control,
        "control_mapping_fixed_points": sum(
            source == target for source, target in control_mapping.items()
        ),
        "control_mapping_same_right_strings": sum(
            filtered[source].right == filtered[target].right
            for source, target in control_mapping.items()
        ),
        "control_mapping_sha256": mapping_digest.hexdigest(),
    }
    return filtered, train, heldout, control_mapping, audit


def choose_training_anchors(
    text: str,
    char_to_id: dict[str, int],
    excluded_phrases: set[str],
) -> tuple[list[str], dict[str, Any]]:
    excluded = {compact(normalize_phrase(item)) for item in excluded_phrases}
    candidates: dict[str, int] = {}
    offset = 0
    for sentence in SENTENCE_SPLIT.split(text):
        sentence = normalize_phrase(sentence)
        if len(sentence) < ANCHOR_LENGTH:
            offset += len(sentence) + 1
            continue
        starts = {0, max(0, (len(sentence) - ANCHOR_LENGTH) // 2)}
        for start in starts:
            anchor = sentence[start : start + ANCHOR_LENGTH]
            anchor_compact = compact(anchor)
            if len(anchor) != ANCHOR_LENGTH:
                continue
            if any(char_to_id.get(character, 0) == 0 for character in anchor):
                continue
            if any(item and (item in anchor_compact or anchor_compact in item) for item in excluded):
                continue
            candidates.setdefault(anchor, offset + start)
        offset += len(sentence) + 1
    ordered = sorted(
        candidates,
        key=lambda value: hashlib.sha256(f"{SEED}/{value}".encode("utf-8")).digest(),
    )
    anchors = ordered[:TRAINING_ANCHORS]
    if len(anchors) != TRAINING_ANCHORS:
        raise RuntimeError(f"only {len(anchors)} valid training anchors")
    return anchors, {
        "anchors": len(anchors),
        "unique": len(set(anchors)),
        "characters_each": ANCHOR_LENGTH,
        "candidate_pool": len(candidates),
        "sha256": hashlib.sha256(
            json.dumps(anchors, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "source_offsets": [candidates[anchor] for anchor in anchors],
    }


def build_aux_schedule(
    train_buckets: dict[tuple[int, int], list[int]], anchor_count: int
) -> list[dict[str, list[int]]]:
    rng = np.random.default_rng(SEED + 700)
    keys = sorted(train_buckets)
    weights = np.asarray([len(train_buckets[key]) for key in keys], dtype=np.float64)
    weights /= weights.sum()
    schedule: list[dict[str, list[int]]] = []
    for _ in range(STEPS):
        bucket = keys[int(rng.choice(len(keys), p=weights))]
        indices = rng.choice(
            np.asarray(train_buckets[bucket], dtype=np.int64),
            size=PAIR_BATCH,
            replace=False,
        )
        anchor_a = rng.integers(0, anchor_count, size=PAIR_BATCH, dtype=np.int64)
        anchor_b = rng.integers(0, anchor_count, size=PAIR_BATCH, dtype=np.int64)
        collision = anchor_b == anchor_a
        anchor_b[collision] = (anchor_b[collision] + 1) % anchor_count
        schedule.append(
            {
                "pair_indices": indices.tolist(),
                "anchor_a": anchor_a.tolist(),
                "anchor_b": anchor_b.tolist(),
            }
        )
    return schedule


def strings_to_ids(
    strings: list[str], char_to_id: dict[str, int], device: torch.device
) -> torch.Tensor:
    lengths = {len(text) for text in strings}
    if len(lengths) != 1:
        raise ValueError(f"nonuniform sequence lengths: {sorted(lengths)}")
    array = np.asarray(
        [[char_to_id.get(character, 0) for character in text] for text in strings],
        dtype=np.int64,
    )
    if np.any(array == 0):
        raise RuntimeError("107A auxiliary sequence contains checkpoint OOV")
    return torch.as_tensor(array, dtype=torch.long, device=device)


def phrase_delta_signs(
    model: torch.nn.Module,
    anchors: list[str],
    phrases: list[str],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    sequences = [anchor + phrase for anchor, phrase in zip(anchors, phrases)]
    ids = strings_to_ids(sequences, char_to_id, device)
    _, states = model(ids, return_states=True)
    delta = g101.fixed_word(
        (states[:, -1].float() - states[:, ANCHOR_LENGTH - 1].float())
        / STATE_DELTA_DIVISOR
    )
    return g101.hard_sign(delta), delta


def auxiliary_loss(
    *,
    model: torch.nn.Module,
    schedule_row: dict[str, list[int]],
    pairs: list[MeaningPair],
    anchors: list[str],
    char_to_id: dict[str, int],
    device: torch.device,
    control_mapping: dict[int, int] | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    pair_indices = schedule_row["pair_indices"]
    right_indices = (
        pair_indices
        if control_mapping is None
        else [control_mapping[index] for index in pair_indices]
    )
    left_anchors = [anchors[index] for index in schedule_row["anchor_a"]]
    right_anchors = [anchors[index] for index in schedule_row["anchor_b"]]
    left_phrases = [pairs[index].left for index in pair_indices]
    right_phrases = [pairs[index].right for index in right_indices]
    left_sign, left_delta = phrase_delta_signs(
        model, left_anchors, left_phrases, char_to_id, device
    )
    right_sign, right_delta = phrase_delta_signs(
        model, right_anchors, right_phrases, char_to_id, device
    )
    positive_similarity = (left_sign * right_sign).mean(dim=-1)
    negative_similarity = (left_sign * right_sign.roll(1, dims=0)).mean(dim=-1)
    positive_loss = 0.5 * (1.0 - positive_similarity).mean()
    negative_loss = F.relu(negative_similarity - NEGATIVE_MARGIN).mean()
    loss = positive_loss + negative_loss
    metrics = {
        "loss": float(loss.detach().cpu()),
        "positive_loss": float(positive_loss.detach().cpu()),
        "negative_loss": float(negative_loss.detach().cpu()),
        "positive_similarity": float(positive_similarity.detach().mean().cpu()),
        "negative_similarity": float(negative_similarity.detach().mean().cpu()),
        "similarity_gap": float(
            (positive_similarity.detach() - negative_similarity.detach()).mean().cpu()
        ),
        "left_delta_nonzero": float((left_delta.detach() != 0).float().mean().cpu()),
        "right_delta_nonzero": float((right_delta.detach() != 0).float().mean().cpu()),
    }
    return loss, metrics


def set_trainable_scope(model: torch.nn.Module) -> tuple[list[torch.nn.Parameter], list[str]]:
    model.requires_grad_(False)
    for layer in model.context_layers[-2:]:
        layer.requires_grad_(True)
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not named:
        raise RuntimeError("107A trainable scope is empty")
    if any(not name.startswith("context_layers.") for name, _ in named):
        raise AssertionError("107A trainable scope escaped context layers")
    return [parameter for _, parameter in named], [name for name, _ in named]


def base_losses(
    model: torch.nn.Module,
    teacher: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.inference_mode(), k104.autocast_ctx():
        teacher_logits = teacher(x)
    with k104.autocast_ctx():
        student_logits = model(x)
        ce = g101.training_cross_entropy(student_logits, y)
    kl = c106.kl_teacher_to_student(student_logits, teacher_logits)
    return ce.float() + KL_WEIGHT * kl, ce, kl


def calibrate_auxiliary_weight(
    *,
    model: torch.nn.Module,
    teacher: torch.nn.Module,
    parameters: list[torch.nn.Parameter],
    ce_starts: np.ndarray,
    train_ids: np.ndarray,
    aux_row: dict[str, list[int]],
    pairs: list[MeaningPair],
    anchors: list[str],
    char_to_id: dict[str, int],
    device: torch.device,
    control_mapping: dict[int, int] | None,
) -> dict[str, Any]:
    x, y = k104.pack_train(ce_starts, train_ids, CE_SEQUENCE, device)
    model.train()
    base_loss, ce, kl = base_losses(model, teacher, x, y)
    base_gradient = autograd_norm(base_loss, parameters)
    aux, aux_metrics = auxiliary_loss(
        model=model,
        schedule_row=aux_row,
        pairs=pairs,
        anchors=anchors,
        char_to_id=char_to_id,
        device=device,
        control_mapping=control_mapping,
    )
    auxiliary_gradient = autograd_norm(aux, parameters)
    if base_gradient <= 0 or auxiliary_gradient <= 0:
        raise RuntimeError(
            f"invalid calibration gradients base={base_gradient} aux={auxiliary_gradient}"
        )
    weight = AUX_GRADIENT_RATIO * base_gradient / auxiliary_gradient
    if not 1e-4 <= weight <= 100.0:
        raise RuntimeError(f"calibrated auxiliary weight out of range: {weight}")
    return {
        "ce": float(ce.detach().cpu()),
        "kl": float(kl.detach().cpu()),
        "base_loss": float(base_loss.detach().cpu()),
        "base_gradient_norm": base_gradient,
        "raw_aux_gradient_norm": auxiliary_gradient,
        "target_aux_gradient_norm": AUX_GRADIENT_RATIO * base_gradient,
        "auxiliary_weight": weight,
        "effective_aux_gradient_norm": weight * auxiliary_gradient,
        "auxiliary": aux_metrics,
    }


def train_arm(
    *,
    label: str,
    model: torch.nn.Module,
    teacher: torch.nn.Module,
    train_ids: np.ndarray,
    ce_schedule: np.ndarray,
    aux_schedule: list[dict[str, list[int]]],
    pairs: list[MeaningPair],
    anchors: list[str],
    char_to_id: dict[str, int],
    device: torch.device,
    control_mapping: dict[int, int] | None,
    use_auxiliary: bool,
) -> dict[str, Any]:
    parameters, parameter_names = set_trainable_scope(model)
    frozen_before = module_digest(
        model.input_compiler,
        model.output_register,
        model.phase_arbiter,
        *model.context_layers[:-2],
    )
    input_output_before = module_digest(model.input_compiler, model.output_register)
    initial_digest = k104.tensor_digest(tuple(model.parameters()))
    calibration = None
    auxiliary_weight = 0.0
    if use_auxiliary:
        calibration = calibrate_auxiliary_weight(
            model=model,
            teacher=teacher,
            parameters=parameters,
            ce_starts=ce_schedule[0],
            train_ids=train_ids,
            aux_row=aux_schedule[0],
            pairs=pairs,
            anchors=anchors,
            char_to_id=char_to_id,
            device=device,
            control_mapping=control_mapping,
        )
        auxiliary_weight = float(calibration["auxiliary_weight"])
    optimizer = torch.optim.AdamW(
        parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    history: list[dict[str, Any]] = []
    first_total_gradient = None
    model.train()
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step, starts in enumerate(ce_schedule, start=1):
        x, y = k104.pack_train(starts, train_ids, CE_SEQUENCE, device)
        optimizer.zero_grad(set_to_none=True)
        base_loss, ce, kl = base_losses(model, teacher, x, y)
        aux_metrics = None
        if use_auxiliary:
            aux, aux_metrics = auxiliary_loss(
                model=model,
                schedule_row=aux_schedule[step - 1],
                pairs=pairs,
                anchors=anchors,
                char_to_id=char_to_id,
                device=device,
                control_mapping=control_mapping,
            )
            loss = base_loss + auxiliary_weight * aux.float()
        else:
            loss = base_loss
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"{label} non-finite loss at step {step}")
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        if step == 1:
            first_total_gradient = b106.gradient_norm(parameters)
        total_gradient = torch.nn.utils.clip_grad_norm_(parameters, g101.MAX_GRAD_NORM)
        if not torch.isfinite(torch.as_tensor(total_gradient)).item():
            raise FloatingPointError(f"{label} non-finite gradient at step {step}")
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        with torch.no_grad():
            for parameter in parameters:
                parameter.clamp_(-1.0, 1.0)
        if step == 1 or step == STEPS or step % 50 == 0:
            row: dict[str, Any] = {
                "step": step,
                "ce": float(ce.detach().cpu()),
                "kl": float(kl.detach().cpu()),
                "base_loss": float(base_loss.detach().cpu()),
                "loss": float(loss.detach().cpu()),
                "total_gradient_norm": float(torch.as_tensor(total_gradient).detach().cpu()),
            }
            if aux_metrics is not None:
                row["auxiliary"] = aux_metrics
            history.append(row)
            aux_text = (
                ""
                if aux_metrics is None
                else f" AUX={aux_metrics['loss']:.4f} gap={aux_metrics['similarity_gap']:+.3f}"
            )
            print(
                f"[107A-TRAIN/{label}] {step}/{STEPS} CE={row['ce']:.4f} "
                f"KL={row['kl']:.5f} G={row['total_gradient_norm']:.3f}{aux_text}"
            )
    model.eval()
    frozen_after = module_digest(
        model.input_compiler,
        model.output_register,
        model.phase_arbiter,
        *model.context_layers[:-2],
    )
    input_output_after = module_digest(model.input_compiler, model.output_register)
    return {
        "label": label,
        "initial_parameter_digest": initial_digest,
        "trainable_parameter_names": parameter_names,
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "calibration": calibration,
        "auxiliary_weight": auxiliary_weight,
        "first_total_gradient_norm": first_total_gradient,
        "history": history,
        "gradient_exposure_characters": STEPS * CE_BATCH * CE_SEQUENCE,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_bytes": (
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        ),
        "frozen_scope_digest_before": frozen_before,
        "frozen_scope_digest_after": frozen_after,
        "frozen_scope_unchanged": frozen_before == frozen_after,
        "input_output_digest_before": input_output_before,
        "input_output_digest_after": input_output_after,
        "input_output_unchanged": input_output_before == input_output_after,
    }


@torch.inference_mode()
def heldout_pair_evaluation(
    *,
    model: torch.nn.Module,
    pairs: list[MeaningPair],
    buckets: dict[tuple[int, int], list[int]],
    anchors: list[str],
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    positive_scores: list[float] = []
    negative_scores: list[float] = []
    for bucket, indices in sorted(buckets.items()):
        permutation = no_fixed_right_derangement(
            indices, pairs, SEED + 90_000 + bucket[0] * 101 + bucket[1] * 1009
        )
        if permutation is None:
            continue
        left_anchors = [anchors[(row * 2) % len(anchors)] for row in range(len(indices))]
        right_anchors = [anchors[(row * 2 + 1) % len(anchors)] for row in range(len(indices))]
        left_phrases = [pairs[index].left for index in indices]
        right_phrases = [pairs[index].right for index in indices]
        left_sign, _ = phrase_delta_signs(
            model, left_anchors, left_phrases, char_to_id, device
        )
        right_sign, _ = phrase_delta_signs(
            model, right_anchors, right_phrases, char_to_id, device
        )
        positive = (left_sign * right_sign).mean(dim=-1)
        negative = (
            left_sign
            * right_sign[torch.as_tensor(permutation, dtype=torch.long, device=device)]
        ).mean(dim=-1)
        positive_scores.extend(map(float, positive.cpu().tolist()))
        negative_scores.extend(map(float, negative.cpu().tolist()))
    positive_np = np.asarray(positive_scores, dtype=np.float64)
    negative_np = np.asarray(negative_scores, dtype=np.float64)
    if positive_np.size == 0 or positive_np.size != negative_np.size:
        raise RuntimeError("heldout meaning-pair evaluation is empty or unbalanced")
    return {
        "pairs": int(positive_np.size),
        "positive_similarity_mean": float(positive_np.mean()),
        "negative_similarity_mean": float(negative_np.mean()),
        "mean_similarity_gap": float((positive_np - negative_np).mean()),
        "true_preferred_rate": float(np.mean(positive_np > negative_np)),
        "tie_rate": float(np.mean(positive_np == negative_np)),
    }


def relation_phrase_set() -> set[str]:
    plan = d105.build_relation_row_plan(False)
    rows = [row for split_rows in plan.rows_by_split.values() for row in split_rows]
    rows.extend(row for split_rows in plan.lofo_train_rows.values() for row in split_rows)
    return {phrase for row in rows for phrase in (row.event_phrase, row.query_phrase)}


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    source_106a_path = Path(args.source_106a).resolve()
    results_path = Path(args.results).resolve()
    card_path = DEFAULT_CARD.resolve()
    code_path = Path(__file__).resolve()
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    k104.seed_all(SEED)
    print(f"[107A-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")

    source_106a = json.loads(source_106a_path.read_text(encoding="utf-8"))
    evaluation_anchors = [row["text"] for row in source_106a["anchors"]]
    if len(evaluation_anchors) != a106.ANCHORS:
        raise AssertionError("107A requires the registered 106A anchors")

    base_model, char_to_id, idx_to_char, frame_table, checkpoint_anchor = b106.load_anchor_model(
        checkpoint_path, device
    )
    checkpoint_digest = k104.tensor_digest(tuple(base_model.parameters()))
    excluded_phrases = relation_phrase_set()
    required_chars = ANCHOR_REGION_START + ANCHOR_REGION_CHARS
    with corpus_path.open("r", encoding="utf-8") as source:
        corpus_prefix = source.read(required_chars)
    if len(corpus_prefix) != required_chars:
        raise RuntimeError("corpus shorter than registered 107A regions")
    raw_pairs, extraction_audit = extract_meaning_pairs(
        corpus_prefix[:MEANING_REGION_CHARS], excluded_phrases
    )
    pairs, train_buckets, heldout_buckets, control_mapping, bucket_audit = prepare_pair_buckets(
        raw_pairs, char_to_id
    )
    training_anchors, training_anchor_audit = choose_training_anchors(
        corpus_prefix[ANCHOR_REGION_START:required_chars],
        char_to_id,
        excluded_phrases,
    )
    del corpus_prefix
    leakage_count = sum(
        any(
            compact(phrase) in compact(pair.left)
            or compact(pair.left) in compact(phrase)
            or compact(phrase) in compact(pair.right)
            or compact(pair.right) in compact(phrase)
            for phrase in excluded_phrases
        )
        for pair in pairs
    )
    if leakage_count:
        raise AssertionError(f"107A evaluation phrase leakage: {leakage_count}")
    print(
        f"[107A-PAIRS] extracted={len(raw_pairs)} usable={len(pairs)} "
        f"train={bucket_audit['train_pairs']} heldout={bucket_audit['heldout_pairs']} "
        f"buckets={bucket_audit['train_buckets']}/{bucket_audit['heldout_buckets']}"
    )

    config = k104.RunConfig(
        teacher_steps=STEPS,
        student_steps=STEPS,
        batch_size=CE_BATCH,
        train_seq=CE_SEQUENCE,
        train_chars=CE_TRAIN_CHARS,
        validation_windows=VALIDATION_WINDOWS,
        validation_pool=50_000,
        dependency_windows=32,
        generation_prompts=GENERATION_PROMPTS,
        generation_tokens=GENERATION_TOKENS,
        teacher_lr=LEARNING_RATE,
        student_lr=LEARNING_RATE,
    )
    data = k104.load_data(
        str(corpus_path), char_to_id, idx_to_char, frame_table, config
    )
    ce_schedule = k104.make_train_schedule(config, STEPS)
    aux_schedule = build_aux_schedule(train_buckets, len(training_anchors))
    validation_starts = b106.choose_validation_starts(data.val_ids)
    semantic_pairs = l104.build_semantic_pairs(
        data.val_ids, SEMANTIC_PAIRS, SEED + 30, region="sealed"
    )

    base_model.eval()
    base_encoder = base_model.input_compiler
    base_validation = l104.evaluate_validation(
        base_model, validation_starts, data.val_ids, device
    )
    base_semantic = l104.semantic_margins(base_model, semantic_pairs, device)
    base_relation = b106.relation_operator_evaluation(
        base_model, evaluation_anchors, char_to_id, device
    )
    base_address = k104.address_audit(base_model, base_encoder, frame_table, device)
    base_heldout = heldout_pair_evaluation(
        model=base_model,
        pairs=pairs,
        buckets=heldout_buckets,
        anchors=training_anchors,
        char_to_id=char_to_id,
        device=device,
    )
    base_public = {
        "validation": l104.public_validation(base_validation),
        "semantic_margin_bpc": float(base_semantic.mean()),
        "semantic_true_preferred_rate": float((base_semantic > 0).mean()),
        "relation_operator": base_relation,
        "heldout_explicit_pairs": base_heldout,
        "address": base_address,
    }
    print(
        f"[107A-BASE] BPC={base_validation['bpc']:.5f} "
        f"semantic={base_semantic.mean():+.5f} "
        f"relation={base_relation['dev_paraphrase_ba']:.4f} "
        f"pair_gap={base_heldout['mean_similarity_gap']:+.4f}"
    )
    del base_model, base_encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    teacher, teacher_char_to_id, _, _, _ = b106.load_anchor_model(checkpoint_path, device)
    if teacher_char_to_id != char_to_id:
        raise AssertionError("107A teacher vocabulary drift")
    teacher.requires_grad_(False).eval()
    teacher_digest_before = k104.tensor_digest(tuple(teacher.parameters()))
    arms: dict[str, Any] = {}
    initial_digests: list[str] = []
    aligned_model = None
    for label, use_auxiliary, mapping in (
        ("ce_kl_control", False, None),
        ("deranged_aux_control", True, control_mapping),
        ("aligned_aux", True, None),
    ):
        model, arm_char_to_id, _, arm_frame_table, _ = b106.load_anchor_model(
            checkpoint_path, device
        )
        if arm_char_to_id != char_to_id:
            raise AssertionError(f"{label} vocabulary drift")
        training = train_arm(
            label=label,
            model=model,
            teacher=teacher,
            train_ids=data.text_ids,
            ce_schedule=ce_schedule,
            aux_schedule=aux_schedule,
            pairs=pairs,
            anchors=training_anchors,
            char_to_id=char_to_id,
            device=device,
            control_mapping=mapping,
            use_auxiliary=use_auxiliary,
        )
        initial_digests.append(training["initial_parameter_digest"])
        evaluation, _ = b106.evaluate_model(
            model=model,
            encoder=model.input_compiler,
            data=data,
            starts=validation_starts,
            semantic_pairs=semantic_pairs,
            base_validation=base_validation,
            base_semantic=base_semantic,
            anchors=evaluation_anchors,
            char_to_id=char_to_id,
            frame_table=arm_frame_table,
            device=device,
        )
        heldout = heldout_pair_evaluation(
            model=model,
            pairs=pairs,
            buckets=heldout_buckets,
            anchors=training_anchors,
            char_to_id=char_to_id,
            device=device,
        )
        arms[label] = {
            "training": training,
            "evaluation": evaluation,
            "heldout_explicit_pairs": heldout,
        }
        print(
            f"[107A-EVAL/{label}] BPC={evaluation['validation']['candidate_bpc']:.5f} "
            f"semantic={evaluation['semantic']['candidate_margin_bpc']:+.5f} "
            f"relation={evaluation['relation_operator']['dev_paraphrase_ba']:.4f} "
            f"pair_gap={heldout['mean_similarity_gap']:+.4f}"
        )
        if label == "aligned_aux":
            aligned_model = model
        else:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if aligned_model is None:
        raise AssertionError("aligned model missing")
    teacher_digest_after = k104.tensor_digest(tuple(teacher.parameters()))
    del teacher
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ce_eval = arms["ce_kl_control"]["evaluation"]
    control_eval = arms["deranged_aux_control"]["evaluation"]
    aligned_eval = arms["aligned_aux"]["evaluation"]
    aligned_relation = aligned_eval["relation_operator"]["dev_paraphrase_ba"]
    ce_relation = ce_eval["relation_operator"]["dev_paraphrase_ba"]
    control_relation = control_eval["relation_operator"]["dev_paraphrase_ba"]
    aligned_bpc = aligned_eval["validation"]["candidate_bpc"]
    ce_bpc = ce_eval["validation"]["candidate_bpc"]
    aligned_semantic = aligned_eval["semantic"]["candidate_margin_bpc"]
    ce_semantic = ce_eval["semantic"]["candidate_margin_bpc"]
    aligned_calibration = arms["aligned_aux"]["training"]["calibration"]
    control_calibration = arms["deranged_aux_control"]["training"]["calibration"]
    effective_gradient_mismatch = abs(
        aligned_calibration["effective_aux_gradient_norm"]
        - control_calibration["effective_aux_gradient_norm"]
    ) / max(
        aligned_calibration["effective_aux_gradient_norm"],
        control_calibration["effective_aux_gradient_norm"],
        1e-12,
    )
    preliminary = {
        "aligned_relation_dev_ge_058": aligned_relation >= 0.58,
        "aligned_relation_advantage_ge_004": aligned_relation
        - max(ce_relation, control_relation)
        >= 0.04,
        "aligned_bpc_cost_vs_base_le_001": aligned_bpc - base_validation["bpc"] <= 0.010,
        "aligned_bpc_cost_vs_ce_le_0005": aligned_bpc - ce_bpc <= 0.005,
        "aligned_top1_flip_rate_le_005": aligned_eval["validation"]["top1_flip_rate"] <= 0.05,
        "aligned_semantic_cost_vs_ce_le_0005": aligned_semantic - ce_semantic >= -0.005,
        "all_initial_digests_equal_checkpoint": all(
            digest == checkpoint_digest for digest in initial_digests
        ),
        "all_frozen_scopes_unchanged": all(
            arm["training"]["frozen_scope_unchanged"] for arm in arms.values()
        ),
        "all_input_output_unchanged": all(
            arm["training"]["input_output_unchanged"] for arm in arms.values()
        ),
        "teacher_unchanged": teacher_digest_before == teacher_digest_after,
        "evaluation_phrase_leakage_zero": leakage_count == 0,
        "control_fixed_points_zero": bucket_audit["control_mapping_fixed_points"] == 0,
        "control_same_right_strings_zero": bucket_audit[
            "control_mapping_same_right_strings"
        ]
        == 0,
        "effective_aux_gradient_mismatch_le_005": effective_gradient_mismatch <= 0.05,
        "aligned_fixed_grid": bool(aligned_eval["address"]["fixed_word_grid"]),
        "aligned_collision_zero": aligned_eval["address"]["input_word_collisions"] == 0,
        "aligned_exact_output_address": bool(
            aligned_eval["address"]["exact_output_frame_addresses"]
        ),
        "vocabulary_pair_storage_zero": True,
        "inference_auxiliary_parameters_zero": True,
        "inference_auxiliary_operations_zero": True,
    }
    preliminary["passed"] = all(preliminary.values())

    generation: dict[str, Any] = {
        "evaluated": False,
        "reason": "preliminary_gate_failed",
    }
    generation_gate = False
    if preliminary["passed"]:
        prompts = l104.build_prompts(
            data, GENERATION_PROMPTS, SEED + 40, region="sealed"
        )
        base_generation_model, _, _, _, _ = b106.load_anchor_model(
            checkpoint_path, device
        )
        base_generation = l104.generation_rows(
            base_generation_model, prompts, GENERATION_TOKENS, data, device
        )
        aligned_generation = l104.generation_rows(
            aligned_model, prompts, GENERATION_TOKENS, data, device
        )
        generation = l104.generation_comparison(
            base_generation, aligned_generation, BOOTSTRAP_REPEATS
        )
        generation_gate = generation["repeat4_delta"] <= 0.020
        del base_generation_model
    gates = {**preliminary, "generation_repeat4_cost_le_002": generation_gate}
    gates["passed"] = bool(preliminary["passed"] and generation_gate)
    verdict = (
        "EXPLICIT_MEANING_EVENT_DELTA_PASS"
        if gates["passed"]
        else "EXPLICIT_MEANING_EVENT_DELTA_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Single 300-step official-101 checkpoint adaptation with regex-mined explicit "
            "meaning pairs; not fresh 100M proof, general meaning, or packed recurrent execution."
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
            "steps": STEPS,
            "ce_batch": CE_BATCH,
            "ce_sequence": CE_SEQUENCE,
            "meaning_pair_batch": PAIR_BATCH,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "kl_weight": KL_WEIGHT,
            "aux_gradient_ratio": AUX_GRADIENT_RATIO,
            "state_delta_divisor": STATE_DELTA_DIVISOR,
            "trainable_scope": "last_two_context_layers_only",
            "meaning_region_characters": MEANING_REGION_CHARS,
            "anchor_region_start": ANCHOR_REGION_START,
            "anchor_region_characters": ANCHOR_REGION_CHARS,
            "device": str(device),
        },
        "data": {
            "extraction": extraction_audit,
            "buckets": bucket_audit,
            "training_anchors": training_anchor_audit,
            "evaluation_phrase_count": len(excluded_phrases),
            "evaluation_phrase_leakage_count": leakage_count,
            "pair_examples": [asdict(pair) for pair in pairs[:32]],
        },
        "base": base_public,
        "arms": arms,
        "deltas": {
            "aligned_minus_base_bpc": aligned_bpc - base_validation["bpc"],
            "aligned_minus_ce_bpc": aligned_bpc - ce_bpc,
            "aligned_minus_base_semantic": aligned_semantic - float(base_semantic.mean()),
            "aligned_minus_ce_semantic": aligned_semantic - ce_semantic,
            "aligned_minus_base_relation_dev": aligned_relation
            - base_relation["dev_paraphrase_ba"],
            "aligned_minus_ce_relation_dev": aligned_relation - ce_relation,
            "aligned_minus_deranged_relation_dev": aligned_relation - control_relation,
            "effective_aux_gradient_mismatch": effective_gradient_mismatch,
        },
        "generation": generation,
        "gates": gates,
        "integrity": {
            "exact_frame_table_preserved": True,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_embedding_rows": 0,
            "persistent_logit_addition": 0,
            "auxiliary_inference_parameters": 0,
            "auxiliary_inference_operations": 0,
            "auxiliary_training_pairwise_complexity": "O(batch), one positive and one cyclic negative",
            "actual_packed_recurrent_core": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "fresh 100M matched run after Colab confirmation"
            if gates["passed"]
            else "close this exact explicit-connective auxiliary; diagnose pair transfer vs language preservation without weight sweep"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[107A-DELTAS] {result['deltas']}")
    print(f"[107A-GATES] {gates}")
    print(f"[107A-VERDICT] {verdict}")
    print(f"[107A-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--source-106a", default=str(DEFAULT_106A_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--audit-chars", type=int, default=MEANING_REGION_CHARS)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    corpus = Path(args.corpus).resolve()
    if args.audit_only:
        result = audit_only(corpus, args.audit_chars)
        atomic_json_dump(result, Path(args.results).resolve())
    else:
        run(args)


if __name__ == "__main__":
    main()
