#!/usr/bin/env python3
"""GLIM49B: frozen GLIM48 role-preserved late relation audit.

History
-------
GLIM v33 fixed the native input projection at one learned Linear layer over the
deterministic 58-bit character frame.  Deeper projection MLPs did not improve
language validation and the three-layer branch showed collapse symptoms.

GLIM v34-v41 moved the bottleneck to RWKV sequence transport.  The stable v41
body used H512, six RWKV blocks, and the one-layer GLIM projection.  J05 then
continued that body at context 1792.  J26/GLIM48 continued J05 on the audited
cleaned 2G corpus and reached BPC 2.9895634591 on its fixed validation.

GLIM49A found that globally opening the decay ceiling from 1792 to 3584 was
nearly harmless but improved macro-F1 by only +0.00575, below its +0.020 gate.
GLIM49B therefore restores the native 1792 ceiling and changes the principle:
front and back roles remain separate until one final relation read.

Arms use identical frozen hidden states and head budgets:
BACK_ONLY:     [back_mean | final_hidden]
ROLE_PRESERVED:[front | back | abs(front-back) | front*back]
ROLE_COLLAPSED:[front | front | zero | front*front]
DERANGED:      the candidate formula with cyclically reassigned back sentences.

The GLIM body is never trained.  Identical small linear heads are trained on
frozen relation features for seeds 17/42/73.  A small natural-text BPC audit
guards against an inference-only language regression.  This is local
algorithm triage, not a full-corpus or free-generation claim.

This file is standalone: it does not import another GLIM experiment file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CODE_VERSION = "GLIM49B_ROLE_PRESERVED_LATE_RELATION_V1"
EXPECTED_CHECKPOINT_SHA256 = (
    "67b27c535ad0550b83265d00949faca682ea4acda401a852c2a46c41e49e5a23"
)
EXPECTED_EXPERIMENT = "glim_48_j05_to_clean2g_ep1"
STRUCT_DIM = 58
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 8
TARGET_LENGTH = 2304
BASE_CONTEXT = 1792
TRAIN_SAMPLE = 384
DEV_SAMPLE = 192
HEAD_SEEDS = (17, 42, 73)
LABELS = ("순접", "역접", "양립")
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
NEUTRAL_FILLER = (
    "이 구간은 두 문장의 논리관계와 무관한 고정 배경이다. "
    "창밖의 빛은 천천히 움직이고 시계는 같은 속도로 시간을 기록한다. "
    "책상 위의 종이와 연필은 자리를 바꾸지 않는다. "
    "멀리서 들리는 소리는 잠시 커졌다가 다시 작아진다. "
)


def sha256_file(path: Path, block_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalized_state_dict(payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    state = payload.get("model_state", payload.get("state_dict"))
    if not isinstance(state, dict):
        raise RuntimeError("checkpoint has no model_state/state_dict")
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    return state


def state_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.numpy().tobytes())
    return digest.hexdigest()


class GLIMFeatureProjection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.Dropout(DROPOUT),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


class RWKVTimeMixing(nn.Module):
    def __init__(self, dim: int, ceiling_w: float) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
        self.chunk_size = SCAN_CHUNK
        self.ceiling_w = float(ceiling_w)

    @staticmethod
    def _parallel_scan(
        state: torch.Tensor, updates: torch.Tensor, decay: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, length, dim = updates.shape
        steps = torch.arange(length, device=updates.device, dtype=updates.dtype)
        decay_view = decay.view(1, 1, dim)
        delta = steps.view(length, 1) - steps.view(1, length) - 1
        valid = (delta >= 0).unsqueeze(-1)
        kernel = torch.pow(
            decay_view, delta.clamp_min(0).to(updates.dtype).unsqueeze(-1)
        )
        kernel = torch.where(valid, kernel, torch.zeros_like(kernel))
        local_previous = torch.einsum("bid,jid->bjd", updates, kernel)
        state_before = (
            state.unsqueeze(1)
            * torch.pow(decay_view, steps.view(1, length, 1))
            + local_previous
        )
        tail = torch.pow(
            decay_view, (length - 1 - steps).view(1, length, 1)
        )
        state_end = (
            state * torch.pow(decay, length).view(1, dim)
            + torch.sum(updates * tail, dim=1)
        )
        return state_before, state_end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)
        receptance = torch.sigmoid(
            self.W_r(mix_r * x + (1 - mix_r) * previous)
        )
        key = self.W_k(mix_k * x + (1 - mix_k) * previous)
        value = self.W_v(mix_v * x + (1 - mix_v) * previous)
        work_dtype = (
            torch.float32
            if x.dtype in (torch.float16, torch.bfloat16)
            else x.dtype
        )
        decay = torch.exp(
            torch.clamp(self.w, max=self.ceiling_w)
        ).to(work_dtype)
        weight = torch.exp(
            torch.clamp(
                self.w.to(work_dtype).view(1, 1, dim) + key.to(work_dtype),
                max=30.0,
            )
        )
        weighted_value = weight * value.to(work_dtype)
        numerator = torch.zeros(batch, dim, device=x.device, dtype=work_dtype)
        denominator = torch.zeros_like(numerator)
        output = torch.empty(
            batch, length, dim, device=x.device, dtype=work_dtype
        )
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            numerator_before, numerator = self._parallel_scan(
                numerator, weighted_value[:, start:end], decay
            )
            denominator_before, denominator = self._parallel_scan(
                denominator, weight[:, start:end], decay
            )
            output[:, start:end] = (
                numerator_before + weighted_value[:, start:end]
            ) / (denominator_before + weight[:, start:end] + 1e-8)
        return self.W_o((receptance.to(work_dtype) * output).to(x.dtype))


class RWKVBlock(nn.Module):
    def __init__(self, ceiling_w: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(HIDDEN)
        self.ln2 = nn.LayerNorm(HIDDEN)
        self.tm = RWKVTimeMixing(HIDDEN, ceiling_w)
        self.cm = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN * 4),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN * 4, HIDDEN),
        )
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.tm(self.ln1(x)))
        return x + self.drop(self.cm(self.ln2(x)))


class GLIM48Model(nn.Module):
    def __init__(self, struct_table: torch.Tensor, ceiling_w: float) -> None:
        super().__init__()
        self.glim_emb = GLIMFeatureProjection()
        self.glim_emb.register_buffer(
            "struct_table", struct_table.detach().clone().float()
        )
        self.blocks = nn.ModuleList(
            [RWKVBlock(ceiling_w) for _ in range(N_LAYERS)]
        )
        self.head = nn.Linear(HIDDEN, int(struct_table.shape[0]))

    def set_ceiling(self, context: int) -> None:
        ceiling = -math.log(2.0) / int(context)
        for block in self.blocks:
            block.tm.ceiling_w = ceiling

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        hidden = self.glim_emb(self.glim_emb.struct_table[ids])
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(ids))


def load_rows(path: Path) -> list[dict[str, str]]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    rows: list[dict[str, str]] = []
    for item in raw:
        label = item.get("output")
        pair = item.get("input", {})
        if label not in LABEL_TO_ID:
            continue
        front, back = pair.get("front"), pair.get("back")
        if not isinstance(front, str) or not isinstance(back, str):
            continue
        rows.append(
            {
                "id": str(item.get("id")),
                "front": front.strip(),
                "back": back.strip(),
                "label": label,
            }
        )
    if not rows:
        raise RuntimeError(f"no labeled relation rows: {path}")
    return rows


def stratified_sample(
    rows: Sequence[dict[str, str]], total: int, seed: int
) -> list[dict[str, str]]:
    rng = np.random.default_rng(seed)
    groups = {label: [] for label in LABELS}
    for index, row in enumerate(rows):
        groups[row["label"]].append(index)
    raw_quota = {
        label: total * len(indices) / len(rows)
        for label, indices in groups.items()
    }
    quota = {label: int(math.floor(value)) for label, value in raw_quota.items()}
    remaining = total - sum(quota.values())
    order = sorted(
        LABELS, key=lambda label: raw_quota[label] - quota[label], reverse=True
    )
    for label in order[:remaining]:
        quota[label] += 1
    chosen: list[int] = []
    for label in LABELS:
        indices = np.asarray(groups[label], dtype=np.int64)
        picked = rng.choice(indices, size=quota[label], replace=False)
        chosen.extend(int(value) for value in picked)
    chosen.sort()
    return [dict(rows[index]) for index in chosen]


def derange_backs(rows: Sequence[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
    count = len(rows)
    for shift in range(1, count):
        if all(rows[index]["back"] != rows[(index + shift) % count]["back"]
               for index in range(count)):
            result = []
            for index, row in enumerate(rows):
                changed = dict(row)
                changed["back"] = rows[(index + shift) % count]["back"]
                result.append(changed)
            return result, shift
    raise RuntimeError("could not construct fixed-point-free back derangement")


def build_long_text(row: dict[str, str]) -> tuple[str, int, int, int]:
    front_marker = "[앞]\n"
    prefix = f"{front_marker}{row['front']}\n[간격]\n"
    back_marker = "\n[뒤]\n"
    suffix = back_marker + row["back"]
    fill_length = TARGET_LENGTH - len(prefix) - len(suffix)
    if fill_length <= BASE_CONTEXT:
        raise RuntimeError("relation gap does not exceed the base context")
    filler = (NEUTRAL_FILLER * (fill_length // len(NEUTRAL_FILLER) + 1))[
        :fill_length
    ]
    text = prefix + filler + suffix
    front_start = len(front_marker)
    front_end = front_start + len(row["front"])
    back_start = len(prefix) + fill_length + len(back_marker)
    if len(text) != TARGET_LENGTH or back_start >= len(text):
        raise AssertionError("long relation geometry mismatch")
    return text, front_start, front_end, back_start


def encode_rows(
    rows: Sequence[dict[str, str]], char_to_id: dict[str, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids = np.zeros((len(rows), TARGET_LENGTH), dtype=np.int64)
    front_mask = np.zeros((len(rows), TARGET_LENGTH), dtype=np.bool_)
    back_mask = np.zeros((len(rows), TARGET_LENGTH), dtype=np.bool_)
    labels = np.empty(len(rows), dtype=np.int64)
    for index, row in enumerate(rows):
        text, front_start, front_end, back_start = build_long_text(row)
        ids[index] = [char_to_id.get(char, 0) for char in text]
        front_mask[index, front_start:front_end] = True
        back_mask[index, back_start:] = True
        labels[index] = LABEL_TO_ID[row["label"]]
    return ids, front_mask, back_mask, labels


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return torch.amp.autocast("cpu", enabled=False)


@torch.inference_mode()
def extract_role_summaries(
    model: GLIM48Model,
    ids: np.ndarray,
    front_mask: np.ndarray,
    back_mask: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.set_ceiling(BASE_CONTEXT)
    model.eval()
    front_rows, back_rows, final_rows = [], [], []
    for start in range(0, len(ids), batch_size):
        end = min(start + batch_size, len(ids))
        batch_ids = torch.from_numpy(ids[start:end]).to(device)
        front = torch.from_numpy(front_mask[start:end]).to(device)
        back = torch.from_numpy(back_mask[start:end]).to(device)
        with autocast_context(device):
            hidden = model.hidden(batch_ids)
        fw = front.unsqueeze(-1).to(hidden.dtype)
        bw = back.unsqueeze(-1).to(hidden.dtype)
        front_rows.append(((hidden * fw).sum(1) / fw.sum(1).clamp_min(1)).float().cpu().numpy())
        back_rows.append(((hidden * bw).sum(1) / bw.sum(1).clamp_min(1)).float().cpu().numpy())
        final_rows.append(hidden[:, -1].float().cpu().numpy())
        print(f"[ROLE-FEATURE] {end}/{len(ids)}", flush=True)
    return tuple(np.concatenate(rows, axis=0) for rows in (front_rows, back_rows, final_rows))


def role_features(
    front: np.ndarray, back: np.ndarray, final: np.ndarray
) -> dict[str, np.ndarray]:
    return {
        "back_only": np.concatenate([back, final], axis=1),
        "role_preserved": np.concatenate(
            [front, back, np.abs(front - back), front * back], axis=1
        ),
        "role_collapsed": np.concatenate(
            [front, front, np.zeros_like(front), front * front], axis=1
        ),
    }


def classification_metrics(
    targets: np.ndarray, predictions: np.ndarray
) -> dict[str, float]:
    accuracy = float(np.mean(targets == predictions))
    f1_values = []
    for label in range(len(LABELS)):
        true_positive = int(np.sum((targets == label) & (predictions == label)))
        false_positive = int(np.sum((targets != label) & (predictions == label)))
        false_negative = int(np.sum((targets == label) & (predictions != label)))
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1_values.append(
            0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        )
    return {"accuracy": accuracy, "macro_f1": float(np.mean(f1_values))}


def fit_linear_head(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    dev_features: np.ndarray,
    dev_labels: np.ndarray,
    seed: int,
    steps: int,
) -> dict[str, Any]:
    seed_everything(seed)
    mean = train_features.mean(0, keepdims=True)
    std = train_features.std(0, keepdims=True)
    std[std < 1e-5] = 1.0
    train_x = torch.from_numpy(((train_features - mean) / std).astype(np.float32))
    dev_x = torch.from_numpy(((dev_features - mean) / std).astype(np.float32))
    train_y = torch.from_numpy(train_labels)
    counts = np.bincount(train_labels, minlength=len(LABELS)).astype(np.float32)
    class_weight = torch.from_numpy(len(train_labels) / (len(LABELS) * counts))
    head = nn.Linear(train_x.shape[1], len(LABELS))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.02, weight_decay=0.02)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(train_x), train_y, weight=class_weight)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predictions = head(dev_x).argmax(-1).numpy()
    return {
        **classification_metrics(dev_labels, predictions),
        "predictions": predictions.tolist(),
        "final_train_loss": float(loss.detach()),
    }


def read_corpus_prefix(path: Path, characters: int) -> str:
    with path.open("r", encoding="utf-8") as handle:
        text = handle.read(characters)
    if len(text) < characters:
        raise RuntimeError(f"BPC corpus prefix too short: {len(text)}")
    return text


@torch.inference_mode()
def evaluate_bpc(
    model: GLIM48Model,
    text: str,
    char_to_id: dict[str, int],
    context: int,
    windows: int,
    device: torch.device,
) -> dict[str, float]:
    model.set_ceiling(context)
    model.eval()
    encoded = np.asarray([char_to_id.get(char, 0) for char in text], dtype=np.int64)
    last = len(encoded) - TARGET_LENGTH - 1
    starts = np.linspace(0, last, num=windows, dtype=np.int64)
    sums = np.zeros(3, dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    boundaries = (0, TARGET_LENGTH // 3, 2 * TARGET_LENGTH // 3, TARGET_LENGTH)
    total = 0.0
    tokens = 0
    for index, start in enumerate(starts, 1):
        row = torch.from_numpy(
            encoded[start : start + TARGET_LENGTH + 1][None, :]
        ).to(device)
        with autocast_context(device):
            logits = model(row[:, :-1])
        loss = F.cross_entropy(
            logits.float().transpose(1, 2), row[:, 1:], reduction="none"
        )
        total += float(loss.sum())
        tokens += int(loss.numel())
        for segment in range(3):
            left, right = boundaries[segment], boundaries[segment + 1]
            sums[segment] += float(loss[:, left:right].sum())
            counts[segment] += int(loss[:, left:right].numel())
        print(f"[BPC/{context}] {index}/{len(starts)}", flush=True)
    ce = total / tokens
    return {
        "ce": ce,
        "bpc": ce / math.log(2.0),
        "front_ce": float(sums[0] / counts[0]),
        "middle_ce": float(sums[1] / counts[1]),
        "back_ce": float(sums[2] / counts[2]),
    }


def run(args: argparse.Namespace) -> None:
    started = time.time()
    checkpoint = Path(args.checkpoint)
    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"checkpoint SHA mismatch: {checkpoint_sha} != "
            f"{EXPECTED_CHECKPOINT_SHA256}"
        )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("experiment_name") != EXPECTED_EXPERIMENT:
        raise RuntimeError("checkpoint is not the canonical GLIM48 experiment")
    state = normalized_state_dict(payload)
    struct_table = state.get("glim_emb.struct_table")
    if struct_table is None:
        raise RuntimeError("checkpoint lacks glim_emb.struct_table")
    vocab_chars = payload.get("vocab_chars") or payload.get("metadata", {}).get(
        "vocab_chars"
    )
    if not isinstance(vocab_chars, str):
        raise RuntimeError("checkpoint lacks deterministic vocab_chars")
    char_to_id = {char: index for index, char in enumerate(vocab_chars, start=1)}
    if len(char_to_id) + 1 != int(struct_table.shape[0]):
        raise RuntimeError("vocabulary and structural table disagree")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model = GLIM48Model(struct_table, -math.log(2.0) / BASE_CONTEXT)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(str(incompatible))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    digest_before = state_digest(model)
    model.to(device)

    train_rows = stratified_sample(load_rows(Path(args.train_data)), TRAIN_SAMPLE, 4901)
    dev_rows = stratified_sample(load_rows(Path(args.dev_data)), DEV_SAMPLE, 4902)
    deranged_train, train_shift = derange_backs(train_rows)
    deranged_dev, dev_shift = derange_backs(dev_rows)
    train_ids, train_front, train_back, train_labels = encode_rows(train_rows, char_to_id)
    dev_ids, dev_front, dev_back, dev_labels = encode_rows(dev_rows, char_to_id)
    control_train_ids, control_train_front, control_train_back, control_train_labels = encode_rows(
        deranged_train, char_to_id
    )
    control_dev_ids, control_dev_front, control_dev_back, control_dev_labels = encode_rows(
        deranged_dev, char_to_id
    )
    if not np.array_equal(train_labels, control_train_labels):
        raise AssertionError("derangement changed train labels")
    if not np.array_equal(dev_labels, control_dev_labels):
        raise AssertionError("derangement changed dev labels")

    train_roles = extract_role_summaries(
        model, train_ids, train_front, train_back, args.feature_batch_size, device
    )
    dev_roles = extract_role_summaries(
        model, dev_ids, dev_front, dev_back, args.feature_batch_size, device
    )
    wrong_train_roles = extract_role_summaries(
        model, control_train_ids, control_train_front, control_train_back,
        args.feature_batch_size, device
    )
    wrong_dev_roles = extract_role_summaries(
        model, control_dev_ids, control_dev_front, control_dev_back,
        args.feature_batch_size, device
    )
    train_features = role_features(*train_roles)
    dev_features = role_features(*dev_roles)
    wrong_train_features = role_features(*wrong_train_roles)["role_preserved"]
    wrong_dev_features = role_features(*wrong_dev_roles)["role_preserved"]

    arm_results: dict[str, list[dict[str, Any]]] = {
        "back_only": [], "role_preserved": [],
        "role_collapsed": [], "deranged": [],
    }
    for seed in HEAD_SEEDS:
        for arm in ("back_only", "role_preserved", "role_collapsed"):
            arm_results[arm].append(
                fit_linear_head(
                    train_features[arm], train_labels, dev_features[arm],
                    dev_labels, seed, args.head_steps
                )
            )
        arm_results["deranged"].append(
            fit_linear_head(
                wrong_train_features, train_labels, wrong_dev_features,
                dev_labels, seed, args.head_steps
            )
        )
    model.cpu()
    digest_after = state_digest(model)

    def mean_metric(arm: str, metric: str) -> float:
        return float(np.mean([row[metric] for row in arm_results[arm]]))

    candidate_base_f1 = mean_metric("role_preserved", "macro_f1") - mean_metric(
        "back_only", "macro_f1"
    )
    candidate_collapsed_f1 = mean_metric("role_preserved", "macro_f1") - mean_metric(
        "role_collapsed", "macro_f1"
    )
    candidate_control_f1 = mean_metric("role_preserved", "macro_f1") - mean_metric(
        "deranged", "macro_f1"
    )
    seed_wins = sum(
        candidate["macro_f1"] > base["macro_f1"]
        for candidate, base in zip(
            arm_results["role_preserved"], arm_results["back_only"]
        )
    )
    gates = {
        "checkpoint_sha_exact": checkpoint_sha == EXPECTED_CHECKPOINT_SHA256,
        "parameter_digest_exact": digest_before == digest_after,
        "glim_trainable_parameters_zero": all(
            not parameter.requires_grad for parameter in model.parameters()
        ),
        "derangement_fixed_points_zero": train_shift > 0 and dev_shift > 0,
        "candidate_f1_gain_vs_back_only_ge_002": candidate_base_f1 >= 0.020,
        "candidate_seed_wins_ge_2_of_3": seed_wins >= 2,
        "candidate_f1_gain_vs_role_collapsed_ge_005": candidate_collapsed_f1 >= 0.050,
        "candidate_f1_gain_vs_deranged_ge_005": candidate_control_f1 >= 0.050,
        "candidate_accuracy_nonregression": mean_metric(
            "role_preserved", "accuracy"
        ) >= mean_metric("back_only", "accuracy"),
    }
    integrity_names = (
        "checkpoint_sha_exact", "parameter_digest_exact",
        "glim_trainable_parameters_zero", "derangement_fixed_points_zero",
    )
    integrity = all(gates[name] for name in integrity_names)
    passed = integrity and all(gates.values())
    verdict = (
        "GLIM49B_ROLE_PRESERVED_LATE_RELATION_PASS"
        if passed else
        "GLIM49B_ROLE_PRESERVED_LATE_RELATION_FAIL"
        if integrity else "INVALID"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Frozen GLIM48 local role-relation readout audit only; not language "
            "model integration, full-corpus training, or generation evidence."
        ),
        "provenance": {
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_sha,
            "train_data": str(Path(args.train_data).resolve()),
            "dev_data": str(Path(args.dev_data).resolve()),
        },
        "configuration": {
            "target_length": TARGET_LENGTH,
            "context": BASE_CONTEXT,
            "train_sample": len(train_rows),
            "dev_sample": len(dev_rows),
            "head_seeds": list(HEAD_SEEDS),
            "head_steps": args.head_steps,
            "train_label_counts": dict(Counter(row["label"] for row in train_rows)),
            "dev_label_counts": dict(Counter(row["label"] for row in dev_rows)),
            "train_derangement_shift": train_shift,
            "dev_derangement_shift": dev_shift,
        },
        "relation": {
            "arms": arm_results,
            "mean_macro_f1": {
                arm: mean_metric(arm, "macro_f1") for arm in arm_results
            },
            "mean_accuracy": {
                arm: mean_metric(arm, "accuracy") for arm in arm_results
            },
            "candidate_minus_back_only_macro_f1": candidate_base_f1,
            "candidate_minus_role_collapsed_macro_f1": candidate_collapsed_f1,
            "candidate_minus_deranged_macro_f1": candidate_control_f1,
            "candidate_seed_wins_over_back_only": seed_wins,
        },
        "integrity": {
            "model_digest_before": digest_before,
            "model_digest_after": digest_after,
        },
        "gates": {**gates, "passed": passed},
        "elapsed_seconds": time.time() - started,
    }
    atomic_json_dump(result, Path(args.output))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[VERDICT] {verdict}")


def self_test() -> None:
    rows = [
        {"id": str(i), "front": f"앞{i}", "back": f"뒤{i}", "label": LABELS[i % 3]}
        for i in range(12)
    ]
    sample = stratified_sample(rows, 9, 42)
    assert len(sample) == 9
    deranged, shift = derange_backs(sample)
    assert shift > 0
    assert all(a["back"] != b["back"] for a, b in zip(sample, deranged))
    text, front_start, front_end, back_start = build_long_text(sample[0])
    assert len(text) == TARGET_LENGTH
    assert front_end > front_start
    assert TARGET_LENGTH - back_start == len(sample[0]["back"])
    tiny = RWKVTimeMixing(8, -math.log(2.0) / BASE_CONTEXT)
    x = torch.randn(2, 13, 8)
    y = tiny(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    metrics = classification_metrics(
        np.asarray([0, 1, 2]), np.asarray([0, 1, 2])
    )
    assert metrics == {"accuracy": 1.0, "macro_f1": 1.0}
    print("[SELF-TEST] PASS")


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent
    data_root = root / "한국어 데이터"
    default_corpus = (
        root.parent / "AI경진대회(챔피언)" / "한글AI말평대회"
        / "korean_corpus.txt"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument(
        "--checkpoint", default=str(root / "glim_48_j05_to_clean2g_ep1.pt")
    )
    run_parser.add_argument(
        "--train-data",
        default=str(data_root / "nikluge-2025-문장_간_논리관계판별.train.json"),
    )
    run_parser.add_argument(
        "--dev-data",
        default=str(data_root / "nikluge-2025-문장_간_논리관계판별.dev.json"),
    )
    run_parser.add_argument("--bpc-corpus", default=str(default_corpus))
    run_parser.add_argument(
        "--output", default=str(root / "glim_49b_role_preserved_results.json")
    )
    run_parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    run_parser.add_argument("--feature-batch-size", type=int, default=2)
    run_parser.add_argument("--head-steps", type=int, default=300)
    run_parser.add_argument("--bpc-characters", type=int, default=4_000_000)
    run_parser.add_argument("--bpc-windows", type=int, default=64)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "self-test":
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
