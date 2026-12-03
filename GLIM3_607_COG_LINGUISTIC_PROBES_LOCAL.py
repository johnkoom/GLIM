#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Frozen GLIM3-101 probes for cognitive and Korean-linguistic signals."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim


CODE_VERSION = "GLIM3_607_COG_LINGUISTIC_FROZEN101_PROBES_V1"
SEED = 607_101
TRAIN_END = 45_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256

NOMINATIVE = ("이 ", "가 ", "은 ", "는 ")
ACCUSATIVE = ("을 ", "를 ")
DATIVE = ("에게 ", "한테 ", "께 ")
LOCATIVE = ("에서 ", "으로 ")
PREDICATE_ENDINGS = (
    "다 ", "다. ", "다\n", "요 ", "요. ", "요\n",
    "했다", "된다", "있다", "없다", "이다", "였다",
)


def load_model(checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model_state"]
    char2idx = payload["char2idx"]
    data = SimpleNamespace(
        frame_table=state["frame_table"].detach().float(),
        char2idx=char2idx,
    )
    model, probe = glim._build_model_101(data)
    del probe
    model.load_state_dict(state, strict=True)
    glim._set_assembly_scale_101(model, glim.ASSEMBLY_WARMUP_STEPS_101)
    model.eval()
    return model, char2idx


def read_ids(corpus, char2idx):
    required = VAL_END + SEQ_LEN + 1
    with open(corpus, "r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,}")
    ids = np.fromiter(
        (char2idx.get(ch, 0) for ch in text), dtype=np.int32, count=len(text)
    )
    return text, ids


def make_batch(ids, starts):
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)
    seq = ids[starts[:, None] + offsets[None, :]]
    x = torch.as_tensor(seq[:, :-1], device=glim.DEVICE, dtype=torch.long)
    y = torch.as_tensor(seq[:, 1:], device=glim.DEVICE, dtype=torch.long)
    return x, y


def ending_at(text, position, endings):
    left = text[max(0, position - 4) : position + 1]
    return any(left.endswith(item) for item in endings)


def cue_type_at(text, position):
    for label, endings in (
        ("NOM", NOMINATIVE),
        ("ACC", ACCUSATIVE),
        ("DAT", DATIVE),
        ("LOC", LOCATIVE),
    ):
        if ending_at(text, position, endings):
            return label
    return None


def predicate_at(text, position):
    return ending_at(text, position, PREDICATE_ENDINGS)


@torch.inference_mode()
def collect(model, text, ids, starts, batch_size):
    rows = []
    for left in range(0, len(starts), batch_size):
        active = starts[left : left + batch_size]
        x, y = make_batch(ids, active)
        with glim.autocast_ctx():
            logits, states = model(x, return_states=True)
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            y.reshape(-1), reduction="none",
        ).reshape_as(y)
        top2 = torch.topk(logits.float(), 2, dim=-1).values
        margin = top2[..., 0] - top2[..., 1]
        state_bits = (states >= 0).to(torch.uint8)
        flips = torch.zeros_like(ce)
        flips[:, 1:] = (state_bits[:, 1:] != state_bits[:, :-1]).float().mean(-1)
        for row, start in enumerate(active.tolist()):
            # Align surprise with the character that was just observed. The
            # logit at pos-1 predicts x[pos], while state[pos] includes x[pos].
            for pos in range(1, SEQ_LEN):
                absolute = start + pos
                rows.append((
                    float(ce[row, pos - 1]),
                    float(margin[row, pos - 1]),
                    float(flips[row, pos]),
                    cue_type_at(text, absolute),
                    predicate_at(text, absolute),
                    absolute,
                ))
    return rows


def auc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if not positives or not negatives:
        return math.nan
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    begin = 0
    while begin < len(scores):
        end = begin + 1
        while end < len(scores) and scores[order[end]] == scores[order[begin]]:
            end += 1
        ranks[order[begin:end]] = (begin + 1 + end) / 2.0
        begin = end
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) /
                 (positives * negatives))


def event_boundary_probe(rows):
    labels = np.asarray([row[4] for row in rows], dtype=bool)
    error_auc = auc([row[0] for row in rows], labels)
    uncertainty_auc = auc([-row[1] for row in rows], labels)
    flip_auc = auc([row[2] for row in rows], labels)
    return {
        "positives": int(labels.sum()),
        "tokens": len(rows),
        "prediction_error_auc": error_auc,
        "uncertainty_auc": uncertainty_auc,
        "state_flip_auc": flip_auc,
        "best_auc": max(error_auc, uncertainty_auc, flip_auc),
    }


def cue_maintenance_probe(rows, horizons=(8, 16, 32, 64)):
    by_horizon = {}
    for horizon in horizons:
        last_cue = {}
        selected = []
        labels = []
        for ce, margin, flip, cue, predicate, absolute in rows:
            if cue is not None:
                last_cue[cue] = (absolute, ce, margin, flip)
            if not predicate:
                continue
            recent = [
                item for item in last_cue.values()
                if 0 < absolute - item[0] <= horizon
            ]
            if not recent:
                continue
            nearest = max(recent, key=lambda item: item[0])
            distance = absolute - nearest[0]
            selected.append((ce, margin, flip, distance))
            labels.append(len(recent) >= 2)
        if not selected:
            continue
        labels_array = np.asarray(labels, dtype=bool)
        by_horizon[str(horizon)] = {
            "events": len(selected),
            "multi_cue_events": int(labels_array.sum()),
            "error_auc_multi_cue": auc([row[0] for row in selected], labels_array),
            "uncertainty_auc_multi_cue": auc([-row[1] for row in selected], labels_array),
            "flip_auc_multi_cue": auc([row[2] for row in selected], labels_array),
            "mean_distance": float(np.mean([row[3] for row in selected])),
        }
    finite_scores = [
        score
        for item in by_horizon.values()
        for score in (
            item["error_auc_multi_cue"],
            item["uncertainty_auc_multi_cue"],
            item["flip_auc_multi_cue"],
        )
        if math.isfinite(score)
    ]
    best = max(finite_scores, default=math.nan)
    return {"horizons": by_horizon, "best_auc": best}


def state_completion_probe(model, ids, starts, horizons=(4, 8, 16, 32, 64), batch_size=8):
    totals = {h: {"same": 0.0, "shuffled": 0.0, "count": 0} for h in horizons}
    generator = torch.Generator(device=glim.DEVICE).manual_seed(SEED + 99)
    with torch.inference_mode():
        for left in range(0, len(starts), batch_size):
            x, _ = make_batch(ids, starts[left : left + batch_size])
            with glim.autocast_ctx():
                _, states = model(x, return_states=True)
            bits = torch.where(states >= 0, 1.0, -1.0)
            for horizon in horizons:
                current = bits[:, horizon:]
                past = bits[:, :-horizon]
                similarity = (current * past).mean(-1)
                permutation = torch.randperm(past.size(1), generator=generator, device=glim.DEVICE)
                shuffled = (current * past[:, permutation]).mean(-1)
                item = totals[horizon]
                item["same"] += float(similarity.sum())
                item["shuffled"] += float(shuffled.sum())
                item["count"] += int(similarity.numel())
    results = {}
    for horizon, item in totals.items():
        same = item["same"] / max(item["count"], 1)
        shuffled = item["shuffled"] / max(item["count"], 1)
        results[str(horizon)] = {
            "same_lag_similarity": same,
            "position_shuffled_similarity": shuffled,
            "excess": same - shuffled,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", default="GLIM3_607_COG_LINGUISTIC_PROBES.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("[607] CUDA absent; CPU is valid but slower")
    model, char2idx = load_model(args.checkpoint)
    text, ids = read_ids(args.corpus, char2idx)
    starts = np.linspace(
        VAL_START, VAL_END - SEQ_LEN - 1,
        num=args.windows, dtype=np.int64,
    )
    rows = collect(model, text, ids, starts, args.batch_size)
    boundary = event_boundary_probe(rows)
    maintenance = cue_maintenance_probe(rows)
    completion = state_completion_probe(model, ids, starts, batch_size=args.batch_size)
    gates = {
        "event_signal_auc_ge_060": boundary["best_auc"] >= 0.60,
        "cue_load_signal_auc_ge_060": maintenance["best_auc"] >= 0.60,
        # Descriptive only: local state autocorrelation is not enough to
        # authorize another architecture by itself.
        "temporal_excess_ge_002": False,
    }
    result = {
        "code_version": CODE_VERSION,
        "windows": args.windows,
        "event_boundary": boundary,
        "cue_maintenance": maintenance,
        "temporal_completion": completion,
        "gates": gates,
        "verdict": (
            "GLIM3_607_FROZEN_SIGNAL_FOUND"
            if any(gates.values()) else "GLIM3_607_NO_FROZEN_SIGNAL"
        ),
        "claim_boundary": (
            "Frozen-101 observational probe only. It authorizes a learning experiment; "
            "it is not BPC, generation, causality, or semantic-understanding evidence."
        ),
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[607-EVENT] " + json.dumps(boundary, ensure_ascii=False))
    print("[607-CUE] " + json.dumps(maintenance, ensure_ascii=False))
    print("[607-TEMPORAL] " + json.dumps(completion, ensure_ascii=False))
    print(f"[607-VERDICT] {result['verdict']} gates={gates}")
    print(f"[607-SAVE] {output}")


if __name__ == "__main__":
    main()
