#!/usr/bin/env python3
"""Read-only diagnosis of GLIM93's greedy output loop.

This is not a new numbered experiment.  It retrains the registered TRUE arm on
the exact GLIM93 starts and measures where the closed-loop collapse begins.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81
import GLIM_90_TTT_MLP_WEIGHT_STATE_DIRECT as g90
import GLIM_93_HGRN_M2RNN_SERIAL_DIRECT as g93


REGISTERED_TRACE = (
    11.609020177947343,
    9.724560181093118,
    8.839637209690604,
)


def top_counts(ids: torch.Tensor, k: int = 12) -> list[dict]:
    c = Counter(int(v) for v in ids.detach().cpu().reshape(-1).tolist())
    total = sum(c.values())
    return [
        {"id": token, "count": count, "rate": count / max(1, total)}
        for token, count in c.most_common(k)
    ]


def distribution_stats(logits: torch.Tensor) -> dict:
    probs = logits.float().softmax(-1)
    top2 = probs.topk(2, dim=-1)
    entropy = -(probs * probs.clamp_min(1e-30).log()).sum(-1) / math.log(2)
    return {
        "top1_counts": top_counts(top2.indices[..., 0]),
        "top1_probability_mean": float(top2.values[..., 0].mean()),
        "top1_probability_p95": float(torch.quantile(top2.values[..., 0], 0.95)),
        "top1_minus_top2_mean": float((top2.values[..., 0] - top2.values[..., 1]).mean()),
        "entropy_bits_mean": float(entropy.mean()),
    }


@torch.no_grad()
def teacher_diagnostic(model, contract, samples, device) -> dict:
    x, y, rare = g90.make_batch(
        contract["eval_ids"],
        samples["eval_starts"],
        contract["heldout"],
        device,
        False,
    )
    hidden = model.backbone(model.projection(x))
    content = F.linear(hidden, model.head.weight, None)
    logits = content + model.head.bias
    valid = y.ne(-100)
    rare &= valid
    pred = logits.argmax(-1)
    pred_no_bias = content.argmax(-1)
    cosine_logits = F.normalize(hidden.float(), dim=-1) @ F.normalize(
        model.head.weight.detach().float(), dim=-1
    ).T
    pred_cosine = cosine_logits.argmax(-1)
    probs = logits.softmax(-1)

    target_counts = top_counts(y[valid])
    output_counts = top_counts(pred[valid])
    token2_target = float(y[valid].eq(2).float().mean())
    token2_pred = float(pred[valid].eq(2).float().mean())
    token2_probability = float(probs[..., 2][valid].mean())

    bias = model.head.bias.detach().float()
    bias_rank = int((bias > bias[2]).sum()) + 1
    content_mean = content[valid].mean(0)
    content_rank = int((content_mean > content_mean[2]).sum()) + 1
    weight_norm = model.head.weight.detach().float().norm(dim=1)
    weight_rank = int((weight_norm > weight_norm[2]).sum()) + 1

    return {
        "valid_tokens": int(valid.sum()),
        "rare_tokens": int(rare.sum()),
        "target_top_counts": target_counts,
        "prediction_top_counts": output_counts,
        "full_logits": distribution_stats(logits[valid]),
        "bias_removed_logits": distribution_stats(content[valid]),
        "cosine_logits": distribution_stats(cosine_logits[valid]),
        "bias_removal_changed_rate": float(pred[valid].ne(pred_no_bias[valid]).float().mean()),
        "cosine_changed_rate": float(pred[valid].ne(pred_cosine[valid]).float().mean()),
        "teacher_top1_accuracy": float(pred[valid].eq(y[valid]).float().mean()),
        "teacher_top1_accuracy_no_bias": float(pred_no_bias[valid].eq(y[valid]).float().mean()),
        "teacher_top1_accuracy_cosine": float(pred_cosine[valid].eq(y[valid]).float().mean()),
        "token2": {
            "target_rate": token2_target,
            "prediction_rate": token2_pred,
            "mean_probability": token2_probability,
            "head_bias": float(bias[2]),
            "head_bias_rank": bias_rank,
            "mean_content_logit": float(content_mean[2]),
            "mean_content_logit_rank": content_rank,
            "head_weight_norm": float(weight_norm[2]),
            "head_weight_norm_rank": weight_rank,
        },
    }


@torch.no_grad()
def closed_loop(model, contract, samples, device, mode: str) -> dict:
    ids = contract["eval_ids"]
    starts = samples["eval_starts"][:4]
    cur = torch.stack([ids[s : s + 80] for s in starts]).to(device)
    rows = [[] for _ in starts]
    entropies: list[float] = []
    margins: list[float] = []
    pmax: list[float] = []
    hidden_changes: list[float] = []
    previous_hidden = None
    generator = torch.Generator(device=device).manual_seed(93099)

    for _ in range(48):
        hidden = model.backbone(model.projection(cur[:, -128:]))[:, -1]
        logits = model.head(hidden)
        if mode == "bias_removed_greedy":
            logits = logits - model.head.bias
        elif mode == "cosine_greedy":
            logits = F.normalize(hidden.float(), dim=-1) @ F.normalize(
                model.head.weight.detach().float(), dim=-1
            ).T
        probs = logits.float().softmax(-1)
        top2 = probs.topk(2, -1)
        if mode == "sampling":
            nxt = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        else:
            nxt = top2.indices[:, 0]
        entropy = -(probs * probs.clamp_min(1e-30).log()).sum(-1) / math.log(2)
        entropies.extend(entropy.tolist())
        pmax.extend(top2.values[:, 0].tolist())
        margins.extend((top2.values[:, 0] - top2.values[:, 1]).tolist())
        if previous_hidden is not None:
            hidden_changes.extend((hidden - previous_hidden).norm(dim=-1).tolist())
        previous_hidden = hidden
        cur = torch.cat((cur, nxt[:, None]), 1)
        for i, v in enumerate(nxt.tolist()):
            rows[i].append(v)

    return {
        "mode": mode,
        "metrics": g90.sequence_metrics(rows),
        "top_counts": top_counts(torch.tensor(rows)),
        "token2_rate": sum(v == 2 for row in rows for v in row) / (len(rows) * 48),
        "mean_entropy_bits": float(np.mean(entropies)),
        "mean_top1_probability": float(np.mean(pmax)),
        "mean_top1_margin": float(np.mean(margins)),
        "mean_hidden_step_l2": float(np.mean(hidden_changes)),
        "rows": rows,
    }


@torch.no_grad()
def exposure_gap(model, contract, samples, device) -> dict:
    ids = contract["eval_ids"]
    starts = samples["eval_starts"][:4]
    prompt = torch.stack([ids[s : s + 80] for s in starts]).to(device)
    true_next = torch.tensor([int(ids[s + 80]) for s in starts], device=device)
    true_after = torch.tensor([int(ids[s + 81]) for s in starts], device=device)
    first_logits = model(prompt)[:, -1]
    predicted = first_logits.argmax(-1)
    teacher_cur = torch.cat((prompt, true_next[:, None]), 1)
    self_cur = torch.cat((prompt, predicted[:, None]), 1)
    teacher_logits = model(teacher_cur)[:, -1]
    self_logits = model(self_cur)[:, -1]
    teacher_nll = F.cross_entropy(teacher_logits, true_after, reduction="none")
    self_nll = F.cross_entropy(self_logits, true_after, reduction="none")
    return {
        "first_prediction_correct_rate": float(predicted.eq(true_next).float().mean()),
        "first_prediction_ids": predicted.tolist(),
        "true_next_ids": true_next.tolist(),
        "teacher_path_second_nll_bits": (teacher_nll / math.log(2)).tolist(),
        "self_path_second_nll_bits": (self_nll / math.log(2)).tolist(),
        "self_minus_teacher_second_nll_bits_mean": float(
            (self_nll - teacher_nll).mean() / math.log(2)
        ),
        "second_logit_changed_rate": float(
            ((teacher_logits - self_logits).abs().amax(-1) > 1e-5).float().mean()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt")
    )
    parser.add_argument("--output", type=Path, default=Path("GLIM93_OUTPUT_LOOP_DIAGNOSTIC.json"))
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    started = time.perf_counter()
    contract = g81.load_contract(args.data, args.checkpoint)
    samples = g90.sample_contract(contract)
    shuffled, _, _ = g93.base.make_frequency_matched_shuffle(
        contract["table"], contract["train_ids"], contract["vocab_chars"], g93.SEED + 91
    )
    models = g93.build(contract["table"], shuffled, g93.SEED)
    model = models[g93.TRUE].to(device)
    training = g93.train(
        model,
        g93.TRUE,
        contract["train_ids"],
        samples["train_starts"],
        contract["heldout"],
        device,
    )
    trace_match = max(
        abs(a - b) for a, b in zip(training["loss_bpc_trace"], REGISTERED_TRACE)
    )

    result = {
        "diagnostic": "GLIM93_OUTPUT_LOOP",
        "registered_training_trace_max_abs_error": trace_match,
        "registered_training_trace_exact_enough": trace_match < 1e-6,
        "training": training,
        "teacher_forced": teacher_diagnostic(model, contract, samples, device),
        "closed_loop": {
            mode: closed_loop(model, contract, samples, device, mode)
            for mode in ("greedy", "bias_removed_greedy", "cosine_greedy", "sampling")
        },
        "one_step_exposure_gap": exposure_gap(model, contract, samples, device),
        "cost": {
            "raw_source_union_characters": samples["raw_union"],
            "optimizer_steps": 3,
            "wall_seconds": time.perf_counter() - started,
            "external_pretrained_calls": 0,
            "new_training_source_positions": 0,
        },
    }
    g93.atomic(args.output, result)
    print(json.dumps({"output": str(args.output), "trace_error": trace_match}, ensure_ascii=False))


if __name__ == "__main__":
    main()
