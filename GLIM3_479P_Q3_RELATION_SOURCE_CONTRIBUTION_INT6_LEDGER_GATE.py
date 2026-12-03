#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 479P: target-delayed per-source Q3 contribution ledger."""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_479P_Q3관계_원천기여_int6장부_CARD.md"
OUTPUT = ROOT / "_glim3_479p_local" / "glim3_479p_results.json"
CODE_VERSION = "GLIM3_479P_Q3_RELATION_SOURCE_CONTRIBUTION_INT6_LEDGER_GATE_V1"
PROBE_WINDOWS = 32
HELDOUT_WINDOWS = 32
BUCKETS = 256


def relation_signatures(model, first, diagnostics):
    query, key, _ = model.relation.q3_qkv(first, False)
    owners = diagnostics["relation"].argmax(-1)
    gather = owners.unsqueeze(-1).expand(*owners.shape, G437.HEAD_DIM)
    selected_key = torch.gather(key, 2, gather)
    values = torch.cat((query, selected_key), dim=-1).transpose(1, 2).reshape(
        first.size(0), first.size(1), -1
    )
    integer = torch.round(values * 8.0).to(torch.int64) & 63
    coefficients = torch.arange(1, 2 * integer.size(-1), 2, device=integer.device, dtype=torch.int64)
    signature = (integer * coefficients).sum(-1) % BUCKETS
    lag = torch.arange(first.size(1), device=first.device).view(1, 1, -1) - owners
    lag = lag.float().mean(1).round().to(torch.int64).clamp_min(1)
    lag_bucket = torch.floor(torch.log2(lag.float())).to(torch.int64).clamp(0, 7)
    return signature, lag_bucket, owners


@torch.no_grad()
def collect_events(model, anchor, data, starts, seq_len, device):
    x, y = G437.pack(data["val_ids"], starts, seq_len, device)
    relation_logits, first, _, _, diagnostics = model(x, True, False, True)
    removed_logits = model(x, False, False)
    anchor_logits = anchor(x, False, False)
    signature, lag_bucket, owners = relation_signatures(model, first, diagnostics)
    relation_nll = F.cross_entropy(
        relation_logits.reshape(-1, relation_logits.size(-1)), y.reshape(-1), reduction="none"
    ).view_as(y) / math.log(2.0)
    removed_nll = F.cross_entropy(
        removed_logits.reshape(-1, removed_logits.size(-1)), y.reshape(-1), reduction="none"
    ).view_as(y) / math.log(2.0)
    anchor_nll = F.cross_entropy(
        anchor_logits.reshape(-1, anchor_logits.size(-1)), y.reshape(-1), reduction="none"
    ).view_as(y) / math.log(2.0)
    valid = torch.arange(seq_len, device=device).view(1, -1) > 0
    valid = valid.expand_as(y)
    helpful = relation_nll < removed_nll
    return {
        "signature": signature[valid].cpu(),
        "lag_bucket": lag_bucket[valid].cpu(),
        "helpful": helpful[valid].cpu(),
        "relation_nll": relation_nll[valid].cpu(),
        "removed_nll": removed_nll[valid].cpu(),
        "anchor_nll": anchor_nll[valid].cpu(),
        "relation_prediction": relation_logits.argmax(-1)[valid].cpu(),
        "removed_prediction": removed_logits.argmax(-1)[valid].cpu(),
        "anchor_prediction": anchor_logits.argmax(-1)[valid].cpu(),
        "target": y[valid].cpu(),
        "window_index": torch.arange(y.size(0)).view(-1, 1).expand_as(y)[valid.cpu()].cpu(),
        "owner": owners.transpose(1, 2).reshape(y.size(0), y.size(1), -1)[valid].cpu(),
    }


def build_ledger(keys, labels, size):
    signed = labels.to(torch.int64).mul(2).sub(1)
    ledger = torch.zeros(size, dtype=torch.int64)
    ledger.scatter_add_(0, keys, signed)
    return ledger.clamp(-32, 31)


def balanced_accuracy(prediction, target):
    positive = target
    negative = ~target
    if not bool(positive.any()) or not bool(negative.any()):
        return 0.0
    return float(0.5 * (prediction[positive].float().mean() + (~prediction[negative]).float().mean()))


def comparison(main, other, windows):
    difference = main - other
    per_window = np.asarray([
        float(difference[windows == index].mean()) for index in np.unique(windows)
    ])
    wins = float(np.mean(per_window < 0))
    losses = float(np.mean(per_window > 0))
    return {
        "bpc_improvement": float(-difference.mean()),
        "window_net_win_percentage_points": 100.0 * (wins - losses),
    }


def run(self_test=False):
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise G437.GateError("479P requires CUDA")
    device = torch.device("cuda")
    core = G437.import_file(G437.CORE_PATH, "glim3_479_core")
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    payload = torch.load(G437.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    char2idx = payload["char2idx"]
    idx2char = {index: char for char, index in char2idx.items()}
    frame_table = core.build_frame_table(idx2char)
    train_windows = 4 if self_test else G437.TRAIN_WINDOWS
    probe_windows = 4 if self_test else PROBE_WINDOWS
    heldout_windows = 4 if self_test else HELDOUT_WINDOWS
    seq_len = 8 if self_test else G437.SEQ_LEN
    epochs = 1 if self_test else G437.EPOCHS
    data = G437.load_data(char2idx, train_windows, probe_windows + heldout_windows, seq_len)
    torch.manual_seed(G437.INIT_SEED)
    torch.cuda.manual_seed_all(G437.INIT_SEED)
    original_relation = G437.JointBinaryRelation
    G437.JointBinaryRelation = G460.Q3BitSliceMultiAttention
    try:
        template = G437.JointGLIM(core, frame_table)
        initial = copy.deepcopy(template.state_dict())
        model = G437.make_model(core, frame_table, initial, device)
        anchor = G437.make_model(core, frame_table, initial, device)
        main_training = G437.train_arm("main", model, data, seq_len, epochs, device, started)
        anchor_training = G437.train_arm("anchor", anchor, data, seq_len, epochs, device, started)
        xnor = G460.q3_bitslice_audit(model, data, seq_len, device)
    finally:
        G437.JointBinaryRelation = original_relation
    if self_test:
        result = {"verdict": "GLIM3_479P_SELF_TEST_PASS", "xnor": xnor}
        G437.atomic_json(OUTPUT.with_name("glim3_479p_self_test.json"), result)
        return result

    probe_starts = data["val_starts"][:PROBE_WINDOWS]
    heldout_starts = data["val_starts"][PROBE_WINDOWS:PROBE_WINDOWS + HELDOUT_WINDOWS]
    probe = collect_events(model, anchor, data, probe_starts, seq_len, device)
    heldout = collect_events(model, anchor, data, heldout_starts, seq_len, device)
    native_ledger = build_ledger(probe["signature"], probe["helpful"], BUCKETS)
    rolled_labels = probe["helpful"].view(PROBE_WINDOWS, seq_len - 1).roll(1, 0).reshape(-1)
    control_ledger = build_ledger(probe["signature"], rolled_labels, BUCKETS)
    lag_ledger = build_ledger(probe["lag_bucket"], probe["helpful"], 8)
    native_value = native_ledger[heldout["signature"]]
    control_value = control_ledger[heldout["signature"]]
    lag_value = lag_ledger[heldout["lag_bucket"]]
    common = (native_value != 0) & (control_value != 0) & (lag_value != 0)
    native_prediction = native_value > 0
    control_prediction = control_value > 0
    lag_prediction = lag_value > 0
    target = heldout["helpful"]
    main_nll = torch.where(native_prediction, heldout["relation_nll"], heldout["removed_nll"])
    control_nll = torch.where(control_prediction, heldout["relation_nll"], heldout["removed_nll"])
    windows = heldout["window_index"].numpy()
    comparisons = {
        "control": comparison(main_nll.numpy(), control_nll.numpy(), windows),
        "always_relation": comparison(main_nll.numpy(), heldout["relation_nll"].numpy(), windows),
        "always_removed": comparison(main_nll.numpy(), heldout["removed_nll"].numpy(), windows),
        "clean_anchor": comparison(main_nll.numpy(), heldout["anchor_nll"].numpy(), windows),
    }
    main_pred = torch.where(native_prediction, heldout["relation_prediction"], heldout["removed_prediction"])
    main_accuracy = float((main_pred == heldout["target"]).float().mean())
    other_accuracy = {
        "control": float((torch.where(control_prediction, heldout["relation_prediction"], heldout["removed_prediction"]) == heldout["target"]).float().mean()),
        "always_relation": float((heldout["relation_prediction"] == heldout["target"]).float().mean()),
        "always_removed": float((heldout["removed_prediction"] == heldout["target"]).float().mean()),
        "clean_anchor": float((heldout["anchor_prediction"] == heldout["target"]).float().mean()),
    }
    direct_checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "q3_values_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "helpful_nonconstant": 0.20 <= float(target.float().mean()) <= 0.80,
        "common_ledger_coverage": float(common.float().mean()) >= 0.20,
        "signature_reuse": int(torch.count_nonzero(native_ledger)) >= 16,
        "native_balanced_accuracy": balanced_accuracy(native_prediction[common], target[common]) >= 0.60,
        "beats_control_balanced_accuracy": balanced_accuracy(native_prediction[common], target[common]) - balanced_accuracy(control_prediction[common], target[common]) >= 0.10,
        "beats_lag_balanced_accuracy": balanced_accuracy(native_prediction[common], target[common]) - balanced_accuracy(lag_prediction[common], target[common]) >= 0.10,
        "bpc_gates": all(value["bpc_improvement"] >= 0.01 and value["window_net_win_percentage_points"] >= 10.0 for value in comparisons.values()),
        "accuracy_noninferior": all(main_accuracy >= value for value in other_accuracy.values()),
        "int6_bounds": int(native_ledger.min()) >= -32 and int(native_ledger.max()) <= 31,
        "roll_restore": bool(torch.equal(rolled_labels.view(PROBE_WINDOWS, seq_len - 1).roll(-1, 0).reshape(-1), probe["helpful"])),
        "within_deadline": time.perf_counter() - started <= G437.DEADLINE_SECONDS,
    }
    failures = [name for name, ok in direct_checks.items() if not ok]
    result = {
        "verdict": "GLIM3_479P_DIRECT_PASS_NEEDS_INDEPENDENT_QUALITY" if not failures else "GLIM3_479P_DIRECT_FAIL_CLOSE_SOURCE_CONTRIBUTION_LEDGER",
        "code_version": CODE_VERSION,
        "direct_gate_pass": not failures,
        "direct_gate_failures": failures,
        "training": {"main": main_training, "anchor": anchor_training},
        "xnor": xnor,
        "ledger": {
            "helpful_fraction": float(target.float().mean()),
            "common_coverage": float(common.float().mean()),
            "nonzero_native_buckets": int(torch.count_nonzero(native_ledger)),
            "native_balanced_accuracy": balanced_accuracy(native_prediction[common], target[common]),
            "control_balanced_accuracy": balanced_accuracy(control_prediction[common], target[common]),
            "lag_balanced_accuracy": balanced_accuracy(lag_prediction[common], target[common]),
            "native_min": int(native_ledger.min()),
            "native_max": int(native_ledger.max()),
        },
        "quality_probe": {
            "main_bpc": float(main_nll.mean()),
            "main_accuracy": main_accuracy,
            "other_accuracy": other_accuracy,
            "comparisons": comparisons,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "asset_hashes": {"code": G437.sha256_file(Path(__file__)), "card": G437.sha256_file(CARD)},
        "claim_boundary": "32+32-window direct probe only; no quality improvement claim before 480 independent evaluation",
    }
    G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print("GLIM3_479P_SELF_TEST_PASS" if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
