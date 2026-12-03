#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 471S: direct scout for a persistent Q3 code across contiguous natural windows."""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_471S_연속창자기일관_Q3느린상태_직접정찰카드.md"
OUTPUT = ROOT / "_glim3_471s_local" / "glim3_471s_results.json"
CODE_VERSION = "GLIM3_471S_CONTIGUOUS_WINDOW_Q3_SLOW_STATE_SCOUT_V1"
SLOW_BITS = 32
PAIR_BATCH = 16
PAIR_EPOCHS = 4
RELATION_TRAIN_WINDOWS = 512
TRAIN_PAIRS = 512
DIRECT_WINDOWS = 32


class SlowCode(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        self.shadow = nn.Parameter(torch.empty(SLOW_BITS, G437.DIM))
        nn.init.uniform_(self.shadow, -1.0 / math.sqrt(G437.DIM), 1.0 / math.sqrt(G437.DIM))

    def forward(self, pooled_relation):
        projected = F.linear(
            self.core.fixed_word(pooled_relation), self.core.hard_sign(self.shadow)
        ) / self.core.power_of_two_divisor(G437.DIM)
        return self.core.hard_sign(projected)


@torch.no_grad()
def pooled_relation_features(model, ids, starts, seq_len, device):
    chunks = []
    for offset in range(0, len(starts), G437.BATCH_SIZE):
        batch_starts = starts[offset : offset + G437.BATCH_SIZE]
        x, _ = G437.pack(ids, batch_starts, seq_len, device)
        first = model.base.context_layers[0](
            model.base.encode_ids(x), context_mode="full"
        )
        _, diagnostics = model.relation(first, False)
        chunks.append(model.core.fixed_word(diagnostics["relation_word"].mean(1)))
    return torch.cat(chunks, dim=0)


def train_slow_code(arm, model, features, epochs, pair_batch, device, started):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=G437.LR, weight_decay=G437.WEIGHT_DECAY
    )
    blocks = len(features[:-1]) // pair_batch
    block_rng = np.random.default_rng(G437.ORDER_SEED + 471)
    history = []
    steps = pairs_seen = 0
    target_count_error = 0
    for epoch in range(epochs):
        order = block_rng.permutation(blocks)
        loss_sum = 0.0
        for block in order:
            if time.perf_counter() - started > G437.DEADLINE_SECONDS:
                raise G437.GateError(f"deadline exceeded while training slow code {arm}")
            begin = int(block) * pair_batch
            indices = torch.arange(begin, begin + pair_batch, device=device)
            left = model(features.index_select(0, indices))
            right = model(features.index_select(0, indices + 1))
            score = torch.matmul(left, right.transpose(0, 1)) / math.sqrt(SLOW_BITS)
            target = torch.arange(pair_batch, device=device)
            if arm == "control":
                target = torch.roll(target, shifts=-1, dims=0)
            target_count_error += abs(int(torch.unique(target).numel()) - pair_batch)
            loss = F.cross_entropy(score, target)
            if not torch.isfinite(loss):
                raise G437.GateError(f"nonfinite slow-code loss in {arm}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                model.shadow.clamp_(-1.0, 1.0)
            loss_sum += float(loss.detach())
            steps += 1
            pairs_seen += pair_batch
        history.append({
            "epoch": epoch + 1,
            "mean_info_nce": loss_sum / max(blocks, 1),
        })
    return {
        "steps": steps,
        "pairs_seen": pairs_seen,
        "target_count_error": target_count_error,
        "nonfinite_parameters": int(torch.count_nonzero(~model.shadow.detach().isfinite())),
        "history": history,
    }


def xnor_errors(left, right):
    direct = torch.matmul(left, right.transpose(0, 1)).round().to(torch.int64)
    matches = (left.unsqueeze(1) == right.unsqueeze(0)).sum(-1).to(torch.int64)
    rebuilt = 2 * matches - SLOW_BITS
    return int(torch.count_nonzero(direct != rebuilt)), direct


@torch.no_grad()
def direct_audit(main, control, features0, features1, features2, core):
    codes = {}
    for arm, encoder in (("main", main), ("control", control)):
        z0 = encoder(features0)
        z1 = encoder(features1)
        z2 = encoder(features2)
        accumulator0 = core.fixed_word(z0)
        state0 = core.hard_sign(accumulator0)
        accumulator1 = core.fixed_word(accumulator0 + z1)
        state1 = core.hard_sign(accumulator1)
        accumulator2 = core.fixed_word(accumulator1 + z2)
        state2 = core.hard_sign(accumulator2)
        errors, score = xnor_errors(state1, z2)
        diagonal = score.diagonal()
        rolled = score[torch.arange(len(score), device=score.device), (torch.arange(len(score), device=score.device) + 1) % len(score)]
        codes[arm] = {
            "z0": z0,
            "z1": z1,
            "z2": z2,
            "state0": state0,
            "state1": state1,
            "state2": state2,
            "xnor_errors": errors,
            "pair_win_fraction": float((diagonal > rolled).float().mean()),
            "pair_tie_fraction": float((diagonal == rolled).float().mean()),
            "top1_retrieval_accuracy": float((score.argmax(-1) == torch.arange(len(score), device=score.device)).float().mean()),
            "code_positive_fraction": float(torch.cat((z0, z1, z2)).gt(0).float().mean()),
            "state_positive_fraction": float(torch.cat((state0, state1, state2)).gt(0).float().mean()),
            "state_persistence_fraction": float((state1 == state0).float().mean()),
            "state_update_fraction": float((state1 != state0).float().mean()),
            "two_window_memory_fraction": float((state2 == state0).float().mean()),
            "unique_codes": int(torch.unique(torch.cat((z0, z1, z2)), dim=0).size(0)),
            "tested_codes": int(3 * len(z0)),
        }
    main_metrics = codes["main"]
    control_metrics = codes["control"]
    return {
        "main": {key: value for key, value in main_metrics.items() if not torch.is_tensor(value)},
        "control": {key: value for key, value in control_metrics.items() if not torch.is_tensor(value)},
        "main_control_pair_win_advantage": (
            main_metrics["pair_win_fraction"] - control_metrics["pair_win_fraction"]
        ),
        "main_control_top1_advantage": (
            main_metrics["top1_retrieval_accuracy"] - control_metrics["top1_retrieval_accuracy"]
        ),
        "nonbinary_code_values": int(sum(
            torch.count_nonzero((tensor != -1) & (tensor != 1))
            for arm in codes.values()
            for tensor in (arm["z0"], arm["z1"], arm["z2"], arm["state0"], arm["state1"], arm["state2"])
        )),
    }


def run(self_test):
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise G437.GateError("471S requires CUDA")
    if G437.sha256_file(G437.CHECKPOINT) != G437.EXPECTED_CHECKPOINT:
        raise G437.GateError("checkpoint hash mismatch")
    if not G437.CORPUS.exists():
        raise G437.GateError(f"missing corpus: {G437.CORPUS}")
    device = torch.device("cuda")
    core = G437.import_file(G437.CORE_PATH, "glim3_471s_core")
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    payload = torch.load(G437.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    char2idx = payload["char2idx"]
    idx2char = {index: char for char, index in char2idx.items()}
    frame_table = core.build_frame_table(idx2char)
    if tuple(frame_table.shape) != (2561, 58):
        raise G437.GateError("unexpected frame table")

    seq_len = 8 if self_test else G437.SEQ_LEN
    relation_windows = 4 if self_test else RELATION_TRAIN_WINDOWS
    train_pairs = 16 if self_test else TRAIN_PAIRS
    direct_windows = 4 if self_test else DIRECT_WINDOWS
    pair_epochs = 1 if self_test else PAIR_EPOCHS
    relation_epochs = 1 if self_test else G437.EPOCHS
    batch_size_pairs = 4 if self_test else PAIR_BATCH
    try:
        data = G437.load_data(
            char2idx,
            max(relation_windows, train_pairs + 1),
            direct_windows,
            seq_len,
        )
        if data["audit"]["train_oov"] or data["audit"]["validation_oov"]:
            raise G437.GateError("OOV found in registered regions")
        relation_data = dict(data)
        relation_data["train_starts"] = np.asarray(
            data["train_starts"][:relation_windows], dtype=np.int64
        )

        torch.manual_seed(G437.INIT_SEED)
        torch.cuda.manual_seed_all(G437.INIT_SEED)
        original_relation = G437.JointBinaryRelation
        try:
            G437.JointBinaryRelation = G460.Q3BitSliceMultiAttention
            relation_model = G437.JointGLIM(core, frame_table).to(device)
        finally:
            G437.JointBinaryRelation = original_relation
        relation_training = G437.train_arm(
            "main", relation_model, relation_data, seq_len, relation_epochs, device, started
        )
        relation_xnor = G460.q3_bitslice_audit(
            relation_model, relation_data, seq_len, device
        )
        relation_model.eval()

        feature_starts = np.asarray(data["train_starts"][: train_pairs + 1], dtype=np.int64)
        train_features = pooled_relation_features(
            relation_model, data["train_ids"], feature_starts, seq_len, device
        )
        torch.manual_seed(G437.INIT_SEED + 471)
        torch.cuda.manual_seed_all(G437.INIT_SEED + 471)
        template = SlowCode(core).to(device)
        initial = copy.deepcopy(template.state_dict())
        main = SlowCode(core).to(device)
        control = SlowCode(core).to(device)
        main.load_state_dict(initial)
        control.load_state_dict(initial)
        del template
        main_training = train_slow_code(
            "main", main, train_features, pair_epochs, batch_size_pairs, device, started
        )
        control_training = train_slow_code(
            "control", control, train_features, pair_epochs, batch_size_pairs, device, started
        )

        eligible = np.asarray(data["val_starts"], dtype=np.int64)
        eligible = eligible[eligible + 2 * (seq_len + 1) <= len(data["val_ids"]) - seq_len]
        eligible = eligible[:direct_windows]
        if len(eligible) != direct_windows:
            raise G437.GateError("insufficient direct contiguous windows")
        features0 = pooled_relation_features(
            relation_model, data["val_ids"], eligible, seq_len, device
        )
        features1 = pooled_relation_features(
            relation_model, data["val_ids"], eligible + (seq_len + 1), seq_len, device
        )
        features2 = pooled_relation_features(
            relation_model, data["val_ids"], eligible + 2 * (seq_len + 1), seq_len, device
        )
        direct = direct_audit(main.eval(), control.eval(), features0, features1, features2, core)
    finally:
        pass

    elapsed = time.perf_counter() - started
    checks = {
        "q3_xnor_exact": relation_xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": relation_xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": relation_xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": relation_xnor["attention_row_sum_max_error"] <= 1e-6,
        "slow_xnor_exact": direct["main"]["xnor_errors"] == 0 and direct["control"]["xnor_errors"] == 0,
        "slow_code_binary": direct["nonbinary_code_values"] == 0,
        "code_not_collapsed": 0.20 <= direct["main"]["code_positive_fraction"] <= 0.80,
        "state_not_collapsed": 0.20 <= direct["main"]["state_positive_fraction"] <= 0.80,
        "state_persists": direct["main"]["state_persistence_fraction"] >= 0.20,
        "state_updates": direct["main"]["state_update_fraction"] >= 0.20,
        "two_window_memory": direct["main"]["two_window_memory_fraction"] >= 0.20,
        "true_state_pair_wins": direct["main"]["pair_win_fraction"] >= 0.70,
        "matched_pair_advantage": direct["main_control_pair_win_advantage"] >= 0.20,
        "matched_top1_advantage": direct["main_control_top1_advantage"] >= 0.20,
        "codes_reused_not_unique": 1 < direct["main"]["unique_codes"] < direct["main"]["tested_codes"],
        "target_counts_exact": main_training["target_count_error"] == 0 and control_training["target_count_error"] == 0,
        "same_pair_exposure": main_training["pairs_seen"] == control_training["pairs_seen"],
        "finite": (
            relation_training["nonfinite_parameters"] == 0
            and main_training["nonfinite_parameters"] == 0
            and control_training["nonfinite_parameters"] == 0
        ),
        "within_budget": elapsed <= G437.DEADLINE_SECONDS,
    }
    if self_test:
        verdict = "GLIM3_471S_SELF_TEST_PASS" if (
            checks["q3_xnor_exact"] and checks["slow_xnor_exact"] and checks["slow_code_binary"] and checks["finite"]
        ) else "GLIM3_471S_SELF_TEST_FAIL"
    else:
        verdict = (
            "GLIM3_471S_DIRECT_PASS_BUILD_471P"
            if all(checks.values())
            else "GLIM3_471S_DIRECT_FAIL_CLOSE_CONTIGUOUS_SLOW_STATE"
        )
    result = {
        "verdict": verdict,
        "code_version": CODE_VERSION,
        "configuration": {
            "audit_grade": 0,
            "quality_function_calls": 0,
            "sequence_length": seq_len,
            "relation_train_windows": relation_windows,
            "train_pairs": train_pairs,
            "pair_epochs": pair_epochs,
            "slow_bits": SLOW_BITS,
            "contiguous_window_observation": True,
            "human_semantic_labels": False,
            "external_models_weights_embeddings": False,
            "future_visible_at_inference": False,
        },
        "data": data["audit"],
        "relation_training": relation_training,
        "relation_xnor": relation_xnor,
        "slow_training": {"main": main_training, "control": control_training},
        "direct": direct,
        "direct_checks": checks,
        "direct_failures": [name for name, passed in checks.items() if not passed],
        "elapsed_seconds": elapsed,
        "asset_hashes": {
            "checkpoint": G437.sha256_file(G437.CHECKPOINT),
            "core": G437.sha256_file(G437.CORE_PATH),
            "code": G437.sha256_file(Path(__file__)),
            "card": G437.sha256_file(CARD),
        },
        "claim_boundary": (
            "grade-0 same-origin contiguous-window slow-code direct scout only; no BPC, "
            "official 101, packed speed, no-BP, document semantics, or quality claim"
        ),
    }
    G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print(result["verdict"] if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
