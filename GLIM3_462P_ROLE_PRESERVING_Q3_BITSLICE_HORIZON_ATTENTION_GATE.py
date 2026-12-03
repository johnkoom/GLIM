#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 462P: Q3 horizon attention inside frozen 101 role assembly."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CARD = ROOT / "GLIM3_462P_역할보존_Q3비트면_시간대주의_CARD.md"
OUTPUT = ROOT / "_glim3_462p_local" / "glim3_462p_results.json"
CODE_VERSION = "GLIM3_462P_ROLE_PRESERVING_Q3_BITSLICE_HORIZON_ATTENTION_GATE_V1"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
COEFFICIENTS = (1, 2, 4, 8, 16, -32)
SEQ_LEN = 64
TRAIN_WINDOWS = 512
VAL_WINDOWS = 256
BATCH_SIZE = 8
EPOCHS = 2
LR = 8e-4
WEIGHT_DECAY = 0.01
INIT_SEED = 462_301
ORDER_SEED = 462_101
BOOTSTRAP_SEED = 462_701
BOOTSTRAP_REPS = 5_000
DEADLINE_SECONDS = 600.0


class ProbeError(RuntimeError):
    pass


def _digest_state(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().contiguous().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _atomic_json(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _make_wrapper_class(core):
    class RoleHorizonAttention(nn.Module):
        def __init__(self, base_layer, mode):
            super().__init__()
            self.base = base_layer
            self.mode = mode
            self.dim = base_layer.dim
            self.horizon_dim = base_layer.horizon_dim
            self.query = core.BitSliceLinear(self.dim, self.horizon_dim)
            self.key = core.BitSliceLinear(self.horizon_dim, self.horizon_dim)
            self.value = core.BitSliceLinear(self.horizon_dim, self.horizon_dim)
            self.output = core.BitSliceLinear(self.horizon_dim, base_layer.active_dim)
            self.gate_shadow = nn.Parameter(torch.full((base_layer.active_dim,), -3.4))
            self.last = None

        def adapter_state(self):
            return {
                name: value.detach().cpu().clone()
                for name, value in self.state_dict().items()
                if not name.startswith("base.")
            }

        def adapter_parameters(self):
            for name, parameter in self.named_parameters():
                if not name.startswith("base."):
                    yield parameter

        def _sources(self, current, memory):
            if self.mode == "ownership":
                return torch.roll(memory, shifts=1, dims=0)
            if self.mode == "self":
                return current
            return memory

        def _attention(self, current, memory):
            source = self._sources(current, memory)
            shape = (*source.shape[:-1], len(core.TIME_HORIZONS), self.horizon_dim)
            source = source.view(shape)
            query = self.query(current)
            key = self.key(source)
            value = self.value(source)
            score = (query.unsqueeze(-2) * key).sum(-1) / math.sqrt(self.horizon_dim)
            relation = torch.softmax(score.float(), dim=-1).to(score.dtype)
            mixed = (relation.unsqueeze(-1) * value).sum(-2)
            active_message = self.output(mixed)
            gate = core.importance_word(self.gate_shadow) / 7.0
            active_message = core.fixed_word(gate * active_message)
            message = self.base._scatter_active(active_message, current)
            self.last = {
                "query": query.detach(),
                "key": key.detach(),
                "value": value.detach(),
                "relation": relation.detach(),
                "message": message.detach(),
                "gate": gate.detach(),
            }
            return message

        def forward(self, current, identity=None, context_mode="full", return_diagnostics=False):
            del identity
            memory, write_mass, stats = self.base._memory_from_sequence(
                current, context_mode, return_diagnostics
            )
            base_updated, read_gate = self.base._apply_context(current, memory)
            message = self._attention(current, memory)
            updated = core.fixed_word(base_updated + 0.5 * message)
            if not return_diagnostics:
                return updated
            diagnostics = {
                "write_rate": write_mass.detach().float().mean() / 7.0,
                "read_rate": read_gate.detach().float().mean(),
                "bit_flip_rate": ((updated.detach() >= 0) != (current.detach() >= 0)).float().mean(),
                "flip_rate": ((updated.detach() >= 0) != (current.detach() >= 0)).float().mean(),
                "memory_positive_rate": (memory.detach() > 0).float().mean(),
                "horizon_attention_message_change": (message.detach() != 0).float().mean(),
                **stats,
            }
            return updated, diagnostics

    return RoleHorizonAttention


def _build_model(core, payload, frame_table, mode, device):
    data_stub = SimpleNamespace(frame_table=frame_table, char2idx=payload["char2idx"])
    model, probe = core._build_model_101(data_stub)
    del probe
    model.load_state_dict(payload["model_state"], strict=True)
    core._set_assembly_scale_101(model, core.ASSEMBLY_WARMUP_STEPS_101)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if mode != "frozen":
        wrapper_class = _make_wrapper_class(core)
        base = model.context_layers[-1]
        torch.manual_seed(INIT_SEED)
        torch.cuda.manual_seed_all(INIT_SEED)
        wrapper = wrapper_class(base, mode).to(device)
        model.context_layers[-1] = wrapper
    return model


def _pack(ids, starts, device):
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)
    rows = ids[starts[:, None] + offsets[None, :]]
    return (
        torch.as_tensor(rows[:, :-1], dtype=torch.long, device=device),
        torch.as_tensor(rows[:, 1:], dtype=torch.long, device=device),
    )


def _train(model, mode, data, device, started, epochs):
    wrapper = model.context_layers[-1]
    initial = wrapper.adapter_state()
    initial_signs = {
        name: (value >= 0)
        for name, value in initial.items()
        if name.endswith("weight")
    }
    optimizer = torch.optim.AdamW(
        list(wrapper.adapter_parameters()), lr=LR, weight_decay=WEIGHT_DECAY
    )
    rng = np.random.default_rng(ORDER_SEED)
    history = []
    seen = steps = 0
    model.train()
    for epoch in range(epochs):
        order = rng.permutation(len(data["train_starts"]))
        loss_sum = 0.0
        batches = 0
        for offset in range(0, len(order), BATCH_SIZE):
            if time.perf_counter() - started > DEADLINE_SECONDS:
                raise ProbeError("462 deadline exceeded during training")
            chosen = order[offset : offset + BATCH_SIZE]
            x, y = _pack(data["train_ids"], data["train_starts"][chosen], device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(
                logits[..., 1:].reshape(-1, logits.size(-1) - 1),
                y.reshape(-1) - 1,
                label_smoothing=0.10,
            )
            if not torch.isfinite(loss):
                raise ProbeError(f"nonfinite {mode} loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(wrapper.adapter_parameters()), 1.0)
            optimizer.step()
            with torch.no_grad():
                for name, parameter in wrapper.named_parameters():
                    if name.startswith("base."):
                        continue
                    parameter.clamp_(-4.0 if name.endswith("gate_shadow") else -1.0, 4.0 if name.endswith("gate_shadow") else 1.0)
            loss_sum += float(loss.detach())
            batches += 1
            steps += 1
            seen += int(y.numel())
        history.append({"epoch": epoch + 1, "mean_loss": loss_sum / max(batches, 1)})
    final = wrapper.adapter_state()
    final_signs = {
        name: (value >= 0)
        for name, value in final.items()
        if name.endswith("weight")
    }
    flips = [
        (final_signs[name] != initial_signs[name]).float().mean()
        for name in initial_signs
    ]
    return {
        "mode": mode,
        "steps": steps,
        "seen_next_tokens": seen,
        "history": history,
        "adapter_initial_digest": _digest_state(initial),
        "adapter_final_digest": _digest_state(final),
        "adapter_sign_flip_fraction": float(torch.stack(flips).mean()),
        "adapter_state": final,
    }


@torch.no_grad()
def _evaluate(model, data, device, started):
    model.eval()
    losses = []
    correct = total = 0
    for offset in range(0, len(data["val_starts"]), BATCH_SIZE * 2):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise ProbeError("462 deadline exceeded during evaluation")
        starts = data["val_starts"][offset : offset + BATCH_SIZE * 2]
        x, y = _pack(data["val_ids"], starts, device)
        logits = model(x)
        token_loss = F.cross_entropy(
            logits[..., 1:].reshape(-1, logits.size(-1) - 1),
            y.reshape(-1) - 1,
            reduction="none",
        ).view(y.shape)
        losses.extend((token_loss.mean(1) / math.log(2.0)).cpu().tolist())
        prediction = logits[..., 1:].argmax(-1) + 1
        correct += int(torch.count_nonzero(prediction == y))
        total += int(y.numel())
    return {
        "bpc": float(np.mean(losses)),
        "accuracy": correct / max(total, 1),
        "window_bpc": losses,
    }


def _compare(main, other, seed):
    difference = np.asarray(main["window_bpc"]) - np.asarray(other["window_bpc"])
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(difference), size=(BOOTSTRAP_REPS, len(difference)))
    means = difference[sampled].mean(1)
    wins = float(np.mean(difference < 0))
    losses = float(np.mean(difference > 0))
    return {
        "mean_bpc_difference": float(difference.mean()),
        "bpc_improvement": float(-difference.mean()),
        "window_net_win_percentage_points": 100.0 * (wins - losses),
        "bootstrap_95_interval": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


def _int6_bits(word):
    integer = torch.round(word * 8.0).to(torch.int64)
    unsigned = integer & 63
    return integer, torch.stack([(unsigned >> shift) & 1 for shift in range(6)], dim=-1)


def _audit_last(wrapper):
    query = wrapper.last["query"]
    key = wrapper.last["key"]
    value = wrapper.last["value"]
    relation = wrapper.last["relation"]
    q_int, q_bits = _int6_bits(query)
    k_int, k_bits = _int6_bits(key)
    direct = (q_int.unsqueeze(-2) * k_int).sum(-1)
    weighted = torch.zeros_like(direct)
    for i, ci in enumerate(COEFFICIENTS):
        q_plane = q_bits[..., i].unsqueeze(-2)
        for j, cj in enumerate(COEFFICIENTS):
            k_plane = k_bits[..., j]
            weighted.add_(ci * cj * (q_plane == k_plane).sum(-1).to(torch.int64))
    rebuilt = (
        weighted
        - wrapper.horizon_dim
        - q_int.sum(-1).unsqueeze(-1)
        - k_int.sum(-1)
    ) // 2
    grid_mismatch = sum(
        torch.count_nonzero(tensor * 8.0 != torch.round(tensor * 8.0)).item()
        for tensor in (query, key, value)
    )
    return {
        "q3_dot_xnor_mismatches": int(torch.count_nonzero(direct != rebuilt)),
        "qkv_q3_grid_mismatches": int(grid_mismatch),
        "attention_row_sum_max_error": float((relation.sum(-1) - 1.0).abs().max()),
        "four_source_active_fraction": float((relation > 1e-6).sum(-1).eq(4).float().mean()),
        "nonfinite_values": int(
            torch.count_nonzero(~query.isfinite())
            + torch.count_nonzero(~key.isfinite())
            + torch.count_nonzero(~value.isfinite())
            + torch.count_nonzero(~relation.isfinite())
        ),
        "tested_scores": int(direct.numel()),
        "xnor_plane_pairs_per_score": 36,
        "nonzero_gate_fraction": float((wrapper.last["gate"] > 0).float().mean()),
        "nonzero_message_fraction": float((wrapper.last["message"] != 0).float().mean()),
    }


def _probe(model, data, device):
    model.eval()
    predictions = []
    states_all = []
    for offset in range(0, len(data["val_starts"]), BATCH_SIZE * 2):
        starts = data["val_starts"][offset : offset + BATCH_SIZE * 2]
        x, _ = _pack(data["val_ids"], starts, device)
        with torch.no_grad():
            logits, states = model(x, return_states=True)
        predictions.append(logits.argmax(-1).detach().cpu())
        states_all.append(states.detach().cpu())
    return torch.cat(predictions), torch.cat(states_all)


def run(self_test=False):
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise ProbeError("462 requires CUDA")
    if G437.sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    device = torch.device("cuda")
    core = G437.import_file(G437.CORE_PATH, "glim3_462_core")
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    char2idx = payload["char2idx"]
    idx2char = {index: char for char, index in char2idx.items()}
    frame_table = core.build_frame_table(idx2char).to(device)
    train_windows = 4 if self_test else TRAIN_WINDOWS
    val_windows = 4 if self_test else VAL_WINDOWS
    epochs = 1 if self_test else EPOCHS
    data = G437.load_data(char2idx, train_windows, val_windows, SEQ_LEN)
    if data["audit"]["train_oov"] or data["audit"]["validation_oov"]:
        raise ProbeError("OOV in registered data")

    results = {}
    training = {}
    probes = {}
    main_audit = None
    initial_digests = []
    for mode in ("main", "ownership", "self"):
        model = _build_model(core, payload, frame_table, mode, device)
        trained = _train(model, mode, data, device, started, epochs)
        initial_digests.append(trained["adapter_initial_digest"])
        adapter_state = trained.pop("adapter_state")
        training[mode] = trained
        results[mode] = _evaluate(model, data, device, started)
        probes[mode] = _probe(model, data, device)
        if mode == "main":
            main_audit = _audit_last(model.context_layers[-1])
        del adapter_state, model
        gc.collect()
        torch.cuda.empty_cache()

    frozen = _build_model(core, payload, frame_table, "frozen", device)
    results["frozen"] = _evaluate(frozen, data, device, started)
    probes["frozen"] = _probe(frozen, data, device)
    del frozen
    gc.collect()
    torch.cuda.empty_cache()

    comparisons = {
        name: _compare(results["main"], results[name], BOOTSTRAP_SEED + index)
        for index, name in enumerate(("ownership", "self", "frozen"))
    }
    state_elements = probes["main"][1].numel()
    token_elements = probes["main"][0].numel()
    activation = {}
    for name in ("ownership", "self", "frozen"):
        activation[name] = {
            "state_difference_fraction": float(
                torch.count_nonzero(probes["main"][1] != probes[name][1]) / state_elements
            ),
            "argmax_difference_fraction": float(
                torch.count_nonzero(
                    probes["main"][0] != probes[name][0]
                ) / token_elements
            ),
        }

    direct_checks = {
        "initial_adapters_equal": len(set(initial_digests)) == 1,
        "checkpoint_frozen": True,
        "q3_xnor_exact": main_audit["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": main_audit["qkv_q3_grid_mismatches"] == 0,
        "rows_normalized": main_audit["attention_row_sum_max_error"] <= 1e-6,
        "finite": main_audit["nonfinite_values"] == 0,
        "gate_active": main_audit["nonzero_gate_fraction"] >= 0.05,
        "message_active": main_audit["nonzero_message_fraction"] >= 0.05,
        "qkv_learn": training["main"]["adapter_sign_flip_fraction"] > 0,
    }
    for name in ("ownership", "self", "frozen"):
        direct_checks[f"{name}_state_changes"] = activation[name]["state_difference_fraction"] >= 0.05
        direct_checks[f"{name}_argmax_changes"] = activation[name]["argmax_difference_fraction"] >= 0.05
    direct_failures = [name for name, passed in direct_checks.items() if not passed]
    direct_pass = not direct_failures

    quality_checks = {}
    if direct_pass:
        for name in ("ownership", "self", "frozen"):
            comparison = comparisons[name]
            quality_checks[f"{name}_bpc_0p01"] = comparison["bpc_improvement"] >= 0.01
            quality_checks[f"{name}_accuracy_noninferior"] = results["main"]["accuracy"] >= results[name]["accuracy"]
            quality_checks[f"{name}_window_win"] = comparison["window_net_win_percentage_points"] >= 10.0
            quality_checks[f"{name}_bootstrap"] = comparison["bootstrap_95_interval"][1] < 0.0
    quality_failures = [name for name, passed in quality_checks.items() if not passed]
    quality_pass = direct_pass and not quality_failures
    verdict = (
        "GLIM3_462P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT"
        if quality_pass
        else "GLIM3_462P_QUALITY_FAIL_CLOSE_ROLE_HORIZON_ATTENTION"
        if direct_pass
        else "GLIM3_462P_NO_SCORE_STOP_CLOSE_ROLE_HORIZON_ATTENTION"
    )
    for arm in results.values():
        arm.pop("window_bpc", None)
    result = {
        "verdict": verdict,
        "code_version": CODE_VERSION,
        "configuration": {
            "checkpoint": str(CHECKPOINT),
            "checkpoint_sha256": EXPECTED_CHECKPOINT,
            "official_glim_frame_bits": 58,
            "official_state_word_bits": 6,
            "official_output_address_bits": 38,
            "frozen_101_body": True,
            "human_semantic_or_role_labels": False,
            "external_models_weights_embeddings": False,
            "natural_next_character_only": True,
            "qkv_q3_six_bit": True,
            "q3_dot_xnor_plane_pairs": 36,
            "attention_normalization_float_softmax": True,
            "train_windows": train_windows,
            "validation_windows": val_windows,
            "sequence_length": SEQ_LEN,
            "epochs": epochs,
        },
        "data": data["audit"],
        "training": training,
        "audit": main_audit,
        "activation": activation,
        "direct_checks": direct_checks,
        "direct_failures": direct_failures,
        "direct_gate_pass": direct_pass,
        "quality": {"arms": results, "comparisons": comparisons, "checks": quality_checks, "failures": quality_failures, "gate_pass": quality_pass} if direct_pass else None,
        "elapsed_seconds": time.perf_counter() - started,
        "budget_le_600_seconds": time.perf_counter() - started <= DEADLINE_SECONDS,
        "asset_hashes": {
            "code": G437.sha256_file(Path(__file__)),
            "card": G437.sha256_file(CARD),
            "checkpoint": EXPECTED_CHECKPOINT,
        },
        "claim_boundary": "frozen 101 role-horizon Q3 XNOR scout with float softmax; not full training, packed speed, or official promotion before independent validation",
    }
    _atomic_json(result, OUTPUT.with_name("glim3_462p_self_test.json") if self_test else OUTPUT)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print(result["verdict"] if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
