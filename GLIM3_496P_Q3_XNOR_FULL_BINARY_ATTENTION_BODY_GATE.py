#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 496P: replace the context body with Q3/XNOR hard attention."""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent


def import_file(path: Path, name: str) -> Any:
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G493 = import_file(ROOT / "GLIM3_493P_Q3_XNOR_NATIVE_RELATION_MEMORY_GATE.py", "glim3_496_g493")
CARD = ROOT / "GLIM3_496P_Q3_XNOR_완전이진주의몸통_CARD.md"
OUTPUT = ROOT / "_glim3_496p_local" / "glim3_496p_results.json"
CODE_VERSION = "GLIM3_496P_FULL_BINARY_ATTENTION_BODY_V1"
HEADS = 4
HEAD_DIM = 16
LAYERS = 2
EXPANSION = 2


class HardOneHotSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, soft: torch.Tensor) -> torch.Tensor:
        index = soft.argmax(dim=-1, keepdim=True)
        return torch.zeros_like(soft).scatter_(-1, index, 1.0)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        return (gradient,)


class BinaryAttentionBlock(nn.Module):
    def __init__(self, core: Any) -> None:
        super().__init__()
        self.core = core
        bound = 1.0 / math.sqrt(G493.DIM)
        self.query_shadow = nn.Parameter(torch.empty(G493.DIM, G493.DIM))
        self.key_shadow = nn.Parameter(torch.empty(G493.DIM, G493.DIM))
        self.value_shadow = nn.Parameter(torch.empty(G493.DIM, G493.DIM))
        nn.init.uniform_(self.query_shadow, -bound, bound)
        nn.init.uniform_(self.key_shadow, -bound, bound)
        nn.init.uniform_(self.value_shadow, -bound, bound)
        self.output = core.BitSliceLinear(G493.DIM, G493.DIM)
        self.ff_up = core.BitSliceLinear(G493.DIM, EXPANSION * G493.DIM)
        self.ff_down = core.BitSliceLinear(EXPANSION * G493.DIM, G493.DIM)

    def _project(self, states: torch.Tensor, shadow: torch.Tensor) -> torch.Tensor:
        weight = self.core.hard_sign(shadow)
        word = self.core.fixed_word(states)
        projected = F.linear(word, weight) / self.core.power_of_two_divisor(G493.DIM)
        projected = self.core.fixed_word(projected)
        shape = (states.size(0), states.size(1), HEADS, HEAD_DIM)
        return projected.view(shape).transpose(1, 2)

    def forward(self, states: torch.Tensor, owner_roll: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        source = torch.roll(states, shifts=1, dims=0) if owner_roll else states
        query = self._project(states, self.query_shadow)
        key = self._project(source, self.key_shadow)
        value = self._project(source, self.value_shadow)
        score = torch.matmul(query.float(), key.transpose(-2, -1).float()) / math.sqrt(HEAD_DIM)
        length = states.size(1)
        allowed = torch.tril(
            torch.ones(length, length, dtype=torch.bool, device=states.device), diagonal=0
        )
        soft = torch.softmax(score.masked_fill(~allowed.view(1, 1, length, length), -1e4), dim=-1)
        hard = HardOneHotSTE.apply(soft)
        mixed = torch.matmul(hard, value.float()).transpose(1, 2).reshape(
            states.size(0), length, G493.DIM
        )
        attended = self.output(mixed)
        middle = self.core.fixed_word(states + 0.5 * attended)
        feed = self.ff_down(self.ff_up(middle))
        updated = self.core.fixed_word(middle + 0.5 * feed)
        return updated, {
            "query": query,
            "key": key,
            "value": value,
            "soft": soft,
            "hard": hard,
        }


class BinaryAttentionLM(nn.Module):
    def __init__(self, core: Any, frame_table: torch.Tensor) -> None:
        super().__init__()
        self.core = core
        self.base = core.GLIMBitWordLM(frame_table, dim=G493.DIM, n_layers=0)
        self.blocks = nn.ModuleList(BinaryAttentionBlock(core) for _ in range(LAYERS))

    def forward(self, token_ids: torch.Tensor, owner_roll: bool = False, return_internal: bool = False) -> Any:
        states = self.base.encode_ids(token_ids)
        block_states: list[torch.Tensor] = []
        diagnostics: list[dict[str, torch.Tensor]] = []
        for block in self.blocks:
            states, diag = block(states, owner_roll)
            block_states.append(states)
            diagnostics.append(diag)
        logits = self.base.score_states(states)
        if return_internal:
            return logits, block_states, diagnostics
        return logits


def make_attention(core: Any, frame_table: torch.Tensor, state: dict[str, torch.Tensor], device: torch.device) -> BinaryAttentionLM:
    torch.manual_seed(G493.INIT_SEED)
    torch.cuda.manual_seed_all(G493.INIT_SEED)
    model = BinaryAttentionLM(core, frame_table).to(device)
    model.load_state_dict(state, strict=True)
    return model


def common_io_digest(model: Any) -> str:
    base = model.base if hasattr(model, "base") else model
    state = {
        name: value
        for name, value in base.state_dict().items()
        if not name.startswith("context_layers.")
    }
    return G493.tensor_digest(state)


def attention_signs(model: BinaryAttentionLM) -> torch.Tensor:
    values: list[torch.Tensor] = []
    for block in model.blocks:
        for parameter in (
            block.query_shadow,
            block.key_shadow,
            block.value_shadow,
            block.output.weight,
            block.ff_up.weight,
            block.ff_down.weight,
        ):
            values.append((parameter.detach() >= 0).reshape(-1).cpu())
    return torch.cat(values)


def structural_self_test(
    core: Any,
    attention_state: dict[str, torch.Tensor],
    frame_table: torch.Tensor,
    data: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    model = make_attention(core, frame_table, attention_state, device)
    x, y = G493.pack(data["train_ids"], data["train_starts"][:G493.BATCH_SIZE], device)
    model.train()
    logits = model(x, False)
    if logits.shape != (G493.BATCH_SIZE, G493.SEQ_LEN, frame_table.size(0)):
        raise G493.GateError("actual-type output shape mismatch")
    loss = G493.training_loss(logits, y)
    loss.backward()
    if not all(
        any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in block.parameters())
        for block in model.blocks
    ):
        raise G493.GateError("actual-type block gradient missing")
    model.eval()
    with torch.no_grad():
        probe = x[:1].clone()
        changed = probe.clone()
        changed[:, 65:] = torch.roll(changed[:, 65:], shifts=1, dims=1)
        future_error = float((model(probe)[:, :65] - model(changed)[:, :65]).abs().max())
    if future_error != 0.0:
        raise G493.GateError(f"future leakage: {future_error}")
    return {
        "input_shape": list(x.shape),
        "output_shape": list(logits.shape),
        "future_mutation_prefix_max_error": future_error,
        "all_blocks_backward_nonzero": True,
    }


def train_arm(
    arm: str,
    model: nn.Module,
    data: dict[str, Any],
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    owner_roll = arm == "owner_roll"
    is_attention = isinstance(model, BinaryAttentionLM)
    initial_vector = torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])
    initial_sign = attention_signs(model) if is_attention else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=G493.LR, weight_decay=G493.WEIGHT_DECAY)
    rng = np.random.default_rng(G493.ORDER_SEED)
    steps = seen = nonzero_batches = 0
    component_grad = [dict(q=0, k=0, v=0, output=0, ff=0) for _ in range(LAYERS)] if is_attention else None
    history: list[dict[str, float]] = []
    model.train()
    for epoch in range(G493.EPOCHS):
        order = rng.permutation(G493.TRAIN_WINDOWS)
        losses: list[float] = []
        for offset in range(0, G493.TRAIN_WINDOWS, G493.BATCH_SIZE):
            if time.perf_counter() - started > G493.DEADLINE_SECONDS:
                raise G493.GateError(f"deadline while training {arm}")
            x, y = G493.pack(
                data["train_ids"], data["train_starts"][order[offset:offset+G493.BATCH_SIZE]], device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, owner_roll) if is_attention else model(x)
            loss = G493.training_loss(logits, y)
            if not bool(torch.isfinite(loss)):
                raise G493.GateError(f"nonfinite loss in {arm}")
            loss.backward()
            if any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in model.parameters()):
                nonzero_batches += 1
            if is_attention:
                for index, block in enumerate(model.blocks):
                    groups = {
                        "q": [block.query_shadow],
                        "k": [block.key_shadow],
                        "v": [block.value_shadow],
                        "output": list(block.output.parameters()),
                        "ff": [*block.ff_up.parameters(), *block.ff_down.parameters()],
                    }
                    for name, parameters in groups.items():
                        if any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in parameters):
                            component_grad[index][name] += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            G493.clamp_latents(model)
            losses.append(float(loss.detach()))
            steps += 1
            seen += int(y.numel())
        history.append({"epoch": epoch + 1, "mean_training_loss": float(np.mean(losses))})
    final_vector = torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])
    sign_flip = float((attention_signs(model) != initial_sign).float().mean()) if is_attention else None
    return {
        "steps": steps,
        "seen_next_tokens": seen,
        "parameter_changed_fraction": float((final_vector != initial_vector).float().mean()),
        "attention_binary_weight_flip_fraction": sign_flip,
        "nonzero_gradient_batches": nonzero_batches,
        "component_gradient_batches": component_grad,
        "nonfinite_parameters": int(sum(torch.count_nonzero(~p.detach().isfinite()).item() for p in model.parameters())),
        "history": history,
    }


@torch.no_grad()
def exactness_audit(model: BinaryAttentionLM, data: dict[str, Any], device: torch.device, xnor: Any) -> dict[str, Any]:
    x, _ = G493.pack(data["val_ids"], data["direct_starts"][:1], device)
    _, _, diagnostics = model(x, False, True)
    first = diagnostics[0]
    query = torch.round(first["query"][0, 0] * 8).to(torch.int64).cpu().numpy()
    key = torch.round(first["key"][0, 0] * 8).to(torch.int64).cpu().numpy()
    packed = xnor.packed_xnor_audit(query, key)
    pointer_errors = 0
    future_nonzero = 0
    for diag in diagnostics:
        hard = diag["hard"]
        pointer_errors += int(torch.count_nonzero(hard.sum(-1) != 1))
        length = hard.size(-1)
        forbidden = torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)
        future_nonzero += int(torch.count_nonzero(hard.masked_select(forbidden.view(1, 1, length, length))))
    return {
        "packed_xnor": packed,
        "hard_pointer_row_errors": pointer_errors,
        "future_pointer_nonzero": future_nonzero,
    }


@torch.no_grad()
def activation_audit(models: dict[str, nn.Module], data: dict[str, Any], device: torch.device) -> dict[str, Any]:
    for model in models.values():
        model.eval()
    state_diff = final_diff = same_argmax = trained_argmax = total_state = total_token = 0
    main_model: BinaryAttentionLM = models["main"]  # type: ignore[assignment]
    for offset in range(0, G493.DIRECT_WINDOWS, G493.BATCH_SIZE):
        x, _ = G493.pack(
            data["val_ids"], data["direct_starts"][offset:offset+G493.BATCH_SIZE], device
        )
        main_logits, main_states, _ = main_model(x, False, True)
        roll_logits, roll_states, _ = main_model(x, True, True)
        trained_roll = models["owner_roll"](x, True)
        state_diff += int(torch.count_nonzero(main_states[0] != roll_states[0]))
        final_diff += int(torch.count_nonzero(main_states[-1] != roll_states[-1]))
        same_argmax += int(torch.count_nonzero(main_logits.argmax(-1) != roll_logits.argmax(-1)))
        trained_argmax += int(torch.count_nonzero(main_logits.argmax(-1) != trained_roll.argmax(-1)))
        total_state += int(main_states[-1].numel())
        total_token += int(x.numel())
    return {
        "same_model_first_block_owner_difference": state_diff / total_state,
        "same_model_final_state_owner_difference": final_diff / total_state,
        "same_model_argmax_owner_difference": same_argmax / total_token,
        "trained_arm_argmax_owner_difference": trained_argmax / total_token,
        "tested_states": total_state,
        "tested_tokens": total_token,
    }


@torch.no_grad()
def evaluate_quality(models: dict[str, nn.Module], data: dict[str, Any], device: torch.device) -> dict[str, Any]:
    for model in models.values():
        model.eval()
    rows = {arm: [] for arm in models}
    correct = {arm: 0 for arm in models}
    tokens = 0
    for offset in range(0, G493.QUALITY_WINDOWS, G493.BATCH_SIZE):
        x, y = G493.pack(
            data["val_ids"], data["quality_starts"][offset:offset+G493.BATCH_SIZE], device
        )
        logits = {
            "main": models["main"](x, False),
            "owner_roll": models["owner_roll"](x, True),
            "clean_glim": models["clean_glim"](x),
        }
        for arm, value in logits.items():
            loss = F.cross_entropy(
                value.reshape(-1, value.size(-1)), y.reshape(-1), reduction="none"
            ).view(y.shape) / math.log(2.0)
            rows[arm].extend(loss.mean(-1).cpu().tolist())
            correct[arm] += int(torch.count_nonzero(value.argmax(-1) == y))
        tokens += int(y.numel())
    arrays = {arm: np.asarray(value, dtype=np.float64) for arm, value in rows.items()}
    arms = {
        arm: {"bpc": float(value.mean()), "accuracy": correct[arm] / tokens}
        for arm, value in arrays.items()
    }
    comparisons: dict[str, Any] = {}
    for add, baseline in enumerate(("clean_glim", "owner_roll")):
        delta = arrays["main"] - arrays[baseline]
        rng = np.random.default_rng(G493.BOOTSTRAP_SEED + add)
        index = rng.integers(0, len(delta), size=(G493.BOOTSTRAP_REPS, len(delta)))
        boot = delta[index].mean(1)
        wins = int(np.sum(delta < 0)); losses = int(np.sum(delta > 0))
        comparisons[baseline] = {
            "gain_bpc": arms[baseline]["bpc"] - arms["main"]["bpc"],
            "wins": wins,
            "losses": losses,
            "ties": int(len(delta) - wins - losses),
            "net_win_fraction": (wins - losses) / len(delta),
            "bootstrap_95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
        }
    gates = {
        "main_beats_clean_by_001": comparisons["clean_glim"]["gain_bpc"] >= .01,
        "main_beats_roll_by_001": comparisons["owner_roll"]["gain_bpc"] >= .01,
        "main_accuracy_noninferior_clean": arms["main"]["accuracy"] >= arms["clean_glim"]["accuracy"],
        "clean_net_win_ge_10pct": comparisons["clean_glim"]["net_win_fraction"] >= .10,
        "roll_net_win_ge_10pct": comparisons["owner_roll"]["net_win_fraction"] >= .10,
        "all_bootstrap_upper_lt_zero": all(v["bootstrap_95"][1] < 0 for v in comparisons.values()),
    }
    return {"tokens": tokens, "arms": arms, "comparisons": comparisons, "gates": gates, "quality_gate_pass": all(gates.values())}


def run(self_test_only: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise G493.GateError("496P requires CUDA")
    device = torch.device("cuda")
    core = G493.import_file(G493.CORE_PATH, "glim3_496_core")
    xnor = G493.import_file(G493.XNOR_PATH, "glim3_496_xnor")
    core.DEVICE = device; core.USE_AMP = False; core.USE_LAYER_CHECKPOINT = False
    payload = torch.load(G493.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    char2idx = payload["char2idx"]
    idx2char = {index: char for char, index in char2idx.items()}
    frame_table = core.build_frame_table(idx2char)
    data = G493.load_data(char2idx)
    if data["audit"]["train_oov"] or data["audit"]["validation_oov"]:
        raise G493.GateError("OOV in registered data")
    torch.manual_seed(G493.INIT_SEED); torch.cuda.manual_seed_all(G493.INIT_SEED)
    attention_template = BinaryAttentionLM(core, frame_table)
    attention_state = copy.deepcopy(attention_template.state_dict())
    attention_digest = G493.tensor_digest(attention_state)
    common_base_state = copy.deepcopy(attention_template.base.state_dict())
    del attention_template
    torch.manual_seed(G493.INIT_SEED); torch.cuda.manual_seed_all(G493.INIT_SEED)
    clean_template = core.GLIMBitWordLM(frame_table, dim=G493.DIM, n_layers=2)
    clean_state = copy.deepcopy(clean_template.state_dict())
    for name, value in common_base_state.items():
        if name in clean_state:
            clean_state[name] = value.clone()
    del clean_template
    preflight = structural_self_test(core, attention_state, frame_table, data, device)
    if self_test_only:
        result = {"verdict": "GLIM3_496P_ACTUAL_TYPE_SELF_TEST_PASS", "preflight": preflight, "elapsed_seconds": time.perf_counter()-started}
        G493.atomic_json(OUTPUT.with_name("glim3_496p_self_test.json"), result)
        return result
    models: dict[str, nn.Module] = {
        "main": make_attention(core, frame_table, attention_state, device),
        "owner_roll": make_attention(core, frame_table, attention_state, device),
    }
    models["clean_glim"] = G493.make_clean(core, frame_table, clean_state, device)
    initialization = {
        "attention_arms_equal": all(G493.tensor_digest(models[a].state_dict()) == attention_digest for a in ("main", "owner_roll")),
        "common_io_equal": len({common_io_digest(model) for model in models.values()}) == 1,
    }
    if not all(initialization.values()):
        raise G493.GateError("initialization equality failed")
    training = {arm: train_arm(arm, model, data, device, started) for arm, model in models.items()}
    exactness = exactness_audit(models["main"], data, device, xnor)
    activation = activation_audit(models, data, device)
    gradient_ok = all(
        all(all(value > 0 for value in layer.values()) for layer in training[arm]["component_gradient_batches"])
        for arm in ("main", "owner_roll")
    )
    direct_checks = {
        "packed_xnor_exact": exactness["packed_xnor"]["q3_dot_xnor_mismatches"] == 0,
        "hard_pointer_rows_exact": exactness["hard_pointer_row_errors"] == 0,
        "future_pointer_zero": exactness["future_pointer_nonzero"] == 0,
        "all_attention_components_have_gradients": gradient_ok,
        "attention_binary_weights_changed": all(training[a]["attention_binary_weight_flip_fraction"] > 0 for a in ("main", "owner_roll")),
        "first_block_owner_difference_ge_20pct": activation["same_model_first_block_owner_difference"] >= .20,
        "final_state_owner_difference_ge_20pct": activation["same_model_final_state_owner_difference"] >= .20,
        "same_model_argmax_difference_ge_5pct": activation["same_model_argmax_owner_difference"] >= .05,
        "trained_arm_argmax_difference_ge_5pct": activation["trained_arm_argmax_owner_difference"] >= .05,
        "all_parameters_finite": all(v["nonfinite_parameters"] == 0 for v in training.values()),
    }
    direct_failures = [name for name, passed in direct_checks.items() if not passed]
    direct_pass = not direct_failures
    quality = evaluate_quality(models, data, device) if direct_pass else None
    if not direct_pass:
        verdict = "GLIM3_496P_NO_SCORE_STOP_FULL_BINARY_ATTENTION_BODY"
    elif quality is not None and quality["quality_gate_pass"]:
        verdict = "GLIM3_496P_QUALITY_PASS_NEEDS_512_PROMOTION"
    else:
        verdict = "GLIM3_496P_QUALITY_FAIL_CLOSE_FULL_BINARY_ATTENTION_BODY"
    elapsed = time.perf_counter() - started
    result = {
        "verdict": verdict,
        "code_version": CODE_VERSION,
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": elapsed,
        "configuration": {"dim": G493.DIM, "layers": LAYERS, "heads": HEADS, "head_dim": HEAD_DIM, "sequence_length": G493.SEQ_LEN, "train_windows": G493.TRAIN_WINDOWS, "epochs": G493.EPOCHS, "batch_size": G493.BATCH_SIZE, "output_helper": False, "auxiliary_loss": False, "external_models": False},
        "data": data["audit"],
        "preflight": preflight,
        "initialization": initialization,
        "parameter_counts": {arm: sum(p.numel() for p in model.parameters()) for arm, model in models.items()},
        "training": training,
        "exactness": exactness,
        "activation": activation,
        "direct_checks": direct_checks,
        "direct_gate_pass": direct_pass,
        "direct_gate_failures": direct_failures,
        "quality": quality,
        "cost": {"unique_natural_characters": (G493.TRAIN_WINDOWS+G493.VAL_WINDOWS)*(G493.SEQ_LEN+1), "total_training_next_tokens": sum(v["seen_next_tokens"] for v in training.values()), "tool_process_runs": 1, "agents": 1},
        "budget_le_600_seconds": elapsed <= G493.DEADLINE_SECONDS,
        "asset_hashes": {"checkpoint": G493.sha256_file(G493.CHECKPOINT), "core": G493.sha256_file(G493.CORE_PATH), "code": G493.sha256_file(Path(__file__)), "card": G493.sha256_file(CARD)},
        "claim_boundary": "dim64 same-origin full binary attention body screen; no 100M, generation, no-BP, or 512 promotion claim",
    }
    G493.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(); print(run(args.self_test)["verdict"])


if __name__ == "__main__":
    main()
