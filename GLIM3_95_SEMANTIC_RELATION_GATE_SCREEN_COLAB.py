#!/usr/bin/env python3
"""GLIM3_95: frozen screen for a frame-addressed semantic relation gate.

Objective:
  Reuse the q7 distributional signal found by GLIM3_92B without overwriting
  GLIM3_31 input identity. The q7 code may only select already-existing 4/16
  XNOR relation bits. Aligned and row-scrambled arms have identical code
  density and arithmetic, so the contrast isolates frame-addressed semantic
  alignment rather than generic sparsification.

This file performs no training, backward pass, optimizer step, or parameter
change. It selects at most one mapping for a paired 500-step GLIM3_96 test.
"""

import argparse
import gc
import math
import os
import types

import numpy as np
import torch
import torch.nn as nn

import GLIM3_21_COLAB as g21
import GLIM3_22_COLAB as g22
import GLIM3_24_COLAB as g24
import GLIM3_28_COLAB as g28
import GLIM3_30_COLAB as g30
import GLIM3_91_COLAB as g91
import GLIM3_92B_COLAB as g92b


CODE_VERSION = "GLIM3_95"
REGISTER_CHECKPOINT = os.environ.get(
    "GLIM3_95_REGISTER_CHECKPOINT",
    "/content/drive/MyDrive/glim3_92b_semantic_register_step5500.pt",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_95_RESULTS",
    "/content/drive/MyDrive/glim3_95_semantic_relation_gate_screen_results.json",
)

ACTIVE_HORIZONS = (4, 16)
CONFIDENCE_THRESHOLD = 2
EVAL_WINDOWS = 256
SEMANTIC_GAIN_GATE = 0.005
BPC_COST_GATE = 0.010
SOURCE_BPC_COST_GATE = 0.020
PREFIX_DROP_GATE = 0.005
ORDER_DROP_GATE = 0.005
GATE_ACTIVITY_MIN = 0.05
GATE_ACTIVITY_MAX = 0.95
SEED = g21.SEED

MAPPINGS = ("direct", "tail_role")


class FrozenSemanticCodebook:
    """Exact GLIM-frame lookup for a frozen q7 distributional code."""

    def __init__(self, model, counts, source_mode, mapping):
        if source_mode not in {"aligned", "scrambled"}:
            raise ValueError(f"unknown source mode: {source_mode}")
        if mapping not in MAPPINGS:
            raise ValueError(f"unknown semantic mapping: {mapping}")
        self.dim = int(model.dim)
        self.horizon_dim = self.dim // len(g21.TIME_HORIZONS)
        self.source_mode = source_mode
        self.mapping = mapping
        self.lookup = g92b.FrameSemanticRegister(model.frame_table.size(0), model)
        if tuple(counts.shape) != tuple(self.lookup.counts.shape):
            raise AssertionError(
                f"q7 shape mismatch: {tuple(counts.shape)} vs "
                f"{tuple(self.lookup.counts.shape)}"
            )
        self.lookup.counts.copy_(counts.to(g21.DEVICE, dtype=torch.float32))
        if not torch.equal(self.lookup.counts, torch.round(self.lookup.counts)):
            raise AssertionError("q7 semantic counts left the integer lattice")
        if float(self.lookup.counts.abs().max().item()) > g92b.SEM_CAP:
            raise AssertionError("q7 semantic counts exceed the registered cap")
        self.row_permutation = self._derangement(model.frame_table.size(0))
        self.read_cells = 0
        self.usable_cells = 0

    @staticmethod
    def _derangement(vocab_size):
        valid = torch.arange(1, vocab_size, dtype=torch.int64)
        generator = torch.Generator(device="cpu").manual_seed(SEED + 95001)
        for _ in range(100):
            shuffled = valid[torch.randperm(valid.numel(), generator=generator)]
            if not torch.any(shuffled == valid):
                result = torch.zeros(vocab_size, dtype=torch.int64)
                result[1:] = shuffled
                return result.to(g21.DEVICE)
        raise AssertionError("failed to construct deterministic row derangement")

    def _rows(self, frames01):
        rows = self.lookup.ids_for_frames(frames01)
        if self.source_mode == "scrambled":
            rows = self.row_permutation[rows]
        return rows

    def code(self, frames01):
        rows = self._rows(frames01)
        selected = self.lookup.counts[rows]
        code = torch.zeros_like(selected)
        active_indices = [
            index
            for index, horizon in enumerate(g21.TIME_HORIZONS)
            if horizon in ACTIVE_HORIZONS
        ]
        if self.mapping == "direct":
            for index in active_indices:
                start = index * self.horizon_dim
                end = start + self.horizon_dim
                lane = selected[..., start:end]
                usable = lane.abs() >= float(CONFIDENCE_THRESHOLD)
                code[..., start:end] = torch.where(
                    usable, torch.sign(lane), torch.zeros_like(lane)
                )
        else:
            tail = selected[..., -self.horizon_dim :]
            tail_usable = tail.abs() >= float(CONFIDENCE_THRESHOLD)
            tail_sign = torch.where(
                tail_usable, torch.sign(tail), torch.zeros_like(tail)
            )
            for index in active_indices:
                start = index * self.horizon_dim
                end = start + self.horizon_dim
                rotation = g21.HORIZON_ROTATION_STEPS[index]
                code[..., start:end] = torch.roll(
                    tail_sign, shifts=rotation, dims=-1
                )
        active = code != 0
        self.read_cells += int(active.numel())
        self.usable_cells += int(active.sum().item())
        return code

    def health(self):
        active_mask = torch.zeros(self.dim, dtype=torch.bool, device=g21.DEVICE)
        for index, horizon in enumerate(g21.TIME_HORIZONS):
            if horizon in ACTIVE_HORIZONS:
                start = index * self.horizon_dim
                active_mask[start : start + self.horizon_dim] = True
        cells = self.lookup.counts[1:, active_mask]
        return {
            "source_mode": self.source_mode,
            "mapping": self.mapping,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "q7_integer_exact": bool(torch.equal(cells, torch.round(cells))),
            "q7_fill": float((cells != 0).float().mean().item()),
            "q7_saturation": float(
                (cells.abs() >= g92b.SEM_CAP).float().mean().item()
            ),
            "runtime_usable_rate": float(
                self.usable_cells / max(self.read_cells, 1)
            ),
            "int8_equivalent_bytes": int(self.lookup.counts.numel()),
        }


class SemanticSelectedRelationLayer(g28.MaskedXNORRelationLayer):
    """Select existing relation bits by agreement with a frozen semantic code."""

    def __init__(self, dim, active_horizons=ACTIVE_HORIZONS):
        super().__init__(dim, active_horizons)
        self._active_semantic = None
        self.selected_cells = 0
        self.usable_cells = 0
        self.agree_cells = 0

    def _apply_context(self, current, memory):
        updated, read_gate = g21.GLIMBitMeasureLayer._apply_context(
            self, current, memory
        )
        relation = self._horizon_bind(current, memory)
        semantic = self._active_semantic
        if semantic is None or semantic.shape != relation.shape:
            raise AssertionError("semantic relation gate is disconnected")
        usable = semantic != 0
        agreement = relation * semantic > 0
        selection = torch.where(
            usable,
            agreement.to(relation.dtype),
            torch.ones_like(relation),
        )
        binary_read = (g21.hard_sign(read_gate - 0.5) + 1.0) * 0.5
        relation_mask = self.relation_horizon_mask.to(current.dtype)
        updated = g21.fixed_word(
            updated
            + g22.RELATION_SCALE
            * binary_read
            * relation_mask
            * relation
            * selection
        )
        with torch.no_grad():
            active = usable & (relation_mask > 0)
            self.selected_cells += int((active & agreement).sum().item())
            self.usable_cells += int(active.sum().item())
            self.agree_cells += int((active & agreement).sum().item())
        return updated, read_gate

    def forward(
        self,
        current,
        identity=None,
        context_mode="full",
        return_diagnostics=False,
    ):
        if identity is None:
            raise AssertionError("full semantic code was not supplied")
        self._active_semantic = identity
        try:
            return super().forward(
                current,
                context_mode=context_mode,
                return_diagnostics=return_diagnostics,
            )
        finally:
            self._active_semantic = None

    def step(self, current, identity=None, cache=None, return_diagnostics=False):
        if identity is None:
            raise AssertionError("step semantic code was not supplied")
        self._active_semantic = identity
        try:
            return super().step(
                current,
                cache=cache,
                return_diagnostics=return_diagnostics,
            )
        finally:
            self._active_semantic = None

    def gate_health(self):
        return {
            "usable_cells": int(self.usable_cells),
            "selected_cells": int(self.selected_cells),
            "agreement_rate": float(
                self.agree_cells / max(self.usable_cells, 1)
            ),
        }


def _forward_words_with_semantic(
    model,
    identity,
    semantic,
    return_states=False,
    return_diagnostics=False,
    context_mode="full",
):
    states = identity
    diagnostics = []
    for layer in model.context_layers:
        if return_diagnostics:
            states, layer_diagnostics = layer(
                states,
                identity=semantic,
                context_mode=context_mode,
                return_diagnostics=True,
            )
            diagnostics.append(layer_diagnostics)
        else:
            states = layer(
                states,
                identity=semantic,
                context_mode=context_mode,
            )
    logits = model.score_states(states)
    if return_diagnostics:
        return logits, states, diagnostics
    if return_states:
        return logits, states
    return logits


def _attach_semantic_gate(model, codebook):
    layers = []
    for base_layer in model.context_layers:
        layer = SemanticSelectedRelationLayer(model.dim).to(g21.DEVICE)
        incompatible = layer.load_state_dict(base_layer.state_dict(), strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise AssertionError("semantic gate changed checkpoint schema")
        layers.append(layer)
    model.context_layers = nn.ModuleList(layers)
    model.semantic_codebook = codebook

    def forward_frames(
        self,
        frames01,
        return_states=False,
        return_diagnostics=False,
        context_mode="full",
    ):
        identity = self.encode_frames(frames01)
        semantic = self.semantic_codebook.code(frames01).to(identity.dtype)
        return _forward_words_with_semantic(
            self,
            identity,
            semantic,
            return_states=return_states,
            return_diagnostics=return_diagnostics,
            context_mode=context_mode,
        )

    def step_frame(self, frames01, recurrent_states=None):
        state = self.encode_frames(frames01)
        semantic = self.semantic_codebook.code(frames01).to(state.dtype)
        if state.ndim == 3:
            if state.size(1) != 1:
                raise ValueError("step_frame accepts one frame per batch")
            state = state[:, 0]
            semantic = semantic[:, 0]
        if recurrent_states is None:
            recurrent_states = [None] * self.n_layers
        next_recurrent = []
        for layer, cache in zip(self.context_layers, recurrent_states):
            state, next_cache, _ = layer.step(
                state, identity=semantic, cache=cache
            )
            next_recurrent.append(next_cache)
        return self.score_states(state), next_recurrent, state

    model.forward_frames = types.MethodType(forward_frames, model)
    model.step_frame = types.MethodType(step_frame, model)
    return model


def _load_register_counts(data):
    if not os.path.exists(REGISTER_CHECKPOINT):
        raise FileNotFoundError(f"92B register checkpoint not found: {REGISTER_CHECKPOINT}")
    payload = g21._torch_load_checkpoint(REGISTER_CHECKPOINT)
    if payload.get("arm") != "semantic_register":
        raise AssertionError("95 requires the exact 92B semantic-register arm")
    if payload.get("char2idx") != data.char2idx:
        raise AssertionError("92B register vocabulary differs from GLIM3_31")
    counts = payload.get("register_counts")
    if counts is None:
        raise AssertionError("92B checkpoint has no q7 register counts")
    return counts


def _build_arm(data, payload, counts, arm):
    torch.manual_seed(SEED + 95010)
    model, probe = g30._build_model(data, payload)
    codebook = None
    if arm != "off":
        mapping, source_mode = arm.split("__")
        codebook = FrozenSemanticCodebook(
            model, counts, source_mode=source_mode, mapping=mapping
        )
        _attach_semantic_gate(model, codebook)
    model.eval().requires_grad_(False)
    probe.eval().requires_grad_(False)
    return model, probe, codebook


def _gate_health(model, codebook):
    if codebook is None:
        return None
    layers = [layer.gate_health() for layer in model.context_layers]
    return {
        "codebook": codebook.health(),
        "layers": layers,
        "mean_agreement_rate": float(
            np.mean([layer["agreement_rate"] for layer in layers])
        ),
    }


def _measure(model, probe, data, semantic_pairs, arm):
    validation = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        EVAL_WINDOWS,
        SEED + 95004,
    )
    prefix = g22.prefix_dependency(model, data)
    order = g24.order_dependency(model, data)
    semantic = g91.semantic_continuation_metric(model, semantic_pairs)
    return {
        "arm": arm,
        "validation": validation,
        "prefix_dependency": prefix,
        "order_dependency": order,
        "semantic_continuation": semantic,
    }


def _decode_selected(model, probe, data, label):
    return g92b._decode_grid(model, probe, data, label)


def _comparison(mapping, aligned, scrambled, off):
    aligned_sem = float(aligned["semantic_continuation"]["margin_bpc"])
    scrambled_sem = float(scrambled["semantic_continuation"]["margin_bpc"])
    aligned_bpc = float(aligned["validation"]["glim_bpc"])
    scrambled_bpc = float(scrambled["validation"]["glim_bpc"])
    off_bpc = float(off["validation"]["glim_bpc"])
    aligned_prefix = float(
        aligned["prefix_dependency"]["prefix_dependency_bpc"]
    )
    scrambled_prefix = float(
        scrambled["prefix_dependency"]["prefix_dependency_bpc"]
    )
    aligned_order = float(aligned["order_dependency"]["order_dependency_bpc"])
    scrambled_order = float(
        scrambled["order_dependency"]["order_dependency_bpc"]
    )
    deltas = {
        "semantic_aligned_minus_scrambled": aligned_sem - scrambled_sem,
        "bpc_aligned_minus_scrambled": aligned_bpc - scrambled_bpc,
        "bpc_aligned_minus_off": aligned_bpc - off_bpc,
        "prefix_aligned_minus_scrambled": aligned_prefix - scrambled_prefix,
        "order_aligned_minus_scrambled": aligned_order - scrambled_order,
    }
    gates = {
        "semantic_alignment_gain": (
            deltas["semantic_aligned_minus_scrambled"] >= SEMANTIC_GAIN_GATE
        ),
        "bpc_vs_scrambled": (
            deltas["bpc_aligned_minus_scrambled"] <= BPC_COST_GATE
        ),
        "bpc_vs_off": deltas["bpc_aligned_minus_off"] <= SOURCE_BPC_COST_GATE,
        "prefix_retained": (
            deltas["prefix_aligned_minus_scrambled"] >= -PREFIX_DROP_GATE
        ),
        "order_retained": (
            deltas["order_aligned_minus_scrambled"] >= -ORDER_DROP_GATE
        ),
    }
    return {
        "mapping": mapping,
        "deltas": deltas,
        "gates": gates,
        "passes": bool(all(gates.values())),
    }


def _select(comparisons):
    passing = [row for row in comparisons if row["passes"]]
    if not passing:
        return None
    passing.sort(
        key=lambda row: (
            -row["deltas"]["semantic_aligned_minus_scrambled"],
            row["deltas"]["bpc_aligned_minus_off"],
        )
    )
    return passing[0]["mapping"]


def _self_test():
    vocab_size = 17
    dim = 64
    ids = torch.arange(vocab_size, device=g21.DEVICE)
    bits = torch.arange(58, device=g21.DEVICE)
    frames = (torch.bitwise_right_shift(ids[:, None], bits[None, :]) & 1).float()
    model = g21.GLIMBitWordLM(frames, dim=dim, n_layers=1).to(g21.DEVICE)
    counts = torch.zeros(vocab_size, dim)
    counts[1:, -16:] = torch.where(
        torch.arange(16).remainder(2) == 0, 4.0, -4.0
    )
    codebook = FrozenSemanticCodebook(model, counts, "aligned", "tail_role")
    _attach_semantic_gate(model, codebook)
    sequence = torch.tensor([[1, 2, 3, 4]], device=g21.DEVICE)
    model.eval()
    with torch.no_grad():
        full, full_state = model(sequence, return_states=True)
        recurrent = None
        step_logits = []
        step_states = []
        for position in range(sequence.size(1)):
            logits, recurrent, state = model.step_token(
                sequence[:, position], recurrent
            )
            step_logits.append(logits)
            step_states.append(state)
        step_logits = torch.stack(step_logits, dim=1)
        step_states = torch.stack(step_states, dim=1)
    state_error = float((full_state - step_states).abs().max().item())
    logit_error = float((full - step_logits).abs().max().item())
    if state_error > 1e-5 or logit_error > 1e-5:
        raise AssertionError("semantic gate full/step paths diverged")
    health = codebook.health()
    if not (0.0 < health["runtime_usable_rate"] <= 1.0):
        raise AssertionError("semantic gate self-test produced no active code")
    print(
        f"[SELF-TEST] state_err={state_error:.2e} logit_err={logit_error:.2e} "
        f"usable={health['runtime_usable_rate']:.3f} full/step=PASS"
    )


def run(data):
    payload, source_result, source_final = g91._load_source(data)
    del source_result
    counts = _load_register_counts(data)
    semantic_pairs = g91._build_semantic_pairs(data)
    arms = {}
    arm_health = {}

    arm_names = ["off"]
    for mapping in MAPPINGS:
        arm_names.extend((f"{mapping}__scrambled", f"{mapping}__aligned"))

    for arm in arm_names:
        print(f"\n[95-ARM] {arm}")
        model, probe, codebook = _build_arm(data, payload, counts, arm)
        g21.verify_binary_invariants(model, len(data.char2idx))
        arms[arm] = _measure(model, probe, data, semantic_pairs, arm)
        arm_health[arm] = _gate_health(model, codebook)
        measurement = arms[arm]
        print(
            f"[95-MEASURE/{arm}] BPC={measurement['validation']['glim_bpc']:.4f} "
            f"semantic={measurement['semantic_continuation']['margin_bpc']:+.4f} "
            f"prefix={measurement['prefix_dependency']['prefix_dependency_bpc']:+.4f} "
            f"order={measurement['order_dependency']['order_dependency_bpc']:+.4f}"
        )
        del model, probe, codebook
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    comparisons = []
    for mapping in MAPPINGS:
        comparisons.append(
            _comparison(
                mapping,
                arms[f"{mapping}__aligned"],
                arms[f"{mapping}__scrambled"],
                arms["off"],
            )
        )
    selected = _select(comparisons)
    decode_grid = {}
    for arm in ("off", f"{selected}__aligned" if selected else None):
        if arm is None:
            continue
        model, probe, _ = _build_arm(data, payload, counts, arm)
        decode_grid[arm] = _decode_selected(model, probe, data, f"95-{arm}")
        del model, probe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if selected is None:
        verdict = "SEMANTIC_RELATION_GATE_SCREEN_REJECT"
        next_step = "do not train either mapping; redesign the semantic assembly operator"
    else:
        verdict = "SEMANTIC_RELATION_GATE_SCREEN_PASS"
        next_step = f"train aligned vs scrambled {selected} mapping in GLIM3_96"

    result = {
        "code_version": CODE_VERSION,
        "objective": "select existing 4/16 relation bits using frozen frame-addressed q7 semantics",
        "source": source_final,
        "register_source": REGISTER_CHECKPOINT,
        "training": 0,
        "backward": 0,
        "optimizer": 0,
        "parameter_change": 0,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "arms": arms,
        "arm_health": arm_health,
        "comparisons": comparisons,
        "selected": selected,
        "decode_grid": decode_grid,
        "additional_xnor_eligible_per_token": int(
            g21.N_CONTEXT_LAYERS
            * len(ACTIVE_HORIZONS)
            * (g21.BINARY_DIM // len(g21.TIME_HORIZONS))
        ),
        "executed_packed_xnor": 0,
        "verdict": verdict,
        "next": next_step,
    }
    g91._atomic_json_dump(result, RESULTS_PATH)

    print("\n" + "=" * 118)
    print("GLIM3 95 - FROZEN SEMANTIC RELATION GATE SCREEN VERDICT")
    print("=" * 118)
    print(
        f"off BPC={arms['off']['validation']['glim_bpc']:.4f} "
        f"semantic={arms['off']['semantic_continuation']['margin_bpc']:+.4f}"
    )
    for row in comparisons:
        delta = row["deltas"]
        print(
            f"[{row['mapping']}] semantic aligned-scrambled="
            f"{delta['semantic_aligned_minus_scrambled']:+.4f} "
            f"BPC vs scrambled={delta['bpc_aligned_minus_scrambled']:+.4f} "
            f"BPC vs off={delta['bpc_aligned_minus_off']:+.4f} "
            f"pass={row['passes']}"
        )
    print(f"selected={selected} | training=0 backward=0 optimizer=0")
    print(
        f"additional XNOR-eligible={result['additional_xnor_eligible_per_token']}/tok "
        "executed packed-XNOR=0"
    )
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    arguments, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    return arguments


def main():
    arguments = _parse_args()
    if arguments.self_test:
        _self_test()
        return
    print(f"[DEVICE] {g21.DEVICE} | AMP={g21.USE_AMP} dtype={g21.AMP_DTYPE}")
    print("[MODE] frozen aligned-vs-scrambled semantic relation gate screen")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(
        f"[PLAN] mappings={MAPPINGS} threshold={CONFIDENCE_THRESHOLD} "
        f"windows={EVAL_WINDOWS} training=0"
    )
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
