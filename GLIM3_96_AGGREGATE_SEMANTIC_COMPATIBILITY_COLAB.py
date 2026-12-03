#!/usr/bin/env python3
"""GLIM3_96: frozen aggregate semantic-compatibility screen.

GLIM3_95 rejected coordinate-wise q7/relation alignment. This experiment does
not assume that one q7 bit and one relation bit have identical semantics.
Instead, each 4/16 horizon computes an integer XNOR-popcount consensus between
the frozen frame-addressed q7 expected-context code and the actual recurrent
memory. That one horizon-level vote may enable the existing relation message.

Aligned and row-scrambled arms use identical counters, density, comparisons,
and thresholds. Training/backward/optimizer/parameter change are all zero.
"""

import argparse
import gc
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
import GLIM3_95_SEMANTIC_RELATION_GATE_SCREEN_COLAB as g95


CODE_VERSION = "GLIM3_96"
REGISTER_CHECKPOINT = g95.REGISTER_CHECKPOINT
RESULTS_PATH = os.environ.get(
    "GLIM3_96_RESULTS",
    "/content/drive/MyDrive/glim3_96_aggregate_semantic_compatibility_results.json",
)

ACTIVE_HORIZONS = (4, 16)
CONFIDENCE_THRESHOLD = 2
MIN_USABLE_BITS = 16
NET_MATCH_THRESHOLDS = (0, 8, 16)
EVAL_WINDOWS = 256
SEMANTIC_GAIN_GATE = 0.005
BPC_COST_GATE = 0.010
SOURCE_BPC_COST_GATE = 0.020
PREFIX_DROP_GATE = 0.005
ORDER_DROP_GATE = 0.005
VOTE_ACTIVITY_GATE = 0.05
SEED = g21.SEED


class AggregateCompatibilityLayer(g28.MaskedXNORRelationLayer):
    """Use one integer XNOR consensus vote per active time horizon."""

    def __init__(self, dim, net_match_threshold):
        super().__init__(dim, ACTIVE_HORIZONS)
        self.net_match_threshold = int(net_match_threshold)
        self._active_semantic = None
        self.vote_cells = 0
        self.vote_on_cells = 0
        self.usable_bits = 0

    def _compatibility_gate(self, memory, semantic):
        prefix = memory.shape[:-1]
        memory_lanes = g21.hard_sign(memory).reshape(
            *prefix, len(g21.TIME_HORIZONS), self.horizon_dim
        )
        semantic_lanes = semantic.reshape(
            *prefix, len(g21.TIME_HORIZONS), self.horizon_dim
        )
        usable = semantic_lanes != 0
        agreements = memory_lanes * semantic_lanes > 0
        usable_count = usable.sum(dim=-1, keepdim=True)
        agree_count = (agreements & usable).sum(dim=-1, keepdim=True)
        net_matches = 2 * agree_count - usable_count
        enough = usable_count >= MIN_USABLE_BITS
        vote = torch.where(
            enough,
            net_matches >= self.net_match_threshold,
            torch.ones_like(enough),
        )
        active_horizon = torch.tensor(
            [horizon in ACTIVE_HORIZONS for horizon in g21.TIME_HORIZONS],
            device=memory.device,
            dtype=torch.bool,
        ).view(*([1] * len(prefix)), len(g21.TIME_HORIZONS), 1)
        vote = torch.where(active_horizon, vote, torch.ones_like(vote))
        with torch.no_grad():
            measured = enough & active_horizon
            self.vote_cells += int(measured.sum().item())
            self.vote_on_cells += int((vote & measured).sum().item())
            self.usable_bits += int((usable & active_horizon).sum().item())
        return vote.to(memory.dtype).expand_as(memory_lanes).reshape_as(memory)

    def _apply_context(self, current, memory):
        updated, read_gate = g21.GLIMBitMeasureLayer._apply_context(
            self, current, memory
        )
        semantic = self._active_semantic
        if semantic is None or semantic.shape != memory.shape:
            raise AssertionError("aggregate semantic compatibility is disconnected")
        relation = self._horizon_bind(current, memory)
        compatibility = self._compatibility_gate(memory, semantic)
        binary_read = (g21.hard_sign(read_gate - 0.5) + 1.0) * 0.5
        updated = g21.fixed_word(
            updated
            + g22.RELATION_SCALE
            * binary_read
            * self.relation_horizon_mask.to(current.dtype)
            * relation
            * compatibility
        )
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

    def health(self):
        return {
            "net_match_threshold": self.net_match_threshold,
            "vote_cells": int(self.vote_cells),
            "vote_on_rate": float(self.vote_on_cells / max(self.vote_cells, 1)),
            "mean_usable_bits": float(self.usable_bits / max(self.vote_cells, 1)),
        }


def _forward_words(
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
            states = layer(states, identity=semantic, context_mode=context_mode)
    logits = model.score_states(states)
    if return_diagnostics:
        return logits, states, diagnostics
    if return_states:
        return logits, states
    return logits


def _attach(model, codebook, threshold):
    layers = []
    for base_layer in model.context_layers:
        layer = AggregateCompatibilityLayer(model.dim, threshold).to(g21.DEVICE)
        incompatible = layer.load_state_dict(base_layer.state_dict(), strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise AssertionError("aggregate gate changed checkpoint schema")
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
        return _forward_words(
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


def _load_counts(data):
    if not os.path.exists(REGISTER_CHECKPOINT):
        raise FileNotFoundError(f"register checkpoint not found: {REGISTER_CHECKPOINT}")
    checkpoint = g21._torch_load_checkpoint(REGISTER_CHECKPOINT)
    if checkpoint.get("arm") != "semantic_register":
        raise AssertionError("96 requires the exact 92B semantic-register arm")
    if checkpoint.get("char2idx") != data.char2idx:
        raise AssertionError("register vocabulary mismatch")
    counts = checkpoint.get("register_counts")
    if counts is None:
        raise AssertionError("register checkpoint has no q7 counts")
    return counts


def _build_arm(data, payload, counts, arm):
    torch.manual_seed(SEED + 96010)
    model, probe = g30._build_model(data, payload)
    codebook = None
    if arm != "off":
        threshold_label, source_mode = arm.split("__")
        threshold = int(threshold_label[1:])
        codebook = g95.FrozenSemanticCodebook(
            model,
            counts,
            source_mode=source_mode,
            mapping="direct",
        )
        _attach(model, codebook, threshold)
    model.eval().requires_grad_(False)
    probe.eval().requires_grad_(False)
    return model, probe, codebook


def _measure(model, probe, data, semantic_pairs, arm):
    return {
        "arm": arm,
        "validation": g21.evaluate(
            model,
            probe,
            data.val_starts,
            data.val_ids,
            EVAL_WINDOWS,
            SEED + 96004,
        ),
        "prefix_dependency": g22.prefix_dependency(model, data),
        "order_dependency": g24.order_dependency(model, data),
        "semantic_continuation": g91.semantic_continuation_metric(
            model, semantic_pairs
        ),
    }


def _health(model, codebook):
    if codebook is None:
        return None
    layers = [layer.health() for layer in model.context_layers]
    return {
        "codebook": codebook.health(),
        "layers": layers,
        "mean_vote_on_rate": float(
            np.mean([layer["vote_on_rate"] for layer in layers])
        ),
        "mean_usable_bits": float(
            np.mean([layer["mean_usable_bits"] for layer in layers])
        ),
    }


def _compare(threshold, aligned, scrambled, off, health):
    semantic_delta = float(
        aligned["semantic_continuation"]["margin_bpc"]
        - scrambled["semantic_continuation"]["margin_bpc"]
    )
    bpc_delta = float(
        aligned["validation"]["glim_bpc"]
        - scrambled["validation"]["glim_bpc"]
    )
    source_bpc_delta = float(
        aligned["validation"]["glim_bpc"] - off["validation"]["glim_bpc"]
    )
    prefix_delta = float(
        aligned["prefix_dependency"]["prefix_dependency_bpc"]
        - scrambled["prefix_dependency"]["prefix_dependency_bpc"]
    )
    order_delta = float(
        aligned["order_dependency"]["order_dependency_bpc"]
        - scrambled["order_dependency"]["order_dependency_bpc"]
    )
    vote_rate = float(health["mean_vote_on_rate"])
    deltas = {
        "semantic_aligned_minus_scrambled": semantic_delta,
        "bpc_aligned_minus_scrambled": bpc_delta,
        "bpc_aligned_minus_off": source_bpc_delta,
        "prefix_aligned_minus_scrambled": prefix_delta,
        "order_aligned_minus_scrambled": order_delta,
        "aligned_vote_on_rate": vote_rate,
    }
    gates = {
        "semantic_alignment_gain": semantic_delta >= SEMANTIC_GAIN_GATE,
        "bpc_vs_scrambled": bpc_delta <= BPC_COST_GATE,
        "bpc_vs_off": source_bpc_delta <= SOURCE_BPC_COST_GATE,
        "prefix_retained": prefix_delta >= -PREFIX_DROP_GATE,
        "order_retained": order_delta >= -ORDER_DROP_GATE,
        "vote_active": (
            VOTE_ACTIVITY_GATE <= vote_rate <= 1.0 - VOTE_ACTIVITY_GATE
        ),
    }
    return {
        "net_match_threshold": int(threshold),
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
    return int(passing[0]["net_match_threshold"])


def _self_test():
    vocab_size = 17
    dim = 64
    ids = torch.arange(vocab_size, device=g21.DEVICE)
    bits = torch.arange(58, device=g21.DEVICE)
    frames = (torch.bitwise_right_shift(ids[:, None], bits[None, :]) & 1).float()
    model = g21.GLIMBitWordLM(frames, dim=dim, n_layers=1).to(g21.DEVICE)
    counts = torch.zeros(vocab_size, dim)
    pattern = torch.where(torch.arange(dim).remainder(2) == 0, 4.0, -4.0)
    counts[1:] = pattern
    codebook = g95.FrozenSemanticCodebook(model, counts, "aligned", "direct")
    _attach(model, codebook, 0)
    sequence = torch.tensor([[1, 2, 3, 4]], device=g21.DEVICE)
    with torch.no_grad():
        full, full_state = model(sequence, return_states=True)
        recurrent = None
        logits = []
        states = []
        for position in range(sequence.size(1)):
            step_logits, recurrent, state = model.step_token(
                sequence[:, position], recurrent
            )
            logits.append(step_logits)
            states.append(state)
        logits = torch.stack(logits, dim=1)
        states = torch.stack(states, dim=1)
    state_error = float((full_state - states).abs().max().item())
    logit_error = float((full - logits).abs().max().item())
    if state_error > 1e-5 or logit_error > 1e-5:
        raise AssertionError("aggregate compatibility full/step diverged")
    health = _health(model, codebook)
    if health["mean_usable_bits"] < MIN_USABLE_BITS:
        raise AssertionError("aggregate compatibility had insufficient evidence")
    print(
        f"[SELF-TEST] state_err={state_error:.2e} logit_err={logit_error:.2e} "
        f"vote={health['mean_vote_on_rate']:.3f} full/step=PASS"
    )


def run(data):
    payload, source_result, source_final = g91._load_source(data)
    del source_result
    counts = _load_counts(data)
    semantic_pairs = g91._build_semantic_pairs(data)
    arms = {}
    health = {}
    arm_names = ["off"]
    for threshold in NET_MATCH_THRESHOLDS:
        arm_names.extend((f"m{threshold}__scrambled", f"m{threshold}__aligned"))

    for arm in arm_names:
        print(f"\n[96-ARM] {arm}")
        model, probe, codebook = _build_arm(data, payload, counts, arm)
        g21.verify_binary_invariants(model, len(data.char2idx))
        arms[arm] = _measure(model, probe, data, semantic_pairs, arm)
        health[arm] = _health(model, codebook)
        row = arms[arm]
        vote = health[arm]["mean_vote_on_rate"] if health[arm] else 1.0
        print(
            f"[96-MEASURE/{arm}] BPC={row['validation']['glim_bpc']:.4f} "
            f"semantic={row['semantic_continuation']['margin_bpc']:+.4f} "
            f"prefix={row['prefix_dependency']['prefix_dependency_bpc']:+.4f} "
            f"order={row['order_dependency']['order_dependency_bpc']:+.4f} "
            f"vote={vote:.3f}"
        )
        del model, probe, codebook
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    comparisons = []
    for threshold in NET_MATCH_THRESHOLDS:
        comparisons.append(
            _compare(
                threshold,
                arms[f"m{threshold}__aligned"],
                arms[f"m{threshold}__scrambled"],
                arms["off"],
                health[f"m{threshold}__aligned"],
            )
        )
    selected = _select(comparisons)
    decode_grid = {}
    for arm in ("off", f"m{selected}__aligned" if selected is not None else None):
        if arm is None:
            continue
        model, probe, _ = _build_arm(data, payload, counts, arm)
        decode_grid[arm] = g92b._decode_grid(model, probe, data, f"96-{arm}")
        del model, probe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if selected is None:
        verdict = "AGGREGATE_SEMANTIC_COMPATIBILITY_REJECT"
        next_step = "close direct q7-to-relation gating; move to learned binary semantic assembly"
    else:
        verdict = "AGGREGATE_SEMANTIC_COMPATIBILITY_SCREEN_PASS"
        next_step = f"train aligned vs scrambled net-match {selected} in GLIM3_97"

    result = {
        "code_version": CODE_VERSION,
        "objective": "horizon XNOR-popcount compatibility between q7 expected context and recurrent memory",
        "source": source_final,
        "training": 0,
        "backward": 0,
        "optimizer": 0,
        "parameter_change": 0,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "net_match_thresholds": NET_MATCH_THRESHOLDS,
        "arms": arms,
        "health": health,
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
    print("GLIM3 96 - AGGREGATE SEMANTIC COMPATIBILITY VERDICT")
    print("=" * 118)
    print(
        f"off BPC={arms['off']['validation']['glim_bpc']:.4f} "
        f"semantic={arms['off']['semantic_continuation']['margin_bpc']:+.4f}"
    )
    for row in comparisons:
        delta = row["deltas"]
        print(
            f"[net>={row['net_match_threshold']}] semantic aligned-scrambled="
            f"{delta['semantic_aligned_minus_scrambled']:+.4f} "
            f"BPC vs scrambled={delta['bpc_aligned_minus_scrambled']:+.4f} "
            f"BPC vs off={delta['bpc_aligned_minus_off']:+.4f} "
            f"vote={delta['aligned_vote_on_rate']:.3f} pass={row['passes']}"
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
    print("[MODE] frozen horizon-level q7-memory XNOR-popcount compatibility")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(
        f"[PLAN] thresholds={NET_MATCH_THRESHOLDS} q7>={CONFIDENCE_THRESHOLD} "
        f"min-bits={MIN_USABLE_BITS} windows={EVAL_WINDOWS} training=0"
    )
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
