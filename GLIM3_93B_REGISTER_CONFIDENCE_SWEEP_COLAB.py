#!/usr/bin/env python3
"""GLIM3_93B: frozen q7-confidence dose sweep for the connected 92B register.

Objective:
  Determine whether the semantic gain observed in GLIM3_92B survives when the
  frame-addressed register is allowed to replace only high-confidence identity
  bits. This is a frozen diagnostic, not a trained-model performance claim.

Single variable:
  A register bit is readable iff abs(q7_count) >= threshold. Model weights,
  register counts, validation windows, semantic pairs, and output path stay
  fixed. Threshold 64 is exact register-off because q7 counts are capped at 63.
"""

import argparse
import gc
import os

import torch

import GLIM3_21_COLAB as g21
import GLIM3_22_COLAB as g22
import GLIM3_24_COLAB as g24
import GLIM3_30_COLAB as g30
import GLIM3_91_COLAB as g91
import GLIM3_92B_COLAB as g92b


CODE_VERSION = "GLIM3_93B"
CONTROL_CHECKPOINT = os.environ.get(
    "GLIM3_93B_CONTROL_CHECKPOINT",
    "/content/drive/MyDrive/glim3_92b_control_step5500.pt",
)
CANDIDATE_CHECKPOINT = os.environ.get(
    "GLIM3_93B_CANDIDATE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_92b_semantic_register_step5500.pt",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_93B_RESULTS",
    "/content/drive/MyDrive/glim3_93b_register_confidence_sweep_results.json",
)

THRESHOLDS = (1, 2, 4, 8, 16, 24, 32, 48, 64)
EVAL_WINDOWS = 512
SEMANTIC_GAIN_GATE = 0.010
BPC_COST_GATE = g91.BPC_COST_GATE
PREFIX_DROP_GATE = g91.PREFIX_DROP_GATE
ORDER_DROP_GATE = g91.ORDER_DROP_GATE
READ_ACTIVITY_GATE = g92b.REGISTER_READ_ACTIVITY_GATE
SEED = g21.SEED


class ConfidenceFrameSemanticRegister(g92b.FrameSemanticRegister):
    """92B register with an integer confidence boundary on every read bit."""

    def __init__(self, vocab_size, model, threshold=1):
        super().__init__(vocab_size, model)
        self.threshold = int(threshold)

    def _usable(self, token_ids, identity_dim):
        selected = self.counts[token_ids]
        confidence = selected.abs() >= float(self.threshold)
        mask = self.mask.view(*([1] * (identity_dim - 1)), self.dim)
        return confidence & mask

    def blend(self, identity, token_ids):
        selected = self.counts[token_ids]
        codes = torch.sign(selected).to(identity.dtype)
        usable = self._usable(token_ids, identity.dim())
        return torch.where(usable, codes, identity)

    @torch.no_grad()
    def read_activity(self, model):
        if self.base_encode_frames is None:
            return {
                "read_change_rate": 0.0,
                "read_nonzero_rate": 0.0,
                "eligible_rate": 0.0,
            }
        ids = torch.arange(1, model.frame_table.size(0), device=g21.DEVICE)
        identity = self.base_encode_frames(model.frame_table[ids])
        selected = self.counts[ids]
        codes = torch.sign(selected).to(identity.dtype)
        usable = self._usable(ids, identity.dim())
        changed = usable & (codes != identity)
        semantic_cells = max(ids.numel() * self.semantic_channels, 1)
        return {
            "read_change_rate": float(changed.sum().item() / semantic_cells),
            "read_nonzero_rate": float(usable.sum().item() / semantic_cells),
            "eligible_rate": float(usable.sum().item() / semantic_cells),
        }

    def health(self, model=None):
        result = super().health(None)
        result["confidence_threshold"] = int(self.threshold)
        if model is not None:
            result.update(self.read_activity(model))
        return result


def _load_payload(path, data, expected_arm):
    if not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = g21._torch_load_checkpoint(path)
    if payload.get("arm") != expected_arm:
        raise AssertionError(
            f"checkpoint arm mismatch: expected={expected_arm} got={payload.get('arm')}"
        )
    if payload.get("char2idx") != data.char2idx:
        raise AssertionError(f"checkpoint vocabulary mismatch: {path}")
    return payload


def _build_control(data, payload):
    model, probe = g30._build_model(data, payload)
    model.eval()
    probe.eval()
    return model, probe


def _build_candidate(data, payload):
    model, probe = g30._build_model(data, payload)
    counts = payload.get("register_counts")
    if counts is None:
        raise AssertionError("candidate checkpoint has no register_counts")
    register = ConfidenceFrameSemanticRegister(len(data.char2idx), model)
    if tuple(counts.shape) != tuple(register.counts.shape):
        raise AssertionError(
            f"register shape mismatch: checkpoint={tuple(counts.shape)} "
            f"model={tuple(register.counts.shape)}"
        )
    register.counts.copy_(counts.to(g21.DEVICE, dtype=torch.float32))
    if not torch.equal(register.counts, torch.round(register.counts)):
        raise AssertionError("restored q7 register left the integer lattice")
    if float(register.counts.abs().max().item()) > g92b.SEM_CAP:
        raise AssertionError("restored q7 register exceeds the registered cap")
    g92b._attach_register(model, register)
    model.eval()
    probe.eval()
    return model, probe, register


def _measure(model, probe, data, semantic_pairs, register=None):
    validation = g21.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        EVAL_WINDOWS,
        SEED + 93004,
    )
    prefix = g22.prefix_dependency(model, data)
    order = g24.order_dependency(model, data)
    semantic = g91.semantic_continuation_metric(model, semantic_pairs)
    return {
        "validation": validation,
        "prefix_dependency": prefix,
        "order_dependency": order,
        "semantic_continuation": semantic,
        "register_health": register.health(model) if register else None,
    }


def _candidate_row(threshold, measurement, control):
    bpc = float(measurement["validation"]["glim_bpc"])
    semantic = float(measurement["semantic_continuation"]["margin_bpc"])
    prefix = float(
        measurement["prefix_dependency"]["prefix_dependency_bpc"]
    )
    order = float(measurement["order_dependency"]["order_dependency_bpc"])
    control_bpc = float(control["validation"]["glim_bpc"])
    control_semantic = float(control["semantic_continuation"]["margin_bpc"])
    control_prefix = float(
        control["prefix_dependency"]["prefix_dependency_bpc"]
    )
    control_order = float(control["order_dependency"]["order_dependency_bpc"])
    health = measurement["register_health"]
    deltas = {
        "bpc_cost": bpc - control_bpc,
        "semantic_gain": semantic - control_semantic,
        "prefix_delta": prefix - control_prefix,
        "order_delta": order - control_order,
    }
    gates = {
        "semantic_gain": deltas["semantic_gain"] >= SEMANTIC_GAIN_GATE,
        "bpc_non_regression": deltas["bpc_cost"] <= BPC_COST_GATE,
        "prefix_retained": deltas["prefix_delta"] >= -PREFIX_DROP_GATE,
        "order_retained": deltas["order_delta"] >= -ORDER_DROP_GATE,
        "read_active": health["read_change_rate"] >= READ_ACTIVITY_GATE,
        "integer_exact": bool(health["integer_exact"]),
    }
    return {
        "threshold": int(threshold),
        "measurement": measurement,
        "deltas_vs_control": deltas,
        "gates": gates,
        "passes": bool(all(gates.values())),
    }


def _select(rows):
    passing = [row for row in rows if row["passes"]]
    if not passing:
        return None
    return sorted(
        passing,
        key=lambda row: (
            -row["deltas_vs_control"]["semantic_gain"],
            row["deltas_vs_control"]["bpc_cost"],
            row["measurement"]["register_health"]["read_change_rate"],
        ),
    )[0]


def _verify_monotonic(rows, model, register):
    rates = [
        row["measurement"]["register_health"]["read_nonzero_rate"]
        for row in rows
    ]
    if any(b > a + 1e-12 for a, b in zip(rates, rates[1:])):
        raise AssertionError("confidence sweep read activity is not monotonic")
    register.threshold = int(g92b.SEM_CAP) + 1
    ids = torch.arange(1, min(model.frame_table.size(0), 33), device=g21.DEVICE)
    frames = model.frame_table[ids]
    restored = model.encode_frames(frames)
    identity = register.base_encode_frames(frames)
    if not torch.equal(restored, identity):
        raise AssertionError("threshold 64 is not the exact register-off boundary")


def _decode_selected(model, probe, data, register, threshold):
    register.threshold = int(threshold)
    runs, generation = g21.packed_generation_set21(
        model, data, f"93B-threshold-{threshold}"
    )
    decode_grid = g92b._decode_grid(
        model, probe, data, f"threshold-{threshold}"
    )
    return {
        "threshold": int(threshold),
        "generation": generation,
        "runs": runs,
        "decode_grid": decode_grid,
    }


def run(data):
    control_payload = _load_payload(CONTROL_CHECKPOINT, data, "control")
    candidate_payload = _load_payload(
        CANDIDATE_CHECKPOINT, data, "semantic_register"
    )
    semantic_pairs = g91._build_semantic_pairs(data)

    control_model, control_probe = _build_control(data, control_payload)
    control = _measure(
        control_model, control_probe, data, semantic_pairs, register=None
    )
    print(
        f"[93B-CONTROL] BPC={control['validation']['glim_bpc']:.4f} "
        f"semantic={control['semantic_continuation']['margin_bpc']:+.4f} "
        f"prefix={control['prefix_dependency']['prefix_dependency_bpc']:+.4f} "
        f"order={control['order_dependency']['order_dependency_bpc']:+.4f}"
    )
    del control_model, control_probe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model, probe, register = _build_candidate(data, candidate_payload)
    rows = []
    for threshold in THRESHOLDS:
        register.threshold = int(threshold)
        measurement = _measure(model, probe, data, semantic_pairs, register)
        row = _candidate_row(threshold, measurement, control)
        rows.append(row)
        delta = row["deltas_vs_control"]
        health = measurement["register_health"]
        print(
            f"[93B-SWEEP/t{threshold:02d}] "
            f"BPC={measurement['validation']['glim_bpc']:.4f} "
            f"cost={delta['bpc_cost']:+.4f} "
            f"semantic={measurement['semantic_continuation']['margin_bpc']:+.4f} "
            f"gain={delta['semantic_gain']:+.4f} "
            f"prefix={delta['prefix_delta']:+.4f} "
            f"order={delta['order_delta']:+.4f} "
            f"read={health['read_change_rate']:.3f} pass={row['passes']}"
        )
    _verify_monotonic(rows, model, register)

    selected = _select(rows)
    selected_decode = None
    if selected is not None:
        selected_decode = _decode_selected(
            model, probe, data, register, selected["threshold"]
        )
        verdict = "SPARSE_REGISTER_RETRAIN_AUTHORIZED"
        next_step = (
            "retrain exactly the selected q7 threshold from the GLIM3_31 anchor; "
            "the frozen sweep is not itself a performance claim"
        )
    else:
        verdict = "CONFIDENCE_THRESHOLDED_REGISTER_REJECT"
        next_step = (
            "close frame-addressed input-register reading; preserve the 31 anchor "
            "and the observed 92B semantic-statistic signal"
        )

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does a sparse high-confidence q7 read preserve the 92B semantic "
            "gain without its BPC, prefix, and order damage?"
        ),
        "mode": "frozen checkpoint dose-response diagnostic",
        "control_checkpoint": CONTROL_CHECKPOINT,
        "candidate_checkpoint": CANDIDATE_CHECKPOINT,
        "thresholds": list(THRESHOLDS),
        "gates": {
            "semantic_gain_bpc": SEMANTIC_GAIN_GATE,
            "bpc_cost_bpc": BPC_COST_GATE,
            "prefix_drop_bpc": PREFIX_DROP_GATE,
            "order_drop_bpc": ORDER_DROP_GATE,
            "read_activity": READ_ACTIVITY_GATE,
        },
        "control": control,
        "rows": rows,
        "selected_threshold": selected["threshold"] if selected else None,
        "selected_decode": selected_decode,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "training": 0,
            "backward": 0,
            "optimizer": 0,
            "parameter_change": 0,
            "packed_register_executed": 0,
            "decode_grid_is_diagnostic_only": True,
            "frozen_sweep_is_performance_claim": False,
        },
    }
    g91._atomic_json_dump(result, RESULTS_PATH)

    print("\n" + "=" * 118)
    print("GLIM3 93B - Q7 CONFIDENCE REGISTER DOSE VERDICT")
    print("=" * 118)
    if selected is None:
        print("selected threshold=NONE")
    else:
        delta = selected["deltas_vs_control"]
        health = selected["measurement"]["register_health"]
        print(
            f"selected threshold={selected['threshold']} "
            f"semantic gain={delta['semantic_gain']:+.4f} "
            f"BPC cost={delta['bpc_cost']:+.4f} "
            f"prefix={delta['prefix_delta']:+.4f} "
            f"order={delta['order_delta']:+.4f} "
            f"read-change={health['read_change_rate']:.3f}"
        )
    print("training=0 backward=0 optimizer=0 packed-register=0")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def _self_test():
    dim = 144
    body = g92b._MockBody(dim)
    register = ConfidenceFrameSemanticRegister(50, body)
    base = g92b._attach_register(body, register)
    ids = torch.arange(1, 10, device=g21.DEVICE).reshape(3, 3)
    identity = base(body.frame_table[ids])
    rows = ids.reshape(-1)
    columns = torch.nonzero(register.mask, as_tuple=False).flatten()
    register.counts[rows[:, None], columns[None, :]] = 7.0
    register.counts[ids[0, 0], columns] = 31.0

    rates = []
    for threshold in (1, 8, 32, 64):
        register.threshold = threshold
        output = body.encode_frames(body.frame_table[ids])
        rates.append(register.read_activity(body)["read_nonzero_rate"])
        if threshold == 64 and not torch.equal(output, identity):
            raise AssertionError("off threshold altered identity")
    if any(b > a for a, b in zip(rates, rates[1:])):
        raise AssertionError("self-test activity is not monotonic")
    if rates[0] <= rates[1] or rates[1] <= rates[2] or rates[2] != 0.0:
        raise AssertionError(f"unexpected confidence doses: {rates}")
    print(
        f"[SELF-TEST] thresholds=(1,8,32,64) activity={rates} "
        "monotonic=PASS off-exact=PASS"
    )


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
    print("[MODE] frozen 92B q7-confidence dose sweep; no training")
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    print(f"[PLAN] thresholds={THRESHOLDS} windows={EVAL_WINDOWS}")
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
