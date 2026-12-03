#!/usr/bin/env python3
"""GLIM3_99: frozen causal test of a persistent binary relational state.

The completed GLIM3_98 role-assembly checkpoint is the sole anchor.  The
control uses its transient current|remembered role message unchanged.  The
candidate changes only the lifetime of that same message: an exact integer
sum and count carry a six-bit relational average across time.  There is no
training, new parameter, new XNOR projection, output change, or decoding
intervention.
"""

import argparse
import copy
import gc
import json
import os

import torch

import GLIM3_21_COLAB as g21
import GLIM3_28_COLAB as g28
import GLIM3_30_COLAB as g30
import GLIM3_91_COLAB as g91
import GLIM3_98_ROLE_SEMANTIC_ASSEMBLY_COLAB as g98


CODE_VERSION = "GLIM3_99"
SOURCE_CHECKPOINT = os.environ.get(
    "GLIM3_99_SOURCE_CHECKPOINT",
    "/content/drive/MyDrive/glim3_98_role_assembly_step5500.pt",
)
RESULTS_PATH = os.environ.get(
    "GLIM3_99_RESULTS",
    "/content/drive/MyDrive/glim3_99_persistent_relational_state_results.json",
)

SEMANTIC_GAIN_GATE = 0.005
BPC_COST_GATE = 0.010
PREFIX_DROP_GATE = 0.005
ORDER_DROP_GATE = 0.005
REPEAT4_GATE = 0.020
CYCLE_GATE = 0.150
CROSS6_GATE = 0.050
UNIQUE_GATE = 0.400
STATE_EFFECT_GATE = 0.010
SEED = g21.SEED


def _atomic_json_dump(payload, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


class PersistentRoleStateLayer(g98.RoleSemanticAssemblyLayer):
    """Carry the exact 98 role message as a cumulative six-bit mean."""

    def __init__(self, dim, active_horizons=g98.ACTIVE_HORIZONS):
        super().__init__(dim, "temporal_roles", active_horizons)
        self._step_relation = None
        self._next_relation = None
        self._last_relation_debug = None

    def _persistent_message(self, message):
        if message.ndim == 3:
            numerator = torch.cumsum(message.float(), dim=1)
            denominator = torch.arange(
                1,
                message.size(1) + 1,
                device=message.device,
                dtype=torch.float32,
            ).view(1, -1, 1)
            persistent = g21.fixed_word(numerator / denominator)
            next_relation = None
        elif message.ndim == 2:
            if self._step_relation is None:
                running_sum = torch.zeros_like(message, dtype=torch.float32)
                count = 0
            else:
                running_sum, count = self._step_relation
            next_sum = running_sum + message.float()
            next_count = int(count) + 1
            persistent = g21.fixed_word(next_sum / float(next_count))
            next_relation = (next_sum, next_count)
        else:
            raise ValueError(f"unexpected role-message rank: {message.ndim}")
        return persistent.to(message.dtype), next_relation

    def _apply_context(self, current, memory):
        base_updated, read_gate = g28.MaskedXNORRelationLayer._apply_context(
            self, current, memory
        )
        message, current_role, remembered_role = self._assembly_message(
            current, memory
        )
        persistent, next_relation = self._persistent_message(message)
        self._next_relation = next_relation
        updated = g21.fixed_word(
            base_updated + float(self.assembly_scale) * persistent
        )
        active = self.relation_horizon_mask.to(torch.bool)
        active_shape = [1] * (message.ndim - 1) + [message.size(-1)]
        active = active.view(*active_shape).expand_as(message)
        if active.any():
            sign_change = (
                torch.sign(persistent[active]) != torch.sign(message[active])
            ).float().mean()
            value_change = (
                persistent[active].float() - message[active].float()
            ).abs().mean()
            confidence = persistent[active].float().abs().mean()
        else:
            zero = message.new_zeros((), dtype=torch.float32)
            sign_change = value_change = confidence = zero
        self._last_relation_debug = {
            "role_disagreement": (
                current_role.detach() != remembered_role.detach()
            ).float().mean(),
            "sign_flip": (
                (updated.detach() >= 0) != (base_updated.detach() >= 0)
            ).float().mean(),
            "persistent_sign_change": sign_change.detach(),
            "persistent_value_change": value_change.detach(),
            "persistent_confidence": confidence.detach(),
        }
        # Reuse GLIM3_98's frozen measurement boundary without changing it.
        self._last_assembly_debug = self._last_relation_debug
        return updated, read_gate

    def step(self, current, identity=None, cache=None, return_diagnostics=False):
        del identity
        if cache is None:
            base_cache = None
            relation_state = None
        else:
            if not isinstance(cache, tuple) or len(cache) != 5:
                raise ValueError(
                    "persistent role cache must be (A, B, position, sum, count)"
                )
            base_cache = cache[:3]
            relation_state = (cache[3], cache[4])
        self._step_relation = relation_state
        self._next_relation = None
        try:
            updated, next_base, diagnostics = g21.GLIMBitMeasureLayer.step(
                self,
                current,
                cache=base_cache,
                return_diagnostics=return_diagnostics,
            )
            if self._next_relation is None:
                raise AssertionError("persistent relation state was not updated")
            next_sum, next_count = self._next_relation
        finally:
            self._step_relation = None
            self._next_relation = None
        if diagnostics is not None and self._last_relation_debug is not None:
            diagnostics.update(self._last_relation_debug)
        return updated, (*next_base, next_sum, next_count), diagnostics


def _load_source_payload(data):
    if not os.path.exists(SOURCE_CHECKPOINT):
        raise FileNotFoundError(f"GLIM3_98 checkpoint not found: {SOURCE_CHECKPOINT}")
    payload = torch.load(SOURCE_CHECKPOINT, map_location="cpu", weights_only=False)
    if payload.get("code_version") != "GLIM3_98":
        raise AssertionError("99 must start from the completed GLIM3_98 checkpoint")
    if payload.get("arm") != "role_assembly" or int(payload.get("step", 0)) != 5_500:
        raise AssertionError("99 source is not the completed role-assembly arm")
    if payload.get("char2idx") != data.char2idx:
        raise AssertionError("99 vocabulary differs from the source checkpoint")
    return payload


def _build(data, source_payload, persistent):
    source31, _, _ = g91._load_source(data)
    model, probe = g30._build_model(data, source31)
    if persistent:
        base_layer = model.context_layers[-1]
        layer = PersistentRoleStateLayer(model.dim).to(g21.DEVICE)
        incompatible = layer.load_state_dict(base_layer.state_dict(), strict=False)
        expected = {"role_projection.weight", "role_projection.bias"}
        if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
            raise AssertionError("unexpected persistent-layer initialization boundary")
        model.context_layers[-1] = layer
    else:
        g98._replace_final_layer(model, "temporal_roles")
    model.load_state_dict(source_payload["model_state"], strict=True)
    probe.load_state_dict(source_payload["probe_state"], strict=True)
    model.requires_grad_(False).eval()
    probe.requires_grad_(False).eval()
    return model, probe


@torch.inference_mode()
def _persistent_diagnostics(model, data):
    layer = model.context_layers[-1]
    if not isinstance(layer, PersistentRoleStateLayer):
        return None
    starts = data.val_starts[:16]
    x, _ = g21.pack_batch(starts, data.val_ids)
    state = model.encode_ids(x)
    for prefix_layer in model.context_layers[:-1]:
        state = prefix_layer(state)
    layer(state)
    debug = layer._last_relation_debug
    if debug is None:
        raise AssertionError("persistent layer emitted no diagnostics")
    return {
        key: float(value.item()) if torch.is_tensor(value) else float(value)
        for key, value in debug.items()
    }


def _measure(data, source_payload, persistent, semantic_pairs):
    model, probe = _build(data, source_payload, persistent)
    g21.verify_binary_invariants(model, len(data.char2idx))
    arm = "persistent" if persistent else "transient"
    measurement = g98._measure(
        model,
        probe,
        data,
        semantic_pairs,
        g98.TRAIN_STEPS,
        f"99-{arm}",
    )
    measurement["persistent_state"] = _persistent_diagnostics(model, data)
    parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    del model, probe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"arm": arm, "measurement": measurement, "parameters": parameters}


def _compare(control, candidate):
    c = control["measurement"]
    p = candidate["measurement"]
    semantic_gain = float(
        p["semantic_continuation"]["margin_bpc"]
        - c["semantic_continuation"]["margin_bpc"]
    )
    bpc_delta = float(p["validation"]["glim_bpc"] - c["validation"]["glim_bpc"])
    prefix_delta = float(
        p["prefix_dependency"]["prefix_dependency_bpc"]
        - c["prefix_dependency"]["prefix_dependency_bpc"]
    )
    order_delta = float(
        p["order_dependency"]["order_dependency_bpc"]
        - c["order_dependency"]["order_dependency_bpc"]
    )
    generation = p["generation"]
    state = p["persistent_state"]
    gates = {
        "semantic_gain": semantic_gain >= SEMANTIC_GAIN_GATE,
        "bpc_cost": bpc_delta <= BPC_COST_GATE,
        "prefix_retained": prefix_delta >= -PREFIX_DROP_GATE,
        "order_retained": order_delta >= -ORDER_DROP_GATE,
        "repeat4": generation["repeat4"] <= REPEAT4_GATE,
        "cycle": generation["cycle"] <= CYCLE_GATE,
        "cross6": generation["cross6"] <= CROSS6_GATE,
        "unique": generation["unique"] >= UNIQUE_GATE,
        "state_causal_effect": state["persistent_value_change"] >= STATE_EFFECT_GATE,
        "parameter_match": control["parameters"] == candidate["parameters"],
    }
    passed = all(gates.values())
    return {
        "semantic_gain_bpc": semantic_gain,
        "bpc_delta": bpc_delta,
        "prefix_delta": prefix_delta,
        "order_delta": order_delta,
        "gates": gates,
        "verdict": (
            "PERSISTENT_RELATIONAL_STATE_SCREEN_PASS"
            if passed
            else "PERSISTENT_RELATIONAL_STATE_SCREEN_REJECT"
        ),
        "next": (
            "GLIM3_100: train the persistent relational state from the 31 anchor"
            if passed
            else "GLIM3_100: seal the missing semantic operator; do not scale transient or persistent sidecars"
        ),
    }


def run(data):
    source_payload = _load_source_payload(data)
    semantic_pairs = g91._build_semantic_pairs(data)
    source_measurements = source_payload.get("measurements", [])
    if not source_measurements or int(source_measurements[-1].get("local_step", -1)) != 500:
        raise AssertionError("98 checkpoint lacks its registered final measurement")
    candidate = _measure(data, source_payload, True, semantic_pairs)
    arms = {
        "transient": {
            "arm": "transient",
            "measurement": copy.deepcopy(source_measurements[-1]),
            "parameters": candidate["parameters"],
            "measurement_reused_from_exact_source_checkpoint": True,
        },
        "persistent": candidate,
    }
    comparison = _compare(arms["transient"], arms["persistent"])
    candidate = arms["persistent"]["measurement"]
    active_dim = 2 * (g21.BINARY_DIM // len(g21.TIME_HORIZONS))
    max_sequence = int(g21.SEQ_LEN)
    counter_bits = max(2, (21 * max_sequence).bit_length() + 1)
    count_bits = max_sequence.bit_length()
    state_bits = active_dim * counter_bits + count_bits
    result = {
        "code_version": CODE_VERSION,
        "question": "Does temporal persistence turn the 98 role signal into semantic gain?",
        "source_checkpoint": SOURCE_CHECKPOINT,
        "training": 0,
        "backward": 0,
        "optimizer": 0,
        "arms": arms,
        "comparison": comparison,
        "persistent_state": {
            "rule": "sum_t = sum_(t-1) + six_bit_role_message; read_t = fixed_word(sum_t / count_t)",
            "logical_bits_per_stream_at_seq_len": int(state_bits),
            "new_parameters": 0,
            "new_xnor_eligible_ops_per_token": 0,
            "actual_packed_state_ops": 0,
        },
        "verdict": comparison["verdict"],
        "next": comparison["next"],
        "claims": {
            "external_pretrained_model_used": False,
            "glim_frame_input_output_preserved": True,
            "packed_output_binary_executed": True,
            "packed_core_executed": 0,
            "semantic_success_claimed": comparison["verdict"].endswith("PASS"),
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)
    c = arms["transient"]["measurement"]
    print("\n" + "=" * 118)
    print("GLIM3 99 - FROZEN PERSISTENT RELATIONAL STATE VERDICT")
    print("=" * 118)
    print(
        f"BPC transient={c['validation']['glim_bpc']:.4f} "
        f"persistent={candidate['validation']['glim_bpc']:.4f} "
        f"delta={comparison['bpc_delta']:+.4f}"
    )
    print(
        f"semantic transient={c['semantic_continuation']['margin_bpc']:+.4f} "
        f"persistent={candidate['semantic_continuation']['margin_bpc']:+.4f} "
        f"gain={comparison['semantic_gain_bpc']:+.4f}"
    )
    print(
        f"prefix delta={comparison['prefix_delta']:+.4f} "
        f"order delta={comparison['order_delta']:+.4f} "
        f"repeat4={candidate['generation']['repeat4']:.4f}"
    )
    print(f"[STATE] {candidate['persistent_state']}")
    print(f"[GATES] {comparison['gates']}")
    print(f"[VERDICT] {comparison['verdict']}")
    print(f"[NEXT] {comparison['next']}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def _self_test():
    torch.manual_seed(SEED + 99099)
    layer = PersistentRoleStateLayer(64).eval()
    layer.assembly_scale = g98.ASSEMBLY_FINAL_SCALE
    current = g21.fixed_word(torch.randn(2, 11, 64))
    with torch.no_grad():
        full = layer(current)
        cache = None
        stepped = []
        for position in range(current.size(1)):
            value, cache, _ = layer.step(current[:, position], cache=cache)
            stepped.append(value)
        stepped = torch.stack(stepped, dim=1)
    error = float((full.float() - stepped.float()).abs().max().item())
    mismatch = float(
        ((full >= 0) != (stepped >= 0)).float().mean().item()
    )
    if error > 1e-5 or mismatch != 0:
        raise AssertionError(
            f"persistent full/step mismatch error={error:.3e} mismatch={mismatch:.3e}"
        )
    debug = layer._last_relation_debug
    if debug is None or float(debug["persistent_value_change"]) <= 0:
        raise AssertionError("persistent state produced no causal difference")
    print(
        f"[SELF-TEST] full-step={error:.2e} mismatch={mismatch:.3e} "
        f"state-effect={float(debug['persistent_value_change']):.4f}"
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
    print("[MODE] frozen 98 transient vs persistent relational-state causal test")
    print(f"[PATH] source={SOURCE_CHECKPOINT}")
    data = g21.load_data()
    run(data)


if __name__ == "__main__":
    main()
