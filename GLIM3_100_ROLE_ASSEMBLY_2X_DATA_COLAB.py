#!/usr/bin/env python3
"""GLIM3_100: final paired test of role assembly under genuine 2x data.

Both arms start from the exact GLIM3_31 step-5000 checkpoint and use the same
GLIM3_98 final-layer current|remembered role assembly, initialization,
optimizer restoration, steps, batch, and seed.  The only variable is corpus
exposure: unused first-50M windows versus never-seen second-50M windows.
Evaluation is shared on [90M,100M), with [45M,50M) retained as the old-data
check.  This closes whether data diversity amplifies the healthiest surviving
semantic operator or whether the missing operator is architectural.
"""

import argparse
import json
import os

import torch

import GLIM3_21_COLAB as g21
import GLIM3_30_COLAB as g30
import GLIM3_61_COLAB as g61
import GLIM3_91_COLAB as g91
import GLIM3_94_DATA_SCALE_COLAB as g94
import GLIM3_98_ROLE_SEMANTIC_ASSEMBLY_COLAB as g98


CODE_VERSION = "GLIM3_100_V2_ACTIVE_ROLE_SCHEDULE"
RESULTS_PATH = os.environ.get(
    "GLIM3_100_RESULTS",
    "/content/drive/MyDrive/glim3_100_v2_role_assembly_2x_data_results.json",
)
RUNNER_RESULTS_PATH = os.environ.get(
    "GLIM3_100_RUNNER_RESULTS",
    "/content/drive/MyDrive/glim3_100_v2_role_assembly_2x_data_runner.json",
)
CHECKPOINT_TEMPLATE = os.environ.get(
    "GLIM3_100_CHECKPOINT_TEMPLATE",
    "/content/drive/MyDrive/glim3_100_v2_{arm}_step5500.pt",
)

SEMANTIC_GAIN_GATE = 0.010
BPC_COST_GATE = 0.010
OLD_RETENTION_COST_GATE = 0.020
PREFIX_DROP_GATE = 0.005
ORDER_DROP_GATE = 0.005
SEED = g21.SEED

_BASE_BUILD_MODEL = g30._build_model


def _atomic_json_dump(payload, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def _role_build_model(data, payload):
    model, probe = _BASE_BUILD_MODEL(data, payload)
    g98._replace_final_layer(model, "temporal_roles")
    return model, probe


def _role_optimizers(model, probe, data, payload):
    core_optimizer = torch.optim.AdamW(
        model.parameters(), lr=g94.LEARNING_RATE, weight_decay=0.01
    )
    probe_optimizer = torch.optim.AdamW(
        probe.parameters(), lr=g94.LEARNING_RATE, weight_decay=0.01
    )
    source_model, _ = _BASE_BUILD_MODEL(data, payload)
    copied, source_parameters = g61._copy_optimizer_state_by_name(
        core_optimizer,
        model,
        source_model,
        payload["core_optimizer_state"],
    )
    del source_model
    if copied == 0:
        raise AssertionError("100 restored no source optimizer moments")
    probe_optimizer.load_state_dict(payload["probe_optimizer_state"])
    for optimizer in (core_optimizer, probe_optimizer):
        for group in optimizer.param_groups:
            group["lr"] = g94.LEARNING_RATE
    scaler = (
        torch.amp.GradScaler("cuda", enabled=g21.USE_SCALER)
        if g21.USE_SCALER
        else None
    )
    scaler_state = payload.get("scaler_state")
    if scaler is not None and scaler_state is not None:
        scaler.load_state_dict(scaler_state)
    schedule = {"forward_step": 1}
    g98._set_assembly_scale(model, schedule["forward_step"])

    def advance_role_scale(_optimizer, _args, _kwargs):
        schedule["forward_step"] += 1
        g98._set_assembly_scale(model, schedule["forward_step"])

    core_optimizer.register_step_pre_hook(advance_role_scale)
    return core_optimizer, probe_optimizer, scaler, {
        "restored_parameter_states": copied,
        "source_parameters": source_parameters,
        "new_parameter_tensors": 2,
        "new_parameter_names": [
            "context_layers.5.role_projection.weight",
            "context_layers.5.role_projection.bias",
        ],
        "role_scale_schedule": "forward_step / 250 capped at 0.125",
        "role_scale_first_forward": float(
            g98.ASSEMBLY_FINAL_SCALE / g98.ASSEMBLY_WARMUP_STEPS
        ),
        "role_scale_final_forward": float(g98.ASSEMBLY_FINAL_SCALE),
    }


def _classify(arms):
    old_new = arms["old_50m"]["final"]["new_90_100m"]
    expanded_new = arms["expanded_100m"]["final"]["new_90_100m"]
    old_old = arms["old_50m"]["final"]["old_45_50m"]
    expanded_old = arms["expanded_100m"]["final"]["old_45_50m"]
    generation = arms["expanded_100m"]["final"]["generation"]
    deltas = {
        "new_bpc_expanded_minus_old": float(
            expanded_new["validation"]["glim_bpc"]
            - old_new["validation"]["glim_bpc"]
        ),
        "new_semantic_expanded_minus_old": float(
            expanded_new["semantic_continuation"]["margin_bpc"]
            - old_new["semantic_continuation"]["margin_bpc"]
        ),
        "old_retention_bpc_expanded_minus_old": float(
            expanded_old["validation"]["glim_bpc"]
            - old_old["validation"]["glim_bpc"]
        ),
        "new_prefix_expanded_minus_old": float(
            expanded_new["prefix_dependency"]["prefix_dependency_bpc"]
            - old_new["prefix_dependency"]["prefix_dependency_bpc"]
        ),
        "new_order_expanded_minus_old": float(
            expanded_new["order_dependency"]["order_dependency_bpc"]
            - old_new["order_dependency"]["order_dependency_bpc"]
        ),
    }
    gates = {
        "semantic_amplification": (
            deltas["new_semantic_expanded_minus_old"] >= SEMANTIC_GAIN_GATE
        ),
        "new_bpc_cost": deltas["new_bpc_expanded_minus_old"] <= BPC_COST_GATE,
        "old_retained": (
            deltas["old_retention_bpc_expanded_minus_old"]
            <= OLD_RETENTION_COST_GATE
        ),
        "prefix_retained": (
            deltas["new_prefix_expanded_minus_old"] >= -PREFIX_DROP_GATE
        ),
        "order_retained": (
            deltas["new_order_expanded_minus_old"] >= -ORDER_DROP_GATE
        ),
        "repeat4": generation["repeat4"] <= g91.REPEAT4_GATE,
        "cycle": generation["cycle"] <= g91.CYCLE_GATE,
        "cross6": generation["cross6"] <= g91.CROSS6_GATE,
        "unique": generation["unique"] >= g91.UNIQUE_GATE,
        "parameter_match": (
            arms["old_50m"]["optimizer_audit"]
            == arms["expanded_100m"]["optimizer_audit"]
        ),
    }
    passed = all(gates.values())
    return deltas, gates, (
        "ROLE_ASSEMBLY_2X_DATA_PASS"
        if passed
        else "SEMANTIC_OPERATOR_BOUNDARY_SEALED"
    )


def run(data):
    original_build = g30._build_model
    original_make_optimizers = g94._make_optimizers
    original_results = g94.RESULTS_PATH
    original_checkpoint = g94.CHECKPOINT_TEMPLATE
    original_code_version = g94.CODE_VERSION
    try:
        g30._build_model = _role_build_model
        g94._make_optimizers = _role_optimizers
        g94.RESULTS_PATH = RUNNER_RESULTS_PATH
        g94.CHECKPOINT_TEMPLATE = CHECKPOINT_TEMPLATE
        g94.CODE_VERSION = CODE_VERSION
        runner = g94.run(data)
    finally:
        g30._build_model = original_build
        g94._make_optimizers = original_make_optimizers
        g94.RESULTS_PATH = original_results
        g94.CHECKPOINT_TEMPLATE = original_checkpoint
        g94.CODE_VERSION = original_code_version

    arms = runner["arms"]
    deltas, gates, verdict = _classify(arms)
    additional_xnor = 2 * 256 * 256
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does genuine unseen second-50M exposure amplify the 98 exact-role "
            "semantic assembly enough to survive?"
        ),
        "source_checkpoint": g91.SOURCE_CHECKPOINT_PATH,
        "architecture": {
            "anchor": "GLIM3_31",
            "operator": "GLIM3_98 final-layer current|remembered role assembly",
            "active_horizons": list(g98.ACTIVE_HORIZONS),
            "additional_recurrent_state_bits": 0,
            "additional_xnor_eligible_ops_per_token": additional_xnor,
            "actual_packed_assembly_xnor": 0,
        },
        "data_protocol": runner["data_protocol"],
        "arms": arms,
        "deltas": deltas,
        "gates": gates,
        "verdict": verdict,
        "next": (
            "preserve 98 role assembly as the GLIM3 semantic survivor and confirm longer training"
            if verdict.endswith("PASS")
            else "close data-only rescue; the next GLIM generation needs a new content-selective structural binding operator"
        ),
        "claims": {
            "external_pretrained_model_used": False,
            "duplicated_data": False,
            "glim_frame_input_output_preserved": True,
            "packed_output_binary_executed": True,
            "packed_core_executed": 0,
            "speed_superiority_claimed": False,
            "semantic_success_claimed": verdict.endswith("PASS"),
        },
    }
    _atomic_json_dump(result, RESULTS_PATH)
    old_new = arms["old_50m"]["final"]["new_90_100m"]
    expanded_new = arms["expanded_100m"]["final"]["new_90_100m"]
    print("\n" + "=" * 118)
    print("GLIM3 100 - ROLE ASSEMBLY GENUINE 2X DATA VERDICT")
    print("=" * 118)
    print(
        f"new BPC old={old_new['validation']['glim_bpc']:.4f} "
        f"expanded={expanded_new['validation']['glim_bpc']:.4f} "
        f"delta={deltas['new_bpc_expanded_minus_old']:+.4f}"
    )
    print(
        f"new semantic old={old_new['semantic_continuation']['margin_bpc']:+.4f} "
        f"expanded={expanded_new['semantic_continuation']['margin_bpc']:+.4f} "
        f"delta={deltas['new_semantic_expanded_minus_old']:+.4f}"
    )
    print(
        f"old retention={deltas['old_retention_bpc_expanded_minus_old']:+.4f} "
        f"prefix={deltas['new_prefix_expanded_minus_old']:+.4f} "
        f"order={deltas['new_order_expanded_minus_old']:+.4f}"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {result['next']}")
    print(f"[SAVE] {RESULTS_PATH}")
    return result


def _self_test():
    g94._self_test()
    g98._self_test()
    first_scale = g98.ASSEMBLY_FINAL_SCALE / g98.ASSEMBLY_WARMUP_STEPS
    if not (0.0 < first_scale < g98.ASSEMBLY_FINAL_SCALE):
        raise AssertionError("role assembly warmup schedule is inactive")
    print(
        "[SELF-TEST-100] data boundaries, role full/step invariants, and "
        f"active scale schedule {first_scale:.6f}->{g98.ASSEMBLY_FINAL_SCALE:.3f} passed"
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
    print(
        "[MODE] paired GLIM3_98 role assembly with active 0->1/8 warmup "
        "on old vs genuine second-50M data"
    )
    print(f"[PATH] corpus={g21.CORPUS_PATH}")
    original_data_chars = g21.DATA_CHARS
    try:
        g21.DATA_CHARS = g94.NEW_VAL_END
        data = g21.load_data()
    finally:
        g21.DATA_CHARS = original_data_chars
    run(data)


if __name__ == "__main__":
    main()
