#!/usr/bin/env python3
"""Finalize GLIM3_98 from its completed paired checkpoints without retraining."""

import json
import os

import torch

import GLIM3_98_ROLE_SEMANTIC_ASSEMBLY_COLAB_v2 as g98


def _load_arm(arm):
    path = g98.CHECKPOINT_TEMPLATE.format(arm=arm)
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing completed GLIM3_98 checkpoint: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != g98.CODE_VERSION or payload.get("arm") != arm:
        raise AssertionError(f"checkpoint identity mismatch: {path}")
    measurements = payload.get("measurements", [])
    if not measurements or int(measurements[-1].get("local_step", -1)) != g98.TRAIN_STEPS:
        raise AssertionError(f"checkpoint is not a completed 500-step arm: {path}")
    parameter_words = sum(
        int(value.numel()) for value in payload["model_state"].values()
    )
    return {
        "arm": arm,
        "measurements": measurements,
        "history": payload.get("history", []),
        "checkpoint": path,
        "stopped_early": False,
        "optimizer_restore": {"recovered_from_completed_checkpoint": True},
        "parameters": parameter_words,
    }


def main():
    arms = {
        arm: _load_arm(arm) for arm in ("control", "role_assembly")
    }
    source_bpc = float(
        arms["control"]["measurements"][0]["validation"]["glim_bpc"]
    )
    source_final = {"validation": {"glim_bpc": source_bpc}}
    comparison = g98._compare(
        arms["control"], arms["role_assembly"], source_final
    )
    final = arms["role_assembly"]["measurements"][-1]
    control = arms["control"]["measurements"][-1]
    active_dim = 2 * (g98.g21.BINARY_DIM // len(g98.g21.TIME_HORIZONS))
    additional_xnor = 2 * active_dim * active_dim
    result = {
        "code_version": g98.CODE_VERSION,
        "status": "FINALIZED_FROM_COMPLETED_CHECKPOINTS",
        "recovery_reason": "original finalizer used cross_prompt_jaccard instead of cross6",
        "question": "Can exact current|remembered roles form a useful binary semantic assembly?",
        "source": {
            "checkpoint": g98.g91.SOURCE_CHECKPOINT_PATH,
            "result": g98.g91.SOURCE_RESULTS_PATH,
            "bpc": source_bpc,
        },
        "branch": {
            "placement": "final_context_layer_only",
            "active_horizons": list(g98.ACTIVE_HORIZONS),
            "control_source": "current|current",
            "candidate_source": "current|remembered",
            "final_scale": g98.ASSEMBLY_FINAL_SCALE,
            "warmup_steps": g98.ASSEMBLY_WARMUP_STEPS,
            "additional_recurrent_state_bits": 0,
            "additional_xnor_eligible_ops_per_token": int(additional_xnor),
            "actual_packed_assembly_xnor": 0,
        },
        "arms": arms,
        "comparison": comparison,
        "verdict": comparison["verdict"],
        "next": comparison["next"],
        "claims": {
            "external_pretrained_model_used": False,
            "glim_frame_input_output_preserved": True,
            "packed_output_binary_executed": True,
            "packed_core_executed": 0,
            "speed_superiority_claimed": False,
            "semantic_success_claimed": comparison["verdict"].endswith("PASS"),
        },
    }
    g98._atomic_json_dump(result, g98.RESULTS_PATH)
    print("=" * 118)
    print("GLIM3 98 - RECOVERED ROLE SEMANTIC ASSEMBLY VERDICT")
    print("=" * 118)
    print(
        f"BPC control={control['validation']['glim_bpc']:.4f} "
        f"candidate={final['validation']['glim_bpc']:.4f} "
        f"delta={comparison['bpc_delta_vs_control']:+.4f}"
    )
    print(
        f"semantic control={control['semantic_continuation']['margin_bpc']:+.4f} "
        f"candidate={final['semantic_continuation']['margin_bpc']:+.4f} "
        f"gain={comparison['semantic_final_gain_bpc']:+.4f} "
        f"DID={comparison['semantic_difference_in_differences_bpc']:+.4f}"
    )
    print(
        f"prefix delta={comparison['prefix_delta']:+.4f} "
        f"order delta={comparison['order_delta']:+.4f} "
        f"repeat4={final['generation']['repeat4']:.4f} "
        f"cross6={final['generation']['cross6']:.4f}"
    )
    print(f"[GATES] {comparison['gates']}")
    print(f"[VERDICT] {comparison['verdict']}")
    print(f"[NEXT] {comparison['next']}")
    print(f"[SAVE] {g98.RESULTS_PATH}")


if __name__ == "__main__":
    main()
