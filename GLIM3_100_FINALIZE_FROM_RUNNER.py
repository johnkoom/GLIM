#!/usr/bin/env python3
"""Finalize GLIM3_100 from its completed paired runner JSON without retraining."""

import json

import GLIM3_100_ROLE_ASSEMBLY_2X_DATA_COLAB as g100


def main():
    with open(g100.RUNNER_RESULTS_PATH, "r", encoding="utf-8") as handle:
        runner = json.load(handle)
    arms = runner.get("arms", runner.get("completed_arms", {}))
    if set(arms) != {"old_50m", "expanded_100m"}:
        raise AssertionError("GLIM3_100 paired arms are incomplete")
    for arm_name, arm in arms.items():
        history = arm.get("history", [])
        if not history or int(history[-1].get("step", -1)) != g100.g94.TRAIN_STEPS:
            raise AssertionError(f"GLIM3_100 arm is not complete: {arm_name}")
    # Keep recovery compatible with the already-uploaded pre-fix g100 module.
    for arm in arms.values():
        arm["parameters"] = arm["optimizer_audit"]

    deltas, gates, verdict = g100._classify(arms)
    additional_xnor = 2 * 256 * 256
    result = {
        "code_version": g100.CODE_VERSION,
        "status": "FINALIZED_FROM_COMPLETED_RUNNER",
        "recovery_reason": "original finalizer read a nonexistent top-level parameters field",
        "question": (
            "Does genuine unseen second-50M exposure amplify the 98 exact-role "
            "semantic assembly enough to survive?"
        ),
        "source_checkpoint": g100.g91.SOURCE_CHECKPOINT_PATH,
        "architecture": {
            "anchor": "GLIM3_31",
            "operator": "GLIM3_98 final-layer current|remembered role assembly",
            "active_horizons": list(g100.g98.ACTIVE_HORIZONS),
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
    g100._atomic_json_dump(result, g100.RESULTS_PATH)

    old_new = arms["old_50m"]["final"]["new_90_100m"]
    expanded_new = arms["expanded_100m"]["final"]["new_90_100m"]
    print("=" * 118)
    print("GLIM3 100 - RECOVERED ROLE ASSEMBLY GENUINE 2X DATA VERDICT")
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
    print(f"[SAVE] {g100.RESULTS_PATH}")


if __name__ == "__main__":
    main()
