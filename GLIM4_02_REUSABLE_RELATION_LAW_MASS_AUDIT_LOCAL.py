from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM4_02_REUSABLE_RELATION_LAW_MASS_RESULT_2026-08-28.json"
INPUTS = [
    (
        "GLIM4_01_BOOSTED_RELATION_LAWS_SCALE_25K.json",
        "41093c7928f5c71cc09f8d67e570d533cc78ef3abf945f2fedf2679e1f3d23fd",
    ),
    (
        "GLIM4_01_BOOSTED_RELATION_LAWS_SMALL.json",
        "803cb08cdd09b233f279c3e9a73cadc14d67c7a272e6d3df977f9c0acb0de701",
    ),
    (
        "GLIM4_01_BOOSTED_RELATION_LAWS_SCALE_400K.json",
        "73446a57f8a70978c5682837795df572e2d0d13a5cf4e47e23fff6626f70558a",
    ),
    (
        "GLIM4_01_BOOSTED_RELATION_LAWS_SCALE_1M.json",
        "ced96ca3c43db2302cdff1616be8e7a24050a2b8f354ddcef93eda27d2ff1227",
    ),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exact_relation_delta(arm: dict) -> float:
    return float(arm["causal_relation_residual"]["remove_relation_lane"]["delta_bpc"])


def main() -> None:
    rows = []
    provenance = []
    for filename, expected_sha in INPUTS:
        path = ROOT / filename
        actual_sha = sha256(path)
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA mismatch: {filename}: {actual_sha} != {expected_sha}")
        data = json.loads(path.read_text(encoding="utf-8"))
        true = data["arms"]["TRUE"]
        shuffle = data["arms"]["SHUFFLE"]

        c_true = float(true["choice_bits_per_character"])
        c_shuffle = float(shuffle["choice_bits_per_character"])
        l_true = float(true["learned_choice_bit_bpc"])
        l_shuffle = float(shuffle["learned_choice_bit_bpc"])
        reported_true = float(true["estimated_character_bpc"])
        reported_shuffle = float(shuffle["estimated_character_bpc"])

        length_component = 0.5 * (l_true + l_shuffle) * (c_shuffle - c_true)
        predictor_component = 0.5 * (c_true + c_shuffle) * (l_shuffle - l_true)
        total_gap = reported_shuffle - reported_true
        reconstruction_error = abs((length_component + predictor_component) - total_gap)

        true_relation = exact_relation_delta(true)
        shuffle_relation = exact_relation_delta(shuffle)
        relation_ownership = true_relation - shuffle_relation
        ownership_fraction = relation_ownership / true_relation if true_relation else 0.0

        rows.append(
            {
                "train_characters": int(data["config"]["train_chars"]),
                "true_choice_bits_per_character": c_true,
                "shuffle_choice_bits_per_character": c_shuffle,
                "true_choice_bpc": l_true,
                "shuffle_choice_bpc": l_shuffle,
                "canonical_choice_bpc_advantage": l_shuffle - l_true,
                "true_character_bpc": reported_true,
                "shuffle_character_bpc": reported_shuffle,
                "total_character_bpc_advantage": total_gap,
                "code_length_component": length_component,
                "predictor_component": predictor_component,
                "predictor_share_of_total_gap": predictor_component / total_gap,
                "decomposition_reconstruction_error": reconstruction_error,
                "true_relation_ablation_delta_choice_bpc": true_relation,
                "shuffle_relation_ablation_delta_choice_bpc": shuffle_relation,
                "canonical_relation_ownership_choice_bpc": relation_ownership,
                "canonical_fraction_of_true_relation_gain": ownership_fraction,
            }
        )
        provenance.append({"file": filename, "sha256": actual_sha})

    by_size = {row["train_characters"]: row for row in rows}
    large = [by_size[400_000], by_size[1_000_000]]
    gates = {
        "canonical_choice_bpc_advantage_positive_all_scales": all(
            row["canonical_choice_bpc_advantage"] > 0.0 for row in rows
        ),
        "canonical_choice_bpc_advantage_ge_0_01_at_400k_and_1m": all(
            row["canonical_choice_bpc_advantage"] >= 0.01 for row in large
        ),
        "predictor_share_ge_0_50_at_400k_and_1m": all(
            row["predictor_share_of_total_gap"] >= 0.50 for row in large
        ),
        "relation_ownership_ge_0_01_at_400k_and_1m": all(
            row["canonical_relation_ownership_choice_bpc"] >= 0.01 for row in large
        ),
        "relation_ownership_fraction_ge_0_50_at_400k_and_1m": all(
            row["canonical_fraction_of_true_relation_gain"] >= 0.50 for row in large
        ),
        "decomposition_exact_le_1e_12": all(
            row["decomposition_reconstruction_error"] <= 1e-12 for row in rows
        ),
    }
    scientific_gates = {k: v for k, v in gates.items() if k != "decomposition_exact_le_1e_12"}
    passed = all(scientific_gates.values()) and gates["decomposition_exact_le_1e_12"]

    result = {
        "schema": "GLIM4_02_REUSABLE_RELATION_LAW_MASS_AUDIT_V1",
        "verdict": (
            "PASS_LARGE_REUSABLE_CANONICAL_LAW_MASS"
            if passed
            else "FAIL_LARGE_REUSABLE_CANONICAL_LAW_MASS__MOST_ADVANTAGE_IS_CODE_LENGTH_AND_RELATION_GAIN_IS_GENERIC"
        ),
        "method": {
            "character_bpc_identity": "choice_bits_per_character * choice_bpc",
            "decomposition": "symmetric Oaxaca decomposition",
            "new_training": False,
            "threshold_search": False,
        },
        "scales": rows,
        "gates": gates,
        "provenance": {
            "inputs": provenance,
            "code_sha256": sha256(Path(__file__).resolve()),
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
