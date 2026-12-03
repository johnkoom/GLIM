"""GLIM3 125: score the confirmation with two independent blind annotators.

Two agents (A, B) labelled the same 80 blind rows without knowing the rule, the
arm assignment, the distance condition, or each other's answers. This script:

  1. measures A/B agreement (is the task itself stable?)
  2. runs the DERANGED trap check (an annotator who says "correct" on rows whose
     subject was swapped in from another sentence was not paying attention)
  3. unblinds the arms and scores the pre-registered gates from
     GLIM3_125_확증_실험카드.md

Correct = same_event AND subject_ok AND object_ok AND predicate_ok, all 1.
Rows flagged unauditable by either annotator are excluded from scoring.

Gates (frozen before annotation, not adjustable after):
  G1 MAIN precision >= 80%
  G2 MAIN precision Wilson 95% lower bound >= 65%
  G3 MAIN - NO_DIST >= +5%p   (the real question: does distance contribute?)
  G4 MAIN - NO_RULE >= +20%p
  G5 MAIN - DERANGED >= +40%p
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

MANIFEST = Path("glim3_125s_confirm_hidden_manifest.json")
ANNOTATOR_A = Path("glim3_125s_annotator_A.json")
ANNOTATOR_B = Path("glim3_125s_annotator_B.json")
RESULTS = Path("glim3_125_confirmation_results.json")

GATES = {
    "G1_main_precision": 0.80,
    "G2_wilson_lower": 0.65,
    "G3_main_minus_nodist": 0.05,
    "G4_main_minus_norule": 0.20,
    "G5_main_minus_deranged": 0.40,
}


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def correct(row: dict[str, Any]) -> bool:
    return all(
        row.get(key) == 1
        for key in ("same_event", "subject_ok", "object_ok", "predicate_ok")
    )


def load(path: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))}


def score(arms: dict[str, str], labels: dict[str, dict[str, Any]],
          name: str) -> dict[str, Any]:
    by_arm: dict[str, list[bool]] = {}
    for blind_id, arm in arms.items():
        row = labels.get(blind_id)
        if row is None or row.get("unauditable") == 1:
            continue
        by_arm.setdefault(arm, []).append(correct(row))

    out: dict[str, Any] = {"annotator": name, "arms": {}}
    for arm, values in by_arm.items():
        hits, n = sum(values), len(values)
        low, high = wilson(hits, n)
        out["arms"][arm] = {
            "n": n, "hits": hits,
            "precision": hits / n if n else None,
            "wilson95": [low, high],
        }

    def prec(arm: str) -> float:
        entry = out["arms"].get(arm)
        return entry["precision"] if entry and entry["precision"] is not None else 0.0

    main = out["arms"].get("MAIN", {})
    out["gate_values"] = {
        "G1_main_precision": prec("MAIN"),
        "G2_wilson_lower": main.get("wilson95", [0, 0])[0],
        "G3_main_minus_nodist": prec("MAIN") - prec("NO_DIST"),
        "G4_main_minus_norule": prec("MAIN") - prec("NO_RULE"),
        "G5_main_minus_deranged": prec("MAIN") - prec("DERANGED"),
    }
    out["gates"] = {
        key: out["gate_values"][key] >= threshold
        for key, threshold in GATES.items()
    }
    out["passed"] = all(out["gates"].values())
    return out


def run() -> dict[str, Any]:
    hidden = json.loads(MANIFEST.read_text(encoding="utf-8"))
    arms = {m["blind_id"]: m["arm"] for m in hidden["manifest"]}

    annotators = {"A": load(ANNOTATOR_A)}
    if ANNOTATOR_B.is_file():
        annotators["B"] = load(ANNOTATOR_B)

    payload: dict[str, Any] = {
        "code_version": "GLIM3_125_SCORE_TRIANGULATION_V1",
        "card_sha256": hidden["card_sha256"],
        "arm_counts": hidden["arm_counts"],
        "gate_thresholds": GATES,
        "per_annotator": {},
    }

    # A/B 일치율 + 함정 검사
    if len(annotators) == 2:
        a, b = annotators["A"], annotators["B"]
        shared = [i for i in a if i in b]
        agree = sum(1 for i in shared if correct(a[i]) == correct(b[i]))
        payload["inter_annotator"] = {
            "shared_rows": len(shared),
            "agreement": agree / len(shared) if shared else None,
            "per_field_agreement": {
                field: sum(
                    1 for i in shared if a[i].get(field) == b[i].get(field)
                ) / len(shared)
                for field in (
                    "same_event", "subject_ok", "object_ok", "predicate_ok"
                )
            },
        }
        disagreed = [i for i in shared if correct(a[i]) != correct(b[i])]
        payload["inter_annotator"]["disagreed_ids"] = disagreed

    # 함정 검사: DERANGED 팔에서 correct를 준 비율(낮을수록 성실)
    payload["trap_check"] = {}
    for name, labels in annotators.items():
        deranged = [
            blind_id for blind_id, arm in arms.items() if arm == "DERANGED"
        ]
        false_positive = sum(
            1 for blind_id in deranged
            if blind_id in labels and correct(labels[blind_id])
        )
        payload["trap_check"][name] = {
            "deranged_rows": len(deranged),
            "marked_correct": false_positive,
            "false_positive_rate": (
                false_positive / len(deranged) if deranged else None
            ),
        }

    for name, labels in annotators.items():
        payload["per_annotator"][name] = score(arms, labels, name)

    # 합의 라벨(양쪽 다 correct일 때만 correct)로도 채점
    if len(annotators) == 2:
        consensus = {}
        for blind_id in annotators["A"]:
            if blind_id not in annotators["B"]:
                continue
            a_row, b_row = annotators["A"][blind_id], annotators["B"][blind_id]
            consensus[blind_id] = {
                "id": blind_id,
                "same_event": min(a_row["same_event"], b_row["same_event"]),
                "subject_ok": min(a_row["subject_ok"], b_row["subject_ok"]),
                "object_ok": min(a_row["object_ok"], b_row["object_ok"]),
                "predicate_ok": min(
                    a_row["predicate_ok"], b_row["predicate_ok"]
                ),
                "unauditable": max(
                    a_row["unauditable"], b_row["unauditable"]
                ),
            }
        payload["per_annotator"]["CONSENSUS"] = score(
            arms, consensus, "CONSENSUS(strict AND)"
        )

    RESULTS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    result = run()
    if "inter_annotator" in result:
        ia = result["inter_annotator"]
        print(f"[A/B 일치율] {ia['agreement']:.1%} ({ia['shared_rows']}행)")
        for field, value in ia["per_field_agreement"].items():
            print(f"    {field:14s} {value:.1%}")
    print("\n[함정 검사] DERANGED에서 correct 준 비율 (낮을수록 성실)")
    for name, trap in result["trap_check"].items():
        rate = trap["false_positive_rate"]
        print(f"    {name}: {trap['marked_correct']}/{trap['deranged_rows']}"
              f" = {rate:.1%}" if rate is not None else f"    {name}: NA")
    for name, data in result["per_annotator"].items():
        print(f"\n[{name}] passed={data['passed']}")
        for arm in ("MAIN", "NO_DIST", "NO_RULE", "DERANGED"):
            entry = data["arms"].get(arm)
            if not entry:
                continue
            print(f"    {arm:9s} n={entry['n']:3d} "
                  f"정밀도 {entry['precision']:6.1%} "
                  f"[{entry['wilson95'][0]:.1%},{entry['wilson95'][1]:.1%}]")
        for key, ok in data["gates"].items():
            print(f"    {'PASS' if ok else 'FAIL'} {key:26s} "
                  f"{data['gate_values'][key]:+.3f} (문턱 {GATES[key]:+.2f})")
