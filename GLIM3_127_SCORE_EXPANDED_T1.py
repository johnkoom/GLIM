"""GLIM3 127: score the expanded T1 sample (126 rows + 127 add-on rows).

126 found T1 (은/는 topic subject + object-predicate distance <= 4) at 88.2%
precision, clearing the 85% gate, but its Wilson lower bound (65.7%) fell 4.3
points short of the 70% gate purely because n=17.

127 adds every remaining T1 row from the sealed 280-row manifest (29 more, for
n=46 cumulative) plus T2 and DERANGED comparison rows, annotated by two fresh
blind agents. The rule is unchanged — only the sample grew. If precision holds
near 88%, the lower bound clears; if it drops below 85%, 126 was small-sample
luck and this file records FAIL without touching the rule.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

MANIFEST_125 = Path("glim3_125s_confirm_hidden_manifest.json")
MANIFEST_127 = Path("glim3_127_addon_hidden_manifest.json")
LABELS = {
    "126": (Path("glim3_125s_annotator_A.json"), Path("glim3_125s_annotator_B.json")),
    "127": (Path("glim3_127_annotator_C.json"), Path("glim3_127_annotator_D.json")),
}
RESULTS = Path("glim3_127_expanded_t1_results.json")

T1_MAX_DISTANCE = 4
T2_MAX_DISTANCE = 10

GATES = {
    "G1_t1_precision": 0.85,
    "G2_t1_minus_t2": 0.10,
    "G3_t1_wilson_lower": 0.70,
    "G4_written_recall": 0.10,
    "G5_deranged_precision_max": 0.10,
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


def tier(entry: dict[str, Any]) -> str:
    if entry["arm"] == "DERANGED":
        return "DERANGED"
    if not entry["is_topic"]:
        return "T3_abstain"
    distance = entry["distance"]
    if distance <= T1_MAX_DISTANCE:
        return "T1_confident"
    if distance <= T2_MAX_DISTANCE:
        return "T2_ordinary"
    return "T3_abstain"


def load(path: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))}


def consensus_of(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """보수 합의: 둘 다 1이어야 1, 판단불가는 하나라도 1이면 1."""
    return {
        blind_id: {
            "id": blind_id,
            **{
                field: min(first[blind_id][field], second[blind_id][field])
                for field in (
                    "same_event", "subject_ok", "object_ok", "predicate_ok"
                )
            },
            "unauditable": max(
                first[blind_id]["unauditable"], second[blind_id]["unauditable"]
            ),
        }
        for blind_id in first if blind_id in second
    }


def summarize(ids: list[str], labels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    usable = [i for i in ids if i in labels and labels[i].get("unauditable") != 1]
    hits = sum(1 for i in usable if correct(labels[i]))
    low, high = wilson(hits, len(usable))
    return {
        "n": len(usable),
        "hits": hits,
        "precision": hits / len(usable) if usable else None,
        "wilson95": [low, high],
    }


def run() -> dict[str, Any]:
    tiers: dict[str, str] = {}
    for path in (MANIFEST_125, MANIFEST_127):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for entry in payload["manifest"]:
            tiers[entry["blind_id"]] = tier(entry)

    labels: dict[str, dict[str, Any]] = {}
    per_round: dict[str, Any] = {}
    for round_name, (first_path, second_path) in LABELS.items():
        if not (first_path.is_file() and second_path.is_file()):
            continue
        first, second = load(first_path), load(second_path)
        shared = [i for i in first if i in second]
        agree = sum(1 for i in shared if correct(first[i]) == correct(second[i]))
        per_round[round_name] = {
            "rows": len(shared),
            "agreement": agree / len(shared) if shared else None,
        }
        labels.update(consensus_of(first, second))

    by_tier: dict[str, list[str]] = {}
    for blind_id, tier_name in tiers.items():
        if blind_id in labels:
            by_tier.setdefault(tier_name, []).append(blind_id)

    out: dict[str, Any] = {
        "code_version": "GLIM3_127_SCORE_EXPANDED_T1_V1",
        "rule": "unchanged from 126; only the sample grew",
        "t1_max_distance": T1_MAX_DISTANCE,
        "gate_thresholds": GATES,
        "annotation_rounds": per_round,
        "tiers": {
            name: summarize(ids, labels) for name, ids in sorted(by_tier.items())
        },
    }

    written = by_tier.get("T1_confident", []) + by_tier.get("T2_ordinary", [])
    out["written_combined"] = summarize(written, labels)

    real_pool = [
        blind_id for blind_id, tier_name in tiers.items()
        if tier_name != "DERANGED"
        and blind_id in labels
        and labels[blind_id].get("unauditable") != 1
        and correct(labels[blind_id])
    ]
    out["recall"] = {
        "real_events_in_sample": len(real_pool),
        "captured": out["written_combined"]["hits"],
        "recall": (
            out["written_combined"]["hits"] / len(real_pool) if real_pool else None
        ),
    }

    def prec(name: str) -> float:
        entry = out["tiers"].get(name)
        value = entry["precision"] if entry else None
        return value if value is not None else 0.0

    t1 = out["tiers"].get("T1_confident", {})
    out["gate_values"] = {
        "G1_t1_precision": prec("T1_confident"),
        "G2_t1_minus_t2": prec("T1_confident") - prec("T2_ordinary"),
        "G3_t1_wilson_lower": t1.get("wilson95", [0, 0])[0],
        "G4_written_recall": out["recall"]["recall"] or 0.0,
        "G5_deranged_precision_max": prec("DERANGED"),
    }
    out["gates"] = {
        key: (
            out["gate_values"][key] <= threshold
            if key.endswith("_max")
            else out["gate_values"][key] >= threshold
        )
        for key, threshold in GATES.items()
    }
    out["passed"] = all(out["gates"].values())
    out["verdict"] = (
        "127_EXPANDED_T1_PASS" if out["passed"] else "127_EXPANDED_T1_FAIL"
    )

    # 126 대비 변화
    out["vs_126"] = {
        "126_t1_n": 17,
        "126_t1_precision": 0.882,
        "126_t1_wilson_lower": 0.657,
        "127_t1_n": t1.get("n"),
        "127_t1_precision": t1.get("precision"),
        "127_t1_wilson_lower": t1.get("wilson95", [None])[0],
    }

    RESULTS.write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out


if __name__ == "__main__":
    result = run()
    print(f"[127] {result['verdict']}\n")
    for name, data in result["annotation_rounds"].items():
        print(f"  {name}차 주석 {data['rows']}행, 채점자 일치율 {data['agreement']:.1%}")
    print()
    for name in ("T1_confident", "T2_ordinary", "T3_abstain", "DERANGED"):
        entry = result["tiers"].get(name)
        if not entry or entry["n"] == 0:
            continue
        print(f"  {name:13s} n={entry['n']:3d} 정밀도 {entry['precision']:6.1%} "
              f"[{entry['wilson95'][0]:.1%},{entry['wilson95'][1]:.1%}]")
    rec = result["recall"]
    print(f"\n  쓴 층 합계 n={result['written_combined']['n']:3d} "
          f"정밀도 {result['written_combined']['precision']:6.1%} "
          f"재현율 {rec['recall']:.1%} ({rec['captured']}/{rec['real_events_in_sample']})")
    print()
    for key, ok in result["gates"].items():
        print(f"  {'PASS' if ok else 'FAIL'} {key:28s} "
              f"{result['gate_values'][key]:+.3f} (문턱 {GATES[key]:+.2f})")
    v = result["vs_126"]
    print(f"\n  [126→127] n {v['126_t1_n']}→{v['127_t1_n']}, "
          f"정밀도 {v['126_t1_precision']:.1%}→{v['127_t1_precision']:.1%}, "
          f"하한 {v['126_t1_wilson_lower']:.1%}→{v['127_t1_wilson_lower']:.1%}")
