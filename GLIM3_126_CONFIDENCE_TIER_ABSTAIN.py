"""GLIM3 126: confidence tiers with abstention (methodology ported from GLIM1 60G).

60G reached 24/24 on natural role reading not through a new component but through
a decision rule: try the confident layer first, fall back, and ABSTAIN when no
layer is confident. GLIM3's event writer has no abstention — it writes every row
the rule matches, including the marginal ones.

126 splits the already-confirmed rule into tiers by object-predicate distance and
measures the precision/recall trade:

    T1 confident : 은/는 topic subject + distance <= 4
    T2 ordinary  : 은/는 topic subject + distance 5..10
    T3 abstain   : distance > 10, or 이/가 nominative, or anything else

Reuses the sealed 125 blind labels (same 80 rows, same two annotators) — only the
tier assignment is new, so no label contamination. Gates are frozen in
GLIM3_126_확신층_보류_실험카드.md before this file was run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

MANIFEST = Path("glim3_125s_confirm_hidden_manifest.json")
ANNOTATOR_A = Path("glim3_125s_annotator_A.json")
ANNOTATOR_B = Path("glim3_125s_annotator_B.json")
RESULTS = Path("glim3_126_confidence_tier_results.json")

T1_MAX_DISTANCE = 4
T2_MAX_DISTANCE = 10

GATES = {
    "G1_t1_precision": 0.85,
    "G2_t1_minus_t2": 0.10,
    "G3_t1_wilson_lower": 0.70,
    "G4_written_recall": 0.10,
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
    """카드에 봉인된 층 규칙. DERANGED는 대조군이므로 층 계산에서 제외."""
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


def score(tiers: dict[str, str], labels: dict[str, dict[str, Any]],
          name: str) -> dict[str, Any]:
    by_tier: dict[str, list[str]] = {}
    for blind_id, tier_name in tiers.items():
        by_tier.setdefault(tier_name, []).append(blind_id)

    out: dict[str, Any] = {"annotator": name, "tiers": {}}
    for tier_name, ids in sorted(by_tier.items()):
        out["tiers"][tier_name] = summarize(ids, labels)

    written = by_tier.get("T1_confident", []) + by_tier.get("T2_ordinary", [])
    out["written_combined"] = summarize(written, labels)

    # 재현율 분모: 이 표본에서 채점자가 정답이라 본 모든 사건
    # (DERANGED 제외 — 인위적으로 망가뜨린 행)
    real_pool = [
        blind_id for blind_id, tier_name in tiers.items()
        if tier_name != "DERANGED"
        and blind_id in labels
        and labels[blind_id].get("unauditable") != 1
        and correct(labels[blind_id])
    ]
    written_hits = out["written_combined"]["hits"]
    out["recall"] = {
        "real_events_in_sample": len(real_pool),
        "captured_by_written_tiers": written_hits,
        "recall": written_hits / len(real_pool) if real_pool else None,
    }

    def prec(tier_name: str) -> float:
        entry = out["tiers"].get(tier_name)
        value = entry["precision"] if entry else None
        return value if value is not None else 0.0

    t1 = out["tiers"].get("T1_confident", {})
    out["gate_values"] = {
        "G1_t1_precision": prec("T1_confident"),
        "G2_t1_minus_t2": prec("T1_confident") - prec("T2_ordinary"),
        "G3_t1_wilson_lower": t1.get("wilson95", [0, 0])[0],
        "G4_written_recall": out["recall"]["recall"] or 0.0,
    }
    out["gates"] = {
        key: out["gate_values"][key] >= threshold
        for key, threshold in GATES.items()
    }
    out["passed"] = all(out["gates"].values())
    return out


def run() -> dict[str, Any]:
    hidden = json.loads(MANIFEST.read_text(encoding="utf-8"))
    tiers = {m["blind_id"]: tier(m) for m in hidden["manifest"]}

    a, b = load(ANNOTATOR_A), load(ANNOTATOR_B)
    consensus = {
        blind_id: {
            "id": blind_id,
            "same_event": min(a[blind_id]["same_event"], b[blind_id]["same_event"]),
            "subject_ok": min(a[blind_id]["subject_ok"], b[blind_id]["subject_ok"]),
            "object_ok": min(a[blind_id]["object_ok"], b[blind_id]["object_ok"]),
            "predicate_ok": min(
                a[blind_id]["predicate_ok"], b[blind_id]["predicate_ok"]
            ),
            "unauditable": max(
                a[blind_id]["unauditable"], b[blind_id]["unauditable"]
            ),
        }
        for blind_id in a if blind_id in b
    }

    tier_counts: dict[str, int] = {}
    for tier_name in tiers.values():
        tier_counts[tier_name] = tier_counts.get(tier_name, 0) + 1

    payload = {
        "code_version": "GLIM3_126_CONFIDENCE_TIER_ABSTAIN_V1",
        "ported_from": "GLIM1 60G decision rule (tiered fallback + abstain)",
        "t1_max_distance": T1_MAX_DISTANCE,
        "t2_max_distance": T2_MAX_DISTANCE,
        "gate_thresholds": GATES,
        "tier_counts": tier_counts,
        "reused_labels": "sealed 125 blind labels (A/B), tiers newly computed",
        "per_annotator": {
            "A": score(tiers, a, "A"),
            "B": score(tiers, b, "B"),
            "CONSENSUS": score(tiers, consensus, "CONSENSUS(strict AND)"),
        },
    }
    payload["verdict"] = (
        "126_CONFIDENCE_TIER_PASS"
        if payload["per_annotator"]["CONSENSUS"]["passed"]
        else "126_CONFIDENCE_TIER_FAIL"
    )
    RESULTS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    result = run()
    print(f"[126] {result['verdict']}")
    print(f"  층 분포: {result['tier_counts']}\n")
    for name, data in result["per_annotator"].items():
        print(f"[{name}] passed={data['passed']}")
        for tier_name in ("T1_confident", "T2_ordinary", "T3_abstain", "DERANGED"):
            entry = data["tiers"].get(tier_name)
            if not entry or entry["n"] == 0:
                continue
            print(f"    {tier_name:13s} n={entry['n']:3d} "
                  f"정밀도 {entry['precision']:6.1%} "
                  f"[{entry['wilson95'][0]:.1%},{entry['wilson95'][1]:.1%}]")
        rec = data["recall"]
        print(f"    쓴 층 합계  n={data['written_combined']['n']:3d} "
              f"정밀도 {data['written_combined']['precision']:6.1%} "
              f"재현율 {rec['recall']:.1%} "
              f"({rec['captured_by_written_tiers']}/{rec['real_events_in_sample']})")
        for key, ok in data["gates"].items():
            print(f"    {'PASS' if ok else 'FAIL'} {key:20s} "
                  f"{data['gate_values'][key]:+.3f} (문턱 {GATES[key]:+.2f})")
        print()
