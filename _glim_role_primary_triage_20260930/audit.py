"""Read-only cross-experiment arithmetic for the surface-role investment decision."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = {
    "b16b": ROOT / "_glim_event_broadcast_b16b_20260930/RESULT.json",
    "b17a": ROOT / "_glim_explicit_role_return_b17a_20260930/RESULT.json",
    "b17c": ROOT / "_glim_explicit_recency_b17c_20260930/RESULT.json",
    "b19": ROOT / "_glim_srl_candidate_pool_b19_20260930/RESULT.json",
    "b19_posthoc": ROOT / "_glim_srl_candidate_pool_b19_20260930/POSTHOC_CAUSE.json",
    "rpc100m": ROOT / "_glim_rpc_headroom_20260930/RESULT.json",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data = {name: json.loads(path.read_text(encoding="utf8")) for name,path in SOURCES.items()}
    b16, b17a, b17c, b19, post, rpc = (data[k] for k in SOURCES)
    assert b16["status"] == "LIMITED_OR_NONDIRECTIONAL_SIGNAL"
    assert b17a["status"] == "INPUT_GATE_PASS"
    assert b17c["status"] == "LIMITED_REPLICATION"
    assert b19["status"] == "PAIR_ORACLE_LIMITED"
    assert post["gold_opportunities"] == b19["counts"]["gold_final_AGT_THM"]
    assert post["categories"]["MATCH"] == b19["counts"]["gold_oracle_AGT_THM"]
    subset = b16["groups"]["unseen_binding"]
    role = subset["ROLE_bits_per_word_start"]
    swap = subset["SWAP_bits_per_word_start"]
    undir = subset["UNDIR_bits_per_word_start"]
    positives = b17a["metrics"]["S_first_events"] + b17a["metrics"]["O_first_events"]
    starts = b17a["metrics"]["following_hangul_word_starts"]
    gain = b17c["gains_bits_per_event"]
    ci = b17c["document_bootstrap_95pct"]
    threshold = b17c["thresholds"]
    b17_pass = (gain["all_genre_minus_recency"] >= threshold["all_genre_minus_recency"]
                and ci["all_genre_minus_recency"]["lower_2p5"] > 0
                and gain["positive_genre_minus_recency"] >= threshold["positive_genre_minus_recency"]
                and ci["positive_genre_minus_recency"]["lower_2p5"] > 0)
    oracle = b19["rates"]["oracle_distinct_same_matched"]
    missed = post["gold_opportunities"] - post["categories"]["MATCH"]
    metrics = {
        "b16_role_bits_per_word_start": role,
        "b16_swap_bits_per_word_start": swap,
        "b16_undir_bits_per_word_start": undir,
        "b16_role_minus_undir_bits_per_word_start": role - undir,
        "b16_role_better_than_both_direction_controls": role < swap and role < undir,
        "b16_qualified_word_starts": b16["groups"]["qualified_all"]["word_starts"],
        "b16_all_eval_word_starts": b16["eval_all_word_starts"],
        "b16_qualified_word_start_share": b16["groups"]["qualified_all"]["word_starts"] / b16["eval_all_word_starts"],
        "b16_partial_first_syllable_gain_per_raw_character": b16["qualified_role_gain_bits_per_raw_character"],
        "b17a_first_explicit_returns": positives,
        "b17a_following_hangul_word_starts": starts,
        "b17a_first_return_per_word_start": positives / starts,
        "b17c_all_gain_bits_per_event": gain["all_genre_minus_recency"],
        "b17c_all_gain_threshold": threshold["all_genre_minus_recency"],
        "b17c_all_document_ci_lower": ci["all_genre_minus_recency"]["lower_2p5"],
        "b17c_positive_gain_bits_per_event": gain["positive_genre_minus_recency"],
        "b17c_positive_gain_threshold": threshold["positive_genre_minus_recency"],
        "b17c_positive_document_ci_lower": ci["positive_genre_minus_recency"]["lower_2p5"],
        "b17c_replication_gate_pass": b17_pass,
        "b19_distinct_oracle": oracle,
        "b19_oracle_gate_met": oracle >= .5,
        "b19_gold_missed": missed,
        "b19_no_legal_pair": post["categories"]["NO_LEGAL_PAIR"],
        "b19_no_legal_pair_fraction_of_missed": post["categories"]["NO_LEGAL_PAIR"] / missed,
        "rpc100m_existing_gap_bpc_different_benchmark": rpc["gap_bpc"],
    }
    primary = (metrics["b16_role_better_than_both_direction_controls"]
               or metrics["b17c_replication_gate_pass"]
               or metrics["b19_oracle_gate_met"])
    outcome = {
        "kind": "posthoc_cross_experiment_investment_triage",
        "source_sha256": {name:sha(path) for name,path in SOURCES.items()},
        "metrics": metrics,
        "decision": "SURFACE_ROLE_NOT_PRIMARY_ENGINE_ON_CURRENT_EVIDENCE" if not primary else "SURFACE_ROLE_RECONSIDER",
        "preserved_signal": "B-16b generic predicate and undirected copy improve first-syllable partial loss",
        "next_requirement": "high-mass pre-outcome relation learning evaluated on normalized original-text loss, with undirected/recency and bit-structure controls",
        "scope_warning": "B-16/B-17/B-19 and RPC100M use different tasks or corpora; their BPC values are not subtracted or treated as a strict common-scale bound",
    }
    (HERE / "RESULT.json").write_text(json.dumps(outcome,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(outcome,ensure_ascii=False))


if __name__ == "__main__":
    main()
