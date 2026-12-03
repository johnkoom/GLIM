#!/usr/bin/env python3
"""GLIM3_17: 512-token phase-cycle audit for the GLIM3_16 rotor survivor."""

import json
import os

import numpy as np

import GLIM3_14_COLAB as g14
import GLIM3_16 as g16


CODE_VERSION = "GLIM3_17"
PARETO_PATH = os.environ.get(
    "GLIM3_16_RESULTS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "glim3_16_rotor_pareto_results.json"),
)
RESULTS_PATH = os.environ.get(
    "GLIM3_17_RESULTS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "glim3_17_long_horizon_results.json"),
)
LONG_TOKENS = 512
WINDOW = 128

CONFIGS = (
    {"name": "k16_q8_p8", "top_k": 16, "mass_bits": 8, "phase_bits": 8},
    {"name": "k16_q8_p16", "top_k": 16, "mass_bits": 8, "phase_bits": 16},
    {"name": "k40_q16_p16", "top_k": 40, "mass_bits": 16, "phase_bits": 16},
)


def lag_match(text, lag):
    if len(text) <= lag:
        return 0.0
    left = text[:-lag]
    right = text[lag:]
    return sum(a == b for a, b in zip(left, right)) / max(len(left), 1)


def rolling_metrics(text):
    windows = [text[start : start + WINDOW] for start in range(0, len(text), WINDOW)]
    repeats = [g14.repeat4(window) for window in windows if len(window) >= 4]
    cycles = [g14.suffix_cycle_ratio(window) for window in windows if window]
    return {
        "window_repeat4_mean": g14._mean_or_zero(repeats),
        "window_repeat4_max": max(repeats, default=0.0),
        "window_cycle_mean": g14._mean_or_zero(cycles),
        "window_cycle_max": max(cycles, default=0.0),
        "lag256_match": lag_match(text, 256),
    }


def summarize(runs):
    grouped = {}
    for run in runs:
        grouped.setdefault(run["offset"], []).append(run["continuation"])
    summary = {
        "repeat4": g14._mean_or_zero([run["metrics"]["repeat4"] for run in runs]),
        "cycle": g14._mean_or_zero(
            [run["metrics"]["suffix_cycle_ratio"] for run in runs]
        ),
        "unique": g14._mean_or_zero(
            [run["metrics"]["unique_char_ratio"] for run in runs]
        ),
        "cross6": g14._mean_or_zero(
            [g14.pairwise_ngram_jaccard(texts, width=6) for texts in grouped.values()]
        ),
        "state_unique": g14._mean_or_zero([run["state_unique"] for run in runs]),
        "chosen_nll": g14._mean_or_zero([run["chosen_nll"] for run in runs]),
    }
    for key in (
        "window_repeat4_mean",
        "window_repeat4_max",
        "window_cycle_mean",
        "window_cycle_max",
        "lag256_match",
    ):
        summary[key] = g14._mean_or_zero([run["long_metrics"][key] for run in runs])
    summary["gates"] = {
        "repeat4": summary["repeat4"] <= 0.10,
        "window_repeat4": summary["window_repeat4_max"] <= 0.15,
        "cycle": summary["window_cycle_max"] <= 0.20,
        "lag256": summary["lag256_match"] <= 0.20,
        "cross6": summary["cross6"] <= 0.10,
        "state_unique": summary["state_unique"] >= 0.90,
    }
    summary["pass"] = all(summary["gates"].values())
    return summary


def main():
    if not os.path.exists(PARETO_PATH):
        raise FileNotFoundError(f"GLIM3_16 result not found: {PARETO_PATH}")
    with open(PARETO_PATH, "r", encoding="utf-8") as result_file:
        pareto = json.load(result_file)
    if pareto.get("selected") != "k16_q8_p8":
        raise AssertionError("17 requires the registered GLIM3_16 k16/q8/p8 survivor")

    print(f"[DEVICE] {g14.DEVICE} | AMP={g14.USE_AMP} dtype={g14.AMP_DTYPE}")
    print(f"[MODE] frozen 512-token phase-cycle audit | selected={pareto['selected']}")
    data = g14.load_data()
    model, probe, source_result = g14.load_frozen_source(data)
    del probe
    digest_before = g14._module_digest(model)
    original_tokens = g14.GEN_MAX_NEW_TOKENS
    g14.GEN_MAX_NEW_TOKENS = LONG_TOKENS
    results = {}
    runs_by_config = {}
    try:
        for config in CONFIGS:
            modulus = 1 << config["phase_bits"]
            offsets = (0, modulus // 2)
            weight_lut = g16.make_weight_lut(config["mass_bits"])
            runs = []
            for offset in offsets:
                for prompt in g14.PROMPTS:
                    run = g16.run_config(model, prompt, data, config, offset, weight_lut)
                    run["long_metrics"] = rolling_metrics(run["continuation"])
                    runs.append(run)
                    if offset == 0:
                        text = run["text"]
                        preview = text[:260] + " ... [TAIL] ... " + text[-120:]
                        print(f"[17-GEN/{config['name']}] {preview}")
            summary = summarize(runs)
            results[config["name"]] = {"configuration": config, **summary}
            runs_by_config[config["name"]] = runs
            print(
                f"[17-LONG/{config['name']}] repeat4={summary['repeat4']:.4f} "
                f"win-max={summary['window_repeat4_max']:.4f} "
                f"cycle-max={summary['window_cycle_max']:.4f} "
                f"lag256={summary['lag256_match']:.4f} cross6={summary['cross6']:.4f} "
                f"state-unique={summary['state_unique']:.4f} pass={summary['pass']}"
            )
    finally:
        g14.GEN_MAX_NEW_TOKENS = original_tokens

    if g14._module_digest(model) != digest_before:
        raise AssertionError("17 mutated the frozen source model")
    selected = None
    for name in ("k16_q8_p8", "k16_q8_p16", "k40_q16_p16"):
        if results[name]["pass"]:
            selected = name
            break
    verdict = "LONG_HORIZON_ROTOR_PASS" if selected else "LONG_HORIZON_ROTOR_FAIL"
    next_step = (
        f"GLIM3_18: deterministic replay and finite-precision audit for {selected}"
        if selected
        else "reject the rotor as a short-horizon decoding artifact"
    )
    result = {
        "code_version": CODE_VERSION,
        "source_checkpoint": g14.SOURCE_CHECKPOINT_PATH,
        "source_result": source_result,
        "pareto_source": PARETO_PATH,
        "long_tokens": LONG_TOKENS,
        "config_results": results,
        "selected": selected,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "training": 0,
            "backward": 0,
            "optimizer": 0,
            "random_calls": 0,
            "packed_xnor_executed": 0,
        },
        "runs": runs_by_config,
    }
    g14._atomic_json_dump(result, RESULTS_PATH)
    print("\n" + "=" * 118)
    print("GLIM3 17 - LONG-HORIZON ROTOR VERDICT")
    print("=" * 118)
    print(f"selected={selected} horizon={LONG_TOKENS}")
    if selected:
        winner = results[selected]
        print(
            f"repeat4={winner['repeat4']:.4f} window-max={winner['window_repeat4_max']:.4f} "
            f"cycle-max={winner['window_cycle_max']:.4f} lag256={winner['lag256_match']:.4f} "
            f"state-unique={winner['state_unique']:.4f}"
        )
    print("training=0 | backward=0 | optimizer=0 | packed-XNOR executed=0")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {RESULTS_PATH}")


if __name__ == "__main__":
    main()
