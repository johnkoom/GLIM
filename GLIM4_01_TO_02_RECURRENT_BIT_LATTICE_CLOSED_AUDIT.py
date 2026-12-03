#!/usr/bin/env python3
"""Strict closed-vocabulary audit for frozen recurrent bit-lattice checkpoints."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import GLIM4_01_SEQUENTIAL_JAMO_CLOSED_PROJECTION_AUDIT as closed
import GLIM4_01_SEQUENTIAL_JAMO_GRAMMAR_LOCAL as joint
import GLIM4_01_TO_02_GLIM_FIELD_CONV_LOCAL as field
import GLIM4_01_TO_02_RECURRENT_BIT_LATTICE_LOCAL as lattice
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM4_01_TO_02_RECURRENT_BIT_LATTICE_CLOSED_100K.json"
CHECKPOINTS = {
    "TRUE": ROOT / "GLIM4_01_TO_02_RECURRENT_BIT_LATTICE_TRUE_100K.pt",
    "TOKEN": ROOT / "GLIM4_01_TO_02_RECURRENT_BIT_LATTICE_TOKEN_100K.pt",
}


def load(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    frames = checkpoint["frames"]
    hangul, cho, jung, jong, special, special_count = joint.frame_targets(frames)
    cb, jb, tb = joint.component_bits()
    sb = np.asarray([[int(bit) for bit in format(i + 1, "05b")] for i in range(special_count)], dtype=np.float32)
    candidates = {
        "cho": torch.from_numpy(cb).to(device), "jung": torch.from_numpy(jb).to(device),
        "jong": torch.from_numpy(tb).to(device), "special": torch.from_numpy(sb).to(device),
    }
    maps = {
        "hangul": torch.from_numpy(hangul).to(device), "cho": torch.from_numpy(cho).to(device),
        "jung": torch.from_numpy(jung).to(device), "jong": torch.from_numpy(jong).to(device),
        "special": torch.from_numpy(special).to(device),
    }
    model = lattice.RecurrentBitLattice(int(checkpoint["config"]["channels"]), special_count).to(device)
    incompatible = model.load_state_dict(checkpoint["model_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(incompatible)
    bits = torch.from_numpy(field.frame_bits(frames)).to(device)
    return model, bits, maps, candidates, checkpoint


@torch.no_grad()
def evaluate(model, ids, bits, maps, candidates, chunk=256):
    model.eval()
    state = None
    previous = None
    rows = []
    for left in range(0, len(ids) - 1, chunk):
        right = min(left + chunk, len(ids) - 1)
        hidden, state, previous = model.encode(
            bits[ids[left:right]].unsqueeze(0), state, previous
        )
        logp = closed.token_log_probabilities_from_outputs(
            model, model.outputs_from_hidden(hidden), maps, candidates
        )[0]
        targets = ids[left + 1 : right + 1]
        loss = torch.logsumexp(logp, dim=1) - logp[
            torch.arange(len(targets), device=ids.device), targets
        ]
        rows.append(loss.cpu())
    losses = torch.cat(rows)
    return float(losses.mean() / math.log(2.0)), bool(torch.isfinite(losses).all())


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    device = torch.device("cuda:0")
    cache_path = ROOT / "glim_61_corpus_cache_50m.npz"
    cache = np.load(cache_path, allow_pickle=True)
    test = cache["val"].astype(np.int64, copy=False)[:25_000]
    ids = torch.from_numpy(test.copy()).to(device)
    arms = {}
    for name, path in CHECKPOINTS.items():
        print(f"[LATTICE-CLOSED-{name}] strict-load", flush=True)
        model, bits, maps, candidates, checkpoint = load(path, device)
        bpc, finite = evaluate(model, ids, bits, maps, candidates)
        arms[name] = {
            "checkpoint_arm": checkpoint["arm"], "closed_bpc": bpc,
            "finite": finite, "checkpoint_sha256": provenance.sha256_file(path),
        }
    gain = lattice.PREVIOUS_JOINT_CLOSED_BPC - arms["TRUE"]["closed_bpc"]
    gap = arms["TOKEN"]["closed_bpc"] - arms["TRUE"]["closed_bpc"]
    gates = {
        "gain_over_previous_ge_0_50": gain >= 0.50,
        "true_le_bigram_plus_0_75": arms["TRUE"]["closed_bpc"] <= lattice.EXACT_BIGRAM_100K + 0.75,
        "token_minus_true_ge_0_15": gap >= 0.15,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PROMOTE_GLIM4_02_RECURRENT_BIT_LATTICE" if all(gates.values()) else "KILL_RECURRENT_BIT_LATTICE"
    result = {
        "schema": "GLIM4_01_TO_02_RECURRENT_BIT_LATTICE_CLOSED_V1",
        "verdict": verdict, "arms": arms,
        "gain_over_previous_joint": gain, "token_minus_true": gap,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "model_code_sha256": provenance.sha256_file(Path(lattice.__file__)),
            "cache_sha256": provenance.sha256_file(cache_path),
            "test_sha256": provenance.array_sha256(test),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[LATTICE-CLOSED] true={arms['TRUE']['closed_bpc']:.6f} token={arms['TOKEN']['closed_bpc']:.6f} gain={gain:+.6f}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
