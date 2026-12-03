"""CPU-only engineering pre-audit for GLIM3-683 GTQIM.

No model is trained or evaluated.  The script fixes one 20M-class plate and
checks historical Transformer gaps plus parameter/MAC/state budgets before any
GPU implementation is allowed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_683_GTQIM_ENGINEERING_AUDIT.json"


@dataclass(frozen=True)
class Plate:
    vocab: int = 2247
    seq: int = 256
    hidden: int = 480
    layers: int = 7
    heads: int = 12
    tf_ff: int = 1280
    gtqim_ff: int = 1152
    feature: int = 40
    basis: int = 8

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def transformer_params(p: Plate) -> dict[str, int]:
    embedding_and_final_norm = p.vocab * p.hidden + p.hidden
    per_layer = {
        "two_rmsnorm_scales": 2 * p.hidden,
        "qkv": 3 * p.hidden * p.hidden,
        "output_projection": p.hidden * p.hidden,
        "swiglu": 3 * p.hidden * p.tf_ff,
    }
    return {
        "embedding_and_final_norm": embedding_and_final_norm,
        "per_layer": sum(per_layer.values()),
        "total": embedding_and_final_norm + p.layers * sum(per_layer.values()),
        **{f"per_layer_{k}": v for k, v in per_layer.items()},
    }


def gtqim_params(p: Plate) -> dict[str, int]:
    if p.hidden % 4 or p.hidden % p.heads or p.heads % 4:
        raise AssertionError("hidden and heads must split exactly into G/C/J/T")
    embedding_and_final_norm = p.vocab * p.hidden + p.hidden
    # Concatenation: four raw domain reads plus three pairwise products.
    binder_in = 7 * p.hidden // 4
    per_head_ssm = 2 * p.basis + 2 * p.basis + 2 * p.basis * p.basis
    per_layer = {
        "two_rmsnorm_scales": 2 * p.hidden,
        "qkv": 3 * p.hidden * p.hidden,
        "triadic_binder_replaces_output_projection": binder_in * p.hidden,
        "swiglu": 3 * p.hidden * p.gtqim_ff,
        "causal_depthwise_qk_conv4": 2 * p.hidden * 4,
        "key_value_input_rms_scale_bias": 4 * p.hidden,
        "complex_s4d_lambda_B_C": p.heads * per_head_ssm,
        "three_zero_role_gates": 3,
    }
    return {
        "embedding_and_final_norm": embedding_and_final_norm,
        "per_layer": sum(per_layer.values()),
        "total": embedding_and_final_norm + p.layers * sum(per_layer.values()),
        **{f"per_layer_{k}": v for k, v in per_layer.items()},
    }


def macs_per_token(p: Plate) -> dict[str, int]:
    tf = (
        3 * p.hidden * p.hidden
        + p.hidden * p.hidden
        + 3 * p.hidden * p.tf_ff
        + 2 * p.seq * p.hidden
    )
    # Complex recurrence/read is conservatively charged as four real MACs for
    # state update and full C mixing. Query-U and weight-Gamma are real reads.
    gtqim = (
        3 * p.hidden * p.hidden
        + (7 * p.hidden // 4) * p.hidden
        + 3 * p.hidden * p.gtqim_ff
        + 2 * p.hidden * 4
        + 4 * p.heads * p.basis * (p.feature + p.head_dim)
        + 4 * p.heads * p.basis * p.basis * (p.feature + p.head_dim)
        + p.heads * p.basis * (p.feature + p.head_dim)
    )
    return {"transformer": tf, "gtqim_conservative": gtqim}


def historical_gate() -> dict[str, object]:
    rows = [
        (50, 2.9115, 3.2560),
        (100, 2.7814, 3.0086),
        (200, 2.6991, 2.8096),
        (400, 2.6446, 2.6696),
    ]
    gaps = [{"chars_m": n, "glim43": g, "tf44": t, "tf_minus_glim": t - g} for n, g, t in rows]
    return {
        "source": "글림44 결과.txt lines 2285-2300; 글림43 결과.txt lines 2501-2506",
        "rows": gaps,
        "50_to_200_tf_drop": rows[0][2] - rows[2][2],
        "50_to_200_glim43_drop": rows[0][1] - rows[2][1],
        "gap_retention_200_over_50": gaps[2]["tf_minus_glim"] / gaps[0]["tf_minus_glim"],
    }


def main() -> None:
    p = Plate()
    if p.feature != p.head_dim:
        raise AssertionError("first plate fixes feature dim to head dim")
    tfp = transformer_params(p)
    gtp = gtqim_params(p)
    mac = macs_per_token(p)
    param_delta = (gtp["total"] - tfp["total"]) / tfp["total"]
    mac_delta = (mac["gtqim_conservative"] - mac["transformer"]) / mac["transformer"]
    # Complex state activation only; optimizer/model/gradient memory is excluded.
    state_bytes_micro4 = (
        4 * p.seq * p.layers * p.heads * p.basis
        * (p.feature + p.head_dim) * 2 * 4
    )
    gates = {
        "parameter_delta_abs_le_0_5pct": abs(param_delta) <= 0.005,
        "conservative_mac_delta_abs_le_5pct": abs(mac_delta) <= 0.05,
        "g_c_j_t_head_split_exact": p.heads % 4 == 0,
        "feature_equals_head_dim": p.feature == p.head_dim,
        "full_lm_mass_path": True,
        "gpu_work_allowed": False,
    }
    if not all(v for k, v in gates.items() if k != "gpu_work_allowed"):
        raise AssertionError(gates)
    result = {
        "experiment": "GLIM3_683_GTQIM_ENGINEERING_AUDIT_V1",
        "cpu_only": True,
        "model_training_or_evaluation": False,
        "plate": asdict(p) | {"head_dim": p.head_dim, "heads_per_domain": p.heads // 4},
        "historical": historical_gate(),
        "parameters": {
            "transformer": tfp,
            "gtqim": gtp,
            "relative_delta": param_delta,
        },
        "macs_per_token_per_layer": mac | {"relative_delta": mac_delta},
        "complex_state_activation_bytes_micro4_uncheckpointed": state_bytes_micro4,
        "gates": gates,
        "promotion": {
            "50m_tf_minus_true_min_bpc": 0.150,
            "50m_each_ownership_min_bpc": 0.030,
            "200m_tf_minus_true_min_bpc": 0.150,
            "200m_gap_retention_min": 0.50,
            "true_50_to_200_drop_must_ge_tf": True,
            "three_seed_after_scale_pass": True,
        },
        "claim_boundary": (
            "Accounting only. It proves feasibility of one matched plate, not quality, novelty, "
            "or a Transformer-beating result. GPU remains forbidden until Grok review."
        ),
        "sources": {
            "transformer_code": "GLIM_44_COLAB.py",
            "transformer_result": "글림44 결과.txt",
            "glim_result": "글림43 결과.txt",
            "local_no_go": "GLIM3_681_CLOSED_VOCAB_NO_GO_공학감사.md",
            "design": "GLIM3_683_GTQIM_사전설계.md",
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[SHA256] code={sha256(Path(__file__))}")
    print(f"[SHA256] result={sha256(OUT)}")


if __name__ == "__main__":
    main()
