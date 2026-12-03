#!/usr/bin/env python3
"""GLIM3 106E: audit recurrent Q3 state scale before normalization work."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104


CODE_VERSION = "GLIM3_106E_RECURRENT_STATE_SCALE_AUDIT_LOCAL"
DEFAULT_RESULTS = Path("glim3_106e_recurrent_state_scale_audit_results.json")
DEFAULT_CARD = Path("GLIM3_106E_실험카드.md")
SEED = 106_4101
WINDOWS = 256
BATCH = 4
PARITY_WINDOWS = 4
PRECLIP_GATE = 0.01
SCALE_RATIO_GATE = 2.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def tensor_digest(tensors) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


class ScalarAudit:
    def __init__(self) -> None:
        self.elements = 0
        self.below = 0
        self.above = 0
        self.lower_boundary = 0
        self.upper_boundary = 0
        self.zero = 0
        self.positive = 0
        self.sum = 0.0
        self.sum_abs = 0.0
        self.sum_sq = 0.0
        self.grid_mismatch = 0

    def update(self, value: torch.Tensor, *, grid: bool = False) -> None:
        x = value.detach().float()
        qmin = -(1 << (g101.WORD_BITS - 1)) / float(1 << g101.WORD_FRAC_BITS)
        qmax = ((1 << (g101.WORD_BITS - 1)) - 1) / float(1 << g101.WORD_FRAC_BITS)
        self.elements += x.numel()
        self.below += int((x < qmin).sum().item())
        self.above += int((x > qmax).sum().item())
        self.lower_boundary += int((x == qmin).sum().item())
        self.upper_boundary += int((x == qmax).sum().item())
        self.zero += int((x == 0).sum().item())
        self.positive += int((x > 0).sum().item())
        self.sum += float(x.sum().item())
        self.sum_abs += float(x.abs().sum().item())
        self.sum_sq += float(x.square().sum().item())
        if grid:
            scaled = x * float(1 << g101.WORD_FRAC_BITS)
            self.grid_mismatch += int((scaled != torch.round(scaled)).sum().item())

    def result(self) -> dict[str, Any]:
        n = max(1, self.elements)
        return {
            "elements": self.elements,
            "below_q3_rate": self.below / n,
            "above_q3_rate": self.above / n,
            "preclip_exceed_rate": (self.below + self.above) / n,
            "lower_boundary_rate": self.lower_boundary / n,
            "upper_boundary_rate": self.upper_boundary / n,
            "boundary_rate": (self.lower_boundary + self.upper_boundary) / n,
            "zero_rate": self.zero / n,
            "positive_rate": self.positive / n,
            "mean": self.sum / n,
            "mean_abs": self.sum_abs / n,
            "rms": math.sqrt(self.sum_sq / n),
            "grid_mismatch": self.grid_mismatch,
        }


class TokenScaleAudit:
    def __init__(self, channels: int) -> None:
        self.rms: list[np.ndarray] = []
        self.amax: list[np.ndarray] = []
        self.channel_sum = np.zeros(channels, dtype=np.float64)
        self.tokens = 0

    def update(self, value: torch.Tensor) -> None:
        x = value.detach().float()
        flat = x.reshape(-1, x.size(-1))
        self.rms.append(torch.sqrt(flat.square().mean(dim=-1)).cpu().numpy())
        self.amax.append(flat.abs().amax(dim=-1).cpu().numpy())
        self.channel_sum += flat.sum(dim=0).double().cpu().numpy()
        self.tokens += flat.size(0)

    @staticmethod
    def _distribution(chunks: list[np.ndarray]) -> dict[str, float]:
        values = np.concatenate(chunks).astype(np.float64)
        positive = values[values > 0]
        source = positive if len(positive) else values
        p05, p50, p95 = np.quantile(source, [0.05, 0.5, 0.95])
        return {
            "p05": float(p05),
            "p50": float(p50),
            "p95": float(p95),
            "p95_over_p05": float(p95 / max(p05, 1e-12)),
        }

    def result(self) -> dict[str, Any]:
        means = self.channel_sum / max(1, self.tokens)
        return {
            "token_rms": self._distribution(self.rms),
            "token_absmax": self._distribution(self.amax),
            "mean_abs_channel_mean": float(np.mean(np.abs(means))),
            "max_abs_channel_mean": float(np.max(np.abs(means))),
        }


def sign_entropy(positive_rate: float) -> float:
    p = min(max(positive_rate, 1e-12), 1 - 1e-12)
    return float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))


def audited_layer_forward(layer, current, stage_audits):
    memory, write_mass, _ = layer._memory_from_sequence(
        current, "full", False
    )
    read_mass = g101.importance_word(
        layer.read_projection(g101.fixed_word(current * memory))
    )
    read_gate = read_mass / ((1 << g101.IMPORTANCE_BITS) - 1)
    selected = g101.fixed_word(read_gate * memory + (1 - read_gate) * current)
    delta = layer.delta_projection(selected)
    state_pre = current + 0.5 * delta
    stage_audits["state_residual"].update(state_pre)
    state = g101.fixed_word(state_pre)

    expanded = layer.compose_up(state)
    compose_gate = g101.importance_word(expanded)
    compose_gate = compose_gate / ((1 << g101.IMPORTANCE_BITS) - 1)
    composed = layer.compose_down(g101.fixed_word(expanded * compose_gate))
    compose_pre = state + 0.5 * composed
    stage_audits["compose_residual"].update(compose_pre)
    updated = g101.fixed_word(compose_pre)
    terminal_name = "compose_residual"

    if isinstance(layer, g101.MaskedXNORRelationLayer101):
        relation = layer._horizon_bind(current, memory)
        binary_read = (g101.hard_sign(read_gate - 0.5) + 1.0) * 0.5
        relation_pre = (
            updated
            + g101.RELATION_SCALE_101
            * binary_read
            * layer.relation_horizon_mask.to(current.dtype)
            * relation
        )
        stage_audits["relation_residual"].update(relation_pre)
        updated = g101.fixed_word(relation_pre)
        terminal_name = "relation_residual"

    if isinstance(layer, g101.RoleSemanticAssemblyLayer101):
        current_role = g101.hard_sign(layer._active_word(current))
        remembered_role = g101.hard_sign(layer._active_word(memory))
        source = torch.cat((current_role, remembered_role), dim=-1)
        active_message = layer.role_projection(source)
        message = layer._scatter_active(active_message, current)
        role_pre = updated + float(layer.assembly_scale) * message
        stage_audits["role_residual"].update(role_pre)
        updated = g101.fixed_word(role_pre)
        terminal_name = "role_residual"
    return updated, terminal_name


def pack_windows(ids: np.ndarray, starts: np.ndarray, device: torch.device):
    offsets = np.arange(g101.SEQ_LEN, dtype=np.int64)
    batch = ids[starts[:, None] + offsets[None, :]]
    return torch.from_numpy(batch.astype(np.int64, copy=False)).to(device)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = BATCH
    k104.seed_all(SEED)
    print(f"[106E-DEVICE] {device} AMP_DISABLED_FOR_EXACT_AUDIT")

    model, probe, char2idx, idx2char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe
    config = k104.RunConfig(
        train_chars=1_000_000,
        validation_windows=WINDOWS,
        validation_pool=50_000,
    )
    data = k104.load_data(
        str(corpus_path), char2idx, idx2char, frame_table, config
    )
    rng = np.random.default_rng(SEED)
    starts = np.sort(rng.choice(data.val_starts, size=WINDOWS, replace=False))
    digest_before = tensor_digest(tuple(model.parameters()))
    layers = []
    for index, layer in enumerate(model.context_layers):
        layers.append(
            {
                "index": index,
                "class": type(layer).__name__,
                "stages": {
                    name: ScalarAudit()
                    for name in (
                        "state_residual",
                        "compose_residual",
                        "relation_residual",
                        "role_residual",
                    )
                },
                "output": ScalarAudit(),
                "scale": TokenScaleAudit(model.dim),
                "terminal_names": set(),
                "parity_max_error": 0.0,
            }
        )

    logits_max_error = 0.0
    argmax_mismatch = 0
    parity_tokens = 0
    model.eval()
    with torch.no_grad():
        for begin in range(0, WINDOWS, BATCH):
            batch_starts = starts[begin : begin + BATCH]
            token_ids = pack_windows(data.val_ids, batch_starts, device)
            identity = model.encode_ids(token_ids)
            current = identity
            for index, layer in enumerate(model.context_layers):
                audit = layers[index]
                next_state, terminal_name = audited_layer_forward(
                    layer, current, audit["stages"]
                )
                audit["terminal_names"].add(terminal_name)
                audit["output"].update(next_state, grid=True)
                audit["scale"].update(next_state)
                if begin < PARITY_WINDOWS:
                    reference = layer(current)
                    error = float((reference.float() - next_state.float()).abs().max().item())
                    audit["parity_max_error"] = max(audit["parity_max_error"], error)
                current = next_state
            logits = model.score_states(current)
            if begin < PARITY_WINDOWS:
                reference_logits, _ = model(token_ids, return_states=True)
                logits_max_error = max(
                    logits_max_error,
                    float((reference_logits.float() - logits.float()).abs().max().item()),
                )
                argmax_mismatch += int(
                    (reference_logits.argmax(dim=-1) != logits.argmax(dim=-1)).sum().item()
                )
                parity_tokens += token_ids.numel()
            if begin == 0 or (begin + BATCH) % 64 == 0:
                print(f"[106E-AUDIT] {min(begin+BATCH, WINDOWS)}/{WINDOWS} windows")

    digest_after = tensor_digest(tuple(model.parameters()))
    public_layers = []
    mechanism_passes = []
    grid_mismatch_total = 0
    layer_parity_max = 0.0
    for audit in layers:
        stage_results = {
            name: value.result()
            for name, value in audit["stages"].items()
            if value.elements > 0
        }
        terminal_names = sorted(audit["terminal_names"])
        if len(terminal_names) != 1:
            raise AssertionError(f"unstable terminal stage: {terminal_names}")
        terminal = terminal_names[0]
        output = audit["output"].result()
        scale = audit["scale"].result()
        terminal_pressure = max(
            stage_results[terminal]["preclip_exceed_rate"],
            output["boundary_rate"],
        )
        scale_ratio = max(
            scale["token_rms"]["p95_over_p05"],
            scale["token_absmax"]["p95_over_p05"],
        )
        mechanism = (
            terminal_pressure >= PRECLIP_GATE
            and scale_ratio >= SCALE_RATIO_GATE
        )
        mechanism_passes.append(mechanism)
        output["sign_entropy_from_positive_rate"] = sign_entropy(output["positive_rate"])
        grid_mismatch_total += output["grid_mismatch"]
        layer_parity_max = max(layer_parity_max, audit["parity_max_error"])
        public_layers.append(
            {
                "index": audit["index"],
                "class": audit["class"],
                "terminal_stage": terminal,
                "stages": stage_results,
                "output": output,
                "token_scale": scale,
                "terminal_pressure": terminal_pressure,
                "max_scale_ratio": scale_ratio,
                "mechanism_gate": mechanism,
                "parity_max_error": audit["parity_max_error"],
            }
        )
        print(
            f"[106E-LAYER{audit['index']}] terminal={terminal} "
            f"pressure={terminal_pressure:.4%} scale_ratio={scale_ratio:.3f} "
            f"gate={mechanism}"
        )

    integrity = {
        "layer_parity_max_error": layer_parity_max,
        "logits_parity_max_error": logits_max_error,
        "argmax_mismatch": argmax_mismatch,
        "parity_tokens": parity_tokens,
        "q3_grid_mismatch": grid_mismatch_total,
        "checkpoint_digest_before": digest_before,
        "checkpoint_digest_after": digest_after,
        "checkpoint_unchanged": digest_before == digest_after,
    }
    integrity_pass = (
        layer_parity_max == 0.0
        and logits_max_error == 0.0
        and argmax_mismatch == 0
        and grid_mismatch_total == 0
        and digest_before == digest_after
    )
    passed = any(mechanism_passes) and integrity_pass
    verdict = (
        "RECURRENT_SCALE_MECHANISM_PRESENT_INTERVENTION_OPEN"
        if passed
        else "RECURRENT_SCALE_NORMALIZATION_MECHANISM_NOT_ESTABLISHED"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Frozen 101 recurrent Q3 scale audit only; no normalization training, "
            "meaning, BPC, generation or packed recurrent claim."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "official_anchor": anchor,
        },
        "configuration": {
            "seed": SEED,
            "windows": WINDOWS,
            "sequence": g101.SEQ_LEN,
            "tokens": WINDOWS * g101.SEQ_LEN,
            "batch": BATCH,
            "q3_min": -4.0,
            "q3_max": 3.875,
            "q3_step": 0.125,
            "preclip_gate": PRECLIP_GATE,
            "scale_ratio_gate": SCALE_RATIO_GATE,
            "device": str(device),
        },
        "layers": public_layers,
        "integrity": integrity,
        "gates": {
            "any_layer_mechanism": any(mechanism_passes),
            "exact_layer_parity": layer_parity_max == 0.0,
            "exact_logits_parity": logits_max_error == 0.0,
            "argmax_mismatch_zero": argmax_mismatch == 0,
            "q3_grid_mismatch_zero": grid_mismatch_total == 0,
            "checkpoint_unchanged": digest_before == digest_after,
            "passed": passed,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "one matched power-of-two recurrent block-normalization experiment"
            if passed
            else "close recurrent scale-normalization hypothesis"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[106E-GATES] {result['gates']}")
    print(f"[106E-VERDICT] {verdict}")
    print(f"[106E-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(k104.DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(k104.DEFAULT_CHECKPOINT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

