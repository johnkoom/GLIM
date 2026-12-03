#!/usr/bin/env python3
"""GLIM3-701: Tri-Axial Primitive Execution State causal LM screen."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import GLIM3_683_GTQIM_LOCAL as g683
import GLIM3_692_PRIMITIVE_PROGRAM_STATE_RECURRENCE_LOCAL as g692
import GLIM3_700_KRONECKER_PROGRAM_STATE_BODY_LOCAL as g700
import GLIM3_700_KPS_FUSED_CUDA as fused_cuda
import GLIM3_701_PRIMITIVE_COMPILER_FUSED_CUDA as fused_primitive


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_701_TAPES_SCREEN_SEED701101.json"
EXPERIMENT = "GLIM3_701_TRIAXIAL_PRIMITIVE_EXECUTION_STATE_V1"
ALL_ARMS = ("TF", "GI", "TRUE", "TOKEN", "SHUFFLE")
SEED = 701_101
ROLE_SIZES = (19, 21, 28)
ATOM_NAMES = g692.ATOM_NAMES
PROGRAMS = g692.primitive_programs()


def program_tensors() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    maximum = max(len(program) for role in PROGRAMS for program in role)
    atoms = torch.zeros(3, max(ROLE_SIZES) + 1, maximum, dtype=torch.long)
    mask = torch.zeros_like(atoms, dtype=torch.bool)
    rows: list[tuple[int, int, tuple[int, ...]]] = []
    for role, size in enumerate(ROLE_SIZES):
        if len(PROGRAMS[role]) != size or len(set(PROGRAMS[role])) != size:
            raise RuntimeError(f"primitive program collision: role={role}")
        for component, program in enumerate(PROGRAMS[role]):
            atoms[role, component, : len(program)] = torch.tensor(program)
            mask[role, component, : len(program)] = True
            rows.append((role, component, tuple(program)))
    audit = {
        "atoms": ATOM_NAMES,
        "role_sizes": ROLE_SIZES,
        "unique_programs": [len(set(role)) for role in PROGRAMS],
        "maximum_program_length": maximum,
        "program_sha256": g700.common.sha256_array(
            np.frombuffer(repr(rows).encode("utf-8"), dtype=np.uint8)
        ),
    }
    return atoms, mask, audit


PROGRAM_ATOMS, PROGRAM_MASK, PROGRAM_AUDIT = program_tensors()


def skew_from_six(value: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(value[..., 0])
    a, b, c, d, e, f = value.unbind(-1)
    return torch.stack((
        torch.stack((zero, a, b, c), dim=-1),
        torch.stack((-a, zero, d, e), dim=-1),
        torch.stack((-b, -d, zero, f), dim=-1),
        torch.stack((-c, -e, -f, zero), dim=-1),
    ), dim=-2)


def compile_primitive_operators_reference(
    raw: torch.Tensor, role_gate: torch.Tensor,
    program_atoms: torch.Tensor, program_mask: torch.Tensor,
) -> torch.Tensor:
    """Plain-autograd reference for the primitive-program compiler."""
    skew = skew_from_six(torch.tanh(raw) * 0.17)
    identity = torch.eye(4, device=raw.device, dtype=raw.dtype)
    atoms = torch.linalg.solve(identity - skew, identity + skew)
    roles, rows, maximum = program_atoms.shape
    lanes = raw.shape[2]
    value = identity.view(1, 1, 1, 4, 4).expand(
        roles, rows, lanes, 4, 4
    )
    role_index = torch.arange(roles, device=raw.device).view(roles, 1)
    for position in range(maximum):
        selected = atoms[role_index, program_atoms[:, :, position]]
        composed = torch.matmul(selected, value)
        value = torch.where(
            program_mask[:, :, position].view(roles, rows, 1, 1, 1),
            composed, value,
        )
    gate = torch.tanh(role_gate).view(roles, 1, 1, 1, 1)
    return identity.view(1, 1, 1, 4, 4) + gate * (
        value - identity.view(1, 1, 1, 4, 4)
    )


class PrimitiveProgramFunction(torch.autograd.Function):
    """Manual first-order adjoint for the tiny, launch-heavy program compiler."""

    @staticmethod
    def forward(
        ctx: Any, raw: torch.Tensor, role_gate: torch.Tensor,
        program_atoms: torch.Tensor, program_mask: torch.Tensor,
    ) -> torch.Tensor:
        skew = skew_from_six(torch.tanh(raw) * 0.17)
        identity = torch.eye(4, device=raw.device, dtype=raw.dtype)
        atoms = torch.linalg.solve(identity - skew, identity + skew)
        roles, rows, maximum = program_atoms.shape
        lanes = raw.shape[2]
        value = identity.view(1, 1, 1, 4, 4).expand(
            roles, rows, lanes, 4, 4
        )
        role_index = torch.arange(roles, device=raw.device).view(roles, 1)
        prefixes = [value]
        for position in range(maximum):
            selected = atoms[role_index, program_atoms[:, :, position]]
            composed = torch.matmul(selected, value)
            value = torch.where(
                program_mask[:, :, position].view(roles, rows, 1, 1, 1),
                composed, value,
            )
            prefixes.append(value)
        gate = torch.tanh(role_gate).view(roles, 1, 1, 1, 1)
        output = identity.view(1, 1, 1, 4, 4) + gate * (
            value - identity.view(1, 1, 1, 4, 4)
        )
        ctx.save_for_backward(
            raw, role_gate, program_atoms, program_mask,
            atoms, torch.stack(prefixes),
        )
        return output

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        raw, role_gate, program_atoms, program_mask, atoms, prefixes = ctx.saved_tensors
        roles, rows, maximum = program_atoms.shape
        identity = torch.eye(4, device=raw.device, dtype=raw.dtype)
        gate_value = torch.tanh(role_gate)
        final = prefixes[-1]
        grad_gate = (
            grad_output * (final - identity.view(1, 1, 1, 4, 4))
        ).sum(dim=(1, 2, 3, 4)) * (1.0 - gate_value.square())
        grad_value = grad_output * gate_value.view(roles, 1, 1, 1, 1)
        grad_atoms = torch.zeros_like(atoms)
        role_index = torch.arange(roles, device=raw.device).view(roles, 1)
        for position in range(maximum - 1, -1, -1):
            indices = program_atoms[:, :, position]
            selected = atoms[role_index, indices]
            previous = prefixes[position]
            active = program_mask[:, :, position].view(roles, rows, 1, 1, 1)
            grad_selected = torch.matmul(
                grad_value, previous.transpose(-1, -2)
            ) * active
            active_previous = torch.matmul(
                selected.transpose(-1, -2), grad_value
            )
            grad_value = torch.where(active, active_previous, grad_value)
            for role in range(roles):
                grad_atoms[role].index_add_(0, indices[role], grad_selected[role])
        skew = skew_from_six(torch.tanh(raw) * 0.17)
        inverse_transpose_times_gradient = torch.linalg.solve(
            (identity - skew).transpose(-1, -2), grad_atoms
        )
        grad_skew = torch.matmul(
            inverse_transpose_times_gradient,
            (atoms + identity).transpose(-1, -2),
        )
        pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        grad_six = torch.stack([
            grad_skew[..., left, right] - grad_skew[..., right, left]
            for left, right in pairs
        ], dim=-1)
        grad_raw = grad_six * 0.17 * (1.0 - torch.tanh(raw).square())
        return grad_raw, grad_gate, None, None


class PrimitiveTensorBank(nn.Module):
    """Only role/atom operators are learned; no token or component table exists."""

    def __init__(self, lanes: int, layer_index: int) -> None:
        super().__init__()
        self.lanes = lanes
        index = torch.arange(
            3 * len(ATOM_NAMES) * lanes * 6, dtype=torch.float32
        ).reshape(3, len(ATOM_NAMES), lanes, 6)
        initial = 0.11 * torch.sin(
            (index + 1.0) * math.sqrt(2.0 + layer_index)
        )
        self.raw = nn.Parameter(initial)
        self.register_buffer("program_atoms", PROGRAM_ATOMS, persistent=True)
        self.register_buffer("program_mask", PROGRAM_MASK, persistent=True)
        self._eval_cache: tuple[tuple[int, int, torch.device], torch.Tensor] | None = None

    def atom_operators(self) -> torch.Tensor:
        skew = skew_from_six(torch.tanh(self.raw) * 0.17)
        identity = torch.eye(4, device=skew.device, dtype=skew.dtype)
        identity = identity.view(1, 1, 1, 4, 4)
        return torch.linalg.solve(identity - skew, identity + skew)

    def component_operators(self, role_gate: torch.Tensor) -> list[torch.Tensor]:
        key = (self.raw._version, role_gate._version, self.raw.device)
        if not self.training and self._eval_cache is not None and self._eval_cache[0] == key:
            compiled = self._eval_cache[1]
        else:
            compiled = (
                fused_primitive.fused_compile(self.raw.float(), role_gate.float())
                if self.raw.is_cuda
                else PrimitiveProgramFunction.apply(
                    self.raw.float(), role_gate.float(),
                    self.program_atoms, self.program_mask,
                )
            )
            if not self.training:
                self._eval_cache = (key, compiled.detach())
        return [compiled[role, : size + 1] for role, size in enumerate(ROLE_SIZES)]

    def train(self, mode: bool = True) -> PrimitiveTensorBank:
        if mode:
            self._eval_cache = None
        return super().train(mode)

    def _apply(self, function: Any, recurse: bool = True) -> PrimitiveTensorBank:
        self._eval_cache = None
        return super()._apply(function, recurse)


class TAPESMixer(nn.Module):
    def __init__(
        self, width: int, role_map: torch.Tensor, layer_index: int,
    ) -> None:
        super().__init__()
        if width % 64:
            raise ValueError("TAPES width must be divisible by 4^3=64")
        self.width = width
        self.lanes = width // 64
        self.register_buffer("role_map", role_map.detach().clone(), persistent=True)
        self.bank = PrimitiveTensorBank(self.lanes, layer_index)
        self.role_gate = nn.Parameter(torch.zeros(3))
        self.decay_logit = nn.Parameter(torch.full((self.lanes,), math.log(4.0)))
        self.write = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def forward(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        batch, length, _ = hidden.shape
        writes = torch.tanh(self.write(hidden)).reshape(
            batch, length, self.lanes, 4, 4, 4
        )
        operators = self.bank.component_operators(self.role_gate)
        routes = self.role_map[token_ids]
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            a = operators[0][routes[..., 0]].float()
            b = operators[1][routes[..., 1]].float()
            c = operators[2][routes[..., 2]].float()
            decay = torch.sigmoid(self.decay_logit.float()).view(
                1, 1, self.lanes, 1, 1
            )
            root_decay = decay.pow(1.0 / 3.0)
            a, b, c = root_decay * a, root_decay * b, root_decay * c
            bias = (1.0 - decay).unsqueeze(-1) * writes.float()
            if hidden.device.type == "cuda":
                states = fused_cuda.fused_kps4_scan(a, b, c, bias)
            else:
                states = g700.KroneckerAffineScanFunction.apply(a, b, c, bias)
        joined = states.reshape(batch, length, self.width).to(hidden.dtype)
        return self.output(joined)


class TAPESBlock(nn.Module):
    def __init__(
        self, width: int, expansion: int, role_map: torch.Tensor,
        layer_index: int,
    ) -> None:
        super().__init__()
        self.norm1 = g683.RMSNorm(width)
        self.norm2 = g683.RMSNorm(width)
        self.mixer = TAPESMixer(width, role_map, layer_index)
        self.ffn = g683.SwiGLU(width, expansion)

    def forward(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.mixer(self.norm1(hidden), token_ids)
        return hidden + self.ffn(self.norm2(hidden))


class TAPESLanguageModel(nn.Module):
    def __init__(
        self, vocab: int, width: int, layers: int, expansion: int,
        role_map: torch.Tensor, checkpoint_blocks: bool,
    ) -> None:
        super().__init__()
        self.arm = "TAPES"
        self.checkpoint_blocks = checkpoint_blocks
        self.embedding = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([
            TAPESBlock(width, expansion, role_map, layer_index)
            for layer_index in range(layers)
        ])
        self.norm = g683.RMSNorm(width)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embedding(token_ids)
        for block in self.blocks:
            hidden = (
                checkpoint(block, hidden, token_ids, use_reentrant=False)
                if self.training and self.checkpoint_blocks
                else block(hidden, token_ids)
            )
        return F.linear(self.norm(hidden), self.embedding.weight)


def build_model(
    arm: str, vocab: int, maps: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> nn.Module:
    if arm == "TF":
        return g683.LanguageModel(
            vocab, args.seq_len, args.hidden, args.layers, args.heads,
            args.tf_ff, "TF", None, args.basis, args.checkpoint_blocks,
        )
    return TAPESLanguageModel(
        vocab, args.hidden, args.layers, args.tapes_ff,
        maps[arm], args.checkpoint_blocks,
    )


def role_audits(
    arms: tuple[str, ...], vocab: int, maps: dict[str, torch.Tensor],
    args: argparse.Namespace, device: torch.device,
) -> tuple[float, float]:
    role_arms = [arm for arm in arms if arm != "TF"]
    if not role_arms:
        return 0.0, 0.0
    probe = torch.arange(
        2 * args.seq_len, dtype=torch.long
    ).reshape(2, args.seq_len).remainder(vocab).to(device)
    outputs: dict[str, torch.Tensor] = {}
    anchor_model: nn.Module | None = None
    for arm in role_arms:
        g700.common.seed_all(args.seed)
        model = build_model(arm, vocab, maps, args).to(device).eval()
        with torch.no_grad():
            outputs[arm] = model(probe).float().cpu()
        if anchor_model is None:
            anchor_model = model
        else:
            model.to("cpu")
    anchor = outputs[role_arms[0]]
    step0 = max(float((anchor - outputs[arm]).abs().max()) for arm in role_arms)
    if anchor_model is None:
        raise RuntimeError("missing TAPES causal audit model")
    changed = probe.clone()
    changed[:, args.seq_len // 2 :] = torch.flip(
        changed[:, args.seq_len // 2 :], dims=(1,)
    )
    with torch.no_grad():
        original = anchor_model(probe)
        perturbed = anchor_model(changed)
    future = float(
        (original[:, : args.seq_len // 2] - perturbed[:, : args.seq_len // 2])
        .abs().max().float().cpu()
    )
    anchor_model.to("cpu")
    torch.cuda.empty_cache()
    return step0, future


def primitive_audit() -> dict[str, Any]:
    bank = PrimitiveTensorBank(lanes=2, layer_index=0).double()
    atoms = bank.atom_operators()
    identity = torch.eye(4, dtype=torch.float64)
    orthogonal = float(
        (torch.matmul(atoms.transpose(-1, -2), atoms) - identity).abs().max()
    )
    commutator = float(
        (atoms[0, 0] @ atoms[0, 1] - atoms[0, 1] @ atoms[0, 0])
        .abs().max()
    )
    zero_gate = torch.zeros(3, dtype=torch.float64)
    step0 = max(
        float((value - identity.view(1, 1, 4, 4)).abs().max())
        for value in compile_primitive_operators_reference(
            bank.raw, zero_gate, bank.program_atoms, bank.program_mask
        )
    )
    gate = torch.tensor((0.2, -0.1, 0.3), dtype=torch.float64, requires_grad=True)
    reference_raw = bank.raw.detach().clone().requires_grad_(True)
    reference = compile_primitive_operators_reference(
        reference_raw, gate, bank.program_atoms, bank.program_mask
    )
    weight = torch.randn(
        reference.shape, dtype=torch.float64,
        generator=torch.Generator().manual_seed(701_991),
    )
    reference_grads = torch.autograd.grad(
        (reference * weight).sum(), (reference_raw, gate)
    )
    custom_raw = bank.raw.detach().clone().requires_grad_(True)
    custom_gate = gate.detach().clone().requires_grad_(True)
    custom = PrimitiveProgramFunction.apply(
        custom_raw, custom_gate, bank.program_atoms, bank.program_mask
    )
    custom_grads = torch.autograd.grad(
        (custom * weight).sum(), (custom_raw, custom_gate)
    )
    compiler_forward_error = float((custom - reference).abs().max())
    compiler_gradient_error = max(
        float((left - right).abs().max())
        for left, right in zip(custom_grads, reference_grads)
    )
    return {
        "atom_operator_orthogonal_max_abs_error": orthogonal,
        "atom_noncommutator_max_abs": commutator,
        "zero_gate_component_identity_max_abs_error": step0,
        "trainable_primitive_scalars_for_two_lanes": int(bank.raw.numel()),
        "compiler_forward_max_abs_error": compiler_forward_error,
        "compiler_adjoint_max_abs_error": compiler_gradient_error,
    }


def fused_primitive_audit(device: torch.device) -> tuple[float, float]:
    if device.type != "cuda":
        return 0.0, 0.0
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        generator = torch.Generator(device=device).manual_seed(701_993)
        raw_base = 0.11 * torch.randn(
            3, len(ATOM_NAMES), 2, 6, device=device, generator=generator
        )
        gate_base = torch.tensor((0.2, -0.1, 0.3), device=device)
        weight = torch.randn(
            3, max(ROLE_SIZES) + 1, 2, 4, 4,
            device=device, generator=generator,
        )
        reference_raw = raw_base.detach().clone().requires_grad_(True)
        reference_gate = gate_base.detach().clone().requires_grad_(True)
        reference = fused_primitive.reference_compile(reference_raw, reference_gate)
        reference_grads = torch.autograd.grad(
            (reference * weight).sum(), (reference_raw, reference_gate)
        )
        observed_raw = raw_base.detach().clone().requires_grad_(True)
        observed_gate = gate_base.detach().clone().requires_grad_(True)
        observed = fused_primitive.fused_compile(observed_raw, observed_gate)
        observed_grads = torch.autograd.grad(
            (observed * weight).sum(), (observed_raw, observed_gate)
        )
        torch.cuda.synchronize(device)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    forward_error = float((observed - reference).abs().max().cpu())
    gradient_error = max(
        float((left - right).abs().max().cpu())
        for left, right in zip(observed_grads, reference_grads)
    )
    return forward_error, gradient_error


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA required unless --allow-cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    arms = tuple(value.strip().upper() for value in args.arms.split(",") if value.strip())
    if not arms or any(arm not in ALL_ARMS for arm in arms):
        raise ValueError(f"invalid arms: {arms}")
    if args.hidden % 64:
        raise ValueError("hidden must be divisible by 64")
    scan_error = g700.scan_equivalence_audit(4)
    adjoint_error = g700.scan_gradient_audit()
    fused_forward_error, fused_adjoint_error = g700.fused_scan_audit(device)
    primitive_fused_forward_error, primitive_fused_adjoint_error = (
        fused_primitive_audit(device)
    )
    primitive = primitive_audit()
    if scan_error > 1e-10 or adjoint_error > 1e-10:
        raise RuntimeError(f"reference scan audit failed: {scan_error=} {adjoint_error=}")
    if fused_forward_error > 2e-5 or fused_adjoint_error > 2e-4:
        raise RuntimeError(
            f"fused scan audit failed: {fused_forward_error=} {fused_adjoint_error=}"
        )
    if primitive["atom_operator_orthogonal_max_abs_error"] > 1e-10:
        raise RuntimeError(f"primitive orthogonality failed: {primitive}")
    if primitive["atom_noncommutator_max_abs"] <= 1e-6:
        raise RuntimeError(f"primitive noncommutativity failed: {primitive}")
    if primitive["zero_gate_component_identity_max_abs_error"] != 0.0:
        raise RuntimeError(f"primitive step0 failed: {primitive}")
    if primitive["compiler_forward_max_abs_error"] > 1e-12:
        raise RuntimeError(f"primitive compiler forward failed: {primitive}")
    if primitive["compiler_adjoint_max_abs_error"] > 1e-10:
        raise RuntimeError(f"primitive compiler adjoint failed: {primitive}")
    if primitive_fused_forward_error > 2e-5 or primitive_fused_adjoint_error > 2e-4:
        raise RuntimeError(
            "fused primitive compiler failed: "
            f"{primitive_fused_forward_error=} {primitive_fused_adjoint_error=}"
        )

    train, val, chars, frequency = g700.common.load_data(args.train_chars)
    maps, map_audit = g683.build_role_maps(chars, frequency)
    schedule = g700.common.schedule(
        len(train), args.seq_len, args.batch_size, args.steps, args.seed
    )
    eval_starts = np.linspace(
        0, len(val) - args.seq_len - 1, args.eval_windows, dtype=np.int64
    )
    counts: dict[str, int] = {}
    initial: dict[str, dict[str, torch.Tensor]] = {}
    for arm in arms:
        g700.common.seed_all(args.seed)
        model = build_model(arm, len(chars), maps, args)
        counts[arm] = g700.common.trainable_count(model)
        initial[arm] = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
    role_counts = {counts[arm] for arm in arms if arm != "TF"}
    if len(role_counts) > 1:
        raise RuntimeError(f"TAPES role parameter mismatch: {counts}")
    step0, future = role_audits(arms, len(chars), maps, args, device)
    if step0 != 0.0 or future > 2e-5:
        raise RuntimeError(f"TAPES identity/causal audit failed: {step0=} {future=}")
    parameter_delta = None
    if "TF" in counts and "TRUE" in counts:
        parameter_delta = (counts["TRUE"] - counts["TF"]) / counts["TF"]
    provenance = {
        "code_sha256": g700.common.sha256_file(Path(__file__).resolve()),
        "dependency_692_sha256": g700.common.sha256_file(Path(g692.__file__).resolve()),
        "dependency_700_sha256": g700.common.sha256_file(Path(g700.__file__).resolve()),
        "fused_cuda_code_sha256": g700.common.sha256_file(Path(fused_cuda.__file__).resolve()),
        "fused_primitive_code_sha256": g700.common.sha256_file(
            Path(fused_primitive.__file__).resolve()
        ),
        "cache_sha256": g700.common.sha256_file(g700.common.CACHE),
        "train_sha256": g700.common.sha256_array(train),
        "val_sha256": g700.common.sha256_array(val),
        "schedule_sha256": g700.common.sha256_array(schedule),
        "eval_starts_sha256": g700.common.sha256_array(eval_starts),
        "external_pretrained_model_weight_embedding_teacher": False,
    }
    audits: dict[str, Any] = {
        "parameter_counts": counts,
        "parameter_delta_true_vs_tf": parameter_delta,
        "role_step0_max_abs_error": step0,
        "future_prefix_max_abs_error": future,
        "same_scratch_token_embedding_for_all_role_arms": True,
        "canonical_glim58_input_in_role_arms": False,
        "learned_token_or_component_operator_table": False,
        "trainable_role_atom_operators_only": True,
        "primitive_program_audit": PROGRAM_AUDIT,
        "primitive_operator_audit": primitive,
        "tensor_state_width": 64,
        "tensor_lanes": args.hidden // 64,
        "parallel_scan_sequential_max_abs_error": scan_error,
        "custom_adjoint_autograd_max_abs_error": adjoint_error,
        "fused_cuda_forward_max_abs_error": fused_forward_error,
        "fused_cuda_gradient_max_abs_error": fused_adjoint_error,
        "fused_primitive_forward_max_abs_error": primitive_fused_forward_error,
        "fused_primitive_gradient_max_abs_error": primitive_fused_adjoint_error,
    }
    if args.probe_only:
        report = {
            "experiment": EXPERIMENT,
            "verdict": "TAPES_PROBE_PASS",
            "configuration": vars(args) | {"arms_parsed": arms},
            "device": {"name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
            "provenance": provenance,
            "role_map_audit": map_audit,
            "audits": audits,
            "claim_boundary": "Architecture, parameter, primitive, step0, and causal probe only.",
        }
        g700.common.atomic_json(Path(args.output), report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report

    results: dict[str, Any] = {}
    for arm in arms:
        g700.common.seed_all(args.seed)
        model = build_model(arm, len(chars), maps, args)
        results[arm] = g683.train_arm(
            arm, model, initial[arm], train, val, schedule, eval_starts,
            args, device, amp_dtype,
        )
        if arm != "TF":
            deltas = []
            for name, value in model.state_dict().items():
                if name.endswith("mixer.bank.raw"):
                    deltas.append(float((value - initial[arm][name]).abs().max()))
            results[arm]["primitive_raw_max_abs_delta"] = max(deltas, default=0.0)
            results[arm]["primitive_path_used"] = max(deltas, default=0.0) > 0.0
    bpc = {arm: float(row["final_bpc"]) for arm, row in results.items()}
    gains = {
        f"{arm}_minus_TRUE": score - bpc["TRUE"]
        for arm, score in bpc.items() if arm != "TRUE"
    } if "TRUE" in bpc else {}
    wall_ratio = None
    if "TF" in results and "TRUE" in results:
        wall_ratio = results["TRUE"]["elapsed_seconds"] / results["TF"]["elapsed_seconds"]
    ownership = min(
        gains.get("TOKEN_minus_TRUE", -math.inf),
        gains.get("SHUFFLE_minus_TRUE", -math.inf),
    )
    gates = {
        "finite": all(row["finite"] for row in results.values()),
        "step0_exact": step0 == 0.0,
        "causal": future <= 2e-5,
        "scan_exact": scan_error <= 1e-10 and adjoint_error <= 1e-10,
        "fused_cuda_exact": fused_forward_error <= 2e-5 and fused_adjoint_error <= 2e-4,
        "primitive_orthogonal": primitive["atom_operator_orthogonal_max_abs_error"] <= 1e-10,
        "primitive_noncommutative": primitive["atom_noncommutator_max_abs"] > 1e-6,
        "primitive_compiler_exact": primitive["compiler_adjoint_max_abs_error"] <= 1e-10,
        "fused_primitive_compiler_exact": (
            primitive_fused_forward_error <= 2e-5
            and primitive_fused_adjoint_error <= 2e-4
        ),
        "role_parameters_equal": len(role_counts) <= 1,
        "parameter_delta_abs_le_0_5pct": parameter_delta is None or abs(parameter_delta) <= 0.005,
        "true_program_path_used": "TRUE" not in results or results["TRUE"]["primitive_path_used"],
        "wall_time_ratio_le_1_25": wall_ratio is None or wall_ratio <= 1.25,
        "tf_gap_ge_0_15": gains.get("TF_minus_TRUE", -math.inf) >= 0.15,
        "gi_program_gain_ge_0_15": gains.get("GI_minus_TRUE", -math.inf) >= 0.15,
        "token_and_shuffle_ownership_ge_0_10": ownership >= 0.10,
    }
    technical = (
        "finite", "step0_exact", "causal", "scan_exact", "fused_cuda_exact",
        "primitive_orthogonal", "primitive_noncommutative", "primitive_compiler_exact",
        "fused_primitive_compiler_exact", "role_parameters_equal",
        "parameter_delta_abs_le_0_5pct", "true_program_path_used",
    )
    if args.smoke:
        verdict = "TAPES_SMOKE_PASS" if all(gates[name] for name in technical) else "TAPES_SMOKE_FAIL"
    elif all(arm in arms for arm in ALL_ARMS):
        verdict = "PROMOTE_TAPES_TO_3SEED_4X" if all(gates.values()) else "KILL_TAPES_SCREEN_GATE_FAIL"
    else:
        verdict = "TAPES_PARTIAL_MEASUREMENT"
    audits["wall_time_ratio_true_vs_tf"] = wall_ratio
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": vars(args) | {"arms_parsed": arms},
        "device": {
            "name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "total_memory": torch.cuda.get_device_properties(0).total_memory if device.type == "cuda" else 0,
            "amp_dtype": str(amp_dtype),
        },
        "provenance": provenance,
        "role_map_audit": map_audit,
        "audits": audits,
        "arms": results,
        "final_bpc": bpc,
        "gains": gains,
        "gates": gates,
        "claim_boundary": "One-seed scratch TAPES screen; only all registered gates permit scaling.",
    }
    g700.common.atomic_json(Path(args.output), report)
    print(json.dumps(
        {"verdict": verdict, "final_bpc": bpc, "gains": gains, "gates": gates},
        ensure_ascii=False, indent=2,
    ))
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", default=str(OUT))
    value.add_argument("--arms", default="TF,GI,TRUE,TOKEN,SHUFFLE")
    value.add_argument("--train-chars", type=int, default=50_000_000)
    value.add_argument("--seq-len", type=int, default=128)
    value.add_argument("--batch-size", type=int, default=2)
    value.add_argument("--steps", type=int, default=1000)
    value.add_argument("--hidden", type=int, default=512)
    value.add_argument("--layers", type=int, default=7)
    value.add_argument("--heads", type=int, default=8)
    value.add_argument("--basis", type=int, default=8)
    value.add_argument("--tf-ff", type=int, default=1365)
    value.add_argument("--tapes-ff", type=int, default=1712)
    value.add_argument("--lr", type=float, default=3e-4)
    value.add_argument("--eval-windows", type=int, default=64)
    value.add_argument("--eval-batch", type=int, default=8)
    value.add_argument("--eval-every", type=int, default=100)
    value.add_argument("--seed", type=int, default=SEED)
    value.add_argument("--checkpoint-blocks", action="store_true")
    value.add_argument("--allow-cpu", action="store_true")
    value.add_argument("--probe-only", action="store_true")
    value.add_argument("--smoke", action="store_true")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.smoke:
        args.output = str(ROOT / "GLIM3_701_TAPES_SMOKE.json")
        args.arms = "GI,TRUE,TOKEN,SHUFFLE"
        args.train_chars = 100_000
        args.seq_len = 8
        args.batch_size = 2
        args.steps = 2
        args.hidden = 64
        args.layers = 1
        args.heads = 4
        args.tf_ff = 176
        args.tapes_ff = 176
        args.eval_windows = 4
        args.eval_batch = 2
        args.eval_every = 1
    run(args)


if __name__ == "__main__":
    main()
