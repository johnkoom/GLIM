#!/usr/bin/env python3
"""GLIM93: HGRN followed by an official-formula M2RNN matrix-state layer."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as base
import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81
import GLIM_90_TTT_MLP_WEIGHT_STATE_DIRECT as g90
import GLIM_91_HGRN_HAWK_SERIAL_HYBRID_DIRECT as g91
import GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR as g75

EXPERIMENT = "GLIM_93_HGRN_M2RNN_SERIAL_DIRECT"
HERE = Path(__file__).resolve().parent
CARD = HERE / "GLIM_93_HGRN_M2RNN_SERIAL_DIRECT_CARD.md"
TRUE = "HGRN_M2RNN_TRUE"
SHUFFLE = "HGRN_M2RNN_GLIM58_SHUFFLE"
LINEAR = "HGRN_M2RNN_LINEAR_CONTROL"
SERIAL = "HGRN_HAWK_SERIAL"
HGRN = "HGRN_ONLY"
HAWK = "HAWK_ONLY"
RWKV = "RWKV"
ARMS = (TRUE, SHUFFLE, LINEAR, SERIAL, HGRN, HAWK, RWKV)
CONTROLS = (SHUFFLE, LINEAR, SERIAL, HGRN, HAWK, RWKV)
K = 16
V = 16
N = 7
CHANGE = 1e-5
SEED = 93001
PREFLIGHT_SEED = 93999


class ContractError(RuntimeError):
    pass


class BudgetError(RuntimeError):
    pass


class RMSNorm(nn.Module):
    def __init__(self, n: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):
        return (
            x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight
        )


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsha(x) -> str:
    return hashlib.sha256(
        json.dumps(
            x, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def atomic(path: Path, x: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        json.dump(x, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        p = Path(f.name)
    os.replace(p, path)


def tensor_hash(module: nn.Module) -> str:
    h = hashlib.sha256()
    for n, t in sorted(module.state_dict().items()):
        v = t.detach().cpu().contiguous()
        h.update(n.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def parameter_hash(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(module.named_parameters()):
        tensor = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def grad_norm(ps) -> float:
    return math.sqrt(
        sum(
            float(p.grad.detach().float().square().sum())
            for p in ps
            if p.grad is not None
        )
    )


class M2Time(nn.Module):
    def __init__(self):
        super().__init__()
        width = 2 * K + N * V + N + N * V
        self.proj = nn.Linear(base.HIDDEN, width, bias=False)
        self.conv = nn.Conv1d(
            2 * K + N * V, 2 * K + N * V, 4, groups=2 * K + N * V, bias=False
        )
        self.A_log = nn.Parameter(torch.empty(N))
        self.dt_bias = nn.Parameter(torch.empty(N))
        self.W = nn.Parameter(torch.eye(V).repeat(N, 1, 1))
        self.D = nn.Parameter(torch.ones(N, V))
        self.norm = RMSNorm(N * V)
        self.out = nn.Linear(N * V, base.HIDDEN, bias=False)
        self.mode = "nonlinear"
        self.collect = False
        self.last = {}
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.conv.weight)
        with torch.no_grad():
            self.conv.weight[:, :, -1] = 1
        torch.manual_seed(93017)
        with torch.no_grad():
            a = torch.empty(N).uniform_(0.0, 16.0).clamp_min(1e-4)
            self.A_log.copy_(a.log())
            dt = torch.exp(torch.empty(N).uniform_(math.log(1e-3), math.log(0.1)))
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        nn.init.xavier_uniform_(self.out.weight)

    def ingredients(self, x):
        z = self.proj(x)
        q, k, v, f, g = z.split((K, K, N * V, N, N * V), -1)
        qkv = torch.cat((q, k, v), -1).transpose(1, 2)
        qkv = F.silu(self.conv(F.pad(qkv, (3, 0))).transpose(1, 2))
        q, k, v = qkv.split((K, K, N * V), -1)
        return q, k, v.view(*v.shape[:-1], N, V), f, g.view(*g.shape[:-1], N, V)

    def step(self, q, k, v, fi, g, h, nonlinear=True):
        f = torch.exp(-self.A_log.exp() * F.softplus(fi + self.dt_bias))
        pre = h @ self.W + k[:, None, :, None] * v[:, :, None, :]
        z = torch.tanh(pre) if nonlinear else pre
        hn = f[:, :, None, None] * h + (1 - f)[:, :, None, None] * z
        y = torch.einsum("bnkv,bk->bnv", hn, q) + self.D * v
        o = self.out(self.norm((y * F.silu(g)).flatten(1)))
        return o, hn, pre, z

    def forward(self, x, initial=None):
        q, k, v, f, g = self.ingredients(x)
        b, t, _ = x.shape
        h = x.new_zeros(b, N, K, V) if initial is None else initial
        outs = []
        changed = 0
        nonlinear = self.mode != "linear"
        for i in range(t):
            before = h
            o, h, pre, z = self.step(
                q[:, i], k[:, i], v[:, i], f[:, i], g[:, i], h, nonlinear
            )
            outs.append(o)
            changed += int(((h - before).abs().amax((-1, -2, -3)) > CHANGE).sum())
        if self.collect:
            self.last = {
                "state_change_rate": changed / (b * t),
                "state_finite": bool(torch.isfinite(h).all()),
                "final_state": h.detach(),
            }
        return torch.stack(outs, 1), h


class M2Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = M2Time()
        self.norm2 = nn.LayerNorm(base.HIDDEN)
        self.channel = nn.Sequential(nn.Linear(96, 384), nn.GELU(), nn.Linear(384, 96))

    def forward(self, x):
        y, _ = self.time(x)
        x = x + y
        return x + self.channel(self.norm2(x))


class HybridBackbone(nn.Module):
    def __init__(self, hgrn, m2):
        super().__init__()
        self.hgrn = hgrn
        self.m2 = m2
        self.skip = False

    def forward(self, x):
        x = self.hgrn(
            x, torch.zeros(g75.HGRN_STATE, device=x.device, dtype=x.dtype), False
        )
        return x if self.skip else self.m2(x)


class Model(nn.Module):
    def __init__(self, table, hgrn):
        super().__init__()
        self.projection = base.GLIMProjection(table)
        self.backbone = HybridBackbone(hgrn, M2Block())
        self.head = nn.Linear(96, table.shape[0])

    def forward(self, ids):
        return self.head(self.backbone(self.projection(ids)))


def build(table, shuffled, seed):
    refs = g91.build_models(table, shuffled, seed)
    cand = Model(table, copy.deepcopy(refs[g91.HGRN].backbone.blocks[0])).float()
    variants = {TRUE: cand, SHUFFLE: copy.deepcopy(cand), LINEAR: copy.deepcopy(cand)}
    variants[SHUFFLE].projection.struct_table.copy_(shuffled)
    variants[LINEAR].backbone.m2.time.mode = "linear"
    models = {
        **variants,
        SERIAL: refs[g91.HYBRID],
        HGRN: refs[g91.HGRN],
        HAWK: refs[g91.HAWK],
        RWKV: refs[g91.RWKV],
    }
    for m in models.values():
        m.projection.linear.load_state_dict(cand.projection.linear.state_dict())
        m.projection.norm.load_state_dict(cand.projection.norm.state_dict())
        m.head.load_state_dict(cand.head.state_dict())
    return models


def params(models):
    counts = {a: base.count_parameters(m) for a, m in models.items()}
    exact = len({parameter_hash(models[a]) for a in (TRUE, SHUFFLE, LINEAR)}) == 1
    ok = (
        counts[TRUE] == (479285, 225012)
        and counts[SHUFFLE] == counts[TRUE]
        and counts[LINEAR] == counts[TRUE]
        and counts[RWKV] == (477953, 223680)
        and exact
    )
    return {
        "counts": {a: {"total": v[0], "body": v[1]} for a, v in counts.items()},
        "candidate_initial_exact": exact,
        "pass": ok,
    }


def groups(m):
    if isinstance(m, Model):
        t = m.backbone.m2.time
        return {
            "hgrn": grad_norm(m.backbone.hgrn.parameters()),
            "qkvfg": grad_norm(t.proj.parameters()) + grad_norm(t.conv.parameters()),
            "transition": grad_norm([t.W]),
            "forget": grad_norm([t.A_log, t.dt_bias]),
            "residual": grad_norm([t.D]),
            "output": grad_norm(list(t.norm.parameters()) + list(t.out.parameters())),
        }
    return {"body": grad_norm(m.backbone.parameters())}


def train(m, arm, ids, starts, heldout, device):
    opt = g90.optimizer(m)
    trace = []
    first = {}
    chars = 0
    m.train()
    for s in range(g90.STEPS):
        x, y, _ = g90.make_batch(
            ids, starts[s * 8 : (s + 1) * 8], heldout, device, True
        )
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        if s == 0:
            first = groups(m)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if not torch.isfinite(loss) or any(
            not torch.isfinite(p).all() for p in m.parameters()
        ):
            raise FloatingPointError(arm)
        trace.append(float(loss) / math.log(2))
        chars += int(y.ne(-100).sum())
    return {
        "steps": 3,
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1],
        "first_step_gradient_norms": first,
        "all_registered_gradients_live": all(v > 1e-6 for v in first.values()),
        "valid_target_characters": chars,
        "finite": True,
    }


@torch.no_grad()
def direct(models, ids, starts, heldout, device):
    x, _, _ = g90.make_batch(ids, starts, heldout, device, False)
    a = models[TRUE]
    a.eval()
    a.backbone.m2.time.collect = True
    full = a(x)
    state = a.backbone.m2.time.last
    others = {SHUFFLE: models[SHUFFLE](x), LINEAR: models[LINEAR](x)}
    a.backbone.skip = True
    others["NO_M2"] = a(x)
    a.backbone.skip = False
    a.backbone.m2.time.collect = False
    rates = {
        k: float(((full - v).abs().amax(-1) > CHANGE).float().mean())
        for k, v in others.items()
    }
    return {
        "changed_rates": rates,
        "state_change_rate": state["state_change_rate"],
        "state_finite": state["state_finite"],
        "pass": min(rates.values()) >= 0.2
        and state["state_change_rate"] >= 0.2
        and state["state_finite"],
    }


def losses(logits, y):
    return F.cross_entropy(
        logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none"
    ).view_as(y)


def pair(a, b, mask):
    d = b[mask] - a[mask]
    w = int((d > 1e-9).sum())
    losses_count = int((d < -1e-9).sum())
    return {
        "wins": w,
        "losses": losses_count,
        "non_ties": w + losses_count,
        "signed_direction": (w - losses_count) / max(1, w + losses_count),
    }


@torch.no_grad()
def score(models, ids, starts, heldout, device):
    x, y, rare = g90.make_batch(ids, starts, heldout, device, False)
    valid = y.ne(-100)
    rare &= valid
    ls = {a: losses(m.eval()(x), y) for a, m in models.items()}

    def section(mask):
        vals = {a: float(ls[a][mask].mean()) / math.log(2) for a in ARMS}
        return {
            **vals,
            "tokens": int(mask.sum()),
            "gains": {a: vals[a] - vals[TRUE] for a in CONTROLS},
            "paired": {a: pair(ls[TRUE], ls[a], mask) for a in CONTROLS},
        }

    return {"general": section(valid), "unlearned_context": section(rare)}


@torch.no_grad()
def outputs(models, ids, starts, device):
    p = torch.stack([ids[s : s + 80] for s in starts[:4]]).to(device)
    out = {}
    private = {}
    for a, m in models.items():
        cur = p.clone()
        rows = [[] for _ in range(4)]
        m.eval()
        for _ in range(48):
            n = m(cur[:, -128:])[:, -1].argmax(-1)
            cur = torch.cat((cur, n[:, None]), 1)
            for i, v in enumerate(n.tolist()):
                rows[i].append(v)
        out[a] = g90.sequence_metrics(rows)
        private[a] = rows
    return out, private


def judge(r):
    g = r["score"]["general"]
    u = r["score"]["unlearned_context"]
    o = r["output"]
    checks = {
        "general": all(v >= 0.02 for v in g["gains"].values())
        and all(
            v["signed_direction"] > 0 and v["non_ties"] >= 128
            for v in g["paired"].values()
        ),
        "unlearned": u["tokens"] >= 24
        and all(v >= 0.02 for v in u["gains"].values())
        and all(v["signed_direction"] > 0 for v in u["paired"].values()),
        "output": o[TRUE]["valid_character_rate"]
        >= max(o[a]["valid_character_rate"] for a in CONTROLS)
        and o[TRUE]["trigram_repetition_rate"]
        <= min(o[a]["trigram_repetition_rate"] for a in CONTROLS)
        and o[TRUE]["unique_character_rate"]
        >= max(o[a]["unique_character_rate"] for a in CONTROLS)
        and o[TRUE]["prompt_fourgram_overlap"]
        <= min(o[a]["prompt_fourgram_overlap"] for a in CONTROLS)
        and o[TRUE]["trigram_repetition_rate"] <= 0.95
        and o[TRUE]["unique_character_rate"] >= 0.04
        and o[TRUE]["prompt_fourgram_overlap"] <= 0.95,
    }
    return {
        "checks": checks,
        "pass": all(checks.values()),
        "decision": "PASS_AUTHORIZE_M2RNN_CONFIRMATION"
        if all(checks.values())
        else "STOP_HGRN_M2RNN_SERIAL_NO_NUMERIC_REPAIR",
    }


def selftest():
    torch.manual_seed(1)
    t = M2Time().double()
    x = torch.randn(2, 128, 96, dtype=torch.float64)
    t.collect = True
    y, h = t(x)
    q, k, v, f, g = t.ingredients(x)
    hs = x.new_zeros(2, N, K, V)
    ys = []
    for i in range(128):
        z, hs, _, _ = t.step(q[:, i], k[:, i], v[:, i], f[:, i], g[:, i], hs, True)
        ys.append(z)
    err = max(float((y - torch.stack(ys, 1)).abs().max()), float((h - hs).abs().max()))
    table = torch.randint(0, 2, (2561, 58)).float()
    sh = table.roll(1, 0)
    pc = params(build(table, sh, 1))
    return {
        "checks": {
            "full_step": err <= 1e-10,
            "parameters": pc["pass"],
            "finite": bool(torch.isfinite(y).all()),
        },
        "max_abs": err,
        "pass": err <= 1e-10 and pc["pass"],
    }


def execute(mode, data, checkpoint, preflight, output):
    started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise ContractError("CUDA required")
    contract = g81.load_contract(data, checkpoint)
    samples = g90.sample_contract(contract)
    seed = PREFLIGHT_SEED if mode == "preflight" else SEED
    sh, perm, cr = base.make_frequency_matched_shuffle(
        contract["table"], contract["train_ids"], contract["vocab_chars"], seed + 91
    )
    models = build(contract["table"], sh, seed)
    pr = params(models)
    if not samples["pass"] or not pr["pass"] or cr < 0.9:
        raise ContractError("contract")
    models = {a: m.to(device) for a, m in models.items()}
    if mode == "preflight":
        ids = contract["train_ids"]
        starts = g90.official_train_starts(g90.PREFLIGHT_TRAIN_START)
        ev = g90.PREFLIGHT_EVAL_STARTS
    else:
        prior = json.loads(preflight.read_text(encoding="utf-8"))
        if prior.get("verdict") != "PASS_PREFLIGHT_AUTHORIZE_RUN":
            raise ContractError("preflight")
        ids = contract["train_ids"]
        starts = samples["train_starts"]
        ev = samples["eval_starts"]
    d = direct(models, ids, ev, contract["heldout"], device)
    if not d["pass"]:
        raise ContractError("direct")
    tr = {
        a: train(
            models[a], a, contract["train_ids"], starts, contract["heldout"], device
        )
        for a in ARMS
    }
    if any(
        v["loss_drop"] < 0.05 or not v["all_registered_gradients_live"]
        for v in tr.values()
    ):
        raise ContractError("learning")
    sc = score(
        models,
        ids if mode == "preflight" else contract["eval_ids"],
        ev,
        contract["heldout"],
        device,
    )
    om, private = outputs(
        models, ids if mode == "preflight" else contract["eval_ids"], ev, device
    )
    result = {
        "experiment": EXPERIMENT,
        "mode": mode,
        "status": "complete",
        "parameter_contract": pr,
        "sample_contract": samples,
        "shuffle_changed_rate": cr,
        "direct_activation": d,
        "cost_ledger": {
            "wall_seconds": time.perf_counter() - started,
            "training_characters": sum(
                v["valid_target_characters"] for v in tr.values()
            ),
            "evaluation_characters": len(ARMS) * 1008,
            "generation_characters": len(ARMS) * 192,
            "external_pretrained_calls": 0,
            "agents": 1,
        },
    }
    if mode == "preflight":
        result.update(
            {
                "verdict": "PASS_PREFLIGHT_AUTHORIZE_RUN",
                "training_contract": {
                    a: {
                        "loss_drop_pass": v["loss_drop"] >= 0.05,
                        "gradients_live": v["all_registered_gradients_live"],
                    }
                    for a, v in tr.items()
                },
                "performance_score_opened": False,
            }
        )
    else:
        result.update(
            {
                "training": tr,
                "score": sc,
                "output": om,
                "output_ids": private,
                "performance_score_opened": True,
            }
        )
        result["judgment"] = judge(result)
        result["verdict"] = result["judgment"]["decision"]
    atomic(output, result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("self-test", "preflight", "run"), required=True)
    p.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    p.add_argument(
        "--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt")
    )
    p.add_argument(
        "--preflight", type=Path, default=Path("GLIM93_LOCAL_PREFLIGHT.json")
    )
    p.add_argument("--output", type=Path, default=Path("GLIM93_LOCAL_RESULTS.json"))
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.mode == "self-test":
        print(json.dumps(selftest(), ensure_ascii=False, indent=2))
        return
    r = execute(a.mode, a.data, a.checkpoint, a.preflight, a.output)
    print(
        json.dumps(
            {"verdict": r["verdict"], "output": str(a.output)}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
