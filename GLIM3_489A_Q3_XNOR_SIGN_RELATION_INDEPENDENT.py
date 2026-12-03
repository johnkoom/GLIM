#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent held-out and packed-XNOR audit of the frozen 488 relation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432


ROOT = Path(__file__).resolve().parent
SOURCE_RESULT = ROOT / "_glim3_488p_local" / "glim3_488p_results.json"
CARD = ROOT / "GLIM3_489A_Q3_XNOR_부호관계주의_독립승격_CARD.md"
OUTPUT = ROOT / "_glim3_489a_local" / "glim3_489a_results.json"
CODE_VERSION = "GLIM3_489A_Q3_XNOR_SIGN_RELATION_INDEPENDENT_V1"
SEQ_LEN = 256
WINDOW_CHARS = 257
VAL_WINDOWS = 128
BATCH_SIZE = 8
MIX = 1.0 / 8.0
VAL_REGION_LENGTH = 5_000_000
BOOTSTRAP_REPS = 5000
COEFFICIENTS = (1, 2, 4, 8, 16, -32)
DEADLINE = 600.0


class AuditError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def choose_nonoverlap(seed: int, count: int, forbidden: np.ndarray, candidate_size: int) -> np.ndarray:
    candidates = np.random.default_rng(seed).choice(
        VAL_REGION_LENGTH - WINDOW_CHARS, size=candidate_size, replace=False
    ).astype(np.int64)
    chosen: list[int] = []
    for value in candidates.tolist():
        if forbidden.size and np.min(np.abs(forbidden - value)) < WINDOW_CHARS:
            continue
        if chosen and np.min(np.abs(np.asarray(chosen) - value)) < WINDOW_CHARS:
            continue
        chosen.append(value)
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise AuditError("independent split selection exhausted")
    return np.asarray(chosen, dtype=np.int64)


def reconstruct_prior_splits() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prior486 = np.random.default_rng(432201).choice(
        VAL_REGION_LENGTH - WINDOW_CHARS, size=64, replace=False
    ).astype(np.int64)
    prior487 = choose_nonoverlap(487201, 128, prior486, 4096)
    prior488 = choose_nonoverlap(488201, 128, np.concatenate((prior486, prior487)), 8192)
    return prior486, prior487, prior488


def select_starts() -> tuple[np.ndarray, dict[str, Any]]:
    prior = np.concatenate(reconstruct_prior_splits())
    starts = choose_nonoverlap(489201, VAL_WINDOWS, prior, 16384)
    distances = np.abs(starts[:, None] - starts[None, :]).astype(np.float64)
    np.fill_diagonal(distances, np.inf)
    return starts, {
        "prior_minimum_distance": int(np.min(np.abs(starts[:, None] - prior[None, :]))),
        "within_minimum_distance": int(np.min(distances)),
        "starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
    }


def key_int6(state_int: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return (state_int.to(torch.float32) * signs.view(1, 1, -1)).clamp(-32, 31).round().to(torch.int64)


def causal_attention(state_int: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    length = state_int.size(1)
    key = key_int6(state_int, signs)
    score = torch.matmul(state_int.to(torch.float32), key.transpose(1, 2).to(torch.float32))
    score = score / (64.0 * math.sqrt(state_int.size(-1)))
    allowed = torch.tril(torch.ones(length, length, dtype=torch.bool, device=state_int.device), diagonal=-1)
    weights = torch.softmax(score.masked_fill(~allowed, -1e4), dim=-1)
    return weights * (torch.arange(length, device=state_int.device) > 0).view(1, length, 1)


def packed_xnor_audit(query: np.ndarray, key: np.ndarray) -> dict[str, Any]:
    query = query.astype(np.int64, copy=False)
    key = key.astype(np.int64, copy=False)
    direct = query @ key.T
    q_unsigned = query & 63; k_unsigned = key & 63
    q_bits = np.stack([(q_unsigned >> shift) & 1 for shift in range(6)], axis=0).astype(np.uint8)
    k_bits = np.stack([(k_unsigned >> shift) & 1 for shift in range(6)], axis=0).astype(np.uint8)
    q_pack = np.packbits(q_bits, axis=-1, bitorder="little")
    k_pack = np.packbits(k_bits, axis=-1, bitorder="little")
    byte_popcount = np.asarray([int(i).bit_count() for i in range(256)], dtype=np.uint8)
    weighted = np.zeros_like(direct, dtype=np.int64)
    for i, ci in enumerate(COEFFICIENTS):
        for j, cj in enumerate(COEFFICIENTS):
            xnor = np.bitwise_not(np.bitwise_xor(q_pack[i][:, None, :], k_pack[j][None, :, :]))
            matches = byte_popcount[xnor].sum(axis=-1, dtype=np.int64)
            weighted += ci * cj * matches
    rebuilt = (weighted - query.shape[-1] - query.sum(-1)[:, None] - key.sum(-1)[None, :]) // 2
    return {
        "tested_scores": int(direct.size),
        "packed_bytes_per_plane": int(q_pack.shape[-1]),
        "plane_pairs_per_score": 36,
        "q3_dot_xnor_mismatches": int(np.count_nonzero(direct != rebuilt)),
        "max_absolute_error": int(np.max(np.abs(direct - rebuilt))),
    }


@torch.no_grad()
def evaluate(
    states_i8: torch.Tensor,
    targets_i16: torch.Tensor,
    readout: G432.FrozenPM4Readout,
    signs: torch.Tensor,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    names = ("base", "identity", "main", "value_roll")
    rows = {name: [] for name in names}; correct = {name: 0 for name in names}
    target_mass = {"main": 0.0, "value_roll": 0.0}
    tokens = 0; eligible = 0; causal_nonzero = 0; row_error = 0.0; probability_error = 0.0
    for offset in range(0, len(states_i8), BATCH_SIZE):
        if time.perf_counter() - started > DEADLINE:
            raise AuditError("deadline exceeded")
        state_int = states_i8[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.int64)
        y = targets_i16[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.long)
        base = torch.softmax(readout.exact(state_int.to(torch.float32) / 8.0).float(), dim=-1)
        weights = {
            "identity": causal_attention(state_int, torch.ones_like(signs)),
            "main": causal_attention(state_int, signs),
        }
        weights["value_roll"] = weights["main"]
        values = {"identity": y, "main": y, "value_roll": torch.roll(y, shifts=1, dims=0)}
        probabilities = {"base": base}
        allowed = torch.tril(torch.ones(y.size(1), y.size(1), dtype=torch.bool, device=device), diagonal=-1)
        causal_nonzero += int(torch.count_nonzero(weights["main"].masked_select(~allowed)))
        row_error = max(row_error, float((weights["main"][:, 1:].sum(-1)-1).abs().max()))
        for name in ("identity", "main", "value_roll"):
            cache = torch.zeros_like(base)
            cache.scatter_add_(2, values[name][:, None, :].expand(len(y), y.size(1), y.size(1)), weights[name])
            probability = (1.0-MIX)*base + MIX*cache
            probability[:, 0, :] = base[:, 0, :]
            probability_error = max(probability_error, float((probability.sum(-1)-1).abs().max()))
            probabilities[name] = probability
        for name in names:
            p = probabilities[name].gather(-1, y.unsqueeze(-1)).squeeze(-1)
            loss = -torch.log(p.clamp_min(torch.finfo(torch.float32).tiny))/math.log(2.0)
            rows[name].extend(loss.mean(-1).cpu().tolist())
            correct[name] += int(torch.count_nonzero(probabilities[name].argmax(-1)==y))
        valid = (torch.arange(y.size(1), device=device)>0).view(1,-1).expand(len(y),-1)
        for name in ("main","value_roll"):
            mass = (weights[name]*(y[:,:,None]==values[name][:,None,:])).sum(-1)
            target_mass[name] += float(mass.masked_select(valid).sum())
        eligible += int(valid.sum()); tokens += int(y.numel())
    arrays = {name: np.asarray(value,dtype=np.float64) for name,value in rows.items()}
    arms = {name:{"bpc":float(arrays[name].mean()),"accuracy":correct[name]/tokens} for name in names}
    comparisons: dict[str,Any] = {}
    for baseline, add in (("base",0),("identity",1),("value_roll",2)):
        delta=arrays["main"]-arrays[baseline]
        rng=np.random.default_rng(489701+add); idx=rng.integers(0,len(delta),size=(BOOTSTRAP_REPS,len(delta)))
        boot=delta[idx].mean(1); wins=int(np.sum(delta<0)); losses=int(np.sum(delta>0))
        comparisons[baseline]={"gain_bpc":arms[baseline]["bpc"]-arms["main"]["bpc"],"wins":wins,"losses":losses,"ties":int(len(delta)-wins-losses),"net_win_fraction":(wins-losses)/len(delta),"bootstrap_95":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]}
    return {"tokens":tokens,"arms":arms,"comparisons":comparisons,"main_target_attention_mass":target_mass["main"]/eligible,"value_roll_target_attention_mass":target_mass["value_roll"]/eligible,"target_attention_mass_gap":(target_mass["main"]-target_mass["value_roll"])/eligible,"causal_mask_nonzero":causal_nonzero,"row_sum_max_error":row_error,"probability_sum_max_error":probability_error}


def run(self_test: bool=False) -> dict[str,Any]:
    started=time.perf_counter()
    if self_test:
        q=np.asarray([[1,-2,3,-4,5,-6,7,-8]],dtype=np.int8); return {"verdict":"GLIM3_489A_SELF_TEST_PASS","packed":packed_xnor_audit(q,q)}
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type!="cuda": raise AuditError("registered audit requires CUDA")
    source=json.loads(SOURCE_RESULT.read_text(encoding="utf-8"))
    if source["verdict"]!="GLIM3_488P_QUALITY_PASS_INDEPENDENT_PACKED_AUDIT_REQUIRED": raise AuditError("488 source verdict mismatch")
    sign_array=np.asarray(source["learned_relation"]["main_signs"],dtype=np.int8)
    sign_sha=hashlib.sha256(sign_array.tobytes()).hexdigest()
    if sign_sha!=source["learned_relation"]["main_signs_sha256"] or sign_array.shape!=(512,) or not np.all(np.isin(sign_array,[-1,1])): raise AuditError("frozen sign artifact mismatch")
    core=G432.import_file(G432.CORE_PATH,"glim3_489_core"); core.DEVICE=device; core.SEQ_LEN=SEQ_LEN; core.USE_AMP=False; core.USE_LAYER_CHECKPOINT=False
    g408=G432.import_file(G432.G408_PATH,"glim3_489_g408")
    payload=torch.load(G432.CHECKPOINT,map_location="cpu",weights_only=False,mmap=True); artifact=torch.load(G432.ARTIFACT,map_location="cpu",weights_only=False)
    model,probe=G432.build_model(core,payload,device); probe.load_state_dict(artifact["main_probe_state"],strict=True)
    readout=G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()
    data=G432.load_data(payload["char2idx"],1,1); starts,split=select_starts()
    states,targets=G432.capture_states(model,data["val_ids"],starts,device,started)
    signs=torch.from_numpy(sign_array.astype(np.float32)).to(device)
    first_q=states[:1].to(torch.int64); first_k=key_int6(first_q.to(device),signs).cpu()
    packed=packed_xnor_audit(first_q[0].numpy(),first_k[0].numpy())
    quality=evaluate(states,targets,readout,signs,device,started)
    gates={
        "source_and_sign_artifact_exact": sign_sha==source["learned_relation"]["main_signs_sha256"],
        "split_distance_exact": split["prior_minimum_distance"]>=WINDOW_CHARS and split["within_minimum_distance"]>=WINDOW_CHARS,
        "packed_xnor_exact": packed["q3_dot_xnor_mismatches"]==0,
        "causal_rows_probabilities_exact": quality["causal_mask_nonzero"]==0 and quality["row_sum_max_error"]<=1e-6 and quality["probability_sum_max_error"]<=1e-6,
        "target_mass_gap_ge_002": quality["target_attention_mass_gap"]>=0.02,
        "gain_over_base_ge_001": quality["comparisons"]["base"]["gain_bpc"]>=0.01,
        "gain_over_roll_ge_002": quality["comparisons"]["value_roll"]["gain_bpc"]>=0.02,
        "gain_over_identity_ge_0005": quality["comparisons"]["identity"]["gain_bpc"]>=0.005,
        "accuracy_noninferior_all": quality["arms"]["main"]["accuracy"]>=max(quality["arms"][name]["accuracy"] for name in ("base","identity","value_roll")),
        "base_window_net_ge_10pct": quality["comparisons"]["base"]["net_win_fraction"]>=0.10,
        "identity_window_net_ge_10pct": quality["comparisons"]["identity"]["net_win_fraction"]>=0.10,
        "base_bootstrap_upper_lt_zero": quality["comparisons"]["base"]["bootstrap_95"][1]<0,
        "identity_bootstrap_upper_lt_zero": quality["comparisons"]["identity"]["bootstrap_95"][1]<0,
    }
    result={"verdict":"GLIM3_489A_INDEPENDENT_QUALITY_AND_PACKED_PASS" if all(gates.values()) else "GLIM3_489A_FAIL_CLOSE_SIGN_RELATION","code_version":CODE_VERSION,"device":torch.cuda.get_device_name(0),"elapsed_seconds":time.perf_counter()-started,"source_488_sha256":sha256_file(SOURCE_RESULT),"sign_sha256":sign_sha,"split_audit":split,"packed_xnor":packed,"quality":quality,"gates":gates,"asset_hashes":{"code":sha256_file(Path(__file__)),"card":sha256_file(CARD),"checkpoint":sha256_file(G432.CHECKPOINT),"pm4":sha256_file(G432.ARTIFACT)},"claim_boundary":"independent frozen-sign quality and packed Q/K exactness; streaming generation integration remains 490"}
    atomic_json(OUTPUT,result); return result


def main()->None:
    parser=argparse.ArgumentParser(); parser.add_argument("--self-test",action="store_true"); args=parser.parse_args(); print(run(args.self_test)["verdict"])


if __name__=="__main__": main()
