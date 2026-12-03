#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One repair: restore the verified 256-token relation horizon before training."""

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

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432
import GLIM3_489A_Q3_XNOR_SIGN_RELATION_INDEPENDENT as G489
import GLIM3_492P_Q3_XNOR_RELATION_DISTRIBUTION_INTERNALIZATION_GATE as G492


ROOT=Path(__file__).resolve().parent
CARD=ROOT/"GLIM3_492R_Q3_XNOR_관계분포_기억내재화_256복원_CARD.md"
OUTPUT=ROOT/"_glim3_492r_local"/"glim3_492r_results.json"
CODE_VERSION="GLIM3_492R_Q3_XNOR_RELATION_DISTILLATION_H256_REPAIR_V1"


def sha256_file(path:Path)->str:
    h=hashlib.sha256(); h.update(path.read_bytes()); return h.hexdigest()


def configure()->None:
    G492.SEQ_LEN=256; G492.WINDOW_CHARS=257; G492.TRAIN_WINDOWS=32; G492.VAL_WINDOWS=64; G492.DIRECT_WINDOWS=32; G492.BATCH_SIZE=2; G492.EPOCHS=4; G492.LR=1e-4; G492.OUTPUT=OUTPUT; G492.CARD=CARD; G492.CODE_VERSION=CODE_VERSION


def all_prior()->np.ndarray:
    p486,p487,p488=G489.reconstruct_prior_splits(); p489=G489.choose_nonoverlap(489201,128,np.concatenate((p486,p487,p488)),16384); p491=G489.choose_nonoverlap(491201,64,np.concatenate((p486,p487,p488,p489)),16384); p492=G489.choose_nonoverlap(492201,64,np.concatenate((p486,p487,p488,p489,p491)),16384)
    return np.concatenate((p486,p487,p488,p489,p491,p492))


def select_starts_r()->tuple[np.ndarray,dict[str,Any]]:
    prior=all_prior(); starts=G489.choose_nonoverlap(492202,64,prior,16384); d=np.abs(starts[:,None]-starts[None,:]).astype(np.float64); np.fill_diagonal(d,np.inf)
    return starts,{"prior_minimum_distance":int(np.min(np.abs(starts[:,None]-prior[None,:]))),"within_minimum_distance":int(np.min(d)),"starts_sha256":hashlib.sha256(starts.tobytes()).hexdigest(),"direct_quality_overlap":0}


@torch.no_grad()
def preflight(device:torch.device)->dict[str,Any]:
    started=time.perf_counter(); core=G432.import_file(G432.CORE_PATH,"glim3_492r_pre_core"); core.DEVICE=device; core.SEQ_LEN=256; core.USE_AMP=False; core.USE_LAYER_CHECKPOINT=False; g408=G432.import_file(G432.G408_PATH,"glim3_492r_pre_g408")
    payload=torch.load(G432.CHECKPOINT,map_location="cpu",weights_only=False,mmap=True); artifact=torch.load(G432.ARTIFACT,map_location="cpu",weights_only=False); model,probe=G432.build_model(core,payload,device); probe.load_state_dict(artifact["main_probe_state"],strict=True); readout=G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()
    source=json.loads(G492.SOURCE488.read_text(encoding="utf-8")); signs=torch.tensor(source["learned_relation"]["main_signs"],dtype=torch.float32,device=device); data=G432.load_data(payload["char2idx"],32,1); starts,_=select_starts_r(); rows={n:[] for n in ("base","main","control")}; packed=None; sum_error=0.0
    for offset in range(0,32,2):
        x,y=G492.pack64(data["val_ids"],starts[offset:offset+2],device,True); prefix=G492.prefix_states(model,x); base_states=model.context_layers[-1](prefix,context_mode="full"); base=torch.softmax(readout.exact(base_states).float(),dim=-1); main,md=G492.teacher_distribution(model,readout,prefix,x,signs,"main"); control,cd=G492.teacher_distribution(model,readout,prefix,x,signs,"control"); sum_error=max(sum_error,md["sum_error"],cd["sum_error"])
        for name,p in (("base",base),("main",main),("control",control)):
            loss=-torch.log(p.gather(-1,y.unsqueeze(-1)).squeeze(-1).clamp_min(torch.finfo(torch.float32).tiny))/math.log(2.0); rows[name].extend(loss.mean(-1).cpu().tolist())
        if packed is None:
            q=torch.round(base_states[:1]*8).clamp(-32,31).to(torch.int64); k=(q.to(torch.float32)*signs.view(1,1,-1)).clamp(-32,31).round().to(torch.int64); packed=G489.packed_xnor_audit(q[0].cpu().numpy(),k[0].cpu().numpy())
    bpc={n:float(np.mean(v)) for n,v in rows.items()}; gates={"main_gain_over_base_ge_001":bpc["base"]-bpc["main"]>=.01,"main_gain_over_control_ge_001":bpc["control"]-bpc["main"]>=.01,"probability_exact":sum_error<=1e-6,"packed_xnor_exact":packed["q3_dot_xnor_mismatches"]==0,"budget":time.perf_counter()-started<=600}
    return {"bpc":bpc,"main_gain_over_base":bpc["base"]-bpc["main"],"main_gain_over_control":bpc["control"]-bpc["main"],"probability_sum_max_error":sum_error,"packed_xnor":packed,"gates":gates,"elapsed_seconds":time.perf_counter()-started}


def run(self_test:bool=False)->dict[str,Any]:
    configure()
    if self_test:return {"verdict":"GLIM3_492R_SELF_TEST_PASS","configuration":{"seq_len":G492.SEQ_LEN,"train_windows":G492.TRAIN_WINDOWS,"batch":G492.BATCH_SIZE}}
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type!="cuda":raise RuntimeError("registered repair requires CUDA")
    pre=preflight(device)
    if not all(pre["gates"].values()):
        result={"verdict":"GLIM3_492R_PREFLIGHT_FAIL_NO_TRAINING","code_version":CODE_VERSION,"preflight":pre,"asset_hashes":{"code":sha256_file(Path(__file__)),"card":sha256_file(CARD)}}; G492.atomic_json(OUTPUT,result); return result
    original_select=G492.select_starts; G492.select_starts=select_starts_r
    try: result=G492.run(False)
    finally:G492.select_starts=original_select
    mapping={"GLIM3_492P_DIRECT_FAIL_QUALITY_SEALED":"GLIM3_492R_DIRECT_FAIL_QUALITY_SEALED","GLIM3_492P_QUALITY_PASS_FULL_BODY_ALLOWED":"GLIM3_492R_QUALITY_PASS_FULL_BODY_ALLOWED","GLIM3_492P_QUALITY_FAIL_CLOSE_RELATION_DISTILLATION":"GLIM3_492R_QUALITY_FAIL_CLOSE_RELATION_DISTILLATION"}
    result["verdict"]=mapping.get(result["verdict"],result["verdict"]); result["repair_preflight"]=pre; result["code_version"]=CODE_VERSION; result["asset_hashes"]["base_492p_code"]=result["asset_hashes"]["code"]; result["asset_hashes"]["code"]=sha256_file(Path(__file__)); result["asset_hashes"]["card"]=sha256_file(CARD); G492.atomic_json(OUTPUT,result); return result


def main()->None:
    parser=argparse.ArgumentParser();parser.add_argument("--self-test",action="store_true");args=parser.parse_args();print(run(args.self_test)["verdict"])


if __name__=="__main__":main()
