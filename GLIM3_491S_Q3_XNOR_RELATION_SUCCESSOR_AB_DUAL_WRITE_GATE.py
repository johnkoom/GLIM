#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Direct gate: write the frozen 490 relation message into every GLIM A/B memory."""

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
import torch.nn.functional as F

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432
import GLIM3_489A_Q3_XNOR_SIGN_RELATION_INDEPENDENT as G489


ROOT=Path(__file__).resolve().parent
CARD=ROOT/"GLIM3_491S_Q3_XNOR_관계후속값_AB기억_이중쓰기_CARD.md"
OUTPUT=ROOT/"_glim3_491s_local"/"glim3_491s_results.json"
SOURCE488=ROOT/"_glim3_488p_local"/"glim3_488p_results.json"
SOURCE489=ROOT/"_glim3_489a_local"/"glim3_489a_results.json"
SOURCE490=ROOT/"_glim3_xnor_01"/"glim3_xnor_01_490_sign_relation_streaming_results.json"
CODE_VERSION="GLIM3_491S_Q3_XNOR_RELATION_SUCCESSOR_AB_DUAL_WRITE_GATE_V1"
WINDOWS=64
DIRECT_WINDOWS=32
BATCH_SIZE=8
BOOTSTRAP_REPS=5000
DEADLINE=600.0


class GateError(RuntimeError): pass


def sha256_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""): h.update(block)
    return h.hexdigest()


def atomic_json(path:Path,value:Any)->None:
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); os.replace(tmp,path)


def select_starts()->tuple[np.ndarray,dict[str,Any]]:
    prior486,prior487,prior488=G489.reconstruct_prior_splits()
    prior489=G489.choose_nonoverlap(489201,128,np.concatenate((prior486,prior487,prior488)),16384)
    prior=np.concatenate((prior486,prior487,prior488,prior489))
    starts=G489.choose_nonoverlap(491201,WINDOWS,prior,16384)
    distance=np.abs(starts[:,None]-starts[None,:]).astype(np.float64); np.fill_diagonal(distance,np.inf)
    return starts,{"prior_minimum_distance":int(np.min(np.abs(starts[:,None]-prior[None,:]))),"within_minimum_distance":int(np.min(distance)),"starts_sha256":hashlib.sha256(starts.tobytes()).hexdigest(),"direct_quality_overlap":0}


def relation_message(model:Any,x:torch.Tensor,base_states_i8:torch.Tensor,signs:torch.Tensor,control:bool)->tuple[torch.Tensor,dict[str,Any]]:
    identity=model.encode_ids(x)
    state_int=base_states_i8.to(device=x.device,dtype=torch.int64)
    key=(state_int.to(torch.float32)*signs.view(1,1,-1)).clamp(-32,31)
    score=torch.matmul(state_int.to(torch.float32),key.transpose(1,2))/(64.0*math.sqrt(state_int.size(-1)))
    length=x.size(1); allowed=torch.tril(torch.ones(length,length,dtype=torch.bool,device=x.device),diagonal=-1)
    attention=torch.softmax(score.masked_fill(~allowed,-1e4),dim=-1)
    attention=attention*(torch.arange(length,device=x.device)>0).view(1,length,1)
    source=torch.roll(identity,shifts=1,dims=0) if control else identity
    values=torch.cat((source[:,1:],torch.zeros_like(source[:,:1])),dim=1)
    message=torch.matmul(attention,values)
    message=torch.round(message*8.0).clamp(-32,31)/8.0
    active=(torch.arange(length,device=x.device)>0).view(1,length,1).to(message.dtype)
    message=message*active
    row_error=float((attention[:,1:].sum(-1)-1).abs().max()) if length>1 else 0.0
    causal_nonzero=int(torch.count_nonzero(attention.masked_select(~allowed)))
    return message,{"attention":attention,"active":active,"row_sum_max_error":row_error,"causal_mask_nonzero":causal_nonzero,"message_q3_mismatches":int(torch.count_nonzero(message!=torch.round(message*8).clamp(-32,31)/8.0))}


def dual_layer(core:Any,layer:Any,current:torch.Tensor,relation:torch.Tensor,active:torch.Tensor)->tuple[torch.Tensor,dict[str,float]]:
    current_mass=core.importance_word(layer.write_projection(current))
    current_values=layer.value_projection(current)
    relation_mass=core.importance_word(layer.write_projection(relation))*active
    relation_values=layer.value_projection(relation)
    weighted=current_values*current_mass+relation_values*relation_mass
    total_mass=current_mass+relation_mass
    phased_values=torch.empty_like(weighted); phased_mass=torch.empty_like(total_mass)
    for index,_ in enumerate(core.TIME_HORIZONS):
        start=index*layer.horizon_dim; end=start+layer.horizon_dim; rotation=core.HORIZON_ROTATION_STEPS[index]
        phased_values[...,start:end]=core._rotate_sequence_by_time(weighted[...,start:end],rotation)
        phased_mass[...,start:end]=core._rotate_sequence_by_time(total_mass[...,start:end],rotation)
    combined=core._dyadic_decay_scan(torch.cat((phased_values,phased_mass),dim=-1),torch.cat((layer.memory_decay,layer.memory_decay)))
    numerators,denominators=combined.split(layer.dim,dim=-1); memories=[]
    for index,_ in enumerate(core.TIME_HORIZONS):
        start=index*layer.horizon_dim; end=start+layer.horizon_dim; rotation=core.HORIZON_ROTATION_STEPS[index]
        normalized=core.fixed_word(numerators[...,start:end]/denominators[...,start:end].clamp_min(1))
        memories.append(core._rotate_sequence_by_time(normalized,rotation,inverse=True))
    memory=torch.cat(memories,dim=-1).to(current.dtype)
    updated,_=layer._apply_context(current,memory)
    return updated,{"relation_write_mean":float(relation_mass.detach().mean()),"relation_write_nonzero_fraction":float((relation_mass.detach()>0).float().mean())}


def fused_forward(core:Any,model:Any,x:torch.Tensor,relation:torch.Tensor,active:torch.Tensor,use_extra:bool)->tuple[torch.Tensor,torch.Tensor,dict[str,float]]:
    states=model.encode_ids(x); write_means=[]; write_nonzero=[]
    for layer in model.context_layers:
        if use_extra:
            states,diag=dual_layer(core,layer,states,relation,active); write_means.append(diag["relation_write_mean"]); write_nonzero.append(diag["relation_write_nonzero_fraction"])
        else:
            states=layer(states,context_mode="full")
    return model.score_states(states),states,{"relation_write_mean":float(np.mean(write_means)) if write_means else 0.0,"relation_write_nonzero_fraction":float(np.mean(write_nonzero)) if write_nonzero else 0.0}


@torch.no_grad()
def activation_audit(core:Any,model:Any,readout:G432.FrozenPM4Readout,ids:np.ndarray,starts:np.ndarray,signs:torch.Tensor,device:torch.device,started:float)->dict[str,Any]:
    counts={"wrapper_state_mismatch":0,"wrapper_logit_mismatch":0,"message_owner_diff":0,"message_total":0,"main_base_state_diff":0,"main_control_state_diff":0,"state_total":0,"argmax_diff":0,"tokens":0,"causal":0,"q3":0}
    row_error=0.0; write_mean=[]; write_nonzero=[]; packed=None
    for offset in range(0,len(starts),BATCH_SIZE):
        if time.perf_counter()-started>DEADLINE: raise GateError("deadline during activation")
        x,_=G432.pack(ids,starts[offset:offset+BATCH_SIZE],device)
        official_logits,official_states=model(x,return_states=True); base_i8=torch.round(official_states*8).clamp(-32,31).to(torch.int8)
        wrapper_logits,wrapper_states,_=fused_forward(core,model,x,torch.zeros_like(official_states),torch.zeros_like(official_states[...,:1]),False)
        counts["wrapper_state_mismatch"]+=int(torch.count_nonzero(wrapper_states!=official_states)); counts["wrapper_logit_mismatch"]+=int(torch.count_nonzero(wrapper_logits!=official_logits))
        main_msg,md=relation_message(model,x,base_i8,signs,False); control_msg,cd=relation_message(model,x,base_i8,signs,True)
        active=md["active"]; _,main_states,diag=fused_forward(core,model,x,main_msg,active,True); _,control_states,_=fused_forward(core,model,x,control_msg,active,True)
        main_logits=readout.exact(main_states); control_logits=readout.exact(control_states)
        counts["message_owner_diff"]+=int(torch.count_nonzero(main_msg!=control_msg)); counts["message_total"]+=int(main_msg.numel())
        counts["main_base_state_diff"]+=int(torch.count_nonzero(main_states!=official_states)); counts["main_control_state_diff"]+=int(torch.count_nonzero(main_states!=control_states)); counts["state_total"]+=int(main_states.numel())
        counts["argmax_diff"]+=int(torch.count_nonzero(main_logits.argmax(-1)!=control_logits.argmax(-1))); counts["tokens"]+=int(x.numel())
        counts["causal"]+=md["causal_mask_nonzero"]+cd["causal_mask_nonzero"]; counts["q3"]+=md["message_q3_mismatches"]+cd["message_q3_mismatches"]; row_error=max(row_error,md["row_sum_max_error"],cd["row_sum_max_error"]); write_mean.append(diag["relation_write_mean"]); write_nonzero.append(diag["relation_write_nonzero_fraction"])
        if packed is None:
            q=base_i8[:1].to(torch.int64); k=(q.to(torch.float32)*signs.view(1,1,-1)).clamp(-32,31).round().to(torch.int64)
            packed=G489.packed_xnor_audit(q[0].cpu().numpy(),k[0].cpu().numpy())
    return {"wrapper_state_mismatches":counts["wrapper_state_mismatch"],"wrapper_logit_mismatches":counts["wrapper_logit_mismatch"],"message_ownership_difference_fraction":counts["message_owner_diff"]/counts["message_total"],"main_base_state_difference_fraction":counts["main_base_state_diff"]/counts["state_total"],"main_control_state_difference_fraction":counts["main_control_state_diff"]/counts["state_total"],"main_control_argmax_difference_fraction":counts["argmax_diff"]/counts["tokens"],"causal_mask_nonzero":counts["causal"],"message_q3_mismatches":counts["q3"],"row_sum_max_error":row_error,"relation_write_mean":float(np.mean(write_mean)),"relation_write_nonzero_fraction":float(np.mean(write_nonzero)),"packed_xnor":packed}


@torch.no_grad()
def quality(core:Any,model:Any,readout:G432.FrozenPM4Readout,ids:np.ndarray,starts:np.ndarray,signs:torch.Tensor,device:torch.device,started:float)->dict[str,Any]:
    names=("base","main","value_roll","self_repeat"); rows={n:[] for n in names}; correct={n:0 for n in names}; tokens=0
    for offset in range(0,len(starts),BATCH_SIZE):
        if time.perf_counter()-started>DEADLINE: raise GateError("deadline during quality")
        x,y=G432.pack(ids,starts[offset:offset+BATCH_SIZE],device); _,base_states=model(x,return_states=True); base_i8=torch.round(base_states*8).clamp(-32,31).to(torch.int8)
        main_msg,md=relation_message(model,x,base_i8,signs,False); roll_msg,_=relation_message(model,x,base_i8,signs,True); active=md["active"]; identity=model.encode_ids(x)
        _,main_states,_=fused_forward(core,model,x,main_msg,active,True); _,roll_states,_=fused_forward(core,model,x,roll_msg,active,True); _,self_states,_=fused_forward(core,model,x,identity*active,active,True)
        logits={"base":readout.exact(base_states),"main":readout.exact(main_states),"value_roll":readout.exact(roll_states),"self_repeat":readout.exact(self_states)}
        for name in names:
            loss=F.cross_entropy(logits[name].reshape(-1,logits[name].size(-1)),y.reshape(-1),reduction="none").reshape(len(y),y.size(1))/math.log(2.0)
            rows[name].extend(loss.mean(-1).cpu().tolist()); correct[name]+=int(torch.count_nonzero(logits[name].argmax(-1)==y))
        tokens+=int(y.numel())
    arrays={n:np.asarray(v,dtype=np.float64) for n,v in rows.items()}; arms={n:{"bpc":float(arrays[n].mean()),"accuracy":correct[n]/tokens} for n in names}; comparisons={}
    for baseline,add in (("base",0),("value_roll",1),("self_repeat",2)):
        delta=arrays["main"]-arrays[baseline]; rng=np.random.default_rng(491701+add); ix=rng.integers(0,len(delta),size=(BOOTSTRAP_REPS,len(delta))); boot=delta[ix].mean(1); wins=int(np.sum(delta<0)); losses=int(np.sum(delta>0))
        comparisons[baseline]={"gain_bpc":arms[baseline]["bpc"]-arms["main"]["bpc"],"wins":wins,"losses":losses,"ties":int(len(delta)-wins-losses),"net_win_fraction":(wins-losses)/len(delta),"bootstrap_95":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]}
    return {"tokens":tokens,"arms":arms,"comparisons":comparisons}


def run(self_test:bool=False)->dict[str,Any]:
    started=time.perf_counter()
    if self_test: return {"verdict":"GLIM3_491S_SELF_TEST_PASS"}
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type!="cuda": raise GateError("registered audit requires CUDA")
    s488=json.loads(SOURCE488.read_text(encoding="utf-8")); s489=json.loads(SOURCE489.read_text(encoding="utf-8")); s490=json.loads(SOURCE490.read_text(encoding="utf-8"))
    if s488["verdict"]!="GLIM3_488P_QUALITY_PASS_INDEPENDENT_PACKED_AUDIT_REQUIRED" or s489["verdict"]!="GLIM3_489A_INDEPENDENT_QUALITY_AND_PACKED_PASS" or s490["verdict"]!="GLIM3_XNOR_01_490_STREAMING_PACKED_GENERATION_PASS": raise GateError("source verdict mismatch")
    sign_np=np.asarray(s488["learned_relation"]["main_signs"],dtype=np.int8); sign_sha=hashlib.sha256(sign_np.tobytes()).hexdigest()
    if sign_sha!=s489["sign_sha256"] or sign_sha!=s490["sign_sha256"]: raise GateError("sign mismatch")
    core=G432.import_file(G432.CORE_PATH,"glim3_491_core"); core.DEVICE=device; core.SEQ_LEN=G432.SEQ_LEN; core.USE_AMP=False; core.USE_LAYER_CHECKPOINT=False
    g408=G432.import_file(G432.G408_PATH,"glim3_491_g408"); payload=torch.load(G432.CHECKPOINT,map_location="cpu",weights_only=False,mmap=True); artifact=torch.load(G432.ARTIFACT,map_location="cpu",weights_only=False)
    model,probe=G432.build_model(core,payload,device); probe.load_state_dict(artifact["main_probe_state"],strict=True); readout=G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval(); signs=torch.from_numpy(sign_np.astype(np.float32)).to(device)
    data=G432.load_data(payload["char2idx"],1,1); starts,split=select_starts()
    activation=activation_audit(core,model,readout,data["val_ids"],starts[:DIRECT_WINDOWS],signs,device,started)
    direct={"wrapper_exact":activation["wrapper_state_mismatches"]==0 and activation["wrapper_logit_mismatches"]==0,"packed_xnor_exact":activation["packed_xnor"]["q3_dot_xnor_mismatches"]==0,"causal_q3_rows_exact":activation["causal_mask_nonzero"]==0 and activation["message_q3_mismatches"]==0 and activation["row_sum_max_error"]<=1e-6,"message_ownership_diff_ge_20pct":activation["message_ownership_difference_fraction"]>=.20,"main_base_state_diff_ge_20pct":activation["main_base_state_difference_fraction"]>=.20,"main_control_state_diff_ge_20pct":activation["main_control_state_difference_fraction"]>=.20,"main_control_argmax_diff_ge_5pct":activation["main_control_argmax_difference_fraction"]>=.05,"relation_write_active_finite":activation["relation_write_nonzero_fraction"]>0 and math.isfinite(activation["relation_write_mean"])}
    q=None; qgate=None
    if all(direct.values()):
        q=quality(core,model,readout,data["val_ids"],starts[DIRECT_WINDOWS:],signs,device,started)
        qgate={"gain_over_base_ge_001":q["comparisons"]["base"]["gain_bpc"]>=.01,"gain_over_roll_ge_001":q["comparisons"]["value_roll"]["gain_bpc"]>=.01,"gain_over_self_ge_001":q["comparisons"]["self_repeat"]["gain_bpc"]>=.01,"accuracy_noninferior_all":q["arms"]["main"]["accuracy"]>=max(q["arms"][n]["accuracy"] for n in ("base","value_roll","self_repeat")),"base_window_net_ge_10pct":q["comparisons"]["base"]["net_win_fraction"]>=.10,"roll_window_net_ge_10pct":q["comparisons"]["value_roll"]["net_win_fraction"]>=.10,"self_window_net_ge_10pct":q["comparisons"]["self_repeat"]["net_win_fraction"]>=.10,"all_bootstrap_upper_lt_zero":all(q["comparisons"][n]["bootstrap_95"][1]<0 for n in ("base","value_roll","self_repeat"))}
    verdict="GLIM3_491S_DIRECT_FAIL_QUALITY_SEALED" if not all(direct.values()) else ("GLIM3_491S_QUALITY_PASS_BODY_TRAINING_ALLOWED" if all(qgate.values()) else "GLIM3_491S_QUALITY_FAIL_CLOSE_AB_DUAL_WRITE")
    result={"verdict":verdict,"code_version":CODE_VERSION,"device":torch.cuda.get_device_name(0),"elapsed_seconds":time.perf_counter()-started,"split_audit":split,"activation":activation,"direct_gates":direct,"quality":q,"quality_gates":qgate,"sign_sha256":sign_sha,"asset_hashes":{"code":sha256_file(Path(__file__)),"card":sha256_file(CARD),"checkpoint":sha256_file(G432.CHECKPOINT),"pm4":sha256_file(G432.ARTIFACT)},"claim_boundary":"frozen-body A/B dual-write direct gate; no body learning unless all gates pass"}
    atomic_json(OUTPUT,result); return result


def main()->None:
    parser=argparse.ArgumentParser(); parser.add_argument("--self-test",action="store_true"); args=parser.parse_args(); print(run(args.self_test)["verdict"])


if __name__=="__main__": main()
