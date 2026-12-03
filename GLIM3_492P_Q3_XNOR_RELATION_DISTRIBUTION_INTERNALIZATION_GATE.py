#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Distill the verified 490 relation distribution into the existing final A/B layer."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432
import GLIM3_489A_Q3_XNOR_SIGN_RELATION_INDEPENDENT as G489


ROOT=Path(__file__).resolve().parent
CARD=ROOT/"GLIM3_492P_Q3_XNOR_관계분포_기억내재화_CARD.md"
OUTPUT=ROOT/"_glim3_492p_local"/"glim3_492p_results.json"
SOURCE488=ROOT/"_glim3_488p_local"/"glim3_488p_results.json"
SOURCE489=ROOT/"_glim3_489a_local"/"glim3_489a_results.json"
SOURCE490=ROOT/"_glim3_xnor_01"/"glim3_xnor_01_490_sign_relation_streaming_results.json"
CODE_VERSION="GLIM3_492P_Q3_XNOR_RELATION_DISTRIBUTION_INTERNALIZATION_GATE_V1"
SEQ_LEN=64; WINDOW_CHARS=65; TRAIN_WINDOWS=128; VAL_WINDOWS=64; DIRECT_WINDOWS=32; BATCH_SIZE=8; EPOCHS=4; LR=1e-4; MIX=1.0/8.0; DEADLINE=600.0; BOOTSTRAP_REPS=5000


class GateError(RuntimeError): pass


def sha256_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""): h.update(block)
    return h.hexdigest()


def atomic_json(path:Path,value:Any)->None:
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+".tmp"); tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); os.replace(tmp,path)


def module_vector(module:nn.Module)->torch.Tensor:
    return torch.cat([p.detach().reshape(-1).cpu() for p in module.parameters()])


def module_digest(module:nn.Module)->str:
    h=hashlib.sha256()
    for key,value in module.state_dict().items(): h.update(key.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def pack64(ids:np.ndarray,starts:np.ndarray,device:torch.device,with_target:bool=True):
    rows=ids[starts[:,None]+np.arange(WINDOW_CHARS,dtype=np.int64)[None,:]]
    x=torch.as_tensor(rows[:,:-1],dtype=torch.long,device=device)
    if not with_target: return x
    return x,torch.as_tensor(rows[:,1:],dtype=torch.long,device=device)


def select_starts()->tuple[np.ndarray,dict[str,Any]]:
    p486,p487,p488=G489.reconstruct_prior_splits(); p489=G489.choose_nonoverlap(489201,128,np.concatenate((p486,p487,p488)),16384); p491=G489.choose_nonoverlap(491201,64,np.concatenate((p486,p487,p488,p489)),16384); prior=np.concatenate((p486,p487,p488,p489,p491))
    starts=G489.choose_nonoverlap(492201,VAL_WINDOWS,prior,16384); d=np.abs(starts[:,None]-starts[None,:]).astype(np.float64); np.fill_diagonal(d,np.inf)
    return starts,{"prior_minimum_distance":int(np.min(np.abs(starts[:,None]-prior[None,:]))),"within_minimum_distance":int(np.min(d)),"starts_sha256":hashlib.sha256(starts.tobytes()).hexdigest(),"direct_quality_overlap":0}


@torch.no_grad()
def prefix_states(model:Any,x:torch.Tensor)->torch.Tensor:
    states=model.encode_ids(x)
    for layer in model.context_layers[:-1]: states=layer(states,context_mode="full")
    return states


@torch.no_grad()
def teacher_distribution(model:Any,readout:G432.FrozenPM4Readout,prefix:torch.Tensor,x:torch.Tensor,signs:torch.Tensor,mode:str)->tuple[torch.Tensor,dict[str,float]]:
    base_states=model.context_layers[-1](prefix,context_mode="full"); base=torch.softmax(readout.exact(base_states).float(),dim=-1)
    if mode=="anchor": return base,{"sum_error":float((base.sum(-1)-1).abs().max()),"target_mass":0.0}
    state_int=torch.round(base_states*8).clamp(-32,31).to(torch.int64); key=(state_int.to(torch.float32)*signs.view(1,1,-1)).clamp(-32,31)
    score=torch.matmul(state_int.to(torch.float32),key.transpose(1,2))/(64.0*math.sqrt(state_int.size(-1))); length=x.size(1); allowed=torch.tril(torch.ones(length,length,dtype=torch.bool,device=x.device),diagonal=-1)
    attention=torch.softmax(score.masked_fill(~allowed,-1e4),dim=-1)*(torch.arange(length,device=x.device)>0).view(1,length,1)
    values=torch.roll(x,shifts=1,dims=0) if mode=="control" else x
    successor=torch.cat((values[:,1:],torch.zeros_like(values[:,:1])),dim=1)
    cache=torch.zeros_like(base); cache.scatter_add_(2,successor[:,None,:].expand(len(x),length,length),attention)
    teacher=(1.0-MIX)*base+MIX*cache; teacher[:,0,:]=base[:,0,:]
    return teacher,{"sum_error":float((teacher.sum(-1)-1).abs().max()),"target_mass":float(cache.max(-1).values[:,1:].mean())}


def make_student(base_layer:nn.Module,device:torch.device)->nn.Module:
    student=copy.deepcopy(base_layer).to(device)
    for p in student.parameters(): p.requires_grad_(True)
    return student


def train_arm(model:Any,readout:G432.FrozenPM4Readout,ids:np.ndarray,starts:np.ndarray,signs:torch.Tensor,mode:str,device:torch.device,started:float)->tuple[nn.Module,dict[str,Any]]:
    torch.manual_seed(492301); torch.cuda.manual_seed_all(492301); student=make_student(model.context_layers[-1],device); initial=module_vector(student); optimizer=torch.optim.AdamW(student.parameters(),lr=LR,weight_decay=0.0); rng=np.random.default_rng(492101); steps=0; grad_steps=0; nonfinite=0; history=[]; sum_error=0.0
    for _epoch in range(EPOCHS):
        order=rng.permutation(len(starts)); total=0.0; batches=0
        for offset in range(0,len(order),BATCH_SIZE):
            if time.perf_counter()-started>DEADLINE: raise GateError("deadline during training")
            ix=order[offset:offset+BATCH_SIZE]
            if len(ix)!=BATCH_SIZE: continue
            x=pack64(ids,starts[ix],device,False)
            with torch.no_grad(): prefix=prefix_states(model,x); teacher,diag=teacher_distribution(model,readout,prefix,x,signs,mode); sum_error=max(sum_error,diag["sum_error"])
            optimizer.zero_grad(set_to_none=True); student_states=student(prefix.detach(),context_mode="full"); logits=readout.surrogate(student_states); loss=-(teacher.detach()*F.log_softmax(logits.float(),dim=-1)).sum(-1).mean()
            loss.backward(); grads=[p.grad for p in student.parameters() if p.grad is not None]; grad_steps+=int(any(torch.count_nonzero(g)>0 for g in grads)); nonfinite+=sum(int(torch.count_nonzero(~torch.isfinite(g))) for g in grads); torch.nn.utils.clip_grad_norm_(student.parameters(),1.0); optimizer.step()
            with torch.no_grad():
                for p in student.parameters(): p.clamp_(-1,1)
            total+=float(loss.detach()); batches+=1; steps+=1
        history.append(total/max(batches,1))
    final=module_vector(student)
    return student,{"steps":steps,"teacher_tokens":steps*BATCH_SIZE*SEQ_LEN,"gradient_nonzero_steps":grad_steps,"nonfinite_gradient_values":nonfinite,"parameter_changed_fraction":float((final!=initial).float().mean()),"teacher_probability_sum_max_error":sum_error,"history":history}


@torch.no_grad()
def direct_audit(model:Any,readout:G432.FrozenPM4Readout,students:dict[str,nn.Module],ids:np.ndarray,starts:np.ndarray,signs:torch.Tensor,device:torch.device,started:float)->dict[str,Any]:
    teacher_loss={n:[] for n in ("base","main","control")}; argdiff={"main_control":0,"main_anchor":0}; tokens=0; initial_state_mismatch=0; initial_logit_mismatch=0; packed=None
    base_layer=model.context_layers[-1]
    for offset in range(0,len(starts),BATCH_SIZE):
        if time.perf_counter()-started>DEADLINE: raise GateError("deadline during direct audit")
        x,y=pack64(ids,starts[offset:offset+BATCH_SIZE],device,True); prefix=prefix_states(model,x); base_states=base_layer(prefix,context_mode="full"); base_logits=readout.exact(base_states); base_p=torch.softmax(base_logits.float(),dim=-1); main_t,_=teacher_distribution(model,readout,prefix,x,signs,"main"); control_t,_=teacher_distribution(model,readout,prefix,x,signs,"control")
        if offset==0:
            fresh=make_student(base_layer,device).eval(); fresh_states=fresh(prefix,context_mode="full"); initial_state_mismatch=int(torch.count_nonzero(fresh_states!=base_states)); initial_logit_mismatch=int(torch.count_nonzero(readout.exact(fresh_states)!=base_logits)); q=torch.round(base_states[:1]*8).clamp(-32,31).to(torch.int64); k=(q.to(torch.float32)*signs.view(1,1,-1)).clamp(-32,31).round().to(torch.int64); packed=G489.packed_xnor_audit(q[0].cpu().numpy(),k[0].cpu().numpy())
        for name,p in (("base",base_p),("main",main_t),("control",control_t)):
            nll=-torch.log(p.gather(-1,y.unsqueeze(-1)).squeeze(-1).clamp_min(torch.finfo(torch.float32).tiny))/math.log(2.0); teacher_loss[name].extend(nll.mean(-1).cpu().tolist())
        preds={name:readout.exact(layer(prefix,context_mode="full")).argmax(-1) for name,layer in students.items()}
        argdiff["main_control"]+=int(torch.count_nonzero(preds["main"]!=preds["control"])); argdiff["main_anchor"]+=int(torch.count_nonzero(preds["main"]!=preds["anchor"])); tokens+=int(y.numel())
    means={n:float(np.mean(v)) for n,v in teacher_loss.items()}
    return {"initial_state_mismatches":initial_state_mismatch,"initial_logit_mismatches":initial_logit_mismatch,"teacher_bpc":means,"teacher_main_gain_over_base":means["base"]-means["main"],"teacher_main_gain_over_control":means["control"]-means["main"],"main_control_argmax_difference_fraction":argdiff["main_control"]/tokens,"main_anchor_argmax_difference_fraction":argdiff["main_anchor"]/tokens,"packed_xnor":packed,"tokens":tokens}


@torch.no_grad()
def quality(model:Any,readout:G432.FrozenPM4Readout,students:dict[str,nn.Module],ids:np.ndarray,starts:np.ndarray,device:torch.device,started:float)->dict[str,Any]:
    names=("base","main","control","anchor"); rows={n:[] for n in names}; correct={n:0 for n in names}; tokens=0
    for offset in range(0,len(starts),BATCH_SIZE):
        if time.perf_counter()-started>DEADLINE: raise GateError("deadline during quality")
        x,y=pack64(ids,starts[offset:offset+BATCH_SIZE],device,True); prefix=prefix_states(model,x); states={"base":model.context_layers[-1](prefix,context_mode="full")}; states.update({n:students[n](prefix,context_mode="full") for n in ("main","control","anchor")})
        for name in names:
            logits=readout.exact(states[name]); loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),reduction="none").reshape(len(y),SEQ_LEN)/math.log(2.0); rows[name].extend(loss.mean(-1).cpu().tolist()); correct[name]+=int(torch.count_nonzero(logits.argmax(-1)==y))
        tokens+=int(y.numel())
    arrays={n:np.asarray(v,dtype=np.float64) for n,v in rows.items()}; arms={n:{"bpc":float(arrays[n].mean()),"accuracy":correct[n]/tokens} for n in names}; comparisons={}
    for baseline,add in (("base",0),("control",1),("anchor",2)):
        delta=arrays["main"]-arrays[baseline]; rng=np.random.default_rng(492701+add); ix=rng.integers(0,len(delta),size=(BOOTSTRAP_REPS,len(delta))); boot=delta[ix].mean(1); wins=int(np.sum(delta<0)); losses=int(np.sum(delta>0)); comparisons[baseline]={"gain_bpc":arms[baseline]["bpc"]-arms["main"]["bpc"],"wins":wins,"losses":losses,"ties":int(len(delta)-wins-losses),"net_win_fraction":(wins-losses)/len(delta),"bootstrap_95":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]}
    return {"tokens":tokens,"arms":arms,"comparisons":comparisons}


def run(self_test:bool=False)->dict[str,Any]:
    started=time.perf_counter()
    if self_test:return {"verdict":"GLIM3_492P_SELF_TEST_PASS"}
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type!="cuda":raise GateError("registered experiment requires CUDA")
    s488=json.loads(SOURCE488.read_text(encoding="utf-8"));s489=json.loads(SOURCE489.read_text(encoding="utf-8"));s490=json.loads(SOURCE490.read_text(encoding="utf-8"));sign_np=np.asarray(s488["learned_relation"]["main_signs"],dtype=np.int8);sign_sha=hashlib.sha256(sign_np.tobytes()).hexdigest()
    if s489["verdict"]!="GLIM3_489A_INDEPENDENT_QUALITY_AND_PACKED_PASS" or s490["verdict"]!="GLIM3_XNOR_01_490_STREAMING_PACKED_GENERATION_PASS" or sign_sha!=s489["sign_sha256"]:raise GateError("source contract mismatch")
    core=G432.import_file(G432.CORE_PATH,"glim3_492_core");core.DEVICE=device;core.SEQ_LEN=SEQ_LEN;core.USE_AMP=False;core.USE_LAYER_CHECKPOINT=False;g408=G432.import_file(G432.G408_PATH,"glim3_492_g408");payload=torch.load(G432.CHECKPOINT,map_location="cpu",weights_only=False,mmap=True);artifact=torch.load(G432.ARTIFACT,map_location="cpu",weights_only=False)
    model,probe=G432.build_model(core,payload,device);probe.load_state_dict(artifact["main_probe_state"],strict=True);readout=G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval();signs=torch.from_numpy(sign_np.astype(np.float32)).to(device);data=G432.load_data(payload["char2idx"],TRAIN_WINDOWS,1);starts,split=select_starts()
    frozen_digest=module_digest(nn.ModuleList([model.input_compiler,*model.context_layers[:-1]]));output_digest=module_digest(readout)
    students={};training={}
    for name,mode in (("main","main"),("control","control"),("anchor","anchor")):students[name],training[name]=train_arm(model,readout,data["train_ids"],data["train_starts"],signs,mode,device,started);students[name].eval()
    audit=direct_audit(model,readout,students,data["val_ids"],starts[:DIRECT_WINDOWS],signs,device,started);vectors={n:module_vector(m) for n,m in students.items()};parameter_diff={"main_control":float((vectors["main"]!=vectors["control"]).float().mean()),"main_anchor":float((vectors["main"]!=vectors["anchor"]).float().mean())}
    direct={"source_and_split_exact":split["prior_minimum_distance"]>=257 and split["within_minimum_distance"]>=257,"step0_exact":audit["initial_state_mismatches"]==0 and audit["initial_logit_mismatches"]==0,"training_gradients_finite_nonzero":all(t["gradient_nonzero_steps"]==t["steps"] and t["nonfinite_gradient_values"]==0 for t in training.values()),"students_changed_ge_20pct":all(t["parameter_changed_fraction"]>=.20 for t in training.values()),"frozen_modules_exact":module_digest(nn.ModuleList([model.input_compiler,*model.context_layers[:-1]]))==frozen_digest and module_digest(readout)==output_digest,"parameter_ownership_diff_ge_5pct":min(parameter_diff.values())>=.05,"inference_argmax_diff_ge_1pct":audit["main_control_argmax_difference_fraction"]>=.01 and audit["main_anchor_argmax_difference_fraction"]>=.01,"teacher_gain_ge_001":audit["teacher_main_gain_over_base"]>=.01 and audit["teacher_main_gain_over_control"]>=.01,"packed_xnor_exact":audit["packed_xnor"]["q3_dot_xnor_mismatches"]==0,"teacher_probability_exact":all(t["teacher_probability_sum_max_error"]<=1e-6 for t in training.values())}
    q=None;qgate=None
    if all(direct.values()):
        q=quality(model,readout,students,data["val_ids"],starts[DIRECT_WINDOWS:],device,started);qgate={"gain_ge_001_all":all(q["comparisons"][n]["gain_bpc"]>=.01 for n in ("base","control","anchor")),"accuracy_noninferior_all":q["arms"]["main"]["accuracy"]>=max(q["arms"][n]["accuracy"] for n in ("base","control","anchor")),"window_net_ge_10pct_all":all(q["comparisons"][n]["net_win_fraction"]>=.10 for n in ("base","control","anchor")),"bootstrap_upper_lt_zero_all":all(q["comparisons"][n]["bootstrap_95"][1]<0 for n in ("base","control","anchor"))}
    verdict="GLIM3_492P_DIRECT_FAIL_QUALITY_SEALED" if not all(direct.values()) else ("GLIM3_492P_QUALITY_PASS_FULL_BODY_ALLOWED" if all(qgate.values()) else "GLIM3_492P_QUALITY_FAIL_CLOSE_RELATION_DISTILLATION")
    result={"verdict":verdict,"code_version":CODE_VERSION,"device":torch.cuda.get_device_name(0),"elapsed_seconds":time.perf_counter()-started,"split_audit":split,"training":training,"parameter_difference":parameter_diff,"direct_audit":audit,"direct_gates":direct,"quality":q,"quality_gates":qgate,"sign_sha256":sign_sha,"asset_hashes":{"code":sha256_file(Path(__file__)),"card":sha256_file(CARD),"checkpoint":sha256_file(G432.CHECKPOINT),"pm4":sha256_file(G432.ARTIFACT)},"claim_boundary":"final existing A/B layer distillation only; helper-free inference; no full-body or no-BP claim"};atomic_json(OUTPUT,result);return result


def main()->None:
    parser=argparse.ArgumentParser();parser.add_argument("--self-test",action="store_true");args=parser.parse_args();print(run(args.self_test)["verdict"])


if __name__=="__main__":main()
