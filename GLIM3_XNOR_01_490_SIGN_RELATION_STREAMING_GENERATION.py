#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Streaming greedy generation with packed Q3/XNOR successor attention."""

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


ROOT=Path(__file__).resolve().parent
SOURCE488=ROOT/"_glim3_488p_local"/"glim3_488p_results.json"
SOURCE489=ROOT/"_glim3_489a_local"/"glim3_489a_results.json"
SOURCE_PM5=ROOT/"_glim3_xnor_01"/"glim3_xnor_01_pm5_colab_results.json"
CARD=ROOT/"GLIM3_XNOR_01_490_부호관계주의_생성종단_CARD.md"
OUTPUT=ROOT/"_glim3_xnor_01"/"glim3_xnor_01_490_sign_relation_streaming_results.json"
PROMPT="것이 무역이다. 그러나 저들에"
STEPS=32
MAX_CONTEXT=256
MIX=1.0/8.0
COEFFICIENTS=(1,2,4,8,16,-32)
CODE_VERSION="GLIM3_XNOR_01_490_SIGN_RELATION_STREAMING_GENERATION_V1"


class GateError(RuntimeError): pass


def sha256_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""): h.update(block)
    return h.hexdigest()


def atomic_json(path:Path,value:Any)->None:
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); os.replace(tmp,path)


def packed_query_key_dot(query:np.ndarray,key:np.ndarray)->np.ndarray:
    q=query.astype(np.int64,copy=False); k=key.astype(np.int64,copy=False)
    qu=q&63; ku=k&63
    qb=np.stack([(qu>>s)&1 for s in range(6)],axis=0).astype(np.uint8)
    kb=np.stack([(ku>>s)&1 for s in range(6)],axis=0).astype(np.uint8)
    qp=np.packbits(qb,axis=-1,bitorder="little")
    kp=np.packbits(kb,axis=-1,bitorder="little")
    lut=np.asarray([int(i).bit_count() for i in range(256)],dtype=np.uint8)
    weighted=np.zeros(len(k),dtype=np.int64)
    for i,ci in enumerate(COEFFICIENTS):
        for j,cj in enumerate(COEFFICIENTS):
            xnor=np.bitwise_not(np.bitwise_xor(qp[i][None,:],kp[j]))
            weighted+=ci*cj*lut[xnor].sum(-1,dtype=np.int64)
    return (weighted-q.size-q.sum()-k.sum(-1))//2


@torch.no_grad()
def next_distribution(
    ids:list[int],model:Any,readout:G432.FrozenPM4Readout,signs:torch.Tensor,device:torch.device
)->tuple[torch.Tensor,dict[str,Any]]:
    context=ids[-MAX_CONTEXT:]
    x=torch.tensor(context,dtype=torch.long,device=device).view(1,-1)
    _,states=model(x,return_states=True)
    state_int=torch.round(states.float()*8.0).clamp(-32,31).to(torch.int64)
    base=torch.softmax(readout.exact(state_int[:,-1:].to(torch.float32)/8.0)[0,0].float(),dim=-1)
    if len(context)<=1:
        return base,{"keys":0,"dot_mismatches":0,"probability_max_error":0.0,"probability_sum_error":float(abs(base.sum()-1)),"finite":bool(torch.isfinite(base).all())}
    query=state_int[0,-1]
    keys=(state_int[0,:-1].to(torch.float32)*signs.view(1,-1)).clamp(-32,31).round().to(torch.int64)
    # int6 products summed over 512 lanes stay below 2^24, so float32 CUDA
    # matmul is integer-exact before the explicit round/cast.
    direct=torch.matmul(keys.to(torch.float32),query.to(torch.float32)).round().to(torch.int64).cpu().numpy()
    packed=packed_query_key_dot(query.cpu().numpy(),keys.cpu().numpy())
    dot_mismatch=int(np.count_nonzero(direct!=packed))
    direct_score=torch.from_numpy(direct).to(device=device,dtype=torch.float32)/(64.0*math.sqrt(query.numel()))
    packed_score=torch.from_numpy(packed).to(device=device,dtype=torch.float32)/(64.0*math.sqrt(query.numel()))
    direct_weights=torch.softmax(direct_score,dim=-1); packed_weights=torch.softmax(packed_score,dim=-1)
    values=torch.tensor(context[1:],dtype=torch.long,device=device)
    direct_cache=torch.zeros_like(base); packed_cache=torch.zeros_like(base)
    direct_cache.scatter_add_(0,values,direct_weights); packed_cache.scatter_add_(0,values,packed_weights)
    direct_probability=(1.0-MIX)*base+MIX*direct_cache
    packed_probability=(1.0-MIX)*base+MIX*packed_cache
    return packed_probability,{
        "keys":len(keys),"dot_mismatches":dot_mismatch,
        "probability_max_error":float((direct_probability-packed_probability).abs().max()),
        "probability_sum_error":float((packed_probability.sum()-1).abs()),
        "direct_id":int(direct_probability.argmax()),"packed_id":int(packed_probability.argmax()),
        "finite":bool(torch.isfinite(packed_probability).all()),
    }


@torch.no_grad()
def generate_relation(ids:list[int],model:Any,readout:G432.FrozenPM4Readout,signs:torch.Tensor,device:torch.device)->dict[str,Any]:
    sequence=list(ids); generated=[]; dot_mismatch=0; id_mismatch=0; max_prob_error=0.0; max_sum_error=0.0; nonfinite=0; keys=[]
    for _ in range(STEPS):
        probability,audit=next_distribution(sequence,model,readout,signs,device)
        token=int(probability.argmax()); sequence.append(token); generated.append(token)
        dot_mismatch+=audit["dot_mismatches"]; id_mismatch+=int(audit.get("direct_id",token)!=audit.get("packed_id",token))
        max_prob_error=max(max_prob_error,audit["probability_max_error"]); max_sum_error=max(max_sum_error,audit["probability_sum_error"]); nonfinite+=int(not audit["finite"]); keys.append(audit["keys"])
    return {"generated_ids":generated,"all_ids":sequence,"dot_mismatches":dot_mismatch,"direct_packed_id_mismatches":id_mismatch,"probability_max_error":max_prob_error,"probability_sum_max_error":max_sum_error,"nonfinite_steps":nonfinite,"key_counts":keys}


@torch.no_grad()
def generate_base(ids:list[int],model:Any,readout:G432.FrozenPM4Readout,device:torch.device)->list[int]:
    sequence=list(ids); generated=[]
    for _ in range(STEPS):
        context=sequence[-MAX_CONTEXT:]; x=torch.tensor(context,dtype=torch.long,device=device).view(1,-1)
        _,states=model(x,return_states=True); state_int=torch.round(states[:,-1:].float()*8.0).clamp(-32,31)
        token=int(readout.exact(state_int/8.0)[0,0].argmax()); sequence.append(token); generated.append(token)
    return generated


def run(self_test:bool=False)->dict[str,Any]:
    started=time.perf_counter()
    if self_test:
        q=np.arange(-32,32,dtype=np.int8); k=np.stack((q,q[::-1])); packed=packed_query_key_dot(q,k); direct=k.astype(np.int64)@q.astype(np.int64)
        return {"verdict":"GLIM3_XNOR_01_490_SELF_TEST_PASS" if np.array_equal(packed,direct) else "SELF_TEST_FAIL","packed":packed.tolist(),"direct":direct.tolist()}
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type!="cuda": raise GateError("registered generation requires CUDA")
    source488=json.loads(SOURCE488.read_text(encoding="utf-8")); source489=json.loads(SOURCE489.read_text(encoding="utf-8")); pm5=json.loads(SOURCE_PM5.read_text(encoding="utf-8"))
    if source488["verdict"]!="GLIM3_488P_QUALITY_PASS_INDEPENDENT_PACKED_AUDIT_REQUIRED" or source489["verdict"]!="GLIM3_489A_INDEPENDENT_QUALITY_AND_PACKED_PASS" or pm5["verdict"]!="GLIM3_XNOR_01_PM5_COLAB_PASS": raise GateError("source promotion verdict mismatch")
    sign_np=np.asarray(source488["learned_relation"]["main_signs"],dtype=np.int8); sign_sha=hashlib.sha256(sign_np.tobytes()).hexdigest()
    if sign_sha!=source489["sign_sha256"]: raise GateError("sign artifact mismatch")
    core=G432.import_file(G432.CORE_PATH,"glim3_490_core"); core.DEVICE=device; core.SEQ_LEN=MAX_CONTEXT; core.USE_AMP=False; core.USE_LAYER_CHECKPOINT=False
    g408=G432.import_file(G432.G408_PATH,"glim3_490_g408")
    payload=torch.load(G432.CHECKPOINT,map_location="cpu",weights_only=False,mmap=True); artifact=torch.load(G432.ARTIFACT,map_location="cpu",weights_only=False)
    model,probe=G432.build_model(core,payload,device); probe.load_state_dict(artifact["main_probe_state"],strict=True); readout=G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()
    char2idx=payload["char2idx"]; idx2char={int(v):k for k,v in char2idx.items()}; unknown=sum(ch not in char2idx for ch in PROMPT); prompt_ids=[char2idx.get(ch,0) for ch in PROMPT]
    signs=torch.from_numpy(sign_np.astype(np.float32)).to(device)
    relation=generate_relation(prompt_ids,model,readout,signs,device); base_ids=generate_base(prompt_ids,model,readout,device)
    output_difference=sum(a!=b for a,b in zip(relation["generated_ids"],base_ids))
    relation_text="".join(idx2char.get(i,"�") for i in relation["generated_ids"]); base_text="".join(idx2char.get(i,"�") for i in base_ids)
    gates={
        "source_verdicts_exact":True,"prompt_oov_zero":unknown==0,
        "packed_dot_exact":relation["dot_mismatches"]==0,
        "full_probability_exact":relation["probability_max_error"]==0.0,
        "greedy_ids_exact":relation["direct_packed_id_mismatches"]==0,
        "probability_normalized_finite":relation["probability_sum_max_error"]<=1e-6 and relation["nonfinite_steps"]==0,
        "causal_key_counts_exact":relation["key_counts"]==list(range(len(prompt_ids)-1,len(prompt_ids)-1+STEPS)),
        "relation_changes_output":output_difference>0,
        "budget_le_600_seconds":time.perf_counter()-started<=600.0,
    }
    result={"verdict":"GLIM3_XNOR_01_490_STREAMING_PACKED_GENERATION_PASS" if all(gates.values()) else "GLIM3_XNOR_01_490_STREAMING_FAIL","code_version":CODE_VERSION,"device":torch.cuda.get_device_name(0),"elapsed_seconds":time.perf_counter()-started,"prompt":PROMPT,"prompt_oov":unknown,"steps":STEPS,"sign_sha256":sign_sha,"relation":relation,"base_generated_ids":base_ids,"output_difference_count":output_difference,"relation_generated_text":relation_text,"base_generated_text":base_text,"gates":gates,"source_hashes":{"488":sha256_file(SOURCE488),"489":sha256_file(SOURCE489),"pm5":sha256_file(SOURCE_PM5)},"asset_hashes":{"code":sha256_file(Path(__file__)),"card":sha256_file(CARD),"checkpoint":sha256_file(G432.CHECKPOINT),"pm4":sha256_file(G432.ARTIFACT)},"claim_boundary":"streaming packed relation exactness and activation; quality inherited from independent 488/489 evaluations"}
    atomic_json(OUTPUT,result); return result


def main()->None:
    parser=argparse.ArgumentParser(); parser.add_argument("--self-test",action="store_true"); args=parser.parse_args(); print(run(args.self_test)["verdict"])


if __name__=="__main__": main()
