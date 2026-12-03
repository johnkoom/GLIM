#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 497P: variable multi-source binary relation graph body."""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parent


def import_file(path: Path, name: str) -> Any:
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G496 = import_file(ROOT / "GLIM3_496P_Q3_XNOR_FULL_BINARY_ATTENTION_BODY_GATE.py", "glim3_497_g496")
G493 = G496.G493
CARD = ROOT / "GLIM3_497P_Q3_XNOR_가변다원천이진관계그래프_CARD.md"
OUTPUT = ROOT / "_glim3_497p_local" / "glim3_497p_results.json"
CODE_VERSION = "GLIM3_497P_VARIABLE_MULTI_SOURCE_BINARY_GRAPH_V1"


class PositiveEdgeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, score: torch.Tensor) -> torch.Tensor:
        return (score > 0).to(score.dtype)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        return (gradient,)


class GraphAttentionBlock(G496.BinaryAttentionBlock):
    def forward(self, states: torch.Tensor, owner_roll: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        source = torch.roll(states, shifts=1, dims=0) if owner_roll else states
        query = self._project(states, self.query_shadow)
        key = self._project(source, self.key_shadow)
        value = self._project(source, self.value_shadow)
        score = torch.matmul(query.float(), key.transpose(-2, -1).float())
        length = states.size(1)
        allowed = torch.tril(
            torch.ones(length, length, dtype=torch.bool, device=states.device), diagonal=0
        )
        adjacency = PositiveEdgeSTE.apply(score) * allowed.view(1, 1, length, length)
        diagonal = torch.eye(length, dtype=adjacency.dtype, device=states.device).view(1, 1, length, length)
        adjacency = torch.maximum(adjacency, diagonal)
        count = adjacency.sum(-1, keepdim=True)
        divisor = torch.pow(2.0, torch.ceil(torch.log2(count.clamp_min(1.0))))
        mixed = torch.matmul(adjacency, value.float()) / divisor
        mixed = mixed.transpose(1, 2).reshape(states.size(0), length, G493.DIM)
        attended = self.output(mixed)
        middle = self.core.fixed_word(states + 0.5 * attended)
        feed = self.ff_down(self.ff_up(middle))
        updated = self.core.fixed_word(middle + 0.5 * feed)
        return updated, {
            "query": query,
            "key": key,
            "value": value,
            "hard": adjacency,
            "count": count,
            "divisor": divisor,
        }


class GraphAttentionLM(G496.BinaryAttentionLM):
    def __init__(self, core: Any, frame_table: torch.Tensor) -> None:
        nn.Module.__init__(self)
        self.core = core
        self.base = core.GLIMBitWordLM(frame_table, dim=G493.DIM, n_layers=0)
        self.blocks = nn.ModuleList(GraphAttentionBlock(core) for _ in range(G496.LAYERS))


def make_graph(core: Any, frame_table: torch.Tensor, state: dict[str, torch.Tensor], device: torch.device) -> GraphAttentionLM:
    torch.manual_seed(G493.INIT_SEED); torch.cuda.manual_seed_all(G493.INIT_SEED)
    model = GraphAttentionLM(core, frame_table).to(device)
    model.load_state_dict(state, strict=True)
    return model


def structural_self_test(core: Any, state: dict[str, torch.Tensor], frame_table: torch.Tensor, data: dict[str, Any], device: torch.device) -> dict[str, Any]:
    model = make_graph(core, frame_table, state, device)
    x, y = G493.pack(data["train_ids"], data["train_starts"][:G493.BATCH_SIZE], device)
    model.train(); logits = model(x, False); loss = G493.training_loss(logits, y); loss.backward()
    gradient_ok = all(any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in b.parameters()) for b in model.blocks)
    if logits.shape != (G493.BATCH_SIZE, G493.SEQ_LEN, frame_table.size(0)) or not gradient_ok:
        raise G493.GateError("graph actual-type self-test failed")
    model.eval()
    with torch.no_grad():
        probe=x[:1].clone(); changed=probe.clone(); changed[:,65:]=torch.roll(changed[:,65:],1,1)
        future_error=float((model(probe)[:,:65]-model(changed)[:,:65]).abs().max())
    if future_error != 0.0:
        raise G493.GateError(f"graph future leakage: {future_error}")
    return {"input_shape":list(x.shape),"output_shape":list(logits.shape),"all_blocks_backward_nonzero":gradient_ok,"future_mutation_prefix_max_error":future_error}


@torch.no_grad()
def exactness_audit(model: GraphAttentionLM, data: dict[str, Any], device: torch.device, xnor: Any) -> dict[str, Any]:
    x,_=G493.pack(data["val_ids"],data["direct_starts"][:1],device)
    _,_,diags=model(x,False,True)
    q=torch.round(diags[0]["query"][0,0]*8).to(torch.int64).cpu().numpy()
    k=torch.round(diags[0]["key"][0,0]*8).to(torch.int64).cpu().numpy()
    packed=xnor.packed_xnor_audit(q,k)
    future=empty=self_missing=edges=allowed_edges=multi=rows=0
    for diag in diags:
        adjacency=diag["hard"]; length=adjacency.size(-1)
        allowed=torch.tril(torch.ones(length,length,dtype=torch.bool,device=device),diagonal=0)
        forbidden=~allowed
        future+=int(torch.count_nonzero(adjacency.masked_select(forbidden.view(1,1,length,length))))
        counts=adjacency.sum(-1); empty+=int(torch.count_nonzero(counts==0)); multi+=int(torch.count_nonzero(counts>=2)); rows+=int(counts.numel())
        diagonal=torch.diagonal(adjacency,dim1=-2,dim2=-1); self_missing+=int(torch.count_nonzero(diagonal!=1))
        edges+=int(adjacency.sum()); allowed_edges+=int(allowed.sum())*adjacency.size(0)*adjacency.size(1)
    return {"packed_xnor":packed,"future_edges_nonzero":future,"empty_rows":empty,"self_edges_missing":self_missing,"edge_density":edges/allowed_edges,"multi_source_row_fraction":multi/rows,"tested_rows":rows}


def run(self_test_only: bool=False) -> dict[str,Any]:
    started=time.perf_counter()
    if not torch.cuda.is_available(): raise G493.GateError("497P requires CUDA")
    device=torch.device("cuda")
    core=G493.import_file(G493.CORE_PATH,"glim3_497_core"); xnor=G493.import_file(G493.XNOR_PATH,"glim3_497_xnor")
    core.DEVICE=device; core.USE_AMP=False; core.USE_LAYER_CHECKPOINT=False
    payload=torch.load(G493.CHECKPOINT,map_location="cpu",weights_only=False,mmap=True)
    char2idx=payload["char2idx"]; idx2char={i:c for c,i in char2idx.items()}; frame_table=core.build_frame_table(idx2char)
    data=G493.load_data(char2idx)
    if data["audit"]["train_oov"] or data["audit"]["validation_oov"]: raise G493.GateError("OOV in registered data")
    torch.manual_seed(G493.INIT_SEED); torch.cuda.manual_seed_all(G493.INIT_SEED)
    template=GraphAttentionLM(core,frame_table); graph_state=copy.deepcopy(template.state_dict()); graph_digest=G493.tensor_digest(graph_state); common_base=copy.deepcopy(template.base.state_dict()); del template
    torch.manual_seed(G493.INIT_SEED); torch.cuda.manual_seed_all(G493.INIT_SEED)
    clean_template=core.GLIMBitWordLM(frame_table,dim=G493.DIM,n_layers=2); clean_state=copy.deepcopy(clean_template.state_dict())
    for name,value in common_base.items():
        if name in clean_state: clean_state[name]=value.clone()
    del clean_template
    preflight=structural_self_test(core,graph_state,frame_table,data,device)
    if self_test_only:
        result={"verdict":"GLIM3_497P_ACTUAL_TYPE_SELF_TEST_PASS","preflight":preflight,"elapsed_seconds":time.perf_counter()-started}; G493.atomic_json(OUTPUT.with_name("glim3_497p_self_test.json"),result); return result
    models:dict[str,nn.Module]={"main":make_graph(core,frame_table,graph_state,device),"owner_roll":make_graph(core,frame_table,graph_state,device),"clean_glim":G493.make_clean(core,frame_table,clean_state,device)}
    initialization={"graph_arms_equal":all(G493.tensor_digest(models[a].state_dict())==graph_digest for a in ("main","owner_roll")),"common_io_equal":len({G496.common_io_digest(m) for m in models.values()})==1}
    if not all(initialization.values()): raise G493.GateError("initialization mismatch")
    training={arm:G496.train_arm(arm,model,data,device,started) for arm,model in models.items()}
    exactness=exactness_audit(models["main"],data,device,xnor); activation=G496.activation_audit(models,data,device)
    gradient_ok=all(all(all(v>0 for v in layer.values()) for layer in training[a]["component_gradient_batches"]) for a in ("main","owner_roll"))
    checks={
        "packed_xnor_exact":exactness["packed_xnor"]["q3_dot_xnor_mismatches"]==0,
        "future_edges_zero":exactness["future_edges_nonzero"]==0,
        "no_empty_rows":exactness["empty_rows"]==0,
        "self_edges_exact":exactness["self_edges_missing"]==0,
        "edge_density_5_to_95pct":.05<=exactness["edge_density"]<=.95,
        "multi_source_rows_ge_20pct":exactness["multi_source_row_fraction"]>=.20,
        "all_attention_components_have_gradients":gradient_ok,
        "binary_weights_changed":all(training[a]["attention_binary_weight_flip_fraction"]>0 for a in ("main","owner_roll")),
        "first_state_owner_difference_ge_20pct":activation["same_model_first_block_owner_difference"]>=.20,
        "final_state_owner_difference_ge_20pct":activation["same_model_final_state_owner_difference"]>=.20,
        "same_model_argmax_difference_ge_5pct":activation["same_model_argmax_owner_difference"]>=.05,
        "trained_arm_argmax_difference_ge_5pct":activation["trained_arm_argmax_owner_difference"]>=.05,
        "all_parameters_finite":all(v["nonfinite_parameters"]==0 for v in training.values()),
    }
    failures=[n for n,p in checks.items() if not p]; direct_pass=not failures
    quality=G496.evaluate_quality(models,data,device) if direct_pass else None
    verdict="GLIM3_497P_NO_SCORE_STOP_BINARY_GRAPH" if not direct_pass else ("GLIM3_497P_QUALITY_PASS_NEEDS_512_PROMOTION" if quality["quality_gate_pass"] else "GLIM3_497P_QUALITY_FAIL_CLOSE_BINARY_ATTENTION_BODY")
    elapsed=time.perf_counter()-started
    result={"verdict":verdict,"code_version":CODE_VERSION,"device":torch.cuda.get_device_name(0),"elapsed_seconds":elapsed,"configuration":{"dim":G493.DIM,"layers":G496.LAYERS,"heads":G496.HEADS,"head_dim":G496.HEAD_DIM,"variable_binary_graph":True,"power_of_two_normalization":True,"auxiliary_loss":False,"output_helper":False},"data":data["audit"],"preflight":preflight,"initialization":initialization,"training":training,"exactness":exactness,"activation":activation,"direct_checks":checks,"direct_gate_pass":direct_pass,"direct_gate_failures":failures,"quality":quality,"cost":{"unique_natural_characters":(G493.TRAIN_WINDOWS+G493.VAL_WINDOWS)*(G493.SEQ_LEN+1),"total_training_next_tokens":sum(v["seen_next_tokens"] for v in training.values()),"tool_process_runs":1,"agents":1},"budget_le_600_seconds":elapsed<=G493.DEADLINE_SECONDS,"asset_hashes":{"checkpoint":G493.sha256_file(G493.CHECKPOINT),"core":G493.sha256_file(G493.CORE_PATH),"parent_496":G493.sha256_file(ROOT/"GLIM3_496P_Q3_XNOR_FULL_BINARY_ATTENTION_BODY_GATE.py"),"code":G493.sha256_file(Path(__file__)),"card":G493.sha256_file(CARD)},"claim_boundary":"dim64 variable multi-source binary relation graph body screen; no 100M, generation, no-BP, or 512 promotion claim"}
    G493.atomic_json(OUTPUT,result); return result


def main()->None:
    parser=argparse.ArgumentParser(); parser.add_argument("--self-test",action="store_true"); args=parser.parse_args(); print(run(args.self_test)["verdict"])


if __name__=="__main__": main()
