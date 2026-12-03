#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 127: 58비트 φ를 mLSTM 키 K에 제로잔차로. 50M T256. 로컬.

망각 격자·dropout 0·H768 안 섞음. 게이트 0.020 vs XL12LS0. 1.5 아님.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("GLIM_CACHE", str(ROOT / "glim_119_corpus_cache_50m.npz"))
os.environ.setdefault(
    "GLIM127_RESULT", str(ROOT / "glim_127_phi_to_k_50m_results.json")
)

import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_122_XLSTM_WIDTH_50M_COLAB as core

core.EXPERIMENT = "GLIM127_PHI_TO_K_50M"
core.CODE_VERSION = "127_H512_XL12_LS0_PHI_K_V1"
core.PLATE_LABEL = "127"
core.HIDDEN = 512
core.BLOCKS = 12
core.HEADS = 8
core.FF_FACTOR = 4
core.DROPOUT = 0.1
core.LABEL_SMOOTH = 0.0
core.LR = 8e-4
core.MICRO_BATCH = 24
core.GRAD_ACCUM = 1
core.EXPECTED_PARAMS = 45_876_697
core.BASELINE_BPC = 3.1300866534602294
core.BASELINE_NAME = "XL12LS0_H512"
core.BASELINE_PARAMS = 45_876_697
core.TRACK_NAME = "XL12PHIK"
core.TRACK_DESC = "bits58 + xLSTM H512x12, zero-init phi->K residual"
core.QUESTION = "같은 50M T256 XL12LS0에서 φ를 K에 제로잔차로 넣으면 0.020 이상 좋아지는가."
core.GATE = 0.020
core.RULE = "PHIK BPC <= 3.1300866535 - 0.020"
core.NEXT_IF_PASS = "φ→K를 승자 설정에 넣는다. 126이랑 합치지 마. 2G는 사람."
core.NEXT_IF_FAIL = "φ는 임베딩에만. 62 F 재탕으로 접음."
core.CLAIM_BOUNDARY = "50M T256 phi-to-K zero residual. Not fgate, not drop0, not H768, not 2G, not 1.5."
core.RESULT_ENV = "GLIM127_RESULT"
core.DRIVE_DIR = "GLIM127"
core.RESULT_FILENAME = "glim_127_phi_to_k_50m_results.json"

_orig_build = core._build_model


def _attach_phi_k(model: nn.Module) -> int:
    extra = 0
    phi_dim = int(model.emb.표.shape[1])
    if phi_dim != 58:
        raise RuntimeError(f"φ dim {phi_dim} != 58")
    for blk in model.stack.blocks:
        layer = blk.xlstm
        inner = int(layer.config._inner_embedding_dim)
        lin = nn.Linear(phi_dim, inner, bias=False)
        nn.init.zeros_(lin.weight)
        layer.phi_to_k = lin
        extra += phi_dim * inner
    return extra


def _layer_forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
    B, S, _ = x.shape
    x_inner = self.proj_up(x)
    x_mlstm, z = torch.split(
        x_inner, split_size_or_sections=self.config._inner_embedding_dim, dim=-1
    )
    x_mlstm_conv = self.conv1d(x_mlstm)
    x_mlstm_conv_act = self.conv_act_fn(x_mlstm_conv)
    q = self.q_proj(x_mlstm_conv_act)
    k = self.k_proj(x_mlstm_conv_act)
    phi = getattr(self, "_phi", None)
    if phi is not None:
        k = k + self.phi_to_k(phi.to(dtype=k.dtype))
    v = self.v_proj(x_mlstm)
    h_tilde_state = self.mlstm_cell(q=q, k=k, v=v)
    h_tilde_state_skip = h_tilde_state + (self.learnable_skip * x_mlstm_conv_act)
    h_state = h_tilde_state_skip * self.ogate_act_fn(z)
    return self.dropout(self.proj_down(h_state))


def _mixer_forward(self, ids: torch.Tensor) -> torch.Tensor:
    phi = self.emb.표[ids]
    h = self.emb(ids)
    for blk, ffn in zip(self.stack.blocks, self.ffn):
        blk.xlstm._phi = phi
        h = blk(h)
        h = h + self.drop(ffn(h))
        blk.xlstm._phi = None
    h = self.stack.post_blocks_norm(h)
    return self.head(h)


def _build_model(chars: list[str], device: torch.device):
    g113.MixerXLSTM.forward = _mixer_forward
    model = _orig_build(chars, device)
    layer_cls = type(model.stack.blocks[0].xlstm)
    if not getattr(layer_cls, "_glim127_patched", False):
        layer_cls.forward = _layer_forward
        layer_cls._glim127_patched = True
    extra = _attach_phi_k(model)
    model.to(device)
    n = g113._개수(model)
    print(f"[127] phi→K extra {extra:,}  total {n:,}  (원 45,876,697)")
    core.EXPECTED_PARAMS = n
    return model


core._build_model = _build_model


def main(argv: list[str] | None = None) -> None:
    core.main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    main()
