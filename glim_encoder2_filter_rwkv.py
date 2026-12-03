"""
GLIM Encoder2 Filter -> RWKV Experiment
=======================================

This file is the clean experiment version after separating concerns:

1. `glim_encoder2_filter.py`
   - structure-only front-end
   - no intra-syllable attention
   - no context mixing

2. `glim_encoder2_filter_rwkv.py` (this file)
   - takes the filter output
   - feeds it into RWKV-like context mixing
   - serves as the next LM experiment backbone

This keeps the question clean:
- Does the filter itself already separate useful structure?
- If yes, how much extra value do we get from RWKV context mixing?
"""

from typing import Dict

import torch
import torch.nn as nn

from glim_encoder2_filter import GLIMEncoder2Filter, build_glim2_batch


class RWKVTimeMixing(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        xp = torch.zeros_like(x)
        xp[:, 1:] = x[:, :-1]

        mr = torch.sigmoid(self.mu_r)
        mk = torch.sigmoid(self.mu_k)
        mv = torch.sigmoid(self.mu_v)

        r = torch.sigmoid(self.W_r(mr * x + (1 - mr) * xp))
        k = self.W_k(mk * x + (1 - mk) * xp)
        v = self.W_v(mv * x + (1 - mv) * xp)

        a = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        b = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        out = torch.zeros_like(x)
        w_decay = torch.exp(torch.clamp(self.w, max=0.0)).to(dtype=x.dtype)

        for t in range(T):
            wk = torch.exp(torch.clamp(self.w + k[:, t, :], max=30.0)).to(dtype=x.dtype)
            out[:, t, :] = (a + wk * v[:, t, :]) / (b + wk + 1e-8)
            a = w_decay * a + wk * v[:, t, :]
            b = w_decay * b + wk

        return self.W_o(r * out)


class RWKVBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim)
        self.cm = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.tm(self.ln1(x))
        x = x + self.cm(self.ln2(x))
        return x


class GLIMEncoder2FilterRWKVLM(nn.Module):
    """
    Clean experiment model:
    GLIM Encoder2 -> filter front-end -> RWKV context mixer -> LM head
    """
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
    ):
        super().__init__()
        self.filter = GLIMEncoder2Filter(hidden_dim=hidden_dim)
        self.blocks = nn.ModuleList([RWKVBlock(hidden_dim) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, batch: Dict[str, torch.Tensor]):
        filt = self.filter(batch)
        x = filt["filtered_state"]
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.head(x)
        return logits, filt


def _smoke_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts = ["봄비가 내리는 저녁,", "너 없는 방 안에서"]
    batch = build_glim2_batch(texts, seq_len=12, device=device)

    vocab = sorted(set("".join(t[:12] for t in texts)))
    vocab_size = len(vocab) + 1

    model = GLIMEncoder2FilterRWKVLM(
        vocab_size=vocab_size,
        hidden_dim=128,
        num_layers=2,
    ).to(device)

    logits, filt = model(batch)

    print("=" * 72)
    print("GLIM Encoder2 Filter -> RWKV Smoke Test")
    print("=" * 72)
    print(f"device         : {device}")
    print(f"logits shape   : {tuple(logits.shape)}")
    print(f"filtered shape : {tuple(filt['filtered_state'].shape)}")
    print(f"cho shape      : {tuple(filt['cho_state'].shape)}")
    print(f"jung shape     : {tuple(filt['jung_state'].shape)}")
    print(f"jong shape     : {tuple(filt['jong_state'].shape)}")


if __name__ == "__main__":
    _smoke_test()
