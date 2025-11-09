# models/tiny_kimi_moe.py
import torch, torch.nn as nn
from typing import Optional
from attn.mla import MLAAttention
from moe.layers import MoE

class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, use_moe=False, moe_kwargs=None, use_mla=False):
        super().__init__()
        self.ln1 = nn.RMSNorm(d_model) if hasattr(nn, "RMSNorm") else nn.LayerNorm(d_model)
        self.ln2 = nn.RMSNorm(d_model) if hasattr(nn, "RMSNorm") else nn.LayerNorm(d_model)
        self.use_moe = use_moe
        self.use_mla = use_mla

        self.attn = MLAAttention(d_model, n_heads) if use_mla else nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        if self.use_moe:
            self.ff = MoE(d_model, d_ff, **(moe_kwargs or {}))
        else:
            self.ff = nn.Sequential(
                nn.Linear(d_model, d_ff, bias=False),
                nn.SiLU(),  # ReLU^2 대체 가능
                nn.Linear(d_ff, d_model, bias=False),
            )

    def forward(self, x, step: Optional[int]=None, freeze_router_step: Optional[int]=None, aux_on: bool=True):
        h = self.ln1(x)
        if self.use_mla:
            a = self.attn(h)
        else:
            a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a

        h2 = self.ln2(x)
        if self.use_moe:
            y, aux, stats = self.ff(h2, step=step, freeze_router_step=freeze_router_step, aux_on=aux_on)
        else:
            y, aux, stats = self.ff(h2), 0.0, {}
        x = x + y
        return x, aux, stats

class TinyKimiMoE(nn.Module):
    def __init__(self, vocab_size=50257, n_layers=12, d_model=1024, n_heads=16, d_ff=4096,
                 moe_layer_freq=3, moe_kwargs=None, use_mla=False):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.zeros(1, 4096, d_model))  # RoPE를 쓰면 미사용
        self.blocks = nn.ModuleList()
        for i in range(n_layers):
            use_moe = (i % moe_layer_freq == 0)
            self.blocks.append(Block(d_model, n_heads, d_ff, use_moe=use_moe,
                                     moe_kwargs=moe_kwargs, use_mla=use_mla))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx, step: Optional[int]=None, freeze_router_step: Optional[int]=None, aux_on=True):
        x = self.emb(idx)
        aux_accum = 0.0
        last_stats = {}
        for blk in self.blocks:
            x, aux, stats = blk(x, step=step, freeze_router_step=freeze_router_step, aux_on=aux_on)
            aux_accum = aux_accum + aux
            last_stats = stats
        x = self.ln_f(x)
        logits = self.head(x)
        return logits, aux_accum, last_stats
