# attn/mla.py
import torch, torch.nn as nn, torch.nn.functional as F
from typing import Optional

class MLAAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_latent: Optional[int]=None):
        super().__init__()
        assert d_model % n_heads == 0
        self.d = d_model
        self.h = n_heads
        self.dh = d_model // n_heads
        self.dl = d_latent or (self.dh // 2)  # latent head dim (e.g., 1/2)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        # latent projections
        self.k_lat = nn.Linear(self.dh, self.dl, bias=False)
        self.v_lat = nn.Linear(self.dh, self.dl, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, attn_mask=None):
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.dh).transpose(1, 2)  # [B,h,T,dh]
        k = self.k_proj(x).view(B, T, self.h, self.dh).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.h, self.dh).transpose(1, 2)

        # latent compression
        kl = self.k_lat(k)  # [B,h,T,dl]
        vl = self.v_lat(v)

        # (선택) Q도 latent로 투영해 정확도/속도 트레이드오프를 조정 가능
        # 여기선 Q는 원 차원, K/V만 latent로: Q @ (K_lat)^T
        att = torch.matmul(q, kl.transpose(-1, -2)) / (self.dl ** 0.5)  # [B,h,T,T]
        if attn_mask is not None:
            att = att.masked_fill(attn_mask == 0, float('-inf'))
        p = F.softmax(att, dim=-1)
        ctx = torch.matmul(p, vl)  # [B,h,T,dl]

        # 복원: latent -> full head dim
        # 간소화를 위해 적당히 선형 확장(가중치 tying X)
        up = nn.functional.pad(ctx, (0, self.dh - ctx.shape[-1]))
        y = up.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y)
