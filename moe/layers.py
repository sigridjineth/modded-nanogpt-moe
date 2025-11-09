# moe/layers.py
import torch, torch.nn as nn, torch.nn.functional as F
from typing import Optional
from .router import TokenChoiceRouter, ExpertChoiceRouter
from .capacity import apply_capacity_token_choice, apply_capacity_expert_choice

class SwiGLU(nn.Module):
    def __init__(self, d_in, d_hid):
        super().__init__()
        self.w1 = nn.Linear(d_in, d_hid, bias=False)
        self.w2 = nn.Linear(d_in, d_hid, bias=False)
        self.w3 = nn.Linear(d_hid, d_in, bias=False)
    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

class ExpertMLP(nn.Module):
    def __init__(self, d_in, d_hid):
        super().__init__()
        self.ff = SwiGLU(d_in, d_hid)
    def forward(self, x):
        return self.ff(x)

class MoE(nn.Module):
    """FFN ↔ MoE 치환용 레이어"""
    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        num_experts: int,
        k: int = 2,
        router_type: str = "token",  # "token" or "expert"
        shared_expert: bool = True,
        aux_weight: float = 1e-2,
        temperature: float = 1.0,
        noisy_gate: bool = False,
        capacity_factor: float = 1.0
    ):
        super().__init__()
        self.E = num_experts + (1 if shared_expert else 0)
        self.shared = shared_expert
        self.k = k
        self.aux_weight = aux_weight
        self.capacity_factor = capacity_factor

        self.experts = nn.ModuleList([ExpertMLP(d_model, d_hidden) for _ in range(self.E)])

        if router_type == "token":
            self.router = TokenChoiceRouter(d_model, self.E, k, temp=temperature, noisy=noisy_gate)
            self.mode = "token"
        else:
            self.router = ExpertChoiceRouter(d_model, self.E, k, temp=temperature, noisy=noisy_gate)
            self.mode = "expert"

    def forward(self, x, step: Optional[int]=None, freeze_router_step: Optional[int]=None, aux_on: bool=True):
        # x: [B, T, D]
        B, T, D = x.shape
        h = x.reshape(B*T, D)

        # --- router forward (동결 스케줄) ---
        if (freeze_router_step is not None) and (step is not None) and (step >= freeze_router_step):
            self.router.requires_grad_(False)
        probs_out = None

        if self.mode == "token":
            probs, topk_idx, topk_vals = self.router(h)  # [T, E], [T, k], [T, k]
            probs_out = probs.detach()
            capacity = max(1, int((T * self.k / self.E) * self.capacity_factor))
            kept_mask, counts, drop_rate = apply_capacity_token_choice(topk_idx, capacity, self.E)
            out = torch.zeros_like(h)
            # shared expert always-on: index 0로 가정
            for e in range(self.E):
                token_mask = (topk_idx == e) & kept_mask  # [T, k] -> any dim
                if token_mask.any():
                    idx = token_mask.any(dim=-1).nonzero(as_tuple=True)[0]
                    out[idx] += self.experts[e](h[idx])
        else:
            probs, assign, weights = self.router(h)
            probs_out = probs.detach()
            counts, drop_rate = apply_capacity_expert_choice(assign, self.k, self.E)
            out = torch.zeros_like(h)
            for e, idx in assign.items():
                if len(idx) == 0: continue
                idx = idx[:self.k]  # 보수적 가드
                out[idx] += self.experts[e](h[idx])

        y = out.reshape(B, T, D)

        # aux load-balance loss (간단 MSE; KL 등으로 대체 가능)
        aux = 0.0
        if aux_on and (probs_out is not None):
            load = probs_out.sum(dim=0)  # [E]
            load = load / (load.sum() + 1e-9)
            ideal = torch.full_like(load, 1.0 / self.E)
            aux = F.mse_loss(load, ideal) * self.aux_weight

        stats = dict(drop_rate=float(drop_rate))
        stats["counts"] = counts.detach()
        return y, aux, stats
