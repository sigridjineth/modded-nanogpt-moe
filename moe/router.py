# moe/router.py
import torch, torch.nn as nn
from typing import Tuple, Dict

class TokenChoiceRouter(nn.Module):
    def __init__(self, d_model: int, num_experts: int, k: int, temp: float=1.0, noisy: bool=False):
        super().__init__()
        self.gate = nn.Linear(d_model, num_experts, bias=True)
        self.k = k
        self.temp = temp
        self.noisy = noisy

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [T, D] flattened tokens
        logits = self.gate(x) / self.temp
        if self.noisy:
            logits = logits + torch.randn_like(logits) * 0.01
        probs = torch.softmax(logits, dim=-1)  # [T, E]
        topk_vals, topk_idx = probs.topk(self.k, dim=-1)  # [T, k]
        return probs, topk_idx, topk_vals


class ExpertChoiceRouter(nn.Module):
    """Column-wise Top-k: each expert j selects top-k tokens.
       Returns per-expert token indices and weights."""
    def __init__(self, d_model: int, num_experts: int, k: int, temp: float=1.0, noisy: bool=False):
        super().__init__()
        self.gate = nn.Linear(d_model, num_experts, bias=True)
        self.k = k
        self.temp = temp
        self.noisy = noisy

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        # x: [T, D]
        logits = self.gate(x) / self.temp
        if self.noisy:
            logits = logits + torch.randn_like(logits) * 0.01
        probs = torch.softmax(logits, dim=-1)  # [T, E]

        T, E = probs.shape
        assign = {}
        weights = {}
        # 벡터화 최적화 여지 있으나, 소형 실험에 충분
        for e in range(E):
            vals, idx = probs[:, e].topk(self.k, dim=0)
            assign[e] = idx  # [k]
            weights[e] = vals # [k]
        return probs, assign, weights
