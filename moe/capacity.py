# moe/capacity.py
import torch
from typing import Tuple

def apply_capacity_token_choice(topk_idx: torch.Tensor, capacity: int, E: int) -> Tuple[torch.Tensor, torch.Tensor]:
    # topk_idx: [T, k]
    T, k = topk_idx.shape
    kept = torch.zeros_like(topk_idx, dtype=torch.bool)
    counts = torch.zeros(E, dtype=torch.long, device=topk_idx.device)
    drop = 0
    for t in range(T):
        for j in range(k):
            e = int(topk_idx[t, j])
            if counts[e] < capacity:
                kept[t, j] = True
                counts[e] += 1
            else:
                drop += 1
                break
    drop_rate = drop / T
    return kept, counts, torch.tensor(drop_rate, device=topk_idx.device)

def apply_capacity_expert_choice(assign_dict, k_cap: int, E: int):
    # Expert-Choice는 기본적으로 expert별 k개만 받으므로 k_cap==k면 사실상 '드롭리스'
    counts = torch.zeros(E, dtype=torch.long)
    for e in range(E):
        if e in assign_dict:
            counts[e] = min(len(assign_dict[e]), k_cap)
    drop_rate = 0.0
    return counts, drop_rate
