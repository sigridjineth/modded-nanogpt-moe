# moe/metrics.py
import torch

 @torch.no_grad()
def gini_coefficient(counts: torch.Tensor) -> float:
    # counts: [E] per-expert token counts
    x = counts.float().sort().values
    if x.sum() == 0:
        return 0.0
    n = x.numel()
    cum = torch.cumsum(x, dim=0)
    # Gini = 1 - 2 * sum((n-i+1)/n * x_i) / sum(x)
    coef = (torch.arange(1, n+1, device=x.device) / n) * x
    gini = 1.0 - 2.0 * coef.sum() / x.sum()
    return float(gini)

 @torch.no_grad()
def router_entropy(gate_probs: torch.Tensor) -> float:
    # gate_probs: [T, E], softmaxed
    eps = 1e-12
    ent = -(gate_probs * (gate_probs + eps).log()).sum(dim=-1).mean()
    return float(ent)

def log_moe_stats(step, writer, drop_rate, counts, ent):
    if writer is None: return
    writer.add_scalar("moe/drop_rate", drop_rate, step)
    writer.add_scalar("moe/router_entropy", ent, step)
    writer.add_scalar("moe/gini", gini_coefficient(counts), step)
    for i, c in enumerate(counts.tolist()):
        writer.add_scalar(f"moe/expert_{i}_count", c, step)
