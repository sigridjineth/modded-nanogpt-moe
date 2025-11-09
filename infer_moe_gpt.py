import os, sys, math, argparse, torch
import torch.nn.functional as F
from dataclasses import dataclass

# ----------------------------
# 필요한 클래스 (학습 코드와 동일한 인터페이스)
# ----------------------------

import torch.nn as nn

def rms_norm(x, shape):
    return F.rms_norm(x, shape)

class Rotary(torch.nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        self.inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        seq_len = x.shape[1]
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
            freqs = torch.outer(t, self.inv_freq).to(x.device)
            self.cos_cached = freqs.cos().bfloat16()
            self.sin_cached = freqs.sin().bfloat16()
        return self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :]

def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3]//2
    x1 = x[..., :d]
    x2 = x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3).type_as(x)

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_proj.weight.data.zero_()
        self.rotary = Rotary(self.head_dim)

    def forward(self, x):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_head, self.head_dim)
        cos, sin = self.rotary(q)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        y = F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2), is_causal=True)
        y = y.transpose(1,2).contiguous().view_as(x)
        y = self.c_proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc   = nn.Linear(config.n_embd, 4*config.n_embd, bias=False)
        self.c_proj = nn.Linear(4*config.n_embd, config.n_embd, bias=False)
        self.c_proj.weight.data.zero_()
    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x

# ---- MoE bits (hash / switch) ----

def switch_topk(logits, k, null_expert_bias=0.0):
    probs      = logits.softmax(dim=-1)
    gate, topk_idx = torch.topk(probs, k, dim=-1)
    gate = gate / (gate.sum(dim=-1, keepdim=True) + null_expert_bias)
    return topk_idx, probs, gate

def hash_select(token_ids, num_experts, null_expert_bias=0.0):
    expert_idx = (token_ids[..., None].float() % num_experts).to(token_ids.dtype)
    routing_weights = torch.nn.functional.one_hot(expert_idx, num_classes=num_experts)
    selected_prob, selected_expert = torch.max(routing_weights, dim=-1, keepdim=True)
    expert_mask = torch.nn.functional.one_hot(torch.argmax(routing_weights, dim=-1), num_classes=num_experts)
    if null_expert_bias > 0:
        selected_prob = selected_prob / (selected_prob + null_expert_bias)
    return selected_expert, routing_weights, selected_prob

class MoE(nn.Module):
    def __init__(self, config, num_experts=16, top_k=1, router_type='hash'):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        assert 1 <= self.top_k <= self.num_experts
        assert router_type in ('hash','switch')
        self.router_type = router_type
        self.experts = nn.ModuleList([MLP(config) for _ in range(self.num_experts)])
        if self.router_type == 'switch':
            self.router = nn.Linear(config.n_embd, self.num_experts, bias=False)

    def forward(self, x, token_idx=None):
        if self.router_type == "switch":
            logits = self.router(x)
            topk_idx, probs, gate = switch_topk(logits, self.top_k)
        elif self.router_type == "hash":
            topk_idx, probs, gate = hash_select(token_idx, self.num_experts)
            gate = gate.to(x.dtype); probs = probs.to(x.dtype)
        else:
            raise ValueError("unknown router")
        B, T, C = x.shape
        BT = B*T
        x_flat = x.reshape(BT, C)
        y_flat = torch.zeros_like(x_flat)

        probs_flat = probs.reshape(BT, -1)
        gate_flat  = gate.reshape(BT, self.top_k)
        idx_flat   = topk_idx.reshape(BT, self.top_k)

        for expert_id in range(self.num_experts):
            sel_mask = (idx_flat == expert_id)
            token_rows, which_k = torch.nonzero(sel_mask, as_tuple=True)
            if token_rows.numel() == 0: continue
            inp   = x_flat.index_select(0, token_rows)
            out   = self.experts[expert_id](inp)
            coeff = gate_flat[token_rows, which_k].unsqueeze(1)
            y_flat.index_add_(0, token_rows, out * coeff)

        y = y_flat.view_as(x)
        return y

class Block(nn.Module):
    def __init__(self, config, num_experts=16, top_k=1, router_type='hash'):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp  = MoE(config, num_experts=num_experts, top_k=top_k, router_type=router_type)
    def forward(self, x, token_idx=None):
        x = x + self.attn(F.rms_norm(x, (x.size(-1),)))
        x = x + self.mlp(F.rms_norm(x, (x.size(-1),)), token_idx)
        return x

@dataclass
class GPTConfig:
    vocab_size : int = 50304
    n_layer : int = 12
    n_head : int = 6   # head dim 128
    n_embd : int = 768

class GPT(nn.Module):
    def __init__(self, config, num_experts=16, top_k=1, router_type='hash'):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            h   = nn.ModuleList([Block(config, num_experts=num_experts, top_k=top_k, router_type=router_type)
                                 for _ in range(config.n_layer)]),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight.data.zero_()

    @torch.no_grad()
    def forward(self, idx, targets=None, return_logits=True, aux_coeff=0.0):
        x = self.transformer.wte(idx)
        x = F.rms_norm(x, (x.size(-1),))
        for block in self.transformer.h:
            x = block(x, idx)
        x = F.rms_norm(x, (x.size(-1),))
        logits = self.lm_head(x) if return_logits else None
        return logits, None, None, None, None, None, None

# ----------------------------
# 샘플링 유틸
# ----------------------------

def apply_repetition_penalty(logits, generated_ids, penalty=1.1):
    if penalty == 1.0 or generated_ids.numel() == 0:
        return logits
    # 간단 penalty: 최근 윈도우에서 나온 토큰의 로그확률 감소
    unique_ids = torch.unique(generated_ids)
    logits[:, unique_ids] /= penalty
    return logits

def sample_next_token(logits, temperature=1.0, top_k=0, top_p=0.0):
    if temperature <= 0:
        return torch.argmax(logits, dim=-1)
    logits = logits / max(1e-8, temperature)
    if top_k > 0:
        v, ix = torch.topk(logits, top_k)
        mask = torch.full_like(logits, float('-inf'))
        logits = mask.scatter(1, ix, v)
    if top_p > 0.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = sorted_logits.softmax(dim=-1)
        cumsum = probs.cumsum(dim=-1)
        cutoff = (cumsum > top_p).float().argmax(dim=-1, keepdim=True)
        # 마스크: 누적확률 초과한 부분은 -inf
        thresh = torch.gather(sorted_logits, -1, cutoff)
        logits = torch.where(logits < thresh, torch.full_like(logits, float('-inf')), logits)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)

@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=128, temperature=1.0, top_k=0, top_p=0.0,
             repetition_penalty=1.0, eos_token_id=None, device='cuda'):
    model.eval()
    # tokenize
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    out_ids = input_ids.clone()
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        for _ in range(max_new_tokens):
            # forward last block only (but for simplicity we do full pass)
            logits, *_ = model(out_ids)
            next_logits = logits[:, -1, :].float()  # logits은 fp32로 계산
            # repetition penalty
            next_logits = apply_repetition_penalty(next_logits, out_ids[0], penalty=repetition_penalty)
            # sample
            next_id = sample_next_token(next_logits, temperature=temperature, top_k=top_k, top_p=top_p)
            next_id = next_id.unsqueeze(0)  # [1,]
            out_ids = torch.cat([out_ids, next_id], dim=1)
            if eos_token_id is not None and next_id.item() == eos_token_id:
                break
    return tokenizer.decode(out_ids[0].tolist())

# ----------------------------
# 메인: 체크포인트 로드 & 추론
# ----------------------------
def load_model_from_ckpt(ckpt_path, router_type='hash', num_experts=16, top_k=1, device='cuda'):
    blob = torch.load(ckpt_path, map_location='cpu')
    state = blob['model'] if isinstance(blob, dict) and 'model' in blob else blob

    # 1) _orig_mod. 프리픽스 제거 (torch.compile에서 흔히 생김)
    def strip_prefix(sdict, prefix="_orig_mod."):
        new = {}
        for k, v in sdict.items():
            if k.startswith(prefix):
                new[k[len(prefix):]] = v
            else:
                new[k] = v
        return new
    state = strip_prefix(state, "_orig_mod.")

    # 2) 모델 구성 (학습 시와 동일해야 함)
    cfg = GPTConfig(vocab_size=50304, n_layer=12, n_head=6, n_embd=768)
    model = GPT(cfg, num_experts=num_experts, top_k=top_k, router_type=router_type).to(device)

    # 3) 로드
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print("[load_state_dict] missing:", missing[:8], "...(+%d more)" % max(0, len(missing)-8))
    if unexpected:
        print("[load_state_dict] unexpected:", unexpected[:8], "...(+%d more)" % max(0, len(unexpected)-8))
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="path to logs/<run_id>/state_stepXXXXXX.pt")
    ap.add_argument("--router", type=str, default="hash", choices=["hash","switch"])
    ap.add_argument("--num_experts", type=int, default=16)
    ap.add_argument("--top_k", type=int, default=1)
    ap.add_argument("--prompt", type=str, default="Hello, MoE world!")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k_samp", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    # tokenizer (GPT-2)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    # vocab 확장 50304를 쓰셨다면, pad/unk 추가 없이 다음만 확인:
    if tok.vocab_size != 50257:
        print(f"[warn] tokenizer vocab_size={tok.vocab_size}, expected 50257 (GPT-2).")

    device = args.device if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.fp32_precision = 'tf32'  # 속도 개선(지원 GPU)
    torch.backends.cudnn.conv.fp32_precision = 'tf32'

    model = load_model_from_ckpt(
        ckpt_path=args.ckpt,
        router_type=args.router,
        num_experts=args.num_experts,
        top_k=args.top_k,
        device=device
    )

    text = generate(
        model, tok, args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k_samp,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=tok.eos_token_id,
        device=device
    )
    print("\n=== OUTPUT ===\n")
    print(text)

if __name__ == "__main__":
    main()

