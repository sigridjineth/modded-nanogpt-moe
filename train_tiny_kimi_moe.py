# train_tiny_kimi_moe.py
import math, os, argparse, time
import torch, torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from datasets import load_dataset
from models.tiny_kimi_moe import TinyKimiMoE
from moe.metrics import log_moe_stats

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="runs/tiny_kimi_moe")
    ap.add_argument("--router", type=str, default="token", choices=["token","expert"])
    ap.add_argument("--top_k", type=int, default=2)
    ap.add_argument("--num_experts", type=int, default=8)
    ap.add_argument("--shared_expert", action="store_true")
    ap.add_argument("--aux_weight", type=float, default=1e-2)
    ap.add_argument("--capacity_factor", type=float, default=1.0)
    ap.add_argument("--freeze_router_step", type=int, default=-1) # -1=off
    ap.add_argument("--use_mla", action="store_true")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--dataset", type=str, default="stas/openwebtext-10k") # 데모용
    return ap.parse_args()

def tokenize(batch, tokenizer):
    # 데모용 간단 토큰화(실전은 HF tokenizer 사용 권장)
    # 여기선 이미 토큰화된 컬럼 'input_ids' 있다고 가정 or placeholder
    return batch

def main():
    args = get_args()
    os.makedirs(args.out_dir, exist_ok=True)
    writer = SummaryWriter(args.out_dir)

    # 데이터(데모): 실제로는 FineWeb/s1k등 혼합 전처리 권장
    ds = load_dataset(args.dataset, split="train")
    # "text" -> ids 변환이 필요하지만, 본 데모에선 이미 ids라고 가정
    # (실전: HF tokenizer 사용)
    def collate(examples):
        # dummy: 랜덤 tensor
        import numpy as np
        B = args.batch_size
        x = torch.randint(0, 50257, (B, args.seq_len))
        y = x.clone()
        return {"input_ids": x, "labels": y}

    # 모델 구성
    moe_kwargs = dict(
        num_experts=args.num_experts,
        k=args.top_k,
        router_type=args.router,
        shared_expert=args.shared_expert,
        aux_weight=args.aux_weight,
        capacity_factor=args.capacity_factor,
        temperature=1.0,
        noisy_gate=True,
    )
    model = TinyKimiMoE(
        vocab_size=50257, n_layers=12, d_model=1024, n_heads=16, d_ff=4096,
        moe_layer_freq=3, moe_kwargs=moe_kwargs, use_mla=args.use_mla
    ).cuda()

    # Optimizer (Muon 설치 시 교체 가능)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    step = 0
    t0 = time.time()
    while step < args.steps:
        batch = collate(None)
        x = batch["input_ids"].cuda()
        y = batch["labels"].cuda()
        logits, aux, stats = model(x, step=step,
            freeze_router_step=(args.freeze_router_step if args.freeze_router_step>=0 else None),
            aux_on=True)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) + aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 10 == 0:
            writer.add_scalar("train/loss", float(loss.item()), step)
            if "counts" in stats:
                log_moe_stats(step, writer, stats["drop_rate"], stats["counts"].cpu(), 0.0)

        if (step+1) % args.eval_every == 0:
            dt = time.time()-t0
            print(f"step {step+1} | loss {loss.item():.4f} | {dt:.1f}s")
            t0 = time.time()
        step += 1

    writer.close()

if __name__ == "__main__":
    main()
